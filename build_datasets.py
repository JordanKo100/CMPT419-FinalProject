"""
build_datasets.py — Leak-free next-meeting data pipeline for BoC & Fed rate forecasting.

Run with the project virtualenv:
    ./venv/bin/python build_datasets.py

Outputs inside data/processed/:
    1. factor_<macro>.csv               -> 6 independent macro factor CSVs (2001–2026-10-28)
    2. factor_communications_boc.csv    -> BoC policy statements + speeches aligned to next decision
    3. factor_communications_fed.csv    -> Fed FOMC statements + speeches aligned to next decision
    4. composite_dataset.csv            -> All 36 macro trend features + statement/speech counts
"""

import csv
import json
import re
import xml.etree.ElementTree as ET
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd
import requests

# =============================================================================
# 1. CONFIGURATION
# =============================================================================
ROOT_DIR = Path(__file__).resolve().parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

# Anchor at Dec 2000 so Jan 2001 decisions have prev_rate, days_since_prev, and prior statement.
RATE_ANCHOR_DATE = "2000-12-01"
START_DATE = "2001-01-01"
END_DATE = "2026-10-31"

# Strict 2-tier calendar publication lags (from period start YYYY-MM-01).
MONTHLY_LAG_MONTHS = 2
QUARTERLY_LAG_MONTHS = 6

RATE_CHANGE_EPS = 1e-4
TARGET_MAP = {"decrease": 0, "maintain": 1, "increase": 2}

BIS_URL_TEMPLATE = (
    "https://stats.bis.org/api/v1/data/BIS,WS_CBPOL,1.0/D.{country}"
    "?startPeriod=2000-01-01&format=csv"
)
FRED_URL_TEMPLATE = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
BOC_VALET_URL_TEMPLATE = "https://www.bankofcanada.ca/valet/observations/{series_id}/csv"
BOC_SITEMAP_INDEX_URL = "https://www.bankofcanada.ca/wp-sitemap.xml"
BOC_SPEECHES_PAGE_URL = "https://www.bankofcanada.ca/content_type/speeches/page/{page}/"
FED_SPEECHES_JSON_URL = "https://www.federalreserve.gov/json/ne-speeches.json"
HF_FOMC_CSV_URL = (
    "https://huggingface.co/datasets/vtasca/fomc-statements-minutes/resolve/main/communications.csv"
)
HF_AUFKLARER_PARQUET_URL = (
    "https://huggingface.co/datasets/aufklarer/central-bank-communications"
    "/resolve/main/documents_annotated.parquet"
)

# Non-rate liquidity / FX swap / balance-sheet notices in vtasca FOMC statements.
NON_RATE_FOMC_DATES = {
    "2007-08-10",  # Discount window liquidity provision
    "2007-08-16",  # Credit / discount rate statement (target unchanged)
    "2008-03-10",  # G-10 central bank liquidity / TSLF coordination
    "2010-05-09",  # USD FX swap lines re-establishment
    "2019-10-11",  # T-bill reserve-management operations (Date=2019-10-04)
    "2020-03-23",  # Unlimited QE & emergency credit facilities (post-cut)
}

# Macro series specification: (source, series_id, compute_yoy_pct)
MACRO_SERIES = {
    "inflation": {
        "BoC": ("boc_valet", "V41690973", True),
        "Fed": ("fred", "CPIAUCNS", True),
    },
    "unemployment": {
        "BoC": ("fred", "LRUNTTTTCAM156S", False),
        "Fed": ("fred", "UNRATE", False),
    },
    "gdp": {
        "BoC": ("fred", "NAEXKP01CAQ657S", False),
        "Fed": ("fred", "NAEXKP01USQ657S", False),
    },
    "housing": {
        "BoC": ("fred", "QCAR628BIS", False),
        "Fed": ("fred", "QUSR628BIS", False),
    },
    "stock_market": {
        "BoC": ("fred", "SPASTT01CAM661N", False),
        "Fed": ("fred", "SPASTT01USM661N", False),
    },
    "bond_yield": {
        "BoC": ("fred", "IRLTLT01CAM156N", False),
        "Fed": ("fred", "IRLTLT01USM156N", False),
    },
}

QUARTERLY_FACTORS = {"gdp", "housing"}
INDEX_FACTORS = {"housing", "stock_market"}

HTTP_HEADERS = {"User-Agent": "CMPT419-RateForecast/1.0"}


# =============================================================================
# 2. TEXT, HTML & NETWORK HELPERS
# =============================================================================
def clean_text(text: object) -> str:
    """Normalize whitespace and line breaks for clean CSV storage and NLP tokenization."""
    if pd.isna(text):
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def _download_file(session: requests.Session, url: str, dest: Path, timeout: int = 60) -> Path:
    """Download URL to dest if missing using streaming writes."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with session.get(url, headers=HTTP_HEADERS, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    fh.write(chunk)
    tmp.replace(dest)
    return dest


class _ParagraphHTMLParser(HTMLParser):
    """Extract clean paragraph/heading text from HTML while skipping boilerplate containers."""

    SKIP_TAGS = {"script", "style", "svg", "nav", "noscript", "footer", "aside"}
    BLOCK_TAGS = {"p", "li", "h2", "h3", "h4", "blockquote"}

    def __init__(self, capture_all_blocks: bool = False) -> None:
        super().__init__(convert_charrefs=True)
        self.capture_all_blocks = capture_all_blocks
        self.skip_depth = 0
        self.block_depth = 0
        self.current: list[str] = []
        self.blocks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        cls = attr_map.get("class") or ""
        elem_id = attr_map.get("id") or ""
        is_noise = (
            tag in self.SKIP_TAGS
            or "bocss-share" in cls
            or "sr-only" in cls
            or "post-meta" in cls
            or "shareDL" in cls
            or "article__time" in cls
            or "watchLive" in cls
            or elem_id in {"shareMenu", "lastUpdate"}
        )
        if is_noise or self.skip_depth > 0:
            self.skip_depth += 1
            return
        if tag in self.BLOCK_TAGS or (self.capture_all_blocks and tag == "div"):
            self.block_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if self.skip_depth > 0:
            self.skip_depth -= 1
            return
        if tag in self.BLOCK_TAGS or (self.capture_all_blocks and tag == "div"):
            if self.block_depth > 0:
                self.block_depth -= 1
            if self.block_depth == 0 and self.current:
                text = clean_text(" ".join(self.current))
                if text:
                    self.blocks.append(text)
                self.current.clear()

    def handle_data(self, data: str) -> None:
        if self.skip_depth == 0 and self.block_depth > 0:
            self.current.append(data)


def _extract_html_blocks(fragment: str) -> str:
    """Parse paragraph text from a targeted HTML fragment."""
    parser = _ParagraphHTMLParser()
    parser.feed(fragment)
    parser.close()
    return clean_text(" ".join(parser.blocks))


def _extract_boc_meta_date(html: str) -> str | None:
    """Extract publication_date from Bank of Canada HTML meta tags."""
    m = re.search(
        r'<meta[^>]+name=["\']publication_date["\'][^>]+content=["\'](\d{4}-\d{2}-\d{2})["\']',
        html,
    )
    if m:
        return m.group(1)
    m = re.search(
        r'<meta[^>]+content=["\'](\d{4}-\d{2}-\d{2})["\'][^>]+name=["\']publication_date["\']',
        html,
    )
    return m.group(1) if m else None


def _extract_boc_body(html: str) -> str:
    """Extract clean article text from a Bank of Canada press release or speech page."""
    # Press releases place body inside <div class='post-content'> ... <div class="post-related"/footer.
    m = re.search(
        r"<div[^>]+class=['\"]post-content['\"][^>]*>(.*?)(?:<div[^>]+class=['\"][^'\"]*(?:post-related|bocss-related)|</main>)",
        html,
        re.S,
    )
    if m:
        text = _extract_html_blocks(m.group(1))
        if text:
            return text

    # Speech pages often use Carrington widget blocks directly inside <main id="main-content">.
    m = re.search(r'<main[^>]+id=["\']main-content["\'][^>]*>(.*?)</main>', html, re.S)
    if m:
        return _extract_html_blocks(m.group(1))
    return ""


def _extract_fed_speech_body(html: str) -> str:
    """Extract clean speech paragraphs from federalreserve.gov/newsevents/speech/*.htm."""
    idx = html.find('id="article"')
    if idx == -1:
        return ""
    end = html.find('id="lastUpdate"', idx)
    if end == -1:
        end = html.find("</article>", idx)
    fragment = html[idx:end] if end != -1 else html[idx:]
    # Drop the metadata header div (<div class="heading ..."> ... <div class="col-xs-12 col-sm-8 col-md-8">)
    body_start = fragment.find('<div class="col-xs-12 col-sm-8 col-md-8">')
    if body_start != -1:
        fragment = fragment[body_start:]
    return _extract_html_blocks(fragment)


# =============================================================================
# 3. POLICY RATES, DECISION SCHEDULES & MACRO SERIES LOADERS
# =============================================================================
def fetch_bis_daily_rates(session: requests.Session, country_code: str) -> pd.DataFrame:
    """Download/cache BIS WS_CBPOL daily policy rates for CA or US."""
    dest = RAW_DIR / "bis" / f"WS_CBPOL_D_{country_code}.csv"
    _download_file(session, BIS_URL_TEMPLATE.format(country=country_code), dest)
    df = pd.read_csv(dest, usecols=["TIME_PERIOD", "OBS_VALUE"])
    df = df.rename(columns={"TIME_PERIOD": "date", "OBS_VALUE": "policy_rate"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["policy_rate"] = pd.to_numeric(df["policy_rate"], errors="coerce")
    return df.dropna().sort_values("date").drop_duplicates("date").reset_index(drop=True)


def fetch_macro_series(session: requests.Session, spec: tuple[str, str, bool]) -> pd.DataFrame:
    """Load a FRED or BoC Valet macro series, optionally converting price index to YoY %."""
    source, series_id, to_yoy = spec
    if source == "fred":
        dest = RAW_DIR / "fred" / f"{series_id}.csv"
        _download_file(session, FRED_URL_TEMPLATE.format(series_id=series_id), dest)
        df = pd.read_csv(dest)
    elif source == "boc_valet":
        dest = RAW_DIR / "boc" / f"{series_id}.csv"
        _download_file(session, BOC_VALET_URL_TEMPLATE.format(series_id=series_id), dest)
        raw_lines = dest.read_text(encoding="utf-8").splitlines()
        obs_idx = next(
            (i for i, ln in enumerate(raw_lines) if ln.strip().startswith('"OBSERVATIONS"')),
            None,
        )
        if obs_idx is None:
            raise ValueError(f"Could not find OBSERVATIONS section in BoC Valet CSV {dest}")
        df = pd.read_csv(dest, skiprows=obs_idx + 1)
    else:
        raise ValueError(f"Unknown macro source: {source}")

    df = df.iloc[:, :2].copy()
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna().sort_values("date").drop_duplicates("date").reset_index(drop=True)

    if to_yoy:
        df["value"] = df["value"].pct_change(12) * 100.0
        df = df.dropna().reset_index(drop=True)
    return df


def load_fed_statements(session: requests.Session) -> pd.DataFrame:
    """Load genuine FOMC rate-decision statements from vtasca/fomc-statements-minutes."""
    dest = RAW_DIR / "fomc" / "fomc_raw.csv"
    _download_file(session, HF_FOMC_CSV_URL, dest)
    raw = pd.read_csv(dest, encoding="utf-8")
    sub = raw[raw["Type"].astype(str).str.lower().str.strip() == "statement"].copy()

    df = pd.DataFrame(
        {
            "doc_date": pd.to_datetime(sub["Release Date"], errors="coerce"),
            "central_bank": "Fed",
            "doc_type": "statement",
            "text": sub["Text"].map(clean_text),
        }
    ).dropna(subset=["doc_date"])

    df = df[~df["doc_date"].dt.strftime("%Y-%m-%d").isin(NON_RATE_FOMC_DATES)]
    df = df[
        (df["doc_date"] >= RATE_ANCHOR_DATE)
        & (df["doc_date"] <= END_DATE)
        & (df["text"].str.len() > 0)
    ]
    return df.drop_duplicates("doc_date").sort_values("doc_date").reset_index(drop=True)


def _is_boc_rate_decision_url(url: str) -> bool:
    """Select BoC scheduled FAD and emergency rate-decision press release URLs."""
    slug = url.rstrip("/").split("/")[-1]
    excluded = (
        "interest-rate-announcement-",
        "fad-announcement-release-mpr",
        "minimum-bid-rate",
        "debt-strategy",
        "monetary-policy-report",
        "summary-of-comments",
        "schedule-",
        "speech",
        "remarks",
        "opening-statement",
        "multimedia",
        "release-dates-",
        "bank-canadas-target-overnight-interest-rate",
        "change-bank-canada-interest-rate-spread",
        "announces-changes-to-its-operations",
        "lower-target-settlement-balances",
        "press-conference",
        "mpr-",
    )
    if any(tok in slug for tok in excluded):
        return False
    if slug.startswith("fad-press-release-") or slug == "press-release-2020-03-27":
        return True
    included = (
        "overnight-rate",
        "bank-rate",
        "key-policy",
        "coordinated-interest-rate-reductions",
        "bank-canada-keeps",
        "bank-of-canada-keeps",
        "bank-of-canada-lowers",
        "bank-of-canada-raises",
        "bank-canada-raises",
        "bank-canada-lowers",
        "maintains-overnight",
    )
    return any(tok in slug for tok in included)


def load_boc_statements(session: requests.Session) -> pd.DataFrame:
    """Scrape and cache BoC rate-decision press releases (2000-12 to 2026-10-28) via WP sitemaps."""
    cache_path = RAW_DIR / "boc" / "boc_statements.csv"
    if not cache_path.exists():
        ns = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}
        idx_resp = session.get(BOC_SITEMAP_INDEX_URL, headers=HTTP_HEADERS, timeout=30)
        idx_resp.raise_for_status()
        post_sitemaps = [
            el.text
            for el in ET.fromstring(idx_resp.content).findall(".//s:loc", ns)
            if el.text and "wp-sitemap-posts-post-" in el.text
        ]
        candidate_urls = []
        for sm_url in post_sitemaps:
            sm_resp = session.get(sm_url, headers=HTTP_HEADERS, timeout=30)
            sm_resp.raise_for_status()
            for el in ET.fromstring(sm_resp.content).findall(".//s:loc", ns):
                if el.text and _is_boc_rate_decision_url(el.text):
                    m = re.search(r"/(\d{4})/(\d{2})/", el.text)
                    if m and f"{m.group(1)}-{m.group(2)}-01" >= "2000-12-01":
                        candidate_urls.append(el.text)

        rows = []
        for url in sorted(set(candidate_urls)):
            resp = session.get(url, headers=HTTP_HEADERS, timeout=30)
            resp.raise_for_status()
            pub_date = _extract_boc_meta_date(resp.text)
            text = _extract_boc_body(resp.text)
            if pub_date and text:
                rows.append({"doc_date": pub_date, "url": url, "text": text})

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(cache_path, index=False, quoting=csv.QUOTE_ALL)

    raw = pd.read_csv(cache_path)
    df = pd.DataFrame(
        {
            "doc_date": pd.to_datetime(raw["doc_date"], errors="coerce"),
            "central_bank": "BoC",
            "doc_type": "statement",
            "text": raw["text"].map(clean_text),
        }
    ).dropna(subset=["doc_date"])

    df = df[
        (df["doc_date"] >= RATE_ANCHOR_DATE)
        & (df["doc_date"] <= END_DATE)
        & (df["text"].str.len() > 0)
    ]
    return df.drop_duplicates("doc_date").sort_values("doc_date").reset_index(drop=True)


def load_all_speeches(session: requests.Session) -> dict[str, pd.DataFrame]:
    """Load BoC & Fed speeches from aufklarer (<=2025) plus 2026 official websites."""
    # 1. Historical speeches (2000-12 to 2025-12) from aufklarer parquet
    pq_path = _download_file(
        session,
        HF_AUFKLARER_PARQUET_URL,
        RAW_DIR / "aufklarer" / "documents_annotated.parquet",
        timeout=120,
    )
    auf = pd.read_parquet(
        pq_path, columns=["central_bank", "doc_type", "meeting_date", "text"]
    )
    auf = auf[
        (auf["doc_type"] == "speech") & (auf["central_bank"].isin(["boc", "fed"]))
    ].copy()
    auf["doc_date"] = pd.to_datetime(auf["meeting_date"], errors="coerce")
    auf["central_bank"] = auf["central_bank"].map({"boc": "BoC", "fed": "Fed"})
    auf["text"] = auf["text"].map(clean_text)
    auf = auf[
        (auf["doc_date"] >= RATE_ANCHOR_DATE)
        & (auf["doc_date"] <= "2025-12-31")
        & (auf["text"].str.len() > 0)
    ][["doc_date", "central_bank", "doc_type", "text"]]

    # 2. 2026 Fed speeches from federalreserve.gov JSON + HTML
    fed_2026_cache = RAW_DIR / "fed" / "fed_speeches_2026.csv"
    if not fed_2026_cache.exists():
        resp = session.get(FED_SPEECHES_JSON_URL, headers=HTTP_HEADERS, timeout=30)
        resp.raise_for_status()
        entries = json.loads(resp.content.decode("utf-8-sig"))
        rows = []
        for item in entries:
            date_str = item.get("d", "").split(" ")[0]
            try:
                dt = datetime.strptime(date_str, "%m/%d/%Y")
            except ValueError:
                continue
            if not (datetime(2026, 1, 1) <= dt <= datetime.strptime(END_DATE, "%Y-%m-%d")):
                continue
            link = item.get("l", "")
            if not link:
                continue
            full_url = f"https://www.federalreserve.gov{link}"
            sp_resp = session.get(full_url, headers=HTTP_HEADERS, timeout=30)
            if not sp_resp.ok:
                continue
            body = _extract_fed_speech_body(sp_resp.text)
            if body:
                rows.append({"doc_date": dt.strftime("%Y-%m-%d"), "url": full_url, "text": body})
        fed_2026_cache.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(fed_2026_cache, index=False, quoting=csv.QUOTE_ALL)

    fed_2026_raw = pd.read_csv(fed_2026_cache)
    fed_2026 = pd.DataFrame(
        {
            "doc_date": pd.to_datetime(fed_2026_raw["doc_date"], errors="coerce"),
            "central_bank": "Fed",
            "doc_type": "speech",
            "text": fed_2026_raw["text"].map(clean_text),
        }
    ).dropna(subset=["doc_date"])

    # 3. 2026 BoC speeches from bankofcanada.ca/content_type/speeches/page/{1..N}/
    boc_2026_cache = RAW_DIR / "boc" / "boc_speeches_2026.csv"
    if not boc_2026_cache.exists():
        rows = []
        seen_urls: set[str] = set()
        for page in range(1, 15):
            list_resp = session.get(
                BOC_SPEECHES_PAGE_URL.format(page=page), headers=HTTP_HEADERS, timeout=30
            )
            if not list_resp.ok:
                break
            dates = re.findall(r"<span class=['\"]media-date[^'\"]*['\"]>(.*?)</span>", list_resp.text)
            items = re.findall(
                r'<h3[^>]*class="[^"]*media-heading[^"]*"[^>]*>.*?href="([^"]+)"',
                list_resp.text,
                re.S,
            )
            if not items:
                break
            reached_pre_2026 = False
            for idx, href in enumerate(items):
                if idx < len(dates):
                    try:
                        parsed_dt = datetime.strptime(clean_text(dates[idx]), "%B %d, %Y")
                        if parsed_dt.year < 2026:
                            reached_pre_2026 = True
                            continue
                        if parsed_dt > datetime.strptime(END_DATE, "%Y-%m-%d"):
                            continue
                    except ValueError:
                        pass
                if "/multimedia/" in href or href in seen_urls:
                    continue
                seen_urls.add(href)
                sp_resp = session.get(href, headers=HTTP_HEADERS, timeout=30)
                if not sp_resp.ok:
                    continue
                pub_date = _extract_boc_meta_date(sp_resp.text)
                body = _extract_boc_body(sp_resp.text)
                if pub_date and "2026-01-01" <= pub_date <= END_DATE and body:
                    rows.append({"doc_date": pub_date, "url": href, "text": body})
            if reached_pre_2026:
                break
        boc_2026_cache.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(boc_2026_cache, index=False, quoting=csv.QUOTE_ALL)

    boc_2026_raw = pd.read_csv(boc_2026_cache)
    boc_2026 = pd.DataFrame(
        {
            "doc_date": pd.to_datetime(boc_2026_raw["doc_date"], errors="coerce"),
            "central_bank": "BoC",
            "doc_type": "speech",
            "text": boc_2026_raw["text"].map(clean_text),
        }
    ).dropna(subset=["doc_date"])

    all_speeches = pd.concat([auf, fed_2026, boc_2026], ignore_index=True)
    all_speeches = all_speeches[all_speeches["text"].str.len() > 0].copy()
    all_speeches["dedup_key"] = all_speeches["text"].str[:200]
    all_speeches = all_speeches.drop_duplicates(["central_bank", "doc_date", "dedup_key"]).drop(
        columns=["dedup_key"]
    )
    return {
        bank: grp.sort_values("doc_date").reset_index(drop=True)
        for bank, grp in all_speeches.groupby("central_bank")
    }


# =============================================================================
# 4. TARGET LABELING, TREND FEATURES & LEAK-FREE ALIGNMENT
# =============================================================================
def build_targets(
    statements_by_bank: dict[str, pd.DataFrame],
    bis_rates_by_bank: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Build the 3-class + continuous bps target table from exact meeting dates and BIS daily rates.

    Uses lookup_date = min(decision_date_i + 3d, decision_date_{i+1} - 1d) to defeat the d+1
    effective-date shift in BIS WS_CBPOL while preventing overshoot past the next meeting.
    """
    parts = []
    for bank in ("BoC", "Fed"):
        sched = (
            statements_by_bank[bank][["doc_date"]]
            .rename(columns={"doc_date": "date"})
            .drop_duplicates("date")
            .sort_values("date")
            .reset_index(drop=True)
        )
        sched["central_bank"] = bank

        bis = bis_rates_by_bank[bank].sort_values("date").reset_index(drop=True)
        next_dec = sched["date"].shift(-1)
        three_days = sched["date"] + pd.Timedelta(days=3)
        capped_next = next_dec - pd.Timedelta(days=1)
        sched["lookup_date"] = three_days.where(capped_next.isna() | (three_days <= capped_next), capped_next)

        merged = pd.merge_asof(
            sched.sort_values("lookup_date"),
            bis.rename(columns={"date": "bis_date"}),
            left_on="lookup_date",
            right_on="bis_date",
            direction="backward",
        ).sort_values("date").reset_index(drop=True)

        merged["prev_date"] = merged["date"].shift(1)
        merged["prev_rate"] = merged["policy_rate"].shift(1)
        merged["days_since_prev"] = (merged["date"] - merged["prev_date"]).dt.days
        merged["rate_diff"] = merged["policy_rate"] - merged["prev_rate"]
        merged["rate_change_bps"] = (merged["rate_diff"] * 100.0).round(2)

        def classify(diff: float) -> str:
            if diff > RATE_CHANGE_EPS:
                return "increase"
            if diff < -RATE_CHANGE_EPS:
                return "decrease"
            return "maintain"

        merged = merged.dropna(subset=["prev_rate", "rate_diff"]).copy()
        merged["target"] = merged["rate_diff"].map(classify)
        merged["target_id"] = merged["target"].map(TARGET_MAP)

        # Restrict to [START_DATE, END_DATE] after computing Jan 2001 prev_rate from Dec 2000 anchor.
        win = merged[(merged["date"] >= START_DATE) & (merged["date"] <= END_DATE)].copy()

        # Assertion 1: annual decision counts (>= 8 for 2001-2025, 7 for 2026 through Oct 28).
        yr_counts = win["date"].dt.year.value_counts().to_dict()
        for yr in range(2001, 2026):
            assert yr_counts.get(yr, 0) >= 8, f"{bank} year {yr} only has {yr_counts.get(yr, 0)} decisions"
        assert yr_counts.get(2026, 0) == 7, f"{bank} 2026 expected 7 decisions, got {yr_counts.get(2026, 0)}"

        # Assertion 2: 100% of BIS daily rate changes (>= START_DATE..END_DATE) fall within [0, 3] days of a decision.
        bis_diff = bis["policy_rate"].diff().abs()
        bis_changes = bis[
            (bis["date"] >= START_DATE) & (bis["date"] <= END_DATE) & (bis_diff > RATE_CHANGE_EPS)
        ]
        dec_dates = win["date"].tolist()
        for chg_date in bis_changes["date"]:
            matched = any(0 <= (chg_date - dd).days <= 3 for dd in dec_dates)
            assert matched, f"Unmatched BIS {bank} rate change on {chg_date.date()}"

        parts.append(win.drop(columns=["lookup_date", "bis_date", "rate_diff"]))

    out = pd.concat(parts, ignore_index=True).sort_values(["date", "central_bank"]).reset_index(drop=True)
    out["days_since_prev"] = out["days_since_prev"].astype(int)
    return out


def add_trend_features(series_df: pd.DataFrame, factor: str) -> tuple[pd.DataFrame, list[str]]:
    """Compute 6 trend features per macro series before merging."""
    s = series_df.copy()
    is_quarterly = factor in QUARTERLY_FACTORS
    is_index = factor in INDEX_FACTORS
    p_short, p_year, p_roll = (2, 4, 4) if is_quarterly else (3, 12, 6)
    unit = "q" if is_quarterly else "m"

    def change(col: pd.Series, periods: int) -> pd.Series:
        return col.pct_change(periods) * 100.0 if is_index else col.diff(periods)

    c1 = f"{factor}_chg_1{unit}"
    c_short = f"{factor}_chg_{p_short}{unit}"
    c_year = f"{factor}_chg_{p_year}{unit}"
    c_roll = f"{factor}_roll{p_roll}{unit}_mean"
    c_gap = f"{factor}_vs_roll{p_roll}{unit}"

    s[c1] = change(s[factor], 1)
    s[c_short] = change(s[factor], p_short)
    s[c_year] = change(s[factor], p_year)
    s[c_roll] = s[factor].rolling(window=p_roll, min_periods=2).mean()
    s[c_gap] = s[factor] - s[c_roll]
    return s, [factor, c1, c_short, c_year, c_roll, c_gap]


def attach_macro_factor(
    session: requests.Session,
    base_df: pd.DataFrame,
    factor: str,
    series_map: dict[str, tuple[str, str, bool]],
) -> tuple[pd.DataFrame, list[str]]:
    """Align one macro factor to every decision date with uniform 2m/6m calendar lags."""
    lag_months = QUARTERLY_LAG_MONTHS if factor in QUARTERLY_FACTORS else MONTHLY_LAG_MONTHS
    parts, feat_cols = [], []

    for bank, grp in base_df.groupby("central_bank"):
        s = fetch_macro_series(session, series_map[bank]).rename(columns={"date": "obs_date", "value": factor})
        s, feat_cols = add_trend_features(s, factor)
        s["available_date"] = s["obs_date"].apply(lambda d: d + pd.DateOffset(months=lag_months))

        merged = pd.merge_asof(
            grp.sort_values("date"),
            s[["obs_date", "available_date"] + feat_cols].sort_values("available_date"),
            left_on="date",
            right_on="available_date",
            direction="backward",
        )

        valid = merged.dropna(subset=["obs_date"])
        assert (valid["obs_date"] < valid["date"]).all(), f"obs_date look-ahead in {factor} ({bank})"
        assert (valid["available_date"] <= valid["date"]).all(), f"available_date look-ahead in {factor} ({bank})"
        parts.append(merged.drop(columns=["obs_date", "available_date"]))

    aligned = pd.concat(parts, ignore_index=True).sort_values(["date", "central_bank"]).reset_index(drop=True)
    return aligned, feat_cols


def align_communications(base_df: pd.DataFrame, docs_df: pd.DataFrame, bank: str) -> pd.DataFrame:
    """
    Align statements and speeches strictly forward onto the NEXT policy decision:
      prev_date <= doc_date < decision_date (allow_exact_matches=False).
    """
    bank_dec = (
        base_df[base_df["central_bank"] == bank]
        .sort_values("date")
        .rename(columns={"date": "decision_date"})
    )
    merged = pd.merge_asof(
        docs_df.sort_values("doc_date"),
        bank_dec[["decision_date", "prev_date", "target", "target_id", "rate_change_bps"]],
        left_on="doc_date",
        right_on="decision_date",
        direction="forward",
        allow_exact_matches=False,
    )
    merged = merged.dropna(subset=["decision_date"])
    merged = merged[merged["doc_date"] >= merged["prev_date"]]

    assert (merged["doc_date"] < merged["decision_date"]).all(), f"Look-ahead bias in {bank} comms"
    assert (merged["doc_date"] >= merged["prev_date"]).all(), f"Window violation in {bank} comms"

    cols = [
        "decision_date",
        "central_bank",
        "doc_date",
        "doc_type",
        "target",
        "target_id",
        "rate_change_bps",
        "text",
    ]
    return merged[cols].sort_values(["decision_date", "doc_date", "doc_type"]).reset_index(drop=True)


# =============================================================================
# 5. MAIN PIPELINE
# =============================================================================
def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    core_cols = [
        "date",
        "central_bank",
        "prev_rate",
        "days_since_prev",
        "policy_rate",
        "rate_change_bps",
        "target",
        "target_id",
    ]

    with requests.Session() as session:
        print("1/4 Loading BIS daily policy rates & BoC/Fed decision statements...")
        bis_rates = {cc_name: fetch_bis_daily_rates(session, cc) for cc_name, cc in [("BoC", "CA"), ("Fed", "US")]}
        statements = {
            "BoC": load_boc_statements(session),
            "Fed": load_fed_statements(session),
        }
        base = build_targets(statements, bis_rates)
        print(f"    Base rows: {len(base)} | Banks: {base['central_bank'].value_counts().to_dict()}")
        print(f"    Class balance: {base['target'].value_counts().to_dict()}")

        print("2/4 Fetching & aligning macro factors (+2m monthly / +6m quarterly lags)...")
        composite = base.copy()
        all_macro_cols: list[str] = []
        for factor, series_map in MACRO_SERIES.items():
            factor_df, feat_cols = attach_macro_factor(session, base, factor, series_map)
            factor_clean = factor_df[core_cols + feat_cols]
            assert not factor_clean.isna().any().any(), f"NaNs found in factor_{factor}.csv"

            out_path = PROCESSED_DIR / f"factor_{factor}.csv"
            factor_clean.to_csv(out_path, index=False)
            composite[feat_cols] = factor_df[feat_cols].values
            all_macro_cols.extend(feat_cols)

            lag_label = f"+{QUARTERLY_LAG_MONTHS}m" if factor in QUARTERLY_FACTORS else f"+{MONTHLY_LAG_MONTHS}m"
            print(f"    Saved {out_path.name} ({len(factor_clean)} rows, {len(feat_cols)} features, lag={lag_label})")

        print("3/4 Loading & aligning BoC/Fed statements + speeches (prev_date <= doc_date < decision_date)...")
        speeches = load_all_speeches(session)
        comms_outputs: dict[str, pd.DataFrame] = {}
        for bank in ("BoC", "Fed"):
            combined_docs = pd.concat([statements[bank], speeches[bank]], ignore_index=True)
            aligned = align_communications(base, combined_docs, bank)
            out_path = PROCESSED_DIR / f"factor_communications_{bank.lower()}.csv"
            aligned.to_csv(out_path, index=False, quoting=csv.QUOTE_ALL)
            comms_outputs[bank] = aligned
            counts_by_type = aligned["doc_type"].value_counts().to_dict()
            print(f"    Saved {out_path.name} ({len(aligned)} rows: {counts_by_type})")

        print("4/4 Writing composite_dataset.csv...")
        all_comms = pd.concat(list(comms_outputs.values()), ignore_index=True)
        stmt_counts = (
            all_comms[all_comms["doc_type"] == "statement"]
            .groupby(["decision_date", "central_bank"])
            .size()
            .rename("statement_count")
        )
        speech_counts = (
            all_comms[all_comms["doc_type"] == "speech"]
            .groupby(["decision_date", "central_bank"])
            .size()
            .rename("speech_count")
        )
        counts_df = pd.concat([stmt_counts, speech_counts], axis=1).fillna(0).astype(int).reset_index()

        composite = composite.merge(
            counts_df,
            left_on=["date", "central_bank"],
            right_on=["decision_date", "central_bank"],
            how="left",
        ).drop(columns=["decision_date"])
        for col in ("statement_count", "speech_count"):
            composite[col] = composite[col].fillna(0).astype(int)
        composite["comms_count"] = composite["statement_count"] + composite["speech_count"]

        final_cols = core_cols + all_macro_cols + ["statement_count", "speech_count", "comms_count"]
        composite_clean = composite[final_cols]
        assert not composite_clean.isna().any().any(), "NaNs found in composite_dataset.csv"

        comp_path = PROCESSED_DIR / "composite_dataset.csv"
        composite_clean.to_csv(comp_path, index=False)
        print(f"    Saved {comp_path.name} ({len(composite_clean)} rows, {len(all_macro_cols)} macro features)")


if __name__ == "__main__":
    main()
