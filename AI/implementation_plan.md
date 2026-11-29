# Implementation Plan: Next-Meeting 3-Class Leak-Free Datasets & Confirmed Modeling Blueprint (2001–2026)

## Goal Description
Refactor [build_datasets.py](file:///home/jko/SFU/CMPT419/fproj/build_datasets.py) (Stage 1 execution scope) to generate clean, verified, strictly leak-free datasets for debt-securities analysts and loan makers predicting the **next policy decision** (~6–7 weeks ahead) of the Bank of Canada (BoC) and Federal Reserve (Fed) from **January 2001 through October 28, 2026**:
- **Single next-meeting horizon:** Real-world **8x/year (+ emergency meeting)** decision schedule replacing Kaggle's monthly CSV.
- **3-class directional target + magnitude:** `decrease (0)`, `maintain (1)`, `increase (2)`, plus continuous `rate_change_bps` (`(policy_rate - prev_rate) * 100`).
- **Simple uniform 2-tier publication lag:** `+2 months` monthly, `+6 months` quarterly (from period start), guaranteeing zero look-ahead bias without per-indicator lag variation.
- **Live unbroken macro & communications data:** Replaces discontinued OECD CPI (`CPIAUCNS` for US; BoC Valet `V41690973` for Canada) and builds symmetric BoC & Fed statements + speeches through October 2026 tailored to your confirmed `RoBERTa` + pooled walk-forward composite architecture.

---

## User Review Required

> [!IMPORTANT]
> **Verified Upstream Fixes & Scope**
> 1. **Kaggle monthly CSV replaced by BIS daily rates (`WS_CBPOL`):** [global_central_bank_rates_1945_2026.csv](file:///home/jko/SFU/CMPT419/fproj/data/raw/kaggle/global_central_bank_rates_1945_2026.csv) only provides 1st-of-month snapshots and ends `2026-02-01`. We replace it with `BIS WS_CBPOL` daily series (`D.CA` and `D.US`, verified live through `2026-11-23`/`2026-11-24`).
> 2. **Effective-date `d+1` offset guardrail:** Both `BIS WS_CBPOL` and central-bank daily series often record rate changes on **`decision_date + 1 business day`**. Resolving each meeting's post-decision rate at `min(decision_date_i + 3d, decision_date_{i+1} - 1d)` avoids shifting targets by one meeting.
> 3. **Discontinued OECD CPI replaced with exact live equivalents:** [CPALTT01CAM659N.csv](file:///home/jko/SFU/CMPT419/fproj/data/raw/fred/CPALTT01CAM659N.csv) and [CPALTT01USM659N.csv](file:///home/jko/SFU/CMPT419/fproj/data/raw/fred/CPALTT01USM659N.csv) stopped in spring 2025. We use **FRED `CPIAUCNS` YoY %** (US, `0.99999999999996` corr) and **BoC Valet `V41690973` YoY %** (Canada, `0.99999999999998` corr).
> 4. **Stage 1 Execution Scope:** Upon approval, we will **only modify [build_datasets.py](file:///home/jko/SFU/CMPT419/fproj/build_datasets.py)**, cache fetched raw artifacts cleanly under `data/raw/`, and regenerate/verify `data/processed/*.csv` (requiring zero new `pip` installs in `./venv`). Modeling scripts (Stage 2/3) will be planned and implemented separately after the datasets are verified.

---

## Confirmed End-to-End Architecture & Data Presentation

```
Stage 1: build_datasets.py (Current Execution Scope)
  ├─► BIS Daily Policy Rates (D.CA, D.US) + BoC/Fed Decision Dates (2000-12 .. 2026-10-28)
  ├─► 6 Macro Factors (+2m monthly / +6m quarterly lag, 6 trends each = 36 cols)
  └─► Symmetric Comms (prior decision statement + inter-meeting speeches, doc_date < decision_date)
        │
        ▼
  data/processed/
  ├─► 6 × factor_<macro>.csv ───────────────► Independent Single-Factor Baselines
  ├─► factor_communications_{boc,fed}.csv ──► Pretrained FOMC-RoBERTa [p_dovish, p_neutral, p_hawkish]
  │                                             └─► Aggregate separately by (date, central_bank, doc_type)
  │                                                 into statement_* & speech_* stance features
  └─► composite_dataset.csv (+ RoBERTa) ────► Pooled BoC+Fed Model (expanding walk-forward CV)
                                                ├─► Classifier → [P(decrease), P(maintain), P(increase)]
                                                └─► Parallel Regressor → continuous rate_change_bps
                                                    (evaluated pooled + per-bank breakdown)
```

### How Confirmed Downstream Modeling Requirements Shape Stage 1 Datasets
- **Separate `statement` vs `speech` RoBERTa aggregation:** `factor_communications_boc.csv` and `factor_communications_fed.csv` explicitly tag `doc_type` (`"statement"` or `"speech"`), while `composite_dataset.csv` provides `statement_count`, `speech_count`, and `comms_count`. Stage 2 will score each document chunk-by-chunk using pretrained central-bank RoBERTa (`FOMC-RoBERTa`) and left-join separate `stmt_p_*` and `speech_p_*` features onto `composite_dataset.csv` on `(date, central_bank)`.
- **Pooled training + per-bank breakdown:** Every processed table retains `central_bank` (`"BoC"` / `"Fed"`) alongside symmetrical features so models train pooled (~425+ meetings) and report pooled + BoC + Fed evaluation metrics.
- **Expanding-window walk-forward CV:** All tables are strictly sorted chronologically by `date` (`YYYY-MM-DD`) with zero look-ahead bias across macro lags (`obs_date` lagged `+2m`/`+6m`) or communication windows (`prev_date <= doc_date < decision_date`).
- **Probabilistic 3-class + continuous magnitude (`bps`):** Every macro & composite CSV retains both classification (`target`, `target_id` in `{0, 1, 2}`) and regression (`rate_change_bps`, `policy_rate`) targets alongside leak-free pre-meeting inputs (`prev_rate`, `days_since_prev`, 36 macro trends, and comms counts).

---

## Proposed Changes

### Data Pipeline

#### [MODIFY] [build_datasets.py](file:///home/jko/SFU/CMPT419/fproj/build_datasets.py)

Refactor [build_datasets.py](file:///home/jko/SFU/CMPT419/fproj/build_datasets.py) using only existing `./venv` packages and Python stdlib (`html.parser`, `xml.etree.ElementTree`, `json`, `re`):

1. **Configuration & Schema**
   - `START_DATE = "2001-01-01"`, `END_DATE = "2026-10-31"`, `RATE_ANCHOR_DATE = "2000-12-01"`.
   - `MONTHLY_LAG_MONTHS = 2`, `QUARTERLY_LAG_MONTHS = 6`.
   - `TARGET_MAP = {"decrease": 0, "maintain": 1, "increase": 2}` (removing `ROLLING_MEDIAN_WINDOW`).
   - `core_cols = ["date", "central_bank", "prev_rate", "days_since_prev", "policy_rate", "rate_change_bps", "target", "target_id"]`.
     *(Only `prev_rate` and `days_since_prev` are pre-decision inputs; `policy_rate`, `rate_change_bps`, `target`, and `target_id` are post-decision targets.)*

2. **Authoritative Policy Rate & Decision Schedule Loaders (`2000-12` to `2026-10-28`)**
   - `fetch_bis_daily_rates(country_code)`: Download/cache `BIS WS_CBPOL` daily CSV (`D.CA`, `D.US`) to `data/raw/bis/WS_CBPOL_D_{CA|US}.csv`.
   - `load_fed_statements()`: Read `data/raw/fomc/fomc_raw.csv` (or Hugging Face `vtasca/fomc-statements-minutes`), keep `Type == "Statement"`, exclude the `2019-10-11` non-rate reserve-management notice, normalize `Release Date` (fixing `2007–2009` 1-day `Date` offsets), and filter `>= 2000-12-01`.
   - `load_boc_statements()`: Fetch/cache BoC WordPress post sitemaps (`wp-sitemap-posts-post-{1..5}.xml`), select all FAD & emergency decision press releases (`2000-12` to `2026-10-28`), extract `<meta name="publication_date">` and body text via stdlib `HTMLParser`, and cache to `data/raw/boc/boc_statements.csv`.
   - `build_targets(statements_df, bis_rates)`:
     - Resolve each meeting's post-decision rate via `bis_rates.asof(min(d_i + 3d, d_{i+1} - 1d))`.
     - Assert 100% of daily rate changes in `BIS D.CA` and `BIS D.US` (`2001-01-01` to `2026-10-31`) fall on a decision row within `[0, 3]` days and every year `2001–2025` has `>= 8` decisions per bank (`7` in `2026` through Oct 28).
     - Compute `prev_rate`, `days_since_prev`, `rate_change_bps`, `target`, and `target_id`, then filter `date` to `[START_DATE, END_DATE]`.

3. **Fresh Macro Factors & Strict 2-Tier Lag Alignment**
   - Refresh `data/raw/fred/*.csv` when stale/missing so non-CPI series extend through `2026-04..2026-10`.
   - Replace CPI loader:
     - `Fed`: FRED `CPIAUCNS` (`data/raw/fred/CPIAUCNS.csv`) -> `pct_change(12) * 100` YoY %.
     - `BoC`: BoC Valet `V41690973` (`data/raw/boc/V41690973.csv`) -> `pct_change(12) * 100` YoY %.
   - Compute 6 trend features per factor (`level`, `chg_1p`, `chg_short`, `chg_1y`, `roll_mean`, `vs_roll_mean`) and align via `attach_macro_factor()` using `lag_months = QUARTERLY_LAG_MONTHS if factor in QUARTERLY_FACTORS else MONTHLY_LAG_MONTHS`, asserting `(valid["obs_date"] < valid["date"]).all()` and `(valid["available_date"] <= valid["date"]).all()`.
   - Write `data/processed/factor_<macro>.csv` for each of the 6 factors.

4. **Symmetric Communications Alignment (Statements + Speeches through `2026-10-28`)**
   - Load speeches (`2000-12` to `2025-12`) from `aufklarer/central-bank-communications` (`documents` config, `doc_type == "speech"` for `boc` and `fed`), supplemented by:
     - `2026` Fed speeches via `https://www.federalreserve.gov/json/ne-speeches.json` + stdlib `HTMLParser` -> `data/raw/fed/fed_speeches_2026.csv`.
     - `2026` BoC speeches via `https://www.bankofcanada.ca/content_type/speeches/page/{1..N}/` -> `data/raw/boc/boc_speeches_2026.csv`.
   - Combine policy statements (`doc_type = "statement"`) and speeches (`doc_type = "speech"`) per bank, deduplicate, align strictly forward (`prev_date <= doc_date < decision_date`, `allow_exact_matches=False`), and write `factor_communications_boc.csv` and `factor_communications_fed.csv` (`decision_date`, `central_bank`, `doc_date`, `doc_type`, `target`, `target_id`, `rate_change_bps`, `text`) with `csv.QUOTE_ALL`.
   - Write `data/processed/composite_dataset.csv` with `core_cols`, 36 macro trend features, `statement_count`, `speech_count`, and `comms_count`.

---

## Verification Plan

### Automated Verification
1. Execute the data pipeline:
   ```bash
   ./venv/bin/python build_datasets.py
   ```
2. Run a full verification script in `./venv/bin/python` asserting:
   - **Schedule & BIS Parity:** `>= 8` decisions/year (`2001–2025`) and `7` (`2026` through `2026-10-28`) for both BoC and Fed; zero uncaptured `BIS WS_CBPOL` daily rate changes.
   - **3-Class & Magnitude Integrity:** `target` strictly in `{"decrease", "maintain", "increase"}`, `target_id` in `{0, 1, 2}`, and `rate_change_bps` signs match `target` 100%.
   - **Zero Look-Ahead Bias & Completeness:** Zero `NaN`s across all 36 macro features through `2026-10-28`; every macro `obs_date < decision_date` and `available_date <= decision_date`; every communication row satisfies `prev_date <= doc_date < decision_date`, includes both `"statement"` and `"speech"` rows through 2026, and round-trips cleanly via `pd.read_csv`.

### Manual Verification
- Spot-check pivotal historical dates (`2008-10-08`, `2020-03`, `2022-03`–`2023-07`, `2024-06`/`2024-09`, and `2026-10-28`) in `composite_dataset.csv` and `factor_communications_{boc,fed}.csv` against public BoC/Fed records.
