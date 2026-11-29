# Project Handoff: BoC & Fed Interest Rate Decision Forecasting

**Last Updated:** 2026-11-29  
**Workspace Root:** `/home/jko/SFU/CMPT419/fproj`  
**Implementation Plan Reference:** `/home/jko/.gemini/antigravity-cli/brain/57111320-3625-4750-a56f-9b4dc76160e8/implementation_plan.md`

---

## 1. Current Workspace State & Completed Work

### What Has Been Completed
1. **Codebase & Data Audit:** Inspected [AI/outline.md](AI/outline.md), [build_datasets.py](build_datasets.py), all raw caches under `data/raw/`, and all processed CSVs under `data/processed/`.
2. **Professor Feedback Integration:** Reviewed the `Project_Outline-_Group_Money_.pdf` grading rubric (`84.00 / 100.00`) and resolved open methodological questions with the user (scenario motivation, encoder-to-classifier connection, regression/probabilistic outputs, single next-meeting prediction horizon, and literature extensions).
3. **Live Upstream Data Verification:** Verified live endpoints, schema parity, date coverage, and real-time publication lags across BIS, FRED, ALFRED, Bank of Canada Valet/sitemaps, Federal Reserve speeches JSON, and Hugging Face (`aufklarer/central-bank-communications`).
4. **Architecture & Implementation Plan Finalized:** All Stage 1 dataset specifications and Stage 2/3 modeling decisions are locked in and documented in `implementation_plan.md`.

### Current On-Disk State (Unmodified Since 2026-11-20)
- **No source files or processed CSVs have been modified yet.** Stage 1 changes to [build_datasets.py](build_datasets.py) are planned and ready to implement upon go-ahead.
- Current `data/processed/composite_dataset.csv` still reflects the legacy pipeline: `576` monthly rows (`2000-01-01` to `2023-12-01`, `288` BoC + `288` Fed), 4 classes (`maintain_high`: 248, `maintain_low`: 201, `increase`: 76, `decrease`: 51).
- `.gitignore` excludes `venv/` and `data/raw/`.
- `./venv/bin/python` (Python 3.11) currently has: `pandas 3.1.1`, `numpy 2.4.6`, `datasets 5.2.0`, `kagglehub 1.0.3`, `requests 2.34.2`.
  - **Missing from `./venv`:** `scikit-learn`, `xgboost`, `transformers`, `torch`, `bs4`, `lxml`.
  - Stage 1 (`build_datasets.py`) requires **no new packages** (uses Python stdlib `html.parser`, `xml.etree.ElementTree`, `json`, `re`).

### Critical Upstream Bugs/Gaps Discovered (Must Handle in Stage 1)
1. **Stale Kaggle monthly rates:** `data/raw/kaggle/global_central_bank_rates_1945_2026.csv` only contains 1st-of-month snapshots and ends `2026-02-01`.
2. **`d+1` effective-date trap in daily policy rate feeds:** Verified empirically on `BIS WS_CBPOL` (`D.CA`, `D.US`), BoC Valet `V39079`, and FRED `DFEDTARU` that policy rate changes frequently appear on **`decision_date + 1 business day`** (while early-2000s rows sometimes update on `decision_date` itself). Looking up `bis_rates.asof(decision_date)` directly would shift targets by one meeting; use `bis_rates.asof(min(decision_date_i + 3d, decision_date_{i+1} - 1d))`.
3. **Discontinued OECD CPI series on FRED:** `CPALTT01CAM659N` stopped `2025-03-01` and `CPALTT01USM659N` stopped `2025-04-01`. Verified exact live replacements:
   - **US CPI YoY %:** FRED `CPIAUCNS` `pct_change(12) * 100` (`0.99999999999996` corr with `CPALTT01USM659N`; `max_abs_diff = 5.35e-6`; runs through `2026-09`/`2026-10`).
   - **Canada CPI YoY %:** BoC Valet `V41690973` `pct_change(12) * 100` (`0.99999999999998` corr with `CPALTT01CAM659N`; `max_abs_diff = 8.47e-7`; runs through `2026-10-01`).
4. **Stale/asymmetric communications & non-rate FOMC statements:**
   - `data/raw/cbs/CBS_dataset_v1.0.csv` ends `2023-12-15` (BoC speeches only).
   - `data/raw/fomc/fomc_raw.csv` has 227 `Statement` rows (`2000-02-02` to `2026-10-28`), including 1 non-rate reserve-management statement (`2019-10-11`, `Date = 2019-10-04`) and minor 1-day `Date`-vs-`Release Date` offsets in 2007–2009 (`Release Date` + `BIS D.US` cross-check resolves them).
   - `aufklarer/central-bank-communications` (Hugging Face, updated `2026-11-28`) has `boc` & `fed` speeches through `2025-12` and BoC statements (`2009–2026` complete except missing `2010-03-02`, sparse `2001–2008`).
   - Bank of Canada WordPress sitemaps (`https://www.bankofcanada.ca/wp-sitemap-posts-post-{1..5}.xml`) cover **all** `2000–2026` BoC decision press releases (`<meta name="publication_date">`), and `bankofcanada.ca/content_type/speeches/page/{1..N}/` + `https://www.federalreserve.gov/json/ne-speeches.json` supply `2026` speeches through November 2026.
5. **ALFRED vintage history findings:** Only `CPIAUCNS` and `UNRATE` have `2001+` ALFRED vintages (the other 9 OECD/BIS FRED series return `HTTP 404` before ~2013/2014). ALFRED on `2026-10-28` confirmed real-world GDP availability lags ~6 months from quarter-start (`Q2 2026` on `2026-10-28`) and BIS housing lags ~9 months from quarter-start (`Q1 2026` on `2026-10-28`).

---

## 2. Locked-In Decisions & Target Architecture

### Financial Scenario & Objective
- **Use Case:** Debt-securities analysts and loan originators/makers pricing fixed-income instruments, duration risk, and loan spreads off central bank policy rates.
- **Horizon:** **Single next-meeting forecast** (~6–7 weeks ahead; no multi-meeting `h=2,3` or multi-year targets).
- **Primary Outputs:** Probabilistic 3-class forecast `[P(decrease), P(maintain), P(increase)]` plus predicted magnitude change (`rate_change_bps`), enabling expected-bps calculation, QWK, Macro-F1, Brier/Log-loss calibration, and asymmetric fixed-income cost evaluation.

### Stage 1 Dataset Design (`build_datasets.py`)
- **Date Window:** `START_DATE = "2001-01-01"` through `END_DATE = "2026-10-31"` (anchored from `2000-12-01` so the first 2001 decisions have `prev_rate`).
- **Decision Schedule (8x/yr + Emergency Meetings):**
  - Replace Kaggle with real-world BoC and Fed policy decision dates (`2000-12` to `2026-10-28`), including rare emergency/unscheduled decisions (e.g., 2001, 2008, Mar 2020).
  - Resolve policy rates from `BIS WS_CBPOL` daily CSV (`https://stats.bis.org/api/v1/data/BIS,WS_CBPOL,1.0/D.{CA|US}?startPeriod=2000-01-01&format=csv`, cached in `data/raw/bis/`).
  - Hard assertion: 100% of daily rate changes in `BIS D.CA` (73 changes `>= 2001`) and `BIS D.US` (72 changes `>= 2001`) must fall within `[decision_date, decision_date + 3d]` of a decision row, and every year `2001–2025` must have `>= 8` decisions per bank (`7` in `2026` through `2026-10-28`).
- **3-Class Target + Magnitude Columns:**
  - `TARGET_MAP = {"decrease": 0, "maintain": 1, "increase": 2}` (drops `maintain_high`, `maintain_low`, and `ROLLING_MEDIAN_WINDOW`).
  - `rate_change_bps = round((policy_rate - prev_rate) * 100, 2)`.
  - Pre-decision state inputs included in `core_cols`: `prev_rate`, `days_since_prev` (explicitly separated in docs from post-decision targets `policy_rate`, `rate_change_bps`, `target`, `target_id`).
- **Zero Look-Ahead Bias (Simple 2-Tier Uniform Lag):**
  - `MONTHLY_LAG_MONTHS = 2` (from period start `YYYY-MM-01`) for `inflation`, `unemployment`, `stock_market`, `bond_yield`.
  - `QUARTERLY_LAG_MONTHS = 6` (from quarter start `obs_date`) for `gdp`, `housing`. *(Note: matches ALFRED real-world availability for GDP; BIS housing lags ~9m in reality, accepted as a deliberate tradeoff to keep a simple uniform 2-tier rule without per-series lag variation.)*
  - Hard runtime assertions: `(valid["obs_date"] < valid["date"]).all()` and `(valid["available_date"] <= valid["date"]).all()`.
- **6 Macro Factors (6 Trend Features Each = 36 Columns):**
  - `inflation`: BoC Valet `V41690973` YoY % | FRED `CPIAUCNS` YoY % (`+2m`)
  - `unemployment`: FRED `LRUNTTTTCAM156S` | FRED `UNRATE` (`+2m`)
  - `gdp`: FRED `NAEXKP01CAQ657S` | FRED `NAEXKP01USQ657S` (`+6m`)
  - `housing`: FRED `QCAR628BIS` | FRED `QUSR628BIS` (`+6m`, `%` index changes)
  - `stock_market`: FRED `SPASTT01CAM661N` | FRED `SPASTT01USM661N` (`+2m`, `%` index changes)
  - `bond_yield`: FRED `IRLTLT01CAM156N` | FRED `IRLTLT01USM156N` (`+2m`)
- **Symmetric BoC & Fed Communications (`2000-12` to `2026-10-28`):**
  - **Statements (`doc_type = "statement"`):** Fed from `fomc_raw.csv` (excluding non-rate `2019-10-11` notice); BoC from BoC XML sitemap + HTML press releases (`data/raw/boc/boc_statements.csv`).
  - **Speeches (`doc_type = "speech"`):** `2000–2025` from `aufklarer/central-bank-communications`; `2026` Fed from `federalreserve.gov/json/ne-speeches.json` + HTML (`data/raw/fed/fed_speeches_2026.csv`); `2026` BoC from `bankofcanada.ca/content_type/speeches/page/{1..N}/` (`data/raw/boc/boc_speeches_2026.csv`).
  - **Forward Alignment:** `prev_date <= doc_date < decision_date` (`allow_exact_matches=False`), so meeting `t-1`'s statement and inter-meeting speeches strictly precede meeting `t`.

### Output CSV Schemas (`data/processed/`)
- `composite_dataset.csv`: `date`, `central_bank`, `prev_rate`, `days_since_prev`, `policy_rate`, `rate_change_bps`, `target`, `target_id`, 36 macro trend features, `statement_count`, `speech_count`, `comms_count`.
- `factor_<macro>.csv` (×6): `core_cols` + that factor's 6 trend features.
- `factor_communications_{boc,fed}.csv`: `decision_date`, `central_bank`, `doc_date`, `doc_type`, `target`, `target_id`, `rate_change_bps`, `text` (written with `csv.QUOTE_ALL`).

### Downstream Modeling Blueprint (Stage 2 & Stage 3 — Post-Dataset Rebuild)
```
factor_<macro>.csv (×6) ──────────────────────► 6 Independent Macro Models
factor_communications_{boc,fed}.csv
  └─► Pretrained FOMC-RoBERTa (zero-leakage chunked scoring → [p_dovish, p_neutral, p_hawkish])
        └─► Aggregated separately by (date, central_bank, doc_type: statement vs speech)
              ├─► Independent Communications-Only Model
              └─► Left-join onto composite_dataset.csv on (date, central_bank)
                    └─► Pooled BoC+Fed Model (expanding-window walk-forward CV)
                          ├─► Classifier → [P(decrease), P(maintain), P(increase)]
                          └─► Parallel Regressor → continuous rate_change_bps
                          └─► Evaluated pooled + per-bank (BoC, Fed)
```

---

## 3. Exact Next Steps

### Step 1 — Implement & Verify Stage 1 Dataset Pipeline (Immediate Priority)
1. Refactor [build_datasets.py](build_datasets.py) per the specifications above (using Python stdlib HTML/XML/JSON parsers; caching raw BIS, BoC Valet/sitemap/speeches, and Fed 2026 speeches under `data/raw/`).
2. Refresh stale FRED CSV caches (`data/raw/fred/*.csv`) so all macro series reflect latest `2026` readings.
3. Run:
   ```bash
   ./venv/bin/python build_datasets.py
   ```
4. Run automated verification checks in `./venv/bin/python` asserting:
   - Exact decision counts (`>= 8`/yr for `2001–2025`, `7` for `2026` through `2026-10-28`) and zero missed `BIS WS_CBPOL` daily rate changes.
   - 3-class labels strictly in `{"decrease", "maintain", "increase"}` (`{0, 1, 2}`) with 100% sign agreement against `rate_change_bps`.
   - Zero `NaN`s across all 36 macro features through `2026-10-28`.
   - Strict anti-leakage invariants (`obs_date < date`, `available_date <= date`, `prev_date <= doc_date < decision_date`), presence of both `statement` and `speech` rows through `2026` for both banks, and clean CSV round-trip parsing.
5. Spot-check historical pivot dates (`2008-10-08`, `2020-03`, `2022-03`–`2023-07`, `2024-06`/`2024-09`, `2026-10-28`) manually against public records.

### Step 2 — Update Project Outline (Optional / Parallel Follow-Up)
- Update [AI/outline.md](AI/outline.md) to match the finalized design and professor feedback: debt-securities/lending scenario, single next-meeting horizon, 3-class + `rate_change_bps`, FOMC-RoBERTa statement/speech separation, pooled walk-forward evaluation, US Fed communications literature, and *Long LLM Survey* ("Policy and Economic Indicators") citations.

### Step 3 — Install Modeling Dependencies (Requires User Confirmation)
- Ask user approval before adding packages to `./venv`: `scikit-learn`, `xgboost`, `transformers`, `torch` (and optionally `accelerate` / GPU check).

### Step 4 — Stage 2: NLP Feature Extraction (`FOMC-RoBERTa`)
- Score `factor_communications_boc.csv` and `factor_communications_fed.csv` using chunked `FOMC-RoBERTa` inference (`[p_dovish, p_neutral, p_hawkish]`), saving document-level scores and aggregating **separately** into `statement_*` and `speech_*` features keyed on `(date, central_bank)` (handling zero-speech windows explicitly without target leakage).

### Step 5 — Stage 3: Walk-Forward Modeling & Evaluation
- Implement expanding-window chronological walk-forward CV comparing:
  - 6 independent macro factor models
  - Communications-only model
  - Pooled BoC + Fed composite classifier (`predict_proba`) + parallel `rate_change_bps` regressor (plus expected-bps comparison)
  - Optional end-to-end LLM predictor baseline (per professor feedback)
- Report pooled, BoC-only, and Fed-only metrics: Accuracy, Macro-F1, QWK, Log-loss / Brier score, MAE/RMSE on `rate_change_bps`, and asymmetric fixed-income cost metrics.
