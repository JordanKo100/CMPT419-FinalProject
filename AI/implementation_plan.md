# Implementation Plan: Python 3.11 `venv`, Leak-Free Dataset Processing & Probabilistic Model Blueprint

## Goal Description

Create a clean Python `3.11` virtual environment (`./venv`) and execute **strictly Stage 1 dataset processing** (zero model code created in this pass) to produce verified, leak-free datasets under `data/processed/` (`2001-01-01` to `2026-10-31`) for Bank of Canada (BoC) and Federal Reserve (Fed) rate forecasting.

In parallel, this plan locks down the downstream modeling layout so the datasets support:

1. **Probabilistic outputs (`[P(decrease), P(maintain), P(increase)]`)** across **every** classifier — directly addressing professor feedback regarding differentiation from Bernoth (2025) by giving debt-securities analysts/traders probability forecasts rather than hard labels alone.
2. **NLP feature augmentation** — `FOMC-RoBERTa` extracts **hawkish / dovish / neutral stance features** (`stmt_*`, `speech_*`) that augment the all-factor model to test whether communications add predictive power beyond macro factors.
3. **Preserving [AI/outline.md](file:///home/ejord/CMPT419/CMPT419-FinalProject/AI/outline.md) untouched** as the historical **Initial Plan** reference.

---

## User Review Required

> [!IMPORTANT]
> **1. How Python 3.11 `./venv` Will Be Built on Ubuntu 24.04**
> Ubuntu 24.04 ships only `/usr/bin/python3.12` by default (`python3.11` is not on `/usr/bin/`). To give you a clean **Python 3.11** standard `./venv` without modifying system Python, needing `sudo`, or installing Conda:
>
> - Install standalone `uv` into user-space (`~/.local/bin/uv`) → `uv python install 3.11` → `uv venv --python 3.11 --seed venv`.
> - Result: a completely standard PEP 405 `./venv/` (`./venv/bin/python --version` → `Python 3.11.x`, with standard `pip`, gitignored by [.gitignore](file:///home/ejord/CMPT419/CMPT419-FinalProject/.gitignore)) + `requirements.txt`.

> [!IMPORTANT]
> **2. Exact 8x/Year Decision Schedule + Mandatory Crisis Emergency Meetings**
> Using `BIS WS_CBPOL` daily rates (`D.CA`, `D.US`) anchored to real BoC/Fed meeting dates yields the **exact 8 scheduled decisions per year** (`7` in 2026 through `2026-10-28`) in all normal years, **plus** the rare unscheduled emergency rate cuts in crisis years (`2001`, `2008-10-08`, `2020-03`). Keeping those emergency meetings is mandatory because BIS daily policy rates change on those dates; dropping them would cause missing rate jumps and corrupt `prev_rate` / `rate_change_bps`.

> [!NOTE]
> **3. Strict Execution Scope & Preserved Files**
>
> - **Executed upon approval:** Only `./venv` creation, `requirements.txt`, refactoring [build_datasets.py](file:///home/ejord/CMPT419/CMPT419-FinalProject/build_datasets.py), caching raw sources under `data/raw/`, and generating + verifying all 9 CSVs in `data/processed/`.
> - **Untouched:** [AI/outline.md](file:///home/ejord/CMPT419/CMPT419-FinalProject/AI/outline.md) will **not be modified** (preserved as the initial plan).
> - **Not created yet:** Zero Stage 2/3 modeling scripts will be written in this execution pass.

---

## How This Differentiates from Bernoth (2025)

To directly address the professor's feedback regarding [AI/outline.md](file:///home/ejord/CMPT419/CMPT419-FinalProject/AI/outline.md), the planned system differentiates itself from Bernoth (2025) along four concrete dimensions (while Stage 1 prepares every required input/target column):

| Dimension                                       | Bernoth (2025) Baseline                          | Our Project's Differentiation                                                                                                                                                                                                                                                                                                                                                                                               |
| ----------------------------------------------- | ------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Prediction Output for Fixed-Income Analysts** | Standard classification / directional evaluation | **Calibrated probability distributions `[P(decrease), P(maintain), P(increase)]` on every classifier**, evaluated with **Multi-class Brier Score, Log-Loss, Probability Calibration, QWK, and Asymmetric Debt-Securities Cost** so bond/loan analysts can price rate-move risk rather than relying on binary/hard predictions |
| **Central Bank Scope**                          | Single central bank (ECB)                        | **Dual-bank BoC + US Fed** with country-specific training and evaluation                                                                                                                                                                                                                                                                                                                                                    |
| **Signal Attribution**                          | Aggregate comms vs macro                         | **6 standalone factor models** + **all-factor model** + **all-factors-plus-sentiment model**; factor-level importance is reported only for the best all-factor model                                                                                                                                                                                                                                               |
| **Real-Time Guardrails & Horizon**              | ECB historical window                            | **Strict `+2m`/`+6m` macro publication lags** and `prev_date <= doc_date < decision_date` windows through **October 2026** (including 2022–2026 tightening/easing cycles)                                                                                                                                                                                                                                                   |

---

## Expected End-to-End Model & Data Layout (Blueprint Only — No Model Code Created Yet)

`FOMC-RoBERTa` (`gtfintechlab/FOMC-RoBERTa`) outputs stance probabilities (`[p_dovish, p_neutral, p_hawkish]`), not raw rate decisions. Aggregate these separately into `stmt_*` (prior decision statement) and `speech_*` (inter-meeting speeches) features keyed by `(decision_date, central_bank)`. Add them to the all-factor model to test their incremental predictive value beyond macro factors.

```mermaid
flowchart TB
    subgraph S1["Stage 1: Dataset Processing (EXECUTED NOW via build_datasets.py)"]
        BIS["BIS WS_CBPOL Daily (D.CA, D.US) + Real BoC/Fed Meeting Dates<br/>(8x/yr + Emergency Decisions, 2001-01-01 to 2026-10-28)"]
        BIS --> F_MACRO["6x factor_<macro>.csv<br/>(core_cols + 6 lagged trend features)"]
        BIS --> F_COMMS["factor_communications_boc.csv<br/>factor_communications_fed.csv<br/>(prev_date <= doc_date < decision_date)"]
        BIS --> F_COMP["composite_dataset.csv<br/>(core_cols + 36 macro features + comms counts)"]
    end

    subgraph S2["Stage 2: NLP Stance Extraction (PLANNED LATER)"]
        F_COMMS --> ROB["gtfintechlab/FOMC-RoBERTa<br/>(Chunked Sliding-Window Inference)"]
        ROB --> STANCE["Aggregated Hawkish/Dovish/Neutral Features per (decision_date, central_bank)<br/>- statement: stmt_p_dovish, stmt_p_neutral, stmt_p_hawkish, stmt_net_hawkish<br/>- speeches: speech_p_dovish_mean, speech_p_neutral_mean, speech_p_hawkish_mean,<br/>  speech_net_hawkish_mean, speech_net_hawkish_max, has_speeches"]
    end

    subgraph S3["Stage 3: Probabilistic Classifiers & Combined Models (PLANNED LATER)"]
        F_MACRO --> M_IND["6 standalone factor models<br/>previous decision + one factor"]
        F_COMP --> MODELS["Country-specific expanding-window models<br/>all factors + all factors with sentiment"]
        STANCE --> MODELS
        M_IND --> EVAL["Probabilistic & Debt-Securities Evaluation (BoC, Fed)<br/>Brier Score | Log-Loss | Calibration | Macro-F1 | QWK | Accuracy | Asymmetric Cost"]
        MODELS --> EVAL
    end
```

### Detailed Input → Output Specification (All Future Models)

| Component                             | Input Dataset                                                                                  | Features Used                                                                        | Output Format                                                                                 | Purpose                                                                                                                                            |
| ------------------------------------- | ---------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| **NLP Stance Model** (`FOMC-RoBERTa`) | `factor_communications_{boc,fed}.csv`                                                          | Raw `text` grouped by `(decision_date, central_bank, doc_type)`                      | `[p_dovish, p_neutral, p_hawkish]` per doc → aggregated `stmt_*` & `speech_*` stance features | Captures monetary policy tone (`hawkish`/`dovish`/`neutral`) separately for statements and speeches with zero target leakage                       |
| **6x Standalone Factor Models**       | `factor_<macro>.csv` (×6)                                                                      | `prev_rate`, `days_since_prev`, and that factor's 6 trend features                   | **`[P(dec), P(hold), P(inc)]`**                                                               | Measures each factor's standalone predictive signal beyond previous-decision information                                                           |
| **All-Factors Model**                 | `composite_dataset.csv`                                                                        | `prev_rate`, `days_since_prev`, and all 36 macro trend features                      | **`[P(dec), P(hold), P(inc)]`**                                                               | Compare against the best standalone model to assess the value of combining factors; use feature importance for within-model predictive attribution |
| **All-Factors-Plus-Sentiment Model**  | `composite_dataset.csv` left-joined with aggregated Stage 2 features on `(date, central_bank)` | All-Factors inputs plus `stmt_*`, `speech_*`, and available speech-presence features | **`[P(dec), P(hold), P(inc)]`**                                                               | Compare against All-Factors Model to assess communications' incremental predictive value      |

---

## Design Rationale & BIS Rate Mechanics

1. **Why Start at `2001-01-01` (with `2000-12-01` Anchor)?**
   - Macro series start much earlier (`1913–1970` on FRED; `1995-01-01` for BoC Valet `V41690973`), and `aufklarer` speeches start in `1995`/`1997`.
   - The binding constraint is **symmetric decision-schedule alignment**: the Bank of Canada introduced its **8x/year Fixed Announcement Date (FAD)** schedule at the end of **2000** (`2000-12` anchor, first full year **2001**), and FOMC statements in `vtasca/fomc-statements-minutes` start in **`2000-02-02`**. Anchoring at `2000-12-01` gives the very first 2001 BoC and Fed meetings a valid `prev_rate`, `days_since_prev`, and prior statement.
2. **Why `2`-Month Monthly and `6`-Month Quarterly Lags?**
   - FRED/BoC series timestamp observations at **period start** (`YYYY-MM-01`). Under the legacy `+1m`/`+3m` rule, e.g. September CPI (`2024-09-01`) was treated as available on `2024-10-01` and Q2 GDP (`2026-04-01`) on `2026-07-01`—**before** real-world statistical releases occur (mid-October for Sept CPI/jobs; late July/OECD-harmonized Q2 GDP release).
   - `+2m` monthly (`2024-09-01 -> 2024-11-01`) and `+6m` quarterly (`2026-04-01 -> 2026-10-01`, matching ALFRED Q2 GDP availability on `2026-10-28`) form a clean, uniform 2-tier calendar guardrail guaranteeing zero look-ahead bias. _(Note: BIS housing lags ~9m in ALFRED; `+6m` is kept as the deliberate uniform-2-tier rule.)_
3. **Mechanics of Replacing Kaggle with `BIS WS_CBPOL` Daily Rates:**
   - **Schedule from official statements:** BoC/Fed press releases provide every `decision_date` (including `maintain` meetings where BIS rates stay flat).
   - **`d+1` effective-date lookup:** Verified empirically on BIS `D.CA` and `D.US` that modern rate changes appear **1 business day after announcement** (e.g., BoC `2024-06-05` -> BIS `2024-06-06`; Fed `2024-09-18` -> BIS `2024-09-19`), whereas 2001 changes often appeared on `d+0`. Each meeting $i$ resolves `policy_rate = bis_rates.asof(min(decision_date_i + 3d, decision_date_{i+1} - 1d))`.
   - **Audit invariant:** Every non-zero daily rate jump in `BIS D.CA` and `BIS D.US` (`>= 2001-01-01`) must fall within `[0, 3]` days of a decision row, proving zero missed decisions or misaligned dates.

---

## Proposed Changes (Immediate Execution Scope Only)

### Environment Setup

#### [NEW] `./venv/` (gitignored) & [NEW] [requirements.txt](file:///home/ejord/CMPT419/CMPT419-FinalProject/requirements.txt)

- Install user-space `uv` (`~/.local/bin/uv`) and download standalone Python `3.11` without altering system Python `/usr/bin/python3.12`.
- Create a standard built-in PEP 405 virtual environment at `./venv` (`uv venv --python 3.11 --seed venv`).
- Install Stage 1 dependencies into `./venv`: `pandas`, `numpy`, `requests`, `pyarrow`, and pin them in `requirements.txt` for clean team reproducibility.

---

### Stage 1 Data Pipeline

#### [MODIFY] [build_datasets.py](file:///home/ejord/CMPT419/CMPT419-FinalProject/build_datasets.py)

Refactor [build_datasets.py](file:///home/ejord/CMPT419/CMPT419-FinalProject/build_datasets.py) using only `./venv` packages and Python stdlib (`csv`, `html.parser`, `json`, `re`, `xml.etree.ElementTree`, `pathlib`):

1. **Configuration & Schema**
   - `START_DATE = "2001-01-01"`, `END_DATE = "2026-10-31"`, `RATE_ANCHOR_DATE = "2000-12-01"`.
   - `MONTHLY_LAG_MONTHS = 2`, `QUARTERLY_LAG_MONTHS = 6`.
   - `TARGET_MAP = {"decrease": 0, "maintain": 1, "increase": 2}` (dropping `ROLLING_MEDIAN_WINDOW`, `maintain_high`, `maintain_low`).
   - `core_cols = ["date", "central_bank", "prev_rate", "days_since_prev", "policy_rate", "rate_change_bps", "target", "target_id"]`.

2. **BIS Daily Policy Rates & Real Decision Schedule (`2000-12` to `2026-10-28`)**
   - `fetch_bis_daily_rates(country_code)`: Fetch and cache `BIS WS_CBPOL` daily CSV (`D.CA`, `D.US`) to `data/raw/bis/WS_CBPOL_D_{CA|US}.csv`.
   - `load_fed_statements()`: Download/cache `communications.csv` from `vtasca/fomc-statements-minutes` to `data/raw/fomc/fomc_raw.csv`, keep `Type == "Statement"`, exclude the 6 non-rate liquidity/swap-line/balance-sheet notices (`2007-08-10`, `2007-08-16`, `2008-03-10`, `2010-05-09`, `2019-10-11`, `2020-03-23`) so only true FOMC rate-decision meetings remain (8 scheduled/yr + emergency cuts in `2001`, `2008`, `2020`), decode cleanly as UTF-8, use `Release Date` (handling `2008` 1–3 day `vtasca` scraping offsets), and filter `>= 2000-12-01`.
   - `load_boc_statements()`: Dynamically query `https://www.bankofcanada.ca/wp-sitemap.xml` for all `wp-sitemap-posts-post-*.xml` sitemaps, select all BoC rate-decision press releases (`fad-press-release-*`, `press-release-2020-03-27`, and pre-2009 decision press releases including `2008-10-08` coordinated cut; excluding `interest-rate-announcement-*` calendar stubs, minimum-bid-rate notices, MPR summaries, and debt consultations), parse `<meta name="publication_date">` + `id="main-content"` via stdlib `HTMLParser`, and cache to `data/raw/boc/boc_statements.csv`.
   - `build_targets(statements_df, bis_rates)`:
     - Resolve each decision's post-decision rate via `bis_rates.asof(min(decision_date_i + 3d, decision_date_{i+1} - 1d))` to avoid the `d+1` effective-date shift in daily feeds.
     - Assert 100% of daily rate changes in `BIS D.CA` and `BIS D.US` (`2001-01-01` to `2026-10-31`) fall within `[0, 3]` days of a decision row, and every year `2001–2025` has `>= 8` decisions per bank (`7` in `2026` through `2026-10-28`).
     - Compute `prev_date`, `prev_rate`, `days_since_prev`, `rate_change_bps`, `target`, `target_id`, and filter `date` to `[START_DATE, END_DATE]`.

3. **Fresh Macro Factors & Leak-Free 2-Tier Lag Alignment**
   - Fetch/cache all 11 FRED CSVs to `data/raw/fred/<series_id>.csv` and BoC Valet `V41690973` to `data/raw/boc/V41690973.csv`:
     - `inflation`: BoC Valet `V41690973` (`pct_change(12) * 100`) | FRED `CPIAUCNS` (`pct_change(12) * 100`) (`+2m`)
     - `unemployment`: FRED `LRUNTTTTCAM156S` | FRED `UNRATE` (`+2m`)
     - `gdp`: FRED `NAEXKP01CAQ657S` | FRED `NAEXKP01USQ657S` (`+6m`)
     - `housing`: FRED `QCAR628BIS` | FRED `QUSR628BIS` (`+6m`, `%` index changes)
     - `stock_market`: FRED `SPASTT01CAM661N` | FRED `SPASTT01USM661N` (`+2m`, `%` index changes)
     - `bond_yield`: FRED `IRLTLT01CAM156N` | FRED `IRLTLT01USM156N` (`+2m`)
   - Compute 6 trend features per factor (`level`, `chg_1p`, `chg_short`, `chg_1y`, `roll_mean`, `vs_roll_mean`).
   - Align via `attach_macro_factor()` (`+2m` monthly, `+6m` quarterly from period start), asserting `(valid["obs_date"] < valid["date"]).all()` and `(valid["available_date"] <= valid["date"]).all()`.
   - Write `data/processed/factor_<macro>.csv` (`core_cols + feat_cols`, zero `NaN`s).

4. **Symmetric Communications Alignment (Statements + Speeches through `2026-10-28`)**
   - Download/cache `documents_annotated.parquet` from `aufklarer/central-bank-communications` (filtering to `boc` and `fed` speeches `<= 2025-12-31` in `data/raw/aufklarer/`).
   - Fetch/cache `2026` Fed speeches via `https://www.federalreserve.gov/json/ne-speeches.json` + HTML body extraction → `data/raw/fed/fed_speeches_2026.csv`.
   - Fetch/cache `2026` BoC speeches via `https://www.bankofcanada.ca/content_type/speeches/page/{1..N}/` (excluding `/multimedia/` links) → `data/raw/boc/boc_speeches_2026.csv`.
   - Combine statements (`doc_type = "statement"`) and speeches (`doc_type = "speech"`) per bank, deduplicate, align strictly forward (`prev_date <= doc_date < decision_date`, `allow_exact_matches=False`), and write `factor_communications_boc.csv` and `factor_communications_fed.csv` (`decision_date`, `central_bank`, `doc_date`, `doc_type`, `target`, `target_id`, `rate_change_bps`, `text`) with `csv.QUOTE_ALL`.
   - Write `data/processed/composite_dataset.csv` (`core_cols`, 36 macro trends, `statement_count`, `speech_count`, `comms_count`).

---

## Verification Plan

### Automated Tests

1. **Python 3.11 Environment & Dataset Pipeline Execution:**
   ```bash
   ./venv/bin/python --version   # Expect Python 3.11.x
   ./venv/bin/python build_datasets.py
   ```
2. **Dataset Integrity & Anti-Leakage Verification Script** (run in `./venv/bin/python`):
   - **Schedule & BIS Parity:** Verify every year `2001–2025` has `>= 8` decisions per bank (`8` in normal years; `8 + emergency cuts` in crisis years) and `2026` has `7` per bank through `2026-10-28`, and 100% of daily `BIS WS_CBPOL` (`D.CA`, `D.US`) rate changes fall within `[0, 3]` days of a decision row.
   - **3-Class & Magnitude Integrity:** Verify `target` in `{"decrease", "maintain", "increase"}`, `target_id` in `{0, 1, 2}`, and 100% sign match against `rate_change_bps`.
   - **Zero `NaN`s & Zero Look-Ahead Bias:** Verify zero `NaN`s across all 36 macro features through `2026-10-28`, `obs_date < decision_date`, `available_date <= decision_date`, and `prev_date <= doc_date < decision_date` on all rows.
   - **Communications & CSV Round-Trip:** Verify both `"statement"` and `"speech"` rows exist through `2026` for both banks and `pd.read_csv()` parses `factor_communications_{boc,fed}.csv` cleanly.

### Manual Verification

- Spot-check historical turning points in `data/processed/composite_dataset.csv` and `data/processed/factor_communications_{boc,fed}.csv`:
  - `2008-10-08` (coordinated emergency rate cut)
  - `2020-03` (COVID emergency cuts)
  - `2022-03` to `2023-07` (tightening cycle)
  - `2024-06` / `2024-09` (easing onset)
  - `2026-10-28` (final meeting in window)
