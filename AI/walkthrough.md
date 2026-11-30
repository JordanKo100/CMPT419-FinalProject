# Walkthrough: Clean `venv` Setup & Leak-Free Stage 1 Dataset Pipeline

## Changes Made
1. **Local Virtual Environment & Dependencies**
   - Created repo-local `./venv` using the system's built-in `python3 -m venv venv` (`Python 3.12.3`, gitignored in [.gitignore](file:///home/ejord/CMPT419/CMPT419-FinalProject/.gitignore)).
   - Installed Stage 1 dependencies and pinned them in [requirements.txt](file:///home/ejord/CMPT419/CMPT419-FinalProject/requirements.txt): `pandas==3.1.1`, `numpy==2.5.5`, `requests==2.34.2`, `pyarrow==26.0.1`.
2. **Stage 1 Data Pipeline ([build_datasets.py](file:///home/ejord/CMPT419/CMPT419-FinalProject/build_datasets.py))**
   - Replaced Kaggle's monthly rates snapshot with **`BIS WS_CBPOL` daily series (`D.CA`, `D.US`)** anchored to real BoC and Fed policy decision statements (`2000-12-01` anchor, target window `2001-01-01` to `2026-10-31`) using the `d+1` guardrail `min(decision_date_i + 3d, decision_date_{i+1} - 1d)`.
   - Switched from 4-class rolling median labels to **3-class directional targets + magnitude**: `decrease (0)`, `maintain (1)`, `increase (2)`, plus `rate_change_bps`, `prev_rate`, and `days_since_prev`.
   - Replaced discontinued OECD CPI FRED series with **BoC Valet `V41690973` YoY %** (BoC) and **FRED `CPIAUCNS` YoY %** (Fed), refreshed all 11 FRED series under `data/raw/fred/`, and enforced uniform leak-free **2-tier calendar lags** (`+2m` monthly, `+6m` quarterly from period start).
   - Built symmetric **statement + speech** communications datasets (`2000-12` to `2026-10-28`) combining:
     - **Statements:** `vtasca/fomc-statements-minutes` (`communications.csv`, excluding the 6 non-rate liquidity/swap-line/balance-sheet notices) and BoC WordPress sitemap decision press releases (`fad-press-release-*`, `press-release-2020-03-27`, and `2000–2008` releases).
     - **Speeches:** `aufklarer/central-bank-communications` (`documents_annotated.parquet`, `<= 2025-12-31`), supplemented by `2026` Fed speeches (`federalreserve.gov/json/ne-speeches.json`) and `2026` BoC speeches (`bankofcanada.ca/content_type/speeches/page/{1..N}/`).
     - Aligned strictly forward (`prev_date <= doc_date < decision_date`, `allow_exact_matches=False`) and written with `csv.QUOTE_ALL`.
3. **Preserved Files**
   - [AI/outline.md](file:///home/ejord/CMPT419/CMPT419-FinalProject/AI/outline.md) was left completely untouched as the initial project plan reference.
   - Zero model files were created in this Stage 1 pass.

---

## Processed Datasets Generated (`data/processed/`)

| File | Rows | Columns | Summary |
|---|---|---|---|
| [composite_dataset.csv](file:///home/ejord/CMPT419/CMPT419-FinalProject/data/processed/composite_dataset.csv) | `424` | `47` | `211` BoC + `213` Fed (`2001-01-03` .. `2026-10-28`); `maintain`: 279, `decrease`: 73, `increase`: 72; `36` macro features + `statement_count`, `speech_count`, `comms_count` |
| `factor_<macro>.csv` (×6) | `424` each | `14` each | `core_cols` + 6 lagged trend features (`inflation`, `unemployment`, `gdp`, `housing`, `stock_market`, `bond_yield`) |
| [factor_communications_boc.csv](file:///home/ejord/CMPT419/CMPT419-FinalProject/data/processed/factor_communications_boc.csv) | `758` | `8` | `547` speeches + `211` statements (`2026`: 7 statements, 30 speeches) |
| [factor_communications_fed.csv](file:///home/ejord/CMPT419/CMPT419-FinalProject/data/processed/factor_communications_fed.csv) | `1793` | `8` | `1580` speeches + `213` statements (`2026`: 7 statements, 74 speeches) |

---

## Validation & Verification Results

1. **Pipeline Run (`./venv/bin/python build_datasets.py`)** — exited `0` with all built-in assertions passing:
   - Exact decision cadence verified: `8` decisions/year for both BoC and Fed in every non-crisis year (`2002–2007`, `2009–2019`, `2021–2025`), `7` each in `2026` through `2026-10-28`, plus emergency meetings in `2001` (`9` BoC / `11` Fed), `2008` (`9` BoC / `10` Fed), and `2020` (`10` BoC / `9` Fed).
   - 100% of daily rate changes in `BIS WS_CBPOL` (`D.CA`, `D.US`) from `2001-01-01` to `2026-10-31` fall within `[0, 3]` days of a decision row.
2. **Automated Post-Run Verification Script** — all assertions passed:
   - `0` `NaN` values across [composite_dataset.csv](file:///home/ejord/CMPT419/CMPT419-FinalProject/data/processed/composite_dataset.csv), all 6 `factor_<macro>.csv` tables, and both communications CSVs.
   - `100%` consistency between `target`, `target_id` (`{0, 1, 2}`), and `rate_change_bps` signs.
   - `statement_count == 1` for all `424` rows, `doc_date < decision_date` across all `2,551` aligned communications rows, zero embedded newlines, and minimum document lengths `884` chars (BoC) / `864` chars (Fed).
   - Exact equality verified between `composite_dataset.csv` and each independent `factor_<macro>.csv`.
3. **Historical Spot Checks Confirmed:**
   - `2008-10-07` Fed (`-50` bps) & `2008-10-08` BoC (`-50` bps) coordinated emergency cuts
   - `2020-03` COVID emergency cuts (Fed `-50`, `-100` bps; BoC `-50`, `-50`, `-50` bps)
   - `2022-03` to `2023-07` post-COVID tightening cycle (`+25` to `+100` bps)
   - `2024-06-05` BoC (`-25` bps) & `2024-09-18` Fed (`-50` bps) easing starts
   - `2026-10-28` final meeting (`BoC +25` bps to `2.50%`, `Fed 0` bps hold at `3.875%`)
