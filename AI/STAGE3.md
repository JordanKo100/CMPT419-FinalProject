# Stage 3: Country-specific composite model comparison

The analysis notebook is `notebooks/model_test/model_comparison.ipynb`; reusable code is in `src/models/`.

## Evaluation and training

The test window defaults to 2023–2026. BoC and Fed are trained and evaluated independently; there is no pooled model or pooled metric. For each country, every test decision is predicted by refitting on all earlier decisions from that country. Hyperparameters are selected once before each test year using the latest prior year for validation. The 2001–2022 data provide training and tuning history for the first test year.

## Models and feature importance

Each classifier uses the full eligible composite feature set: six macro factors, previous rate, days since the prior decision, communication counts, and bank-specific rows. The notebook compares multinomial logistic regression, LightGBM, XGBoost, and ordinal probit separately for BoC and Fed. Stage 2 remains optional and adds communications-only and composite-plus-NLP runs per country.

Feature-importance plots are generated for each country and classifier from in-memory importance values; no importance CSV is written. LightGBM and XGBoost use gain importance; logistic regression and ordinal probit use normalized absolute standardized coefficients. These are model-specific predictive rankings, not causal effects, and magnitudes should not be compared directly across classifier families.

## Hyperparameter objective

`TUNING_METRIC` can be `macro_f1`, `qwk`, or `log_loss`. Each country/model selects settings using only its latest prior validation year, then refits on all earlier decisions before every prediction. Higher macro-F1 and QWK are preferred; lower log loss is preferred. If QWK is undefined on a validation slice, the candidate receives the lowest score.

## Outputs

Results are written under `results/classifier/<TUNING_METRIC>/`:

- `yearly_model_metrics.csv`: metrics by classifier, test year, and country (no pooled rows).
- `best_parameters.csv`: validation-selected settings by country, model, and test year.
- `selected_model.csv`: validation-selected classifier for each country.
- `best_model_predictions.csv`: detailed out-of-fold predictions for the selected BoC and Fed models.

The notebook shows classifier comparisons, yearly performance, feature-importance panels for each classifier/country, and diagnostics for each country’s selected model. Configure `TEST_START_YEAR`, `MODEL_FAMILIES`, `USE_STAGE2`, and `TUNING_METRIC` in the notebook setup cell.
