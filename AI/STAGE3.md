# Stage 3: Standalone factor and combined model comparison

The analysis notebook is `notebooks/model_test/model_comparison.ipynb`; reusable code is in `src/models/`.

## Evaluation and training

The test window defaults to 2023–2026. BoC and Fed are trained and evaluated independently. For each country and test decision, fit each model on all earlier decisions from that country, then predict the current decision. No validation split or hyperparameter tuning is used; use the models' fixed default settings. The 2001–2022 data provide training history for the first test year.

Every model includes the previous decision state (`prev_rate` and `days_since_prev`) as its shared baseline. This lets the factor comparisons measure the added predictive signal from macro inputs beyond the information available at the prior meeting.

## Models and feature importance

Run the following eight feature configurations for each classifier and country:

1. **Six standalone factor models:** one per factor (`inflation`, `unemployment`, `gdp`, `housing`, `stock_market`, `bond_yield`), each using `prev_rate`, `days_since_prev`, and that factor's six trend features.
2. **All-factors combined model:** previous-decision features plus all 36 macro trend features.
3. **All-factors-plus-sentiment model:** the all-factors input plus Stage 2 statement and speech sentiment features (including sentiment summary fields such as `has_speeches`, where available).

The notebook ranks the six standalone factor models to identify the strongest single-factor result. It compares the best standalone result with the all-factors model and also compares these feature sets within each classifier family. It compares all-factors with all-factors-plus-sentiment for the same classifier and country to assess communications' incremental predictive value. These are out-of-fold comparisons, not causal estimates.

The notebook ranks model/configuration combinations within each country by mean Macro-F1, with QWK and log loss alongside, and compares the best standalone factor with the all-factors composite. For sentiment, it shows paired metric deltas for the same classifier and country, yearly consistency, and per-meeting log-loss/Brier improvements on the exact same test decisions. These are descriptive comparisons, not significance tests. For feature importance, it selects the best all-factors classifier in each country by mean Macro-F1, then sums the importance of each factor's trend features to rank factors. Importance is shown only for that all-factors model, not the sentiment-augmented model. Treat feature importance as model-specific predictive attribution, not a causal effect.

Stage 2 sentiment features are optional until they are available. In that case, run and report the first seven configurations, then add the sentiment-augmented configuration once the sentiment table is ready. Do not substitute a communications-only model for this planned comparison.

The notebook compares multinomial logistic regression, LightGBM, XGBoost, and ordinal probit separately for BoC and Fed. All configurations use the same country-specific chronological folds and target definitions.

Feature-importance plots are generated in memory for the best all-factors classifier in each country; no importance CSV is written. LightGBM and XGBoost use gain importance; logistic regression and ordinal probit use normalized absolute standardized coefficients. These are model-specific predictive rankings, not causal effects, and magnitudes should not be compared directly across classifier families.

## Outputs

Results are written under `results/classifier/`:

- `yearly_model_metrics.csv`: metrics by classifier, feature configuration, test year, and country.
- `out_of_fold_predictions.csv`: detailed predictions for every classifier, feature configuration, country, and test decision.

The notebook displays a confusion-matrix panel for every configuration/classifier/country combination. Confusion matrices remain in the notebook and are not written under `results/`. Factor-level importance figures are generated only for the best all-factors classifier in each country.

The notebook shows the best standalone factor, all-factors improvement, sentiment deltas, yearly performance, confusion matrices, and factor importance for the best all-factors classifier. Configure `TEST_START_YEAR`, `MODEL_FAMILIES`, and `USE_STAGE2` in the notebook setup cell.
