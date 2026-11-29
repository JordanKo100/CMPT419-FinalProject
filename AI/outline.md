# Project Outline: Predicting Bank of Canada Interest Rate Decisions Using LLMs and Machine Learning

## 1. Group Members
- **Member 1:** Ethan Do
- **Member 2:** Jordan Ko
- **Member 3:** Anjun Zhu

## 2. Project Topic and Objective
This research project aims to compare different factors that may influence a Central Bank's decision to change/maintain interest rates as well as taking speeches from executive members for better sentiment analysis. Specifically, we will investigate whether incorporating information extracted from central bank communications improves prediction performance compared with using traditional economic and financial indicators (e.g., inflation, central bank communications, housing starts, stock-market performance) alone.

Our project will look to develop a machine learning system to predict future Bank of Canada (BoC) and US Federal Reserve (Fed) interest rate decisions by combining economic leading indicators with transcripts extracted from central bank communications.

Inspired by Bernoth (2025), *Analyzing ECB Communications Improves Forecasting of Interest Rate Decisions*, we will investigate whether AI can identify monetary policy signals from central bank announcements and speeches, as well as economic leading indicators, to improve interest rate forecasting.

Our system will classify upcoming decisions into four categories:
- Interest rate increase
- Interest rate decrease
- Maintain high rates
- Maintain low rates

The project focuses on Canadian and US monetary policy.

## 3. Proposed Approach and Methodology
We plan to develop the project through four steps:

- **1. Data Collection:** Collect historical BoC and Fed interest rate decisions, monetary policy transcripts, inflation (CPI), and other relevant economic leading indicators.
  - **Interest rate decisions (BoC & Fed):** Kaggle's *Central Bank Rates Intelligence*
  - **Macroeconomic data (economic leading indicators):** ALFRED, FRED, and BIS Data Portal
  - **Communication transcripts:** CBS dataset (BoC) and Hugging Face FOMC dataset (Fed)
- **3. Model Development:** *(Note: Step 2 is omitted in the original outline.)* Develop a model incorporating RoBERTa-derived features to extract sentiment from BoC and Fed communication transcripts. We will also explore Random Forest or XGBoost classifiers to give us encoded outputs given the different macroeconomic factors as well as the composite model.
  - The composite model will require the model developed using RoBERTa to be fed into the main classifier; a form of multimodal AI pipeline.
- **4. Evaluation:** Use chronological training and testing datasets to evaluate performance through accuracy, F1 score, and quadratic weighted kappa (QWK) metric for determining how badly a model made a prediction; making a decision on a poor forecast could cost BILLIONS! Compare results between independent factor models to the composite model.

## 4. Relevant Course Materials and Additional Literature
This project applies course concepts related to LLMs in Finance, supervised machine learning, classification, NLP, feature engineering, and multimodal AI.

**Primary Reference:**
- Bernoth, K. (2025). *Analyzing ECB Communications Improves Forecasting of Interest Rate Decisions*. DIW Weekly Report, 15(16/17), 100–105.

We will extend this research by comparing independent factors to a composite factor model, which may provide more intuition as to how central banks make decisions.

## 5. Expected Outcomes
Our expected outcome is a working prediction pipeline that combines economic indicators, a RoBERTa-based model, and a classifier to ultimately make the central bank's big decision. We predict that the composite model should outperform the independent factors when predicting interest rate decisions because of the greater number of variables used in the decision. However, increasing the number of variables could overcomplicate the model and could have deterioration. We will investigate this matter in this research project.
