# Customer Lifetime Value Prediction (APAN5200 PAC)

Predictive Analysis Competition for **APAN5200 Applied Machine Learning I**, Columbia University SPS, M.S. in Applied Analytics (Fall 2026). Hosted on Kaggle.

## Problem

An online retailer wants to identify high-value customers early so it can target promotions, prioritize support, and forecast revenue. The goal is to predict each customer's spending over the next 12 months (`future_spend`) from their demographics, shopping history, device preferences, and engagement metrics.

- **Target:** `future_spend` (continuous, dollars)
- **Metric:** RMSE (lower is better), ranked on a private Kaggle leaderboard
- **Training data:** 40,000 customers with 18 features + target
- **Scoring data:** 10,000 customers without the target

> The dataset is provided for course use only and is **not included** in this repository.

## Approach

| Step | Description | Status |
|---|---|---|
| 0 | Load data | Done |
| 1 | Explore data: missing values, target distribution, correlations, categorical group means | Done |
| 2 | Separate features/target; stratified 70/30 train-test split on binned target (seed 617) | Done |
| 3 | Preprocessing: median imputation (fit on train) + missing-value indicators; `Unknown` level for missing `device_type`; one-hot encoding with `drop_first=True`, test/scoring columns aligned to train | Done |
| 4 | Linear regression baseline (original features) | Done |
| 5 | Feature engineering: `hist_spend` = `purchase_frequency` x `average_order_value` (approximate past-year spend) | Done |
| 6 | Decision tree tuned with grid search + 5-fold CV | Done |
| 7 | Random forest: default, then tuned with grid search + 5-fold CV | Done |
| 8 | Gradient boosting: default, then two rounds of grid search + 5-fold CV | Done |
| 9 | Final models refit on all 40,000 rows; predictions submitted to Kaggle | Done |

## Key Findings from EDA

- `future_spend` is strongly right-skewed: median ~544 vs. mean ~1,109, max ~20,000.
- Strongest numeric predictors: `purchase_frequency` (r = 0.60), `income` (0.40), `average_order_value` (0.34); `recency_days` is negatively related (-0.28).
- `membership_program` separates spending sharply: Basic ~285, Silver ~611, Gold ~1,177, Platinum ~3,126 average.
- Engineered feature `hist_spend` correlates with `future_spend` at r = 0.72, higher than any original feature, and became the most important variable in every tree-based model.
- Missingness is informative: customers with missing `income` spend more on average (~1,404 vs. ~1,052), while those with missing `return_rate` spend less (~552 vs. ~1,191). Indicator columns preserve this signal.

## Results

| Model | CV RMSE | Test RMSE | Notes |
|---|---|---|---|
| Predict train mean | - | 1,716 | Reference point |
| Linear regression | - | 1,195 | Test R² = 0.515; underfits; produces negative predictions |
| Decision tree, default | - | 1,012 | Train RMSE = 0; severe overfitting |
| Decision tree, tuned (max_depth 12, min_samples_leaf 30) | 835 | 841 | Large gain from limiting tree size |
| Random forest, default (200 trees) | 693 (OOB) | 707 | Averaging deep trees controls overfitting |
| Random forest, tuned (max_features 15, min_samples_leaf 1) | 691 | 706 | Tuning gave little gain; default already near optimal |
| Gradient boosting, default (100 trees) | - | 706 | Similar to random forest before tuning |
| Gradient boosting, round 1 (lr 0.05, depth 5, 500 trees, subsample 0.8) | 579 | 585 | Best values sat at the edge of the grid |
| **Gradient boosting, round 2 (lr 0.05, depth 6, 800 trees, subsample 0.8)** | **573** | **568** | **Best validated model; 52% lower RMSE than linear baseline** |
| Gradient boosting on spend ratio (`future_spend / hist_spend`), same settings | - | 550 | Predicts the growth multiple, then multiplies back by `hist_spend` |

### What Did Not Help

- **Voting (gradient boosting + random forest):** test RMSE rose from 568 to 572 (90/10 weights) and 612 (50/50). The random forest was clearly weaker and pulled the average down.
- **Extra interaction features** (`hist_spend` x membership level, x satisfaction, / recency): no improvement over `hist_spend` alone for gradient boosting.

### Public Leaderboard Noise

Refitting the best model on all 40,000 rows produced predictions nearly identical to the 28,000-row model (correlation 0.991), yet its public leaderboard score was worse. Simulating on the hold-out test set showed that the same model's RMSE on random 3,000-customer subsets ranges from about 527 to 607, because a few very high spenders dominate squared error. Public leaderboard differences of this size are within sampling noise, so CV and test RMSE were used as the primary basis for model selection.

## Repository Structure

```
pac.ipynb      # Main notebook: full workflow from loading to submission
README.md
.gitignore     # Excludes course data (*.csv) and materials (*.pdf)
```

## How to Run

1. Download `analysis_data.csv` and `scoring_data.csv` from the Kaggle competition page.
2. Place them in the same folder as `pac.ipynb`.
3. Run the notebook top to bottom (Python 3.13, pandas, scikit-learn, matplotlib).
