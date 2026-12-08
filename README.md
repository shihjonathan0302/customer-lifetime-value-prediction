# Customer Lifetime Value Prediction

Predicting how much each customer of an online retailer will spend over the next 12 months.
Individual Predictive Analysis Competition (PAC) for **APAN 5200 Applied Machine Learning I**,
Columbia University, M.S. in Applied Analytics, Fall 2026. Hosted on Kaggle, scored by RMSE.

**Result:** tuned gradient boosting, **Kaggle RMSE 563.64**, test RMSE 567.59
— 52% lower than a linear regression baseline (1,195).

| | |
|---|---|
| Target | `future_spend`, dollars over the next 12 months (strongly right-skewed: median ≈ 544, mean ≈ 1,109, max ≈ 20,000) |
| Data | 40,000 labeled customers with 18 predictors; 10,000 scoring customers |
| Predictors | Demographics, shopping history, device type, engagement metrics, satisfaction, membership tier |
| Metric | RMSE (lower is better) |

> The dataset was provided for course use only and is **not included** in this repository.

## Repository

| File | What it is |
|---|---|
| [`PAC_Best_Submission.ipynb`](PAC_Best_Submission.ipynb) | End-to-end code for the best submission: exploration, cleaning, feature engineering, tuning, evaluation and the submission file. Reproduces the uploaded Kaggle file exactly. |
| [`PAC_Other_Models.ipynb`](PAC_Other_Models.ipynb) | Every weaker model in the order I tried it, the two submissions hit by a pipeline bug (rebuilt and corrected), and the ideas that did not help. |
| [`PAC_Report.pdf`](PAC_Report.pdf) | Written report: data insights, preparation, models, missteps and lessons. |
| [`PAC_Presentation_Slide.pdf`](PAC_Presentation_Slide.pdf) | One-slide summary: what went right, what went wrong, what I would do differently. |
| `pac.ipynb` | My original working notebook, kept for history. It contains the bug described below. |

## Approach

1. **Explore.** The target is heavily skewed, so a few big spenders dominate RMSE. The strongest signals are past behavior (`purchase_frequency` r = 0.60, `average_order_value` 0.34, `recency_days` −0.28) and membership tier (Platinum members spend about 11× Basic members).
2. **Split.** 70/30 train/test, stratified on 100 quantile bins of the target (seed 617), so both sets hold a similar share of very high spenders.
3. **Clean.** Train-median imputation for `income` and `return_rate` plus 0/1 missing indicators (missingness is informative: customers with missing income spend more); `Unknown` level for missing `device_type`; one-hot encoding aligned across train, test and scoring data.
4. **Engineer.** `hist_spend = purchase_frequency × average_order_value`, an estimate of last year's spend (r = 0.72 with the target, the top feature in every tree model).
5. **Model and tune** with 5-fold cross-validation grid search.

## Results

Hold-out test set of 12,000 customers.

| Model | CV RMSE | Test RMSE |
|---|---|---|
| Predict the train mean | – | 1,716 |
| Linear regression | – | 1,195 |
| Decision tree, tuned (depth 12, min leaf 30) | 835 | 841 |
| Random forest, tuned (max_features 15) | 691 | 701 |
| Gradient boosting, default | – | 706 |
| Gradient boosting, tuning round 1 | 579 | 585 |
| **Gradient boosting, tuning round 2 — best submission** | **573** | **568** |
| Gradient boosting on the spend ratio `future_spend / hist_spend` | – | 550 |

**Best model:** `GradientBoostingRegressor(n_estimators=800, learning_rate=0.05, max_depth=6, subsample=0.8)`.
Round 1's best settings sat at the edge of its grid, so round 2 searched beyond it; depth 7 was worse, so the search stopped at 6.
The Kaggle score (563.64) lands within 4 points of the test RMSE, so the validation setup gave a realistic estimate.

### What did not help

- **Voting** (gradient boosting + random forest): test RMSE 572 with 90/10 weights, 612 with 50/50 — the forest was clearly weaker.
- **Extra interaction features** (`hist_spend` × membership, × satisfaction, ÷ recency): 579 — trees already form these by splitting.

## The bug I found

My best model on the test set — gradient boosting on the spend ratio (550) — never got a fair Kaggle score.
My cleaning cell modified the scoring data **in place**, and I re-ran it without reloading the file. On the second run the gaps
were already filled, so the missing-value indicators became 0 for every scoring customer, and 2,667 of the 10,000 predictions in
my last two uploads were made as if those values were known. Training and test data were unaffected, so all test RMSEs are valid.
`PAC_Other_Models.ipynb` rebuilds both affected files exactly and writes corrected versions.

**Lessons:** keep data preparation in one function that never mutates its inputs, check every upload against the training
pipeline, and treat a surprisingly worse score as a bug to find, not just leaderboard noise. (Leaderboard noise is real: the same
model's RMSE ranges from about 518 to 612 across random 3,000-customer subsets.)

## How to run

1. Download `analysis_data.csv` and `scoring_data.csv` from the Kaggle competition page (course access required).
2. Put them in the same folder as the notebooks.
3. Run `PAC_Best_Submission.ipynb` top to bottom (about 4 minutes). Grid searches are off by default; set `RUN_GRID_SEARCH = True` to re-run them.

Python 3.13, pandas, NumPy, scikit-learn, matplotlib.
