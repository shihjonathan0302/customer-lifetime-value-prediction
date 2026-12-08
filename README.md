# Customer Lifetime Value Prediction

Predicting how much each customer of an online retailer will spend over the next 12 months, so the business can spot
high-value customers early. Individual Kaggle competition for **APAN 5200 Applied Machine Learning I**,
Columbia University, M.S. in Applied Analytics, Fall 2026.

**Result:** tuned gradient boosting with a **Kaggle RMSE of 563.64**, 52% lower than a linear regression baseline.

> The dataset was provided for course use only and is not included in this repository.

## Data

- 40,000 customers with 18 predictors (demographics, shopping history, device, engagement, satisfaction, membership tier) and the target `future_spend`
- 10,000 scoring customers to predict
- Scored by RMSE (lower is better)

## Approach

1. **Explore:** the target is heavily right-skewed; past purchase behavior and membership tier are the strongest signals.
2. **Split:** 70/30 train/test, stratified on the target.
3. **Clean:** median imputation with missing-value indicators, one-hot encoding of categorical variables.
4. **Engineer:** `hist_spend = purchase_frequency × average_order_value`, an estimate of last year's spend and the top predictor (r = 0.72).
5. **Model and tune:** compared linear regression, decision trees, random forest and gradient boosting, tuned with 5-fold cross-validation grid search.

## Results

| Model | Test RMSE |
|---|---|
| Linear regression | 1,195 |
| Decision tree, tuned | 841 |
| Random forest, tuned | 701 |
| **Gradient boosting, tuned** | **568** (Kaggle 563.64) |

Best model: `GradientBoostingRegressor(n_estimators=800, learning_rate=0.05, max_depth=6, subsample=0.8)`.

## Files

| File | Contents |
|---|---|
| `PAC_Best_Submission.ipynb` | Full workflow for the best model, from loading the data to the submission file |
| `PAC_Other_Models.ipynb` | The other models and experiments |
| `PAC_Report.pdf` | Written report |
| `PAC_Presentation_Slide.pdf` | One-slide summary |

## How to run

Put `analysis_data.csv` and `scoring_data.csv` in the same folder and run `PAC_Best_Submission.ipynb` top to bottom
(Python 3.13, pandas, NumPy, scikit-learn, matplotlib).
