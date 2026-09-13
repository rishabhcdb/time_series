# Cinema Audience Forecasting: Time-Series Regression with LightGBM

End-to-end forecasting pipeline predicting daily audience counts across thousands of cinema theaters from a fragmented, multi-source dataset. Built on engineered time-series features from a minimal three-column base table, with leakage-aware validation and recursive multi-step inference.

| Metric | Result |
|---|---|
| Leaderboard score | **0.42 R²** - top 95th percentile of submissions |
| Validation MAE (pre-tuning) | 13.38 |
| Validation MAE (post-tuning) | **12.75** |
| Datasets provided | 5 |
| Datasets used | 1 (by design, see below) |

---

## The Problem

Predict daily `audience_count` per theater given historical booking and visit data spanning two internal systems (`booknow`, `cinePOS`) across five separate tables.

## Data Audit

Before any modeling, each dataset was checked for coverage against the target table:

| Dataset | Coverage vs. target | Decision |
|---|---|---|
| `booknow_visits` | 100% - contains the target | Kept |
| `booknow_theaters` | 38% of theaters | Dropped |
| `booknow_booking` | 36% of theaters | Dropped |
| `cinePOS_theaters` / `cinePOS_booking` | 13,161 theater IDs vs. 301; cross-system map covers only 150 | Dropped |
| `date_info` | 100%, but redundant | Dropped |

Merging on 36–38% coverage would have injected noise or dropped most rows. The pipeline was instead built entirely on `booknow_visits`, investing the saved effort into feature engineering.

## Feature Engineering

Built from three raw fields (theater ID, date, audience count):

| Category | Features |
|---|---|
| Calendar | year, month, day, day-of-week, day-of-year, ISO week, quarter, season flags |
| Cyclical encoding | sine/cosine of month, day, day-of-week - preserves periodic boundaries (Dec → Jan) |
| Outlier handling | per-theater IQR + 3σ flagging; target capped at 99th percentile per theater |
| Lags | 1, 7, 14, 21, 28, 35, 42 days, per theater |
| Rolling windows | mean, std, max, min over 7/14/21/28 days; rolling linear-trend slope |
| Theater aggregates | historical mean, std, count per theater (static covariates) |
| Split | date-ordered train/validation split - no random shuffling |

## Model Selection

| Model | Outcome |
|---|---|
| LightGBM | Best accuracy, fastest training - selected |
| XGBoost | Competitive accuracy, slower |
| Random Forest | Weaker accuracy, slow on high-dimensional lag features |
| Gradient Boosting | Weaker accuracy, slowest |
| KNN | Weakest - poor fit for high-dimensional structured data |

## Tuning

`TimeSeriesSplit` cross-validation (not k-fold, which would leak future folds into past training data) over `num_leaves`, `learning_rate`, `min_child_samples`, `n_estimators`.

**MAE: 13.38 → 12.75**

## Inference

Lag/rolling features at prediction time depend on values the model hasn't yet seen, so inference runs recursively per theater: each day's prediction feeds forward into the next day's features. Theaters with no training history fall back to a global mean.

---

## Engineering Highlights

- Audited 5 datasets for coverage before writing model code; discarded 4 on evidence, not assumption
- Built a full lag/rolling/cyclical feature set from a 3-column base table
- Leakage-aware validation throughout - no random shuffling at any stage
- Controlled comparison across 5 algorithm families before committing to one
- Recursive inference loop respecting causal dependency of lags on prior predictions, with defined fallback for unseen theaters

## Tech Stack

Python, pandas, NumPy, LightGBM, scikit-learn (`StandardScaler`, `LabelEncoder`, `TimeSeriesSplit`, `GridSearchCV`), Matplotlib

## Project Structure

```
├── Time-series-Full-notebook.ipynb   # EDA, feature engineering, model selection, tuning, forecasting
└── README.md
```

## Running the Notebook

1. Place the competition dataset under `/kaggle/input/Cinema_Audience_Forecasting_challenge/`
2. `pip install pandas numpy lightgbm scikit-learn matplotlib`
3. Run sequentially - EDA section documents the coverage analysis behind each dataset's inclusion/exclusion

---

## Key Takeaway

The largest lever on performance was not algorithm choice - it was feature engineering on a deliberately narrow, verified dataset. Recognizing when to exclude available data, and justifying it with a coverage analysis, mattered as much as the lag and rolling-window features themselves.
