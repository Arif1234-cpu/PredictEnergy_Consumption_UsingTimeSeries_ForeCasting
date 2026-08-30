# Electricity Consumption Forecasting ⚡

A time-series forecasting project that predicts **hourly electricity consumption** using **XGBoost** and time-based features.

## 📌 Overview

Electricity demand changes significantly depending on time and recurring patterns. The goal of this project is to learn these patterns from historical consumption data and predict demand for future timestamps.

### Approach

- Load and preprocess historical electricity consumption data
- Convert timestamps into a proper `DatetimeIndex`
- Perform exploratory data analysis
- Extract time-based features
- Split the data chronologically into training and testing sets
- Train an XGBoost regression model
- Evaluate predictions using RMSE
- Visualize actual vs. predicted consumption

## 📊 Dataset

The dataset contains historical hourly electricity consumption records.

| Column | Description |
|---|---|
| `Datetime` | Timestamp of electricity consumption |
| `PJME_MW` | Electricity consumption in megawatts (MW) |

The data contains multiple years of hourly observations, making it useful for studying daily, weekly, seasonal, and yearly demand patterns.

> Since this is time-series data, the train/test split is chronological rather than random.

## 🔍 Feature Engineering

Time-based features are extracted from the datetime index:

```python
df['hour'] = df.index.hour
df['dayofweek'] = df.index.dayofweek
df['quarter'] = df.index.quarter
df['month'] = df.index.month
df['year'] = df.index.year
```

These features help the model learn patterns such as:

- Daytime vs. nighttime demand
- Weekday vs. weekend demand
- Seasonal changes
- Yearly trends
- Quarterly patterns

## 🤖 Model

The project uses an **XGBoost Regressor** for forecasting.

```python
reg = xgb.XGBRegressor(
    n_estimators=2000,
    learning_rate=0.01,
    max_depth=5,
    objective='reg:squarederror',
    early_stopping_rounds=50,
    eval_metric='rmse'
)
```

### Why XGBoost?

- Handles nonlinear relationships
- Captures interactions between features
- Performs well on structured data
- Supports regularization
- Supports early stopping
- Efficient gradient boosting algorithm

## 📈 Evaluation

The primary evaluation metric is **Root Mean Squared Error (RMSE)**.

```python
from sklearn.metrics import mean_squared_error

rmse = mean_squared_error(
    y_test,
    predictions
) ** 0.5

print("RMSE:", rmse)
```

A lower RMSE indicates smaller prediction errors.

MAE can also be used:

```python
from sklearn.metrics import mean_absolute_error

mae = mean_absolute_error(y_test, predictions)
print("MAE:", mae)
```

## 📉 Actual vs Predicted

The model predictions are compared with the actual consumption values:

```python
ax = df[['PJME_MW']].plot(figsize=(15, 5))
df['prediction'].plot(ax=ax, style='.')

plt.legend(['Truth Data', 'Predictions'])
ax.set_title('Raw Data and Prediction')
plt.show()
```

The visualization helps identify how well the model captures overall trends, seasonal behavior, demand peaks, and drops.

## ⚠️ Model Limitation

A model based mainly on calendar/time features can learn general patterns but may struggle to reproduce sharp demand peaks and sudden changes.

Electricity consumption is strongly influenced by **recent historical demand**, which basic time features do not directly provide.

### Possible Improvement: Lag Features

```python
df['lag_1'] = df['PJME_MW'].shift(1)
df['lag_24'] = df['PJME_MW'].shift(24)
df['lag_168'] = df['PJME_MW'].shift(168)
```

- `lag_1` → previous hour
- `lag_24` → same hour previous day
- `lag_168` → same hour previous week

These features can help the model capture short-term and weekly demand patterns more effectively.

## 🚀 Future Improvements

- Add lag features
- Add rolling mean and standard deviation features
- Tune XGBoost hyperparameters
- Compare with Random Forest
- Establish a baseline forecasting model
- Perform feature importance analysis
- Perform residual/error analysis
- Experiment with dedicated time-series models

## 💡 Key Learning Outcomes

- Time-series data preprocessing
- Datetime indexing with Pandas
- Time-based feature engineering
- Chronological train/test splitting
- XGBoost regression
- Early stopping
- RMSE and MAE evaluation
- Actual vs. predicted visualization
- Understanding limitations of basic forecasting models
- Importance of lag features in time-series forecasting
