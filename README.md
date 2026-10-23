# House Price Prediction

A regression project that predicts house prices from features like area, bedrooms, bathrooms and amenities. Built as part of my AI/ML learning journey.

**Dataset:** Kaggle Housing Prices dataset (545 rows, 12 features), included as `Housing.csv`.

## What I did

1. **Explored the data:** checked nulls, duplicates and summary statistics
2. **Correlation analysis:** plotted a heatmap to see which features relate to price
3. **Encoded categorical columns:** `LabelEncoder` for yes/no columns, `OrdinalEncoder` for `furnishingstatus`
4. **Handled outliers:** detected with the IQR method and clipped the price values
5. **Split the data:** 80% train, 20% test (`random_state=42`)
6. **Scaled the features:** `StandardScaler`, fit on train data only to avoid data leakage
7. **Trained and compared models:** a baseline, Linear Regression and KNN Regressor

## Results

Metric: Mean Absolute Error (MAE). Lower is better. Mean house price in the dataset: 4727387.96

| Model | MAE | Error vs. mean price | Improvement over baseline |
|---|---|---|---|
| Baseline (Dummy, always predicts the mean) | 1658616.66 | 35.1% | none |
| KNN Regressor | 953714.68 | 20.2% | 42.5% |
| Linear Regression | 882540.38 | 18.7% | 46.8% |

**Takeaways**
- Both models beat the baseline clearly, so they learned real patterns.
- Linear Regression performed best, likely because the dataset is small and many features relate to price in a roughly linear way.

## What I learned

- Why a baseline model matters when judging results
- The difference between `fit`, `transform` and `fit_transform`, and why the scaler must be fit on training data only
- Why `random_state` is needed for a fair comparison between models

## Status

In progress. Next steps:
- [ ] Add Random Forest and Decision Tree regressors
- [ ] Add RMSE and R² metrics
- [ ] Use cross-validation for more reliable results
- [ ] Try feature engineering (for example, total rooms)

## How to run

```bash
pip install -r requirements.txt
jupyter notebook house_price_prediction.ipynb
```

**Libraries:** pandas, numpy, seaborn, matplotlib, scikit-learn
