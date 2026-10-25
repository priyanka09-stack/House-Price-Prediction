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
7. **Trained and compared models:** a baseline, Linear Regression, KNN, Decision Tree (`max_depth=5`) and Random Forest (`max_depth=5`)
8. **Cross-validated** with 5 folds on the training data
9. **Rebuilt the models with Pipelines** and confirmed they give the same test results

## Results

Metric: Mean Absolute Error (MAE). Lower is better. Mean house price in the dataset: 4727387.96

### Test set (20% held-out data)

| Model | MAE | RMSE | R² | Error vs. mean price |
|---|---|---|---|---|
| Baseline (Dummy, always predicts the mean) | 1658616.66 | - | - | 35.1% |
| **Linear Regression** | **882540.38** | **1140062** | **0.678** | **18.7%** |
| KNN Regressor | 953714.68 | 1280397 | 0.594 | 20.2% |
| Random Forest (depth 5) | 1001270.41 | 1258997 | 0.608 | 21.2% |
| Decision Tree (depth 5) | 1107003.34 | 1439124 | 0.487 | 23.4% |

### Cross-validation (5-fold, on training data)

| Model | Mean MAE |
|---|---|
| **Linear Regression** | **715660.10** |
| Random Forest (depth 5) | 738818.57 |
| KNN Regressor | 754078.42 |
| Decision Tree (depth 5) | 873744.36 |

## Takeaways

- Every model beat the baseline, so they learned real patterns from the features.
- Linear Regression was the best model on both the test set and in cross-validation. It cut the baseline error by about 47%.
- The Decision Tree was the weakest in both. A single shallow tree is less stable than the other models.
- Random Forest and KNN were close to each other, and their order changed between the test set and cross-validation, so the difference between them is small.
- The dataset is small, and house prices seem to depend on features in a fairly straight-line way, which suits Linear Regression.
- Cross-validation MAE is lower than test MAE for every model, which suggests this particular test split is somewhat harder than average.

## What I learned

- Why a baseline model matters when judging results
- The difference between `fit`, `transform` and `fit_transform`, and why the scaler must be fit on training data only
- Why `random_state` is needed for a fair comparison between models
- Overfitting and how `max_depth` controls it in tree models
- How cross-validation gives more reliable results than a single split
- How `Pipeline` removes repeated code and prevents data leakage

## Limitations

- Small dataset (545 rows), so results can change noticeably between splits
- Price outliers were clipped before the train/test split, so the test targets were also clipped
- Cross-validation was run on already-scaled training data, which leaks a small amount of information between folds. Pipelines avoid this.
- Hyperparameters (`max_depth`, `n_neighbors`) were not tuned

## Next steps

- [ ] Try Random Forest with deeper trees (`max_depth=None`)
- [ ] Tune hyperparameters with `GridSearchCV`
- [ ] Run cross-validation through the Pipelines
- [ ] Try feature engineering (for example, total rooms)
- [ ] Check feature importance from the Random Forest

## How to run

```bash
pip install -r requirements.txt
jupyter notebook house_price_prediction.ipynb
```

**Libraries:** pandas, numpy, seaborn, matplotlib, scikit-learn