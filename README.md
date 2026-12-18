# LA Business Location & Duration

**Can you tell from an address whether a Los Angeles business will last five years?**

Final project for CIS 5450 (Big Data Analytics) at the University of Pennsylvania, by [Harry Li](https://github.com/FlandiaYingman), [Manny Levine](https://github.com/MannyLevine), [Nicola Chiandetti](https://github.com/nessuno7) and [Tomi Adenekan](https://github.com/tominekan).

We joined LA's public listing of 1.67M businesses with its database of 1.04M street addresses, then trained models to predict whether a business survives more than five years based on where and when it opened.

**Short answer:** partly. Our best model reaches a ROC-AUC of 0.637. Exact coordinates carry most of the signal, while district-level census data adds almost nothing.

![Business density and closure rate across Los Angeles](images/hexbin.png)

## Results

Test-set performance at predicting 5+ year survival:

| Model | ROC-AUC | Accuracy | Precision | Recall |
|---|---:|---:|---:|---:|
| Logistic regression (L1, baseline) | 0.544 | 0.532 | 0.578 | 0.540 |
| Random forest | 0.630 | 0.600 | 0.601 | **0.802** |
| **Gradient boosting + SMOTE** | **0.637** | 0.593 | **0.637** | 0.598 |

Bootstrapping the test set 1,000 times gave these 95% confidence intervals for the difference in AUC:

| Comparison | Difference in AUC |
|---|---|
| Random forest vs. logistic regression | +0.081 to +0.091 |
| Gradient boosting vs. logistic regression | +0.087 to +0.098 |
| Gradient boosting vs. random forest | +0.004 to +0.009 |

The non-linear models clearly beat the baseline. The gap between the two is real but small.

## What we learned

- **Where you are matters more than which district you're in.** Latitude and longitude make up about 60% of the random forest's feature importance. The opening year adds another 25%.
- **Census features are weak on their own.** In a regression across the 15 council districts, no income, poverty, education, language or housing coefficient was statistically significant.
- **Framing the question mattered more than the choice of model.** We first tried to predict lifetime in days, and neither linear regression, a random forest nor a PyTorch neural network meaningfully beat guessing the average. Asking "will it last five years?" gave us a question the data could partly answer.

### The target we almost got wrong

Predicting whether a business has closed looks natural, but a business opened in 2001 has had far longer to close than one opened in 2015. A model would mostly learn "older businesses close more often."

We kept only businesses opened from 2000 to 2015 and predicted survival past five years instead, so every business had enough time to qualify.

![Closure rate compared with five-year survival rate by opening year](images/target_reframe.png)

## How it works

1. **Clean (DuckDB).** Filter 1.67M listings to LA County cities, remove invalid dates, and keep businesses opened from 2000 to 2015. This leaves 405,377 businesses.
2. **Parse addresses (Polars and regex).** Split strings like `1326 W 184TH STREET` into house number, direction, street name and street type.
3. **Geocode.** Match each business to the city address database by street name, house number and street type. If there is no exact match, use the nearest house number on the same street.
4. **Check for bias.** Businesses we couldn't geocode had a 49.5% five-year survival rate, against 54.7% for those we could. The difference is modest but not zero.
5. **Model (scikit-learn, imbalanced-learn, PyTorch).** Train on the 274,668 geocoded rows with a stratified 80/20 split, 5-fold cross-validation and randomized hyperparameter search. SMOTE is applied only inside the training folds.

## Run it

The notebook was written for Google Colab and downloads the data itself.

1. Open [`Github_Copy_of_LABusinessDurationAnalysis.ipynb`](Github_Copy_of_LABusinessDurationAnalysis.ipynb) in Colab.
2. Run all cells. The two city datasets are large, and the hyperparameter searches take a while.

To run it elsewhere, change the `/content/dataset` paths and install:

```sh
pip install duckdb pandas polars pyarrow scikit-learn imbalanced-learn xgboost statsmodels torch folium matplotlib scipy
```

Some numbers will shift between runs. The city updates its data, businesses that are still open are measured up to the current date, and some of the regression experiments use unseeded random samples.

The gradient boosting and bootstrap figures above come from our final presentation, because the saved notebook doesn't include the output of those cells.

| File | Contents |
|---|---|
| `Github_Copy_of_LABusinessDurationAnalysis.ipynb` | Full analysis with charts and commentary |
| `github_copy_of_labusinessdurationanalysis.py` | The same code exported as a script, for easier reading |

## Limitations

- **No business type.** The industry field was often blank, so the models can't tell a restaurant from a law firm. This is probably the biggest missing signal.
- **Coarse census data.** We only had figures for 15 council districts, not individual neighborhoods.
- **Random splits.** Nearby businesses can land in both the training and test sets. Holding out whole neighborhoods would be a stricter test.

With more time, we would add industry codes and census-tract data, and try a survival model such as Cox regression.

## Data sources

- [Listing of All Businesses](https://data.lacity.org/resource/r4uk-afju.csv), City of Los Angeles
- [Addresses in the City of Los Angeles](https://data.lacity.org/resource/4ca8-mxuh.csv), City of Los Angeles
- Council district census profiles, LA City Census
