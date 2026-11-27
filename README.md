# Coffee Origin Classification with KNN and Bootstrapped Confidence Intervals

Can chemical and sensory measurements of a coffee sample identify its origin class? This project tunes a standardized K-nearest-neighbours classifier with cross-validation, evaluates it on held-out data, and uses the bootstrap to quantify uncertainty in the average aroma score.

> Started as coursework for INF2179 (Machine Learning with Python) at the University of Toronto, then extended and rewritten as a standalone project.

## Data
180 coffee samples (60 per class, so perfectly balanced) with 13 numeric features: aroma, acidity, body, sweetness, bitterness, flavour notes, moisture, bean density, roast time and a processing score (`data/coffee.csv`).

## Approach
- Stratified 80/20 train/test split
- `Pipeline(StandardScaler, KNN)`, so scaling is fit only on training folds
- `k` tuned from 1 to 50 with 5-fold `GridSearchCV`
- Test-set accuracy, classification report and confusion matrix
- Bootstrap (10,000 resamples) for a 95% confidence interval on mean aroma

## Results

| Metric | Value |
|---|---|
| Best k | 32 |
| Cross-validated accuracy | 99.3% |
| Test accuracy (36 samples) | 100% |
| Mean aroma | 6.43 |
| 95% bootstrap CI for mean aroma | 6.30 to 6.56 |

![Tuning k](images/tuning_k.png)
![Bootstrap](images/bootstrap_aroma.png)

## Key findings
- The classes are highly separable with these features once they are standardized.
- 100% test accuracy comes from a small test set and a flat accuracy curve (19 values of `k` are within 1 point of the best), so read it as "easy problem", not "perfect model".
- The bootstrap distribution of mean aroma is narrow and bell-shaped, so the mean is estimated precisely.

## Run it
```bash
pip install -r requirements.txt
jupyter notebook coffee_origin_classification.ipynb
```
