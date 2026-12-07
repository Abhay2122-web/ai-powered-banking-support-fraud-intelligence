# Model improvement and leakage investigation

## NLP intent classifier
- The supplied ticket dataset has 200 rows, 66 exact unique query strings and 47 unique normalized templates.
- Amounts, dates and reference identifiers are normalized before grouping.
- One representative per normalized template is retained for a stratified 75/25 grouped holdout. This prevents identical or templated variants from crossing the train/test boundary.
- Current result: 75.0% accuracy on 12 held-out templates. This is a small evaluation set, so the score is uncertain and should not be presented as production performance.

## Fraud classifier
- The supplied data has 2,000 transactions and 12.2% fraud prevalence.
- `is_international` and `geo_anomaly_flag` perfectly coincide with fraud in the supplied dataset. `merchant_category` and `city` also perfectly identify fraud for several categories/locations; `transaction_type` contains categories with only fraud examples. These fields are therefore excluded from the primary model along with `velocity_flag`, `high_amount_flag` and `fraud_reason`.
- Primary model features: `amount_inr`, `hour_of_day`, `day_of_week`.
- Current holdout result: 91.25% accuracy, ROC-AUC 0.957, average precision 0.872. Confusion matrix (actual rows 0/1, predicted columns 0/1): [[325, 26], [9, 40]]. Fraud recall is 81.6% and fraud precision is 60.6%.
- Five-fold cross-validation is run only on the training partition. Mean ROC-AUC is approximately 0.930.
- `fraud_leakage_diagnostics.csv` records label associations for excluded features.

## Interpretation
A lower score after removing suspicious features is a more honest estimate under this synthetic dataset. The remaining features can still reflect the synthetic label-generation process. Results are prototype-dataset results, not real-world bank fraud performance.

## Dashboard integration
The Transaction Risk Check UI now asks only for amount, hour and day because those are the features used by the improved model. Old flags and categorical inputs are not used for prediction. The prediction function retains its old argument signature for compatibility with any other code calling it.
