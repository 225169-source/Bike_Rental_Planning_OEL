# Bike Rental Planning OEL

A small Streamlit website for a bicycle-rental operator. It estimates rentals per hour and separately predicts whether demand will reach the 100-bike planning cutoff.

## Decision and cutoff

- **User:** bicycle-rental operator planning where to position extra bicycles.
- **Regression question:** how many bikes may be rented during the selected hour?
- **Alert question:** will hourly rentals be at least 100?
- **Cutoff:** 100 or more rentals. This is the capacity boundary in the OEL scenario.
- **Error trade-off:** a false negative misses a high-demand hour and can leave customers without bicycles. A false positive can lead to an unnecessary repositioning/delivery. Recall is the primary validation metric; precision and other measures are reported to make the trade-off visible.

## Dataset and cleaning

Use the hourly `hour.csv` from the UCI Bike Sharing dataset (17,379 hourly records, 2011–2012). The project reports data types, missing values and exact duplicate rows before modeling. `instant` is only an identifier; `dteday` is used to order records and is not a predictor. `casual` and `registered` are excluded because their sum is `cnt`, which would reveal the regression target. Each row is an hourly observation, so repeated rental counts at different times are retained.

The target is `cnt`, measured in bikes rented per hour. The binary label is 1 when `cnt >= 100`, otherwise 0. Predictors known at planning time are `season`, `yr`, `mnth`, `hr`, `holiday`, `weekday`, `workingday`, `weathersit`, `temp`, `hum`, and `windspeed`. In this dataset, weekday 0 is Sunday and weekday 6 is Saturday; seasons are 1=spring, 2=summer, 3=fall and 4=winter. Temperature, humidity and windspeed are stored on normalized source scales; the app converts temperature (°C) and humidity (%) to those scales and asks for windspeed in the source's 0–67 scale.

Dataset citation: Fanaee-T, H. (2013). *Bike Sharing*. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894. The dataset is licensed CC BY 4.0.

## Project structure

```text
Bike_Rental_Planning_OEL/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── data/
│   └── hour.csv
├── model/                 # created by training
│   └── models.joblib
└── outputs/               # created by training
    ├── average_rentals_by_hour.png
    ├── confusion_matrix.csv
    ├── confusion_matrix.png
    ├── demo_checks.csv
    ├── split_class_counts.csv
    ├── test_metrics.json
    ├── test_predictions.csv
    └── validation_comparison.csv
```

## Run on Windows PowerShell

1. Install Python 3.10 or newer and open this project folder in VS Code.
2. Open **Terminal → New Terminal**. Confirm the terminal path is this project folder.
3. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

4. Install packages:

   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

5. Confirm `data\hour.csv` exists, then train and evaluate:

   ```powershell
   python .\train_model.py
   ```

   Training creates `model\models.joblib` and the files under `outputs\`.
6. Start the website:

   ```powershell
   python -m streamlit run .\app.py
   ```

7. Open the local URL printed in the terminal (normally `http://localhost:8501`). Enter one scenario and select **Predict rentals and check alert**.
8. Stop Streamlit with **Ctrl+C** in the terminal.

The input page and example prediction are shown below. The demo scenarios and expected model outputs are also recorded in `outputs/demo_checks.csv` so you can compare the website with the Python pipeline.

## Method and evaluation

Rows are sorted by date and hour and split chronologically: first 60% for training, next 20% for validation, final 20% for test. Model comparison uses only the validation set. The test set is reserved for a final check after choosing a classifier. Imputers, encoders and scaling are kept inside scikit-learn pipelines and fitted on training data only.

- Regression: Linear Regression compared with a baseline that always predicts the training median. Report validation and test MAE in bikes per hour.
- Classification: Logistic Regression, Decision Tree, Random Forest and Support Vector Machine. Recall is primary because missed high-demand periods are costly; precision, F1, accuracy and the test confusion matrix are also reported.
- The selected classifier and regression pipeline, feature order, units, cutoff and class labels are saved together in `model/models.joblib`.
- Linear Regression can mathematically return a negative value even though bike counts cannot be negative. The website and reported regression predictions floor such values at zero; no upper cap is applied.

## Reproducible demo checks

- One observation below 100 rentals (classifier should show no high-demand alert).
- One observation predicted at or above 100 rentals (classifier should show high-demand alert).
- One valid input near the threshold; compare the estimate and alert because they come from separate models.
- Invalid and out-of-range inputs are blocked by Streamlit widgets.

The historical dataset is limited and the models do not use live conditions. Treat both outputs as planning aids for this assignment, not guarantees.

## Investigation and results

- Dataset inspection: 17,379 rows, 17 columns, 0 missing cells, 0 exact duplicates.
- The binary label is `1` when hourly rentals are at least 100; otherwise it is `0`.
- Chronological split: 10,427 training rows, 3,476 validation rows, and 3,476 test rows. Both classes occur in all three partitions.
- Pandas grouped summary: average rentals are low overnight, rise in the morning, and peak in late afternoon. This pattern supports using the hour field.
- Validation regression MAE: Linear Regression = **106.43 bikes/hour**; training-median baseline = **199.60 bikes/hour**.
- Test regression MAE: Linear Regression = **98.77 bikes/hour**; training-median baseline = **182.88 bikes/hour**.

| Classifier | Validation recall | Validation precision | Validation F1 | Validation accuracy |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.978 | 0.900 | 0.937 | 0.907 |
| Decision Tree | 0.926 | 0.941 | 0.933 | 0.907 |
| Random Forest | 0.933 | 0.978 | 0.955 | 0.938 |
| Support Vector Machine (SVM) | 0.948 | 0.973 | 0.961 | 0.945 |

Logistic Regression was selected because it had the highest validation recall. Recall is the primary metric because a false negative means missing a high-demand hour and possible bicycle shortage. Its lower precision means more false alerts than some alternatives; staff should verify an alert before repositioning bicycles.

On the held-out test set, Logistic Regression recall was **0.957**, precision **0.919**, F1 **0.938**, and accuracy **0.913**. Confusion matrix, with rows = actual `[below 100, 100 or more]` and columns = predicted `[below 100, 100 or more]`, is `[[911, 200], [101, 2264]]`. Thus, the test set had 911 true negatives, 200 false positives, 101 false negatives, and 2,264 true positives.

![Average rentals by hour](outputs/average_rentals_by_hour.png)

![Test confusion matrix](outputs/confusion_matrix.png)

## Demo checks

The reproducible Python examples and their exact predictions are in `outputs/demo_checks.csv`. They include a below-cutoff example, a high-demand example, and an example where the regression estimate and alert differ. The widget constraints block out-of-range entries; demonstrate this by attempting a value outside the shown range and confirming that it cannot be submitted. The screenshots below show the input form and an example result.

### Streamlit demonstration screenshots

![Bike Rental Planner input form](screenshots/streamlit_inputs.png)

![Example prediction and high-demand alert](screenshots/streamlit_demo.png)
