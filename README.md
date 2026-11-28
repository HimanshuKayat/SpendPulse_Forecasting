# GDELT Delhi Event Forecasting Using TimesFM 3.0

## 1. Project Overview

This project investigates the application of Google's Time Series Foundation Model (TimesFM 3.0) for forecasting event-related indicators derived from the Global Database of Events, Language, and Tone (GDELT).

The experiment focuses on forecasting daily average GoldsteinScale and AvgTone values for events associated with Delhi, India.

The objective is to evaluate the zero-shot forecasting capabilities of a pretrained time-series foundation model and compare its predictive performance against conventional statistical forecasting methods.

## 2. Research Objectives

- Evaluate TimesFM 3.0 on real-world event time-series data.
- Forecast future GoldsteinScale and AvgTone values.
- Investigate relationships between event intensity and media sentiment.
- Evaluate multivariate forecasting performance.
- Compare TimesFM against statistical baseline methods.
- Assess the model's ability to capture trends and daily fluctuations.
- Establish a benchmark for future hyperparameter optimization.
- Maintain a reproducible forecasting and evaluation pipeline.

## 3. Data Source

Source: GDELT Project

Official website: https://www.gdeltproject.org/

GDELT is a global event-monitoring database that extracts structured information from news media, including event classifications, geographical information, event intensity and media tone.

The dataset used in this experiment contains event records associated with Delhi.

### Dataset Files

| File | Description |
|---|---|
| gdelt_delhi_aligned.csv | Historical event-level dataset |
| prediction.xlsx | Held-out testing dataset |

### Dataset Variables

| Variable | Description |
|---|---|
| GlobalEventID | Unique GDELT event identifier |
| SQLDATE | Date associated with the event |
| Actor1Name | Primary actor involved in the event |
| Actor2Name | Secondary actor involved in the event |
| EventCode | Detailed CAMEO event classification |
| EventBaseCode | Broader event classification |
| Event Description Level 1 | High-level event description |
| Event Description Level 2 | Intermediate event description |
| Event Description Level 3 | Detailed event description |
| GoldsteinScale | Theoretical conflict or cooperation intensity |
| AvgTone | Average media tone associated with the event |
| ActionGeo_CountryCode | Country code of the event location |
| ActionGeo_FullName | Geographical name of the event location |
| ActionGeo_Lat | Latitude of the event location |
| ActionGeo_Long | Longitude of the event location |

## 4. Target Variables

### 4.1 GoldsteinScale

GoldsteinScale assigns a theoretical score between -10 and +10 to event categories based on their potential impact on political stability.

- Negative values generally represent conflict-oriented events.
- Positive values generally represent cooperation-oriented events.
- Values near zero indicate relatively neutral event classifications.

The daily average GoldsteinScale is calculated by aggregating the GoldsteinScale values of event records associated with each date.

### 4.2 AvgTone

AvgTone represents the average sentiment or tone of media documents associated with an event.

- Negative values indicate negative media tone.
- Positive values indicate positive media tone.
- Values near zero indicate relatively neutral tone.

The daily average AvgTone is calculated by aggregating event-level tone values for each date.

These variables measure different aspects of events and should not be interpreted as direct measurements of public sentiment or actual political stability.

## 5. Experimental Configuration

| Parameter | Configuration |
|---|---|
| Geographical scope | Delhi, India |
| Historical observations | 419 daily observations |
| Testing observations | 31 daily observations |
| Total daily observations | 450 |
| Testing event records | 36,566 |
| Testing start date | 15 October 2026 |
| Testing end date | 14 November 2026 |
| Forecast frequency | Daily |
| Forecast horizon | 31 days |
| Number of target variables | 2 |
| Forecasting approach | Multivariate |
| Learning approach | Zero-shot inference |
| Evaluation strategy | Fixed-origin out-of-sample evaluation |
| Execution environment | Google Colab |
| Computational backend | PyTorch |

The historical observations are used as model context rather than as a dataset for training neural network weights.

## 6. Data Preprocessing

The original dataset contains multiple event records for individual dates. TimesFM requires numerical time-series observations, so the event-level data is transformed into daily numerical series.

### Preprocessing Workflow

1. Load the historical event dataset.
2. Parse SQLDATE into a valid datetime format.
3. Convert GoldsteinScale and AvgTone into numerical values.
4. Handle invalid or missing target values.
5. Group event records by date.
6. Calculate daily average GoldsteinScale.
7. Calculate daily average AvgTone.
8. Calculate daily event counts.
9. Sort observations chronologically.
10. Check date coverage and temporal continuity.
11. Construct the numerical input matrix.
12. Generate forecasts using historical observations only.

### Aggregation

Daily Average GoldsteinScale:

    Sum of valid GoldsteinScale values for a date
    / Number of valid GoldsteinScale observations for that date

Daily Average AvgTone:

    Sum of valid AvgTone values for a date
    / Number of valid AvgTone observations for that date

The resulting time series contains:

- date
- avg_goldstein
- avg_tone
- event_count
- goldstein_count
- tone_count

Daily event counts are retained for analysis but are not used as additional forecasting inputs in the original experiment.

Textual event descriptions, actor names and geographical coordinates are not vectorized or passed directly into the model.

## 7. Forecasting Model

### Google TimesFM 3.0

TimesFM stands for Time Series Foundation Model.

It is a pretrained Transformer-based forecasting model developed by Google Research for numerical time-series forecasting.

The model uses learned representations of historical numerical observations to generate future forecasts without requiring task-specific training.

### Model Architecture

TimesFM 3.0 uses a Stacked Mixing Transformer architecture incorporating temporal and cross-variable attention mechanisms.

Key architectural concepts include:

- Numerical input embeddings
- Input patching
- Temporal attention
- Variate attention
- Transformer layers
- Internal normalization
- Forecast output heads
- Quantile forecasting

Temporal attention helps identify relationships across historical time steps.

Variate attention enables the model to process relationships between multiple input variables.

### Model Checkpoint

    google/timesfm-3.0-pytorch

The checkpoint contains pretrained model weights and is retrieved from Hugging Face.

The checkpoint is not stored inside this repository.

The original pretrained weights remain unchanged throughout the experiment.

### Technical References

GitHub:
https://github.com/google-research/timesfm

Hugging Face:
https://huggingface.co/google/timesfm-3.0-pytorch

## 8. Role of PyTorch

PyTorch is the deep learning computational framework used by TimesFM.

Its responsibilities include:

- Loading pretrained model weights.
- Handling multidimensional numerical tensors.
- Performing matrix multiplication.
- Executing Transformer layers.
- Performing attention calculations.
- Supporting GPU-accelerated inference.
- Generating numerical forecasts and quantiles.

PyTorch is the computational backend, whereas TimesFM is the forecasting model.

CUDA-compatible GPU acceleration is selected when available.

## 9. Model Configuration

The original experiment uses the following configuration:

    from timesfm3 import TimesFM3Evaluator, ModelConfig

    config = ModelConfig(
        checkpoint_path="google/timesfm-3.0-pytorch",
        per_core_batch_size=4,
        device=device
    )

    forecaster = TimesFM3Evaluator(config)

Forecasting configuration:

    outputs = list(
        forecaster.predict_batch(
            contexts=[context],
            horizon=31,
            return_quantiles=True,
            use_symmetric_averaging=False
        )
    )

| Parameter | Value |
|---|---|
| Checkpoint | google/timesfm-3.0-pytorch |
| Context length | 419 |
| Forecast horizon | 31 |
| Batch size | 4 |
| Symmetric averaging | False |
| Return quantiles | True |
| External covariates | None |
| Fine-tuning | Not performed |

The exact source-code and checkpoint revisions should be pinned in future experiments to improve reproducibility.

## 10. Model Input and Output

### Input

The historical observations are converted into a numerical matrix.

    Input shape: (2, 419)

    Variable 1: Daily average GoldsteinScale
    Variable 2: Daily average AvgTone

Total historical numerical values:

    2 x 419 = 838

### Output

    Forecast shape: (2, 31)

    Quantile shape: (2, 31, 9)

The model generates:

- 31 GoldsteinScale point forecasts.
- 31 AvgTone point forecasts.
- Nine forecast quantiles for each target and forecast date.

Total point forecasts:

    2 x 31 = 62

The quantiles represent different levels of forecast uncertainty rather than additional independent point predictions.

## 11. Internal Forecasting Workflow

    Historical event records
            |
            v
    Data cleaning and daily aggregation
            |
            v
    Numerical input matrix (2 x 419)
            |
            v
    TimesFM pretrained checkpoint
            |
            v
    Input normalization and patching
            |
            v
    Transformer-based representation learning
            |
            v
    Temporal and cross-variable attention
            |
            v
    Forecast output generation
            |
            v
    31-day GoldsteinScale and AvgTone forecasts
            |
            v
    Comparison against actual testing observations
            |
            v
    Evaluation metrics and visualizations

## 12. Zero-Shot Forecasting

Zero-shot forecasting refers to generating predictions using a pretrained model without updating its weights on the target dataset.

The experiment does not involve:

- Training TimesFM from scratch.
- Fine-tuning pretrained model weights.
- Backpropagation.
- Gradient descent.
- Task-specific neural network training.

The historical GDELT observations are supplied as inference context.

## 13. Baseline Forecasting Models

Three statistical baseline methods are implemented to determine whether TimesFM provides improvements over simpler forecasting techniques.

All baseline methods use historical observations only and are evaluated against the same 31-day testing period.

### 13.1 Naive Forecasting

The final historical observation is repeated across the entire forecasting horizon.

    Forecast(t+h) = Last historical observation

Implementation:

    np.repeat(history[-1], horizon)

This method assumes that the most recently observed value will remain unchanged.

### 13.2 Historical Mean Forecasting

The arithmetic mean of all historical observations is used as the prediction for every future date.

    Forecast(t+h) = Mean of historical observations

Implementation:

    np.repeat(history.mean(), horizon)

This method assumes that future values fluctuate around their historical average.

### 13.3 Seasonal Naive Forecasting

The final seven historical observations are repeated throughout the forecast horizon.

Implementation:

    np.resize(history[-7:], horizon)

This method assumes that the most recent weekly pattern will repeat.

### Baseline Evaluation

Each forecasting method generates 31 predictions per target variable.

| Model | Goldstein Predictions | Tone Predictions |
|---|---:|---:|
| TimesFM | 31 | 31 |
| Naive | 31 | 31 |
| Historical Mean | 31 | 31 |
| Seasonal Naive | 31 | 31 |

Total point predictions across all four methods: 248.

## 14. Evaluation Metrics

### Mean Absolute Error (MAE)

Measures the average absolute difference between actual and predicted observations.

    MAE = Mean(|Actual - Predicted|)

Lower values indicate smaller average prediction errors.

### Root Mean Squared Error (RMSE)

Measures prediction error while penalizing larger deviations more heavily.

    RMSE = SquareRoot(Mean((Actual - Predicted)^2))

Lower values indicate better performance.

### Symmetric Mean Absolute Percentage Error (sMAPE)

Measures absolute prediction error relative to the magnitudes of actual and predicted values.

    sMAPE = Mean(200 x |Actual - Predicted|
                 / (|Actual| + |Predicted|))

When both values are zero, the corresponding error contribution is treated as zero.

This metric can become difficult to interpret when values are close to zero or change signs.

### Coefficient of Determination (R2)

Measures forecasting performance relative to predicting the mean of the actual testing observations.

- 1 indicates perfect predictions.
- 0 indicates performance equivalent to the actual testing mean.
- Negative values indicate worse performance than that reference.

### Bias

Measures systematic overprediction or underprediction.

    Bias = Mean(Predicted - Actual)

Positive values indicate overprediction.

Negative values indicate underprediction.

### Pearson Correlation

Measures the linear relationship between actual and predicted observations.

A high correlation indicates similar movement but does not necessarily indicate small forecasting errors.

### Directional Accuracy

Measures how frequently the forecast correctly predicts the direction of change between consecutive daily observations.

The 31-day testing period provides 30 consecutive daily changes for this calculation.

### Actual Mean and Predicted Mean

Used to compare the average levels of the actual and forecasted time series.

## 15. TimesFM Evaluation Results

| Metric | GoldsteinScale | AvgTone |
|---|---:|---:|
| MAE | 0.3357 | 0.5948 |
| RMSE | 0.4201 | 0.8464 |
| sMAPE (%) | 100.7965 | 33.6737 |
| R2 | 0.3714 | 0.0816 |
| Bias | -0.1042 | -0.2686 |
| Pearson Correlation | 0.7440 | 0.5138 |
| Directional Accuracy (%) | 56.6667 | 56.6667 |
| Actual Mean | 0.2574 | -1.9071 |
| Predicted Mean | 0.1532 | -2.1756 |

## 16. Baseline Model Comparison

### GoldsteinScale

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| TimesFM 3.0 | 0.3357 | 0.4201 | 0.3714 |
| Naive | 0.5769 | 0.6583 | -0.5438 |
| Historical Mean | 0.6780 | 0.8363 | -1.4914 |
| Seasonal Naive | 1.2610 | 1.4300 | -6.2848 |

### AvgTone

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| TimesFM 3.0 | 0.5948 | 0.8464 | 0.0816 |
| Naive | 0.7060 | 0.9675 | -0.1998 |
| Historical Mean | 0.8702 | 1.0423 | -0.3925 |
| Seasonal Naive | 1.6996 | 2.1220 | -4.7721 |

## 17. Performance Improvement

The Naive method was the strongest of the three selected baseline methods for both target variables.

Relative error reduction is calculated as:

    Improvement (%) =
    ((Baseline Error - TimesFM Error) / Baseline Error) x 100

| Metric | GoldsteinScale | AvgTone |
|---|---:|---:|
| MAE reduction against Naive | 41.81% | 15.75% |
| RMSE reduction against Naive | 36.18% | 12.52% |

TimesFM outperformed all three selected baseline methods for both target variables during the evaluated testing period.

These percentages represent reductions in forecasting error and should not be interpreted as absolute model accuracy.

## 18. Result Interpretation

### GoldsteinScale

The model demonstrates promising predictive performance relative to the selected baselines.

The Pearson correlation of 0.7440 indicates a relatively strong positive linear relationship between actual and predicted observations.

However, the R2 of 0.3714 indicates that substantial daily variation remains unexplained.

The high sMAPE is partly attributable to actual and predicted GoldsteinScale values being close to zero and changing signs.

### AvgTone

The model demonstrates modest improvements over the strongest baseline.

The positive R2 indicates some predictive value, but the relatively low value of 0.0816 suggests limited ability to capture daily fluctuations.

The negative bias indicates that the model predicts more negative tone values on average than those observed during testing.

### Overall Assessment

TimesFM demonstrates useful forecasting capabilities relative to simple statistical methods on the selected testing period.

The results are more promising for GoldsteinScale than AvgTone.

Further testing is required before establishing consistent predictive reliability.

## 19. Data Leakage Prevention

The forecasting experiment uses a chronological historical-testing split.

The following safeguards are implemented:

- Historical observations are used as forecasting context.
- Actual testing observations are excluded from the original TimesFM input.
- TimesFM predictions are generated before loading actual testing data.
- Predictions are saved as a frozen forecast CSV.
- Testing observations are subsequently used for evaluation.
- Pretrained model weights remain unchanged.
- Baseline forecasting formulas use historical observations only.

Baseline predictions were generated after the testing dataset was loaded, but their forecasting formulas did not use testing observations.

Future experiments should freeze baseline predictions alongside TimesFM predictions before accessing actual testing values.

Because DATEADDED is unavailable in the cleaned dataset, historical point-in-time data availability cannot be independently established. The experiment should therefore be interpreted as a retrospective chronological holdout evaluation.

## 20. Repository Structure

    SpendPulse_Forecasting/
    |
    |-- notebooks/
    |   |-- timeFM.ipynb
    |
    |-- datasets/
    |   |-- gdelt_delhi_aligned.csv
    |   |-- prediction.xlsx
    |
    |-- results/
    |   |-- GDELT_TimesFM_Final_Report.xlsx
    |   |-- timesfm_frozen_forecast.csv
    |   |-- actual_vs_predicted_goldstein.png
    |   |-- actual_vs_predicted_tone.png
    |   |-- historical_forecast_goldstein.png
    |   |-- historical_forecast_tone.png
    |
    |-- README.md
    |-- .gitignore

## 21. Output Files

### timesfm_frozen_forecast.csv

Contains the original point forecasts generated by TimesFM before actual testing observations were loaded.

### GDELT_TimesFM_Final_Report.xlsx

Consolidated experimental report containing historical observations, testing observations, forecasts, evaluation metrics and baseline comparisons.

### actual_vs_predicted_goldstein.png

Visual comparison between actual and predicted daily GoldsteinScale values.

### actual_vs_predicted_tone.png

Visual comparison between actual and predicted daily AvgTone values.

### historical_forecast_goldstein.png

Historical GoldsteinScale observations and subsequent forecast period.

### historical_forecast_tone.png

Historical AvgTone observations and subsequent forecast period.

## 22. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| Pandas | Data cleaning and aggregation |
| NumPy | Numerical arrays and baseline forecasting |
| PyTorch | Deep learning computation |
| TimesFM 3.0 | Time-series forecasting |
| CUDA | GPU acceleration |
| Hugging Face | Pretrained checkpoint distribution |
| Scikit-learn | Model evaluation |
| Matplotlib | Data visualization |
| OpenPyXL | Excel data handling and reporting |
| Google Colab | Experiment execution |
| Git | Version control |
| GitHub | Repository management |

## 23. Execution Instructions

1. Clone or download the repository.
2. Open notebooks/timeFM.ipynb in Google Colab.
3. Select a GPU runtime if available.
4. Execute the environment setup and dependency installation cells.
5. Load the historical dataset from the datasets directory.
6. Execute the preprocessing and aggregation cells.
7. Initialize the TimesFM 3.0 checkpoint.
8. Generate the 31-day forecast.
9. Save the forecast before loading actual testing observations.
10. Upload prediction.xlsx.
11. Execute the testing data preprocessing cells.
12. Calculate evaluation metrics.
13. Generate baseline predictions and comparisons.
14. Generate visualizations.
15. Export the final evaluation report.

The notebook is the primary executable implementation of the experiment.

A fresh runtime requires dependency installation and checkpoint retrieval.

## 24. Experimental Limitations

- Evaluation is limited to one 31-day testing period.
- Only two target variables are forecasted.
- External covariates are not included.
- Hyperparameter optimization has not been performed.
- Model fine-tuning has not been performed.
- Advanced statistical and machine learning baselines have not been evaluated.
- Daily aggregation may remove important event-level information.
- News coverage intensity can influence daily averages.
- Event counts vary across dates.
- GDELT event records may reflect reporting and geographical coverage biases.
- Near-zero GoldsteinScale observations affect percentage-based error metrics.
- Prediction interval calibration has not been established.
- Point-in-time historical data availability cannot be verified.
- Exact dependency and checkpoint revisions have not been fully pinned.

## 25. Future Research and Optimization

### Inference Configuration Optimization

- Historical context length optimization.
- Symmetric averaging.
- Additional normalization experiments.
- Univariate versus multivariate forecasting.
- Forecast horizon sensitivity analysis.

### Data and Feature Optimization

- Historical event counts as covariates.
- Conflict and cooperation event counts.
- Calendar and holiday features.
- Seasonality decomposition.
- Trend extraction.
- Missing-value treatment.
- Outlier analysis.
- Historical data quality verification.

### Model Evaluation

- Rolling-origin backtesting.
- Multiple independent testing periods.
- Grid search using historical validation windows.
- Prediction interval coverage analysis.
- Comparison against ARIMA.
- Comparison against SARIMA.
- Comparison against Prophet.
- Comparison against XGBoost.

### Model Fine-Tuning

Investigate task-specific adaptation of pretrained model weights, subject to model support, sufficient historical data and applicable licensing conditions.

Hyperparameter selection must be performed using validation data rather than the final testing dataset.

## 26. Conclusion

This experiment establishes an initial benchmark for applying TimesFM 3.0 to GDELT event-based time-series forecasting.

The pretrained model outperformed Naive, Historical Mean and Seasonal Naive forecasting across both target variables during the selected testing period.

GoldsteinScale forecasting achieved stronger results than AvgTone forecasting.

The findings support further investigation into time-series foundation models for event forecasting, while highlighting the need for more extensive validation, data quality assessment and model optimization.

## 27. Access and Licensing

This repository is private and intended for authorized research and development use.

GDELT data and TimesFM pretrained checkpoints remain subject to their respective licensing and usage conditions.

Model licensing and data redistribution permissions must be reviewed before commercial deployment or external distribution.
