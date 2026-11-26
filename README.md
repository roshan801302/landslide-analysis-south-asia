<a id="top"></a>

<div align="center">

# 🌧️ Machine Learning for Landslides

### A focused survey with an illustrative South Asia experiment

<p>
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white" alt="Python 3">
  <img src="https://img.shields.io/badge/Focus-South%20Asia-2E8B57" alt="South Asia">
  <img src="https://img.shields.io/badge/Methods-Clustering%20%7C%20Classification-6C63FF" alt="Clustering and classification">
  <img src="https://img.shields.io/badge/Status-Research%20Project-555" alt="Research project">
</p>

**A narrative survey of machine-learning approaches to landslide studies, paired with a reproducible experiment in event classification and coordinate clustering.**

[Survey article](LANDSLIDE_ML_SURVEY.md) · [PDF report](Landslide_ML_Survey_Report.pdf) · [Experiment](#-illustrative-experiment) · [Workflow](#-analysis-workflow) · [Reproduce](#-reproduce-the-analysis) · [More docs](#-more-documentation)

</div>

---

## 🌍 Overview

This repository is organized as a review/survey article plus an illustrative analysis:

- The [survey article](LANDSLIDE_ML_SURVEY.md) reviews problem framing, common ML methods, evaluation, and validation pitfalls in landslide research.
- **Classification:** Logistic regression, decision tree, k-nearest neighbors, and Gaussian Naive Bayes classify recorded events by known fatality outcome.
- **Clustering:** K-means and agglomerative hierarchical clustering group the events' latitude/longitude coordinates.
- **Evaluation:** Fatal-class F1 tunes classifiers against a most-frequent baseline; held-out recall, confusion matrices, and ROC-AUC expose error tradeoffs. Silhouette score compares coordinate-cluster separation.

The illustrative experiment uses catalog records from **Afghanistan, Bangladesh, Bhutan, India, Nepal, Pakistan, and Sri Lanka**. Maldives is included in the map viewport but has no records in the filtered dataset.

> **Scope and objective:** The scientific objective is to compare how well event metadata distinguishes recorded landslides with known fatalities from recorded events with a reported zero fatality count. This can support retrospective inventory analysis, but it cannot warn about an event before it occurs. The tuning objective is fatal-class F1 (balancing precision and recall), compared with a most-frequent-class baseline; held-out recall, confusion matrices, and ROC-AUC describe the safety-relevant miss/false-alarm tradeoff. This is not a susceptibility map, landslide-occurrence forecast, or operational warning system.

## 📈 Outputs and visualizations

Run the analysis script to generate the figures, processed inventory, forecasts, and classifier metrics. The experiment's measured classifier and silhouette results are summarized below and documented in the report.

| South Asia coordinate clusters | Classifier ROC curves |
| --- | --- |
| [![Three K-means coordinate clusters across South Asia](landslide_spatial_clusters.png)](landslide_spatial_clusters.png) | [![ROC curves for fatality classifiers](roc_curves.png)](roc_curves.png) |

| Monthly records and future seasonal baseline | Country seasonal profiles |
| --- | --- |
| [![Monthly recorded events with a historical seasonal-average projection](landslide_monthly_forecast.png)](landslide_monthly_forecast.png) | [![Seasonal distribution of landslide records by country](landslide_seasonal_country_clusters.png)](landslide_seasonal_country_clusters.png) |

| Monthly holdout residuals | |
| --- | --- |
| [![Monthly seasonal-baseline holdout residual plots](landslide_forecast_residuals.png)](landslide_forecast_residuals.png) | |

| Exploratory distributions | Numeric feature correlations |
| --- | --- |
| [![EDA distributions for the landslide inventory](landslide_eda_distributions.png)](landslide_eda_distributions.png) | [![Spearman correlation heatmap](landslide_eda_correlations.png)](landslide_eda_correlations.png) |

| Potential outliers for review | Held-out confusion matrices |
| --- | --- |
| [![Outlier review boxplots](landslide_eda_outliers.png)](landslide_eda_outliers.png) | [![Classifier confusion matrices](classification_confusion_matrices.png)](classification_confusion_matrices.png) |

**Forecast caveat:** the local source catalog ends in September 2017 globally, and the South Asia subset ends in October 2016. The red future-period line is a historical calendar-month average, not a prediction of true future landslide incidence.

## ✨ What the project does

| Stage | Purpose |
| --- | --- |
| Load data | Read a local landslide CSV, or create synthetic sample data if it is unavailable |
| Filter events | Focus on South Asian countries and rainfall-related triggers without clipping locations to subregions |
| Prepare features | Derive time features, preserve unknown fatality labels, and exclude them from classification |
| Explore data | Summarize distributions, inspect correlations/outliers, and report data-derived modeling implications |
| Analyze time patterns | Aggregate monthly records, evaluate a seasonal baseline on a chronological holdout, and forecast 12 months |
| Cluster seasonal profiles | Group countries by normalized winter, spring, monsoon, and post-monsoon record shares |
| Explore coordinates | Compare K-means and agglomerative hierarchical clustering at three groups |
| Compare classifiers | Tune four models with stratified cross-validation against a most-frequent baseline, then report held-out fatal-class metrics |
| Save results | Export processed records, forecasts, cluster profiles, and visualizations |

## 🧭 Analysis workflow

### 1. Data loading

The script looks for `Global_Landslide_Catalog_Export_rows.csv` in its configured local and relative paths. If no candidate can be loaded, it generates a synthetic dataset with example event dates, coordinates, and fatality labels.

The synthetic data makes it possible to exercise the pipeline without the source CSV. **Synthetic results are demonstrations only and must not be interpreted as findings about real landslide risk.**

#### Data coverage and currency

The local catalog currently contains 11,033 records dated **November 7, 1988 through September 28, 2017**. The South Asia rainfall-triggered subset used in the experiment ends in **October 2016**.

The [NASA Global Landslide Catalog export page](https://catalog.data.gov/dataset/global-landslide-catalog-export) was last updated as a dataset listing in 2025, but its description identifies the export as a historical catalog snapshot rather than live monitoring data.

### 2. Geographic and trigger filtering

The analysis keeps records from Afghanistan, Bangladesh, Bhutan, India, Maldives, Nepal, Pakistan, and Sri Lanka, then filters for rainfall-related trigger descriptions. It does not filter records to a narrower subregion within countries.

The spatial plot displays the full South Asia viewport (60°–100° E, 0°–40° N). These are display limits rather than event filters. If no rainfall-triggered events are present, the script falls back to a synthetic sample.

### 3. Cleaning and feature engineering

The script drops rows without usable coordinates, retains unknown fatality counts as missing, and marks missing trigger values as `unknown`. Records without a known fatality count are excluded from the supervised classification step.

- `fatal_class = 1` when the reported fatality count is greater than zero
- `fatal_class = 0` when the reported fatality count is zero

Dates are used to derive month, year, and a broad season category (`winter`, `spring`, `monsoon`, or `post_monsoon`). Records with missing fatality counts stay unlabeled and are excluded, never recoded as non-fatal. The model pipeline imputes numeric inputs with training-fold medians, applies `StandardScaler`, fills missing categorical inputs with `unknown`, and one-hot encodes categories with unknown-category handling. Every learned transform is fit inside each CV training fold; the held-out test partition is not used to fit preprocessing.

### 4. Exploratory data analysis

The script reports numeric summaries, fatality-label coverage and prevalence, fatality-count quantiles, season-specific fatal-event shares, and Spearman correlations. EDA uses only training events and records with unknown outcomes; the held-out test events are excluded. It writes distribution, correlation-heatmap, and boxplot figures. Boxplot outliers are review candidates, not records automatically removed from the inventory.

On the current filtered catalog, 345 of 1,845 records (18.7%) have unknown fatality counts; among the 1,500 known labels, 40.1% are fatal. Fatality counts are strongly right-skewed (median 0, 75th percentile 2, maximum 5,000), so the distribution is plotted on a `log1p` scale. Latitude and longitude have a moderate negative rank association (Spearman rho = -0.45), reflecting the geographic spread; this does not justify removing spatial extremes. These observations motivate preserving unknown outcomes, stratifying the split, tuning against fatal-class F1, scaling numeric features for k-NN, and one-hot encoding categories without inventing an ordinal order. The fatality count itself is not a model input.

For these plots and summaries, the EDA subset is the 1,200 labeled training events plus all 345 unknown-outcome records; none of the 300 held-out test events is inspected during EDA. Among training labels, the fatal-event share is 40.1%; season-specific shares range from 36.8% post-monsoon to 49.3% spring, descriptive differences that are not treated as causal effects.

All learned preprocessing remains in the modeling pipeline: numeric median imputation and `StandardScaler`, plus categorical constant imputation and one-hot encoding, are fit separately within each cross-validation training fold. The descriptive plots do not determine imputation values or use held-out test examples/scores to select a model.

### 5. Monthly trends and future-count projection

The script counts dated records by month, filling gaps between the first and last recorded months with zero counts. It evaluates a calendar-month seasonal-average baseline against the final 12 months of observed data and then projects one year forward. The chronological holdout residuals are plotted over time and by distribution; the report includes MAE, RMSE, and mean error (actual minus forecast).

The output describes **catalog records**, not complete landslide incidence. Reporting coverage may vary over time, and a month with no records is not proof that no landslide occurred. The CSV includes the forecast period and method label for transparency.

### 6. Seasonal clustering of countries

For countries with at least 12 dated records, the script converts seasonal event counts into within-country proportions and applies K-means to the four-season profiles. It compares eligible cluster compositions against a distance-based baseline.

### 7. Spatial clustering

K-means and agglomerative hierarchical clustering are applied to event latitude and longitude across the selected South Asian countries, using **three clusters** for comparison. The longitude/latitude coordinates are treated as descriptive features, not as ground-truth hazard regions.

The clusters are **descriptive groupings of recorded coordinates**, not validated hazard zones or predictions of future events.

### 8. Fatality classification

The script reserves a stratified 20% test set before any model selection. On the remaining 80%, it uses five-fold stratified cross-validation and grid search to tune each pipeline by mean fatal-class F1 (`mean ± sd` reported). Imputation, scaling, and encoding are fitted inside each CV fold. The selected models are evaluated once on the untouched test set:

- Logistic Regression (`class_weight='balanced'`)
- Decision Tree (`class_weight='balanced'`)
- k-Nearest Neighbors (k-NN)
- Gaussian Naive Bayes

Two reference baselines are evaluated on the exact same splits: a **most-frequent baseline** (`DummyClassifier(strategy='most_frequent')`) predicting non-fatal for every event, and a **stratified prior baseline** (`DummyClassifier(strategy='stratified')`) sampling predictions from the training class prior. Held-out metrics include accuracy, fatal-class precision, recall, F1-score (with 1,000-resample 95% bootstrap CIs), ROC-AUC (with 95% bootstrap CIs), false-positive/false-negative counts, and confusion matrices. The pipeline also evaluates a **time-ordered temporal split** (train 2007–2014, test 2015–2016), **country-grouped 5-fold CV**, **spatial-cluster 3-fold CV**, **per-country subgroup metrics**, **cluster profile tables**, and a **feature ablation study** (`Spatial Only`, `Temporal + Trigger`, and `Full Features`).

### 9. Evaluation and visualization

The pipeline prints model-level classification reports and a comparison table, then saves temporal, seasonal, spatial, EDA, confusion-matrix, and ROC visualizations. It exports the cleaned data, monthly forecasts, seasonal country profiles, metrics, and individual held-out classifier errors to CSV.

## 📄 Illustrative experiment

The current catalog run retains **1,845** South Asian rainfall-triggered event records. Fatality counts are unknown for 345 records, so classification uses the remaining **1,500 known labels** (601 fatal [40.1%] vs. 899 non-fatal [59.9%]): 1,200 training events for five-fold CV/grid search and an untouched 300-event test set (180 non-fatal, 120 fatal).

| Classifier | CV F1 (mean ± sd) | Test accuracy | Fatal precision | Fatal recall | Fatal F1 [95% CI] | ROC-AUC [95% CI] | FN | FP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Most-frequent baseline | 0.0000 ± 0.0000 | 0.6000 | 0.0000 | 0.0000 | 0.0000 [0.000, 0.000] | 0.5000 [0.500, 0.500] | 120 | 0 |
| Stratified prior baseline | 0.4163 ± 0.0322 | 0.5633 | 0.4553 | 0.4667 | 0.4609 [0.376, 0.533] | 0.5472 [0.487, 0.604] | 64 | 67 |
| Logistic regression | 0.4413 ± 0.0406 | 0.6267 | 0.5435 | 0.4167 | 0.4717 [0.390, 0.560] | 0.5930 [0.527, 0.666] | 70 | 42 |
| Decision tree | **0.5881 ± 0.0206** | **0.6567** | 0.5486 | **0.8000** | **0.6508 [0.581, 0.711]** | **0.7104 [0.652, 0.767]** | **24** | 79 |
| k-NN | 0.5113 ± 0.0529 | 0.6433 | 0.5596 | 0.5083 | 0.5328 [0.447, 0.610] | 0.6664 [0.605, 0.729] | 59 | 48 |
| Gaussian Naive Bayes | 0.2489 ± 0.0478 | 0.6200 | **0.6000** | 0.1500 | 0.2400 [0.156, 0.329] | 0.6207 [0.556, 0.686] | 102 | 12 |

On this random split, the decision tree improves cleanly over both the majority baseline and the stratified prior baseline (fatal recall 0.8000, fatal F1 0.6508 [0.581, 0.711], ROC-AUC 0.7104 [0.652, 0.767]), while flagging 79 non-fatal events as fatal. However, under a **time-ordered split** (2007–2014 train, 2015–2016 test), Decision Tree F1 drops to **0.5143** (ROC-AUC **0.6059**), and under **spatial-cluster 3-fold CV** all models drop near random ranking (ROC-AUC **0.4793–0.5284**), demonstrating that random-split performance relies heavily on local spatial reporting base rates.

With three coordinate clusters, the silhouette scores are **0.6070** for K-means and **0.5728** for agglomerative clustering. Complete cluster profiles (`spatial_cluster_profiles.csv`), spatio-temporal validation (`validation_protocols.csv`), per-country subgroup metrics (`per_country_performance.csv`), and feature ablations (`feature_ablation.csv`) are documented in [`LANDSLIDE_ML_SURVEY.md`](LANDSLIDE_ML_SURVEY.md) and [`Landslide_ML_Survey_Report.pdf`](Landslide_ML_Survey_Report.pdf).

## 🧮 Mathematical methods and calculations

This section gives a simple explanation of how the analysis makes groups and checks its predictions.

### 1. Fatal or non-fatal?

The script turns each event's fatality count into one of two labels:

```text
fatal_class = 1, if fatality_count > 0
fatal_class = 0, if fatality_count = 0
```

The model predicts the category, not the number of people affected.

**Example:** An event with 3 reported fatalities gets label `1`; an event with 0 gets label `0`.

### 2. Preparing the input data

Before training, the pipeline prepares the input features:

- Missing numeric values are filled with the median from the training data.
- Numeric features such as latitude, longitude, and month are standardized so their scales are more comparable.
- Text categories such as season and trigger are converted into indicator columns (one-hot encoding).

Standardization follows this idea:

```text
z = (x - mean) / standard deviation
```

The pipeline learns these preparation values from training data, then applies them to test data.

**Example:** If a training-set feature has an average of 10 and a standard deviation of 2, then for `x = 14`:

```text
z = (14 - 10) / 2 = 2
```

### 3. Grouping locations with K-means

K-means groups events by their latitude and longitude. It starts with cluster centers, assigns each event to its nearest center, and moves each center to the average location of its assigned events. This process repeats until the groups stabilize.

The center of a cluster is the average of its event coordinates:

```text
center latitude  = sum of latitudes / number of events
center longitude = sum of longitudes / number of events
```

The spatial analysis uses three clusters to provide a consistent South Asia-wide view. The silhouette score describes how well-separated the chosen clusters are; it does not establish landslide risk.

**Simple example:** If two events are at `(15, 75)` and `(16, 76)`, their average center is:

```text
latitude  = (15 + 16) / 2 = 15.5
longitude = (75 + 76) / 2 = 75.5
center    = (15.5, 75.5)
```

### 4. Checking cluster quality: silhouette score

The silhouette score checks whether events are closer to their own group than to other groups. It ranges from **-1 to 1**:

```text
silhouette = (distance to other group - distance to own group)
             / larger of those two distances
```

- Near **1**: groups are well separated.
- Near **0**: groups overlap.
- Below **0**: some events may fit better in another group.

This score measures how clearly the coordinates form groups. It does not measure landslide danger.

**Example:** A score of `0.72` suggests fairly distinct groups; a score of `0.05` suggests the groups overlap substantially.

> **Location note:** The script measures distances directly in latitude/longitude degrees. These are not exact ground distances, so treat the clusters as exploratory.

### 5. Training and testing the models

The data is split before model selection into:

- **80% training data** — used for model selection and fitting.
- **20% test data** — kept untouched until final evaluation, to check predictions on records the models did not train or tune against.

The split is random but keeps roughly the same fatal/non-fatal proportions in each part. Inside the training set, five-fold stratified cross-validation measures each hyperparameter combination; grid search selects the one with the highest mean fatal-class F1. The final test scores are not used to select parameters. This is not a test of future events or entirely new locations.

**Example:** With 1,000 records, an 80/20 split gives about 800 training records and 200 test records.

The four models learn in different ways:

- **Logistic Regression** estimates the chance that an event is fatal.
- **Decision Tree** makes predictions through a sequence of feature-based decisions.
- **k-Nearest Neighbors** looks at a tuned number of similar training examples and uses their labels.
- **Gaussian Naive Bayes** estimates class probabilities using a simplifying assumption that features are independent.

**Example:** If a classifier assigns an event a fatal probability of `0.80`, its default classification threshold of `0.50` labels it fatal. This probability is a model estimate, not a guarantee.

### 6. Understanding the prediction scores

For the fatal class, predictions can be grouped like this:

| | Model says non-fatal | Model says fatal |
| --- | ---: | ---: |
| **Actually non-fatal** | Correctly rejected | False alarm |
| **Actually fatal** | Missed fatal event | Correctly detected |

The script summarizes these results with:

- **Accuracy:** How often the model is correct overall.
- **Precision:** Of the events called fatal, how many were actually fatal?
- **Recall:** Of the actually fatal events, how many did the model find?
- **F1-score:** A combined score for precision and recall.

```text
accuracy  = (correct fatal + correct non-fatal) / all events
precision = correct fatal / (correct fatal + false alarms)
recall    = correct fatal / (correct fatal + missed fatal)
F1        = 2 * precision * recall / (precision + recall)
```

For example, suppose the model correctly detects **18** fatal events, misses **2**, raises **10** false alarms, and correctly identifies **70** non-fatal events:

```text
Accuracy  = (18 + 70) / 100       = 88%
Precision = 18 / (18 + 10)        ≈ 64%
Recall    = 18 / (18 + 2)         = 90%
F1        = 2 * 0.64 * 0.90 / (0.64 + 0.90) ≈ 75%
```

In this example, the model finds most fatal events (high recall), but some events it flags are false alarms (lower precision). These numbers are only an example, not results from this project.

### 7. ROC curve and ROC-AUC

The ROC curve compares how many fatal events a model detects against how many non-fatal events it incorrectly flags, as the probability cutoff changes. **ROC-AUC** summarizes this comparison in one number, from **0.5** (random) to **1.0** (perfect separation).

```text
true positive rate = correctly detected fatal / all actually fatal
false positive rate = false alarms / all actually non-fatal
```

- **1.0** means the model separates the two classes very well.
- **0.5** is about the same as random ranking.

ROC-AUC does not choose a cutoff for real-world decisions. It is a comparison measure, not proof that a model is safe or reliable.

**Example:** An ROC-AUC of `0.80` means that, for a randomly selected fatal and non-fatal event, the model ranks the fatal event higher about 80% of the time (subject to ties). It does not mean 80% of future events will be accurately predicted.

## 📊 Generated outputs

Running the script from the project directory creates or updates:

| Output | Description |
| --- | --- |
| `landslide_monthly_forecast.png` | Monthly catalog counts, holdout baseline, and historical seasonal-average projection for future dates |
| `landslide_forecast_residuals.png` | Chronological holdout residuals over time and their distribution |
| `landslide_monthly_forecast.csv` | Future 12-month historical seasonal-mean projections, with latest data month and method |
| `landslide_seasonal_country_clusters.png` | Heatmap of country-level seasonal event shares |
| `country_seasonal_clusters.csv` | Seasonal shares, event counts, and cluster labels by country |
| `landslide_spatial_clusters.png` | Scatter plot of coordinate clusters and centers |
| `landslide_eda_distributions.png` | Numeric distributions, known-label balance, and fatal-event share by season |
| `landslide_eda_correlations.png` | Spearman heatmap for numeric classifier inputs |
| `landslide_eda_outliers.png` | Boxplots for coordinate/fatality outlier review; no automatic removal |
| `roc_curves.png` | Held-out ROC curves comparing classifier discrimination |
| `classification_confusion_matrices.png` | Held-out error counts for the baseline and all classifiers |
| `classification_metrics.csv` | Held-out metrics, false-positive/negative counts, best CV F1, and selected parameters |
| `classification_error_analysis.csv` | Individual held-out false positives and false negatives with model inputs |
| `processed_landslide_data.csv` | Filtered and processed records, including derived fields |

Outputs are written relative to the current working directory.

## 🚀 Reproduce the analysis

Follow these steps to reproduce the experiment and regenerate its CSV tables and figures. The commands below assume a Unix-like shell; equivalent Windows PowerShell commands follow.

### 1. Get the project and source data

If you do not already have a project checkout:

```bash
git clone https://github.com/roshan801302/landslide-analysis-south-asia.git
cd landslide-analysis-south-asia
```

The analysis script does **not** download the catalog automatically. For the reported real-data results, obtain the NASA [Global Landslide Catalog export](https://catalog.data.gov/dataset/global-landslide-catalog-export) (U.S. Government / NASA Open Data, **Public Domain**; local snapshot included and accessed November 1, 2026) or run the helper script:

```bash
python download_glc_data.py
```

Make sure the CSV is present as:

```text
Global_Landslide_Catalog_Export_rows.csv
```

Place it in the repository root (recommended), or in a `data/` directory. The loader also checks the current working directory. The checked-in experiment used 11,033 source rows; filtering to rainfall-triggered South Asian events retains 1,845 records, including 1,500 known fatality labels and 345 unknown labels. The source catalog is a historical snapshot, not live data.

At startup, verify that the console says it loaded `Global_Landslide_Catalog_Export_rows.csv`. If the file cannot be found, the script deliberately creates synthetic sample data instead. Synthetic output is useful to exercise the workflow, but **will not reproduce the catalog metrics in this README**.

### 2. Create and activate a clean Python environment

The pinned dependency set was tested with **Python 3.14.4**. Use Python 3.14 for the closest match.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The repository's [`requirements.txt`](requirements.txt) pins NumPy, pandas, scikit-learn, Matplotlib, and Seaborn versions. Confirm the environment is healthy:

```bash
python --version
python -m pip check
```

### 3. Run the full analysis

For a clean output location that does not overwrite generated files in the repository, run the script from a `results/` directory. The data loader still finds the CSV beside the script:

```bash
mkdir -p results
cd results
python ../run_landslide_analysis.py
```

Alternatively, run from the repository root with `python run_landslide_analysis.py`; this writes to and replaces output files in that directory. The script runs EDA, monthly trend validation/projection, seasonal and coordinate clustering, multi-protocol classifier tuning (random stratified, temporal, country-grouped, spatial-cluster-grouped), per-country subgroup analysis, feature ablation, and held-out evaluation in one invocation. `Landslide_ML_Survey_Report.pdf` is the publication-ready PDF report compiled from the survey and latest script outputs.

### 4. Check the reproduced run

For the catalog snapshot and pinned dependencies, startup should report 11,033 source rows, 1,845 filtered events, and 1,500 labeled classifier examples. The stratified split uses `random_state=42`, leaving 1,200 training and 300 held-out test events. Grid search uses five stratified folds on the training partition only; the most-frequent baseline is included for comparison. Numeric imputation/scaling and categorical imputation/one-hot encoding are fit inside each fold.

The decision-tree row in `classification_metrics.csv` should be close to the reported test results: fatal recall **0.8000**, fatal F1 **0.6508**, and ROC-AUC **0.7104**. Metrics are split-dependent; if the dataset snapshot, Python/package versions, or code differs, results can differ. The projected future-month dates also depend on the date when the analysis is run.

`classification_error_analysis.csv` contains the models' held-out false positives and false negatives. The EDA plots summarize training examples plus events with unknown outcomes; test examples are excluded. The monthly baseline is separately evaluated on a chronological 12-month holdout and its residual plot is written to `landslide_forecast_residuals.png`.

### Windows PowerShell

From the project directory:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
New-Item -ItemType Directory -Force results | Out-Null
Set-Location results
python ..\run_landslide_analysis.py
```

## 📦 Dependencies

All runtime dependencies are declared and version-pinned in [`requirements.txt`](requirements.txt). Install them into an isolated environment with `python -m pip install -r requirements.txt`; no separate conda-only packages or manual package installs are required.

## 🗂️ Project files

```text
.
├── run_landslide_analysis.py          # End-to-end analysis pipeline
├── download_glc_data.py               # Download / SHA-256 verification helper for NASA GLC CSV
├── requirements.txt                   # Reproducible, pinned runtime dependencies
├── Global_Landslide_Catalog_Export_rows.csv  # NASA GLC snapshot (Public Domain)
├── LANDSLIDE_ML_SURVEY.md             # Focused ML survey and illustrative experiment
├── Landslide_ML_Survey_Report.pdf     # Publication-formatted survey & experiment PDF report
├── processed_landslide_data.csv       # Generated processed data
├── landslide_monthly_forecast.csv     # Generated seasonal-baseline forecast
├── country_seasonal_clusters.csv      # Generated country seasonal profiles
├── spatial_cluster_profiles.csv       # Generated K-means cluster counts, countries & fatality rates
├── classification_metrics.csv         # Generated classifier metrics (CV mean±sd & 95% CIs)
├── validation_protocols.csv           # Random, temporal, country-grouped & spatial-cluster CV
├── per_country_performance.csv        # Held-out classifier metrics by country
├── feature_ablation.csv               # Spatial-only vs. temporal+trigger vs. full features
├── classification_error_analysis.csv  # Held-out misclassified events
├── landslide_monthly_forecast.png     # Generated time-series visualization
├── landslide_forecast_residuals.png   # Generated time-series residual diagnostics
├── landslide_eda_distributions.png    # Generated EDA distributions
├── landslide_eda_correlations.png     # Generated EDA correlation heatmap
├── landslide_eda_outliers.png         # Generated outlier review boxplots
├── classification_confusion_matrices.png # Generated held-out confusion matrices
├── landslide_seasonal_country_clusters.png  # Generated seasonal-cluster heatmap
├── landslide_spatial_clusters.png     # Generated clustering plot
└── roc_curves.png                     # Generated ROC plot
```

Generated files may not exist until the script has run.

## 🧰 Tools and methods

- **Data handling:** pandas, NumPy
- **Modeling:** seasonal-average time-series baseline, scikit-learn pipelines, K-means, Logistic Regression, Decision Tree, k-NN, Gaussian Naive Bayes
- **Visualization:** Matplotlib, Seaborn
- **Evaluation:** silhouette score, precision, recall, F1-score, ROC-AUC, confusion matrix, MAE, RMSE, and holdout residuals

<a id="important-limitations"></a>
## ⚠️ Important limitations

- Missing fatality counts are treated as unknown and excluded from supervised classification.
- The synthetic fallback is generated data and cannot support conclusions about actual events.
- Historical catalog coverage is incomplete and uneven; the monthly projection extrapolates record counts, not true landslide incidence. The local source CSV ends in September 2017 globally, and the South Asia rainfall subset ends in October 2016.
- Months with zero catalog entries are treated as zero in the time series, which can reflect missing reporting rather than no events.
- Seasonal country clusters require at least 12 dated records per country and should be treated as exploratory, especially for smaller samples.
- Geographic bounds and trigger matching are approximate and may omit relevant events or include unrelated ones.
- The classifier uses a random stratified split, not a time-based or location-based validation. Performance may therefore overstate how well it generalizes to future events or new regions.
- Historical event records and available features may be incomplete, biased, or inconsistent.
- Reported fatality counts and trigger metadata are frequently incomplete, inconsistently coded, or under-reported across sources, so the fatal/non-fatal target may carry measurement error and understate true human impacts.
- Clustering results depend on the input records and chosen method; they do not establish causal factors or forecast future landslides.
- This project has not been established as a safety-critical decision tool.

[Back to top](#top)

## 🌱 Research alignment

The project explores themes connected to:

- **UN SDG 11:** Sustainable Cities and Communities
- **UN SDG 15:** Life on Land

## 📚 More documentation

See [`LANDSLIDE_ML_SURVEY.md`](LANDSLIDE_ML_SURVEY.md) for the survey discussion, experiment protocol, results, limitations, and references.

---

<div align="center">

**For research and educational exploration of landslide data in South Asia.**

</div>
