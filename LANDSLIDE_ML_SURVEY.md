# Machine Learning for Landslides: A Focused Survey and South Asian Illustrative Experiment

**Roshan Kumar**  
Department of Computer Science, Ramanujan College, University of Delhi, New Delhi, India | Roll No.: 24570054 | E-mail: roshankumar801302@gmail.com  
Course: Machine Learning (B.Sc. (H) Computer Science, Semester V) | Supervisor: Dr. Nikhil Kumar Rajput | Article type: Review/Survey Article with Illustrative Data Analysis  
GitHub: https://github.com/roshan801302/landslide-analysis-south-asia.git

---

## Abstract

Machine learning (ML) is widely applied to landslide inventories, terrain covariates, and rainfall triggers across four distinct problem formulations: spatial susceptibility mapping, temporal/magnitude hazard estimation, quantitative risk modeling, and post-event classification. This focused narrative survey synthesizes 24 peer-reviewed studies covering statistical baselines, tree-based ensembles, convolutional neural networks (CNNs), rainfall-threshold early warning systems, and spatial cross-validation, paired with an illustrative experiment on South Asian rainfall-triggered events from NASA's Global Landslide Catalog (GLC). The experimental task models post-ingestion casualty triage: given coordinates, event month/season, and reported trigger at report intake, distinguish events with reported fatalities from events with an explicit zero-fatality count (601 fatal [40.1%] vs. 899 non-fatal [59.9%]; 345 events with unknown fatalities excluded). We compare four tuned classifiers against both a majority-class baseline and a stratified prior-only rule across a primary stratified 80/20 split, a time-ordered split (2007–2014 train, 2015–2016 test), country-grouped 5-fold cross-validation (CV), and spatial-cluster 3-fold CV, reporting 5-fold CV F1 (`mean ± sd`) and 1,000-resample 95% bootstrap confidence intervals (CIs). On the random stratified split, a depth-regularized decision tree leads (fatal F1 = 0.6508, 95% CI [0.581, 0.711]; ROC-AUC = 0.7104, 95% CI [0.652, 0.767]; CV F1 = 0.5881 ± 0.0206), outperforming the stratified prior baseline (F1 = 0.4609, ROC-AUC = 0.5472) and majority baseline (F1 = 0.0000). However, under temporal holdout, decision-tree performance drops to F1 = 0.5143 (ROC-AUC = 0.6059), and under spatial-cluster-grouped CV all classifiers drop near random ranking (ROC-AUC 0.4793–0.5284), demonstrating that random splits over-optimistically exploit local reporting base rates rather than transferable physical fatality mechanisms. Three-cluster K-means groups the 1,845 filtered South Asian events with a silhouette score of 0.6070 (vs. 0.5728 for Ward linkage), and a calendar-month seasonal baseline yields holdout MAE 7.87 and RMSE 13.06 events/month. These findings illustrate rigorous validation and uncertainty reporting for disaster-inventory workflows rather than an operational hazard model.

**Keywords:** landslides; machine learning; susceptibility; event classification; spatial validation; uncertainty quantification; South Asia; Global Landslide Catalog

---

## 1. Scope, Framing, and Literature Selection Strategy

### 1.1 Literature selection strategy

This article is structured as a **focused narrative survey** paired with a reproducible illustrative experiment, rather than a formal PRISMA systematic review or pooled meta-analysis. To capture foundational methodology alongside recent deep-learning and ensemble developments, peer-reviewed literature was queried across Google Scholar, ScienceDirect, SpringerLink, MDPI, Copernicus (NHESS), and Nature Portfolio using combinations of the terms `"landslide susceptibility"`, `"machine learning"`, `"deep learning"`, `"convolutional neural network"`, `"gradient boosting"`, `"rainfall threshold"`, `"spatial cross-validation"`, `"Global Landslide Catalog"`, `"South Asia"`, and `"Himalaya"`. Selection prioritized: (i) highly cited methodological syntheses in *Earth-Science Reviews*, *Landslides*, and *Natural Hazards* (2010–2022), (ii) recent peer-reviewed comparative studies of CNNs, tree-based ensembles, and ML-refined rainfall thresholds (2020–2024), (iii) catalog and South Asian hazard assessments, and (iv) foundational papers on ROC analysis, class imbalance, spatial cross-validation, and cluster validation. Non-peer-reviewed preprints lacking verified DOIs and single-site studies without baseline comparisons were excluded, yielding 24 peer-reviewed references plus the official NASA GLC and UN Sustainable Development Goals (SDG) sources.

### 1.2 Stakeholder, decision, prediction moment, and SDG alignment

A recurring weakness in applied hazard papers is conflating distinct prediction targets [1, 2]. To ground the illustrative experiment in an explicit operational context:

- **Target stakeholder and decision:** National and sub-national disaster management authorities (e.g., India's NDMA/SDMAs, Nepal's NDRRMA) and global landslide-catalog curators deciding which newly logged landslide reports require priority follow-up for casualty verification, humanitarian triage, and inventory auditing.
- **Prediction moment:** Strictly **post-event at report ingestion**—after a rainfall-triggered landslide event has been observed and logged with coordinates, date, and trigger category, but before field casualty verification is complete. Consequently, the model never forecasts *where* or *when* a slope will fail next, nor does it evaluate unrecorded stable terrain.
- **Success criterion:** A useful triage classifier must statistically outperform both a majority-class rule (`DummyClassifier(strategy="most_frequent")`) and a class-prior random rule (`DummyClassifier(strategy="stratified")`) on minority (fatal-event) F1 and ROC-AUC under leakage-free CV, while maintaining transparent calibration/error behavior under **time-ordered** and **spatially/country-grouped** validation.
- **SDG alignment:** This framing directly supports **UN Sustainable Development Goal 11, Target 11.5**—significantly reducing disaster deaths and affected populations by 2030 (Indicators 11.5.1–11.5.2)—as well as **SDG 15 (Life on Land)** [26]. Empirically, Froude and Petley (2018) documented **4,862 non-seismic fatal landslides** causing **55,997 deaths** worldwide between 2004 and 2016, with roughly **75% occurring in Asia**, particularly across densely populated Himalayan and South Asian monsoon corridors [6].

---

## 2. Problem Framing and Landslide Inventory Data

### 2.1 Susceptibility, hazard, risk, and event outcomes

Landslide studies address four distinct tasks that are not interchangeable [1, 2, 7]:

- **Susceptibility** estimates relative spatial propensity for slope failure given terrain, lithology, land cover, and hydrological conditioning factors.
- **Hazard** extends susceptibility by incorporating temporal occurrence probability (often via rainfall or seismic triggers) and landslide magnitude or runout intensity [1, 17].
- **Risk** combines hazard with exposed population, infrastructure, and physical/social vulnerability [6, 11].
- **Event classification** predicts an attribute of an *already-recorded* inventory event, such as whether reported fatalities exceed zero.

High spatial cluster density in an inventory reflects reporting concentration and road/media accessibility as well as slope instability; it is not a calibrated failure probability [3, 4, 7]. Likewise, a fatal/non-fatal classifier trained exclusively on positive landslide occurrences cannot separate landslide terrain from stable slopes because no verified absence sample exists [1, 5].

### 2.2 Inventories, reporting bias, and predictor alignment

Landslide inventories compiled from media reports, government bulletins, and citizen science are invaluable for regional analysis, yet they are incomplete samples rather than full censuses [3, 4, 7]. Reporting density varies strongly by country, media reach, road access, language, and event severity: smaller non-fatal slides in remote valleys frequently go unrecorded, whereas fatal events receive disproportionate coverage [3, 6]. In South Asia, Dikshit et al. (2020) highlight acute spatial gaps across the Indian Himalayan region alongside fragmented multi-agency reporting [8]. For spatial susceptibility mapping, predictor rasters must be harmonized in spatial resolution, coordinate projection, extent, and temporal validity, and negative (non-landslide) samples must be justified geometrically rather than sampled naively from unverified terrain [1, 7].

---

## 3. Machine-Learning Method Families in Landslide Research

Recent landslide reviews show a clear evolution from bivariate statistical overlays and logistic baselines toward tree-based ensembles, convolutional neural networks (CNNs), and dynamic rainfall-threshold models [2, 9–11]. Table 1 summarizes the five main model families represented in the literature and in our experiment.

**Table 1.** Summary of major machine-learning model families applied across landslide susceptibility, early warning, and event-classification studies.

| Model family | Representative algorithms | Primary landslide roles | Key methodological considerations |
|---|---|---|---|
| Statistical & linear | Logistic regression (LR), generalized linear/additive models | Interpretable susceptibility baselines and event classification [1, 2] | Assumes linear log-odds; sensitive to collinearity and spatial autocorrelation |
| Tree-based & ensemble | Decision trees (DT), Random Forest (RF), XGBoost, LightGBM, CatBoost | Tabular susceptibility mapping and nonlinear event classification [2, 11, 15] | Captures interactions; single trees overfit without depth regularization; ensembles often lead tabular benchmarks |
| Deep neural networks | 1D/2D/dual-channel CNNs, LSTMs, attention architectures | Multi-channel raster susceptibility, SAR mapping, rainfall sequence forecasting [9, 12–14, 16, 18] | Excels on gridded imagery and long rainfall series; demands large labeled inventories and spatial validation |
| Kernel & distance-based | Support vector machines (SVM), k-nearest neighbors (k-NN) | Medium-sized tabular susceptibility and local coordinate interpolation [2, 10] | Sensitive to feature scaling, distance metric, and local label density |
| Unsupervised learning | K-means, agglomerative hierarchical clustering, DBSCAN | Exploratory geographic hotspot grouping and inventory profiling [23] | Clusters depend on $k$, linkage, and coordinate projection; not hazard probabilities |

### 3.1 Tree-based ensembles and tabular benchmarks

Comparative reviews consistently find that tree-based ensembles—especially Random Forest, XGBoost, LightGBM, and CatBoost—achieve strong accuracy and ROC-AUC on tabular terrain inventories because they handle mixed continuous/categorical predictors and nonlinear interactions without strict distributional assumptions [2, 11, 15]. For example, Özalp et al. (2023) benchmarked tree-based boosting and bagging algorithms in Rize Province, Turkey, showing high AUC across gradient-boosted variants while emphasizing that performance gaps narrow once hyperparameter tuning is properly controlled [15]. In the illustrative experiment below, we restrict attention to four transparent textbook models—**Logistic Regression**, **Decision Tree**, **k-NN**, and **Gaussian Naive Bayes**—implemented inside leakage-free `scikit-learn` pipelines [24] to expose interpretability, error tradeoffs, and spatial leakage clearly.

### 3.2 Convolutional neural networks and deep learning

Deep learning has expanded rapidly in landslide detection and susceptibility mapping [9, 10]. Liu et al. (2022) and Zhang et al. (2022) showed that 2D CNNs extracting spatial context from terrain and remote-sensing rasters outperform conventional tabular baselines in complex mountain basins [12, 14]. Xiong et al. (2022) improved CNN susceptibility generalization using Gaussian heatmap sampling around inventory polygons [13], while Li et al. (2024) fused physics-based Newmark displacement with dual-channel CNNs for seismic susceptibility [16]. At continental scale, Mondini et al. (2023) demonstrated deep-learning forecasting of rainfall-induced shallow landslides from gridded precipitation sequences [18]. However, Ma and Mei (2021) caution that deep architectures require large, well-aligned inventories and remain vulnerable to spatial overfitting when evaluated with random point splits [9].

### 3.3 Rainfall thresholds and early warning integration

Operational landslide early warning systems (LEWS) rely heavily on empirical or ML-refined rainfall thresholds linking intensity, duration, and antecedent precipitation to slope failure [17]. Segoni et al. (2018) reviewed global rainfall-threshold literature and noted wide variation in threshold definition, validation rigor, and false-alarm rates [17]. Recent studies optimize dynamic daily and multi-day antecedent thresholds with ML and ensemble methods—such as Peng and Wu (2024) in the Three Gorges Reservoir area—to reduce false alarms while preserving warning lead time [19]. Tehrani et al. (2022) underscore that coupling susceptibility maps with dynamic rainfall predictors is essential for moving from static inventories toward operational warning [11].

---

## 4. Evaluation Metrics, Mathematical Formulations, and Validation Design

### 4.1 Classification, clustering, and time-series equations

Let $\text{TP}$, $\text{FP}$, $\text{TN}$, and $\text{FN}$ denote true positives, false positives, true negatives, and false negatives for the positive (fatal-event, $y=1$) class. Held-out classification performance is quantified via:

$$\text{Accuracy} = \frac{\text{TP} + \text{TN}}{\text{TP} + \text{FP} + \text{TN} + \text{FN}}, \qquad \text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad \text{Recall (TPR)} = \frac{\text{TP}}{\text{TP} + \text{FN}}$$

$$F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}, \qquad \text{FPR} = \frac{\text{FP}}{\text{FP} + \text{TN}}$$

The Receiver Operating Characteristic (ROC) curve plots $\text{TPR}$ against $\text{FPR}$ across probability thresholds, and **ROC-AUC** equals the probability that a randomly chosen fatal event receives a higher predicted score than a randomly chosen non-fatal event [21]. Because fatal events constitute the minority class (40.1%) and accuracy can mask missed fatal events, F1 and precision-recall tradeoffs are emphasized alongside ROC-AUC [22].

For coordinate clustering over $n$ event locations $x_i = (\text{lat}_i, \text{lon}_i) \in \mathbb{R}^2$, **K-means** partitions events into $k$ clusters $\{C_1, \dots, C_k\}$ with centroids $\mu_c$ by minimizing the within-cluster sum of squared Euclidean distances:

$$J = \sum_{c=1}^{k} \sum_{x_i \in C_c} \|x_i - \mu_c\|_2^2$$

Cluster separation is summarized by the **silhouette coefficient** [23] for each event $i$:

$$s(i) = \frac{b(i) - a(i)}{\max\bigl(a(i),\, b(i)\bigr)} \in [-1, 1]$$

where $a(i)$ is the mean distance from event $i$ to all other events in its own cluster and $b(i)$ is the minimum mean distance from event $i$ to events in any alternative cluster. Values near $+1$ indicate compact, separated clusters; values near $0$ indicate overlap. Note that Euclidean distance on unprojected latitude/longitude degrees ignores meridian convergence ($1^\circ$ longitude shrinks by $\cos(\text{latitude})$), so clusters are exploratory geographic groupings rather than physical hazard boundaries.

For the monthly catalog-count baseline over $T$ holdout months with observed counts $y_t$ and seasonal-mean predictions $\hat{y}_t$:

$$\text{MAE} = \frac{1}{T} \sum_{t=1}^{T} |y_t - \hat{y}_t|, \qquad \text{RMSE} = \sqrt{\frac{1}{T} \sum_{t=1}^{T} (y_t - \hat{y}_t)^2}$$

### 4.2 Why random splits fail for spatio-temporal hazard data

Standard random stratified splitting places spatially adjacent and temporally contemporaneous events into both training and test partitions. As Schratz et al. (2019) demonstrated for environmental and hazard modeling, spatial autocorrelation causes random CV and random splits to produce overly optimistic generalization estimates while biasing hyperparameter tuning [20]. To measure genuine transferability, we evaluate every classifier and baseline under four complementary protocols: (1) **Random Stratified 80/20 Split** (reference), (2) **Time-Ordered Temporal Split** (train 2007–2014, test 2015–2016), (3) **Country-Grouped 5-Fold CV** (`StratifiedGroupKFold` grouped by `country_name`), and (4) **Spatial-Cluster 3-Fold CV** (leave-one-cluster-out across the three K-means regions), reporting 1,000-resample percentile **95% bootstrap confidence intervals** for F1 and ROC-AUC.

---

## 5. Illustrative South Asian Experiment

### 5.1 Experimental setup, variable dictionary, and class-balance handling

The experiment uses `Global_Landslide_Catalog_Export_rows.csv`, a local export of NASA's Global Landslide Catalog [3, 4, 25] containing **11,033 global records** (November 7, 1988 through September 28, 2017). Filtering to South Asian countries (Afghanistan, Bangladesh, Bhutan, India, Maldives, Nepal, Pakistan, and Sri Lanka) yields **2,056 records**; retaining rainfall-related triggers (`rain`, `downpour`, `monsoon`, `continuous_rain`, `tropical_cyclone`, `snowfall_snowmelt`, or matching substrings) leaves **1,845 events** dated **January 2007 through October 2016** (India 1,168; Nepal 408; Pakistan 118; Sri Lanka 74; Bangladesh 45; Bhutan 19; Afghanistan 13; Maldives 0). There are no 2018–2026 observations in the local catalog snapshot.

**Table 2.** Variable dictionary for raw NASA GLC fields and engineered features used in the pipeline.

| Variable | Source / Derivation | Type | Role in experiment | Missingness & preprocessing |
|---|---|---|---|---|
| `latitude` | Raw GLC field | Continuous (`float`) | Clustering & classifier input | 0 missing after coordinate check; median-imputed + `StandardScaler` inside CV |
| `longitude` | Raw GLC field | Continuous (`float`) | Clustering & classifier input | 0 missing after coordinate check; median-imputed + `StandardScaler` inside CV |
| `event_date` | Raw GLC timestamp | Datetime string | Derives `month`, `year`, `season` | Parsed to `event_date_parsed`; not passed directly to classifiers |
| `month` | Derived from `event_date` | Integer (`1–12`) | Classifier input | 0 missing; median-imputed + `StandardScaler` inside CV |
| `season` | Derived (`winter`, `spring`, `monsoon`, `post_monsoon`) | Categorical | Classifier input & country clustering | Constant `'unknown'` fill + `OneHotEncoder(handle_unknown='ignore')` |
| `landslide_trigger` | Raw GLC field | Categorical | Rainfall filter & classifier input | Missing filled with `'unknown'`; `OneHotEncoder` inside CV |
| `country_name` | Raw GLC field | Categorical | Country filter, grouped CV, subgroup audit | Not used as a direct classifier input to avoid explicit country memorization |
| `fatality_count` | Raw GLC field | Numeric count | Defines `fatal_class` target only | **345 missing (18.7%) kept unknown** and excluded from classification; never imputed as 0 |
| `fatal_class` | `1` if `fatality_count > 0`, `0` if `== 0` | Binary target | Supervised target (1,500 labeled events) | **601 fatal (40.1%) vs. 899 non-fatal (59.9%)** |

**Class-balance handling and leakage prevention:** Because fatal events form the 40.1% minority class (601 fatal vs. 899 non-fatal), Logistic Regression and Decision Tree use `class_weight='balanced'`, and all four classifiers tune hyperparameters via **5-fold stratified CV** optimizing **fatal-class F1** strictly within each training partition. Preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) is encapsulated inside a `scikit-learn` `Pipeline`/`ColumnTransformer` so no test statistics leak into training folds. Exploratory data analysis (EDA) inspects only the 1,200 training events plus 345 unlabeled events (1,545 total); the 300 held-out test events remain unseen until final evaluation.

### 5.2 Primary stratified-split classification results

Table 3 reports primary held-out metrics (`n = 300`; 120 fatal, 180 non-fatal) alongside 5-fold training CV F1 (`mean ± sd`) and 1,000-resample 95% bootstrap CIs. Both baselines are evaluated on the exact same split: the **Most-Frequent Baseline** predicts non-fatal for every event (F1 = 0.0000, ROC-AUC = 0.5000), while the **Stratified Prior Baseline** samples predictions according to the 40.1% training fatal prior (F1 = 0.4609, 95% CI [0.376, 0.533]; ROC-AUC = 0.5472, 95% CI [0.487, 0.604]).

**Table 3.** Held-out classification metrics on the primary random stratified 80/20 split (`n = 1,200` train, `n = 300` test; 120 fatal test events) with 5-fold CV tuning (`mean ± sd`) and 95% bootstrap confidence intervals.

| Classifier (tuned parameters) | CV F1 (mean ± sd) | Test Acc. | Fatal Prec. | Fatal Recall | Fatal F1 [95% CI] | ROC-AUC [95% CI] | FN | FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Most-Frequent Baseline (`strategy='most_frequent'`) | 0.0000 ± 0.0000 | 0.6000 | 0.0000 | 0.0000 | 0.0000 [0.000, 0.000] | 0.5000 [0.500, 0.500] | 120 | 0 |
| Stratified Prior Baseline (`strategy='stratified'`) | 0.4163 ± 0.0322 | 0.5633 | 0.4553 | 0.4667 | 0.4609 [0.376, 0.533] | 0.5472 [0.487, 0.604] | 64 | 67 |
| Logistic Regression (`C=0.01`, `balanced`) | 0.4413 ± 0.0406 | 0.6267 | 0.5435 | 0.4167 | 0.4717 [0.390, 0.560] | 0.5930 [0.527, 0.666] | 70 | 42 |
| **Decision Tree** (`max_depth=5`, `min_samples_leaf=5`, `balanced`) | **0.5881 ± 0.0206** | **0.6567** | 0.5486 | **0.8000** | **0.6508 [0.581, 0.711]** | **0.7104 [0.652, 0.767]** | **24** | 79 |
| k-NN (`n_neighbors=3`, `weights='distance'`) | 0.5113 ± 0.0529 | 0.6433 | 0.5596 | 0.5083 | 0.5328 [0.447, 0.610] | 0.6664 [0.605, 0.729] | 59 | 48 |
| Gaussian Naive Bayes (`var_smoothing=1e-11`) | 0.2489 ± 0.0478 | 0.6200 | **0.6000** | 0.1500 | 0.2400 [0.156, 0.329] | 0.6207 [0.556, 0.686] | 102 | 12 |

On this random stratified split, the tuned **Decision Tree** is the only model whose fatal-F1 and ROC-AUC 95% CIs cleanly separate above the stratified prior baseline, cutting missed fatal events (FN) from 120 (majority baseline) and 64 (prior baseline) down to **24**, at the cost of **79 false positives**. **k-NN** ranks second in F1 (0.5328) and ROC-AUC (0.6664), while **Logistic Regression** achieves F1 = 0.4717—only marginally above the stratified prior baseline (0.4609) with overlapping CIs—and **Gaussian Naive Bayes** achieves the highest precision (0.6000, only 12 FP) but misses 102 of 120 fatal events (recall 0.1500).

### 5.3 Spatio-temporal validation: temporal, country-grouped, and cluster-grouped splits

To test whether random-split accuracy reflects true physical generalization or spatial/reporting memorization, Table 4 compares all six models across four validation protocols. Notice a critical reporting artifact in the raw GLC series: **2007 and 2008 contain 100% fatal events** (52/52 and 45/45), whereas 2015–2016 contain 32.7% fatal events (129/395), reflecting expansion of non-fatal catalog entries over time.

**Table 4.** Model performance across random stratified, temporal (`<=2014` vs. `>=2015`), country-grouped 5-fold CV, and spatial-cluster 3-fold CV protocols (`n = 1,500` labeled events).

| Protocol (Train / Test) | Model | CV / Fold F1 (mean ± sd) | Acc. | Recall | Fatal F1 [95% CI] | ROC-AUC [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| **Random Stratified 80/20** (`1,200 / 300`) | Most-Frequent Baseline | 0.0000 ± 0.0000 | 0.6000 | 0.0000 | 0.0000 [0.000, 0.000] | 0.5000 [0.500, 0.500] |
| | Stratified Prior Baseline | 0.4163 ± 0.0322 | 0.5633 | 0.4667 | 0.4609 [0.376, 0.533] | 0.5472 [0.487, 0.604] |
| | Logistic Regression | 0.4413 ± 0.0406 | 0.6267 | 0.4167 | 0.4717 [0.390, 0.560] | 0.5930 [0.527, 0.666] |
| | Decision Tree | 0.5881 ± 0.0206 | 0.6567 | 0.8000 | 0.6508 [0.581, 0.711] | 0.7104 [0.652, 0.767] |
| | k-NN | 0.5113 ± 0.0529 | 0.6433 | 0.5083 | 0.5328 [0.447, 0.610] | 0.6664 [0.605, 0.729] |
| | Gaussian Naive Bayes | 0.2489 ± 0.0478 | 0.6200 | 0.1500 | 0.2400 [0.156, 0.329] | 0.6207 [0.556, 0.686] |
| **Temporal Split** (`<=2014: 1,105` / `>=2015: 395`) | Most-Frequent Baseline | 0.0000 ± 0.0000 | 0.6734 | 0.0000 | 0.0000 [0.000, 0.000] | 0.5000 [0.500, 0.500] |
| | Stratified Prior Baseline | 0.4418 ± 0.0292 | 0.5215 | 0.4264 | 0.3679 [0.292, 0.438] | 0.4970 [0.439, 0.549] |
| | Logistic Regression | 0.4836 ± 0.0225 | 0.4380 | 0.6202 | 0.4188 [0.354, 0.478] | 0.5136 [0.448, 0.573] |
| | Decision Tree | 0.6372 ± 0.0389 | 0.5266 | 0.7674 | 0.5143 [0.454, 0.570] | 0.6059 [0.549, 0.663] |
| | k-NN | 0.5626 ± 0.0226 | 0.5392 | 0.4651 | 0.3974 [0.323, 0.466] | 0.5342 [0.477, 0.592] |
| | Gaussian Naive Bayes | 0.4760 ± 0.0744 | 0.4329 | 0.5814 | 0.4011 [0.334, 0.462] | 0.5142 [0.449, 0.579] |
| **Country-Grouped 5-Fold CV** (`1,500 OOF`) | Most-Frequent Baseline | 0.0947 ± 0.1894 | 0.3667 | 0.4742 | 0.3750 [0.346, 0.404] | 0.3845 [0.360, 0.408] |
| | Stratified Prior Baseline | 0.4273 ± 0.0489 | 0.4860 | 0.4459 | 0.4101 [0.376, 0.445] | 0.4794 [0.456, 0.505] |
| | Logistic Regression | 0.4880 ± 0.1178 | 0.5540 | 0.4476 | 0.4457 [0.408, 0.479] | 0.5282 [0.496, 0.557] |
| | Decision Tree | 0.5704 ± 0.2218 | 0.5353 | 0.6556 | 0.5306 [0.499, 0.560] | 0.5385 [0.511, 0.567] |
| | k-NN | 0.3766 ± 0.1351 | 0.4733 | 0.5507 | 0.4559 [0.425, 0.489] | 0.4592 [0.431, 0.491] |
| | Gaussian Naive Bayes | 0.3283 ± 0.0789 | 0.5460 | 0.2779 | 0.3291 [0.288, 0.366] | 0.4885 [0.457, 0.518] |
| **Spatial-Cluster 3-Fold CV** (`1,500 OOF`) | Most-Frequent Baseline | 0.0000 ± 0.0000 | 0.5993 | 0.0000 | 0.0000 [0.000, 0.000] | 0.5000 [0.500, 0.500] |
| | Stratified Prior Baseline | 0.3913 ± 0.0152 | 0.5053 | 0.3877 | 0.3858 [0.351, 0.420] | 0.4858 [0.462, 0.509] |
| | Logistic Regression | 0.5293 ± 0.0172 | 0.4273 | 0.8037 | 0.5293 [0.499, 0.556] | 0.5208 [0.490, 0.552] |
| | Decision Tree | 0.3733 ± 0.2322 | 0.4393 | 0.7371 | 0.5130 [0.485, 0.542] | 0.4793 [0.451, 0.509] |
| | k-NN | 0.3799 ± 0.1560 | 0.5167 | 0.5191 | 0.4626 [0.429, 0.496] | 0.5011 [0.472, 0.529] |
| | Gaussian Naive Bayes | 0.3821 ± 0.1950 | 0.5353 | 0.4775 | 0.4516 [0.415, 0.483] | 0.5284 [0.497, 0.558] |

Three decisive methodological findings emerge from Table 4:
1. **Temporal shift degrades discrimination:** Under the time-ordered 2015–2016 holdout, Decision Tree F1 falls from 0.6508 to **0.5143** (ROC-AUC 0.7104 to **0.6059**), while Logistic Regression (0.5136), k-NN (0.5342), and Gaussian NB (0.5142) perform near chance ranking.
2. **Spatial and country grouping exposes coordinate memorization:** Under Country-Grouped 5-Fold CV, Decision Tree ROC-AUC falls to **0.5385** (fold F1 SD ±0.2218) and k-NN drops below 0.50 (**0.4592**). Under Spatial-Cluster 3-Fold CV, **no classifier achieves an ROC-AUC above 0.5284** (Decision Tree = 0.4793).
3. **Random splits overstate transportability:** Because fatal-event reporting prevalence differs sharply by country (India 31.0% vs. Nepal 54.6% vs. Bangladesh 88.1%), random splits allow trees and k-NN to interpolate country-level reporting rates rather than generalizable physical casualty drivers.

### 5.4 Error analysis, per-country subgroup performance, and feature ablation

Held-out confusion matrices (`classification_confusion_matrices.png`) and exported errors (`classification_error_analysis.csv`) illustrate sharp precision-recall tradeoffs. Table 5 disaggregates primary held-out performance by country (`per_country_performance.csv`).

**Table 5.** Per-country held-out subgroup performance on the primary test partition (`n = 300`; Afghanistan had 0 test draws under class-only stratification and Bhutan had 1 non-fatal event).

| Country (Test $n$, Fatal, Share) | Model | Acc. | Fatal Prec. | Fatal Recall | Fatal F1 | ROC-AUC | FN / FP |
|---|---|---:|---:|---:|---:|---:|---:|
| **India** ($n=185$, 50 fatal, 27.0%) | Stratified Prior Baseline | 0.5676 | 0.3077 | 0.4800 | 0.3750 | 0.5400 | 26 / 54 |
| | Logistic Regression | 0.6541 | 0.3654 | 0.3800 | 0.3725 | 0.5498 | 31 / 33 |
| | Decision Tree | 0.6595 | 0.4156 | 0.6400 | 0.5039 | 0.6744 | 18 / 45 |
| | k-NN | 0.6378 | 0.3396 | 0.3600 | 0.3495 | 0.5825 | 32 / 35 |
| **Nepal** ($n=77$, 48 fatal, 62.3%) | Stratified Prior Baseline | 0.5195 | 0.6774 | 0.4375 | 0.5316 | 0.5463 | 27 / 10 |
| | Logistic Regression | 0.5714 | 0.8261 | 0.3958 | 0.5352 | 0.6976 | 29 / 4 |
| | Decision Tree | 0.6104 | 0.6184 | 0.9792 | 0.7581 | 0.5093 | 1 / 29 |
| | k-NN | 0.6104 | 0.7368 | 0.5833 | 0.6512 | 0.5984 | 20 / 10 |
| **Pakistan** ($n=18$, 8 fatal, 44.4%) | Stratified Prior Baseline | 0.7778 | 0.8333 | 0.6250 | 0.7143 | 0.7625 | 3 / 1 |
| | Logistic Regression | 0.5556 | 0.5000 | 0.6250 | 0.5556 | 0.5250 | 3 / 5 |
| | Decision Tree | 0.5556 | 0.5000 | 0.5000 | 0.5000 | 0.5438 | 4 / 4 |
| | k-NN | 0.6111 | 0.5714 | 0.5000 | 0.5333 | 0.6125 | 4 / 3 |
| **Sri Lanka** ($n=10$, 5 fatal, 50.0%) | Decision Tree | 0.9000 | 1.0000 | 0.8000 | 0.8889 | 0.9400 | 1 / 0 |
| **Bangladesh** ($n=9$, 9 fatal, 100.0%) | Decision Tree | 1.0000 | 1.0000 | 1.0000 | 1.0000 | — | 0 / 0 |
| **Bhutan** ($n=1$, 0 fatal, 0.0%) | Decision Tree | 0.0000 | 0.0000 | 0.0000 | 0.0000 | — | 0 / 1 |

Table 5 reveals strong subgroup heterogeneity: in **Nepal** (62.3% fatal test share), the Decision Tree achieves 0.9792 recall (1 FN, 29 FP) yet only **0.5093** ROC-AUC—showing it mostly applies a high regional fatal threshold rather than ranking Nepalese events accurately. Conversely, in **India** (27.0% fatal test share), Decision Tree ranking is stronger (ROC-AUC 0.6744) while precision drops to 0.4156 (45 FP).

To quantify which inputs drive classification, Table 6 presents a **feature ablation study** (`feature_ablation.csv`) on the primary stratified split.

**Table 6.** Feature ablation on the primary stratified split (`n = 1,200` train / `300` test), comparing spatial-only, temporal+trigger, and full five-feature models.

| Feature subset | Model | CV F1 (mean ± sd) | Test Acc. | Test Recall | Test F1 | Test ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| **Spatial Only** (`latitude`, `longitude`) | Logistic Regression | 0.4315 ± 0.0447 | 0.4133 | 0.3500 | 0.3231 | 0.4263 |
| | Decision Tree | 0.5347 ± 0.0414 | 0.6067 | 0.8167 | 0.6242 | 0.6439 |
| | k-NN | 0.5118 ± 0.0512 | 0.6733 | 0.5500 | 0.5739 | 0.6956 |
| | Gaussian Naive Bayes | 0.0000 ± 0.0000 | 0.6000 | 0.0000 | 0.0000 | 0.5267 |
| **Temporal + Trigger** (`month`, `season`, `trigger`) | Logistic Regression | 0.4355 ± 0.0249 | 0.6567 | 0.4333 | 0.5024 | 0.6187 |
| | Decision Tree | 0.4436 ± 0.0319 | 0.5200 | 0.4000 | 0.4000 | 0.5074 |
| | k-NN | 0.3959 ± 0.0477 | 0.5900 | 0.3583 | 0.4115 | 0.5611 |
| | Gaussian Naive Bayes | 0.2471 ± 0.0444 | 0.6233 | 0.1417 | 0.2313 | 0.5972 |
| **Full Features** (all 5 inputs) | Logistic Regression | 0.4413 ± 0.0406 | 0.6267 | 0.4167 | 0.4717 | 0.5930 |
| | Decision Tree | 0.5881 ± 0.0206 | 0.6567 | 0.8000 | 0.6508 | 0.7104 |
| | k-NN | 0.5113 ± 0.0529 | 0.6433 | 0.5083 | 0.5328 | 0.6664 |
| | Gaussian Naive Bayes | 0.2489 ± 0.0478 | 0.6200 | 0.1500 | 0.2400 | 0.6207 |

Spatial coordinates alone already account for nearly all k-NN discrimination (ROC-AUC 0.6956 vs. 0.6664) and most of the Decision Tree's F1 (0.6242 vs. 0.6508), whereas temporal and trigger variables alone drop the Decision Tree to near-random AUC (0.5074) while slightly aiding linear Logistic Regression (AUC 0.6187). Combining spatial and temporal/trigger features yields the highest Decision Tree CV F1 (0.5881) and test ROC-AUC (0.7104), confirming modest complementarity alongside strong spatial dependence.

### 5.5 Coordinate-clustering results and cluster profiles

Across all 1,845 filtered South Asian events at fixed $k=3$, **K-means** achieves a silhouette score of **0.6070**, compared with **0.5728** for **Agglomerative clustering (Ward linkage)** (Table 7). Table 8 provides the full geographic, country, and fatality profile of the three K-means clusters (`spatial_cluster_profiles.csv`) rather than relying on map colors alone.

**Table 7.** Unsupervised coordinate-clustering comparison on all 1,845 filtered South Asian events ($k=3$).

| Method | Clusters ($k$) | Silhouette score | Distance basis |
|---|---:|---:|---|
| K-means | 3 | 0.6070 | Unprojected degrees (Euclidean) |
| Agglomerative (Ward linkage) | 3 | 0.5728 | Unprojected degrees (Euclidean) |

**Table 8.** Quantitative profile of the three K-means coordinate clusters across South Asia (`n = 1,845` filtered events).

| Cluster (Geographic belt) | Events (Share %) | Centroid (Lat, Lon) | Known labels | Fatal events (Fatal rate %) | Total fatalities | Country composition |
|---|---:|---|---:|---:|---:|---|
| **Cluster 1** (Eastern Himalaya & Bengal Basin) | 795 (43.1%) | (26.47° N, 89.16° E) | 645 | 277 (42.9%) | 1,985 | India (431), Nepal (300), Bangladesh (45), Bhutan (19) |
| **Cluster 2** (Western Himalaya & Hindu Kush) | 761 (41.2%) | (31.87° N, 77.02° E) | 624 | 239 (38.3%) | 9,092 | India (522), Pakistan (118), Nepal (108), Afghanistan (13) |
| **Cluster 3** (Southern Peninsula & Sri Lanka) | 289 (15.7%) | (12.60° N, 76.97° E) | 231 | 85 (36.8%) | 653 | India (215), Sri Lanka (74) |

Cluster 1 exhibits the highest fatal-event prevalence (42.9% of known labels), driven heavily by Nepal and Bangladesh; Cluster 2 records the largest cumulative death toll (9,092 fatalities) due to extreme catastrophic events; and Cluster 3 groups Western Ghats and Sri Lankan monsoon events (36.8% fatal rate).

### 5.6 Monthly event-count baseline

Aggregating dated records by calendar month from January 2007 through October 2016 (filling unobserved intervening months with zeros) and evaluating a calendar-month seasonal-average baseline on the final 12 observed months (November 2015–October 2016) yields **MAE = 7.87 events/month**, **RMSE = 13.06 events/month**, and **mean residual (actual minus forecast) = −3.52 events/month**. Because the filtered South Asia series ends in October 2016, future-dated seasonal projections represent historical calendar-month averages rather than observed events or current hazard forecasts.

---

## 6. Limitations, Ethics of Casualty Data, and Next Steps

### 6.1 Methodological and data limitations

1. **Stale and incomplete catalog coverage:** The local GLC file ends in September 2017 globally and October 2016 in the South Asia rainfall subset. Missing months and unrecorded landslides reflect reporting and media gaps, not stable terrain [3, 4].
2. **Temporal reporting shift:** Early catalog years (2007–2008) record almost exclusively fatal events, inflating temporal shift when predicting later years (2015–2016).
3. **Lack of physical susceptibility covariates:** Latitude, longitude, month, season, and coarse trigger labels omit slope angle, lithology, land use, antecedent rainfall intensity, and building/population exposure [1, 8, 17].
4. **Unprojected clustering coordinates:** Euclidean clustering on raw degrees distorts ground distances across latitudes; clusters summarize catalog geometry rather than hazard zones.
5. **Unverified probability calibration:** ROC-AUC evaluates ranking across thresholds; default 0.50 cutoffs are not cost-optimized or probability-calibrated for emergency dispatch.

### 6.2 Ethics note on casualty data

Working with human casualty records carries distinct ethical responsibilities. Media-derived catalogs systematically under-report non-fatal and remote events in marginalized or conflict-affected mountain communities, creating uneven label noise and survivor/visibility bias [3, 6]. Deploying a classifier trained on biased reporting could inadvertently de-prioritize under-reported rural districts during disaster triage or misrepresent regional vulnerability. All analyses here retain missing fatality counts as unknown (`NaN`), avoid imputing unverified records as non-fatal, report aggregate subgroup statistics rather than individual victim details, and explicitly restrict model claims to retrospective inventory-audit illustration.

### 6.3 Next steps

Future work should migrate to updated, continuously maintained inventories (such as NASA's Cooperative Open Online Landslide Repository, COOLR) [4], integrate terrain morphometry and satellite precipitation covariates (e.g., GPM IMERG) with tree ensembles or spatial-temporal CNNs [12, 18], enforce spatial-block and temporal CV during hyperparameter selection [20], and evaluate probability calibration and cost-sensitive decision thresholds.

---

## 7. Data Availability, Reproducibility Setup, and Declarations

### 7.1 Data availability and licence

The source dataset is NASA's **Global Landslide Catalog (GLC) Export**, publicly hosted on Data.gov (`https://catalog.data.gov/dataset/global-landslide-catalog-export`) [25]. As a U.S. Government dataset prepared by NASA Goddard Space Flight Center, the catalog is openly available in the **public domain** for research and educational reuse with attribution to Kirschbaum et al. (2010, 2015) [3, 4]. The local snapshot `Global_Landslide_Catalog_Export_rows.csv` (8,479,717 bytes; SHA-256 `2c4898899dd4f373c4320e121c5b655ebb5394d431fa42e57ec4828d07d48b04`; accessed November 1, 2026) is included in the repository alongside `download_glc_data.py` for retrieval and checksum verification.

### 7.2 Reproducibility setup

All experiments were executed under **Python 3.14.4** with pinned dependencies in `requirements.txt` (`numpy==2.5.4`, `pandas==3.1.0`, `scikit-learn==1.9.1`, `matplotlib==3.11.2`, `seaborn==0.13.2`). Running `python run_landslide_analysis.py` regenerates every CSV metric table, subgroup summary, ablation table, and figure in this report deterministically (`random_state=42`).

### 7.3 Declarations

- **Funding:** This research received no external funding and was conducted as part of undergraduate coursework in Machine Learning (B.Sc. (H) Computer Science, Semester V) at Ramanujan College, University of Delhi.
- **Competing interests:** The author declares no competing financial or non-financial interests.
- **Author contributions:** Roshan Kumar conceived the study framing, curated the repository and catalog snapshot, implemented and executed the analysis pipeline, verified literature citations, and authored and revised the manuscript.
- **Ethics statement:** No human subjects intervention or personally identifiable data collection was performed; all analyses rely exclusively on public aggregate disaster-catalog records.
- **AI-use statement:** Generative AI assistance (Gemini / Antigravity coding assistant) was used to help refactor the Python analysis pipeline (`run_landslide_analysis.py`), implement multi-protocol spatio-temporal validation, bootstrap confidence intervals, and subgroup/ablation exports, verify bibliographic metadata/DOIs against online sources, and typeset the HTML-to-PDF layout. The author reviewed, executed, verified all numerical outputs and citations, and takes full responsibility for the final content.
- **Code availability:** Full source code, pinned dependencies, and generated artifacts are openly available at `https://github.com/roshan801302/landslide-analysis-south-asia.git`.

---

## References

1. Reichenbach, P., Rossi, M., Malamud, B. D., Mihir, M., & Guzzetti, F. (2018). A review of statistically-based landslide susceptibility models. *Earth-Science Reviews*, 180, 60–91. https://doi.org/10.1016/j.earscirev.2018.03.001
2. Merghadi, A., Yunus, A. P., Dou, J., Whiteley, J., Pham, B. T., Bui, D. T., Avtar, R., & Abderrahmane, B. (2020). Machine learning methods for landslide susceptibility studies: A comparative overview of algorithm performance. *Earth-Science Reviews*, 207, 103225. https://doi.org/10.1016/j.earscirev.2020.103225
3. Kirschbaum, D. B., Adler, R., Hong, Y., Hill, S., & Lerner-Lam, A. (2010). A global landslide catalog for hazard applications: Method, results, and limitations. *Natural Hazards*, 52(3), 561–575. https://doi.org/10.1007/s11069-009-9401-4
4. Kirschbaum, D., Stanley, T., & Zhou, Y. (2015). Spatial and temporal analysis of a global landslide catalog. *Geomorphology*, 249, 4–15. https://doi.org/10.1016/j.geomorph.2015.03.016
5. Stanley, T. A., & Kirschbaum, D. B. (2017). A heuristic approach to global landslide susceptibility mapping. *Natural Hazards*, 87(1), 145–164. https://doi.org/10.1007/s11069-017-2757-y
6. Froude, M. J., & Petley, D. N. (2018). Global fatal landslide occurrence from 2004 to 2016. *Natural Hazards and Earth System Sciences*, 18(8), 2161–2181. https://doi.org/10.5194/nhess-18-2161-2018
7. Guzzetti, F., Mondini, A. C., Cardinali, M., Fiorucci, P., Santangelo, M., & Chang, K.-T. (2012). Landslide inventory maps: New tools for an old problem. *Earth-Science Reviews*, 112(1–2), 42–66. https://doi.org/10.1016/j.earscirev.2012.02.001
8. Dikshit, A., Sarkar, R., Pradhan, B., Segoni, S., & Alamri, A. M. (2020). Rainfall induced landslide studies in Indian Himalayan region: A critical review. *Applied Sciences*, 10(7), 2466. https://doi.org/10.3390/app10072466
9. Ma, Z., & Mei, G. (2021). Deep learning for geological hazards analysis: Data, models, applications, and opportunities. *Earth-Science Reviews*, 223, 103858. https://doi.org/10.1016/j.earscirev.2021.103858
10. Ma, Z., Mei, G., & Piccialli, F. (2021). Machine learning for landslides prevention: A survey. *Neural Computing and Applications*, 33, 10881–10907. https://doi.org/10.1007/s00521-021-05829-y
11. Tehrani, F. S., Calvello, M., Liu, Z., Zhang, L., & Lacasse, S. (2022). Machine learning and landslide studies: Recent advances and applications. *Natural Hazards*, 114(2), 1197–1245. https://doi.org/10.1007/s11069-022-05423-7
12. Liu, R., Yang, X., Xu, C., Wei, L., & Zeng, X. (2022). Comparative study of convolutional neural network and conventional machine learning methods for landslide susceptibility mapping. *Remote Sensing*, 14(2), 321. https://doi.org/10.3390/rs14020321
13. Xiong, Y., Zhou, Y., Wang, F., Wang, S., Wang, Z., Ji, J., Wang, J., Zou, W., You, D., & Qin, G. (2022). A novel intelligent method based on the Gaussian heatmap sampling technique and convolutional neural network for landslide susceptibility mapping. *Remote Sensing*, 14(12), 2866. https://doi.org/10.3390/rs14122866
14. Zhang, S., Bai, L., Li, Y., Li, W., & Xie, M. (2022). Comparing convolutional neural network and machine learning models in landslide susceptibility mapping: A case study in Wenchuan County. *Frontiers in Environmental Science*, 10, 886841. https://doi.org/10.3389/fenvs.2022.886841
15. Özalp, A. Y., Akinci, H., & Zeybek, M. (2023). Comparative analysis of tree-based ensemble learning algorithms for landslide susceptibility mapping: A case study in Rize, Turkey. *Water*, 15(14), 2661. https://doi.org/10.3390/w15142661
16. Li, Y., Ming, D., Zhang, L., Niu, Y., & Chen, Y. (2024). Seismic landslide susceptibility assessment using Newmark displacement based on a dual-channel convolutional neural network. *Remote Sensing*, 16(3), 566. https://doi.org/10.3390/rs16030566
17. Segoni, S., Piciullo, L., & Gariano, S. L. (2018). A review of the recent literature on rainfall thresholds for landslide occurrence. *Landslides*, 15(8), 1483–1501. https://doi.org/10.1007/s10346-018-0966-4
18. Mondini, A. C., Guzzetti, F., & Melillo, M. (2023). Deep learning forecast of rainfall-induced shallow landslides. *Nature Communications*, 14(1), 2466. https://doi.org/10.1038/s41467-023-38135-y
19. Peng, B., & Wu, X. (2024). Optimizing rainfall-triggered landslide thresholds for daily landslide hazard warning in the Three Gorges Reservoir area. *Natural Hazards and Earth System Sciences*, 24(11), 3991–4013. https://doi.org/10.5194/nhess-24-3991-2024
20. Schratz, P., Muenchow, J., Iturritxa, E., Richter, J., & Brenning, A. (2019). Hyperparameter tuning and performance assessment of statistical and machine-learning algorithms using spatial data. *Ecological Modelling*, 406, 109–120. https://doi.org/10.1016/j.ecolmodel.2019.06.002
21. Fawcett, T. (2006). An introduction to ROC analysis. *Pattern Recognition Letters*, 27(8), 861–874. https://doi.org/10.1016/j.patrec.2005.10.010
22. Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE*, 10(3), e0118432. https://doi.org/10.1371/journal.pone.0118432
23. Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53–65. https://doi.org/10.1016/0377-0427(87)90125-7
24. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
25. NASA Goddard Space Flight Center. *Global Landslide Catalog Export*. U.S. Government Open Data Portal (Data.gov). Public Domain. https://catalog.data.gov/dataset/global-landslide-catalog-export (Accessed November 1, 2026).
26. United Nations. *Sustainable Development Goal 11: Make cities and human settlements inclusive, safe, resilient and sustainable (Target 11.5)*. https://sdgs.un.org/goals/goal11
