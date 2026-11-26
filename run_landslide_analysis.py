#!/usr/bin/env python3
"""
Review-oriented landslide machine-learning survey and illustrative analysis.

The experiment compares fatality classifiers and coordinate-clustering methods
on South Asian records from the Global Landslide Catalog.

This script performs:
1. Data Acquisition & Loading - NASA Global Landslide Catalog (GLC) with synthetic fallback
2. Data Cleaning & Preprocessing - Pipeline with imputation, scaling, encoding
3. Exploratory Data Analysis - Training-partition distributions and diagnostics
4. Temporal and seasonal analysis - Catalog-count baselines and country profiles
5. Unsupervised Spatial Clustering - K-means and hierarchical methods
6. Supervised Classification - Cross-validation tuning and baseline comparison
7. Evaluation & Reporting - Held-out metrics, error analysis, and ROC curves

Author: Roshan Kumar (Department of Computer Science, Ramanujan College, University of Delhi)
"""

import os
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import BoundaryNorm, ListedColormap

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold,
    StratifiedKFold,
    train_test_split,
)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (
    silhouette_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    classification_report,
    confusion_matrix,
)
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

warnings.filterwarnings("ignore")

# Set style for visualizations
plt.style.use("seaborn-v0_8")
sns.set_palette("husl")

SOUTH_ASIA_COUNTRIES = (
    'Afghanistan',
    'Bangladesh',
    'Bhutan',
    'India',
    'Maldives',
    'Nepal',
    'Pakistan',
    'Sri Lanka',
)
SOUTH_ASIA_MAP_EXTENT = (60, 100, 0, 40)
SPATIAL_CLUSTER_COUNT = 3


def install_instructions():
    """Print installation instructions for required libraries."""
    print("=" * 80)
    print("INSTALLATION INSTRUCTIONS")
    print("=" * 80)
    print("From the project directory, create an environment and install:")
    print("\npython -m pip install -r requirements.txt")
    print("=" * 80)
    print()


def load_landslide_data(file_path=None):
    """
    Load NASA Global Landslide Catalog (GLC) dataset or create synthetic fallback.
    
    Args:
        file_path (str, optional): Path to the CSV file. If None, looks in common locations.
    
    Returns:
        pd.DataFrame: Loaded landslide dataset
    """
    print("=" * 80)
    print("1. DATA ACQUISITION & LOADING")
    print("=" * 80)
    
    # Define potential file paths
    project_dir = Path(__file__).resolve().parent
    potential_paths = [
        Path(file_path) if file_path is not None else None,
        project_dir / "Global_Landslide_Catalog_Export_rows.csv",
        Path.cwd() / "Global_Landslide_Catalog_Export_rows.csv",
        project_dir / "data" / "Global_Landslide_Catalog_Export_rows.csv",
    ]
    
    df = None
    for path in potential_paths:
        if path is not None and os.path.exists(path):
            try:
                print(f"Loading dataset from: {path}")
                df = pd.read_csv(path)
                print(f"✓ Successfully loaded dataset with {len(df)} records and {len(df.columns)} columns")
                break
            except Exception as e:
                print(f"✗ Error loading from {path}: {e}")
    
    if df is None:
        print("\n⚠ File not found locally. Creating realistic synthetic fallback dataframe...")
        print("This creates demonstration records across the South Asia analysis extent")
        df = create_synthetic_data()
        print(f"✓ Created synthetic dataset with {len(df)} records")
    
    # Display basic info
    print("\nDataset Overview:")
    print(f"  - Shape: {df.shape}")
    print(f"  - Columns: {', '.join(df.columns[:10])}...")
    print(f"  - Date range: {df['event_date'].min() if 'event_date' in df else 'N/A'} to {df['event_date'].max() if 'event_date' in df else 'N/A'}")
    
    return df


def create_synthetic_data(n_samples=1500):
    """
    Create realistic synthetic landslide data mimicking NASA GLC schema for South Asia.
    
    Args:
        n_samples (int): Number of synthetic samples to generate
    
    Returns:
        pd.DataFrame: Synthetic dataset
    """
    np.random.seed(42)
    
    # Approximate South Asian locations for pipeline demonstrations.
    
    data = []
    
    # Define regions
    regions = [
        # Western Ghats (India)
        {'country': 'India', 'lat_range': (8, 20), 'lon_range': (72, 78), 'weight': 0.32},
        # Himalayas - India
        {'country': 'India', 'lat_range': (25, 35), 'lon_range': (75, 95), 'weight': 0.24},
        # Himalayas - Nepal
        {'country': 'Nepal', 'lat_range': (26, 30), 'lon_range': (80, 88), 'weight': 0.15},
        # Himalayas - Pakistan
        {'country': 'Pakistan', 'lat_range': (30, 36), 'lon_range': (70, 77), 'weight': 0.08},
        # Bangladesh (hill tracts)
        {'country': 'Bangladesh', 'lat_range': (22, 26), 'lon_range': (91, 93), 'weight': 0.05},
        # Sri Lanka (highlands)
        {'country': 'Sri Lanka', 'lat_range': (6, 9), 'lon_range': (80, 81), 'weight': 0.05},
        # Bhutan
        {'country': 'Bhutan', 'lat_range': (27, 28), 'lon_range': (89, 92), 'weight': 0.06},
        # Afghanistan
        {'country': 'Afghanistan', 'lat_range': (29, 38), 'lon_range': (60, 75), 'weight': 0.05},
    ]
    
    # Trigger types common in South Asia
    triggers = ['rain', 'downpour', 'monsoon', 'continuous_rain', 'tropical_cyclone', 'earthquake']
    trigger_probs = [0.35, 0.25, 0.15, 0.10, 0.08, 0.07]
    
    for i in range(n_samples):
        # Select region
        region = np.random.choice(regions, p=[r['weight'] for r in regions])
        lat = np.random.uniform(region['lat_range'][0], region['lat_range'][1])
        lon = np.random.uniform(region['lon_range'][0], region['lon_range'][1])
        
        # Generate date (2000-2020)
        year = np.random.randint(2000, 2021)
        month = np.random.randint(1, 13)
        day = np.random.randint(1, 29)
        event_date = f"{month:02d}/{day:02d}/{year} 12:00:00 AM"
        
        # Generate trigger
        trigger = np.random.choice(triggers, p=trigger_probs)
        
        # Fatalities - skewed (mostly non-fatal)
        if np.random.random() < 0.25:  # 25% fatal
            fatalities = np.random.randint(1, 51)
        else:
            fatalities = 0
        
        data.append({
            'event_id': i + 1000,
            'event_date': event_date,
            'country_name': region['country'],
            'latitude': round(lat, 6),
            'longitude': round(lon, 6),
            'landslide_trigger': trigger,
            'fatality_count': fatalities,
            'injury_count': np.random.randint(0, 20) if fatalities > 0 else np.random.randint(0, 5),
            'landslide_size': np.random.choice(['small', 'medium', 'large'], p=[0.5, 0.35, 0.15]),
            'landslide_category': 'landslide',
            'source_name': 'Synthetic',
        })
    
    return pd.DataFrame(data)


def filter_south_asia(df):
    """
    Filter dataset to South Asian countries and rainfall-related events.
    
    Args:
        df (pd.DataFrame): Input dataset
    
    Returns:
        pd.DataFrame: Filtered South Asia dataset
    """
    print("\n" + "=" * 80)
    print("FILTERING FOR SOUTH ASIA")
    print("=" * 80)
    
    # Keep events from across South Asia rather than clipping to two subregions.
    if 'country_name' in df.columns:
        df_filtered = df[df['country_name'].isin(SOUTH_ASIA_COUNTRIES)].copy()
    else:
        if {'latitude', 'longitude'}.issubset(df.columns):
            min_lon, max_lon, min_lat, max_lat = SOUTH_ASIA_MAP_EXTENT
            in_extent = (
                df['latitude'].between(min_lat, max_lat)
                & df['longitude'].between(min_lon, max_lon)
            )
            df_filtered = df.loc[in_extent].copy()
        else:
            df_filtered = df.copy()
    
    print(f"Records after country filter: {len(df_filtered)}")

    if 'landslide_trigger' in df_filtered.columns:
        triggers = df_filtered['landslide_trigger'].astype('string').str.strip().str.lower()
        rainfall_triggers = {
            'rain',
            'downpour',
            'monsoon',
            'continuous_rain',
            'tropical_cyclone',
            'snowfall_snowmelt',
            'rainfall',
        }
        rainfall_mask = triggers.isin(rainfall_triggers) | triggers.str.contains(
            r'rain|monsoon|downpour|cyclone', na=False
        )
        rainfall_events = df_filtered.loc[rainfall_mask].copy()
        print(f"Records after rainfall trigger filter: {len(rainfall_events)}")

        if rainfall_events.empty and not df_filtered.empty:
            print(
                "\n⚠ No rainfall-triggered South Asian events found. "
                "Using all South Asian catalog events."
            )
        else:
            df_filtered = rainfall_events

    print(f"✓ Final filtered dataset: {len(df_filtered)} records")
    if 'country_name' in df_filtered.columns:
        print(f"  - Countries: {df_filtered['country_name'].value_counts().to_dict()}")
    
    return df_filtered


def clean_and_preprocess(df):
    """
    Data cleaning & preprocessing pipeline.
    
    Args:
        df (pd.DataFrame): Filtered dataset
    
    Returns:
        tuple: (processed_df, X, y, preprocessor)
    """
    print("\n" + "=" * 80)
    print("2. DATA CLEANING & PREPROCESSING")
    print("=" * 80)
    
    df_clean = df.copy()
    
    # Handle missing values in key columns
    print("Handling missing values...")
    key_cols = ['latitude', 'longitude', 'event_date', 'landslide_trigger', 'fatality_count']
    for col in key_cols:
        if col in df_clean.columns:
            missing = df_clean[col].isna().sum()
            if missing > 0:
                print(f"  - {col}: {missing} missing values")
    
    # Drop rows with missing critical coordinates
    if 'latitude' in df_clean.columns and 'longitude' in df_clean.columns:
        before = len(df_clean)
        df_clean.dropna(subset=['latitude', 'longitude'], inplace=True)
        print(f"  ✓ Dropped {before - len(df_clean)} rows with missing coordinates")
    
    # Keep unknown fatality labels missing; absence of a report is not evidence
    # that an event had zero fatalities.
    if 'fatality_count' in df_clean.columns:
        df_clean['fatality_count'] = pd.to_numeric(
            df_clean['fatality_count'], errors='coerce'
        )
        unknown_fatalities = int(df_clean['fatality_count'].isna().sum())
        print(f"  ✓ Kept {unknown_fatalities} missing fatality counts as unknown")
    
    # Fill missing trigger with 'unknown'
    if 'landslide_trigger' in df_clean.columns:
        df_clean['landslide_trigger'] = df_clean['landslide_trigger'].fillna('unknown')
        print(f"  ✓ Filled missing triggers with 'unknown'")
    
    # Create binary target column for classification: fatal_class = 1 if fatalities > 0, else 0
    print("\nCreating target variable...")
    known_fatality = df_clean['fatality_count'].notna()
    df_clean['fatal_class'] = (
        df_clean['fatality_count'].gt(0).astype(float).where(known_fatality)
    )
    class_dist = df_clean.loc[known_fatality, 'fatal_class'].value_counts()
    known_count = int(known_fatality.sum())
    print(f"  - Fatal (1): {class_dist.get(1, 0)}")
    print(f"  - Non-fatal (0): {class_dist.get(0, 0)}")
    print(f"  - Known fatality labels: {known_count} of {len(df_clean)} events")
    
    # Extract temporal features (month, season) from dates
    print("\nExtracting temporal features...")
    if 'event_date' in df_clean.columns:
        try:
            # Parse dates - handle multiple formats
            df_clean['event_date_parsed'] = pd.to_datetime(df_clean['event_date'], errors='coerce', format='%m/%d/%Y %I:%M:%S %p')
            # Try alternative format if needed
            mask_na = df_clean['event_date_parsed'].isna()
            if mask_na.sum() > 0:
                df_clean.loc[mask_na, 'event_date_parsed'] = pd.to_datetime(df_clean.loc[mask_na, 'event_date'], errors='coerce')
            
            df_clean['month'] = df_clean['event_date_parsed'].dt.month.fillna(0).astype(int)
            df_clean['year'] = df_clean['event_date_parsed'].dt.year.fillna(0).astype(int)
            
            # Define seasons (Northern Hemisphere: India/Nepal/Pakistan/Bhutan/Bangladesh)
            def get_season(month):
                if pd.isna(month) or month == 0:
                    return 'unknown'
                if month in [12, 1, 2]:
                    return 'winter'
                elif month in [3, 4, 5]:
                    return 'spring'
                elif month in [6, 7, 8, 9]:  # Monsoon dominant
                    return 'monsoon'
                elif month in [10, 11]:
                    return 'post_monsoon'
                return 'unknown'
            
            df_clean['season'] = df_clean['month'].apply(get_season)
            print(f"  ✓ Extracted month, year, and season")
            print(f"    - Season distribution: {df_clean['season'].value_counts().to_dict()}")
        except Exception as e:
            print(f"  ✗ Error parsing dates: {e}")
            df_clean['month'] = 0
            df_clean['season'] = 'unknown'
    else:
        df_clean['month'] = 0
        df_clean['season'] = 'unknown'
    
    # Prepare features for modeling
    print("\nPreparing feature sets...")
    
    # Features for clustering (spatial only)
    X_cluster = df_clean[['latitude', 'longitude']].copy()
    
    # Features for classification
    # Use relevant features: coordinates, month, season, trigger
    feature_cols = []
    if 'latitude' in df_clean.columns:
        feature_cols.append('latitude')
    if 'longitude' in df_clean.columns:
        feature_cols.append('longitude')
    if 'month' in df_clean.columns:
        feature_cols.append('month')
    if 'season' in df_clean.columns:
        feature_cols.append('season')
    if 'landslide_trigger' in df_clean.columns:
        feature_cols.append('landslide_trigger')
    
    labeled_events = df_clean['fatal_class'].notna()
    X_class = df_clean.loc[labeled_events, feature_cols].copy()
    y_class = df_clean.loc[labeled_events, 'fatal_class'].astype(int).copy()
    
    print(f"  - Clustering features: {list(X_cluster.columns)}")
    print(f"  - Classification features: {list(X_class.columns)}")
    print(f"  - Labeled events used for classification: {len(X_class)}")
    
    # Build scikit-learn Pipeline for classification (median imputation, scaling, one-hot encoding)
    print("\nBuilding preprocessing pipeline to prevent data leakage...")
    preprocessor = build_preprocessor(feature_cols)
    print("  ✓ Pipeline components:")
    print("    - Numeric: median imputation → standard scaling")
    print("    - Categorical: constant imputation → one-hot encoding")
    
    return df_clean, X_cluster, X_class, y_class, preprocessor


def build_preprocessor(feature_cols):
    """Build a leakage-free ColumnTransformer for any subset of classifier features."""
    numeric_candidates = ['latitude', 'longitude', 'month']
    categorical_candidates = ['season', 'landslide_trigger']
    numeric_features = [c for c in numeric_candidates if c in feature_cols]
    categorical_features = [c for c in categorical_candidates if c in feature_cols]

    transformers = []
    if numeric_features:
        numeric_transformer = Pipeline(
            steps=[
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler()),
            ]
        )
        transformers.append(('num', numeric_transformer, numeric_features))

    if categorical_features:
        categorical_transformer = Pipeline(
            steps=[
                ('imputer', SimpleImputer(strategy='constant', fill_value='unknown')),
                ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
            ]
        )
        transformers.append(('cat', categorical_transformer, categorical_features))

    return ColumnTransformer(transformers=transformers, remainder='drop')


def perform_exploratory_data_analysis(df_clean):
    """Summarize and visualize the filtered inventory before model fitting."""
    print("\n" + "=" * 80)
    print("3. TRAINING-PARTITION EXPLORATORY DATA ANALYSIS")
    print("=" * 80)

    numeric_features = ['latitude', 'longitude', 'month', 'year']
    available_numeric = [
        column for column in numeric_features if column in df_clean.columns
    ]
    numeric_summary = df_clean[available_numeric].describe().T
    numeric_summary['median'] = df_clean[available_numeric].median()
    numeric_summary['skew'] = df_clean[available_numeric].skew()
    print("\nNumeric feature summaries:")
    print(numeric_summary.round(3).to_string())

    class_counts = (
        df_clean['fatal_class'].value_counts(dropna=True)
        .reindex([0, 1], fill_value=0)
        .astype(int)
    )
    known_labels = int(class_counts.sum())
    unknown_labels = int(df_clean['fatal_class'].isna().sum())
    fatal_rate = float(class_counts.get(1, 0) / known_labels) if known_labels else 0
    print(
        f"\nKnown fatality labels: {known_labels}; unknown labels: "
        f"{unknown_labels}; fatal share among known labels: {fatal_rate:.1%}"
    )

    if 'fatality_count' in df_clean.columns:
        known_fatalities = df_clean['fatality_count'].dropna()
        if not known_fatalities.empty:
            print(
                "Fatality-count distribution (known labels): "
                f"median={known_fatalities.median():.1f}, "
                f"75th percentile={known_fatalities.quantile(0.75):.1f}, "
                f"maximum={known_fatalities.max():.1f}"
            )

    season_rates = (
        df_clean.dropna(subset=['fatal_class'])
        .groupby('season', observed=False)['fatal_class']
        .mean()
        .sort_values(ascending=False)
    )
    if not season_rates.empty:
        print(
            "Observed fatal-event share by season (descriptive, not used for "
            "feature selection): "
            + ", ".join(
                f"{season}={rate:.1%}" for season, rate in season_rates.items()
            )
        )

    correlation_features = [
        column for column in ('latitude', 'longitude', 'month')
        if column in df_clean.columns
    ]
    correlation = df_clean[correlation_features].corr(method='spearman')
    if len(correlation_features) > 1:
        upper_triangle = correlation.where(
            np.triu(np.ones(correlation.shape), k=1).astype(bool)
        )
        strongest_pair = upper_triangle.abs().stack().idxmax()
        strongest_correlation = correlation.loc[strongest_pair[0], strongest_pair[1]]
        print(
            f"Strongest numeric-feature Spearman association: "
            f"{strongest_pair[0]} vs {strongest_pair[1]} "
            f"(rho={strongest_correlation:.3f})"
        )

    print(
        "\nModeling implications: missing fatality labels remain excluded rather "
        "than imputed as non-fatal; stratification preserves the observed class "
        "mix; fatal-class F1 is the tuning objective; numeric features are "
        "scaled for distance-based k-NN, and categorical features are "
        "one-hot encoded without imposing an ordinal relationship."
    )

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for column, ax, color in (
        ('latitude', axes[0, 0], '#5470c6'),
        ('longitude', axes[0, 1], '#2f855a'),
    ):
        sns.histplot(
            data=df_clean, x=column, bins=30, kde=True, ax=ax, color=color
        )
        ax.set_title(f'{column.title()} distribution')

    sns.countplot(data=df_clean, x='month', ax=axes[0, 2], color='#ed8936')
    axes[0, 2].set_title('Recorded events by month')
    axes[0, 2].set_xlabel('Month (0 = unavailable)')

    log_fatalities = np.log1p(df_clean['fatality_count'].dropna())
    sns.histplot(log_fatalities, bins=30, kde=True, ax=axes[1, 0],
                 color='#805ad5')
    axes[1, 0].set_title('Reported fatalities (log1p scale)')
    axes[1, 0].set_xlabel('log(1 + fatality count)')

    sns.countplot(
        data=df_clean.dropna(subset=['fatal_class']),
        x='fatal_class',
        order=[0.0, 1.0],
        ax=axes[1, 1],
        color='#319795',
    )
    axes[1, 1].set_title('Known outcome class balance')
    axes[1, 1].set_xlabel('Fatal class (0 = non-fatal, 1 = fatal)')

    season_plot = (
        df_clean.dropna(subset=['fatal_class'])
        .groupby('season', observed=False)['fatal_class']
        .mean()
        .sort_values(ascending=False)
        .rename('Fatal-event share')
        .reset_index()
    )
    sns.barplot(
        data=season_plot, x='season', y='Fatal-event share',
        ax=axes[1, 2], color='#dd6b20',
    )
    axes[1, 2].set_title('Fatal-event share by season')
    axes[1, 2].tick_params(axis='x', rotation=20)
    axes[1, 2].set_ylim(0, 1)
    fig.suptitle('Training-partition EDA (held-out test excluded)', fontsize=15)
    fig.tight_layout()
    fig.savefig('landslide_eda_distributions.png', dpi=240, bbox_inches='tight')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        correlation, annot=True, fmt='.2f', cmap='vlag', center=0,
        square=True, ax=ax,
    )
    ax.set_title('Spearman correlation of numeric classifier inputs')
    fig.tight_layout()
    fig.savefig('landslide_eda_correlations.png', dpi=240, bbox_inches='tight')
    plt.close(fig)

    outlier_features = ['latitude', 'longitude', 'fatality_count']
    fig, axes = plt.subplots(1, len(outlier_features), figsize=(12, 5))
    for feature, ax in zip(outlier_features, axes):
        values = df_clean[feature].dropna()
        if feature == 'fatality_count':
            values = np.log1p(values)
        sns.boxplot(y=values, ax=ax, color='#90cdf4')
        ax.set_title(
            'log(1 + fatalities)' if feature == 'fatality_count' else feature.title()
        )
        ax.set_xlabel('')
        ax.set_ylabel(
            'log(1 + fatalities)' if feature == 'fatality_count' else feature
        )
    fig.suptitle('Potential outliers for review (not automatically removed)')
    fig.tight_layout()
    fig.savefig('landslide_eda_outliers.png', dpi=240, bbox_inches='tight')
    plt.close(fig)

    print("✓ Saved EDA figures: landslide_eda_distributions.png, "
          "landslide_eda_correlations.png, landslide_eda_outliers.png")


def perform_temporal_analysis(df_clean, forecast_horizon=12, save_plot=True):
    """Project future monthly catalog counts using historical calendar-month means."""
    print("\n" + "=" * 80)
    print("4. MONTHLY LANDSLIDE TRENDS & SEASONAL FORECAST")
    print("=" * 80)

    if 'event_date_parsed' not in df_clean.columns:
        print("⚠ Event dates are unavailable; skipping temporal analysis.")
        return None

    event_dates = df_clean['event_date_parsed'].dropna()
    if len(event_dates) == 0:
        print("⚠ No valid event dates; skipping temporal analysis.")
        return None

    monthly_counts = (
        df_clean.dropna(subset=['event_date_parsed'])
        .set_index('event_date_parsed')
        .resample('MS')
        .size()
    )
    monthly_counts = monthly_counts.reindex(
        pd.date_range(monthly_counts.index.min(), monthly_counts.index.max(), freq='MS'),
        fill_value=0,
    )

    if len(monthly_counts) < 24:
        print("⚠ At least 24 monthly observations are needed for a one-year holdout.")
        return None

    train = monthly_counts.iloc[:-12]
    test = monthly_counts.iloc[-12:]
    training_seasonal_means = train.groupby(train.index.month).mean()
    validation_forecast = pd.Series(
        [training_seasonal_means.get(month, train.mean()) for month in test.index.month],
        index=test.index,
    )
    mae = float(np.mean(np.abs(test.to_numpy() - validation_forecast.to_numpy())))
    rmse = float(np.sqrt(np.mean((test.to_numpy() - validation_forecast.to_numpy()) ** 2)))
    residuals = test - validation_forecast
    mean_error = float(residuals.mean())
    print(f"Recorded-event coverage: {monthly_counts.index.min():%Y-%m} to {monthly_counts.index.max():%Y-%m}")
    print(f"Chronological holdout: {test.index.min():%Y-%m} to {test.index.max():%Y-%m}")
    print(
        f"Seasonal-month baseline | MAE: {mae:.2f} events/month | "
        f"RMSE: {rmse:.2f} | mean error (actual - forecast): "
        f"{mean_error:.2f}"
    )

    seasonal_means = monthly_counts.groupby(monthly_counts.index.month).mean()
    last_observed_month = monthly_counts.index.max()
    current_month = pd.Timestamp.now().to_period('M').to_timestamp()
    forecast_anchor = max(last_observed_month, current_month)
    forecast_dates = pd.date_range(
        forecast_anchor + pd.offsets.MonthBegin(1),
        periods=forecast_horizon,
        freq='MS',
    )
    forecast = pd.DataFrame({
        'month': forecast_dates,
        'forecast_recorded_events': [
            float(seasonal_means.get(month, monthly_counts.mean()))
            for month in forecast_dates.month
        ],
        'latest_observed_month': last_observed_month,
        'forecast_basis': 'historical_calendar_month_mean',
    })
    forecast.to_csv('landslide_monthly_forecast.csv', index=False)
    print(
        f"✓ Saved future forecast for {forecast_dates.min():%Y-%m} to "
        f"{forecast_dates.max():%Y-%m} to landslide_monthly_forecast.csv"
    )
    months_since_observation = (
        current_month.to_period('M') - last_observed_month.to_period('M')
    ).n
    if months_since_observation > 12:
        print(
            f"⚠ Latest catalog month is {last_observed_month:%Y-%m} "
            f"({months_since_observation} months before the current month). "
            "Future values are historical seasonal averages, not a reliable "
            "current landslide-hazard forecast."
        )

    if save_plot:
        plt.figure(figsize=(13, 6))
        plt.plot(monthly_counts.index, monthly_counts.values, color='#5470c6',
                 alpha=0.65, label='Recorded events per month')
        plt.plot(monthly_counts.index, monthly_counts.rolling(12, min_periods=1).mean(),
                 color='#2f855a', linewidth=2, label='Trailing 12-month average')
        plt.plot(test.index, validation_forecast.values, color='#ed8936',
                 linestyle='--', linewidth=2, label='Holdout seasonal baseline')
        plt.plot(forecast['month'], forecast['forecast_recorded_events'],
                 color='#c53030', marker='o', linestyle='--',
                 label=f'Future {forecast_horizon} months: historical seasonal baseline')
        plt.axvline(last_observed_month, color='gray', linestyle=':', linewidth=1,
                    label='Latest observed catalog month')
        plt.title('Historical Monthly Records and Future Seasonal-Baseline Projection')
        plt.xlabel('Month')
        plt.ylabel('Recorded events')
        plt.grid(True, alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig('landslide_monthly_forecast.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Saved temporal analysis plot to landslide_monthly_forecast.png")

        fig, axes = plt.subplots(2, 1, figsize=(11, 8))
        axes[0].axhline(0, color='black', linestyle='--', linewidth=1)
        axes[0].scatter(test.index, residuals, color='#805ad5', s=45)
        axes[0].set_title('Chronological Holdout Residuals by Month')
        axes[0].set_ylabel('Actual - forecast (events)')
        axes[0].grid(True, alpha=0.25)
        sns.histplot(
            residuals, bins=min(8, max(3, len(residuals))),
            kde=len(residuals) > 2, ax=axes[1], color='#805ad5',
        )
        axes[1].axvline(0, color='black', linestyle='--', linewidth=1)
        axes[1].set_title('Holdout Residual Distribution')
        axes[1].set_xlabel('Actual - forecast (events)')
        fig.tight_layout()
        fig.savefig(
            'landslide_forecast_residuals.png', dpi=240, bbox_inches='tight'
        )
        plt.close(fig)
        print("✓ Saved chronological holdout residuals to "
              "landslide_forecast_residuals.png")

    return {
        'monthly_counts': monthly_counts,
        'validation_mae': mae,
        'validation_rmse': rmse,
        'validation_mean_error': mean_error,
        'validation_residuals': residuals,
        'forecast': forecast,
    }


def perform_seasonal_country_clustering(df_clean, min_events=12, save_plot=True):
    """Cluster countries by their normalized seasonal distribution of recorded events."""
    print("\n" + "=" * 80)
    print("4. SEASONAL CLUSTERING OF SOURCE COUNTRIES")
    print("=" * 80)

    required = {'country_name', 'season'}
    if not required.issubset(df_clean.columns):
        print("⚠ Country or season fields are unavailable; skipping seasonal clustering.")
        return None

    seasons = ['winter', 'spring', 'monsoon', 'post_monsoon']
    valid = df_clean.loc[
        df_clean['season'].isin(seasons) & df_clean['country_name'].notna()
    ].copy()
    valid['country_name'] = valid['country_name'].astype(str).str.strip()
    valid = valid[valid['country_name'].ne('')]
    counts = valid.groupby('country_name').size()
    eligible_countries = counts[counts >= min_events].index
    valid = valid[valid['country_name'].isin(eligible_countries)]

    if valid['country_name'].nunique() < 3:
        print(f"⚠ Fewer than three countries have at least {min_events} dated events; skipping clustering.")
        return None

    seasonal_counts = (
        valid.groupby(['country_name', 'season'])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=seasons, fill_value=0)
    )
    seasonal_profiles = seasonal_counts.div(seasonal_counts.sum(axis=1), axis=0)
    unique_profiles = seasonal_profiles.drop_duplicates().shape[0]
    max_k = min(5, len(seasonal_profiles) - 1, unique_profiles)
    if max_k < 2:
        print("⚠ Country seasonal profiles do not contain enough distinct patterns to cluster.")
        return None

    silhouette_scores = {}
    for k in range(2, max_k + 1):
        labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(seasonal_profiles)
        silhouette_scores[k] = silhouette_score(seasonal_profiles, labels)
    optimal_k = max(silhouette_scores, key=silhouette_scores.get)
    labels = KMeans(n_clusters=optimal_k, random_state=42, n_init=10).fit_predict(seasonal_profiles)

    result = seasonal_profiles.mul(100).round(2)
    result.insert(0, 'event_count', seasonal_counts.sum(axis=1))
    result['seasonal_cluster'] = labels
    result.index.name = 'country_name'
    result = result.sort_values(['seasonal_cluster', 'country_name'])
    result.to_csv('country_seasonal_clusters.csv')

    print(f"Eligible countries: {len(result)} (minimum {min_events} dated events each)")
    print(f"Selected k={optimal_k} (silhouette score {silhouette_scores[optimal_k]:.3f})")
    print(result.to_string())
    print("✓ Saved seasonal country profiles to country_seasonal_clusters.csv")

    if save_plot:
        profile_columns = seasons
        plot_data = result[profile_columns]
        plt.figure(figsize=(10, max(4, 0.6 * len(plot_data))))
        sns.heatmap(
            plot_data,
            annot=True,
            fmt='.1f',
            cmap='YlOrRd',
            vmin=0,
            vmax=100,
            cbar_kws={'label': 'Share of country events (%)'},
        )
        plt.title(f'Seasonal Distribution of Landslide Records by Country (k={optimal_k})')
        plt.xlabel('Season')
        plt.ylabel('Country')
        plt.tight_layout()
        plt.savefig('landslide_seasonal_country_clusters.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Saved seasonal clustering plot to landslide_seasonal_country_clusters.png")

    return result


def perform_spatial_clustering(
    X_cluster,
    df_clean,
    save_plot=True,
    n_clusters=SPATIAL_CLUSTER_COUNT,
):
    """
    Perform unsupervised spatial clustering for hotspot identification.
    
    Args:
        X_cluster (pd.DataFrame): Latitude/longitude coordinates
        df_clean (pd.DataFrame): Cleaned dataframe
        save_plot (bool): Whether to save the plot
    
    Returns:
        tuple: (kmeans_model, cluster_labels, cluster_count, silhouette_scores)
    """
    print("\n" + "=" * 80)
    print("5. UNSUPERVISED SPATIAL CLUSTERING (HOTSPOT IDENTIFICATION)")
    print("=" * 80)
    
    if len(X_cluster) < 2:
        print("⚠ Insufficient data for clustering")
        return None, np.array([]), 2, []

    unique_locations = X_cluster.drop_duplicates().shape[0]
    cluster_count = min(n_clusters, unique_locations)
    if cluster_count < 2:
        print("⚠ Insufficient unique locations for clustering")
        return None, np.array([]), cluster_count, []

    print(f"Clustering South Asian locations with K-means (k={cluster_count})...")
    kmeans_final = KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
    cluster_labels = kmeans_final.fit_predict(X_cluster)

    silhouette_scores = [silhouette_score(X_cluster, cluster_labels)]
    print(f"  Silhouette Score (k={cluster_count}): {silhouette_scores[0]:.4f}")

    print("\nPerforming Hierarchical Clustering (Agglomerative) for comparison...")
    hier = AgglomerativeClustering(n_clusters=cluster_count)
    hier_labels = hier.fit_predict(X_cluster)
    hier_sil = silhouette_score(X_cluster, hier_labels)
    print(f"  Hierarchical Clustering Silhouette Score (k={cluster_count}): {hier_sil:.4f}")
    
    # Add labels to dataframe
    df_clean['cluster_kmeans'] = cluster_labels
    df_clean['cluster_hierarchical'] = hier_labels
    
    # Use discrete colors and ticks because cluster IDs are categories, not values.
    if save_plot:
        print("\nGenerating spatial cluster visualization...")
        fig, ax = plt.subplots(figsize=(10, 7))
        colors = plt.get_cmap('tab10').colors[:cluster_count]
        cluster_cmap = ListedColormap(colors)
        cluster_norm = BoundaryNorm(
            np.arange(-0.5, cluster_count + 0.5, 1),
            cluster_cmap.N,
        )
        points = ax.scatter(
            X_cluster['longitude'],
            X_cluster['latitude'],
            c=cluster_labels,
            cmap=cluster_cmap,
            norm=cluster_norm,
            s=34,
            alpha=0.8,
            edgecolors='black',
            linewidths=0.25,
        )
        colorbar = fig.colorbar(
            points,
            ax=ax,
            ticks=np.arange(cluster_count),
            boundaries=np.arange(-0.5, cluster_count + 0.5, 1),
            spacing='uniform',
        )
        colorbar.set_ticklabels(
            [f'Cluster {cluster_id + 1}' for cluster_id in range(cluster_count)]
        )
        colorbar.set_label('Cluster')
        min_lon, max_lon, min_lat, max_lat = SOUTH_ASIA_MAP_EXTENT
        ax.set_xlim(min_lon, max_lon)
        ax.set_ylim(min_lat, max_lat)
        ax.set_aspect(1 / np.cos(np.deg2rad(20)))
        annotation_style = {
            'fontsize': 9,
            'style': 'italic',
            'bbox': {
                'boxstyle': 'round,pad=0.25',
                'facecolor': 'white',
                'alpha': 0.8,
            },
        }
        ax.text(72.5, 15, 'Western Ghats', **annotation_style)
        ax.text(82, 30, 'Himalayas', **annotation_style)
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')
        ax.set_title(
            f'Spatial Clustering of Landslide Hotspots (K-means, k={cluster_count})\n'
            'South Asia',
            fontsize=14,
            fontweight='bold',
        )
        ax.grid(True, alpha=0.3)

        fig.tight_layout()
        plot_path = 'landslide_spatial_clusters.png'
        fig.savefig(plot_path, dpi=240, bbox_inches='tight')
        print(f"✓ Saved cluster plot to: {plot_path}")
        plt.close(fig)
    
    # Cluster statistics & profile export
    print("\nCluster Statistics (K-means):")
    cluster_profile_rows = []
    for i in range(cluster_count):
        cluster_mask = cluster_labels == i
        cluster_df = df_clean.loc[cluster_mask]
        n_points = int(cluster_mask.sum())
        mean_lat = float(X_cluster.loc[cluster_mask, 'latitude'].mean())
        mean_lon = float(X_cluster.loc[cluster_mask, 'longitude'].mean())
        known_mask = cluster_df['fatal_class'].notna()
        known_count = int(known_mask.sum())
        fatal_events = int(cluster_df.loc[known_mask, 'fatal_class'].sum())
        fatality_rate = (fatal_events / known_count) if known_count > 0 else np.nan
        fatalities = float(cluster_df['fatality_count'].sum())

        if 'country_name' in cluster_df.columns:
            country_counts = cluster_df['country_name'].value_counts()
            countries_summary = "; ".join(
                f"{country} ({int(cnt)})" for country, cnt in country_counts.items()
            )
            top_country = str(country_counts.index[0]) if not country_counts.empty else "N/A"
        else:
            countries_summary = "N/A"
            top_country = "N/A"

        cluster_profile_rows.append({
            'Cluster': f'Cluster {i + 1}',
            'Event Count': n_points,
            'Share (%)': 100.0 * n_points / len(df_clean),
            'Centroid Latitude': mean_lat,
            'Centroid Longitude': mean_lon,
            'Known-Label Count': known_count,
            'Fatal Events': fatal_events,
            'Fatal Rate (Known %)': 100.0 * fatality_rate if pd.notna(fatality_rate) else np.nan,
            'Reported Fatalities': int(fatalities),
            'Dominant Country': top_country,
            'Country Breakdown': countries_summary,
        })
        print(
            f"  Cluster {i + 1}: {n_points} events ({100.0 * n_points / len(df_clean):.1f}%) | "
            f"Center: ({mean_lat:.2f}, {mean_lon:.2f}) | "
            f"Known fatal: {fatal_events}/{known_count} ({100.0 * fatality_rate:.1f}%) | "
            f"Total fatalities: {int(fatalities)} | Countries: {countries_summary}"
        )

    cluster_profiles_df = pd.DataFrame(cluster_profile_rows)
    cluster_profiles_df.to_csv('spatial_cluster_profiles.csv', index=False)
    print("✓ Saved cluster profile summary to: spatial_cluster_profiles.csv")
    
    return kmeans_final, cluster_labels, cluster_count, silhouette_scores


def bootstrap_metric_ci(y_true, y_pred, y_pred_proba=None, n_bootstrap=1000, random_state=42):
    """Compute percentile 95% bootstrap confidence intervals for fatal F1 and ROC-AUC."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    proba_arr = np.asarray(y_pred_proba) if y_pred_proba is not None else None
    n = len(y_true_arr)
    rng = np.random.RandomState(random_state)

    f1_samples = []
    auc_samples = []
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        yt = y_true_arr[idx]
        yp = y_pred_arr[idx]
        if len(np.unique(yt)) < 2:
            continue
        f1_samples.append(f1_score(yt, yp, average='binary', zero_division=0))
        if proba_arr is not None:
            auc_samples.append(roc_auc_score(yt, proba_arr[idx]))

    f1_low, f1_high = (
        (float(np.percentile(f1_samples, 2.5)), float(np.percentile(f1_samples, 97.5)))
        if f1_samples
        else (np.nan, np.nan)
    )
    auc_low, auc_high = (
        (float(np.percentile(auc_samples, 2.5)), float(np.percentile(auc_samples, 97.5)))
        if auc_samples
        else (np.nan, np.nan)
    )
    return f1_low, f1_high, auc_low, auc_high


def build_search_spaces(y_train, random_state=42, cv_folds=5, include_baselines=True):
    """Return consistent model pipelines and hyperparameter grids."""
    class_counts = pd.Series(y_train).value_counts()
    n_splits = min(cv_folds, int(class_counts.min()))
    if cv_folds < 2 or n_splits < 2:
        raise ValueError(
            "At least two training examples from each class and cv_folds >= 2 "
            "are required for stratified cross-validation."
        )
    max_cv_train_size = len(y_train) - int(np.ceil(len(y_train) / n_splits))
    neighbor_counts = [
        count for count in (3, 5, 7, 11) if count <= max_cv_train_size
    ] or [1]

    spaces = {}
    if include_baselines:
        spaces['Most-Frequent Baseline'] = (
            DummyClassifier(strategy='most_frequent'),
            {},
        )
        spaces['Stratified Prior Baseline'] = (
            DummyClassifier(strategy='stratified', random_state=random_state),
            {},
        )

    spaces.update({
        'Logistic Regression': (
            LogisticRegression(
                class_weight='balanced',
                max_iter=2000,
                random_state=random_state,
                solver='lbfgs',
            ),
            {'classifier__C': [0.01, 0.1, 1.0, 10.0]},
        ),
        'Decision Tree': (
            DecisionTreeClassifier(
                class_weight='balanced', random_state=random_state
            ),
            {
                'classifier__max_depth': [None, 5, 10, 20],
                'classifier__min_samples_leaf': [1, 2, 5],
            },
        ),
        'k-NN': (
            KNeighborsClassifier(),
            {
                'classifier__n_neighbors': neighbor_counts,
                'classifier__weights': ['uniform', 'distance'],
            },
        ),
        'Gaussian Naive Bayes': (
            GaussianNB(),
            {
                'classifier__var_smoothing': [1e-11, 1e-9, 1e-7, 1e-5],
            },
        ),
    })
    return spaces, n_splits


def summarize_predictions(y_true, y_pred, y_pred_proba=None, n_bootstrap=1000, random_state=42):
    """Compute held-out binary classification metrics and 95% bootstrap CIs."""
    accuracy = float(accuracy_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, average='binary', zero_division=0))
    recall = float(recall_score(y_true, y_pred, average='binary', zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average='binary', zero_division=0))
    roc_auc = (
        float(roc_auc_score(y_true, y_pred_proba))
        if y_pred_proba is not None and len(np.unique(y_true)) > 1
        else np.nan
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    f1_low, f1_high, auc_low, auc_high = bootstrap_metric_ci(
        y_true, y_pred, y_pred_proba, n_bootstrap=n_bootstrap, random_state=random_state
    )
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc,
        'f1_ci_low': f1_low,
        'f1_ci_high': f1_high,
        'auc_ci_low': auc_low,
        'auc_ci_high': auc_high,
        'confusion_matrix': cm,
        'fp': int(cm[0, 1]),
        'fn': int(cm[1, 0]),
    }


def train_classification_models(
    X, y, preprocessor, test_size=0.2, random_state=42, cv_folds=5,
    split_data=None, include_baselines=True, verbose=True,
):
    """
    Tune classifiers with stratified cross-validation and evaluate on a held-out test set.
    """
    if verbose:
        print("\n" + "=" * 80)
        print("6. SUPERVISED CLASSIFICATION (FATAL VS. NON-FATAL)")
        print("=" * 80)
        print(
            f"Splitting data into train/test sets "
            f"({int((1-test_size)*100)}/{int(test_size*100)})..."
        )
    if split_data is None:
        split_data = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
    X_train, X_test, y_train, y_test = split_data

    search_spaces, n_splits = build_search_spaces(
        y_train,
        random_state=random_state,
        cv_folds=cv_folds,
        include_baselines=include_baselines,
    )
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    if verbose:
        print(f"  - Training set: {len(X_train)} samples")
        print(f"  - Test set: {len(X_test)} samples")
        print(f"  - Class distribution in train: {y_train.value_counts().to_dict()}")
        print(f"  - Hyperparameter search: {n_splits}-fold stratified CV (F1 scoring)")

    results = {}
    if verbose:
        print("\nTuning classifiers...")
    for name, (classifier, param_grid) in search_spaces.items():
        if verbose:
            print(f"  - Searching {name}...")
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', classifier),
        ])
        search = GridSearchCV(
            pipeline,
            param_grid=param_grid,
            scoring='f1',
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        best_pipeline = search.best_estimator_
        cv_f1_mean = float(search.best_score_)
        cv_f1_std = float(search.cv_results_['std_test_score'][search.best_index_])

        y_pred = best_pipeline.predict(X_test)
        y_pred_proba = (
            best_pipeline.predict_proba(X_test)[:, 1]
            if hasattr(best_pipeline, 'predict_proba')
            else None
        )
        summary = summarize_predictions(
            y_test, y_pred, y_pred_proba, n_bootstrap=1000, random_state=random_state
        )

        results[name] = {
            'pipeline': best_pipeline,
            'best_params': search.best_params_,
            'cv_f1': cv_f1_mean,
            'cv_f1_std': cv_f1_std,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            **summary,
        }

        if verbose:
            print(
                f"    ✓ CV F1={cv_f1_mean:.4f} ± {cv_f1_std:.4f}; "
                f"test F1={summary['f1']:.4f} [{summary['f1_ci_low']:.3f}, {summary['f1_ci_high']:.3f}], "
                f"Recall={summary['recall']:.4f}, Precision={summary['precision']:.4f}, "
                f"ROC-AUC={summary['roc_auc']:.4f} [{summary['auc_ci_low']:.3f}, {summary['auc_ci_high']:.3f}]"
            )
            print(f"      Best parameters: {search.best_params_}")

    return results, X_test, y_test


def plot_roc_curves(results, y_test, save_plot=True):
    """
    Plot ROC curves for all models.
    
    Args:
        results (dict): Classification results
        y_test (pd.Series): True labels
        save_plot (bool): Whether to save plot
    """
    print("\nGenerating ROC curves...")
    plt.figure(figsize=(10, 8))
    
    for name, res in results.items():
        if res['y_pred_proba'] is not None:
            fpr, tpr, _ = roc_curve(y_test, res['y_pred_proba'])
            plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC = {res["roc_auc"]:.3f})')
    
    plt.plot([0, 1], [0, 1], 'k--', lw=1, label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate (Recall)', fontsize=12)
    plt.title('ROC Curves for Fatal Landslide Classification', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    
    if save_plot:
        plot_path = 'roc_curves.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved ROC curves to: {plot_path}")
    plt.close()


def evaluate_and_report(results, y_test, X_test, df_clean=None):
    """
    Print comprehensive evaluation metrics and summary table.
    """
    print("\n" + "=" * 80)
    print("7. EVALUATION & REPORTING")
    print("=" * 80)
    
    print("\n⚠ IMPORTANT: Since missing a fatal landslide is dangerous,")
    print("   we emphasize Recall (Sensitivity) for the fatal class (minority).")
    print(
        f"   Final metrics below use an untouched held-out test set "
        f"({len(X_test)} events); model selection used training-only CV."
    )
    print()
    
    for name, res in results.items():
        print(f"\n--- {name} ---")
        print(classification_report(y_test, res['y_pred'], 
                                   target_names=['Non-Fatal (0)', 'Fatal (1)'],
                                   zero_division=0))
        print(f"Confusion Matrix:\n{res['confusion_matrix']}")
        print(f"Best cross-validation F1: {res['cv_f1']:.4f} ± {res['cv_f1_std']:.4f}")
        print(f"Best hyperparameters: {res['best_params']}")
        print(
            f"Held-out F1: {res['f1']:.4f} (95% CI [{res['f1_ci_low']:.4f}, {res['f1_ci_high']:.4f}]) | "
            f"ROC-AUC: {res['roc_auc']:.4f} (95% CI [{res['auc_ci_low']:.4f}, {res['auc_ci_high']:.4f}])"
        )
    
    print("\n" + "=" * 80)
    print("SUMMARY TABLE - Model Comparison (Copy to Research Paper)")
    print("=" * 80)
    
    comparison_data = []
    error_rows = []
    has_country = df_clean is not None and 'country_name' in df_clean.columns
    for name, res in results.items():
        false_positives = res['fp']
        false_negatives = res['fn']
        comparison_data.append({
            'Model': name,
            'Accuracy': res['accuracy'],
            'Precision (Fatal)': res['precision'],
            'Recall (Fatal)': res['recall'],
            'F1-Score (Fatal)': res['f1'],
            'F1 CI Lower': res['f1_ci_low'],
            'F1 CI Upper': res['f1_ci_high'],
            'ROC-AUC': res['roc_auc'],
            'ROC-AUC CI Lower': res['auc_ci_low'],
            'ROC-AUC CI Upper': res['auc_ci_high'],
            'Best CV F1 Mean': res['cv_f1'],
            'Best CV F1 SD': res['cv_f1_std'],
            'Best Parameters': str(res['best_params']),
            'False Positives': false_positives,
            'False Negatives': false_negatives,
        })
        print(
            f"{name} error counts: {false_negatives} false negatives "
            f"(missed fatal events), {false_positives} false positives."
        )
        for position, prediction in enumerate(res['y_pred']):
            actual = int(y_test.iloc[position])
            predicted = int(prediction)
            if actual == predicted:
                continue
            idx = X_test.index[position]
            row = {
                'model': name,
                'test_index': idx,
                'country_name': str(df_clean.loc[idx, 'country_name']) if has_country else 'N/A',
                'actual_label': actual,
                'predicted_label': predicted,
                'error_type': (
                    'false_negative' if actual == 1 else 'false_positive'
                ),
                'predicted_fatal_probability': (
                    res['y_pred_proba'][position]
                    if res['y_pred_proba'] is not None
                    else np.nan
                ),
            }
            row.update(X_test.iloc[position].to_dict())
            error_rows.append(row)

    comparison_df = pd.DataFrame(comparison_data)
    comparison_df.to_csv('classification_metrics.csv', index=False)
    error_columns = [
        'model', 'test_index', 'country_name', 'actual_label', 'predicted_label',
        'error_type', 'predicted_fatal_probability', *X_test.columns,
    ]
    pd.DataFrame(error_rows, columns=error_columns).to_csv(
        'classification_error_analysis.csv', index=False
    )
    print("✓ Saved individual held-out misclassifications to "
          "classification_error_analysis.csv")

    column_count = 3
    row_count = int(np.ceil(len(results) / column_count))
    fig, axes = plt.subplots(
        row_count, column_count, figsize=(5 * column_count, 4 * row_count)
    )
    axes = np.asarray(axes).reshape(-1)
    for ax, (name, res) in zip(axes, results.items()):
        sns.heatmap(
            res['confusion_matrix'],
            annot=True,
            fmt='d',
            cmap='Blues',
            cbar=False,
            xticklabels=['Non-fatal', 'Fatal'],
            yticklabels=['Non-fatal', 'Fatal'],
            ax=ax,
        )
        ax.set_title(name)
        ax.set_xlabel('Predicted label')
        ax.set_ylabel('Actual label')
    for ax in axes[len(results):]:
        ax.remove()
    fig.suptitle('Held-out Test Confusion Matrices', fontsize=15)
    fig.tight_layout()
    fig.savefig(
        'classification_confusion_matrices.png', dpi=240, bbox_inches='tight'
    )
    plt.close(fig)

    formatters = {
        column: '{:.4f}'.format
        for column in comparison_df.select_dtypes(include='number').columns
        if column not in {'False Positives', 'False Negatives'}
    }
    formatters.update({
        'False Positives': '{:.0f}'.format,
        'False Negatives': '{:.0f}'.format,
    })
    print(comparison_df.to_string(index=False, formatters=formatters))
    print("✓ Saved classifier metrics to classification_metrics.csv")

    if has_country:
        run_per_country_analysis(results, y_test, df_clean.loc[X_test.index, 'country_name'])

    best_recall_idx = np.argmax([r['recall'] for r in results.values()])
    best_recall_name = list(results.keys())[best_recall_idx]
    best_recall_val = list(results.values())[best_recall_idx]['recall']
    
    best_f1_idx = np.argmax([r['f1'] for r in results.values()])
    best_f1_name = list(results.keys())[best_f1_idx]
    best_f1_val = list(results.values())[best_f1_idx]['f1']
    
    print("\n" + "=" * 80)
    print("KEY FINDINGS")
    print("=" * 80)
    print(f"• Best model by Recall (critical for safety): {best_recall_name} (Recall={best_recall_val:.4f})")
    print(f"• Best model by F1-Score: {best_f1_name} (F1={best_f1_val:.4f})")
    print(f"• Project Alignment: SDG 11 (Target 11.5), SDG 15 (Life on Land)")
    print("=" * 80)


def run_per_country_analysis(results, y_test, test_countries):
    """Compute held-out classification metrics stratified by country."""
    print("\n" + "=" * 80)
    print("7b. PER-COUNTRY HELD-OUT SUBGROUP PERFORMANCE")
    print("=" * 80)
    rows = []
    country_order = (
        test_countries.value_counts().index.tolist()
    )
    for country in country_order:
        mask = (test_countries == country).to_numpy()
        y_sub = y_test.iloc[mask]
        n_events = int(mask.sum())
        n_fatal = int(y_sub.sum())
        fatal_share = 100.0 * n_fatal / n_events if n_events > 0 else np.nan
        for model_name, res in results.items():
            yp = res['y_pred'][mask]
            yprob = res['y_pred_proba'][mask] if res['y_pred_proba'] is not None else None
            cm = confusion_matrix(y_sub, yp, labels=[0, 1])
            rows.append({
                'Country': country,
                'Test Events': n_events,
                'Fatal Events': n_fatal,
                'Fatal Share (%)': fatal_share,
                'Model': model_name,
                'Accuracy': float(accuracy_score(y_sub, yp)),
                'Precision (Fatal)': float(precision_score(y_sub, yp, zero_division=0)),
                'Recall (Fatal)': float(recall_score(y_sub, yp, zero_division=0)),
                'F1-Score (Fatal)': float(f1_score(y_sub, yp, zero_division=0)),
                'ROC-AUC': (
                    float(roc_auc_score(y_sub, yprob))
                    if yprob is not None and len(np.unique(y_sub)) > 1
                    else np.nan
                ),
                'False Positives': int(cm[0, 1]),
                'False Negatives': int(cm[1, 0]),
            })
    per_country_df = pd.DataFrame(rows)
    per_country_df.to_csv('per_country_performance.csv', index=False)
    print(
        per_country_df[per_country_df['Model'].isin([
            'Most-Frequent Baseline', 'Logistic Regression', 'Decision Tree', 'k-NN'
        ])].to_string(index=False, float_format='{:.4f}'.format)
    )
    print("✓ Saved per-country subgroup metrics to per_country_performance.csv")
    return per_country_df


def _run_grouped_cv_protocol(X, y, groups, protocol_label, random_state=42, cv_folds=5):
    """Evaluate models via outer grouped CV with inner training-only stratified CV tuning."""
    unique_groups = pd.Series(groups).nunique()
    n_outer = min(cv_folds, unique_groups)
    outer_cv = StratifiedGroupKFold(n_splits=n_outer)
    search_spaces, _ = build_search_spaces(y, random_state=random_state, cv_folds=cv_folds)
    preprocessor = build_preprocessor(list(X.columns))

    oof_preds = {name: np.zeros(len(y), dtype=int) for name in search_spaces}
    oof_probas = {name: np.full(len(y), np.nan, dtype=float) for name in search_spaces}
    fold_f1s = {name: [] for name in search_spaces}

    for train_idx, test_idx in outer_cv.split(X, y, groups=groups):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
        fold_spaces, n_inner = build_search_spaces(
            y_tr, random_state=random_state, cv_folds=cv_folds
        )
        inner_cv = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=random_state)
        for name, (clf, grid) in fold_spaces.items():
            pipe = Pipeline([('preprocessor', preprocessor), ('classifier', clf)])
            search = GridSearchCV(pipe, param_grid=grid, scoring='f1', cv=inner_cv, n_jobs=-1, refit=True)
            search.fit(X_tr, y_tr)
            preds = search.best_estimator_.predict(X_te)
            oof_preds[name][test_idx] = preds
            if hasattr(search.best_estimator_, 'predict_proba'):
                oof_probas[name][test_idx] = search.best_estimator_.predict_proba(X_te)[:, 1]
            fold_f1s[name].append(float(f1_score(y_te, preds, zero_division=0)))

    rows = []
    for name in search_spaces:
        proba = None if np.all(np.isnan(oof_probas[name])) else oof_probas[name]
        summary = summarize_predictions(y, oof_preds[name], proba, n_bootstrap=1000, random_state=random_state)
        rows.append({
            'Protocol': protocol_label,
            'Model': name,
            'Train Events': int(len(y) * (n_outer - 1) / n_outer),
            'Test Events': int(len(y)),
            'Accuracy': summary['accuracy'],
            'Precision (Fatal)': summary['precision'],
            'Recall (Fatal)': summary['recall'],
            'F1-Score (Fatal)': summary['f1'],
            'F1 CI Lower': summary['f1_ci_low'],
            'F1 CI Upper': summary['f1_ci_high'],
            'ROC-AUC': summary['roc_auc'],
            'ROC-AUC CI Lower': summary['auc_ci_low'],
            'ROC-AUC CI Upper': summary['auc_ci_high'],
            'CV/Fold F1 Mean': float(np.mean(fold_f1s[name])),
            'CV/Fold F1 SD': float(np.std(fold_f1s[name], ddof=0)),
            'False Positives': summary['fp'],
            'False Negatives': summary['fn'],
        })
    return rows


def run_validation_protocols(df_clean, X_class, y_class, random_state=42, cv_folds=5, primary_results=None, n_train_primary=1200, n_test_primary=300):
    """Compare Random Stratified, Temporal, Country-Grouped, and Cluster-Grouped validation."""
    print("\n" + "=" * 80)
    print("8. SPATIO-TEMPORAL VALIDATION PROTOCOLS")
    print("=" * 80)
    rows = []

    if primary_results is not None:
        for name, res in primary_results.items():
            rows.append({
                'Protocol': 'Random Stratified 80/20',
                'Model': name,
                'Train Events': n_train_primary,
                'Test Events': n_test_primary,
                'Accuracy': res['accuracy'],
                'Precision (Fatal)': res['precision'],
                'Recall (Fatal)': res['recall'],
                'F1-Score (Fatal)': res['f1'],
                'F1 CI Lower': res['f1_ci_low'],
                'F1 CI Upper': res['f1_ci_high'],
                'ROC-AUC': res['roc_auc'],
                'ROC-AUC CI Lower': res['auc_ci_low'],
                'ROC-AUC CI Upper': res['auc_ci_high'],
                'CV/Fold F1 Mean': res['cv_f1'],
                'CV/Fold F1 SD': res['cv_f1_std'],
                'False Positives': res['fp'],
                'False Negatives': res['fn'],
            })

    labeled_df = df_clean.loc[X_class.index]
    # Time-ordered split: Train <= 2014, Test >= 2015
    if 'year' in labeled_df.columns and (labeled_df['year'] >= 2015).any() and (labeled_df['year'] <= 2014).any():
        train_mask = labeled_df['year'] <= 2014
        test_mask = labeled_df['year'] >= 2015
        temp_split = (
            X_class.loc[train_mask],
            X_class.loc[test_mask],
            y_class.loc[train_mask],
            y_class.loc[test_mask],
        )
        print(f"Running Temporal Split (Train <= 2014: n={train_mask.sum()}, Test 2015-2016: n={test_mask.sum()})...")
        temp_results, _, _ = train_classification_models(
            X_class, y_class, build_preprocessor(list(X_class.columns)),
            random_state=random_state, cv_folds=cv_folds, split_data=temp_split, verbose=False,
        )
        for name, res in temp_results.items():
            rows.append({
                'Protocol': 'Temporal Split (<=2014 / >=2015)',
                'Model': name,
                'Train Events': int(train_mask.sum()),
                'Test Events': int(test_mask.sum()),
                'Accuracy': res['accuracy'],
                'Precision (Fatal)': res['precision'],
                'Recall (Fatal)': res['recall'],
                'F1-Score (Fatal)': res['f1'],
                'F1 CI Lower': res['f1_ci_low'],
                'F1 CI Upper': res['f1_ci_high'],
                'ROC-AUC': res['roc_auc'],
                'ROC-AUC CI Lower': res['auc_ci_low'],
                'ROC-AUC CI Upper': res['auc_ci_high'],
                'CV/Fold F1 Mean': res['cv_f1'],
                'CV/Fold F1 SD': res['cv_f1_std'],
                'False Positives': res['fp'],
                'False Negatives': res['fn'],
            })

    # Country-grouped 5-fold CV
    if 'country_name' in labeled_df.columns and labeled_df['country_name'].nunique() >= 3:
        print("Running Country-Grouped StratifiedGroupKFold CV...")
        rows.extend(
            _run_grouped_cv_protocol(
                X_class, y_class, labeled_df['country_name'],
                'Country-Grouped 5-Fold CV', random_state=random_state, cv_folds=5,
            )
        )

    # Spatial-cluster-grouped 3-fold CV
    if 'cluster_kmeans' in labeled_df.columns and labeled_df['cluster_kmeans'].nunique() >= 2:
        n_clusters = int(labeled_df['cluster_kmeans'].nunique())
        print(f"Running Spatial-Cluster-Grouped {n_clusters}-Fold CV...")
        rows.extend(
            _run_grouped_cv_protocol(
                X_class, y_class, labeled_df['cluster_kmeans'],
                f'Spatial-Cluster {n_clusters}-Fold CV', random_state=random_state, cv_folds=n_clusters,
            )
        )

    protocols_df = pd.DataFrame(rows)
    protocols_df.to_csv('validation_protocols.csv', index=False)
    print(protocols_df[['Protocol', 'Model', 'Accuracy', 'Recall (Fatal)', 'F1-Score (Fatal)', 'ROC-AUC']].to_string(
        index=False, float_format='{:.4f}'.format
    ))
    print("✓ Saved spatio-temporal validation comparison to validation_protocols.csv")
    return protocols_df


def run_feature_ablation(X_class, y_class, split_data, random_state=42, cv_folds=5):
    """Compare classifier performance across Spatial-only, Temporal+Trigger, and Full features."""
    print("\n" + "=" * 80)
    print("9. FEATURE ABLATION STUDY (PRIMARY STRATIFIED SPLIT)")
    print("=" * 80)
    X_train, X_test, y_train, y_test = split_data
    subsets = {
        'Spatial Only (lat, lon)': ['latitude', 'longitude'],
        'Temporal + Trigger (month, season, trigger)': ['month', 'season', 'landslide_trigger'],
        'Full Features (all 5 inputs)': ['latitude', 'longitude', 'month', 'season', 'landslide_trigger'],
    }
    ablation_rows = []
    for subset_name, cols in subsets.items():
        cols_present = [c for c in cols if c in X_class.columns]
        sub_split = (X_train[cols_present], X_test[cols_present], y_train, y_test)
        preproc = build_preprocessor(cols_present)
        res_dict, _, _ = train_classification_models(
            X_class[cols_present], y_class, preproc,
            random_state=random_state, cv_folds=cv_folds,
            split_data=sub_split, include_baselines=False, verbose=False,
        )
        for model_name, res in res_dict.items():
            ablation_rows.append({
                'Feature Set': subset_name,
                'Model': model_name,
                'CV F1 Mean': res['cv_f1'],
                'CV F1 SD': res['cv_f1_std'],
                'Test Accuracy': res['accuracy'],
                'Test Recall (Fatal)': res['recall'],
                'Test F1 (Fatal)': res['f1'],
                'Test ROC-AUC': res['roc_auc'],
            })
    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv('feature_ablation.csv', index=False)
    print(ablation_df.to_string(index=False, float_format='{:.4f}'.format))
    print("✓ Saved feature ablation table to feature_ablation.csv")
    return ablation_df


def main():
    """Main execution function for the complete pipeline."""
    start_time = datetime.now()
    
    print("=" * 80)
    print("LANDSLIDE-EVENT ANALYSIS, SPATIAL CLUSTERING & FATALITY CLASSIFICATION")
    print("South Asia - illustrative fatality classification and coordinate clustering")
    print(f"Execution started: {start_time}")
    print("=" * 80)
    
    install_instructions()
    
    try:
        df_raw = load_landslide_data()
        df_sa = filter_south_asia(df_raw)
        df_clean, X_cluster, X_class, y_class, preprocessor = clean_and_preprocess(df_sa)
        
        if len(df_clean) == 0:
            print("\n✗ No data available after preprocessing. Exiting.")
            sys.exit(1)
        
        split_data = train_test_split(
            X_class, y_class, test_size=0.2, random_state=42, stratify=y_class
        )
        training_indices = split_data[0].index
        unlabeled_indices = df_clean.index[df_clean['fatal_class'].isna()]
        eda_indices = training_indices.union(unlabeled_indices)
        perform_exploratory_data_analysis(df_clean.loc[eda_indices])

        perform_temporal_analysis(df_clean)
        perform_seasonal_country_clustering(df_clean)
        perform_spatial_clustering(X_cluster, df_clean)
        
        results, X_test, y_test = train_classification_models(
            X_class, y_class, preprocessor, split_data=split_data
        )
        plot_roc_curves(results, y_test)
        evaluate_and_report(results, y_test, X_test, df_clean=df_clean)

        run_validation_protocols(
            df_clean, X_class, y_class, random_state=42, cv_folds=5,
            primary_results=results, n_train_primary=len(split_data[0]), n_test_primary=len(split_data[1]),
        )
        run_feature_ablation(X_class, y_class, split_data=split_data, random_state=42, cv_folds=5)
        
        output_path = 'processed_landslide_data.csv'
        df_clean.to_csv(output_path, index=False)
        print(f"\n✓ Saved processed data to: {output_path}")
        
        end_time = datetime.now()
        duration = end_time - start_time
        print(f"\n✓ Analysis completed successfully in {duration}")
        print("=" * 80)
        print("Generated files:")
        print("  - landslide_monthly_forecast.png (Monthly counts and seasonal baseline)")
        print("  - landslide_forecast_residuals.png (Chronological holdout residuals)")
        print("  - landslide_monthly_forecast.csv (12-month exploratory forecast)")
        print("  - landslide_seasonal_country_clusters.png (Country seasonal profiles)")
        print("  - country_seasonal_clusters.csv (Country seasonal cluster assignments)")
        print("  - spatial_cluster_profiles.csv (Cluster counts, countries, and fatality rates)")
        print("  - classification_metrics.csv (Fatality classifier comparison with CV mean±sd & 95% CIs)")
        print("  - classification_error_analysis.csv (Held-out classifier errors)")
        print("  - per_country_performance.csv (Held-out classifier metrics by country)")
        print("  - validation_protocols.csv (Random, temporal, country-grouped, and spatial-cluster validation)")
        print("  - feature_ablation.csv (Spatial vs. temporal+trigger vs. full feature ablation)")
        print("  - classification_confusion_matrices.png (Held-out error counts)")
        print("  - landslide_eda_distributions.png (Feature and outcome distributions)")
        print("  - landslide_eda_correlations.png (Numeric feature correlations)")
        print("  - landslide_eda_outliers.png (Potential outlier review plots)")
        print("  - landslide_spatial_clusters.png (Spatial clustering visualization)")
        print("  - roc_curves.png (ROC curves for all models)")
        print("  - processed_landslide_data.csv (Cleaned processed data)")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n✗ Error occurred during execution: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
