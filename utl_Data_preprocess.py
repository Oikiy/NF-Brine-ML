import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler,StandardScaler, OrdinalEncoder,OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import NearestNeighbors
from hdbscan import HDBSCAN

def read_data(filepath):
    """
    Read Excel data into a pandas DataFrame.
    
    Parameters:
    -----------
    filepath : str
        Path to the Excel file to be read
        
    Returns:
    --------
    pandas.DataFrame
        DataFrame containing the Excel data
    """
    return pd.read_excel(filepath)

def print_missing_data_counts(df):
    """
    Print the number of missing values per column in a formatted display.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe to analyze for missing values
        
    Returns:
    --------
    None
        Prints missing value counts to console
    """
    print("="*40)
    print(f"Missing Data Counts")
    print(df.isnull().sum())
    print("\nMissing Data Percentages")
    missing_percentages = (df.isnull().sum() / len(df)) * 100
    print(missing_percentages.round(2))
    print("_"*40)

def plot_missing_values_heatmap(df, figsize=(50,50), fontsize=20):
    """
    Create and display a heatmap visualization of missing data patterns.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe to visualize missing values
    figsize : tuple of int, default=(50, 50)
        Figure size (width, height) in inches
    fontsize : int, default=20
        Font size for axis labels and ticks
        
    Returns:
    --------
    None
        Displays heatmap plot using matplotlib
    """
    print ("="*40)
    print ("Missing Values Heatmap")
    plt.figure(figsize=figsize)
    sns.heatmap(df.isnull(), cbar=False, cmap=sns.cubehelix_palette(as_cmap=True))
    plt.xticks(rotation=90, fontsize=fontsize)
    plt.yticks(rotation=0, fontsize=fontsize)
    plt.xlabel('Features')
    plt.ylabel('Samples')
    plt.title('Missing Values Heatmap')
    plt.tight_layout()
    plt.show()
    print ("_"*40)

def extract_and_plot_targets(df, target_cols):
    """
    Extract target columns from dataframe and plot their distributions as histograms.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe containing features and targets
    target_cols : list of str
        List of column names to extract as target variables
        
    Returns:
    --------
    tuple of pandas.DataFrame
        (features_df, targets_df) - DataFrame with targets removed and DataFrame with only targets
    """
    y = df[target_cols].copy()
    df = df.drop(columns=target_cols)
    axes = y.hist(bins=60, figsize=(20, 20), color='#69b3a2', edgecolor='none', alpha=0.7, layout=(len(y.columns),2))
    for ax, column in zip(axes.flatten(), y.columns):
        ax.set_title(column)
        ax.set_xlabel('Value')
        ax.set_ylabel('Frequency')
        ax.grid(False)
    plt.tight_layout()
    plt.show()
    return df, y

def plot_numerical_features_distribution(df, figsize=(20, 20)):
    """
    Plot histograms for all numerical features in the dataframe.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe containing numerical features
    figsize : tuple of int, default=(20, 20)
        Figure size (width, height) in inches
        
    Returns:
    --------
    None
        Displays histogram plots using matplotlib
    """
    df_num = df.select_dtypes(include=[np.number])
    plt.figure(figsize=figsize)
    axes = df_num.hist(bins=60, figsize=(20, 100), color='#69b3a2', edgecolor='none', alpha=0.7,
                       layout=(len(df_num.columns),2))
    for ax, column in zip(axes.flatten(), df_num.columns):
        ax.set_title(column)
        ax.set_xlabel('Value')
        ax.set_ylabel('Frequency')
        ax.grid(False)
    plt.tight_layout()
    plt.show()

def plot_categorical_features_distribution(df, palette=None, figsize=(20, 120)):
    """
    Plot count plots for all categorical features in the dataframe.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe containing categorical features
    palette : str or list, optional
        Color palette for the plots (seaborn palette name or list of colors)
    figsize : tuple of int, default=(20, 120)
        Figure size (width, height) in inches
        
    Returns:
    --------
    None
        Displays count plots using seaborn and matplotlib
    """
    df_cat = df.select_dtypes(include=[object])
    plt.figure(figsize=figsize)
    for idx, column in enumerate(df_cat.columns):
        plt.subplot(len(df_cat.columns), 1, idx + 1)
        sns.countplot(data=df_cat, x=column, palette=palette)
        plt.title(f'Distribution of {column}')
        plt.xlabel(column)
        plt.ylabel('Count')
        plt.xticks(rotation=90)
    plt.tight_layout()
    plt.show()

def compute_and_plot_pearson_heatmap(df, threshold=0.5, figsize=(80,64)):
    """
    Compute pairwise Pearson correlations and plot heatmap with correlation threshold filtering.
    
    This function handles missing values by computing correlations only on valid pairs
    and creates a symmetric correlation matrix for visualization.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe with numerical features
    threshold : float, default=0.5
        Correlation threshold (0-1). Only correlations with absolute value > threshold are displayed
    figsize : tuple of int, default=(80, 64)
        Figure size (width, height) in inches
        
    Returns:
    --------
    pandas.DataFrame
        Complete correlation matrix with all pairwise correlations
    """
    cols = df.columns
    n = len(cols)
    # Initialize correlation matrix with NaN values
    corr_matrix = pd.DataFrame(np.nan, index=cols, columns=cols)
    
    # Compute pairwise correlations, handling missing values
    for i in range(n):
        for j in range(i, n):
            col_i, col_j = cols[i], cols[j]
            # Only use rows where both columns have valid (non-NaN) values
            valid_rows = df[[col_i, col_j]].dropna()
            if len(valid_rows) > 1:
                corr = valid_rows.corr().iloc[0, 1]
            else:
                corr = np.nan
            # Set both upper and lower triangular elements for symmetry
            corr_matrix.at[col_i, col_j] = corr
            corr_matrix.at[col_j, col_i] = corr
    
    # Plot heatmap with threshold filtering
    plt.figure(figsize=figsize)
    ax = sns.heatmap(corr_matrix.where(corr_matrix.abs() > threshold), annot=True, fmt=".2f",
                     cmap='coolwarm', center=0, cbar_kws={"shrink": .8}, square=True,
                     linewidths=.5, linecolor='black')
    
    ax.set_xticklabels(ax.get_xticklabels(), fontsize=40,rotation=90)
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=40,rotation=0)
    plt.title(f'Pairwise Pearson Correlation Heatmap > {threshold}')
    plt.tight_layout()
    plt.show()
    return corr_matrix

def select_features_with_mixed_types(df, exclude_columns=None):
    """
    Identify and return features (columns) that contain mixed data types.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        The input dataframe to analyze
    exclude_columns : list, optional
        List of column names to exclude from the analysis
        
    Returns:
    --------
    mixed_type_columns : list
        List of column names that contain mixed data types
    mixed_type_info : dict
        Dictionary with detailed information about mixed type columns
    """
    if exclude_columns is None:
        exclude_columns = []
    
    mixed_type_columns = []
    mixed_type_info = {}
    
    for col in df.columns:
        if col in exclude_columns:
            continue
            
        # Get the column data, excluding NaN values
        col_data = df[col].dropna()
        
        if len(col_data) == 0:  # Skip empty columns
            continue
            
        # Check for mixed types by trying to convert to numeric
        numeric_mask = pd.to_numeric(col_data, errors='coerce').notna()
        
        # Count numeric vs non-numeric values
        numeric_count = numeric_mask.sum()
        non_numeric_count = len(col_data) - numeric_count
        
        # Consider it mixed type if both numeric and non-numeric values exist
        if numeric_count > 0 and non_numeric_count > 0:
            mixed_type_columns.append(col)
            
            # Get sample values of each type
            numeric_samples = col_data[numeric_mask].head(3).tolist()
            non_numeric_samples = col_data[~numeric_mask].head(3).tolist()
            
            mixed_type_info[col] = {
                'numeric_count': numeric_count,
                'non_numeric_count': non_numeric_count,
                'total_count': len(col_data),
                'numeric_percentage': (numeric_count / len(col_data)) * 100,
                'numeric_samples': numeric_samples,
                'non_numeric_samples': non_numeric_samples,
                'dtype': str(df[col].dtype)
            }
    
    return mixed_type_columns, mixed_type_info

def display_mixed_type_summary(mixed_type_info):
    """
    Display a summary of mixed type columns in a readable format.
    
    Parameters:
    -----------
    mixed_type_info : dict
        Dictionary returned by select_features_with_mixed_types function
    """
    if not mixed_type_info:
        print("No columns with mixed data types found.")
        return
    
    print(f"Found {len(mixed_type_info)} columns with mixed data types:")
    print("=" * 80)
    
    for col, info in mixed_type_info.items():
        print(f"\nColumn: {col}")
        print(f"  Data type: {info['dtype']}")
        print(f"  Total values: {info['total_count']}")
        print(f"  Numeric: {info['numeric_count']} ({info['numeric_percentage']:.1f}%)")
        print(f"  Non-numeric: {info['non_numeric_count']} ({100-info['numeric_percentage']:.1f}%)")
        print(f"  Numeric samples: {info['numeric_samples']}")
        print(f"  Non-numeric samples: {info['non_numeric_samples']}")

class PreprocessData(BaseEstimator, TransformerMixin):
    """
    Custom preprocessing transformer that handles both numerical and categorical features.
    
    For numerical features:
    - Imputes missing values with mean
    - Applies RobustScaler for scaling
    
    For categorical features:
    - Imputes missing values with constant value "missing"
    - Applies OneHotEncoder with unknown category handling
    """
    
    def __init__(self):
        """Initialize the PreprocessData transformer."""
        pass

    def fit(self, X, y=None):
        """
        Fit the preprocessing transformers on the training data.
        
        Parameters:
        -----------
        X : pandas.DataFrame
            Input features dataframe
        y : array-like, optional
            Target values (not used in preprocessing)
            
        Returns:
        --------
        self
            Fitted transformer instance
        """
        # Identify numeric and categorical features
        self.num_features_ = X.select_dtypes(include=[np.number]).columns.tolist()
        self.cat_features_ = list(set(X.columns) - set(self.num_features_))

        # Define numeric transformer pipeline
        self.numeric_transformer_ = Pipeline(steps=[
            ("imputation_mean", SimpleImputer(missing_values=np.nan, strategy="mean")),
            ("scaler", RobustScaler())
        ])

        # Define categorical transformer pipeline
        self.categorical_transformer_ = Pipeline(steps=[
            ("imputation_mode", SimpleImputer(missing_values=np.nan, strategy="constant", fill_value="missing")),
            # ('onehot', OneHotEncoder(handle_unknown='ignore'))
            ('ordinal', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
        ])

        # Define the column transformer
        self.preprocessor_ = ColumnTransformer(transformers=[
            ('num', self.numeric_transformer_, self.num_features_),
            ('cat', self.categorical_transformer_, self.cat_features_)
        ])

        # Fit the preprocessor on X
        self.preprocessor_.fit(X)
        return self

    def transform(self, X):
        """
        Transform the input data using fitted preprocessors.
        
        Parameters:
        -----------
        X : pandas.DataFrame
            Input features dataframe to transform
            
        Returns:
        --------
        numpy.ndarray
            Transformed feature matrix
        """
        X_transformed = self.preprocessor_.transform(X)
        return X_transformed

    def get_feature_names_out(self, input_features=None):
        """Return output feature names in the same order as transform()."""
        if not hasattr(self, "num_features_") or not hasattr(self, "cat_features_"):
            raise AttributeError("PreprocessData must be fitted before calling get_feature_names_out().")

        return np.array(self.num_features_ + self.cat_features_, dtype=object)

def remove_outliers_hdbscan(X, y, min_samples=5, min_cluster_size=10, metric='euclidean', verbose=False):
    """
    Remove outliers from data using HDBSCAN clustering.
    
    This function identifies and removes outlier points using density-based clustering.
    Points not assigned to any cluster (label = -1) are considered outliers and removed.
    Remaining data points are those belonging to valid HDBSCAN clusters.
    
    Parameters:
    -----------
    X : pandas.DataFrame or numpy.ndarray
        Input features (samples x features)
    y : pandas.Series or numpy.ndarray
        Target values corresponding to X
    min_samples : int, default=5
        Minimum number of samples in a cluster for HDBSCAN
    min_cluster_size : int, default=10
        Minimum cluster size for HDBSCAN
    metric : str, default='euclidean'
        Distance metric for HDBSCAN (e.g., 'euclidean', 'manhattan', 'cosine')
    verbose : bool, default=False
        If True, print cluster statistics and verbose HDBSCAN output
    
    Returns:
    --------
    tuple of (numpy.ndarray, numpy.ndarray)
        (X_filtered, y_filtered) - Features and targets with outliers removed
    """
    # Preprocess the features: impute missing values and scale
    preproc = PreprocessData()
    preproc.fit(X)
    X_preprocessed = preproc.transform(X)
    
    # Fit HDBSCAN clusterer to identify outliers
    clusterer = HDBSCAN(min_samples=min_samples, 
                       min_cluster_size=min_cluster_size, 
                       metric=metric, 
                       verbose=verbose)
    cluster_labels = clusterer.fit_predict(X_preprocessed)
    
    # Print cluster statistics if verbose mode is enabled
    if verbose:
        unique_labels, counts = np.unique(cluster_labels, return_counts=True)
        print("Cluster labels and their counts:")
        for label, count in zip(unique_labels, counts):
            print(f"  Label: {label}, Count: {count}")
    
    # Create mask to keep only points assigned to clusters (exclude outliers with label -1)
    mask = cluster_labels != -1
    X_filtered = X_preprocessed[mask]
    y_filtered = y[mask]
    
    # Print deduplication statistics
    print(f"Original data size: {X_preprocessed.shape[0]} samples")
    print(f"Filtered data size: {X_filtered.shape[0]} samples")
    print(f"Removed (outliers): {X_preprocessed.shape[0] - X_filtered.shape[0]} samples ({100*(X_preprocessed.shape[0]-X_filtered.shape[0])/X_preprocessed.shape[0]:.1f}%)")
    
    return X_filtered, y_filtered

def deduplicate_data_hdbscan_near(
    X,
    y=None,
    min_samples=5,
    min_cluster_size=2,
    metric='euclidean',
    selection='medoid',
    preprocessor=None,
):
    """
    Remove near-duplicate samples using HDBSCAN clustering.

    Points that fall into the same HDBSCAN cluster are treated as near-duplicates;
    only one representative per cluster is kept. Noise points (label = -1) are kept
    as-is.

    Parameters
    ----------
    X : pandas.DataFrame or numpy.ndarray
        Input features (samples x features)
    y : array-like, optional
        Target values corresponding to X. If provided, will be filtered
        with the same index mask.
    min_samples : int, default=5
        HDBSCAN min_samples (local density requirement).
    min_cluster_size : int, default=2
        Minimum size of a cluster to count as a near-duplicate group.
    metric : str, default='euclidean'
        Distance metric for HDBSCAN.
    selection : {'first', 'medoid', 'random'}, default='first'
        Strategy to choose the representative within each cluster:
        - 'first': keep the first occurrence in the cluster (by index order)
        - 'medoid': keep the point with minimal average distance to others
        - 'random': keep a random member of the cluster
    verbose : bool, default=False
        If True, print clustering and deduplication statistics.
    preprocessor : object or None, default=None
        Optional fitted transformer with .transform(X) that maps raw X to
        numeric features (e.g., your PreprocessData). If None, X is passed
        directly to HDBSCAN.

    Returns
    -------
    X_thinned : numpy.ndarray
        Features after near-duplicate removal.
    y_thinned : numpy.ndarray or None
        Targets after near-duplicate removal (None if y was None).
    kept_indices : numpy.ndarray
        Indices (w.r.t. original X) of the kept samples.
    """
    # Optional preprocessing (e.g., your PreprocessData)
    if preprocessor is not None:
        X_num = preprocessor.transform(X)
    else:
        X_num = X.values if hasattr(X, "values") else np.asarray(X)

    n_samples = X_num.shape[0]

    clusterer = HDBSCAN(
        min_samples=min_samples,
        min_cluster_size=min_cluster_size,
        metric=metric
    )
    labels = clusterer.fit_predict(X_num)  # -1 = noise, >=0 = cluster id [web:13][web:28]

    unique_labels, counts = np.unique(labels, return_counts=True)

    print("Cluster labels and counts:")
    for lab, cnt in zip(unique_labels, counts):
        print(f"  Label {lab}: {cnt} samples")

    kept_mask = np.zeros(n_samples, dtype=bool)

    # 1) Keep all noise points (singletons or genuine outliers)
    noise_mask = labels == -1
    kept_mask[noise_mask] = True

    # 2) For each cluster (label >= 0), keep a single representative
    for lab in unique_labels:
        if lab == -1:
            continue
        cluster_idx = np.where(labels == lab)[0]
        if cluster_idx.size == 0:
            continue

        if selection == 'first':
            rep_idx = cluster_idx[0]
        elif selection == 'random':
            rep_idx = np.random.choice(cluster_idx)
        elif selection == 'medoid':
            # Compute pairwise distances within the cluster and pick medoid
            from sklearn.metrics import pairwise_distances
            sub_X = X_num[cluster_idx]
            dist_mat = pairwise_distances(sub_X, metric=metric)
            mean_dist = dist_mat.mean(axis=1)
            rep_idx = cluster_idx[np.argmin(mean_dist)]
        else:
            raise ValueError(f"Unknown selection strategy: {selection}")

        kept_mask[rep_idx] = True

    kept_indices = np.where(kept_mask)[0]
    X_thinned = X_num[kept_indices]

    if y is not None:
        y_arr = np.asarray(y)
        y_thinned = y_arr[kept_indices]
    else:
        y_thinned = None

    n_kept = kept_indices.size
    n_removed = n_samples - n_kept
    pct_removed = 100.0 * n_removed / n_samples if n_samples > 0 else 0.0
    print(f"Original data size: {n_samples} samples")
    print(f"Kept after near-duplicate thinning: {n_kept} samples")
    print(f"Removed as near-duplicates: {n_removed} samples ({pct_removed:.1f}%)")

    return X_thinned, y_thinned, kept_indices
