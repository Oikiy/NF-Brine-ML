# model_training.py
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from imblearn.pipeline import Pipeline as imPipeline
from sklearn.feature_selection import RFE
from sklearn.preprocessing import LabelEncoder
from skopt import BayesSearchCV
from imblearn.over_sampling import BorderlineSMOTE
import seaborn as sns
from sklearn.metrics import (r2_score, mean_squared_error, mean_absolute_error,
                             accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix)
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler,StandardScaler, OrdinalEncoder,OneHotEncoder
from sklearn.compose import ColumnTransformer
from utl_Data_preprocess import PreprocessData

def save_model(model, filepath):
    """
    Save a trained model to disk using pickle.
    
    Parameters:
    -----------
    model : sklearn estimator
        Trained model to save
    filepath : str
        Full path where model should be saved
        
    Returns:
    --------
    None
    """
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)

def load_model(filepath):
    """
    Load a trained model from disk using pickle.
    
    Parameters:
    -----------
    filepath : str
        Full path to the saved model file
        
    Returns:
    --------
    sklearn estimator
        Loaded trained model
    """
    with open(filepath, 'rb') as f:
        model = pickle.load(f)
    return model

def extract_rfe_features(model, X_train):
    """
    Extract selected features from RFE (Recursive Feature Elimination) in a pipeline.
    
    Parameters:
    -----------
    model : sklearn Pipeline or estimator
        Trained model that may contain an RFE feature selector
    X_train : pandas.DataFrame
        Training features (used to get feature names)
        
    Returns:
    --------
    tuple
        (selected_features, feature_mask, n_features_selected) - List of selected feature names,
        boolean mask of selected features, and count of selected features.
        Returns (None, None, 0) if no RFE is found in the pipeline.
    """
    selected_features = None
    feature_mask = None
    n_features_selected = 0
    
    try:
        # Check if model is a Pipeline
        if hasattr(model, 'named_steps'):
            # Look for RFE in the pipeline
            if 'feature_selection' in model.named_steps:
                rfe = model.named_steps['feature_selection']
                if isinstance(rfe, RFE):
                    feature_mask = np.asarray(rfe.support_, dtype=bool).ravel()
                    n_features_selected = int(np.sum(feature_mask))

                    feature_names = None
                    if 'preprocess' in model.named_steps:
                        preprocessor = model.named_steps['preprocess']
                        if hasattr(preprocessor, 'get_feature_names_out'):
                            try:
                                feature_names = np.asarray(preprocessor.get_feature_names_out(), dtype=object)
                            except Exception:
                                feature_names = None

                        if feature_names is None and hasattr(preprocessor, 'num_features_') and hasattr(preprocessor, 'cat_features_'):
                            feature_names = np.asarray(preprocessor.num_features_ + preprocessor.cat_features_, dtype=object)

                    if feature_names is None:
                        feature_names = np.asarray(X_train.columns.astype(str), dtype=object)

                    if feature_names.shape[0] != feature_mask.shape[0]:
                        min_len = min(feature_names.shape[0], feature_mask.shape[0])
                        feature_names = feature_names[:min_len]
                        feature_mask = feature_mask[:min_len]

                    selected_features = feature_names[feature_mask].tolist()
                    return selected_features, feature_mask, n_features_selected
        
        # If no RFE found in pipeline
        return None, None, 0
    except Exception as e:
        print(f"Warning: Could not extract RFE features: {str(e)}")
        return None, None, 0

def show_selected_features(model, X_train, model_name="Model"):
    """
    Display selected features from a loaded model if RFE exists.
    
    Parameters:
    -----------
    model : sklearn Pipeline or estimator
        Trained model that may contain an RFE feature selector
    X_train : pandas.DataFrame
        Training features (used to get feature names)
    model_name : str, default="Model"
        Name of the model for display purposes
        
    Returns:
    --------
    dict
        Dictionary containing selected features info, or empty dict if no RFE found
    """
    selected_features, feature_mask, n_features_selected = extract_rfe_features(model, X_train)
    
    if selected_features is None:
        print(f"\n{model_name}: No RFE feature selection found in model pipeline.")
        return {}
    
    print(f"\n{'='*60}")
    print(f"{model_name}: RFE Selected Features ({n_features_selected}/{len(X_train.columns)})")
    print(f"{'='*60}")
    for i, feature in enumerate(selected_features, 1):
        print(f"{i:3d}. {feature}")
    print(f"{'='*60}\n")
    
    return {
        'selected_features': selected_features,
        'feature_mask': feature_mask,
        'n_features_selected': n_features_selected,
        'total_features': len(X_train.columns)
    }

def save_selected_features(model, X_train, save_dir, filename_prefix):
    """
    Save selected features from RFE to a CSV file.
    
    Parameters:
    -----------
    model : sklearn Pipeline or estimator
        Trained model that may contain an RFE feature selector
    X_train : pandas.DataFrame
        Training features (used to get feature names)
    save_dir : str
        Directory to save the features file
    filename_prefix : str
        Prefix for the output filename (will append '_selected_features.csv')
        
    Returns:
    --------
    str or None
        Path to the saved file if features were found, None otherwise
    """
    selected_features, feature_mask, n_features_selected = extract_rfe_features(model, X_train)
    
    if selected_features is None:
        return None
    
    # Create output dataframe
    features_df = pd.DataFrame({
        'feature_name': selected_features,
        'rank': np.arange(1, len(selected_features) + 1)
    })
    
    # Save to CSV
    os.makedirs(save_dir, exist_ok=True)
    output_path = os.path.join(save_dir, f"{filename_prefix}_selected_features.csv")
    features_df.to_csv(output_path, index=False)
    print(f"Saved selected features to {output_path}")
    
    return output_path

def setup_kfold(n_splits=5, random_state=42):
    """
    Set up K-Fold cross-validation object.
    
    Parameters:
    -----------
    n_splits : int, default=5
        Number of folds for cross-validation
    random_state : int, default=42
        Random state for reproducible results
        
    Returns:
    --------
    sklearn.model_selection.KFold
        Configured KFold cross-validation object
    """
    return KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

def drop_high_missing_columns(df, target_columns, threshold=0.3):
    """
    Drop columns with missing value ratio above threshold, excluding target columns.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe
    target_columns : list
        List of target column names to exclude from dropping
    threshold : float, default=0.3
        Missing value ratio threshold (0-1) above which columns are dropped
        
    Returns:
    --------
    pandas.DataFrame
        Dataframe with high missing value columns removed
    """
    missing_ratio = df.isnull().mean()
    cols_to_drop = missing_ratio[missing_ratio > threshold].index.difference(target_columns)
    df_dropped = df.drop(columns=cols_to_drop)
    return df_dropped

def remove_low_variance_columns(df, exclude_columns=None, variance_threshold=0.0):
    """
    Remove columns that have variance below a specified threshold.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe
    exclude_columns : list, optional
        List of column names to exclude from removal (e.g., target columns)
    variance_threshold : float, default=0.0
        Variance threshold below which columns are removed. 0.0 removes only zero variance columns.
        
    Returns:
    --------
    tuple
        (cleaned_df, removed_columns) - DataFrame with low variance columns removed 
        and list of removed column names
    """
    if exclude_columns is None:
        exclude_columns = []
    
    # Find columns with variance below threshold
    low_var_cols = []
    for col in df.columns:
        if col not in exclude_columns:
            # For numerical columns, check variance
            if df[col].dtype in ['int64', 'float64', 'int32', 'float32']:
                non_null_values = df[col].dropna()
                if len(non_null_values) > 1:
                    variance = non_null_values.var()
                    if variance <= variance_threshold:
                        low_var_cols.append(col)
                elif len(non_null_values.unique()) <= 1:
                    low_var_cols.append(col)
            # For categorical columns, check unique values (treated as zero variance if <= 1 unique)
            else:
                unique_values = df[col].dropna().unique()
                if len(unique_values) <= 1:
                    low_var_cols.append(col)
    
    # Remove these columns
    df_cleaned = df.drop(columns=low_var_cols)
    
    if low_var_cols:
        print(f"Removed {len(low_var_cols)} low variance columns (threshold: {variance_threshold}):")
        for col in low_var_cols:
            if df[col].dtype in ['int64', 'float64', 'int32', 'float32']:
                non_null_values = df[col].dropna()
                if len(non_null_values) > 1:
                    variance = non_null_values.var()
                    print(f"  - {col}: variance={variance:.6f} (dtype: {df[col].dtype})")
                else:
                    unique_val = df[col].dropna().unique()
                    if len(unique_val) > 0:
                        print(f"  - {col}: constant value {unique_val[0]} (dtype: {df[col].dtype})")
                    else:
                        print(f"  - {col}: (all NaN) (dtype: {df[col].dtype})")
            else:
                unique_val = df[col].dropna().unique()
                if len(unique_val) > 0:
                    print(f"  - {col}: '{unique_val[0]}' (dtype: {df[col].dtype})")
                else:
                    print(f"  - {col}: (all NaN) (dtype: {df[col].dtype})")
    else:
        print(f"No columns with variance <= {variance_threshold} found.")
    
    return df_cleaned, low_var_cols

def split_train_test(df, frac=0.8, random_state=42):
    """
    Split dataframe into train and test sets.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe containing features and target
    frac : float, default=0.8
        Fraction of data to use for training (0-1)
    random_state : int, default=42
        Random state for reproducible splits
        
    Returns:
    --------
    tuple of pandas.DataFrame
        (train_df, test_df) - Training and testing dataframes
    """
    train = df.sample(frac=frac, random_state=random_state)
    test = df.drop(train.index)
    return train, test

def label_encode_target(y_train, y_test):
    """
    Encode categorical target variables using LabelEncoder.
    
    Parameters:
    -----------
    y_train : pandas.Series or array-like
        Training target values
    y_test : pandas.Series or array-like
        Testing target values
        
    Returns:
    --------
    tuple
        (y_train_encoded, y_test_encoded, label_encoder) - Encoded targets and fitted encoder
    """
    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_test_enc = le.transform(y_test)
    return y_train_enc, y_test_enc, le

def is_classification_target(series):
    """
    Determine if a target series is suitable for classification.
    
    Parameters:
    -----------
    series : pandas.Series
        Target variable series
        
    Returns:
    --------
    bool
        True if target is categorical (object or category dtype), False otherwise
    """
    return series.dtype == 'object' or series.dtype.name == 'category'

def evaluate_regression_model(model, X_train, y_train, X_test, y_test, oof_preds=None, 
                            model_name="Model", show_plot=True, save_dir=None):
    """
    Evaluate a trained regression model on training and test data.
    
    Parameters:
    -----------
    model : sklearn estimator
        Trained regression model
    X_train : pandas.DataFrame
        Training features
    y_train : pandas.Series
        Training target values
    X_test : pandas.DataFrame
        Testing features
    y_test : pandas.Series
        Testing target values
    oof_preds : pandas.Series, optional
        Out-of-fold predictions for training data. If None, uses model predictions on training data.
    model_name : str, default="Model"
        Name of the model for display purposes
    show_plot : bool, default=True
        Whether to show the true vs predicted plot
    save_dir : str, optional
        Directory to save selected features if RFE exists in model
        
    Returns:
    --------
    dict
        Dictionary containing evaluation metrics for both training and test sets
    """
    # Show and save selected features if RFE exists
    show_selected_features(model, X_train, model_name=model_name)
    if save_dir is not None:
        save_selected_features(model, X_train, save_dir, model_name)
    
    # Get predictions
    predictions_test = model.predict(X_test)
    
    if oof_preds is not None:
        predictions_train = oof_preds
    else:
        predictions_train = model.predict(X_train)
    
    # Evaluate on test set
    r2_test = r2_score(y_test, predictions_test)
    mse_test = mean_squared_error(y_test, predictions_test)
    rmse_test = np.sqrt(mse_test)
    mae_test = mean_absolute_error(y_test, predictions_test)

    # Evaluate on training set
    r2_train = r2_score(y_train, predictions_train)
    mse_train = mean_squared_error(y_train, predictions_train)
    rmse_train = np.sqrt(mse_train)
    mae_train = mean_absolute_error(y_train, predictions_train)

    # Print metrics
    print(f"R^2 Score --> Train: {r2_train:.4f}, Test: {r2_test:.4f}")
    print(f"Mean Squared Error (MSE) --> Train: {mse_train:.4f}, Test: {mse_test:.4f}")
    print(f"Root Mean Squared Error (RMSE) --> Train {rmse_train:.4f}, Test: {rmse_test:.4f}")
    print(f"Mean Absolute Error (MAE) --> Train: {mae_train:.4f}, Test: {mae_test:.4f}")

    # Create plot
    if show_plot:
        plt.figure(figsize=(8, 6))
        plt.rcParams.update({'font.size': 10})
        plt.scatter(y_train, predictions_train, label='Train Data', color='#8fbce3', alpha=0.6)
        plt.scatter(y_test, predictions_test, label='Test Data', color='#e38f8f', marker='D')
        plt.plot([min(min(y_test),min(y_train)), max(max(y_test),max(y_train))], [min(min(y_test),min(y_train)), max(max(y_test),max(y_train))], '--', color='gray')
        plt.xlabel(f'True Values', fontsize=18)  
        plt.ylabel(f'Predictions', fontsize=18) 
        plt.annotate(f'R$^2$ (Train)={r2_train:.2f}\nRMSE (Train)={rmse_train:.2f}',
                    xy=(0.95, 0.11), xycoords='axes fraction', ha='right', va='top',
                    fontsize=14, color='blue')
        plt.annotate(f'R$^2$ (Test)={r2_test:.2f}\nRMSE (Test)={rmse_test:.2f}',
                    xy=(0.95, 0.11), xycoords='axes fraction', ha='right', va='bottom',
                    fontsize=14, color='red')
        plt.title(f'True vs Predicted of {model_name}')
        plt.grid(False)
        plt.legend()
        plt.show()
    
    # Return metrics as dictionary
    return {
        'train': {
            'r2': r2_train,
            'mse': mse_train,
            'rmse': rmse_train,
            'mae': mae_train
        },
        'test': {
            'r2': r2_test,
            'mse': mse_test,
            'rmse': rmse_test,
            'mae': mae_test
        }
    }

def evaluate_classification_model(model, X_train, y_train, X_test, y_test, 
                                model_name="Model", show_plot=True, save_dir=None):
    """
    Evaluate a trained classification model on training and test data.
    
    Parameters:
    -----------
    model : sklearn estimator
        Trained classification model
    X_train : pandas.DataFrame
        Training features
    y_train : pandas.Series
        Training target labels
    X_test : pandas.DataFrame
        Testing features
    y_test : pandas.Series
        Testing target labels
    model_name : str, default="Model"
        Name of the model for display purposes
    show_plot : bool, default=True
        Whether to show the confusion matrix plot
    save_dir : str, optional
        Directory to save selected features if RFE exists in model
        
    Returns:
    --------
    dict
        Dictionary containing evaluation metrics for both training and test sets
    """
    # Show and save selected features if RFE exists
    show_selected_features(model, X_train, model_name=model_name)
    if save_dir is not None:
        save_selected_features(model, X_train, save_dir, model_name)
    
    # Get predictions
    predictions_train = model.predict(X_train)
    predictions_test = model.predict(X_test)

    # Evaluate on test set
    acc_test = accuracy_score(y_test, predictions_test)
    prec_test = precision_score(y_test, predictions_test, average='weighted', zero_division=0)
    rec_test = recall_score(y_test, predictions_test, average='weighted', zero_division=0)
    f1_test = f1_score(y_test, predictions_test, average='weighted', zero_division=0)

    # Evaluate on training set
    acc_train = accuracy_score(y_train, predictions_train)
    prec_train = precision_score(y_train, predictions_train, average='weighted', zero_division=0)
    rec_train = recall_score(y_train, predictions_train, average='weighted', zero_division=0)
    f1_train = f1_score(y_train, predictions_train, average='weighted', zero_division=0)
                        
    # Print metrics
    print(f"Accuracy--> Train: {acc_train:.4f}, Test: {acc_test:.4f}")
    print(f"Precision--> Train: {prec_train:.4f}, Test: {prec_test:.4f}")
    print(f"Recall--> Train: {rec_train:.4f}, Test: {rec_test:.4f}")
    print(f"F1 Score--> Train: {f1_train:.4f}, Test: {f1_test:.4f}")

    # Create confusion matrix plot
    if show_plot:
        cm = confusion_matrix(y_test, predictions_test)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, square=True)
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.title(f'Confusion Matrix of {model_name}')
        plt.show()
    
    # Return metrics as dictionary
    return {
        'train': {
            'accuracy': acc_train,
            'precision': prec_train,
            'recall': rec_train,
            'f1': f1_train
        },
        'test': {
            'accuracy': acc_test,
            'precision': prec_test,
            'recall': rec_test,
            'f1': f1_test
        }
    }

def train_and_evaluate_regression(X_train, y_train, X_test, y_test, model, param_space,
                                  kfold, save_dir, model_filename, oof_filename,
                                  n_iter=30, n_jobs=-1, random_state=42,
                                  n_features_to_select=0):
    """
    Train and evaluate a regression model with cross-validation and hyperparameter optimization.
    
    Parameters:
    -----------
    X_train : pandas.DataFrame
        Training features
    y_train : pandas.Series
        Training target values
    X_test : pandas.DataFrame
        Testing features
    y_test : pandas.Series
        Testing target values
    model : sklearn estimator
        Base regression model to train
    param_space : dict
        Parameter space for Bayesian optimization
    kfold : sklearn.model_selection.KFold
        Cross-validation splitter
    save_dir : str
        Directory to save model and predictions
    model_filename : str
        Filename for saving the trained model
    oof_filename : str
        Filename for saving out-of-fold predictions
    n_iter : int, default=30
        Number of iterations for Bayesian optimization
    n_jobs : int, default=-1
        Number of parallel jobs (-1 for all processors)
    random_state : int, default=42
        Random state for reproducibility
    n_features_to_select : int, optional
        Number of features to select using RFE
        
    Returns:
    --------
    tuple
        (trained_model, oof_predictions) - Best trained model and out-of-fold predictions
    """
    X_train, y_train = _drop_nan_target_rows(X_train, y_train, split_name="X_train/y_train")
    X_test, y_test = _drop_nan_target_rows(X_test, y_test, split_name="X_test/y_test")

    if len(y_train) == 0:
        raise ValueError("No valid training samples after removing NaN targets.")

    if len(y_test) == 0:
        raise ValueError("No valid testing samples after removing NaN targets.")

    model_path = os.path.join(save_dir, model_filename)
    oof_path = os.path.join(save_dir, oof_filename)

    # Try loading saved model and oof predictions
    if os.path.exists(model_path) and os.path.exists(oof_path):
        print(f"Loading saved regression model from {model_path}")
        with open(model_path, 'rb') as f:
            loaded_model = pickle.load(f)
        oof_preds = pd.read_csv(oof_path, index_col=0).squeeze("columns")
    else:
        print(f"Saved model:{model_filename} not found. Training new regression model...")
        oof_preds = pd.Series(index=X_train.index, dtype=float)
        for train_idx, val_idx in kfold.split(X_train):
            print(f"Training fold with {len(train_idx)} samples...")
            X_tr, y_tr = X_train.iloc[train_idx], y_train.iloc[train_idx]
            X_val = X_train.iloc[val_idx]

            # Build pipeline steps dynamically
            pipeline_steps = [('preprocess', PreprocessData())]
            
            if n_features_to_select and n_features_to_select > 0:
                pipeline_steps.append(('feature_selection', 
                    RFE(estimator=model, n_features_to_select=n_features_to_select, step=5)))
            
            pipeline_steps.append(('regressor', model))
            
            pipeline = Pipeline(pipeline_steps)

            opt = BayesSearchCV(
                estimator=pipeline,
                search_spaces=param_space,
                n_iter=n_iter,
                cv= 3,  
                scoring='neg_mean_squared_error',
                n_jobs=n_jobs,
                random_state=random_state,
                verbose=0,
                error_score=np.nan
            )

            opt.fit(X_tr, y_tr)
            preds = opt.predict(X_val)
            oof_preds.iloc[val_idx] = preds

        # Train final model on full training data, build final pipeline steps dynamically
        print("Training final regression model on full training data...")
        pipeline_steps_final = [('preprocess', PreprocessData())]
        
        if n_features_to_select and n_features_to_select > 0:
            pipeline_steps_final.append(('feature_selection', 
                RFE(estimator=model, n_features_to_select=n_features_to_select, step=5)))
        
        pipeline_steps_final.append(('regressor', model))
        
        pipeline_final = Pipeline(pipeline_steps_final)

        opt_final = BayesSearchCV(
            estimator=pipeline_final,
            search_spaces=param_space,
            n_iter=n_iter,
            cv=kfold,
            scoring='neg_mean_squared_error',
            n_jobs=n_jobs,
            random_state=random_state,
            verbose=0,
            error_score=np.nan
        )
        opt_final.fit(X_train, y_train)
        loaded_model = opt_final.best_estimator_

        # Save model and OOF predictions
        os.makedirs(save_dir, exist_ok=True)
        with open(model_path, 'wb') as f:
            pickle.dump(loaded_model, f)
        oof_preds.to_csv(oof_path)
        print(f"Saved regression model to {model_path}")
        print(f"Saved OOF predictions to {oof_path}")

    # Evaluate the model using the extracted function
    evaluate_regression_model(loaded_model, X_train, y_train, X_test, y_test, 
                            oof_preds, model_filename, save_dir=save_dir)

    return loaded_model, oof_preds

def train_and_evaluate_classification(X_train, y_train, X_test, y_test, model, param_space,
                                      kfold, save_dir, model_filename, oof_filename,
                                      n_iter=30, n_jobs=-1, random_state=42,
                                      n_features_to_select=0):
    """
    Train and evaluate a classification model with cross-validation, SMOTE, and hyperparameter optimization.
    
    Parameters:
    -----------
    X_train : pandas.DataFrame
        Training features
    y_train : pandas.Series
        Training target labels
    X_test : pandas.DataFrame
        Testing features
    y_test : pandas.Series
        Testing target labels
    model : sklearn estimator
        Base classification model to train
    param_space : dict
        Parameter space for Bayesian optimization
    kfold : sklearn.model_selection.KFold
        Cross-validation splitter
    save_dir : str
        Directory to save model and predictions
    model_filename : str
        Filename for saving the trained model
    oof_filename : str
        Filename for saving out-of-fold predictions
    n_iter : int, default=30
        Number of iterations for Bayesian optimization
    n_jobs : int, default=-1
        Number of parallel jobs (-1 for all processors)
    random_state : int, default=42
        Random state for reproducibility
    n_features_to_select : int, optional
        Number of features to select using RFE
        
    Returns:
    --------
    tuple
        (trained_model, oof_predictions) - Best trained model and out-of-fold predictions
    """
    X_train, y_train = _drop_nan_target_rows(X_train, y_train, split_name="X_train/y_train")
    X_test, y_test = _drop_nan_target_rows(X_test, y_test, split_name="X_test/y_test")

    if len(y_train) == 0:
        raise ValueError("No valid training samples after removing NaN targets.")

    if len(y_test) == 0:
        raise ValueError("No valid testing samples after removing NaN targets.")

    model_path = os.path.join(save_dir, model_filename)
    oof_path = os.path.join(save_dir, oof_filename)

    if os.path.exists(model_path) and os.path.exists(oof_path):
        print(f"Loading saved classification model from {model_path}")
        with open(model_path, 'rb') as f:
            loaded_model = pickle.load(f)
        oof_preds = pd.read_csv(oof_path, index_col=0, dtype='object').squeeze("columns")
    else:
        print("Saved model not found. Training new classification model...")
        oof_preds = pd.Series(index=X_train.index, dtype=object)
        smote = BorderlineSMOTE(random_state=random_state)

        for train_idx, val_idx in kfold.split(X_train):
            print(f"Training fold with {len(train_idx)} samples...")
            X_tr, y_tr = X_train.iloc[train_idx], y_train.iloc[train_idx]
            X_val = X_train.iloc[val_idx]

            # Build classification pipeline steps dynamically
            # Preprocess first so SMOTE and classifier always receive numeric features.
            pipeline_steps = [('preprocess', PreprocessData()), ('smote', smote)]
            
            if n_features_to_select and n_features_to_select > 0:
                pipeline_steps.append(('feature_selection', 
                    RFE(estimator=model, n_features_to_select=n_features_to_select, step=5)))
            
            pipeline_steps.append(('classifier', model))
            
            pipeline = imPipeline(pipeline_steps)

            opt = BayesSearchCV(
                estimator=pipeline,
                search_spaces=param_space,
                n_iter=n_iter,
                cv= 3, 
                scoring='accuracy',
                n_jobs=n_jobs,
                random_state=random_state,
                error_score=np.nan
            )

            opt.fit(X_tr, y_tr)
            preds = opt.predict(X_val)
            oof_preds.iloc[val_idx] = preds

        # Train final model on full training data, build final classification pipeline steps dynamically
        print("Training final classification model on full training data...")
        pipeline_steps_final = [('preprocess', PreprocessData()), ('smote', smote)]
        
        if n_features_to_select and n_features_to_select > 0:
            pipeline_steps_final.append(('feature_selection', 
                RFE(estimator=model, n_features_to_select=n_features_to_select, step=5)))
        
        pipeline_steps_final.append(('classifier', model))
        
        pipeline_final = imPipeline(pipeline_steps_final)

        opt_final = BayesSearchCV(
            estimator=pipeline_final,
            search_spaces=param_space,
            n_iter=n_iter,
            cv=kfold,
            scoring='accuracy',
            n_jobs=n_jobs,
            random_state=random_state,
            error_score=np.nan
        )
        opt_final.fit(X_train, y_train)
        loaded_model = opt_final.best_estimator_

        os.makedirs(save_dir, exist_ok=True)
        with open(model_path, 'wb') as f:
            pickle.dump(loaded_model, f)
        oof_preds.to_csv(oof_path)
        print(f"Saved classification model to {model_path}")
        print(f"Saved OOF predictions to {oof_path}")

    # Evaluate the model using the extracted function
    evaluate_classification_model(loaded_model, X_train, y_train, X_test, y_test, 
                                model_filename, save_dir=save_dir)

    return loaded_model, oof_preds


def _drop_nan_target_rows(X, y, split_name="dataset"):
    """Drop rows where target y is NaN while keeping X aligned by position."""
    y_series = y if isinstance(y, pd.Series) else pd.Series(y)
    valid_mask = ~pd.isna(y_series.to_numpy())
    removed = int((~valid_mask).sum())

    if removed > 0:
        print(f"Warning: removed {removed} rows with NaN target from {split_name}.")

    if hasattr(X, 'iloc'):
        X_clean = X.iloc[valid_mask].copy()
    else:
        X_clean = X[valid_mask]

    if isinstance(y, pd.Series):
        y_clean = y.iloc[valid_mask].copy()
    else:
        y_clean = y_series.iloc[valid_mask].copy()

    return X_clean, y_clean

