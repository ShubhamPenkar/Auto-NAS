"""
preprocessor.py
---------------
Preprocessing pipeline for classification only with zero data leakage.

Steps:
  1. Drop rows where the TARGET is missing (can't train without a label)
  2. Validate target distribution and encode target
  3. Train / Val / Test split (70 / 15 / 15) before fitting transformations
  4. Drop columns where >60% of values are missing in train
  5. Impute missing values (median for numeric, mode for categorical) - fit on train only
  6. Encode categorical feature columns - fit on train only
  7. Cap outliers using IQR - bounds fit on train only
  8. StandardScaler on features - fit on train only
  9. Optional SMOTE for class imbalance - fit on train only
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing   import StandardScaler, LabelEncoder


def _fit_outlier_bounds(X_train: np.ndarray) -> tuple:
    """Compute IQR outlier bounds (3x rule) per feature on training data."""
    Q1  = np.percentile(X_train, 25, axis=0)
    Q3  = np.percentile(X_train, 75, axis=0)
    IQR = Q3 - Q1
    lower = Q1 - 3 * IQR
    upper = Q3 + 3 * IQR
    return lower, upper


def _cap_outliers(X: np.ndarray, lower: np.ndarray = None, upper: np.ndarray = None) -> np.ndarray:
    """Cap extreme outlier values using IQR bounds."""
    if lower is None or upper is None:
        lower, upper = _fit_outlier_bounds(X)
    return np.clip(X, lower, upper)


def preprocess(df: pd.DataFrame, target_col: str, problem_type: str = 'classification',
               use_smote: bool = False, random_state: int = 42):
    """
    Full preprocessing pipeline (classification only) with zero data leakage.

    Args:
        df:           raw input DataFrame
        target_col:   name of the column to predict
        problem_type: ignored — always treated as classification
        use_smote:    whether to apply SMOTE oversampling
        random_state: random seed for splits and resampling (default: 42)
    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test, num_classes, feature_names
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataframe.")

    df = df.copy()

    # 1. Drop rows where the target itself is missing — can't train without a label
    df = df.dropna(subset=[target_col])
    if len(df) == 0:
        raise ValueError(
            "Dataset is empty after removing rows with missing target values. "
            "Please check that your target column is correct."
        )

    # 2. Encode target and validate classification classes
    le_target = LabelEncoder()
    y_all = le_target.fit_transform(df[target_col].astype(str))
    unique_classes, class_counts = np.unique(y_all, return_counts=True)
    num_classes = len(unique_classes)

    if num_classes < 2:
        raise ValueError(
            f"Dataset must contain at least 2 distinct classes for classification, but found {num_classes}."
        )

    min_class_count = np.min(class_counts)
    if min_class_count < 2:
        insufficient_classes = {
            str(le_target.classes_[cls]): int(cnt)
            for cls, cnt in zip(unique_classes, class_counts)
            if cnt < 2
        }
        raise ValueError(
            f"Dataset has insufficient samples for class(es): {insufficient_classes}. "
            "Each class must have at least 2 samples for train/val/test splitting."
        )

    if len(df) < 4:
        raise ValueError(
            f"Dataset has only {len(df)} samples, which is insufficient to split into train, validation, and test sets."
        )

    X_all_df = df.drop(columns=[target_col]).copy()
    if X_all_df.shape[1] == 0:
        raise ValueError("Dataset has no feature columns after removing the target column.")

    # 3. Train / Val / Test split (70 / 15 / 15) BEFORE fitting any transformations
    # Split 1: Train (70%) vs Temp (30%) with stratification where possible
    try:
        X_train_df, X_temp_df, y_train, y_temp = train_test_split(
            X_all_df, y_all, test_size=0.30, random_state=random_state, stratify=y_all
        )
    except ValueError:
        X_train_df, X_temp_df, y_train, y_temp = train_test_split(
            X_all_df, y_all, test_size=0.30, random_state=random_state
        )

    # Split 2: Val (15%) vs Test (15%) - stratified where possible
    stratify_temp = None
    if len(np.unique(y_temp)) > 1:
        _, temp_counts = np.unique(y_temp, return_counts=True)
        if np.min(temp_counts) >= 2:
            stratify_temp = y_temp

    try:
        X_val_df, X_test_df, y_val, y_test = train_test_split(
            X_temp_df, y_temp, test_size=0.50, random_state=random_state, stratify=stratify_temp
        )
    except ValueError:
        X_val_df, X_test_df, y_val, y_test = train_test_split(
            X_temp_df, y_temp, test_size=0.50, random_state=random_state
        )

    # 4. Drop columns where more than 60% of values are missing in the training set
    thresh = max(1, int(0.4 * len(X_train_df)))
    keep_cols = [col for col in X_train_df.columns if X_train_df[col].notnull().sum() >= thresh]
    if not keep_cols:
        raise ValueError(
            "All feature columns have more than 60% missing values in the training set."
        )

    X_train_df = X_train_df[keep_cols].copy()
    X_val_df   = X_val_df[keep_cols].copy()
    X_test_df  = X_test_df[keep_cols].copy()
    feature_names = list(keep_cols)

    # 5. Impute missing values — fit on train only, transform train, val, test
    for col in keep_cols:
        is_categorical = (
            X_train_df[col].dtype in ['object', 'category']
            or X_train_df[col].nunique() < 20
        )
        if is_categorical:
            mode_vals = X_train_df[col].mode(dropna=True)
            fill_val = mode_vals.iloc[0] if len(mode_vals) > 0 else 'missing'
        else:
            median_val = X_train_df[col].median()
            fill_val = median_val if pd.notna(median_val) else 0.0

        X_train_df[col] = X_train_df[col].fillna(fill_val)
        X_val_df[col]   = X_val_df[col].fillna(fill_val)
        X_test_df[col]  = X_test_df[col].fillna(fill_val)

    # 6. Encode categorical features — fit on train only, transform train, val, test
    cat_cols = X_train_df.select_dtypes(include=['object', 'category']).columns.tolist()
    for col in cat_cols:
        if X_train_df[col].nunique() > 50:
            freq_map = X_train_df[col].value_counts(normalize=True).to_dict()
            X_train_df[col] = X_train_df[col].map(freq_map).fillna(0.0).astype(float)
            X_val_df[col]   = X_val_df[col].map(freq_map).fillna(0.0).astype(float)
            X_test_df[col]  = X_test_df[col].map(freq_map).fillna(0.0).astype(float)
        else:
            unique_vals = X_train_df[col].astype(str).unique()
            cat_map = {val: float(i) for i, val in enumerate(unique_vals)}
            # Unseen categories mapped to -1.0
            X_train_df[col] = X_train_df[col].astype(str).map(cat_map).fillna(-1.0).astype(float)
            X_val_df[col]   = X_val_df[col].astype(str).map(cat_map).fillna(-1.0).astype(float)
            X_test_df[col]  = X_test_df[col].astype(str).map(cat_map).fillna(-1.0).astype(float)

    X_train = X_train_df.values.astype(float)
    X_val   = X_val_df.values.astype(float)
    X_test  = X_test_df.values.astype(float)

    # 7. Cap outliers using IQR — bounds fitted on train only
    lower_bounds, upper_bounds = _fit_outlier_bounds(X_train)
    X_train = _cap_outliers(X_train, lower_bounds, upper_bounds)
    X_val   = _cap_outliers(X_val, lower_bounds, upper_bounds)
    X_test  = _cap_outliers(X_test, lower_bounds, upper_bounds)

    # 8. Scale features — StandardScaler fitted on train only
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    # 9. Optional SMOTE on training data only
    if use_smote:
        try:
            from imblearn.over_sampling import SMOTE
            X_train, y_train = SMOTE(random_state=random_state).fit_resample(X_train, y_train)
        except ImportError:
            print("[Preprocessor] imbalanced-learn not installed. Skipping SMOTE.")
        except Exception as e:
            print(f"[Preprocessor] SMOTE skipped: {e}")

    y_train = np.array(y_train, dtype=int)
    y_val   = np.array(y_val, dtype=int)
    y_test  = np.array(y_test, dtype=int)

    return X_train, X_val, X_test, y_train, y_val, y_test, num_classes, feature_names