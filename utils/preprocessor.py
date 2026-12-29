"""
preprocessor.py
---------------
Preprocessing pipeline for classification only with zero data leakage.

Steps:
  1. Drop rows where the TARGET is missing (can't train without a label)
  2. Drop row-identifier columns (id, customerID, ...) and exact duplicate rows
  3. Validate target distribution and encode target
  4. Train / Val / Test split (70 / 15 / 15) before fitting transformations
  5. TabularPreprocessor, fit on train only:
       - drop columns where >60% of values are missing
       - parse numeric columns stored as text (e.g. blanks in a price column)
       - impute (median for numeric, mode for categorical / low-cardinality)
       - one-hot encode categoricals (frequency-encode above 50 categories)
       - cap numeric outliers using 3x IQR bounds
       - StandardScaler
  6. Optional SMOTE for class imbalance - train only

The fitted TabularPreprocessor can be saved next to a model so that the model
can be used on raw data later (see core/inference.py).
"""

import re
from typing import Union

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing   import StandardScaler, LabelEncoder

MAX_ONE_HOT_CATEGORIES = 50
NUMERIC_TEXT_THRESHOLD = 0.95   # share of non-blank values that must parse as numbers
ID_UNIQUE_THRESHOLD    = 0.95   # share of distinct values for a column to be a row ID
SMOTE_NEIGHBORS        = 5

# "id", "row_id", "customer id", "customerID", "Unnamed: 0" - but not "paid" or "acid"
_ID_NAME = re.compile(r"^(?:(?:.*[_\s\-.])?(?i:id|uuid|guid)|.*[a-z0-9](?:ID|Id)|Unnamed: 0)$")


def _fit_outlier_bounds(X_train: np.ndarray) -> tuple:
    """Compute IQR outlier bounds (3x rule) per feature on training data."""
    Q1  = np.percentile(X_train, 25, axis=0)
    Q3  = np.percentile(X_train, 75, axis=0)
    IQR = Q3 - Q1
    lower = Q1 - 3 * IQR
    upper = Q3 + 3 * IQR

    # When IQR is zero (e.g. constant or heavily repeated values), avoid collapsing the feature
    zero_iqr = (IQR == 0)
    if np.any(zero_iqr):
        lower = np.where(zero_iqr, -np.inf, lower)
        upper = np.where(zero_iqr, np.inf, upper)

    return lower, upper


def _cap_outliers(X: np.ndarray, lower: np.ndarray = None, upper: np.ndarray = None) -> np.ndarray:
    """Cap extreme outlier values using IQR bounds."""
    if lower is None or upper is None:
        lower, upper = _fit_outlier_bounds(X)
    return np.clip(X, lower, upper)


def find_id_columns(X: pd.DataFrame) -> list:
    """
    Return columns that are row identifiers: named like an ID AND almost all distinct.
    Both conditions are required, so unique measurements and repeated codes are kept.
    """
    found = []
    for col in X.columns:
        if not _ID_NAME.match(str(col).strip()):
            continue
        values = X[col].dropna()
        if len(values) and values.nunique() / len(values) >= ID_UNIQUE_THRESHOLD:
            found.append(col)
    return found


def auto_smote_applies(y) -> bool:
    """
    Decide whether use_smote='auto' should resample.

    Only binary targets with a minority share below 25% and enough real minority
    rows to interpolate between. Multiclass targets are skipped: inflating a class
    with a handful of rows to majority size mostly manufactures noise.
    """
    counts = pd.Series(y).value_counts()
    if len(counts) != 2:
        return False
    return counts.min() / counts.sum() < 0.25 and counts.min() > SMOTE_NEIGHBORS


def _is_text(series: pd.Series) -> bool:
    return (
        series.dtype == object
        or isinstance(series.dtype, pd.CategoricalDtype)
        or pd.api.types.is_string_dtype(series.dtype)
    )


def _clean_text(series: pd.Series) -> pd.Series:
    """Strip whitespace and turn blank strings into missing values."""
    text = series.astype(object).where(series.notna(), None)
    text = text.map(lambda v: str(v).strip() if v is not None else None)
    return text.map(lambda v: v if v else np.nan).astype(object)


class TabularPreprocessor:
    """Feature pipeline that is fitted on training rows and reusable on raw rows."""

    def fit(self, X: pd.DataFrame) -> "TabularPreprocessor":
        self.columns_ = []        # source columns used, in order
        self.numeric_text_ = []   # text columns that really hold numbers
        self.fill_ = {}
        self.one_hot_ = {}        # column -> list of training categories
        self.frequency_ = {}      # column -> {category: training frequency}
        self.classes_ = None      # original target labels, set by preprocess()
        self.report_ = {}

        min_present = max(1, int(0.4 * len(X)))
        for col in X.columns:
            series = X[col]
            if _is_text(series):
                series = _clean_text(series)
                present = series.notna().sum()
                parsed = pd.to_numeric(series, errors='coerce')
                if present and parsed.notna().sum() / present >= NUMERIC_TEXT_THRESHOLD:
                    self.numeric_text_.append(col)
                    series = parsed
            if series.notna().sum() < min_present:
                continue

            self.columns_.append(col)
            if _is_text(series):
                self.fill_[col] = series.mode(dropna=True).iloc[0]
                filled = series.fillna(self.fill_[col])
                if filled.nunique() > MAX_ONE_HOT_CATEGORIES:
                    self.frequency_[col] = filled.value_counts(normalize=True).to_dict()
                else:
                    self.one_hot_[col] = sorted(filled.unique())
            elif series.nunique() < 20:
                self.fill_[col] = series.mode(dropna=True).iloc[0]
            else:
                self.fill_[col] = series.median()

        if not self.columns_:
            raise ValueError(
                "All feature columns have more than 60% missing values in the training set."
            )

        self.numeric_ = [
            c for c in self.columns_ if c not in self.one_hot_ and c not in self.frequency_
        ]
        self.feature_names_ = []
        for col in self.columns_:
            if col in self.one_hot_:
                self.feature_names_ += [f"{col}={cat}" for cat in self.one_hot_[col]]
            else:
                self.feature_names_.append(col)

        self.bounds_ = {}
        for col in self.numeric_:
            values = self._numeric(X, col).reshape(-1, 1)
            lower, upper = _fit_outlier_bounds(values)
            self.bounds_[col] = (lower, upper)

        self.scaler_ = StandardScaler().fit(self._encode(X))
        return self

    def _numeric(self, X: pd.DataFrame, col) -> np.ndarray:
        series = X[col]
        if col in self.numeric_text_ or _is_text(series):
            series = pd.to_numeric(_clean_text(series), errors='coerce')
        return series.astype(float).fillna(float(self.fill_[col])).to_numpy()

    def _encode(self, X: pd.DataFrame) -> np.ndarray:
        blocks = []
        for col in self.columns_:
            if col in self.bounds_:
                values = self._numeric(X, col).reshape(-1, 1)
                blocks.append(_cap_outliers(values, *self.bounds_[col]))
                continue
            text = _clean_text(X[col]).fillna(self.fill_[col])
            if col in self.one_hot_:
                # A category not seen in training becomes all zeros
                blocks.append(np.column_stack(
                    [(text == cat).to_numpy(dtype=float) for cat in self.one_hot_[col]]
                ))
            else:
                freq = text.map(self.frequency_[col]).astype(float).fillna(0.0)
                blocks.append(freq.to_numpy().reshape(-1, 1))
        return np.hstack(blocks)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform raw rows. Extra columns (IDs, the target) are ignored."""
        missing = [c for c in self.columns_ if c not in X.columns]
        if missing:
            raise ValueError(f"Input is missing feature column(s) used in training: {missing}")
        return self.scaler_.transform(self._encode(X))

    def save(self, path: str):
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> "TabularPreprocessor":
        """Load a saved preprocessor. Only open files you trust: joblib can run code."""
        return joblib.load(path)


def preprocess(df: pd.DataFrame, target_col: str, problem_type: str = 'classification',
               use_smote: Union[bool, str] = False, random_state: int = 42,
               drop_duplicates: bool = True, return_preprocessor: bool = False):
    """
    Full preprocessing pipeline (classification only) with zero data leakage.

    Args:
        df:           raw input DataFrame
        target_col:   name of the column to predict
        problem_type: ignored — always treated as classification
        use_smote:    whether to apply SMOTE oversampling (True, False, or 'auto')
        random_state: random seed for splits and resampling (default: 42)
        drop_duplicates: remove exact duplicate rows (ignoring ID columns) before splitting,
                         so copies of one row cannot land in both train and test
        return_preprocessor: also return the fitted TabularPreprocessor as a 9th value
    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test, num_classes, feature_names
        (feature_names has one entry per output column, e.g. 'color=red' for one-hot columns)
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

    # 2. Remove row identifiers, then exact duplicate rows
    id_columns = find_id_columns(df.drop(columns=[target_col]))
    df = df.drop(columns=id_columns)
    rows_before = len(df)
    if drop_duplicates and df.shape[1] > 1:
        df = df.drop_duplicates()
    duplicates_removed = rows_before - len(df)

    # 3. Encode target and validate classification classes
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

    # 4. Train / Val / Test split (70 / 15 / 15) BEFORE fitting any transformations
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

    # 5. Fit every feature transformation on train only
    pre = TabularPreprocessor().fit(X_train_df)
    pre.classes_ = list(le_target.classes_)
    X_train = pre.transform(X_train_df)
    X_val   = pre.transform(X_val_df)
    X_test  = pre.transform(X_test_df)
    feature_names = list(pre.feature_names_)

    # 6. Optional SMOTE on training data only (supports True, False, or 'auto')
    rows_before_smote = len(X_train)
    should_smote = False
    if isinstance(use_smote, str) and use_smote.lower() == 'auto':
        should_smote = auto_smote_applies(y_train)
    elif bool(use_smote) is True:
        should_smote = True

    if should_smote:
        try:
            from imblearn.over_sampling import SMOTE
            min_count = pd.Series(y_train).value_counts().min()
            k_neighbors = min(SMOTE_NEIGHBORS, max(1, min_count - 1))
            if min_count > 1:
                smote = SMOTE(k_neighbors=k_neighbors, random_state=random_state)
                X_train, y_train = smote.fit_resample(X_train, y_train)
        except ImportError:
            print("[Preprocessor] imbalanced-learn not installed. Skipping SMOTE.")
        except Exception as e:
            print(f"[Preprocessor] SMOTE skipped: {e}")

    y_train = np.array(y_train, dtype=int)
    y_val   = np.array(y_val, dtype=int)
    y_test  = np.array(y_test, dtype=int)

    pre.report_ = {
        'dropped_id_columns': [str(c) for c in id_columns],
        'duplicate_rows_removed': int(duplicates_removed),
        'numeric_text_columns': [str(c) for c in pre.numeric_text_],
        'smote_applied': len(X_train) > rows_before_smote,
    }

    result = (X_train, X_val, X_test, y_train, y_val, y_test, num_classes, feature_names)
    return result + (pre,) if return_preprocessor else result
