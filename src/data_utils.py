"""
Utility functions for LendingClub preprocessing, feature engineering, and
dataset construction for both supervised learning and offline RL.
"""

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from d3rlpy.dataset import MDPDataset
except ImportError:  # d3rlpy is optional for users who only run EDA / DL
    MDPDataset = None


DEFAULT_STATUSES = {
    "Charged Off",
    "Default",
    "Late (31-120 days)",
    "Late (16-30 days)",
    "In Grace Period",
    "Does not meet the credit policy. Status:Charged Off",
}

PAID_STATUSES = {
    "Fully Paid",
    "Does not meet the credit policy. Status:Fully Paid",
}


def load_lendingclub(
    csv_path: str,
    feature_cols: List[str],
    n_rows: Optional[int] = None,
    sample_frac: Optional[float] = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Load a subset of the LendingClub file with the given columns.
    """
    usecols = list(set(feature_cols + ["loan_status"]))
    df = pd.read_csv(csv_path, usecols=usecols, nrows=n_rows, low_memory=False)

    if sample_frac:
        df = df.sample(frac=sample_frac, random_state=random_state)
    return df.reset_index(drop=True)


def label_status(loan_status: pd.Series) -> pd.Series:
    """
    Map LendingClub loan_status values to binary target.
    Returns NaN for statuses we do not keep in the binary framing.
    """
    def _map(value: str) -> Optional[int]:
        if value in DEFAULT_STATUSES:
            return 1
        if value in PAID_STATUSES:
            return 0
        return None

    return loan_status.apply(_map)


def _clean_percent(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.rstrip("%")
        .replace("nan", np.nan)
        .astype(float)
        / 100.0
    )


def _clean_emp_length(series: pd.Series) -> pd.Series:
    """
    Convert '10+ years', '2 years', '< 1 year', 'n/a' into numeric year count.
    """
    cleaned = (
        series.astype(str)
        .str.replace(" years", "", regex=False)
        .str.replace(" year", "", regex=False)
        .str.replace("+", "", regex=False)
        .str.replace("< 1", "0", regex=False)
        .str.replace("10", "10", regex=False)
        .replace("n/a", np.nan)
    )
    return cleaned.astype(float)


def preprocess_features(
    df: pd.DataFrame,
    numeric_features: List[str],
    categorical_features: List[str],
) -> Tuple[np.ndarray, ColumnTransformer]:
    """
    Clean domain-specific columns and fit a preprocessing pipeline.
    """
    df = df.copy()
    if "int_rate" in df.columns:
        df["int_rate"] = _clean_percent(df["int_rate"])
    if "revol_util" in df.columns:
        df["revol_util"] = _clean_percent(df["revol_util"])
    if "term" in df.columns:
        df["term_months"] = df["term"].astype(str).str.extract(r"(\\d+)").astype(float)
        if "term_months" not in numeric_features:
            numeric_features = numeric_features + ["term_months"]
    if "emp_length" in df.columns:
        df["emp_length_num"] = _clean_emp_length(df["emp_length"])
        if "emp_length_num" not in numeric_features:
            numeric_features = numeric_features + ["emp_length_num"]

    numeric_features = [c for c in numeric_features if c in df.columns]
    categorical_features = [c for c in categorical_features if c in df.columns]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )
    X = preprocessor.fit_transform(df[numeric_features + categorical_features])
    return X, preprocessor


def train_val_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
):
    """
    Split into train/val/test while preserving the test share.
    """
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    val_ratio = val_size / (1 - test_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=val_ratio, stratify=y_temp, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def make_reward(df: pd.DataFrame, y: np.ndarray) -> np.ndarray:
    """
    Compute reward for approving a loan, using int_rate as a decimal.
    """
    # Profit = principal * interest_rate; default loses principal.
    principal = df["loan_amnt"].astype(float).values
    rate = df["int_rate"].astype(float).values
    reward = np.where(y == 0, principal * rate, -principal)
    return reward


def build_offline_dataset(
    X: np.ndarray,
    df_raw: pd.DataFrame,
    y: np.ndarray,
    include_deny: bool = True,
):
    """
    Build an MDPDataset for offline RL.

    include_deny adds synthetic "deny" transitions with reward 0 so that the
    agent can learn the no-risk baseline action even though the raw dataset
    only contains approved loans.
    """
    if MDPDataset is None:
        raise ImportError("Install d3rlpy to construct the offline dataset.")

    approve_rewards = np.asarray(make_reward(df_raw, y), dtype=np.float32)
    approve_actions = np.ones_like(y, dtype=np.int64)
    terminals = np.ones_like(y, dtype=np.float32)

    observations = X.toarray().astype(np.float32) if hasattr(X, "toarray") else np.asarray(X, dtype=np.float32)
    obs_list = [observations]
    action_list = [approve_actions]
    reward_list = [approve_rewards]
    terminal_list = [terminals]

    if include_deny:
        obs_list.append(observations)
        action_list.append(np.zeros_like(approve_actions))
        reward_list.append(np.zeros_like(approve_rewards))
        terminal_list.append(np.ones_like(terminals))

    obs = np.concatenate(obs_list)
    act = np.concatenate(action_list)
    rew = np.concatenate(reward_list)
    ter = np.concatenate(terminal_list)
    return MDPDataset(obs, act, rew, ter)

