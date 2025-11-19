
# ==== Added for parquet-based datasets (CICIDS2017 / ToN-IoT) ====
import os, json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import json
from pathlib import Path


def load_dataset_parquet(name: str):
    """
    Load a dataset defined in configs/dataset_paths.json.
    Supports optional 'sample_frac' to downsample big datasets.
    Returns X_train, y_train, X_test, y_test as numpy arrays.
    """
    cfg_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "configs",
        "dataset_paths.json",
    )
    if not os.path.exists(cfg_path):
        cfg_path = os.path.join("configs", "dataset_paths.json")

    with open(cfg_path) as f:
        cfg = json.load(f)

    if name not in cfg:
        raise KeyError(f"Dataset '{name}' not found in {cfg_path}")

    entry = cfg[name]

    # Backwards compatibility: allow plain path string
    if isinstance(entry, str):
        paths = {"train": entry, "test": entry}
        sample_frac = 1.0
    else:
        paths = entry
        sample_frac = float(paths.get("sample_frac", 1.0))

    train_path = paths["train"]
    test_path = paths["test"]

    # Read parquet
    df_train = pd.read_parquet(train_path)
    df_test  = pd.read_parquet(test_path)

    # If train and test are the same file, we do our own split
    if train_path == test_path:
        df = df_train
        # Optional downsampling for huge datasets
        if sample_frac < 1.0:
            df = df.sample(frac=sample_frac, random_state=42)
        label_col = "Label" if "Label" in df.columns else df.columns[-1]
        train_df, test_df = train_test_split(
            df,
            test_size=0.25,
            random_state=42,
            stratify=df[label_col],
        )
    else:
        # Separate train/test files
        train_df, test_df = df_train, df_test
        label_col = "Label" if "Label" in train_df.columns else train_df.columns[-1]

        if sample_frac < 1.0:
            train_df = train_df.sample(frac=sample_frac, random_state=42)
            # for test we can optionally also downsample
            test_df = test_df.sample(frac=sample_frac, random_state=43)

    # Split features/labels
    X_train = train_df.drop(columns=[label_col]).values
    y_train = train_df[label_col].values
    X_test  = test_df.drop(columns=[label_col]).values
    y_test  = test_df[label_col].values

    # Encode labels
    le = LabelEncoder()
    y_train = le.fit_transform(y_train)
    y_test  = le.transform(y_test)

    # Standardize features
    sc = StandardScaler()
    X_train = sc.fit_transform(X_train)
    X_test  = sc.transform(X_test)

    # Use float32 to save memory
    X_train = X_train.astype(np.float32)
    X_test  = X_test.astype(np.float32)

    return X_train, y_train, X_test, y_test

