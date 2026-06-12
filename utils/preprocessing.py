import numpy as np


CATEGORICAL_COLUMNS = [
    "gender",
    "race/ethnicity",
    "parental level of education",
    "lunch",
    "test preparation course",
]


def build_target(df):
    df = df.copy()
    scores = df[["math score", "reading score", "writing score"]].mean(axis=1)
    df["final_grade"] = (scores > 60).astype(int)
    return df


def manual_split(df, test_size=0.2, random_state=42):
    rng = np.random.RandomState(random_state)
    indices = np.arange(len(df))
    rng.shuffle(indices)
    split = int(len(df) * (1 - test_size))
    train_idx = indices[:split]
    test_idx = indices[split:]
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


def fit_label_encoders(train_df, categorical_columns=None):
    categorical_columns = categorical_columns or CATEGORICAL_COLUMNS
    mappings = {}
    for col in categorical_columns:
        values = sorted(train_df[col].astype(str).unique().tolist())
        mappings[col] = {value: idx for idx, value in enumerate(values)}
    return mappings


def apply_label_encoders(df, mappings):
    encoded = df.copy()
    for col, mapping in mappings.items():
        fallback = len(mapping)
        encoded[col] = encoded[col].astype(str).map(mapping).fillna(fallback).astype(int)
    return encoded


def prepare_train_test(df, test_size=0.2, random_state=42):
    df = build_target(df)
    train_df, test_df = manual_split(df, test_size=test_size, random_state=random_state)
    mappings = fit_label_encoders(train_df)
    train_encoded = apply_label_encoders(train_df, mappings)
    test_encoded = apply_label_encoders(test_df, mappings)
    feature_names = [col for col in train_encoded.columns if col != "final_grade"]
    return train_encoded, test_encoded, feature_names, mappings
