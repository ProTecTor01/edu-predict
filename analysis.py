import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from model.decision_tree import DecisionTreeClassifier
from utils.metrics import entropy, gini


DATA_PATH = 'data/StudentsPerformance.csv'
RESULTS_DIR = 'results'


def build_target(df):
    df = df.copy()
    df['final_grade'] = ((df['math score'] + df['reading score'] + df['writing score']) / 3 > 60).astype(int)
    return df


def label_encode(df):
    encoded = df.copy()
    categorical = ['gender', 'race/ethnicity', 'parental level of education', 'lunch', 'test preparation course']
    mappings = {}
    for col in categorical:
        unique = list(encoded[col].astype(str).unique())
        mapping = {value: idx for idx, value in enumerate(unique)}
        mappings[col] = mapping
        encoded[col] = encoded[col].astype(str).map(mapping)
    return encoded, mappings


def manual_split(df, test_size=0.2, random_state=42):
    rng = np.random.RandomState(random_state)
    indices = np.arange(len(df))
    rng.shuffle(indices)
    split = int(len(df) * (1 - test_size))
    train_idx = indices[:split]
    test_idx = indices[split:]
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    accuracy = float(np.mean(y_pred == y_test))
    cm = np.array([[0, 0], [0, 0]], dtype=int)
    for true, pred in zip(y_test, y_pred):
        cm[int(true), int(pred)] += 1
    return accuracy, cm


def majority_baseline(y_train, y_test):
    majority = int(pd.Series(y_train).value_counts().idxmax())
    preds = np.full(len(y_test), majority, dtype=int)
    return float(np.mean(preds == y_test)), majority


def class_distribution_summary(y):
    counts = pd.Series(y).value_counts().sort_index()
    return counts.to_dict(), float(counts.max() / counts.sum())


def save_tree_visualization(model, feature_names, path='results/tree_visualization.png'):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis('off')
    text = model.describe(feature_names)
    ax.text(0.02, 0.98, text, va='top', ha='left', family='monospace', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    os.makedirs(RESULTS_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    df = build_target(df)
    df_encoded, _ = label_encode(df)

    train_df, test_df = manual_split(df_encoded, test_size=0.2, random_state=42)

    feature_names = [col for col in df_encoded.columns if col != 'final_grade']
    X_train = train_df[feature_names].to_numpy(dtype=float)
    y_train = train_df['final_grade'].to_numpy(dtype=int)
    X_test = test_df[feature_names].to_numpy(dtype=float)
    y_test = test_df['final_grade'].to_numpy(dtype=int)

    model = DecisionTreeClassifier(max_depth=5, min_samples_split=2)
    model.fit(X_train, y_train)
    accuracy, cm = evaluate_model(model, X_test, y_test)
    baseline_accuracy, majority = majority_baseline(y_train, y_test)
    class_counts, max_ratio = class_distribution_summary(y_train)

    with open('results/tree_summary.txt', 'w', encoding='utf-8') as f:
        f.write(model.describe(feature_names))

    save_tree_visualization(model, feature_names)

    print('Train size:', len(train_df))
    print('Test size:', len(test_df))
    print('Class distribution (train):', class_counts)
    print('Entropy(train):', round(entropy(y_train), 4))
    print('Gini(train):', round(gini(y_train), 4))
    print('Model accuracy:', round(accuracy, 4))
    print('Baseline accuracy:', round(baseline_accuracy, 4))
    print('Baseline majority class:', majority)
    print('Class imbalance ratio:', round(max_ratio, 4))
    print('Confusion matrix:\n', cm)
    print('\nTree summary saved to results/tree_summary.txt')
    print('Visualization saved to results/tree_visualization.png')
