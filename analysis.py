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


def random_guessing_baseline(y_train, y_test, random_state=42):
    counts = pd.Series(y_train).value_counts(normalize=True)
    rng = np.random.RandomState(random_state)
    preds = rng.choice(counts.index, size=len(y_test), p=counts.values)
    return float(np.mean(preds == y_test))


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


def plot_decision_boundaries(model, X, y, feature_indices, feature_names, path='results/decision_boundaries.png'):
    # Select two features for 2D plot
    X_subset = X[:, feature_indices]

    # Train a temporary model on just these two features for visualization
    tmp_model = DecisionTreeClassifier(max_depth=3)
    tmp_model.fit(X_subset, y)

    x_min, x_max = X_subset[:, 0].min() - 5, X_subset[:, 0].max() + 5
    y_min, y_max = X_subset[:, 1].min() - 5, X_subset[:, 1].max() + 5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 1),
                         np.arange(y_min, y_max, 1))

    Z = tmp_model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(10, 6))
    plt.contourf(xx, yy, Z, alpha=0.4, cmap='RdYlBu')
    plt.scatter(X_subset[:, 0], X_subset[:, 1], c=y, s=20, edgecolor='k', cmap='RdYlBu')
    plt.xlabel(feature_names[feature_indices[0]])
    plt.ylabel(feature_names[feature_indices[1]])
    plt.title('Decision Boundaries (2D Projection)')
    plt.savefig(path)
    plt.close()


def experiment_max_depth(X_train, y_train, X_test, y_test, path='results/depth_comparison.png'):
    depths = range(1, 11)
    train_accs = []
    test_accs = []

    for d in depths:
        m = DecisionTreeClassifier(max_depth=d)
        m.fit(X_train, y_train)

        train_acc = np.mean(m.predict(X_train) == y_train)
        test_acc = np.mean(m.predict(X_test) == y_test)

        train_accs.append(train_acc)
        test_accs.append(test_acc)

    plt.figure(figsize=(10, 6))
    plt.plot(depths, train_accs, label='Train Accuracy', marker='o')
    plt.plot(depths, test_accs, label='Test Accuracy', marker='s')
    plt.xlabel('Max Depth')
    plt.ylabel('Accuracy')
    plt.title('Effect of Max Depth on Accuracy')
    plt.legend()
    plt.grid(True)
    plt.savefig(path)
    plt.close()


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
    random_baseline_accuracy = random_guessing_baseline(y_train, y_test)
    class_counts, max_ratio = class_distribution_summary(y_train)

    with open('results/tree_summary.txt', 'w', encoding='utf-8') as f:
        f.write(model.describe(feature_names))

    save_tree_visualization(model, feature_names)

    # Bonus: Decision Boundaries
    math_idx = feature_names.index('math score')
    reading_idx = feature_names.index('reading score')
    plot_decision_boundaries(model, X_train, y_train, [math_idx, reading_idx], feature_names)

    # Bonus: Depth Experiment
    experiment_max_depth(X_train, y_train, X_test, y_test)

    print('Train size:', len(train_df))
    print('Test size:', len(test_df))
    print('Class distribution (train):', class_counts)
    print('Entropy(train):', round(entropy(y_train), 4))
    print('Gini(train):', round(gini(y_train), 4))
    print('Model accuracy:', round(accuracy, 4))
    print('Baseline (Majority Class) accuracy:', round(baseline_accuracy, 4))
    print('Baseline (Random Guessing) accuracy:', round(random_baseline_accuracy, 4))
    print('Baseline majority class:', majority)
    print('Class imbalance ratio:', round(max_ratio, 4))
    print('Confusion matrix:\n', cm)
    print('\nTree summary saved to results/tree_summary.txt')
    print('Visualization saved to results/tree_visualization.png')
