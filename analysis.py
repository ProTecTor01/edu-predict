import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from model.decision_tree import DecisionTreeClassifier, feature_types_from_names
from utils.metrics import entropy, gini
from utils.preprocessing import prepare_train_test


DATA_PATH = 'data/StudentsPerformance.csv'
RESULTS_DIR = 'results'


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


def random_baseline(y_train, y_test, random_state=42):
    rng = np.random.RandomState(random_state)
    class_probs = pd.Series(y_train).value_counts(normalize=True).sort_index()
    labels = class_probs.index.to_numpy(dtype=int)
    probs = class_probs.to_numpy(dtype=float)
    preds = rng.choice(labels, size=len(y_test), p=probs)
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


def save_depth_comparison(train_df, test_df, feature_names, path='results/depth_comparison.png'):
    X_train = train_df[feature_names].to_numpy(dtype=float)
    y_train = train_df['final_grade'].to_numpy(dtype=int)
    X_test = test_df[feature_names].to_numpy(dtype=float)
    y_test = test_df['final_grade'].to_numpy(dtype=int)
    feature_types = feature_types_from_names(feature_names)
    rows = []

    for depth in range(1, 11):
        model = DecisionTreeClassifier(max_depth=depth, min_samples_split=2, feature_types=feature_types)
        model.fit(X_train, y_train)
        rows.append(
            {
                'max_depth': depth,
                'train_accuracy': float(np.mean(model.predict(X_train) == y_train)),
                'test_accuracy': float(np.mean(model.predict(X_test) == y_test)),
            }
        )

    results = pd.DataFrame(rows)
    results.to_csv('results/depth_comparison.csv', index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(results['max_depth'], results['train_accuracy'], marker='o', label='Train')
    ax.plot(results['max_depth'], results['test_accuracy'], marker='o', label='Test')
    ax.set_title('Decision Tree accuracy by max_depth')
    ax.set_xlabel('max_depth')
    ax.set_ylabel('accuracy')
    ax.set_ylim(0.6, 1.02)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return results


def save_decision_boundary(train_df, test_df, path='results/decision_boundary_math_reading.png'):
    features = ['math score', 'reading score']
    X_train = train_df[features].to_numpy(dtype=float)
    y_train = train_df['final_grade'].to_numpy(dtype=int)
    X_test = test_df[features].to_numpy(dtype=float)
    y_test = test_df['final_grade'].to_numpy(dtype=int)

    model = DecisionTreeClassifier(max_depth=4, min_samples_split=2, feature_types=['numerical', 'numerical'])
    model.fit(X_train, y_train)

    x_min, x_max = X_train[:, 0].min() - 2, X_train[:, 0].max() + 2
    y_min, y_max = X_train[:, 1].min() - 2, X_train[:, 1].max() + 2
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 250), np.linspace(y_min, y_max, 250))
    zz = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.contourf(xx, yy, zz, levels=[-0.5, 0.5, 1.5], alpha=0.25, colors=['#d95f5f', '#4c9f70'])
    scatter = ax.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap='RdYlGn', edgecolor='k', s=32)
    ax.set_title('Decision boundary: math score vs reading score')
    ax.set_xlabel('math score')
    ax.set_ylabel('reading score')
    ax.legend(*scatter.legend_elements(), title='final_grade')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    os.makedirs(RESULTS_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    train_df, test_df, feature_names, _ = prepare_train_test(df, test_size=0.2, random_state=42)

    X_train = train_df[feature_names].to_numpy(dtype=float)
    y_train = train_df['final_grade'].to_numpy(dtype=int)
    X_test = test_df[feature_names].to_numpy(dtype=float)
    y_test = test_df['final_grade'].to_numpy(dtype=int)

    feature_types = feature_types_from_names(feature_names)
    model = DecisionTreeClassifier(max_depth=5, min_samples_split=2, feature_types=feature_types)
    model.fit(X_train, y_train)
    accuracy, cm = evaluate_model(model, X_test, y_test)
    baseline_accuracy, majority = majority_baseline(y_train, y_test)
    random_accuracy = random_baseline(y_train, y_test, random_state=42)
    class_counts, max_ratio = class_distribution_summary(y_train)
    save_depth_comparison(train_df, test_df, feature_names)

    with open('results/tree_summary.txt', 'w', encoding='utf-8') as f:
        f.write(model.describe(feature_names))

    save_tree_visualization(model, feature_names)
    save_decision_boundary(train_df, test_df)

    pd.DataFrame(
        [
            {'model': 'decision_tree_depth_5', 'accuracy': accuracy},
            {'model': 'majority_baseline', 'accuracy': baseline_accuracy},
            {'model': 'random_baseline', 'accuracy': random_accuracy},
        ]
    ).to_csv('results/baseline_comparison.csv', index=False)

    print('Train size:', len(train_df))
    print('Test size:', len(test_df))
    print('Class distribution (train):', class_counts)
    print('Entropy(train):', round(entropy(y_train), 4))
    print('Gini(train):', round(gini(y_train), 4))
    print('Model accuracy:', round(accuracy, 4))
    print('Baseline accuracy:', round(baseline_accuracy, 4))
    print('Random baseline accuracy:', round(random_accuracy, 4))
    print('Baseline majority class:', majority)
    print('Class imbalance ratio:', round(max_ratio, 4))
    print('Confusion matrix:\n', cm)
    print('\nTree summary saved to results/tree_summary.txt')
    print('Visualization saved to results/tree_visualization.png')
    print('Depth comparison saved to results/depth_comparison.png')
    print('Decision boundary saved to results/decision_boundary_math_reading.png')
