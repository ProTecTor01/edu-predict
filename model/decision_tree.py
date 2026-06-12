import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.metrics import entropy, information_gain
from utils.preprocessing import CATEGORICAL_COLUMNS, prepare_train_test


class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None, split_type='numerical'):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
        self.split_type = split_type


class DecisionTreeClassifier:
    def __init__(self, max_depth=5, min_samples_split=2, feature_types=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.feature_types = feature_types
        self.root = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        if self.feature_types is None:
            self.feature_types = ['numerical'] * X.shape[1]
        self.root = self._build_tree(X, y, depth=0)
        return self

    def _build_tree(self, X, y, depth):
        n_samples, n_features = X.shape
        classes = np.unique(y)

        if len(classes) == 1 or depth >= self.max_depth or n_samples < self.min_samples_split:
            return Node(value=self._majority_class(y))

        best_gain = 0.0
        best_split = None

        for feature in range(n_features):
            split_type = self.feature_types[feature]
            thresholds = self._candidate_splits(X[:, feature], split_type)
            for threshold in thresholds:
                if split_type == 'categorical':
                    left_mask = X[:, feature] == threshold
                else:
                    left_mask = X[:, feature] <= threshold
                right_mask = ~left_mask
                if np.all(left_mask) or np.all(right_mask):
                    continue

                gain = information_gain(y, y[left_mask], y[right_mask])
                if gain > best_gain:
                    best_gain = gain
                    best_split = (feature, threshold, split_type, left_mask, right_mask)

        if best_split is None or best_gain <= 1e-9:
            return Node(value=self._majority_class(y))

        feature, threshold, split_type, left_mask, right_mask = best_split
        left = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right = self._build_tree(X[right_mask], y[right_mask], depth + 1)
        return Node(feature=feature, threshold=threshold, left=left, right=right, split_type=split_type)

    def _candidate_splits(self, values, split_type):
        unique = np.unique(values)
        if len(unique) < 2:
            return []
        if split_type == 'categorical':
            return unique.tolist()
        thresholds = (unique[:-1] + unique[1:]) / 2.0
        return thresholds.tolist()

    def _majority_class(self, y):
        return int(Counter(y).most_common(1)[0][0])

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_one(x, self.root) for x in X])

    def _predict_one(self, x, node):
        if node.value is not None:
            return node.value
        if node.split_type == 'categorical':
            goes_left = x[node.feature] == node.threshold
        else:
            goes_left = x[node.feature] <= node.threshold
        if goes_left:
            return self._predict_one(x, node.left)
        return self._predict_one(x, node.right)

    def describe(self, feature_names=None):
        lines = []
        self._describe_node(self.root, 0, lines, feature_names)
        return "\n".join(lines)

    def _describe_node(self, node, depth, lines, feature_names):
        indent = "  " * depth
        if node.value is not None:
            lines.append(f"{indent}Leaf -> class {node.value}")
            return
        name = feature_names[node.feature] if feature_names else f"X[{node.feature}]"
        if node.split_type == 'categorical':
            lines.append(f"{indent}if {name} == {node.threshold:.0f}:")
        else:
            lines.append(f"{indent}if {name} <= {node.threshold:.2f}:")
        self._describe_node(node.left, depth + 1, lines, feature_names)
        lines.append(f"{indent}else:")
        self._describe_node(node.right, depth + 1, lines, feature_names)


def accuracy_score(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def confusion_matrix(y_true, y_pred):
    matrix = np.zeros((2, 2), dtype=int)
    for true, pred in zip(y_true, y_pred):
        matrix[int(true), int(pred)] += 1
    return matrix


def feature_types_from_names(feature_names):
    return ['categorical' if name in CATEGORICAL_COLUMNS else 'numerical' for name in feature_names]


def run_cli():
    parser = argparse.ArgumentParser(description='Train a custom Decision Tree on StudentsPerformance.csv.')
    parser.add_argument('--train', required=True, help='Path to StudentsPerformance.csv')
    parser.add_argument('--max_depth', type=int, default=5)
    parser.add_argument('--min_samples_split', type=int, default=2)
    args = parser.parse_args()

    df = pd.read_csv(args.train)
    train_df, test_df, feature_names, _ = prepare_train_test(df, test_size=0.2, random_state=42)
    feature_types = feature_types_from_names(feature_names)

    X_train = train_df[feature_names].to_numpy(dtype=float)
    y_train = train_df['final_grade'].to_numpy(dtype=int)
    X_test = test_df[feature_names].to_numpy(dtype=float)
    y_test = test_df['final_grade'].to_numpy(dtype=int)

    model = DecisionTreeClassifier(
        max_depth=args.max_depth,
        min_samples_split=args.min_samples_split,
        feature_types=feature_types,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    majority = int(pd.Series(y_train).value_counts().idxmax())
    baseline = np.full(len(y_test), majority, dtype=int)
    accuracy = accuracy_score(y_test, y_pred)
    baseline_accuracy = accuracy_score(y_test, baseline)

    print(f'Accuracy on test set: {accuracy:.2%}')
    print(f'Baseline accuracy: {baseline_accuracy:.2%}')
    print('Confusion matrix:')
    print(confusion_matrix(y_test, y_pred))
    print('\nTree structure:')
    print(model.describe(feature_names))


if __name__ == '__main__':
    run_cli()
