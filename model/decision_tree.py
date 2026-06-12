import numpy as np
from collections import Counter

from utils.metrics import entropy, information_gain


class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value


class DecisionTreeClassifier:
    def __init__(self, max_depth=5, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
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
            thresholds = self._candidate_thresholds(X[:, feature])
            for threshold in thresholds:
                left_mask = X[:, feature] <= threshold
                right_mask = ~left_mask
                if np.all(left_mask) or np.all(right_mask):
                    continue

                gain = information_gain(y, y[left_mask], y[right_mask])
                if gain > best_gain:
                    best_gain = gain
                    best_split = (feature, threshold, left_mask, right_mask)

        if best_split is None or best_gain <= 1e-9:
            return Node(value=self._majority_class(y))

        feature, threshold, left_mask, right_mask = best_split
        left = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right = self._build_tree(X[right_mask], y[right_mask], depth + 1)
        return Node(feature=feature, threshold=threshold, left=left, right=right)

    def _candidate_thresholds(self, values):
        unique = np.unique(values)
        if len(unique) < 2:
            return []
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
        if x[node.feature] <= node.threshold:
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
        lines.append(f"{indent}if {name} <= {node.threshold:.2f}:")
        self._describe_node(node.left, depth + 1, lines, feature_names)
        lines.append(f"{indent}else:")
        self._describe_node(node.right, depth + 1, lines, feature_names)


if __name__ == "__main__":
    import argparse
    import pandas as pd

    parser = argparse.ArgumentParser(description="Decision Tree Classifier CLI")
    parser.add_argument("--train", type=str, required=True, help="Path to the training CSV file")
    parser.add_argument("--max_depth", type=int, default=5, help="Maximum depth of the tree")
    args = parser.parse_args()

    # Minimal preprocessing for CLI usage
    df = pd.read_csv(args.train)

    # Target construction
    df['final_grade'] = ((df['math score'] + df['reading score'] + df['writing score']) / 3 > 60).astype(int)

    # Categorical encoding
    categorical = ['gender', 'race/ethnicity', 'parental level of education', 'lunch', 'test preparation course']
    for col in categorical:
        unique = sorted(df[col].unique())
        mapping = {val: i for i, val in enumerate(unique)}
        df[col] = df[col].map(mapping)

    feature_names = [c for c in df.columns if c != 'final_grade']
    X = df[feature_names].to_numpy(dtype=float)
    y = df['final_grade'].to_numpy(dtype=int)

    # Simple 80/20 split for demo purposes in CLI
    split_idx = int(len(df) * 0.8)
    # Using fixed seed for reproducibility as per requirements
    indices = np.arange(len(df))
    np.random.seed(42)
    np.random.shuffle(indices)

    train_idx = indices[:split_idx]
    test_idx = indices[split_idx:]

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    model = DecisionTreeClassifier(max_depth=args.max_depth)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = np.mean(y_pred == y_test)

    print(f"Accuracy on test set: {accuracy * 100:.0f}%")
