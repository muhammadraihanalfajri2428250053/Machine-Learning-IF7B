import numpy as np


class Node:
    """Simpul cabang keputusan atau daun pada Decision Tree."""

    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature        # Indeks fitur pemecah cabang
        self.threshold = threshold    # Nilai ambang batas pemecah
        self.left = left              # Sub-pohon kiri (nilai <= threshold)
        self.right = right            # Sub-pohon kanan (nilai > threshold)
        self.value = value            # Label kelas jika simpul adalah daun (0 atau 1)


class DecisionTree:
    """Implementasi CART Decision Tree dengan kriteria Gini Impurity."""

    def __init__(self, max_depth=10, min_samples_split=5, min_samples_leaf=2, max_features=None, rng=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.rng = rng if rng is not None else np.random.default_rng(42)
        self.root = None
        self.feature_importances_ = None

    def _gini_impurity(self, y):
        n = len(y)
        if n == 0:
            return 0.0
        p1 = np.sum(y == 1) / n
        p0 = 1.0 - p1
        return 1.0 - (p0 ** 2 + p1 ** 2)

    def _best_split(self, X, y, feature_indices):
        best_gain = -1.0
        best_feature = None
        best_threshold = None

        n_samples = len(y)
        parent_gini = self._gini_impurity(y)

        for feat_idx in feature_indices:
            col_values = X[:, feat_idx]
            unique_vals = np.unique(col_values)
            if len(unique_vals) <= 1:
                continue

            if len(unique_vals) > 25:
                thresholds = np.percentile(col_values, np.linspace(5, 95, 25))
            else:
                thresholds = (unique_vals[:-1] + unique_vals[1:]) / 2.0

            for thresh in thresholds:
                left_mask = col_values <= thresh
                n_left = int(np.sum(left_mask))
                n_right = n_samples - n_left

                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue

                gini_left = self._gini_impurity(y[left_mask])
                gini_right = self._gini_impurity(y[~left_mask])
                weighted_gini = (n_left / n_samples) * gini_left + (n_right / n_samples) * gini_right
                gain = parent_gini - weighted_gini

                if gain > best_gain:
                    best_gain = gain
                    best_feature = feat_idx
                    best_threshold = thresh

        return best_feature, best_threshold, best_gain

    def _build_tree(self, X, y, depth=0):
        n_samples, n_features = X.shape
        n_classes = len(np.unique(y))

        if depth >= self.max_depth or n_classes == 1 or n_samples < self.min_samples_split:
            majority_class = int(np.sum(y == 1) >= np.sum(y == 0))
            return Node(value=majority_class)

        feat_indices = self.rng.choice(n_features, size=self.max_features, replace=False)
        best_feat, best_thresh, best_gain = self._best_split(X, y, feat_indices)

        if best_feat is None or best_gain <= 0:
            majority_class = int(np.sum(y == 1) >= np.sum(y == 0))
            return Node(value=majority_class)

        self.feature_importances_[best_feat] += best_gain * n_samples

        left_mask = X[:, best_feat] <= best_thresh
        left_subtree = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_subtree = self._build_tree(X[~left_mask], y[~left_mask], depth + 1)

        return Node(
            feature=best_feat,
            threshold=best_thresh,
            left=left_subtree,
            right=right_subtree,
        )

    def fit(self, X, y):
        n_features = X.shape[1]
        self.max_features = self.max_features or max(1, int(np.sqrt(n_features)))
        self.feature_importances_ = np.zeros(n_features, dtype=float)
        self.root = self._build_tree(X, y, depth=0)

        total_importance = np.sum(self.feature_importances_)
        if total_importance > 0:
            self.feature_importances_ /= total_importance

    def _predict_sample(self, x, node):
        if node.value is not None:
            return node.value
        if x[node.feature] <= node.threshold:
            return self._predict_sample(x, node.left)
        return self._predict_sample(x, node.right)

    def predict(self, X):
        return np.array([self._predict_sample(x, self.root) for x in X], dtype=int)


class RandomForest:
    """Model Ensemble Random Forest dengan Bootstrap Aggregating dan Majority Voting."""

    def __init__(self, n_estimators=150, max_depth=10, min_samples_split=5, min_samples_leaf=2, random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.trees = []
        self.feature_importances_ = None

    def fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        self.trees = []
        n_samples, n_features = X.shape
        max_feats = max(1, int(np.sqrt(n_features)))
        importances_sum = np.zeros(n_features, dtype=float)

        for _ in range(self.n_estimators):
            bootstrap_idx = rng.choice(n_samples, size=n_samples, replace=True)
            X_boot = X[bootstrap_idx]
            y_boot = y[bootstrap_idx]

            tree = DecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=max_feats,
                rng=rng,
            )
            tree.fit(X_boot, y_boot)
            self.trees.append(tree)
            importances_sum += tree.feature_importances_

        self.feature_importances_ = importances_sum / self.n_estimators

    def predict_proba(self, X):
        tree_votes = np.array([tree.predict(X) for tree in self.trees])
        prob_1 = np.mean(tree_votes == 1, axis=0)
        prob_0 = 1.0 - prob_1
        return np.column_stack([prob_0, prob_1])

    def predict(self, X, threshold=0.5):
        prob_1 = self.predict_proba(X)[:, 1]
        return (prob_1 >= threshold).astype(int)