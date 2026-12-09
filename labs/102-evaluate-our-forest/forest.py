"""A small random forest made of scikit-learn decision trees, like the one built in the lessons."""
import numpy as np
from sklearn.tree import DecisionTreeClassifier


class MyRandomForest:
    def __init__(self, n_estimators=10, max_depth=None, max_features=0.5):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.trees, self.cols, self.oob = [], [], []

    def fit(self, X, y):
        n_train, n_features = X.shape
        self.trees, self.cols, self.oob = [], [], []
        for _ in range(self.n_estimators):
            rows = np.random.choice(n_train, size=n_train, replace=True)
            cols = np.random.permutation(n_features)[:int(self.max_features * n_features)]
            tree = DecisionTreeClassifier(max_depth=self.max_depth, random_state=0)
            tree.fit(X[rows][:, cols], y[rows])
            self.trees.append(tree)
            self.cols.append(cols)
            self.oob.append(np.setdiff1d(np.arange(n_train), rows))
        return self

    def predict(self, X):
        votes = np.array([tree.predict(X[:, cols]) for tree, cols in zip(self.trees, self.cols)])
        return (votes.mean(axis=0) >= 0.5).astype(int)

    def oob_score(self, X, y):
        votes = [[] for _ in range(len(X))]
        for tree, cols, oob in zip(self.trees, self.cols, self.oob):
            for row, label in zip(oob, tree.predict(X[oob][:, cols])):
                votes[row].append(label)
        hits = [(np.mean(v) >= 0.5) == y[row] for row, v in enumerate(votes) if v]
        return float(np.mean(hits))
