"""The checks of this lab. Each one works out the right answer from the data itself, then compares it with yours."""
import numpy as np
import pandas as pd


class NotYet(AssertionError):
    """A check that is not passed yet: shown as one friendly line, without the long error printout."""


def _show_short(shell, etype, value, tb, tb_offset=None):
    print(str(value))
    return []


try:   # inside Jupyter: show a failed check as one line
    get_ipython().set_custom_exc((NotYet,), _show_short)  # noqa: F821
except Exception:
    pass


from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

_c = load_breast_cancer()
_Xtr, _Xte, _ytr, _yte = train_test_split(_c.data, _c.target, test_size=0.3, random_state=1)


def _ref_forest(n_estimators=9, max_depth=4, max_features=0.5, seed=3):
    rng = np.random.default_rng(seed)
    n, f = _Xtr.shape
    forest = {"trees": [], "rows": [], "cols": [], "oob": []}
    for _ in range(n_estimators):
        rows = rng.integers(0, n, size=n)
        cols = rng.permutation(f)[:int(max_features * f)]
        forest["trees"].append(DecisionTreeClassifier(max_depth=max_depth, random_state=0).fit(_Xtr[rows][:, cols], _ytr[rows]))
        forest["rows"].append(rows)
        forest["cols"].append(cols)
        forest["oob"].append(np.setdiff1d(np.arange(n), rows))
    return forest


def _ref_vote(forest, X):
    votes = np.array([t.predict(X[:, c]) for t, c in zip(forest["trees"], forest["cols"])])
    return (votes.mean(axis=0) >= 0.5).astype(int)


def _ref_oob(forest, X, y):
    votes = [[] for _ in range(len(X))]
    for t, c, o in zip(forest["trees"], forest["cols"], forest["oob"]):
        for row, label in zip(o, t.predict(X[o][:, c])):
            votes[row].append(label)
    return float(np.mean([(np.mean(v) >= 0.5) == y[r] for r, v in enumerate(votes) if v]))


def _ok_bootstrapping(fn):
    for n, f, mf in [(200, 10, 0.6), (150, 30, 0.5)]:
        try:
            out = fn(n, f, mf)
            rows, cols = out
            rows, cols = np.asarray(rows), np.asarray(cols)
        except Exception as error:
            return False, f"Your function stopped with: {error}. Return two things, the row numbers and the feature numbers."
        if rows.shape != (n,) or rows.min() < 0 or rows.max() >= n:
            return False, f"row_index needs {n} row numbers between 0 and {n - 1}."
        if len(np.unique(rows)) == n:
            return False, "Every row appears exactly once, so nothing is drawn with replacement."
        want = int(mf * f)
        if cols.shape != (want,) or len(np.unique(cols)) != want or cols.min() < 0 or cols.max() >= f:
            return False, f"col_index needs {want} different feature numbers between 0 and {f - 1}."
    return True, ""


def _ok_fit(fn):
    try:
        forest = fn(_Xtr, _ytr, n_estimators=7, max_depth=3, max_features=0.5)
        trees, rows, cols, oob = (forest[k] for k in ("trees", "rows", "cols", "oob"))
    except Exception as error:
        return False, f"Your function stopped with: {error}. Return a dictionary with the keys trees, rows, cols and oob."
    if not (len(trees) == len(rows) == len(cols) == len(oob) == 7):
        return False, "Every list needs one entry per tree: 7 trees here."
    n, f = _Xtr.shape
    for t, r, c, o in zip(trees, rows, cols, oob):
        if len(np.asarray(r)) != n or len(np.asarray(c)) != int(0.5 * f):
            return False, "Each tree needs n_train row numbers and int(max_features * n_features) feature numbers."
        if set(np.asarray(o).tolist()) != set(range(n)) - set(np.asarray(r).tolist()):
            return False, "The out-of-bag rows are the training rows that are not in the tree's bootstrapped rows."
        try:
            acc = float((t.predict(_Xtr[:, c]) == _ytr).mean())
        except Exception:
            return False, "Train every tree on X[rows][:, cols] and keep the trees in the list."
        if acc < 0.85:
            return False, "A tree should learn from its own rows: train it on X[rows][:, cols] and y[rows]."
    return True, ""


def _ok_predict(fn):
    forest = _ref_forest()
    try:
        got = np.asarray(fn(forest, _Xte))
    except Exception as error:
        return False, f"Your function stopped with: {error}."
    if got.shape != (len(_Xte),):
        return False, "Return one answer for every row of X."
    if not np.array_equal(got.astype(int), _ref_vote(forest, _Xte)):
        return False, "The answers do not match the majority vote. Each tree predicts X[:, cols]; average the votes and use 0.5 or more as 1."
    return True, ""


def _ok_oob(fn):
    forest = _ref_forest()
    try:
        got = float(fn(forest, _Xtr, _ytr))
    except Exception as error:
        return False, f"Your function stopped with: {error}."
    if abs(got - _ref_oob(forest, _Xtr, _ytr)) > 0.002:
        return False, "The score is not right yet. Use for each row only the trees that have it in their oob list."
    return True, ""


def _ok_test(answer):
    try:
        return 0.88 <= float(answer) <= 1.0, "A forest like this one should score between 0.88 and 1 on the test scans."
    except Exception:
        return False, "Give the accuracy as a number such as 0.95."


_EXPECT = {
    1: (_ok_bootstrapping, "np.random.choice(n_train, size=n_train, replace=True) for the rows, np.random.permutation(n_features)[:int(max_features * n_features)] for the features."),
    2: (_ok_fit, "Inside one loop: bootstrapping, fit a DecisionTreeClassifier on X[rows][:, cols], y[rows], then append to the four lists."),
    3: (_ok_predict, "Stack tree.predict(X[:, cols]) of every tree in an array, take the mean over the trees, and use >= 0.5."),
    4: (_ok_oob, "For each tree, predict X[oob][:, cols] and add the labels to the votes of those rows; then majority vote per row."),
    5: (_ok_test, "Compare predict_forest(forest, X_test) with y_test and take the mean."),
}


def _same(expected, answer, tol=0.006):
    """Compares an answer with the expected value; numbers get a small tolerance."""
    if isinstance(expected, dict):
        try:
            got = dict(answer)
        except Exception:
            return False
        return set(got) == set(expected) and all(_same(expected[k], got[k], tol) for k in expected)
    if isinstance(expected, (list, tuple)):
        try:
            got = answer.tolist() if hasattr(answer, "tolist") else list(answer)
            got = list(got)
        except TypeError:
            return False
        return len(got) == len(expected) and all(_same(e, g, tol) for e, g in zip(expected, got))
    if isinstance(expected, np.ndarray):
        try:
            got = np.asarray(answer, dtype=float)
        except Exception:
            return False
        return got.shape == expected.shape and bool(np.allclose(got, expected, atol=1e-6))
    if isinstance(expected, (bool, np.bool_)):
        return isinstance(answer, (bool, np.bool_)) and bool(answer) == bool(expected)
    if isinstance(expected, str):
        return isinstance(answer, str) and answer.strip().lower() == expected.lower()
    if isinstance(answer, (str, bytes)) or answer is None or isinstance(answer, (bool, np.bool_)):
        return False
    try:
        return abs(float(answer) - float(expected)) <= (tol if isinstance(expected, (float, np.floating)) else 0)
    except Exception:
        return False


def check(number, answer):
    expected, hint = _EXPECT[number]
    if answer is None:
        raise NotYet(f"Question {number}: no answer yet. {hint}")
    if callable(expected):
        ok, message = expected(answer)
        if not ok:
            raise NotYet(f"Question {number}: not yet. {message or hint} {hint if message else ''}".strip())
    elif not _same(expected, answer):
        raise NotYet(f"Question {number}: not yet. {hint}")
    print(f"Question {number}: Correct.")
