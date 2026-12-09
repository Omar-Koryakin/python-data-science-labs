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


from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

_X, _y = make_moons(n_samples=300, noise=0.35, random_state=2)
_Xtr, _Xte, _ytr, _yte = train_test_split(_X, _y, test_size=0.3, random_state=0)
_n = len(_Xtr)
_rng = np.random.default_rng(7)
_sets = [_rng.integers(0, _n, size=_n) for _ in range(15)]
_trees = [DecisionTreeClassifier(random_state=0).fit(_Xtr[r], _ytr[r]) for r in _sets]
_pred = np.array([t.predict(_Xte) for t in _trees])
_vote = (_pred.mean(axis=0) >= 0.5).astype(int)
_vote5 = (_pred[:5].mean(axis=0) >= 0.5).astype(int)

_EXPECT = {
    1: ([len(np.unique(r)) for r in _sets], "Use rng = np.random.default_rng(7) and rng.integers(0, n_train, size=n_train) fifteen times, then count len(np.unique(rows)) for each set."),
    2: (round(float(_trees[0].score(_Xte, _yte)), 3), "Train DecisionTreeClassifier(random_state=0) on X_train[rows] and y_train[rows] for each set, then call trees[0].score(X_test, y_test)."),
    3: ((15, len(_yte)), "One row per tree and one column per test point: 15 rows."),
    4: (round(float((_vote == _yte).mean()), 3), "predictions.mean(axis=0) >= 0.5 gives the vote; compare it with y_test and take the mean."),
    5: (round(float((_pred == _yte).mean()), 3), "Compare every row of predictions with y_test and take the mean of the whole table."),
    6: (round(float((_vote5 == _yte).mean()), 3), "Same vote as before, but use only predictions[:5]."),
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
