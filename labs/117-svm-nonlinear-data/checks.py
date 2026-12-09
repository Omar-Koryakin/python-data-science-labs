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


from sklearn.svm import SVC
from sklearn.utils import shuffle

_r = np.random.RandomState(2)
_X = _r.randn(300, 2)
_y = np.where(np.logical_xor(_X[:, 0] > 0, _X[:, 1] > 0), 1, 0)
_X, _y = shuffle(_X, _y, random_state=0)
_Xtr, _ytr, _Xte, _yte = _X[:200], _y[:200], _X[200:], _y[200:]
_m = {"linear 0.1": SVC(kernel="linear", C=0.1), "linear 10": SVC(kernel="linear", C=10), "poly 20": SVC(kernel="poly", C=20), "rbf 1": SVC(kernel="rbf", C=1)}
_wig = SVC(kernel="rbf", C=5, gamma=50).fit(_Xtr, _ytr)

_EXPECT = {
    1: (int(_y.sum()), "y holds 0 and 1, so y.sum() counts the ones."),
    2: ({n: round(float(m.fit(_Xtr, _ytr).score(_Xte, _yte)), 3) for n, m in _m.items()}, "Fit each model on X_train, y_train and score it on X_test, y_test."),
    3: ({(C, g): round(float(SVC(kernel="rbf", C=C, gamma=g).fit(_Xtr, _ytr).score(_Xte, _yte)), 3) for C, g in [(0.5, 0.5), (0.5, 5), (5, 0.5), (5, 5)]}, "Fit SVC(kernel=\"rbf\", C=C, gamma=g) on X_train, y_train for each pair and score on X_test, y_test."),
    4: (round(float(_wig.score(_Xtr, _ytr)), 3), "Fit SVC(kernel=\"rbf\", C=5, gamma=50) and score it on X_train, y_train."),
    5: (round(float(_wig.score(_Xte, _yte)), 3), "The same model, scored on X_test, y_test."),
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
