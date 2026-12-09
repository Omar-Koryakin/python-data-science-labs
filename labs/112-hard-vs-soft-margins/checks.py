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


from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

_X, _y = make_blobs(n_samples=120, centers=[(-1, -1), (1, 1)], cluster_std=1.1, random_state=3)
_Xtr, _Xte, _ytr, _yte = train_test_split(_X, _y, test_size=0.3, random_state=0)


def _m(model):
    return round(float(2 / np.linalg.norm(model.coef_[0])), 3)


_fits = {C: SVC(kernel="linear", C=C).fit(_Xtr, _ytr) for C in [0.01, 1, 100]}
_XC, _yC = make_blobs(n_samples=60, centers=[(-3, -3), (3, 3)], cluster_std=0.6, random_state=0)

_EXPECT = {
    1: ([round(float(2 / np.linalg.norm(w)), 3) for w in [[3, 4], [0.6, 0.8], [1, 0]]], "The length of [3, 4] is 5, so its margin is 2 / 5. Use np.linalg.norm(w) for each vector."),
    2: (_m(_fits[1]), "Fit SVC(kernel=\"linear\", C=1) and compute 2 / np.linalg.norm(svc.coef_[0])."),
    3: ({C: _m(m) for C, m in _fits.items()}, "Loop over [0.01, 1, 100], fit a linear SVC with that C, and compute 2 / np.linalg.norm(model.coef_[0])."),
    4: ({C: len(m.support_vectors_) for C, m in _fits.items()}, "len(model.support_vectors_) for each of the three models."),
    5: (_m(SVC(kernel="linear", C=1000000).fit(_XC, _yC)), "Fit SVC(kernel=\"linear\", C=1000000) on X_clean, y_clean and compute 2 / np.linalg.norm(coef_[0])."),
    6: ({C: round(float(SVC(kernel="linear", C=C).fit(_Xtr, _ytr).score(_Xte, _yte)), 3) for C in [0.01, 100]}, "Fit on X_train, y_train for each C and score on X_test, y_test."),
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
