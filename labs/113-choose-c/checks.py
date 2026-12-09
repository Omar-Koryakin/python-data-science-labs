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
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.svm import SVC

_X, _y = make_moons(n_samples=200, noise=0.3, random_state=5)
_Xtr, _Xte, _ytr, _yte = train_test_split(_X, _y, test_size=0.3, random_state=0)
_cs = [0.01, 0.1, 1, 10, 100]
_cv = {C: round(float(cross_val_score(SVC(kernel="rbf", C=C), _Xtr, _ytr, cv=5).mean()), 3) for C in _cs}
_bests = [C for C, a in _cv.items() if a == max(_cv.values())]
_final = {C: round(float(SVC(kernel="rbf", C=C).fit(_Xtr, _ytr).score(_Xte, _yte)), 3) for C in _bests}


def _ok_best(answer):
    try:
        return any(abs(float(answer) - C) < 1e-9 for C in _bests), ""
    except Exception:
        return False, "Give one of the values of c_values."


def _ok_test(answer):
    try:
        return any(abs(float(answer) - a) <= 0.006 for a in _final.values()), ""
    except Exception:
        return False, "Give the accuracy as a number such as 0.9."


_EXPECT = {
    1: (_cv[1], "cross_val_score(SVC(kernel=\"rbf\", C=1), X_train, y_train, cv=5) gives five numbers; take their mean."),
    2: (_cv, "Loop over c_values and take the mean of cross_val_score(SVC(kernel=\"rbf\", C=C), X_train, y_train, cv=5)."),
    3: (_ok_best, "max(answer_2, key=answer_2.get) gives the key with the highest value."),
    4: (_ok_test, "Fit SVC(kernel=\"rbf\", C=answer_3) on X_train, y_train, then .score(X_test, y_test)."),
    5: ({C: len(SVC(kernel="rbf", C=C).fit(_Xtr, _ytr).support_vectors_) for C in [0.01, 100]}, "len(model.support_vectors_) for each of the two models, fitted on X_train, y_train."),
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
