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


from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils import shuffle

_i = load_iris()
_X, _y = shuffle(_i.data[:, [0, 1]], _i.target, random_state=0)
_Xtr, _ytr, _Xte, _yte = _X[:100], _y[:100], _X[100:], _y[100:]
_sc = StandardScaler().fit(_Xtr)
_A, _B = _sc.transform(_Xtr), _sc.transform(_Xte)
_svc = SVC(C=0.5, kernel="linear").fit(_A, _ytr)
_combos = [("linear", 0.01), ("linear", 10), ("poly", 20), ("rbf", 20)]
_res = {kc: round(float(SVC(kernel=kc[0], C=kc[1]).fit(_A, _ytr).score(_B, _yte)), 3) for kc in _combos}


def _ok_best(answer):
    try:
        k, c = answer
        return any(k == kc[0] and abs(float(c) - kc[1]) < 1e-9 and a == max(_res.values()) for kc, a in _res.items()), ""
    except Exception:
        return False, "Give a pair such as (\"rbf\", 20)."


_EXPECT = {
    1: ([100, 50], "shuffle first, then X[:100] and X[100:]: 100 flowers train, 50 test."),
    2: ([round(float(m), 2) for m in _sc.mean_], "StandardScaler().fit(X_train).mean_ holds the mean of each column."),
    3: (round(float(_svc.score(_B, _yte)), 3), "SVC(C=0.5, kernel=\"linear\").fit(X_train_s, y_train), then .score(X_test_s, y_test)."),
    4: (_svc.n_support_.tolist(), "svc.n_support_.tolist() gives one number per class."),
    5: (_res, "Loop over the four pairs, fit SVC(kernel=kernel, C=C) on X_train_s, y_train and score on X_test_s, y_test."),
    6: (_ok_best, "max(answer_5, key=answer_5.get) gives the key with the highest value."),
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
