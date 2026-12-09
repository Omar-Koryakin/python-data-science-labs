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
from forest import MyRandomForest

_c = load_breast_cancer()
_Xtr, _Xte, _ytr, _yte = train_test_split(_c.data, _c.target, test_size=0.3, random_state=1)


def _fit(n_trees, share=0.5):
    np.random.seed(1)
    return MyRandomForest(n_estimators=n_trees, max_depth=4, max_features=share).fit(_Xtr, _ytr)


def _acc(model):
    return round(float((model.predict(_Xte) == _yte).mean()), 3)


_M10 = _fit(10)
_A = {n: _acc(_fit(n)) for n in [1, 5, 25]}
_O = {n: round(_fit(n).oob_score(_Xtr, _ytr), 3) for n in [1, 5, 25]}
_S = {s: _acc(_fit(25, s)) for s in [0.3, 0.6, 1.0]}
_best = [s for s, a in _S.items() if a == max(_S.values())]


def _ok_best(answer):
    try:
        return any(abs(float(answer) - s) < 1e-9 for s in _best), ""
    except Exception:
        return False, "Give one of the values 0.3, 0.6 or 1.0."


_EXPECT = {
    1: (_acc(_M10), "Write np.random.seed(1) first, fit MyRandomForest(n_estimators=10, max_depth=4, max_features=0.5) and compare my_forest.predict(X_test) with y_test."),
    2: (round(_M10.oob_score(_Xtr, _ytr), 3), "Call my_forest.oob_score(X_train, y_train) on the forest from step 1."),
    3: (_A, "Loop over [1, 5, 25]; write np.random.seed(1) before each fit; keep depth 4 and max_features 0.5."),
    4: (_O, "Same loop as before, but collect model.oob_score(X_train, y_train) instead of the test accuracy."),
    5: (_S, "Loop over [0.3, 0.6, 1.0] with 25 trees and depth 4; write np.random.seed(1) before each fit."),
    6: (_ok_best, "Use max(answer_5, key=answer_5.get) to find the key with the highest value."),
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
