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


from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, train_test_split

_w = load_wine()
_Xtr, _Xte, _ytr, _yte = train_test_split(_w.data, _w.target, test_size=0.3, random_state=0)
_f = RandomForestClassifier(n_estimators=100, oob_score=True, random_state=0).fit(_Xtr, _ytr)
_grid = {"n_estimators": [10, 50], "max_depth": [2, None], "max_features": ["sqrt", 0.9]}
_s = GridSearchCV(RandomForestClassifier(random_state=0), _grid, cv=3).fit(_Xtr, _ytr)
_small = RandomForestClassifier(n_estimators=100, max_samples=0.5, oob_score=True, random_state=0).fit(_Xtr, _ytr)


def _ok_params(answer):
    try:
        got = dict(answer)
    except Exception:
        return False, "Give the dictionary search.best_params_."
    return got == _s.best_params_, ""


_EXPECT = {
    1: (round(float(_f.oob_score_), 3), "Fit RandomForestClassifier(n_estimators=100, oob_score=True, random_state=0) and read forest.oob_score_."),
    2: (30, "After n_estimators is set to 30 and fit is called again, len(grow.estimators_) is 30."),
    3: (_ok_params, "GridSearchCV(RandomForestClassifier(random_state=0), param_grid, cv=3).fit(X_train, y_train), then .best_params_."),
    4: (round(float(_s.best_score_), 3), "Read search.best_score_ after the fit."),
    5: (round(float(_small.oob_score_), 3), "Use max_samples=0.5 together with oob_score=True and random_state=0, then read oob_score_."),
    6: (round(float(_s.best_estimator_.score(_Xte, _yte)), 3), "search.best_estimator_.score(X_test, y_test)."),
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
