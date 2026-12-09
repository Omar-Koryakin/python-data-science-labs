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
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

_c = load_breast_cancer()
_Xtr, _Xte, _ytr, _yte = train_test_split(_c.data, _c.target, test_size=0.3, random_state=0)
_stump = DecisionTreeClassifier(max_depth=1, random_state=0).fit(_Xtr, _ytr)
_ada = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1, random_state=0), n_estimators=50, random_state=0).fit(_Xtr, _ytr)
_staged = list(_ada.staged_score(_Xte, _yte))


def _a(e):
    return 0.5 * np.log((1 - e) / e)


def _ok_alpha(fn):
    for e in [0.5, 0.2, 0.1, 0.4]:
        try:
            got = float(fn(e))
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        if abs(got - _a(e)) > 1e-6:
            return False, f"With error {e} the alpha should be 0.5 * ln((1 - {e}) / {e}) = {_a(e):.3f}, your function gives {got:.3f}."
    return True, ""


_w = np.full(10, 0.1)
_wr = np.array([False, False, True, False, False, False, True, False, False, False])
_nw = np.where(_wr, _w * np.exp(_a(0.2)), _w * np.exp(-_a(0.2)))
_nw = _nw / _nw.sum()

_EXPECT = {
    1: (_ok_alpha, "alpha = 0.5 * np.log((1 - error) / error)."),
    2: (0.2, "Add the weights of the two wrong samples: weights[wrong].sum()."),
    3: ([round(float(w), 4) for w in _nw], "Wrong samples: weight * np.exp(a). Right samples: weight * np.exp(-a). Then divide by the sum of the new weights."),
    4: (round(float(_stump.score(_Xte, _yte)), 3), "DecisionTreeClassifier(max_depth=1, random_state=0).fit(X_train, y_train), then .score(X_test, y_test)."),
    5: (round(float(_ada.score(_Xte, _yte)), 3), "AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1, random_state=0), n_estimators=50, random_state=0), fit, then .score(X_test, y_test)."),
    6: ({k: round(float(_staged[k - 1]), 3) for k in [1, 10, 50]}, "list(ada.staged_score(X_test, y_test)) has one accuracy per stump: stump 1 is the item at position 0."),
    7: (round(float(_a(_ada.estimator_errors_[0])), 3), "Call alpha(ada.estimator_errors_[0]) and round to 3 decimals."),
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
