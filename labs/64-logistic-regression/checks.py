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

from sklearn.linear_model import LogisticRegression

_hours = np.array([0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6])
_passed = np.array([0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1])
_sig = lambda z: 1 / (1 + np.exp(-np.asarray(z, dtype=float)))
_prob = np.round(_sig(-6.0 + 2.0 * _hours), 3)
_clf = LogisticRegression().fit(_hours.reshape(-1, 1), _passed)


def _ok_sigmoid(fn):
    try:
        one = float(fn(0))
        many = np.asarray(fn(np.array([-10.0, -1.0, 2.0, 5.0])), dtype=float)
    except Exception as error:
        return False, f"Your function stopped with: {error}."
    if abs(one - 0.5) > 1e-9 or many.shape != (4,) or not np.allclose(many, _sig([-10, -1, 2, 5]), atol=1e-6):
        return False, "The sigmoid of 0 must be 0.5, and big negative numbers must go towards 0 and big positive ones towards 1."
    return True, ""


def _ok_cost(fn):
    for p, y in [(0.9, 1), (0.9, 0), (0.2, 0), (0.2, 1), (0.5, 1)]:
        try:
            got = float(fn(p, y))
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        want = -np.log(p) if y == 1 else -np.log(1 - p)
        if abs(got - want) > 1e-6:
            return False, f"For p = {p} and a real class of {y} the cost should be {round(float(want), 3)}."
    return True, ""


def _ok_clf(m):
    if type(m).__name__ != "LogisticRegression" or not hasattr(m, "coef_"):
        return False, "clf must be a LogisticRegression that you trained with fit."
    return bool(np.allclose(m.coef_, _clf.coef_, atol=1e-4) and np.allclose(m.intercept_, _clf.intercept_, atol=1e-4)), "Train it on hours.reshape(-1, 1) and the passed labels, with the default settings."


_EXPECT = {
    1: (_ok_sigmoid, "return 1 / (1 + np.exp(-z))."),
    2: (_prob, "sigmoid(theta0 + theta1 * hours), then np.round(..., 3)."),
    3: ((_prob >= 0.5).astype(int), "Compare the probabilities with 0.5: (probabilities >= 0.5).astype(int)."),
    4: (_ok_cost, "Use -np.log(p) when y is 1 and -np.log(1 - p) when y is 0."),
    5: (_ok_clf, "clf = LogisticRegression(), then clf.fit(X, passed)."),
    6: ([int(v) for v in _clf.predict([[2.0], [3.0], [5.0]])], "clf.predict([[2.0], [3.0], [5.0]]).tolist()."),
    7: (round(float(_clf.predict_proba([[4.0]])[0][1]), 3), "clf.predict_proba([[4.0]])[0][1] is the probability of class 1, rounded to 3 decimals."),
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
