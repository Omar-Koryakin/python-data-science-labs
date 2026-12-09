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

from sklearn.datasets import load_diabetes

_rng = np.random.default_rng(7)
_x = 10 * _rng.random((80, 1))
_y = 7 + 2.5 * _x[:, 0] + _rng.normal(0, 1.5, 80)
_A = np.column_stack([np.ones(80), _x[:, 0]])
_b0, _b1 = np.linalg.lstsq(_A, _y, rcond=None)[0]
_d = load_diabetes()
_B = np.column_stack([np.ones(len(_d.target)), _d.data[:, 2]])
_c0, _c1 = np.linalg.lstsq(_B, _d.target, rcond=None)[0]


def _ok_model(m):
    if type(m).__name__ != "LinearRegression":
        return False, "Make the model with LinearRegression()."
    return True, ""


def _ok_fitted(m):
    if type(m).__name__ != "LinearRegression":
        return False, "model must be the LinearRegression() you made in step 1."
    if not hasattr(m, "coef_"):
        return False, "The model is not trained yet. Call model.fit(x, y)."
    return bool(abs(float(np.ravel(m.coef_)[0]) - _b1) < 1e-6), "The model was trained on other numbers. Train it with model.fit(x, y)."


def _ok_pair(pair):
    try:
        s, i = pair
    except Exception:
        return False, "Give both numbers, slope and intercept."
    return _same(round(_b1, 3), s) and _same(round(_b0, 3), i), ""


def _ok_bmi(m):
    if type(m).__name__ != "LinearRegression" or not hasattr(m, "coef_"):
        return False, "bmi_model must be a LinearRegression that you trained with fit."
    return bool(abs(float(np.ravel(m.coef_)[0]) - _c1) < 1e-3 * max(1, abs(_c1)) and abs(float(m.intercept_) - _c0) < 1e-3 * max(1, abs(_c0))), "Train it on the bmi column only, to predict diabetes.target."


_EXPECT = {
    1: (_ok_model, "LinearRegression() with the round brackets makes the model."),
    2: (_ok_fitted, "model.fit(x, y) trains the model."),
    3: (_ok_pair, "model.coef_[0] is the slope and model.intercept_ is the intercept, rounded to 3 decimals."),
    4: ([round(_b0 + _b1 * 2.0, 2), round(_b0 + _b1 * 6.5, 2)], "model.predict([[2.0], [6.5]]) gives the two predictions."),
    5: (_ok_bmi, "bmi_model = LinearRegression(), then bmi_model.fit(X_bmi, diabetes.target)."),
    6: (round(_c0 + _c1 * 0.05, 1), "bmi_model.predict([[0.05]])[0], rounded to 1 decimal."),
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
