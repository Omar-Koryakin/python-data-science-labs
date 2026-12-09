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

_h = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=float)
_s = np.array([52, 55, 61, 64, 70, 72, 79, 83], dtype=float)
_temp = np.array([14, 16, 19, 22, 25, 28, 31], dtype=float)
_sales = np.array([210, 255, 300, 380, 440, 495, 560], dtype=float)


def _sse(x, y, b0, b1):
    return float(np.sum((y - (b0 + b1 * x)) ** 2))


def _fit(x, y):
    b1 = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)
    return float(y.mean() - b1 * x.mean()), float(b1)


def _ok_sse(fn):
    rng = np.random.default_rng(2)
    for x, y, b0, b1 in [(_h, _s, 50, 4), (rng.random(6) * 10, rng.random(6) * 50, 3.0, 2.5)]:
        try:
            got = float(fn(x, y, b0, b1))
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        if abs(got - _sse(x, y, b0, b1)) > 1e-6:
            return False, "Predict b0 + b1 * x, subtract from y, square and add up."
    return True, ""


def _ok_fit(fn):
    rng = np.random.default_rng(4)
    for x, y in [(_h, _s), (rng.random(7) * 20, rng.random(7) * 100)]:
        try:
            b0, b1 = fn(x, y)
        except Exception as error:
            return False, f"Your function stopped with: {error}. Return the pair (b0, b1)."
        want = _fit(x, y)
        if abs(float(b0) - want[0]) > 1e-6 or abs(float(b1) - want[1]) > 1e-6:
            return False, "Return (b0, b1) with the intercept first. The slope is the sum of (x - mean_x) * (y - mean_y) over the sum of (x - mean_x) squared."
    return True, ""


_b0, _b1 = _fit(_h, _s)
_b1r = round(_b1, 3)
_b0r = round(float(_s.mean() - _b1r * _h.mean()), 3)
_t0, _t1 = _fit(_temp, _sales)

_EXPECT = {
    1: (_ok_sse, "errors = y - (b0 + b1 * x), then np.sum(errors ** 2)."),
    2: ({"A": round(_sse(_h, _s, 50, 4), 6), "B": round(_sse(_h, _s, 45, 5), 6)}, "Use sse(hours, score, 50, 4) for A and sse(hours, score, 45, 5) for B."),
    3: (_b1r, "np.sum((hours - hours.mean()) * (score - score.mean())) / np.sum((hours - hours.mean()) ** 2), rounded to 3 decimals."),
    4: (_b0r, "score.mean() - b1 * hours.mean(), rounded to 3 decimals."),
    5: (round(_sse(_h, _s, _b0r, _b1r), 2), "sse(hours, score, b0, b1), rounded to 2 decimals."),
    6: (_ok_fit, "Slope first with the formula, then the intercept is y.mean() - b1 * x.mean(). Return b0, b1."),
    7: (round(_t0 + _t1 * 30, 1), "Fit the line with fit_line(temp, sales), then predict b0 + b1 * 30 and round to 1 decimal."),
    8: (round(float(np.corrcoef(_temp, _sales)[0, 1]), 3), "np.corrcoef(temp, sales)[0, 1], rounded to 3 decimals."),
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
