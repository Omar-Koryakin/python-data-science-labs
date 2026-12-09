"""The checks of this lab. Each one works out the right answer from the data itself, then compares it with yours."""
import numpy as np


class NotYet(AssertionError):
    """A check that is not passed yet: shown as one friendly line, without the long error printout."""


def _show_short(shell, etype, value, tb, tb_offset=None):
    print(str(value))
    return []


try:   # inside Jupyter: show a failed check as one line
    get_ipython().set_custom_exc((NotYet,), _show_short)  # noqa: F821
except Exception:
    pass


_t = [20, 22, 25, 28, 30, 33]
_ice = [40, 45, 55, 60, 66, 80]
_soup = [70, 65, 50, 44, 30, 22]


def _cov(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (len(x) - 1)


def _corr(x, y):
    return _cov(x, y) / ((_cov(x, x) ** 0.5) * (_cov(y, y) ** 0.5))


def _ok_cov(fn):
    for x, y in [(_t, _ice), (_t, _soup), ([1, 2, 3, 4], [2, 4, 6, 9])]:
        try:
            got = fn(list(x), list(y))
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        if got is None or abs(float(got) - _cov(x, y)) > 1e-6:
            return False, f"For {x} and {y} the covariance is {round(_cov(x, y), 4)}, your function gives {got}."
    return True, ""


def _ok_corr(fn):
    for x, y in [(_t, _ice), (_t, _soup), ([1, 2, 3, 4], [2, 4, 6, 9])]:
        try:
            got = fn(list(x), list(y))
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        if got is None or abs(float(got) - _corr(x, y)) > 1e-6:
            return False, f"For {x} and {y} the correlation is {round(_corr(x, y), 4)}, your function gives {got}."
    return True, ""


_EXPECT = {
    1: (_ok_cov, "Multiply (x - mean of x) by (y - mean of y) for each pair, add the products, divide by len(x) - 1."),
    2: ([round(_cov(_t, _ice), 2), "positive"], "Call covariance(temperature, ice_creams), round it, and name its sign."),
    3: (_ok_corr, "Divide covariance(x, y) by the standard deviation of x times the standard deviation of y."),
    4: (round(_corr(_t, _ice), 2), "Call correlation(temperature, ice_creams) and round to 2 decimals."),
    5: (round(_corr(_t, _soup), 2), "Call correlation(temperature, soup) and round to 2 decimals."),
    6: (1.0, "Call correlation(temperature, temperature) and round to 2 decimals."),
}


def _same(expected, answer, tol=0.006):
    """Compares an answer with the expected value; numbers get a small tolerance."""
    if isinstance(expected, dict):
        try:
            got = dict(answer)
        except Exception:
            return False
        return set(got) == set(expected) and all(_same(expected[k], got[k], tol) for k in expected)
    if isinstance(expected, type):
        return answer is expected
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
    if answer is None or (isinstance(answer, (list, tuple)) and any(a is None for a in answer)):
        raise NotYet(f"Question {number}: no answer yet. {hint}")
    if callable(expected) and not isinstance(expected, type):
        ok, message = expected(answer)
        if not ok:
            raise NotYet(f"Question {number}: not yet. {message or hint} {hint if message else ''}".strip())
    elif not _same(expected, answer):
        raise NotYet(f"Question {number}: not yet. {hint}")
    print(f"Question {number}: Correct.")
