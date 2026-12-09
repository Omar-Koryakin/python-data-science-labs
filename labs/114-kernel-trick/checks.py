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


import math
from sklearn.preprocessing import PolynomialFeatures

_x = np.array([1.0, 2.0])
_y = np.array([3.0, 1.0])


def _phi(a):
    return np.array([1, np.sqrt(2) * a[0], np.sqrt(2) * a[1], a[0] ** 2, np.sqrt(2) * a[0] * a[1], a[1] ** 2])


def _ok_phi(fn):
    for a in [(1.0, 2.0), (3.0, 1.0), (-0.5, 4.0)]:
        try:
            got = np.asarray(fn(np.array(a)), dtype=float)
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        if got.shape != (6,):
            return False, "Return an array of 6 numbers."
        if not np.allclose(got, _phi(np.array(a)), atol=1e-6):
            return False, "The six numbers are not right yet. Check the order: 1, sqrt(2)*a1, sqrt(2)*a2, a1 squared, sqrt(2)*a1*a2, a2 squared."
    return True, ""


_EXPECT = {
    1: (36.0, "The dot product of x and y is 5; add 1 and square the result."),
    2: ({1: 6.0, 2: 36.0, 3: 216.0}, "For each p take (np.dot(x, y) + 1) ** p."),
    3: (_ok_phi, "Return np.array([1, np.sqrt(2) * a[0], np.sqrt(2) * a[1], a[0] ** 2, np.sqrt(2) * a[0] * a[1], a[1] ** 2])."),
    4: (36.0, "np.dot(phi(x), phi(y)) must give the same 36 as the kernel."),
    5: (math.comb(261, 5), "math.comb(n + d, d) with n = 256 and d = 5."),
    6: (PolynomialFeatures(degree=3).fit_transform(np.ones((1, 4))).shape[1], "Count the columns with .shape[1] of the result of fit_transform."),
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
