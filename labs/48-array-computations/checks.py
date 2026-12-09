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


_p = np.array([10, 20, 30, 40])
_s = np.array([[4, 7, 1], [9, 2, 8], [5, 6, 3]])
_t = np.array([[12, 18, 23, 17], [10, 15, 21, 16], [14, 20, 26, 19]])

_EXPECT = {
    1: ([_p - 5, _p * 2], "Subtract and multiply the array itself: prices - 5 and prices * 2."),
    2: ([np.floor_divide(_p, 3), np.mod(_p, 3)], "np.floor_divide(prices, 3) gives the whole part, np.mod(prices, 3) the remainder."),
    3: ([45, 9], "sales.sum() adds every value, sales.max() finds the biggest."),
    4: ([_s.max(axis=0), _s.min(axis=1)], "axis=0 gives one answer per column, axis=1 one answer per row."),
    5: ([_t.min(axis=1), _t.max(axis=0)], "Smallest of every row: axis=1. Biggest of every column: axis=0."),
    6: ([_t.sum(axis=1), int(_t.sum(axis=1).argmax())], "temps.sum(axis=1) gives one total per day. argmax() gives the position of the biggest."),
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
