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

_sizes = np.array([50, 70, 90, 110, 130])
_rooms = np.array([2, 3, 3, 4, 5])
_price = np.array([165, 220, 280, 340, 400])
_X = np.column_stack([np.ones(5), _sizes, _rooms])
_ta, _tb = np.array([10.0, 2.5, 15.0]), np.array([0.0, 3.0, 5.0])
_mse_a = round(float(np.mean((_X @ _ta - _price) ** 2)), 2)
_mse_b = round(float(np.mean((_X @ _tb - _price) ** 2)), 2)
_X1 = _X[:, :2]
_costs = {s: round(float(np.mean((_X1 @ np.array([10.0, s]) - _price) ** 2)), 2) for s in [2.0, 2.5, 3.0, 3.5, 4.0]}


def _ok_X(arr):
    try:
        got = np.asarray(arr, dtype=float)
    except Exception:
        return False, "X must be a table of numbers."
    if got.shape != (5, 3):
        return False, "X should have 5 rows (houses) and 3 columns (ones, size, rooms)."
    if not np.allclose(got[:, 0], 1):
        return False, "The first column must hold only ones."
    return bool(np.allclose(got, _X)), "After the ones come the sizes and then the rooms."


_EXPECT = {
    1: (_ok_X, "np.column_stack([np.ones(len(sizes)), sizes, rooms])."),
    2: (_X @ _ta, "One dot product: X @ theta_a."),
    3: (_mse_a, "Subtract the real prices from y_hat_a, square, take np.mean, round to 2 decimals."),
    4: (_mse_b, "Predict with X @ theta_b, then the same mean of squared errors."),
    5: ("a" if _mse_a < _mse_b else "b", "The better theta is the one with the smaller mean squared error."),
    6: (_costs, "Loop over the five slopes, predict with X1 @ np.array([10.0, slope]) and store the mean squared error for each slope."),
    7: (min(_costs, key=_costs.get), "Look for the slope with the smallest cost in your dictionary: min(costs, key=costs.get)."),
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
