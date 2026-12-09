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



def _ok_prices(answer):
    try:
        arr, dtype_text = answer
    except Exception:
        return False, "Give two answers: prices and prices_dtype."
    if not isinstance(arr, np.ndarray) or arr.shape != (4,) or not np.allclose(arr, [2.5, 1, 7, 3]):
        return False, "prices must be a NumPy array of the four values 2.5, 1, 7 and 3."
    if dtype_text != "float64":
        return False, "NumPy changes every integer to a float when one value is a decimal number. str(prices.dtype) shows the type."
    return True, ""


def _ok_float32(arr):
    if not isinstance(arr, np.ndarray) or arr.shape != (4,) or not np.allclose(arr, [1, 2, 3, 4]):
        return False, "Create a NumPy array of 1, 2, 3 and 4."
    if str(arr.dtype) != "float32":
        return False, "Add dtype='float32' as a second argument of np.array."
    return True, ""


def _ok_steps(arr):
    if not isinstance(arr, np.ndarray) or arr.shape != (5,) or not np.array_equal(arr, [8, 12, 5, 9, 11]):
        return False, "Create a NumPy array with np.array([...]) holding 8, 12, 5, 9 and 11."
    if arr.dtype.kind != "i":
        return False, "These are whole numbers, so the array should be of an integer type."
    return True, ""


def _ok_table(arr):
    if not isinstance(arr, np.ndarray) or arr.shape != (2, 3) or not np.array_equal(arr, [[3, 1, 4], [1, 5, 9]]):
        return False, "A 2D array needs a pair of brackets around every row and one more pair around all the rows."
    return True, ""


def _ok_zeros(arr):
    if not isinstance(arr, np.ndarray) or arr.shape != (5,) or arr.any():
        return False, "Use np.zeros(5, dtype='int32') for five zeros."
    if str(arr.dtype) != "int32":
        return False, "Add dtype='int32' to np.zeros."
    return True, ""


def _ok_ones(answer):
    try:
        grid, small = answer
    except Exception:
        return False, "Give two answers: ones_grid and small_ones."
    if not isinstance(grid, np.ndarray) or grid.shape != (3, 4) or not np.all(grid == 1):
        return False, "ones_grid is np.ones((3, 4)): three rows and four columns."
    if not isinstance(small, np.ndarray) or small.shape != (2, 2) or not np.all(small == 1) or str(small.dtype) != "int16":
        return False, "small_ones is np.ones((2, 2), dtype='int16')."
    return True, ""


def _ok_noise(arr):
    if not isinstance(arr, np.ndarray) or arr.shape != (2, 3):
        return False, "The array needs 2 rows and 3 columns: np.random.random((2, 3))."
    if arr.min() < 0 or arr.max() >= 1 or arr.dtype.kind != "f":
        return False, "Random numbers from np.random.random lie between 0 and 1."
    return True, ""


_EXPECT = {
    1: (_ok_steps, "np.array([8, 12, 5, 9, 11])"),
    2: (_ok_prices, "np.array([2.5, 1, 7, 3]) and str(prices.dtype)."),
    3: (_ok_float32, "np.array([1, 2, 3, 4], dtype='float32')"),
    4: (_ok_table, "np.array([[3, 1, 4], [1, 5, 9]])"),
    5: (_ok_zeros, "np.zeros(5, dtype='int32')"),
    6: (_ok_ones, "np.ones((3, 4)) and np.ones((2, 2), dtype='int16')"),
    7: (_ok_noise, "np.random.random((2, 3))"),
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
