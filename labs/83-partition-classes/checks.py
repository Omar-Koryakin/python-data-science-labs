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


def _same(expected, answer, tol=0.0015):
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

_x = [[150, "red", 7], [120, "green", 4], [180, "red", 8], [110, "yellow", 3],
      [160, "green", 6], [130, "red", 5], [170, "yellow", 4], [140, "red", 9]]
_y = [1, 0, 1, 0, 1, 0, 0, 1]


def _ref(x, y, attr, value):
    left, right, yl, yr = [], [], [], []
    for row, label in zip(x, y):
        goes = (row[attr] <= value) if not isinstance(value, str) else (row[attr] == value)
        (left if goes else right).append(list(row))
        (yl if goes else yr).append(int(label))
    return left, right, yl, yr


def _norm(result):
    xl, xr, yl, yr = result
    return ([[v for v in row] for row in xl], [[v for v in row] for row in xr], [int(v) for v in yl], [int(v) for v in yr])


def _ok_partition(numbers_only):
    cases = [(0, 140), (0, 160), (2, 5), (2, 9)] + ([] if numbers_only else [(1, "red"), (1, "green"), (1, "blue")])
    def ok(fn):
        for attr, value in cases:
            try:
                got = fn(_x, _y, attr, value)
                got = _norm(got)
            except Exception as error:
                return False, f"Your function stopped with: {error}."
            want = _ref(_x, _y, attr, value)
            if got != want:
                if got[2:] != want[2:]:
                    return False, f"With column {attr} and value {value!r} the labels on the two sides are not right: the left should be {want[2]} and the right {want[3]}."
                return False, f"With column {attr} and value {value!r} the labels are right, but the rows are not. Keep whole rows, in the original order."
        return True, ""
    return ok


_l = _ref(_x, _y, 0, 140)
_ll = _ref(_l[0], _l[2], 1, "red")
_EXPECT = {
    1: (_ok_partition(True), "Loop with enumerate over x[:, split_attribute]: if value <= split_value append x[counter] and y[counter] to the left lists, else to the right lists."),
    2: ([_l[0], _l[1], _l[2], _l[3]], "Call partition_classes(x, y, 0, 140) and unpack the four results in this order: x_left, x_right, y_left, y_right."),
    3: (_ok_partition(False), "If not isinstance(split_value, str) use value <= split_value, otherwise value == split_value."),
    4: ([_ref(_x, _y, 1, "red")[2], _ref(_x, _y, 1, "red")[3]], "Call partition_classes(x, y, 1, \"red\") and keep the third and fourth results."),
    5: ([_ll[2], _ll[3]], "First cut on column 0 with 140; then call partition_classes on x_left and y_left with column 1 and \"red\"."),
    6: (sum(_ll[2]) / len(_ll[2]), "Add up the labels of the light red fruit and divide by how many there are (sum(...) / len(...))."),
}
