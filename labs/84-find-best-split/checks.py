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

import numpy as np

def entropy(y):
    y = np.asarray(y)
    if len(y) <= 1:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    if len(p) <= 1:
        return 0.0
    return float(-(p * np.log2(p)).sum())


def information_gain(previous_y, current_y):
    n = len(previous_y)
    conditional = sum(len(part) / n * entropy(part) for part in current_y)
    return entropy(previous_y) - conditional


def partition_classes(x, y, split_attribute, split_value):
    x = np.array(x, dtype=object)
    y = np.array(y)
    x_left, x_right, y_left, y_right = [], [], [], []
    numeric = not isinstance(split_value, str)
    for i in range(len(x)):
        value = x[i, split_attribute]
        goes_left = (value <= split_value) if numeric else (value == split_value)
        if goes_left:
            x_left.append(x[i]); y_left.append(y[i])
        else:
            x_right.append(x[i]); y_right.append(y[i])
    return x_left, x_right, y_left, y_right


def find_best_split(x, y, split_attribute):
    x = np.array(x, dtype=object)
    best_gain, column = 0, np.unique(x[:, split_attribute])
    best_value = column[0]
    for value in column:
        _, _, y_left, y_right = partition_classes(x, y, split_attribute, value)
        gain = information_gain(y, [y_left, y_right])
        if gain > best_gain:
            best_gain, best_value = gain, value
    return best_value, best_gain


def find_best_feature(x, y):
    x = np.array(x, dtype=object)
    best_gain, best_feature, best_value = 0, 0, 0
    for feature in range(x.shape[1]):
        value, gain = find_best_split(x, y, feature)
        if gain > best_gain:
            best_gain, best_feature, best_value = gain, feature, value
    return best_feature, best_value
from sklearn.datasets import load_breast_cancer

_x = [[45, "north", 2], [60, "south", 5], [80, "north", 1], [38, "east", 3],
      [70, "south", 2], [55, "east", 6], [90, "north", 4], [42, "south", 1]]
_y = [1, 0, 0, 1, 0, 1, 0, 1]
_c = load_breast_cancer()
_xc, _yc = _c.data[:120][:, [0, 1, 3]], _c.target[:120]
_names = ["mean radius", "mean texture", "mean area"]


def _gain_of(x, y, column, value):
    _, _, yl, yr = partition_classes(x, y, column, value)
    return information_gain(y, [yl, yr])


def _ok_split_fn(fn):
    for column in range(3):
        want_value, want_gain = find_best_split(_x, _y, column)
        try:
            value, gain = fn(_x, _y, column)
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        if abs(float(gain) - want_gain) > 0.002:
            return False, f"For column {column} the best gain is {want_gain:.3f}, your function returns {float(gain):.3f}."
        if abs(_gain_of(_x, _y, column, value) - want_gain) > 0.002:
            return False, f"For column {column} the value you return does not give that gain. Return the value with the best gain, not the last one."
    return True, ""


def _pair(x, y, column, rounded_value):
    def ok(answer):
        try:
            value, gain = answer[0], float(answer[1])
        except Exception:
            return False, "Give a list [best value, gain]."
        want = find_best_split(x, y, column)[1]
        if abs(gain - want) > 0.0015:
            return False, f"The gain should be {want:.3f}."
        try:
            if abs(_gain_of(x, y, column, value) - want) > 0.002:
                return False, "That value does not give the best gain."
        except Exception:
            return False, "That value cannot be used as a split value for this column."
        return True, ""
    return ok


def _ok_splits(answer):
    try:
        got = dict(answer)
    except Exception:
        return False, "Give a dictionary with the three column names as keys."
    if set(got) != set(_names):
        return False, "The keys must be exactly the three names: mean radius, mean texture, mean area."
    for column, name in enumerate(_names):
        ok, message = _pair(_xc, _yc, column, 2)(got[name])
        if not ok:
            return False, f"{name}: {message}"
    return True, ""


_gains_cancer = {n: find_best_split(_xc, _yc, i)[1] for i, n in enumerate(_names)}
_EXPECT = {
    1: (_ok_split_fn, "Loop over np.unique of the column; for each value cut with partition_classes, get information_gain(y, [y_left, y_right]), and keep the value when the gain beats the best so far."),
    2: (_pair(_x, _y, 0, 0), "Call find_best_split(x, y, 0). It returns the value and the gain; round the gain to 3 decimals."),
    3: (_pair(_x, _y, 1, 0), "Call find_best_split(x, y, 1). The district names work because partition_classes tests equality for words."),
    4: (int(np.argmax([find_best_split(_x, _y, c)[1] for c in range(3)])), "Compute find_best_split for column 0, 1 and 2 and look for the biggest gain."),
    5: (_ok_splits, "Loop over the three columns with enumerate(names), call find_best_split(x_cancer, y_cancer, column) and store [round(value, 2), round(gain, 3)]."),
    6: (max(_gains_cancer, key=_gains_cancer.get), "The name whose gain is the largest in your dictionary."),
}
