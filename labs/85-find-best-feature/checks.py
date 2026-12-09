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
from sklearn.datasets import load_wine

_x = [[2, 7, 1], [8, 6, 3], [5, 8, 2], [9, 5, 4], [1, 6, 0], [7, 7, 2], [3, 5, 3], [6, 8, 1]]
_y = [0, 1, 0, 1, 0, 1, 0, 1]
_w = load_wine()
_keep = _w.target < 2
_xw, _yw = _w.data[_keep][:, [0, 6, 9, 11]], _w.target[_keep]
_names = ["alcohol", "flavanoids", "color_intensity", "od280"]


def _gain_of(x, y, column, value):
    _, _, yl, yr = partition_classes(x, y, column, value)
    return information_gain(y, [yl, yr])


def _best_gain(x, y):
    return max(find_best_split(x, y, c)[1] for c in range(np.array(x, dtype=object).shape[1]))


def _ok_feature_fn(fn):
    for x, y in [(_x, _y), (_xw, _yw), (_xw[:, [1, 2, 3]], _yw), (_xw[:60][:, [0, 3]], _yw[:60])]:
        try:
            feature, value = fn(x, y)
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        want = _best_gain(x, y)
        try:
            got = _gain_of(x, y, int(feature), value)
        except Exception:
            return False, "Return the column number first, then the split value: best_feature, best_split_value."
        if abs(got - want) > 0.002:
            return False, f"The column and value you return give a gain of {got:.3f}, but the best possible is {want:.3f}. Keep the column whose best cut has the highest gain."
    return True, ""


def _pair(x, y, rounded=False):
    def ok(answer):
        try:
            feature, value = int(answer[0]), answer[1]
            got = _gain_of(x, y, feature, value)
        except Exception:
            return False, "Give a list [column number, split value]."
        if abs(got - _best_gain(x, y)) > 0.002:
            return False, "That column and value are not the best cut. Call find_best_feature on this data."
        return True, ""
    return ok


_bf = find_best_feature(_xw, _yw)[0]
_rest = np.delete(_xw, _bf, axis=1)
_names_rest = [n for i, n in enumerate(_names) if i != _bf]
_second = _names_rest[find_best_feature(_rest, _yw)[0]]
_diff = round(find_best_split(_xw, _yw, _bf)[1] - find_best_split(_xw, _yw, _names.index(_second))[1], 3)
_EXPECT = {
    1: (_ok_feature_fn, "Loop over range(x.shape[1]); for each column call find_best_split, and keep the column and the value when the gain is higher than the best so far."),
    2: (_pair(_x, _y), "Call find_best_feature(x, y). It returns the column number and the split value."),
    3: (_pair(_xw, _yw), "Call find_best_feature(x_wine, y_wine) and round the split value to 2 decimals."),
    4: (_names[_bf], "Use the column number to pick a name from the list: names[best_feature]."),
    5: (_second, "Remove the best column with np.delete(x_wine, best_feature, axis=1), call find_best_feature on the rest, and map the new column number to a name from the shortened list."),
    6: (_diff, "Gain of the best column minus the gain of the second best, both from find_best_split(x_wine, y_wine, column)[1]. Round to 3 decimals."),
}
