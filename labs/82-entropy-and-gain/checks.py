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
_ent_cases = [[0, 0, 1, 1], [1, 1, 1], [0, 0, 0, 1, 1, 1, 1, 1], [1, 0], [1], [0, 1, 1, 1], [1, 1, 1, 1, 0, 0]]
_gain_cases = [([0, 0, 1, 1, 1, 1], [[0, 0], [1, 1, 1, 1]]), ([1, 1, 0, 0], [[1, 1], [0, 0]]),
               ([1, 1, 0, 0], [[1, 0], [1, 0]]), ([0, 1, 1, 0, 1, 1, 0, 1], [[0, 1, 1], [0, 1, 1, 0, 1]]),
               ([1, 0, 0, 1, 1, 1], [[1, 0, 0], [1, 1, 1]])]
_shoppers = pd.DataFrame({
    "coupon": [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0], "weekend": [1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1],
    "new_customer": [0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0], "bought": [1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0]})
_gains = {q: information_gain(_shoppers["bought"].tolist(),
                              [_shoppers[_shoppers[q] == 1]["bought"].tolist(), _shoppers[_shoppers[q] == 0]["bought"].tolist()])
          for q in ["coupon", "weekend", "new_customer"]}


def _ok_entropy(fn):
    for case in _ent_cases:
        try:
            got = float(fn(list(case)))
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        if abs(got - entropy(case)) > 0.002:
            return False, f"For the labels {case} the entropy should be {entropy(case):.3f}, not {got:.3f}."
    return True, ""


def _ok_gain(fn):
    for before, after in _gain_cases:
        try:
            got = float(fn(list(before), [list(p) for p in after]))
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        if abs(got - information_gain(before, after)) > 0.002:
            return False, f"For before = {before} and groups {after} the gain should be {information_gain(before, after):.3f}, not {got:.3f}."
    return True, ""


_EXPECT = {
    1: (_ok_entropy, "Minus the sum of p * np.log2(p), where p = counts / counts.sum(). A list with one kind of label has entropy 0."),
    2: ([1.0, 0.469, 0.0], "The fair coin is 1.0, the loaded coin about 0.47 and the two headed coin 0. Use your entropy function on each list."),
    3: (_ok_gain, "entropy(previous_y) minus the sum over the groups of len(group) / len(previous_y) * entropy(group)."),
    4: (round(information_gain([0, 0, 1, 1, 1, 1], [[0, 0], [1, 1, 1, 1]]), 3), "Call information_gain([0, 0, 1, 1, 1, 1], [[0, 0], [1, 1, 1, 1]]) and round to 3 decimals."),
    5: ({q: round(g, 3) for q, g in _gains.items()}, "For each question: the yes group is shoppers[shoppers[question] == 1][\"bought\"], the no group is the rows with 0. Round each gain to 3 decimals."),
    6: (max(_gains, key=_gains.get), "Take the key with the largest value: max(gains, key=gains.get)."),
}
