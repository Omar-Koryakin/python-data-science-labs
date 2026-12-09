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
_REFTREE = '''
def _majority(y):
    labels, counts = np.unique(np.asarray(y), return_counts=True)
    return int(labels[np.argmax(counts)])


def _question(feature, value):
    return f"{feature} == {value}" if isinstance(value, str) else f"{feature} <= {value}"


def _fit(x, y, depth, max_depth):
    x = np.array(x, dtype=object)
    y = np.array(y)
    if len(np.unique(y)) == 1 or depth >= max_depth:
        return _majority(y)
    feature, split = find_best_feature(x, y)
    xl, xr, yl, yr = partition_classes(x, y, feature, split)
    if len(yl) == 0 or len(yr) == 0:
        return _majority(y)
    yes = _fit(xl, yl, depth + 1, max_depth)
    no = _fit(xr, yr, depth + 1, max_depth)
    return yes if yes == no else {_question(feature, split): [yes, no]}


def _predict(tree, record):
    if not isinstance(tree, dict):
        return tree
    question = list(tree.keys())[0]
    column, comparison, value = question.split(" ", 2)
    yes = record[int(column)] <= float(value) if comparison == "<=" else record[int(column)] == value
    return _predict(tree[question][0 if yes else 1], record)
'''
exec(_REFTREE)
_rng = np.random.default_rng(3)
_income = _rng.integers(20, 90, 40)
_years = _rng.integers(0, 15, 40)
_housing = _rng.choice(["rent", "own"], 40)
_y = ((_income > 55) | ((_housing == "own") & (_years > 6))).astype(int)
for _i in (4, 17, 29):
    _y[_i] = 1 - _y[_i]
_y = _y.tolist()
_x = [[int(a), int(b), str(c)] for a, b, c in zip(_income, _years, _housing)]
_tree3 = _fit(_x, _y, 0, 3)


def _ok_majority(fn):
    for labels, want in [([0, 0, 1], 0), ([1, 1, 0, 1], 1), ([1], 1), ([0, 1, 1, 1, 1, 0, 0, 0, 0], 0)]:
        try:
            got = fn(list(labels))
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        if isinstance(got, (list, tuple, np.ndarray)) and len(got) == 1:
            got = got[0]
        if got is None or int(got) != want:
            return False, f"For the labels {labels} the most common label is {want}."
    return True, ""


def _ok_question(fn):
    for feature, value, want in [(0, 55, "0 <= 55"), (2, "own", "2 == own"), (1, 7, "1 <= 7"), (2, "rent", "2 == rent")]:
        try:
            got = fn(feature, value)
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        if got != want:
            return False, f"For feature {feature} and value {value!r} the text should be \"{want}\"."
    return True, ""


def _ok_class(cls):
    for depth in (1, 2, 3):
        try:
            tree = cls(depth)
            node = tree.fit(_x, _y)
        except Exception as error:
            return False, f"Your class stopped with: {error}."
        want = _fit(_x, _y, 0, depth)
        if node != want:
            return False, f"With max_depth={depth} the tree should be {want}, but fit returned {node}."
        if tree.tree != want:
            return False, "Save the finished node in self.tree as well as returning it."
    return True, ""


def _ok_tree(answer):
    tree, longest = answer
    if tree != _tree3:
        return False, f"The tree should be {_tree3}. Create MyDecisionTree(3) and call fit on x and y."
    if longest != 3:
        return False, "Count the questions along the longest path of the printed dictionary: each nested dictionary is one more question."
    return True, ""


def _ok_predict(fn):
    for tree in (_tree3, _fit(_x, _y, 0, 2), _fit(_x, _y, 0, 1)):
        for row in _x + [[70, 2, "rent"], [30, 10, "own"], [30, 3, "rent"]]:
            try:
                got = fn(tree, row)
            except Exception as error:
                return False, f"Your function stopped with: {error}."
            if got is None or int(got) != _predict(tree, row):
                return False, f"For the record {row} the tree gives {_predict(tree, row)}, not {got}."
    return True, ""


_acc = round(sum(_predict(_tree3, r) == l for r, l in zip(_x, _y)) / len(_y), 3)
_EXPECT = {
    1: (_ok_majority, "np.unique(y, return_counts=True) gives the labels and their counts; np.argmax(counts) is the position of the biggest one."),
    2: (_ok_question, "Use an f-string: f\"{feature} <= {value}\" for numbers and f\"{feature} == {value}\" when isinstance(value, str)."),
    3: (_ok_class, "Stop with majority_label(y) when the labels are all equal or depth >= self.max_depth. Else find_best_feature, partition_classes, then self.fit on both parts with depth + 1."),
    4: (_ok_tree, "my_tree = MyDecisionTree(3), then my_tree.fit(x, y). The longest path counts the nested questions."),
    5: (_ok_predict, "If tree is not a dict return it. Else split the question, test the record, and call predict on tree[question][0] for yes or tree[question][1] for no."),
    6: ([_acc, _predict(_tree3, [30, 3, "rent"])], "Predict every row of x with predict(my_tree.tree, row) and compare with y; the new applicant is [30, 3, \"rent\"]."),
}
