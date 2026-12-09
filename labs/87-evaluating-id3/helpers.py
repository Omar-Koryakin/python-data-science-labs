"""Your decision tree from the last lesson, ready to use in the lab."""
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

def majority_label(y):
    labels, counts = np.unique(np.asarray(y), return_counts=True)
    return int(labels[np.argmax(counts)])


def make_question(feature, value):
    if isinstance(value, str):
        return f"{feature} == {value}"
    return f"{feature} <= {value}"


class MyDecisionTree:
    def __init__(self, max_depth=3):
        self.tree = {}
        self.max_depth = max_depth

    def fit(self, x, y, depth=0):
        x = np.array(x, dtype=object)
        y = np.array(y)
        if len(np.unique(y)) == 1 or depth >= self.max_depth:
            return majority_label(y)
        best_feature, best_split = find_best_feature(x, y)
        x_left, x_right, y_left, y_right = partition_classes(x, y, best_feature, best_split)
        if len(y_left) == 0 or len(y_right) == 0:
            return majority_label(y)
        question = make_question(best_feature, best_split)
        yes = self.fit(x_left, y_left, depth + 1)
        no = self.fit(x_right, y_right, depth + 1)
        if yes == no:
            node = yes
        else:
            node = {question: [yes, no]}
        self.tree = node
        return node

    def predict(self, record):
        """The label this tree gives to one record."""
        return predict_record(self.tree, record)


def predict_record(tree, record):
    if not isinstance(tree, dict):
        return tree
    question = list(tree.keys())[0]
    feature, comparison, value = question.split(" ", 2)
    if comparison == "<=":
        goes_yes = record[int(feature)] <= float(value)
    else:
        goes_yes = record[int(feature)] == value
    return predict_record(tree[question][0 if goes_yes else 1], record)
