"""The functions from the earlier lessons, ready to use in the lab."""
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
