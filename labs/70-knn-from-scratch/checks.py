"""The checks of this lab. Each one works out the right answer from the data itself, then compares it with yours."""
import numpy as np
import pandas as pd
from collections import Counter
from sklearn import datasets
from sklearn.model_selection import train_test_split


class NotYet(AssertionError):
    """A check that is not passed yet: shown as one friendly line, without the long error printout."""


def _show_short(shell, etype, value, tb, tb_offset=None):
    print(str(value))
    return []


try:   # inside Jupyter: show a failed check as one line
    get_ipython().set_custom_exc((NotYet,), _show_short)  # noqa: F821
except Exception:
    pass

_iris = datasets.load_iris()
_Xtr, _Xte, _ytr, _yte = train_test_split(_iris.data[:, 2:], _iris.target, test_size=0.25, shuffle=True, random_state=11)


def _dist(train, point):
    return np.sqrt(((np.asarray(train, dtype=float) - np.asarray(point, dtype=float)) ** 2).sum(axis=1))


def _first_column(result):
    if isinstance(result, pd.DataFrame):
        return result.iloc[:, 0].to_numpy(dtype=float)
    return np.asarray(result, dtype=float).ravel()


def _predict(k):
    out = []
    for point in _Xte:
        d = _dist(_Xtr, point)
        votes = Counter(_ytr[np.argsort(d, kind="stable")[:k]])
        out.append(votes.most_common()[0][0])
    return np.array(out)


def _accuracy(k):
    return float((_predict(k) == _yte).mean())


def _one_flower(n):
    return 1.0 / len(_yte) + 1e-9


def _ok_distance(fn):
    rng = np.random.default_rng(5)
    cases = [(_Xtr, _Xte[0]), (_Xtr, _Xte[7]), (rng.random((6, 3)), rng.random(3))]
    for train, point in cases:
        try:
            got = _first_column(fn(train, point))
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        if got.shape != (len(train),):
            return False, "Return one distance for every row of x_train, in a DataFrame with one column."
        if not np.allclose(got, _dist(train, point), atol=1e-6):
            return False, "The numbers are not the distances yet. Remember: square each difference, add them, then take the square root."
    return True, ""


def _ok_nearest(fn):
    for index, k in [(0, 3), (3, 5), (9, 1)]:
        d = _dist(_Xtr, _Xte[index])
        frame = pd.DataFrame({"distance": d})
        try:
            got = fn(frame, k)
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        if not isinstance(got, pd.DataFrame) or len(got) != k:
            return False, f"Return a DataFrame with exactly {k} rows when k is {k}."
        if not np.allclose(np.sort(_first_column(got)), np.sort(d)[:k], atol=1e-9):
            return False, "These are not the smallest distances. Sort from the nearest to the farthest and take the first k."
        if not set(got.index) <= set(range(len(d))) or not np.allclose(d[list(got.index)], _first_column(got)):
            return False, "Keep the original row numbers (the index) when you sort, the vote needs them."
    return True, ""


def _ok_vote(fn):
    for index, k in [(0, 5), (4, 5), (12, 3), (20, 7)]:
        d = _dist(_Xtr, _Xte[index])
        near = np.argsort(d, kind="stable")[:k]
        frame = pd.DataFrame({"distance": d[near]}, index=near)
        counts = Counter(_ytr[near])
        best = max(counts.values())
        winners = {int(label) for label, c in counts.items() if c == best}
        try:
            got = fn(frame, _ytr)
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        if isinstance(got, (list, tuple, np.ndarray)) and len(got) == 1:
            got = got[0]
        try:
            if int(got) not in winners:
                return False, "The label you return is not the most common one among the neighbours."
        except Exception:
            return False, "Return one label (a number 0, 1 or 2)."
    return True, ""


def _ok_knn(fn):
    for k in (3, 5):
        try:
            got = np.asarray(fn(_Xtr, _ytr, _Xte, k))
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        if got.shape != (len(_Xte),):
            return False, "Return one predicted label for every row of x_test."
        if float((got == _predict(k)).mean()) < 0.95:
            return False, f"With k = {k} the predictions differ from the right ones. Call the three steps in order for each test point."
    return True, ""


def _accuracy_ok(k):
    def ok(answer):
        try:
            return abs(float(answer) - _accuracy(k)) <= _one_flower(0), ""
        except Exception:
            return False, "Give the accuracy as a number such as 0.947."
    return ok


def _ok_dict(answer):
    try:
        got = dict(answer)
    except Exception:
        return False, "Give a dictionary like {1: 0.9, 5: 0.9, 25: 0.9, 61: 0.9}."
    if set(got) != {1, 5, 25, 61}:
        return False, "The dictionary needs exactly the keys 1, 5, 25 and 61."
    return all(abs(float(got[k]) - _accuracy(k)) <= _one_flower(0) for k in got), ""


_EXPECT = {
    1: (_ok_distance, "Loop over the rows, then over the columns, add (row value - test value) squared, and use np.sqrt at the end."),
    2: (_ok_nearest, "Use distance_point.sort_values(by=\"distance\") and then slice the first k rows with [:k]."),
    3: (_ok_vote, "Counter(y_train[df_nearest.index]).most_common() gives the labels from most to least common."),
    4: (_ok_knn, "For each point in x_test call distance_euclidean, nearest_neighbors and voting, and append the vote."),
    5: (_accuracy_ok(5), "Predict the test flowers with k = 5 and compare with y_test using accuracy_score, rounded to 3 decimals."),
    6: (_ok_dict, "Compute the accuracy for each k in [1, 5, 25, 61] and round each to 3 decimals."),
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
