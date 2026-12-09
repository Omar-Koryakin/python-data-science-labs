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

from pathlib import Path
from helpers import MyDecisionTree
from sklearn.preprocessing import LabelEncoder

_D = Path(__file__).resolve().parent / "data"
_cols = ["age", "workclass", "fnlwgt", "education", "education-num", "marital-status", "occupation",
         "relationship", "race", "sex", "capital-gain", "capital-loss", "hours-per-week", "native-country", "target"]
_tr = pd.read_csv(_D / "adult_train_small.csv", header=None, names=_cols).drop(columns="fnlwgt")
_te = pd.read_csv(_D / "adult_test_small.csv", header=None, names=_cols).drop(columns="fnlwgt").iloc[1:].copy()
_te["age"] = pd.to_numeric(_te["age"])
_xtr = _tr.drop(columns="target").to_numpy(dtype=object)
_ytr = LabelEncoder().fit_transform(_tr["target"])
_xte = _te.drop(columns="target").to_numpy(dtype=object)
_yte = LabelEncoder().fit_transform(_te["target"])


class _Stub:
    def __init__(self, answers):
        self.answers, self.i = answers, 0

    def predict(self, record):
        label = self.answers[self.i % len(self.answers)]
        self.i += 1
        return label


def _ok_eval(fn):
    cases = [([1, 0, 1, 1], [1, 0, 0, 1]), ([0, 0, 0, 0], [1, 1, 1, 1]), ([1, 1, 0], [1, 1, 0]), ([1, 0, 1, 0, 1], [0, 0, 1, 0, 0])]
    for truth, pred in cases:
        stub = _Stub(pred)
        try:
            got = fn(stub, [[i] for i in range(len(truth))], truth)
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        want = sum(a == b for a, b in zip(truth, pred)) / len(truth)
        if got is None or abs(float(got) - want) > 0.001:
            return False, f"With predictions {pred} and truth {truth} the accuracy is {want:.3f}, your function returns {got}."
    return True, ""


def _tiny_acc():
    return 3 / 4


def _ok_train(answer):
    try:
        x, y = answer
        x = np.asarray(x, dtype=object)
        y = np.asarray(y)
    except Exception:
        return False, "Give [x_train, y_train]."
    if x.shape != _xtr.shape:
        return False, f"x_train should have {_xtr.shape[0]} rows and {_xtr.shape[1]} columns: every column except fnlwgt and the target."
    if y.shape != _ytr.shape or not np.array_equal(y, _ytr):
        return False, "y_train should be the target column as 0 (for <=50K) and 1 (for >50K), from LabelEncoder().fit_transform."
    if not np.array_equal(x[:, 0], _xtr[:, 0]):
        return False, "The first column of x_train should be the age."
    return True, ""


def _ok_test(answer):
    try:
        x, y = answer
        x = np.asarray(x, dtype=object)
        y = np.asarray(y)
    except Exception:
        return False, "Give [x_test, y_test]."
    if x.shape != _xte.shape:
        return False, f"x_test should have {_xte.shape[0]} rows and {_xte.shape[1]} columns. Did you drop the first (note) row, and fnlwgt, and the target?"
    if not all(isinstance(v, (int, float, np.integer, np.floating)) for v in x[:, 0]):
        return False, "The age is still text. Use pd.to_numeric on the age column."
    if not np.array_equal(y, _yte):
        return False, "y_test should be 0 and 1, from LabelEncoder().fit_transform on the target column of the cleaned test table."
    return True, ""


_acc = {}
for _d in (1, 2, 3, 4):
    _m = MyDecisionTree(_d)
    _m.fit(_xtr, _ytr)
    _acc[_d] = round(float(np.mean([_m.predict(r) == l for r, l in zip(_xte, _yte)])), 3)
_base = round(float(max((_yte == 0).mean(), (_yte == 1).mean())), 3)
_EXPECT = {
    1: (_ok_eval, "Collect tree.predict(record) for every record, build results = [prediction == truth for ...], and return results.count(True) / len(results)."),
    2: (_tiny_acc(), "The tiny tree predicts 0, 0, 1, 1; compared with [0, 0, 1, 0] three are right out of four."),
    3: (_ok_train, "Read the file with header=None and names=columns, drop fnlwgt, x = everything but target .to_numpy(dtype=object), y = LabelEncoder().fit_transform(the target column)."),
    4: (_ok_test, "Same steps as the training data, plus: .iloc[1:] to drop the note row and pd.to_numeric on age."),
    5: (_acc, "For each depth: model = MyDecisionTree(depth), model.fit(x_train, y_train), then decision_tree_evaluation(model, x_test, y_test), rounded to 3 decimals."),
    6: ([_base, [d for d in _acc if _acc[d] > _base]], "The baseline is the share of the more common label in y_test. beat_baseline lists the depths whose accuracy is bigger."),
}
