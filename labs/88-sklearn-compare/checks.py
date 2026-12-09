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
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

_D = Path(__file__).resolve().parent / "data"
_tr, _te = pd.read_csv(_D / "train.csv"), pd.read_csv(_D / "test.csv")
_xtr, _xte = _tr.drop(columns=["target", "fnlwgt"]), _te.drop(columns=["target", "fnlwgt"])
_ytr, _yte = LabelEncoder().fit_transform(_tr["target"]), LabelEncoder().fit_transform(_te["target"])
_a, _b = pd.get_dummies(_xtr), pd.get_dummies(_xte)
_only_a, _only_b = sorted(set(_a.columns) - set(_b.columns)), sorted(set(_b.columns) - set(_a.columns))
_a2, _b2 = _a.drop(columns=_only_a), _b.drop(columns=_only_b)


def _acc(depth):
    model = DecisionTreeClassifier(criterion="entropy", max_depth=depth, random_state=0).fit(_a2, _ytr)
    return round(float((model.predict(_b2) == _yte).mean()), 3)


def _ok_match(answer):
    try:
        a, b = answer
        same = list(a.columns) == list(b.columns)
    except Exception:
        return False, "Give [x_train_enc, x_test_enc], both tables."
    if not same:
        return False, f"The two tables still have different columns ({a.shape[1]} and {b.shape[1]}). Drop only_in_train from the training table and only_in_test from the test table."
    if a.shape[1] != _a2.shape[1]:
        return False, f"Both tables should have {_a2.shape[1]} columns. Drop only the columns that are missing on the other side."
    return True, ""


_accs = {d: _acc(d) for d in [2, 3, 4, 5, 6]}
_best = max(_accs, key=_accs.get)
_base = max((_yte == 0).mean(), (_yte == 1).mean())
_EXPECT = {
    1: ([_a.shape[1], _b.shape[1]], "Apply pd.get_dummies to x_train and x_test, then look at .shape[1] of each."),
    2: ([_only_a, _only_b], "sorted(set(x_train_enc.columns) - set(x_test_enc.columns)) gives the names only in the training table; swap them for the other list."),
    3: (_ok_match, "x_train_enc.drop(columns=only_in_train) and x_test_enc.drop(columns=only_in_test); save the results back into the same names."),
    4: (_acc(3), "DecisionTreeClassifier(criterion=\"entropy\", max_depth=3, random_state=0), fit on x_train_enc and y_train, predict x_test_enc, accuracy_score(y_test, y_pred)."),
    5: (_accs, "Loop over the depths, fit a new tree for each, and store round(accuracy_score(y_test, model.predict(x_test_enc)), 3) under the depth."),
    6: ([_best, round(float(_accs[_best] - _base), 3)], "best_depth is the key with the largest accuracy; the baseline is the share of the more common label in y_test."),
}
