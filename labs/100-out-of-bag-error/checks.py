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


from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

_c = load_breast_cancer()
_Xtr, _Xte, _ytr, _yte = train_test_split(_c.data, _c.target, test_size=0.3, random_state=1)
_n = len(_Xtr)
_rng = np.random.default_rng(4)
_sets = [_rng.integers(0, _n, size=_n) for _ in range(12)]
_trees = [DecisionTreeClassifier(random_state=0).fit(_Xtr[r], _ytr[r]) for r in _sets]
_oob = [np.setdiff1d(np.arange(_n), r) for r in _sets]
_votes = [[] for _ in range(_n)]
for _t, _tree in enumerate(_trees):
    for _row, _label in zip(_oob[_t], _tree.predict(_Xtr[_oob[_t]])):
        _votes[_row].append(int(_label))
_oob_acc = round(float(np.mean([int((np.mean(v) >= 0.5) == _ytr[r]) for r, v in enumerate(_votes) if v])), 3)
_test_vote = np.array([t.predict(_Xte) for t in _trees]).mean(axis=0) >= 0.5
_test_acc = round(float((_test_vote.astype(int) == _yte).mean()), 3)

_EXPECT = {
    1: ([np.asarray(o) for o in _oob], "For each set, np.setdiff1d(np.arange(n_train), rows) gives the row numbers that are not in it."),
    2: (round(float(np.mean([len(o) / _n for o in _oob])), 3), "Divide the number of out-of-bag rows of each tree by n_train and take the mean."),
    3: (round(float(_trees[0].score(_Xtr[_oob[0]], _ytr[_oob[0]])), 3), "Score trees[0] on X_train[oob_rows[0]] and y_train[oob_rows[0]]."),
    4: (sum(1 for v in _votes if not v), "Count the rows whose list of votes is still empty after all trees voted."),
    5: (_oob_acc, "Majority vote per row from its own votes only, compared with y_train, over the rows that have at least one vote."),
    6: (_test_acc, "Average the predictions of the 12 trees on X_test, vote 1 when the average is 0.5 or more, then compare with y_test."),
    7: (round(abs(_oob_acc - _test_acc), 3), "abs(answer_5 - answer_6), rounded to 3 decimals."),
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
