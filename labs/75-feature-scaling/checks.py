"""The checks of this lab. Each one works out the right answer from the data itself, then compares it with yours."""
import numpy as np
import pandas as pd
from sklearn import datasets
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier


class NotYet(AssertionError):
    """A check that is not passed yet: shown as one friendly line, without the long error printout."""


def _show_short(shell, etype, value, tb, tb_offset=None):
    print(str(value))
    return []


try:   # inside Jupyter: show a failed check as one line
    get_ipython().set_custom_exc((NotYet,), _show_short)  # noqa: F821
except Exception:
    pass

_w = datasets.load_wine()
_X = pd.DataFrame(_w.data, columns=_w.feature_names)
_Xtr, _Xte, _ytr, _yte = train_test_split(_X, _w.target, test_size=0.3, shuffle=True, random_state=2)
_rng = _Xtr.max() - _Xtr.min()


def _acc(k, train, test):
    return float(accuracy_score(_yte, KNeighborsClassifier(n_neighbors=k).fit(train, _ytr).predict(test)))


_mean, _std = _Xtr.mean(), _Xtr.std()
_standard = _acc(5, (_Xtr - _mean) / _std, (_Xte - _mean) / _std)
_mm_tr, _mm_te = (_Xtr - _Xtr.min()) / _rng, (_Xte - _Xtr.min()) / _rng
_ONE = 1.0 / len(_yte) + 1e-9


def _near(value):
    def ok(answer):
        try:
            return abs(float(answer) - value) <= _ONE, ""
        except Exception:
            return False, "Give the accuracy as a number such as 0.944."
    return ok


_EXPECT = {
    1: (str(_rng.idxmax()), "Range = X_train.max() - X_train.min(). Then idxmax() gives the name of the biggest."),
    2: (int(round(_rng.max() / _rng.min())), "Divide ranges.max() by ranges.min() and round to a whole number."),
    3: (_near(_acc(5, _Xtr, _Xte)), "Fit KNeighborsClassifier(n_neighbors=5) on X_train and y_train, predict X_test, then accuracy_score."),
    4: (_near(_standard), "Standardise with (X - X_train.mean()) / X_train.std() for both sets, then fit, predict and score as before."),
    5: (_near(_acc(7, _mm_tr, _mm_te)), "Scale with (X - X_train.min()) / (X_train.max() - X_train.min()) for both sets, use n_neighbors=7."),
    6: (round(float(_mm_te.to_numpy().max()), 3), "Take the largest value of the scaled test table, X_test_m.to_numpy().max(), rounded to 3 decimals."),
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
