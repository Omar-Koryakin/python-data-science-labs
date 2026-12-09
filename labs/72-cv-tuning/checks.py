"""The checks of this lab. Each one works out the right answer from the data itself, then compares it with yours."""
import numpy as np
from sklearn import datasets
from sklearn.metrics import accuracy_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import Normalizer


class NotYet(AssertionError):
    """A check that is not passed yet: shown as one friendly line, without the long error printout."""


def _show_short(shell, etype, value, tb, tb_offset=None):
    print(str(value))
    return []


try:   # inside Jupyter: show a failed check as one line
    get_ipython().set_custom_exc((NotYet,), _show_short)  # noqa: F821
except Exception:
    pass

_c = datasets.load_breast_cancer()
_Xtr, _Xte, _ytr, _yte = train_test_split(_c.data, _c.target, test_size=0.2, shuffle=True, random_state=4)
_norm = Normalizer().fit(_Xtr)
_Xtr, _Xte = _norm.transform(_Xtr), _norm.transform(_Xte)
_kf = KFold(n_splits=5, shuffle=True, random_state=1)
_ks = list(range(1, 30, 2))


def _cv(k):
    scores = []
    for tr, va in _kf.split(_Xtr):
        model = KNeighborsClassifier(n_neighbors=k).fit(_Xtr[tr], _ytr[tr])
        scores.append(accuracy_score(_ytr[va], model.predict(_Xtr[va])))
    return float(np.mean(scores))


_CV = [round(_cv(k), 3) for k in _ks]
_BEST = [k for k, a in zip(_ks, _CV) if a == max(_CV)]


def _test_acc(k):
    return round(accuracy_score(_yte, KNeighborsClassifier(n_neighbors=k).fit(_Xtr, _ytr).predict(_Xte)), 3)


def _ok_best(answer):
    try:
        return int(answer) in _BEST, ""
    except Exception:
        return False, "Give the best k as a whole number."


def _ok_test(answer):
    try:
        return any(abs(float(answer) - _test_acc(k)) <= 0.006 for k in _BEST), ""
    except Exception:
        return False, "Give the accuracy as a number such as 0.93."


_EXPECT = {
    1: ([len(va) for _, va in _kf.split(_Xtr)], "Loop over kf.split(X_train_n) and take len() of the second part of each pair."),
    2: (round(_cv(3), 3), "For each fold: fit on X_train_n[train_index], predict X_train_n[validation_index], score against y_train[validation_index], then average the five scores."),
    3: (_CV, "Loop over k_values, use n_neighbors=k inside the fold loop, and append one rounded average per k."),
    4: (_ok_best, "np.argmax(accuracy_k) gives the position of the best accuracy, use it to look up the k in k_values."),
    5: (_ok_test, "Fit KNeighborsClassifier(n_neighbors=best k) on all of X_train_n and score it on X_test_n."),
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
