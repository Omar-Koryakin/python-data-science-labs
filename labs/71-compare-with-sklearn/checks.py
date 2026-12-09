"""The checks of this lab. Each one works out the right answer from the data itself, then compares it with yours."""
import numpy as np
from sklearn import datasets
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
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

_w = datasets.load_wine()
_Xtr, _Xte, _ytr, _yte = train_test_split(_w.data, _w.target, test_size=0.25, shuffle=True, random_state=3)
_norm = Normalizer().fit(_Xtr)
_Xtr, _Xte = _norm.transform(_Xtr), _norm.transform(_Xte)


def _sk(**settings):
    return KNeighborsClassifier(**settings).fit(_Xtr, _ytr).predict(_Xte)


def _scratch(k):
    out = []
    for point in _Xte:
        d = np.sqrt(((_Xtr - point) ** 2).sum(axis=1))
        out.append(int(np.bincount(_ytr[np.argsort(d, kind="stable")[:k]], minlength=3).argmax()))
    return np.array(out)


_EXPECT = {
    1: (_sk(n_neighbors=5), "Create KNeighborsClassifier(n_neighbors=5), call knn.fit(X_train_n, y_train), then knn.predict(X_test_n)."),
    2: (round(accuracy_score(_yte, _sk(n_neighbors=5)), 3), "Use accuracy_score(y_test, y_pred_sklearn) and round it to 3 decimals."),
    3: (bool(np.array_equal(_scratch(5), _sk(n_neighbors=5))), "Run knn_from_scratch(X_train_n, y_train, X_test_n, 5) and compare both lists with np.array_equal."),
    4: (round(accuracy_score(_yte, _scratch(5)), 3), "Use accuracy_score(y_test, y_pred_scratch) and round it to 3 decimals."),
    5: (round(accuracy_score(_yte, _sk(n_neighbors=7, metric="manhattan")), 3), "Pass n_neighbors=7 and metric=\"manhattan\" to KNeighborsClassifier, fit on the normalised training data, predict the test data."),
    6: (round(accuracy_score(_yte, _sk(n_neighbors=7, weights="distance")), 3), "Pass n_neighbors=7 and weights=\"distance\" to KNeighborsClassifier, fit on the normalised training data, predict the test data."),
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
