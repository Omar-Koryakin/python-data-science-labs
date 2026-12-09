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


from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

_w = load_wine()
_Xtr, _Xte, _ytr, _yte = train_test_split(_w.data, _w.target, test_size=0.3, random_state=0)
_sc = StandardScaler().fit(_Xtr)
_A, _B = _sc.transform(_Xtr), _sc.transform(_Xte)
_ovr = OneVsRestClassifier(SVC(kernel="linear", C=1)).fit(_A, _ytr)

_r = np.random.default_rng(0)
_x = np.sort(_r.uniform(0, 5, 80))
_yy = np.sin(_x) + _r.normal(0, 0.15, 80)
_Xa, _Xb, _ya, _yb = train_test_split(_x.reshape(-1, 1), _yy, test_size=0.25, random_state=0)
_svr = SVR(kernel="rbf", C=10, epsilon=0.2).fit(_Xa, _ya)
_E = [0.05, 0.2, 0.5]

_EXPECT = {
    1: (len(_ovr.estimators_), "ovr.estimators_ holds one SVM per class."),
    2: (round(float(_ovr.score(_B, _yte)), 3), "ovr.score(X_test_s, y_test)."),
    3: (int(np.argmax(_ovr.decision_function(_B[:1]))), "np.argmax(ovr.decision_function(X_test_s[:1])) is the position of the biggest number, which is also the class."),
    4: (len(_svr.support_), "Fit SVR(kernel=\"rbf\", C=10, epsilon=0.2) on Xr_train, yr_train and count len(svr.support_)."),
    5: (int((np.abs(_ya - _svr.predict(_Xa)) > 0.2).sum()), "Count the training points where np.abs(yr_train - svr.predict(Xr_train)) is bigger than 0.2."),
    6: ({e: len(SVR(kernel="rbf", C=10, epsilon=e).fit(_Xa, _ya).support_) for e in _E}, "Fit an SVR for each epsilon and count len(model.support_)."),
    7: ({e: round(float(SVR(kernel="rbf", C=10, epsilon=e).fit(_Xa, _ya).score(_Xb, _yb)), 3) for e in _E}, "Fit an SVR for each epsilon on the training part and score it on Xr_test, yr_test."),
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
