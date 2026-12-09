"""The checks of this lab. Each one works out the right answer from the data itself, then compares it with yours."""
import numpy as np
import pandas as pd
from sklearn import datasets


class NotYet(AssertionError):
    """A check that is not passed yet: shown as one friendly line, without the long error printout."""


def _show_short(shell, etype, value, tb, tb_offset=None):
    print(str(value))
    return []


try:   # inside Jupyter: show a failed check as one line
    get_ipython().set_custom_exc((NotYet,), _show_short)  # noqa: F821
except Exception:
    pass


def _arr(expected, sign_safe=False, atol=1e-6):
    """A check for a number array. sign_safe: a column of a PCA result may come out with the opposite sign."""
    expected = np.asarray(expected, dtype=float)

    def ok(answer):
        try:
            got = np.asarray(answer, dtype=float)
        except Exception:
            return False, "Give numbers (a NumPy array)."
        if got.shape != expected.shape:
            return False, f"Your answer has shape {got.shape}, the right shape is {expected.shape}."
        if sign_safe:
            return bool(np.allclose(np.abs(got), np.abs(expected), atol=atol, rtol=1e-5)), ""
        return bool(np.allclose(got, expected, atol=atol, rtol=1e-5)), ""
    return ok


def _num(expected, tol=0.0015):
    def ok(answer):
        if isinstance(answer, (str, bytes, bool, np.bool_)) or answer is None:
            return False, "Give a number."
        try:
            return abs(float(answer) - float(expected)) <= tol, ""
        except Exception:
            return False, "Give a number."
    return ok


def _whole(expected):
    def ok(answer):
        try:
            return int(answer) == int(expected) and float(answer) == int(expected), ""
        except Exception:
            return False, "Give a whole number."
    return ok


def _word(expected):
    def ok(answer):
        return isinstance(answer, str) and answer.strip().lower() == expected.lower(), "Give the name as text, for example \"proline\"."
    return ok


def _sign_equal(got, expected, atol=1e-6):
    return np.allclose(np.abs(np.asarray(got, dtype=float)), np.abs(np.asarray(expected, dtype=float)), atol=atol, rtol=1e-5)


def _eig_sorted(cov):
    values, vectors = np.linalg.eigh(cov)
    order = np.argsort(values)[::-1]
    return values[order], vectors[:, order]


_wine = datasets.load_wine()
_y = _wine.target
_X = _wine.data.astype(float)
_X = (_X - _X.mean(axis=0)) / _X.std(axis=0)
_X = np.column_stack([_X, _X[:, 0] * 2.54, _X[:, 1] + _X[:, 2]])


def _svd(x):
    return np.linalg.svd(x - x.mean(axis=0), full_matrices=False)


def _intrinsic(s, n, wanted):
    share = (s ** 2 / (n - 1)) / (s ** 2 / (n - 1)).sum()
    return int(np.searchsorted(np.cumsum(share), wanted - 1e-12) + 1)


def _ok_pca(fn):
    x = _X[:60, :5]
    try:
        u, s, vt = fn(x)
    except Exception as error:
        return False, f"Return three things: u, s, vt. Your function stopped with: {error}."
    _u, _s, _vt = _svd(x)
    if np.asarray(u).shape != _u.shape or np.asarray(s).shape != _s.shape or np.asarray(vt).shape != _vt.shape:
        return False, "The shapes are not right. Use full_matrices=False."
    if not np.allclose(s, _s, atol=1e-6):
        return False, "The singular values are not right. Subtract the mean of every column first."
    if not np.allclose((np.asarray(u) * np.asarray(s)) @ np.asarray(vt), x - x.mean(axis=0), atol=1e-6):
        return False, "u, s and vt do not rebuild the centred data. Return them in the order u, s, vt."
    return True, ""


def _ok_intrinsic(fn):
    s = np.array([4.0, 3.0, 2.0, 1.0, 0.5])
    for n, wanted in [(11, 0.5), (11, 0.8), (11, 0.98), (50, 0.999)]:
        want = _intrinsic(s, n, wanted)
        try:
            got = int(fn(s, n, wanted))
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        if got != want:
            return False, f"With wanted = {wanted} the answer is {want}, yours is {got}."
    return True, ""


def _ok_independent(fn):
    s = np.array([5.0, 3.0, 1e-3, 1e-7, 1e-12, 0.0])
    try:
        got = int(fn(s, 101))
        got2 = int(fn(s, 101, 1e-3))
    except Exception as error:
        return False, f"Your function stopped with: {error}."
    want = int(np.sum(s ** 2 / 100 > 1e-9))
    want2 = int(np.sum(s ** 2 / 100 > 1e-3))
    if got != want or got2 != want2:
        return False, "Count the eigenvalues s ** 2 / (n_rows - 1) that are bigger than epsilon."
    return True, ""


def _ok_reduce(fn):
    for wanted in (0.9, 0.98):
        u, s, vt = _svd(_X)
        k = _intrinsic(s, len(_X), wanted)
        try:
            got = np.asarray(fn(_X, wanted), dtype=float)
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        if got.shape != (len(_X), k):
            return False, f"With wanted = {wanted} the result must have {k} columns, yours has shape {got.shape}."
        if not _sign_equal(got, u[:, :k] * s[:k]):
            return False, "The numbers are not the projection yet. Multiply the first k columns of u by the first k values of s."
    return True, ""


_u0, _s0, _vt0 = _svd(_X)
_n90 = _intrinsic(_s0, len(_X), 0.90)
_small = _u0[:, :_n90] * _s0[:_n90]
_tr, _te = None, None
from sklearn.model_selection import train_test_split as _tts
from sklearn.neighbors import KNeighborsClassifier as _KNN
_tr, _te = _tts(np.arange(len(_y)), test_size=0.25, random_state=0)
_acc_full = _KNN(n_neighbors=5).fit(_X[_tr], _y[_tr]).score(_X[_te], _y[_te])
_acc_small = _KNN(n_neighbors=5).fit(_small[_tr], _y[_tr]).score(_small[_te], _y[_te])

_EXPECT = {
    1: (_ok_pca, "Centre with x - x.mean(axis=0), call np.linalg.svd(centred, full_matrices=False) and return u, s, vt."),
    2: (_ok_intrinsic, "eigenvalues = s ** 2 / (n_rows - 1); divide by their sum, add them up from the first until the total reaches wanted."),
    3: (_whole(_n90), "Call intrinsic_dimension(s, len(X), 0.90)."),
    4: (_ok_independent, "Count the eigenvalues, s ** 2 / (n_rows - 1), that are bigger than epsilon."),
    5: (_whole(13), "Call independent_features(s, len(X)). Two columns are copies in disguise, so 15 columns give fewer."),
    6: (_ok_reduce, "my_pca, then k = intrinsic_dimension(...), then return u[:, :k] * s[:k]."),
    7: (_arr(_small, sign_safe=True), "Call reduce(X, 0.90)."),
    8: (_num(_acc_full, 0.0015), "Fit KNeighborsClassifier(n_neighbors=5) on X[idx_train], y[idx_train], then use .score on the test rows and round to 3 decimals."),
    9: (_num(_acc_small, 0.0015), "The same classifier, now with X_small[idx_train] and X_small[idx_test]. Round to 3 decimals."),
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
