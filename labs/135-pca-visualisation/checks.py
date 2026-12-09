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


from sklearn.decomposition import PCA as _PCA
from sklearn.preprocessing import StandardScaler as _SS
from sklearn.model_selection import train_test_split as _tts
from sklearn.neighbors import KNeighborsClassifier as _KNN


def _proj(x):
    c = x - x.mean(axis=0)
    u, s, vt = np.linalg.svd(c, full_matrices=False)
    return u[:, :2] * s[:2], float((s[:2] ** 2).sum() / (s ** 2).sum())


_cancer = _SS().fit_transform(datasets.load_breast_cancer().data)
_pts, _kc = _proj(_cancer)
_digits = datasets.load_digits()
_p = _PCA(n_components=2, svd_solver="full")
_d2 = _p.fit_transform(_digits.data)
_kd = float(_p.explained_variance_ratio_.sum())
_cen = {d: _d2[_digits.target == d].mean(axis=0) for d in range(10)}
_pairs = [(a, b) for a in range(10) for b in range(a + 1, 10)]
_closest = min(_pairs, key=lambda pr: np.linalg.norm(_cen[pr[0]] - _cen[pr[1]]))
_wine = datasets.load_wine()
_xw = _SS().fit_transform(_wine.data)
_w2, _kw = _proj(_xw)
_tr, _te = _tts(np.arange(len(_wine.target)), test_size=0.25, random_state=0)
_yw = _wine.target
_aa = _KNN(n_neighbors=5).fit(_xw[_tr], _yw[_tr]).score(_xw[_te], _yw[_te])
_a2 = _KNN(n_neighbors=5).fit(_w2[_tr], _yw[_tr]).score(_w2[_te], _yw[_te])


def _ok_project(fn):
    x = _xw[:, :6]
    try:
        got = np.asarray(fn(x), dtype=float)
    except Exception as error:
        return False, f"Your function stopped with: {error}."
    want = _proj(x)[0]
    if got.shape != want.shape:
        return False, f"The result must have one row per sample and 2 columns, yours has shape {got.shape}."
    return _sign_equal(got, want), "Subtract the mean of every column, run the SVD and return u[:, :2] * s[:2]."


def _ok_kept(fn):
    for x in (_xw[:, :6], _cancer[:, :10]):
        try:
            got = float(fn(x))
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        if abs(got - _proj(x)[1]) > 1e-6:
            return False, "Square the singular values, add the first two squares and divide by the sum of all the squares."
    return True, ""


def _ok_centres(answer):
    try:
        got = {int(k): np.asarray(v, dtype=float) for k, v in dict(answer).items()}
    except Exception:
        return False, "Give a dictionary {digit: array of two numbers}."
    if set(got) != set(range(10)) or any(v.shape != (2,) for v in got.values()):
        return False, "The dictionary needs the digits 0 to 9, each with an array of two numbers."
    if not np.allclose([got[d] for d in range(10)], [_cen[d] for d in range(10)], atol=1e-6):
        return False, "A centre is digits_2d[digits.target == d].mean(axis=0)."
    return True, ""


def _ok_pair(answer):
    try:
        got = tuple(int(v) for v in answer)
    except Exception:
        return False, "Give a tuple of two digits such as (2, 7)."
    return got == _closest, ""


_EXPECT = {
    1: (_ok_project, "Subtract the mean of every column, run the SVD and return u[:, :2] * s[:2]."),
    2: (_ok_kept, "Square the singular values, add the first two squares and divide by the sum of all the squares."),
    3: (_arr(_pts, sign_safe=True), "Call project_2d(X_cancer)."),
    4: (_num(round(_kc, 3), 0.0015), "Call variance_kept_2d(X_cancer) and round to 3 decimals."),
    5: (_arr(_d2, sign_safe=True), "pca.fit_transform(digits.data) gives 1797 rows and 2 columns."),
    6: (_num(round(_kd, 3), 0.0015), "Add up pca.explained_variance_ratio_ and round to 3 decimals."),
    7: (_ok_centres, "A centre is digits_2d[digits.target == d].mean(axis=0), for every digit d from 0 to 9."),
    8: (_ok_pair, "Try every pair (a, b) with a smaller than b and keep the pair with the smallest np.linalg.norm of the difference of the two centres."),
    9: (_arr(_w2, sign_safe=True), "Scale with StandardScaler().fit_transform(wine.data), then call project_2d on it."),
    10: (_num(round(_kw, 3), 0.0015), "Call variance_kept_2d(X_wine) and round to 3 decimals."),
    11: (_num(_aa, 0.0015), "Fit KNeighborsClassifier(n_neighbors=5) on X_wine[idx_train], y_wine[idx_train] and use .score on the test rows."),
    12: (_num(_a2, 0.0015), "The same classifier on wine_2d[idx_train] and test on wine_2d[idx_test]."),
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
