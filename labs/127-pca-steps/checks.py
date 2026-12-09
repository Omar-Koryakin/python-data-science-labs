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


_X = np.array([[4, 9], [6, 13], [7, 15], [9, 17], [10, 21], [12, 22], [13, 27], [15, 29]], dtype=float)
_mean = _X.mean(axis=0)
_A = _X - _mean
_C = _A.T @ _A / (len(_X) - 1)
_vals, _vecs = _eig_sorted(_C)
_M = datasets.load_iris().data
_Ai = _M - _M.mean(axis=0)
_ivals, _ivecs = _eig_sorted(_Ai.T @ _Ai / (len(_M) - 1))
_k = int(np.sum(np.cumsum(_ivals) / _ivals.sum() < 0.95)) + 1

_EXPECT = {
    1: (_arr(_mean), "The mean of each column: X.mean(axis=0) gives one number for each feature."),
    2: (_arr(_A), "Subtract the mean from every row: A = X - mean. Each column of A should then have mean 0."),
    3: (_arr(_C), "Use A.T @ A and divide by the number of plants minus 1. The result has 2 rows and 2 columns."),
    4: (_arr(_vals), "np.linalg.eigh puts the smallest eigenvalue first. Reverse the order so that the largest comes first."),
    5: (_arr(_vecs, sign_safe=True), "Each eigenvector is a column, and the columns must follow the same order as the eigenvalues: vectors[:, order]."),
    6: (_arr(_vals / _vals.sum()), "Divide the eigenvalues by their sum, so that the numbers add up to 1."),
    7: (_arr(_ivals), "Centre, build A.T @ A / (150 - 1), call np.linalg.eigh and sort from the largest to the smallest."),
    8: (_arr(_ivecs, sign_safe=True), "The eigenvectors are the columns, in the same order as the sorted eigenvalues."),
    9: (_whole(_k), "Add up the eigenvalues from the largest and stop when the total reaches 95 percent of the sum of all of them."),
    10: (_arr(_Ai @ _ivecs[:, :_k], sign_safe=True), "Multiply the centred data A_iris by the first k columns of iris_vectors."),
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
