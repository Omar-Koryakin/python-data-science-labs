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


from sklearn.preprocessing import StandardScaler as _SS

_wine = datasets.load_wine()
_names = _wine.feature_names
_raw = _wine.data.astype(float)
_scaled = _SS().fit_transform(_raw)


def _blow(data, column, factor):
    out = data.copy()
    out[:, column] = out[:, column] * factor
    return out


def _shares(data):
    s = np.linalg.svd(data - data.mean(axis=0), compute_uv=False)
    v = s ** 2 / (len(data) - 1)
    return v / v.sum()


def _need(shares, wanted):
    return int(np.argmax(np.cumsum(shares) >= wanted - 1e-12)) + 1


def _ok_blow(fn):
    data = np.arange(12, dtype=float).reshape(4, 3)
    before = data.copy()
    try:
        got = np.asarray(fn(data, 1, 10), dtype=float)
    except Exception as error:
        return False, f"Your function stopped with: {error}."
    if not np.array_equal(data, before):
        return False, "The original table was changed. Work on a copy: data.copy()."
    want = before.copy()
    want[:, 1] *= 10
    if got.shape != want.shape or not np.allclose(got, want):
        return False, "Only the column with the given position should be multiplied by the factor."
    return True, ""


def _ok_shares(fn):
    for data in (_scaled, _raw[:, :5]):
        try:
            got = np.asarray(fn(data), dtype=float)
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        if got.shape != (data.shape[1],) or not np.allclose(got, _shares(data), atol=1e-8):
            return False, "Centre the columns, take the singular values s, square them and divide by their sum (the shares add up to 1)."
    return True, ""


def _ok_need(fn):
    shares = np.array([0.5, 0.3, 0.15, 0.05])
    for wanted in (0.4, 0.5, 0.8, 0.95, 1.0):
        try:
            got = int(fn(shares, wanted))
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        if got != _need(shares, wanted):
            return False, f"With wanted = {wanted} the answer is {_need(shares, wanted)}, yours is {got}."
    return True, ""


_blown = _blow(_scaled, 0, 2000)
_sh_s, _sh_b, _sh_r = _shares(_scaled), _shares(_blown), _shares(_raw)
_dom = _names[int(np.argmax(_raw.var(axis=0)))]

_EXPECT = {
    1: (_ok_blow, "Make a copy, multiply result[:, column] by factor, and return the copy."),
    2: (_arr(_blown), "Call blow_up(X_scaled, 0, 2000)."),
    3: (_ok_shares, "Centre with data - data.mean(axis=0), take the singular values, square them and divide by the sum."),
    4: (_ok_need, "Add the shares up one by one and count the components until the running total reaches wanted."),
    5: (_arr(_sh_s), "Call variance_shares(X_scaled)."),
    6: (_arr(_sh_b), "Call variance_shares(X_blown)."),
    7: (_whole(_need(_sh_s, 0.9)), "Call components_needed(shares_scaled, 0.90)."),
    8: (_whole(_need(_sh_b, 0.9)), "Call components_needed(shares_blown, 0.90)."),
    9: (_arr(_sh_r), "Call variance_shares(X_raw)."),
    10: (_whole(_need(_sh_r, 0.9)), "Call components_needed(shares_raw, 0.90)."),
    11: (_num(round(float(_sh_r[0]), 3), 0.0015), "It is shares_raw[0], rounded to 3 decimals."),
    12: (_word(_dom), "np.argmax(X_raw.var(axis=0)) is the position of the largest variance. Use it on names."),
    13: (_whole(_need(_sh_s, 0.9)), "It is the same number as n_scaled."),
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
