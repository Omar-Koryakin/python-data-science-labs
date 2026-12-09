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


import os
_picture = np.load("data/picture.npy") if os.path.exists("data/picture.npy") else None
_mu = float(_picture.mean())
_u, _s, _vt = np.linalg.svd(_picture - _mu, full_matrices=False)


def _ok_svd(fn):
    try:
        got = fn(_picture)
        u, s, vt = got
    except Exception as error:
        return False, f"Your function should return three things (u, s, vt). It stopped with: {error}."
    u, s, vt = np.asarray(u), np.asarray(s), np.asarray(vt)
    if u.shape != _u.shape or s.shape != _s.shape or vt.shape != _vt.shape:
        return False, f"The shapes are {u.shape}, {s.shape}, {vt.shape}. Use full_matrices=False."
    if not np.allclose(s, _s, atol=1e-6):
        return False, "The singular values are not right. Subtract x.mean() first, then call np.linalg.svd."
    if not np.allclose((u * s) @ vt, _picture - _mu, atol=1e-6):
        return False, "u, s and vt do not rebuild the centred picture. Return them in the order u, s, vt."
    return True, ""


def _rebuilt(k):
    return (_u[:, :k] * _s[:k]) @ _vt[:k, :] + _mu


def _ok_rebuild(fn):
    for k in (1, 5, 20, 64):
        try:
            got = np.asarray(fn(_u, _s, _vt, k, _mu), dtype=float)
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        if got.shape != _picture.shape:
            return False, f"The rebuilt picture must have shape {_picture.shape}, yours has {got.shape}."
        if not np.allclose(got, _rebuilt(k), atol=1e-6):
            return False, f"With k = {k} the picture is not right. Use only the first k columns of u, k values of s and k rows of vt, and add the mean."
    return True, ""


def _ratio(shape, k):
    n, d = shape
    return n * d / (k * (n + d + 1))


def _ok_ratio(fn):
    for shape, k in [((64, 96), 5), ((256, 256), 1), ((10, 10), 2), ((30, 50), 7)]:
        try:
            got = float(fn(shape, k))
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        if abs(got - _ratio(shape, k)) > 0.011:
            return False, f"For shape {shape} and k = {k} the answer is {round(_ratio(shape, k), 2)}, yours is {got}."
    return True, ""


def _var(s, k):
    return float((s[:k] ** 2).sum() / (s ** 2).sum())


def _ok_var(fn):
    for k in (1, 3, 10, len(_s)):
        try:
            got = float(fn(_s, k))
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        if abs(got - _var(_s, k)) > 1e-6:
            return False, f"With k = {k} the share should be {round(_var(_s, k), 4)}. Square the singular values first."
    return True, ""


def _ok_kept(answer):
    try:
        got = dict(answer)
    except Exception:
        return False, "Give a dictionary like {1: 0.5, 3: 0.6, 10: 0.7, 30: 0.8}."
    if set(got) != {1, 3, 10, 30}:
        return False, "The dictionary needs exactly the keys 1, 3, 10 and 30."
    return all(abs(float(got[k]) - _var(_s, k)) <= 0.0015 for k in got), ""


_k95 = next(k for k in range(1, len(_s) + 1) if _var(_s, k) >= 0.95)

_EXPECT = {
    1: (_ok_svd, "Centre with x - x.mean(), call np.linalg.svd(centred, full_matrices=False) and return u, s, vt."),
    2: ([round(float(v), 1) for v in _s[:3]], "The singular values are in s, from the largest. Round the first three to 1 decimal and put them in a list."),
    3: (_ok_rebuild, "(u[:, :k] * s[:k]) @ vt[:k, :] + mean uses only the first k components."),
    4: (_ok_ratio, "Stored numbers: k * (n + d + 1). Original numbers: n * d. Divide the original by the stored and round to 2 decimals."),
    5: (_num(round(_ratio((64, 96), 10), 2), 0.011), "Call your compression_ratio with picture.shape and 10."),
    6: (_ok_var, "Square the singular values, add up the first k squares and divide by the sum of all the squares."),
    7: (_ok_kept, "Use your variance_kept for k = 1, 3, 10 and 30 and round to 3 decimals."),
    8: (_whole(_k95), "Try k = 1, 2, 3, ... and stop at the first k where variance_kept is at least 0.95."),
    9: (_num(round(_ratio((64, 96), _k95), 2), 0.011), "Use compression_ratio(picture.shape, k_needed)."),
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
