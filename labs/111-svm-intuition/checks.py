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


from sklearn.datasets import make_blobs, make_circles
from sklearn.svm import SVC

_XL, _yL = make_blobs(n_samples=60, centers=[(-2, -2), (2, 2)], cluster_std=0.8, random_state=0)
_XR, _yR = make_circles(n_samples=200, factor=0.4, noise=0.08, random_state=1)
_svc = SVC(kernel="linear", C=1).fit(_XL, _yL)
_z = _XR[:, 0] ** 2 + _XR[:, 1] ** 2
_XRz = np.column_stack([_XR, _z])

_EXPECT = {
    1: (round(float(_svc.score(_XL, _yL)), 3), "SVC(kernel=\"linear\", C=1).fit(X_lines, y_lines), then .score(X_lines, y_lines)."),
    2: (len(_svc.support_vectors_), "len(svc.support_vectors_) counts the support vectors."),
    3: (True, "Fit a new SVC on X_lines[svc.support_] and y_lines[svc.support_] and compare the two coef_ arrays with np.allclose(..., atol=0.001)."),
    4: (round(float(SVC(kernel="linear").fit(_XR, _yR).score(_XR, _yR)), 3), "SVC(kernel=\"linear\").fit(X_ring, y_ring), then .score(X_ring, y_ring)."),
    5: (round(float(SVC(kernel="linear").fit(_XRz, _yR).score(_XRz, _yR)), 3), "z = x ** 2 + y ** 2 with the two columns of X_ring; np.column_stack([X_ring, z]) gives three columns."),
    6: ({l: round(float(_z[_yR == l].mean()), 3) for l in [0, 1]}, "Take the mean of z for the points where y_ring equals 0, then where it equals 1."),
    7: (round(float(SVC(kernel="rbf").fit(_XR, _yR).score(_XR, _yR)), 3), "SVC(kernel=\"rbf\").fit(X_ring, y_ring), then .score(X_ring, y_ring)."),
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
