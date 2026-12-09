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


from sklearn.datasets import make_moons
from sklearn.metrics.pairwise import polynomial_kernel, rbf_kernel
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

_X, _y = make_moons(n_samples=200, noise=0.25, random_state=4)
_Xtr, _Xte, _ytr, _yte = train_test_split(_X, _y, test_size=0.3, random_state=0)
_models = {g: SVC(kernel="rbf", gamma=g).fit(_Xtr, _ytr) for g in [0.1, 1, 10, 100]}


def _ok_rbf(fn):
    rng = np.random.default_rng(2)
    for gamma in (0.5, 2.0):
        A, B = rng.random((4, 2)), rng.random((3, 2))
        try:
            got = np.asarray(fn(A, B, gamma), dtype=float)
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        if got.shape != (4, 3):
            return False, "Return a table with one row per point of A (4) and one column per point of B (3)."
        if not np.allclose(got, rbf_kernel(A, B, gamma=gamma), atol=1e-6):
            return False, "The numbers differ from scikit-learn's rbf_kernel. Use np.exp(-gamma * squared distance), with the minus sign."
    return True, ""


_EXPECT = {
    1: ({g: round(float(np.exp(-g)), 3) for g in [0.5, 1, 3]}, "np.exp(-gamma * 1 ** 2) for each gamma."),
    2: ([round(float(np.exp(-d ** 2)), 3) for d in [0, 1, 2]], "np.exp(-1 * d ** 2) for d in 0, 1, 2."),
    3: (_ok_rbf, "For every pair of points: np.exp(-gamma * ((a - b) ** 2).sum()), in a list of lists inside np.array."),
    4: (36.0, "With gamma 1 and coef0 1 it is (1 * 5 + 1) ** 2."),
    5: ({k: round(float(SVC(kernel=k).fit(_Xtr, _ytr).score(_Xte, _yte)), 3) for k in ["linear", "poly", "rbf", "sigmoid"]}, "Fit SVC(kernel=k) on X_train, y_train for each of the four names and score on X_test, y_test."),
    6: ({g: round(float(m.score(_Xtr, _ytr)), 3) for g, m in _models.items()}, "Fit SVC(kernel=\"rbf\", gamma=g) for each g and score on X_train, y_train."),
    7: ({g: round(float(m.score(_Xte, _yte)), 3) for g, m in _models.items()}, "The same models, scored on X_test, y_test."),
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
