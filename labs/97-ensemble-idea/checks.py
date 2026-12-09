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


_acc = np.array([0.60, 0.65, 0.70, 0.70, 0.75])
_correct = np.random.default_rng(0).random((10000, 5)) < _acc
_copy = _correct.copy()
_copy[:, 3] = _copy[:, 2]
_copy[:, 4] = _copy[:, 2]

_EXPECT = {
    1: ([round(float(e), 2) for e in 1 - _acc], "An error is 1 - accuracy, so the first one is 1 - 0.60."),
    2: (round(float(1 - np.prod(1 - _acc)), 3), "Use np.prod on the list of errors, then take 1 minus the result."),
    3: (round(float(_correct.any(axis=1).mean()), 3), "Start with rng = np.random.default_rng(0) and correct = rng.random((10000, 5)) < accuracy, then take correct.any(axis=1).mean()."),
    4: (round(float((_correct.sum(axis=1) >= 3).mean()), 3), "Count the right forecasters per day with correct.sum(axis=1), keep the days with 3 or more, and take the mean."),
    5: (round(float((_copy.sum(axis=1) >= 3).mean()), 3), "Copy columns 3 and 4 from column 2, then count 3 or more right forecasters per day."),
    6: (round(float(_correct[:, 2].mean()), 3), "Take the mean of column 2 of correct."),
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
