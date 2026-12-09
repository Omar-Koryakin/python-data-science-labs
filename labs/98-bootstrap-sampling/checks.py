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


_h = np.array([158, 162, 165, 167, 170, 171, 173, 175, 178, 180, 183, 190])
_n = len(_h)
_s = np.random.default_rng(5).choice(_h, size=_n, replace=True)
_rng = np.random.default_rng(0)
_means = [_rng.choice(_h, size=_n, replace=True).mean() for _ in range(1000)]
_rows = np.random.default_rng(1).integers(0, 1000, size=1000)

_EXPECT = {
    1: (_s.tolist(), "Start with rng = np.random.default_rng(5), then sample = rng.choice(heights, size=n, replace=True), and give sample.tolist()."),
    2: (len(np.unique(_s)), "Count the different values with len(np.unique(sample))."),
    3: (_n - len(np.unique(_s)), "The original has 12 heights, so subtract the number of different heights in the sample."),
    4: (round(float(np.mean(_means)), 2), "Start with rng = np.random.default_rng(0), draw 1000 samples with rng.choice(heights, size=n, replace=True) and take the mean of their means."),
    5: (round(float(np.std(_means)), 2), "Use np.std on the list of 1000 means."),
    6: (round(1 - len(np.unique(_rows)) / 1000, 3), "Use rng = np.random.default_rng(1) and rows = rng.integers(0, 1000, size=1000); then 1 minus len(np.unique(rows)) / 1000."),
    7: ([round(float(v), 1) for v in np.percentile(_means, [2.5, 97.5])], "np.percentile(means, [2.5, 97.5]) gives both numbers."),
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
