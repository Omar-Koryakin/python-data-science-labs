"""The checks of this lab. Each one works out the right answer from the data itself, then compares it with yours."""
import numpy as np


class NotYet(AssertionError):
    """A check that is not passed yet: shown as one friendly line, without the long error printout."""


def _show_short(shell, etype, value, tb, tb_offset=None):
    print(str(value))
    return []


try:   # inside Jupyter: show a failed check as one line
    get_ipython().set_custom_exc((NotYet,), _show_short)  # noqa: F821
except Exception:
    pass

_home = np.array([0, 0])
_shops = {"bakery": np.array([3, 0]), "pharmacy": np.array([2, 2]), "library": np.array([1, 4]), "cafe": np.array([5, 1])}
_eu = {n: float(np.sqrt(((p - _home) ** 2).sum())) for n, p in _shops.items()}
_ma = {n: int(np.abs(p - _home).sum()) for n, p in _shops.items()}
_sam = np.array([30, 40000.0])
_people = {"Ana": np.array([31, 52000.0]), "Ben": np.array([45, 40500.0])}
_raw = {n: float(np.sqrt(((p - _sam) ** 2).sum())) for n, p in _people.items()}
_scaled = {n: float(np.sqrt((((p - _sam) / np.array([1, 1000])) ** 2).sum())) for n, p in _people.items()}

_EXPECT = {
    1: (round(_eu["pharmacy"], 2), "Euclidean: np.sqrt of (east difference squared + north difference squared), rounded to 2 decimals."),
    2: (_ma["pharmacy"], "Manhattan: np.abs of each difference, added together, no squares and no square root."),
    3: (min(_eu, key=_eu.get), "Compute the Euclidean distance from home to each shop and take the name with the smallest one."),
    4: (min(_ma, key=_ma.get), "Compute the Manhattan distance from home to each shop and take the name with the smallest one."),
    5: (min(_eu, key=_eu.get) == min(_ma, key=_ma.get), "Compare answer_3 and answer_4 with ==, the result is True or False."),
    6: (min(_raw, key=_raw.get), "Euclidean distance on the raw numbers: the salary difference is in thousands, so it swamps the age difference."),
    7: (min(_scaled, key=_scaled.get), "Divide the salaries by 1000 for Sam, Ana and Ben first, then measure the Euclidean distance again."),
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
