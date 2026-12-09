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


_waits = [18, 22, 20, 25, 19, 21, 90]
_without = [18, 22, 20, 25, 19, 21]


def _ok_median(fn):
    for values, want in [([3, 1, 2], 2), ([4, 1, 3, 2], 2.5), ([5], 5), (_waits, 21), (_without, 20.5), ([10, 2, 8, 4, 6, 12], 7)]:
        try:
            got = fn(list(values))
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        if got is None or abs(float(got) - want) > 1e-9:
            return False, f"For {values} the median is {want}, your function gives {got}."
    return True, ""


def _ok_mode(fn):
    for values, want in [([16, 3, 27, 16, 3, 16, 27], [16]), ([1, 2, 2, 3, 3], [2, 3]), ([4, 5, 6], []), (["a", "b", "a"], ["a"])]:
        try:
            got = fn(list(values))
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        try:
            same = sorted(got) == want
        except Exception:
            same = False
        if not same:
            return False, f"For {values} the mode is {want}, your function gives {got}."
    return True, ""


_EXPECT = {
    1: (round(sum(_waits) / 7, 2), "Add up the list with sum(waits), divide by len(waits) and round to 2 decimals."),
    2: (round(sum(_without) / 6, 2), "Make a copy of the list, remove the biggest value with .remove(max(...)), then work out the mean again."),
    3: (_ok_median, "Sort the list. For an odd n take the value at position (n + 1) / 2, for an even n average the two middle values."),
    4: ([21, 20.5], "Call median(waits) and median(waits_without); put the answers in the two names."),
    5: (_ok_mode, "Count how often each value appears, find the highest count, and return the values that reach it."),
    6: ([["M"], []], "common_size is a list with the most common size. No waiting time repeats, so no_mode is an empty list."),
    7: ("median", "The mean is pulled up by the outlier. The median stays in the middle."),
}


def _same(expected, answer, tol=0.006):
    """Compares an answer with the expected value; numbers get a small tolerance."""
    if isinstance(expected, dict):
        try:
            got = dict(answer)
        except Exception:
            return False
        return set(got) == set(expected) and all(_same(expected[k], got[k], tol) for k in expected)
    if isinstance(expected, type):
        return answer is expected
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
    if answer is None or (isinstance(answer, (list, tuple)) and any(a is None for a in answer)):
        raise NotYet(f"Question {number}: no answer yet. {hint}")
    if callable(expected) and not isinstance(expected, type):
        ok, message = expected(answer)
        if not ok:
            raise NotYet(f"Question {number}: not yet. {message or hint} {hint if message else ''}".strip())
    elif not _same(expected, answer):
        raise NotYet(f"Question {number}: not yet. {hint}")
    print(f"Question {number}: Correct.")
