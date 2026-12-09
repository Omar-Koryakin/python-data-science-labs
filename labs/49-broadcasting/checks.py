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


_a = np.array([1, 2, 3])


def _ok_broadcast(fn):
    cases = [((3,), (3,)), ((2, 3), (3,)), ((3, 1), (1, 3)), ((3,), (4,)), ((2, 3), (2,)), ((5, 1, 4), (3, 1)), ((4, 3), (3, 4)), ((1,), (6, 2))]
    for sa, sb in cases:
        try:
            got = fn(sa, sb)
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        try:
            np.broadcast_shapes(sa, sb)
            want = True
        except ValueError:
            want = False
        if got is not want and got != want:
            return False, f"For the shapes {sa} and {sb} the answer is {want}, your function gives {got}."
        if not isinstance(got, bool):
            return False, "Return True or False."
    return True, ""


_EXPECT = {
    1: (_a + 100, "Write a + 100: the 100 is stretched to the shape of a."),
    2: (np.ones((2, 3)) + _a, "grid + a adds a to each row of grid."),
    3: ([np.array([[0, 1, 2], [10, 11, 12], [20, 21, 22]]), (3, 3)], "column + row gives a 3 by 3 table, table.shape is (3, 3)."),
    4: (_ok_broadcast, "Pad the shorter shape with ones on the left, then compare the sizes pair by pair: they must be equal or one of them must be 1."),
    5: ([np.array([False, True, True, False]), 2], "marks >= 60 gives True or False for every mark. np.sum counts the True values."),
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
