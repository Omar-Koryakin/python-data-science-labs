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



def _ok_stack(answer):
    try:
        arr, shape = answer
    except Exception:
        return False, "Give two answers: stack and stack_shape."
    want = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
    if not isinstance(arr, np.ndarray) or arr.shape != (2, 2, 2) or not np.array_equal(arr, want):
        return False, "stack is a pair of 2D arrays inside one more pair of square brackets."
    if tuple(shape) != (2, 2, 2):
        return False, "stack_shape is stack.shape."
    return True, ""


_EXPECT = {
    1: ([3, (2, 3, 4), 24], "Use the attributes cube.ndim, cube.shape and cube.size (no brackets after them)."),
    2: (_ok_stack, "np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]]) and stack.shape."),
    3: ([5, 9, 3], "scores[0] is the first value, scores[-1] the last one, scores[-3] the third from the end."),
    4: ([10, 5], "Rows and columns both start at 0, or at -1 from the end: table[-1, -1] and table[1, 2]."),
    5: (3, "table[-1, 0]: the last row, the first column."),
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
