"""The checks of this lab. Each one works out the right answer itself, then compares it with yours."""
import numpy as np


class NotYet(AssertionError):
    """A check that is not passed yet: shown as one friendly line, without the long error printout."""


def _show_short(shell, etype, value, tb, tb_offset=None):
    if isinstance(value, NameError):
        print(f"Not yet: {value}. Write the code of the step above and run its cell first, then run this check again.")
    else:
        print(str(value))
    return []


try:   # inside Jupyter: show a failed check as one line
    get_ipython().set_custom_exc((NotYet, NameError), _show_short)  # noqa: F821
except Exception:
    pass


def _types(answer):
    try:
        point, kind, third = answer
    except Exception:
        return False, ""
    if kind is not tuple:
        return False, "Use type(point) to get the type: it must be a tuple."
    return _same((3, 4, 5.5), point) and third == 5.5, "point is (3, 4, 5.5) and its item at index 2 is 5.5."


def _one(answer):
    try:
        empty, one = answer
    except Exception:
        return False, ""
    return (isinstance(empty, tuple) and len(empty) == 0 and isinstance(one, tuple) and one == (7,)), ""


_EXPECT = {
    1: (_types, "Use round brackets: point = (3, 4, 5.5)."),
    2: (_one, "An empty tuple is (), and a tuple with one item needs a comma: (7,)."),
    3: ((4, "red", 2.5), "Write the three values with commas and no brackets: packed = 4, 'red', 2.5."),
    4: ((4, "red", 2.5, False), "number, colour, size = packed unpacks in order. A tuple cannot be changed, so tuple_is_mutable is False."),
    5: ((3, 2), "A appears 3 times, and C is at index 2 (indexes start from 0)."),
    6: ((3, 1, 255, 128, 0), "10 appears 3 times and first at index 1; unpack with red, green, blue = colour_code."),
}


def _same(expected, answer, tol=0.006):
    """Compares an answer with the expected value; numbers get a small tolerance, text must match exactly."""
    if isinstance(expected, dict):
        if not isinstance(answer, dict):
            return False
        return set(answer) == set(expected) and all(_same(expected[k], answer[k], tol) for k in expected)
    if isinstance(expected, (list, tuple)):
        if not isinstance(answer, (list, tuple)) or type(answer) is not type(expected):
            return False
        return len(answer) == len(expected) and all(_same(e, g, tol) for e, g in zip(expected, answer))
    if isinstance(expected, (set, frozenset)):
        return isinstance(answer, (set, frozenset)) and set(answer) == set(expected)
    if isinstance(expected, (bool, np.bool_)):
        return isinstance(answer, (bool, np.bool_)) and bool(answer) == bool(expected)
    if isinstance(expected, str):
        return isinstance(answer, str) and answer == expected
    if expected is None:
        return answer is None
    if isinstance(answer, (str, bytes)) or answer is None or isinstance(answer, (bool, np.bool_)):
        return False
    if isinstance(expected, int) and isinstance(answer, float) and not float(answer).is_integer():
        return False
    try:
        return abs(float(answer) - float(expected)) <= (tol if isinstance(expected, float) else 0)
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
