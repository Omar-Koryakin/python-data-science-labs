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


_EXPECT = {
    1: (66, "4 + 8 + 15 + 16 + 23 is 66: add price to total inside the loop."),
    2: (3, "15, 16 and 23 are more than 10."),
    3: (3, "I, love, Python: the loop stops at the third word."),
    4: (3, "5, 7 and 3 are kept; each 0 is skipped with continue."),
    5: (2, "Indexes start from 0: red 0, green 1, blue 2."),
    6: ((2, 320), "The first score of 90 or more is at position 2; 75 + 90 + 55 + 100 is 320."),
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
