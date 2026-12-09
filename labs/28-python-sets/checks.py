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


def _first(answer):
    try:
        colors, how_many, kind = answer
    except Exception:
        return False, ""
    return (isinstance(colors, set) and colors == {"red", "green", "blue"} and how_many == 3 and kind is set), ""


def _pop(answer):
    try:
        taken, left, bag = answer
    except Exception:
        return False, ""
    return (taken in (1, 2, 3) and left == 2 and isinstance(bag, set) and taken not in bag and len(bag) == 2), ""


_EXPECT = {
    1: (_first, "Write the curly brackets with the five values; the set keeps red, green and blue once: 3 values."),
    2: (({"red", "green", "blue", "pink"}, 4), "colors.add('pink') makes 4 values; adding red again changes nothing."),
    3: (_pop, "pop removes and returns one value, so the set has 2 values left and taken is no longer in it."),
    4: ((False, True, False), "A set cannot be indexed, it can be changed, and it never holds a value twice."),
    5: (({"Ana", "Ben", "Cy"}, 3, True), "Ana is only counted once: the set holds Ana, Ben and Cy."),
    6: (({0, 1, 2, 3, 4, 5, 6, 7}, 8), "range(8) gives 0 to 7; the numbers already in the set are not added twice."),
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
