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


def _basket(answer):
    try:
        basket, kind = answer
    except Exception:
        return False, ""
    if kind is not list:
        return False, "Use type(basket) to get the type."
    return _same(["apple", 3, 2.5, True], basket), "The list must hold apple, 3, 2.5 and True in this order."


_EXPECT = {
    1: (_basket, "Write basket = ['apple', 3, 2.5, True] and then type(basket)."),
    2: (([1, "two", 3], True, False), "nums[1] = 'two' changes the item at index 1. A list is mutable (True), a string is not (False)."),
    3: ((5, [10, 15, 20]), "Index 0 is the first item, and data[1:4] stops before index 4."),
    4: (([20, 25], []), "data[-3:-1] gives the items at -3 and -2. A slice whose start is after its end is an empty list."),
    5: ((["Ann", "Bo", "Zed", "Di"], ["Bo", "Zed"]), "team[2] = 'Zed' changes the third name; team[1:3] gives the second and third names."),
    6: ((3, ["Bo", "Zed"]), "The highest index is len(team) - 1 (3), and team[-3:-1] gives the middle two names."),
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
