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


def _types(expected):
    def ok(answer):
        try:
            got = tuple(answer)
        except Exception:
            return False, "Give the values together as the check cell does."
        if len(got) != len(expected):
            return False, ""
        for g, e in zip(got, expected):
            if isinstance(e, type):
                if g is not e:
                    return False, f"One of the types is {g}, but it should be {e}."
            elif type(g) is not type(e) or g != e:
                return False, f"A value should be {e!r}, not {g!r} (check the type as well)."
        return True, ""
    return ok


_EXPECT = {
    1: (_types((int, float)), "34 has no decimal point (int) and 3.4 has one (float). Use type(whole) and type(decimal)."),
    2: (_types((True, False, bool)), "Write True and False with a capital first letter and no quotes, then use type(is_open)."),
    3: (_types((3.5, 3)), "7 / 2 is 3.5 (a float) and int(3.5) is 3, a whole number."),
    4: (_types((9, 9.0, 8)), "float(9) gives 9.0 and int(8.9) gives 8, because int cuts the decimals off."),
    5: (_types((3.4, 3, 2)), "17 / 5 is 3.4, int(3.4) is 3, and 17 - 3 * 5 leaves 2."),
    6: (_types((float, int)), "A division always gives a float, and int() turns it into an integer."),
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
