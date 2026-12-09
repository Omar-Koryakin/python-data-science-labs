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


def _run(label, fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs), ""
    except Exception as error:
        return None, f"Your function stopped with: {error}."


def _cases(fn, cases):
    for args, kwargs, expected in cases:
        got, message = _run("", fn, *args, **kwargs)
        if message:
            return False, message
        if got is None:
            return False, "Your function gives back nothing yet: finish it with return."
        if not _same(expected, got):
            shown = ", ".join([repr(a) for a in args] + [f"{k}={v!r}" for k, v in kwargs.items()])
            return False, f"With ({shown}) it gives {got!r}, but it should give {expected!r}."
    return True, ""


def _doc(fn):
    text = (getattr(fn, "__doc__", None) or "").strip()
    if len(text) < 10 or text.upper().startswith("TODO"):
        return False, "Add a docstring (a sentence in triple quotes) right under the def line."
    return True, ""


def _mult(fn):
    return _cases(fn, [((4, 6), {}, 24), ((-2, 5), {}, -10), ((3, 0.5), {}, 1.5)])


def _price(fn):
    return _cases(fn, [((5,), {}, 5), ((5, 3), {}, 15), ((), {"price": 2, "quantity": 4}, 8)])


def _avg(fn):
    ok, message = _cases(fn, [((10, 20), {}, 15.0), ((3, 4), {}, 3.5), ((-2, 2), {}, 0.0)])
    return (ok, message) if not ok else _doc(fn)


def _fahr(fn):
    ok, message = _cases(fn, [((0,), {}, 32.0), ((100,), {}, 212.0), ((37,), {}, 98.6)])
    return (ok, message) if not ok else _doc(fn)


def _old(fn):
    ok, message = _cases(fn, [((20,), {}, True), ((16,), {}, False), ((18,), {}, True), ((16, 16), {}, True), ((20, 21), {}, False)])
    return (ok, message) if not ok else _doc(fn)


_EXPECT = {
    1: (_mult, "Use return x * y inside the function."),
    2: (_price, "Write def total_price(price, quantity=1): and return price * quantity."),
    3: (_avg, "Return (a + b) / 2, and write a docstring in triple quotes under the def line."),
    4: ((15.0, 20), "average(10, 20) is 15.0 and total_price(4, 5) is 20."),
    5: (_fahr, "Return celsius * 9 / 5 + 32, with a docstring."),
    6: (_old, "Return age >= limit, with limit=18 as the default, and add a docstring."),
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
