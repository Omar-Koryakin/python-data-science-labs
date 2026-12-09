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



def _ok_homogeneous(fn):
    cases = [([1, 2, 3], True), ([1, "a"], False), (["a"], True), ([], True), ([1, 2.0], False), ([True, 7, 3.5, "text"], False), (["x", "y"], True)]
    for values, want in cases:
        try:
            got = fn(list(values))
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        if got is not want and got != want:
            return False, f"For {values} the answer is {want}, your function gives {got}."
        if not isinstance(got, bool):
            return False, "Return True or False."
    return True, ""


def _ok_version(answer):
    return answer == np.__version__, ""


_EXPECT = {
    1: (_ok_version, "Write import numpy as np, then numpy_version = np.__version__."),
    2: (list(range(10)), "list(range(10)) gives the numbers from 0 to 9."),
    3: ([str(n) for n in range(10)], "Create an empty list, loop over numbers and append str(n)."),
    4: ([int, str], "type(numbers[0]) is int and type(texts[0]) is str. Give the types themselves, not text."),
    5: ([bool, int, float, str], "Loop over mixed and append type(value) to the list, in the same order."),
    6: (_ok_homogeneous, "Collect the different types you meet; the list is homogeneous when there is at most one."),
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
