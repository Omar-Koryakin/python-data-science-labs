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



def _ok_z(fn):
    for args in [(72, 60, 8), (68, 55, 5), (50, 50, 3), (10, 14, 2)]:
        try:
            got = fn(*args)
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        want = (args[0] - args[1]) / args[2]
        if got is None or abs(float(got) - want) > 1e-9:
            return False, f"For value {args[0]}, mean {args[1]} and sd {args[2]} the z score is {want}, your function gives {got}."
    return True, ""


_counts = {}
for _a in range(1, 7):
    for _b in range(1, 5):
        _counts[_a + _b] = _counts.get(_a + _b, 0) + 1

_EXPECT = {
    1: ({face: 0.125 for face in range(1, 9)}, "A dictionary with the keys 1 to 8, each with the probability 1 / 8 rounded to 3 decimals."),
    2: (0.5, "Add die_table[2], die_table[4], die_table[6] and die_table[8]."),
    3: (_counts, "Loop over six in range(1, 7) and four in range(1, 5), add them and count each sum in a dictionary."),
    4: ([24, round(_counts[7] / 24, 3)], "n_pairs is the total of all the counts, p_seven is the count of 7 divided by n_pairs."),
    5: (_ok_z, "Subtract the mean from the value, then divide by the standard deviation."),
    6: ([1.5, 2.6], "Maths: (72 - 60) / 8. French: (68 - 55) / 5."),
    7: ("french", "Compare the two z scores: the bigger one is further above the class mean."),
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
