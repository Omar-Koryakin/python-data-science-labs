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


_flips = ['T', 'T', 'H', 'T', 'H', 'H', 'H', 'H', 'T', 'T', 'H', 'T', 'H', 'H', 'H', 'H', 'T', 'T', 'H', 'T']
_rolls = [5, 1, 4, 3, 1, 1, 2, 6, 5, 4, 6, 3, 3, 1, 3, 4, 2, 6, 4, 5, 5, 6, 1, 2, 5, 5, 6, 6, 3, 6]


def _ok_exp(fn):
    for results, wanted in [(_flips, "T"), (_rolls, 6), (_rolls, 1), ([2, 2, 3, 4], 2)]:
        try:
            got = fn(list(results), wanted)
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        want = results.count(wanted) / len(results)
        if got is None or abs(float(got) - want) > 1e-9:
            return False, f"For {wanted} in {len(results)} results the answer is {round(want, 4)}, your function gives {got}."
    return True, ""


_tails = _flips.count("T")
_EXPECT = {
    1: ([20, _tails], "n_trials is the length of the list, n_tails is flips.count(\"T\")."),
    2: (round(_tails / 20, 3), "Divide the number of tails by the number of trials."),
    3: (10.0, "Multiply the probability 0.5 by the number of trials."),
    4: (_tails - 10.0, "The number of tails that happened minus expected_tails."),
    5: (_ok_exp, "Count the wanted result with results.count(wanted) and divide by len(results)."),
    6: ([round(_rolls.count(6) / 30, 3), 5.0], "exp_six is the share of sixes in rolls. Expected sixes: 30 times 1/6."),
    7: (3.5, "Add up face * (1 / 6) for the faces 1 to 6."),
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
