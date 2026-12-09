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


_draws = ['yellow', 'green', 'yellow', 'green', 'green', 'yellow', 'yellow', 'yellow', 'yellow', 'green', 'green', 'green', 'yellow', 'yellow', 'green', 'green', 'green', 'green', 'yellow', 'yellow', 'green', 'yellow', 'yellow', 'green', 'green', 'yellow', 'yellow', 'green', 'green', 'green', 'yellow', 'green', 'green', 'green', 'green', 'yellow', 'yellow', 'yellow', 'green', 'green']


def _ok_rf(fn):
    for results, event in [(_draws, "yellow"), (_draws[:10], "green"), ([1, 2, 2, 3], 2)]:
        try:
            got = fn(list(results), event)
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        want = results.count(event) / len(results)
        if got is None or abs(float(got) - want) > 1e-9:
            return False, f"For {event} in {len(results)} trials the answer is {round(want, 4)}, your function gives {got}."
    return True, ""


_running = [round(_draws[:n].count("yellow") / n, 3) for n in (10, 20, 30, 40)]
_gaps = [round(abs(v - 0.4), 3) for v in _running]
_EXPECT = {
    1: (_ok_rf, "Count the event with results.count(event) and divide by len(results)."),
    2: (round(_draws.count("yellow") / 40, 3), "Call relative_frequency(draws, \"yellow\") and round to 3 decimals."),
    3: (_running, "For n in 10, 20, 30, 40 work out the relative frequency of yellow in draws[:n]."),
    4: (0.4, "4 yellow sweets out of 10 in the bag."),
    5: (_gaps, "abs(value - theoretical_yellow) for each value of running, rounded to 3 decimals."),
    6: ([10, 20, 30, 40][_gaps.index(min(_gaps))], "Find the smallest number in gaps and see its position: 10, 20, 30 or 40 draws."),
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
