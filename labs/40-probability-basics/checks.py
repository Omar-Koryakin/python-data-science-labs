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



def _ok_probability(fn):
    for preferred, total, want in [(1, 2, 0.5), (1, 6, 1 / 6), (13, 52, 0.25), (0, 8, 0.0)]:
        try:
            got = fn(preferred, total)
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        if got is None or abs(float(got) - want) > 1e-6:
            return False, f"For {preferred} preferred outcomes in {total} the probability is {round(want, 4)}, your function gives {got}."
    return True, ""


def _ok_space(answer):
    try:
        got = sorted(str(r) for r in answer)
    except Exception:
        return False, "Give a list of texts like \"HH\"."
    if got != ["HH", "HT", "TH", "TT"]:
        return False, "The sample space of two coins has four results: HH, HT, TH and TT."
    return True, ""


_EXPECT = {
    1: (_ok_probability, "Divide preferred by total."),
    2: (0.25, "13 of the 52 cards are hearts: count the cards whose suit (card[1]) is \"hearts\"."),
    3: (round(4 / 12, 3), "Count the blue marbles with bag.count(\"blue\") and divide by len(bag)."),
    4: (round(7 / 12, 3), "The marbles that are not red are the total minus the red ones."),
    5: (_ok_space, "Loop over [\"H\", \"T\"] for the first coin and, inside it, over [\"H\", \"T\"] for the second, and add first + second."),
    6: ([0.5, 1.0], "Two of the four results have exactly one head. The four probabilities (1 / 4 each) add up to 1."),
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
