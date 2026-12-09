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


import random
from math import log

_maker = random.Random(7)
_population = [round(-25 * log(1 - _maker.random()), 1) for _ in range(10000)]
_sample_40 = random.Random(5).sample(_population, 40)
_mean = sum(_population) / len(_population)
_ordered = sorted(_population)
_median = (_ordered[4999] + _ordered[5000]) / 2
_sd = (sum((v - _mean) ** 2 for v in _population) / (len(_population) - 1)) ** 0.5
_m40 = sum(_sample_40) / 40
_se = ((sum((v - _m40) ** 2 for v in _sample_40) / 39) ** 0.5) / (40 ** 0.5)
_true_se = _sd / (40 ** 0.5)


def _near(want, tol):
    def ok(answer):
        try:
            return abs(float(answer) - want) <= tol, ""
        except Exception:
            return False, "Give a number."
    return ok


def _ok_median_pair(answer):
    try:
        median, above = answer
    except Exception:
        return False, "Give two answers: pop_median and mean_above_median."
    if not isinstance(median, (int, float)) or abs(float(median) - _median) > 0.15:
        return False, "pop_median is not right yet: sort the list and average the two middle values."
    if above is not True:
        return False, "The mean is larger than the median here, so mean_above_median is True."
    return True, ""


def _ok_means(answer):
    try:
        values = [float(v) for v in answer]
    except Exception:
        return False, "Give a list of numbers."
    if len(values) != 1000:
        return False, f"The list needs 1000 sample means, yours has {len(values)}."
    mean_of = sum(values) / 1000
    spread = (sum((v - mean_of) ** 2 for v in values) / 999) ** 0.5
    if abs(mean_of - _mean) > 0.7 or not (0.7 * _true_se <= spread <= 1.3 * _true_se):
        return False, "These do not look like the means of samples of 40. Draw 40 customers each time and take the mean of each sample."
    return True, ""


_EXPECT = {
    1: (round(_mean, 1), "Add up the whole population with sum(population) and divide by len(population)."),
    2: (_ok_median_pair, "Sort the list, then average the values at positions len // 2 - 1 and len // 2. The mean is above the median."),
    3: (_ok_means, "Inside a loop of 1000 turns: sample = rng.sample(population, 40), then append sum(sample) / 40."),
    4: (_near(_mean, 0.7), "Add up the 1000 sample means and divide by 1000. It should be close to the population mean."),
    5: (round(_se, 2), "Standard deviation of sample_40 (sum of squared differences / 39, then ** 0.5) divided by 40 ** 0.5."),
    6: (_near(_true_se, 0.1 * _true_se), "Use the same standard deviation formula on sample_means. It should be close to the standard error."),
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
