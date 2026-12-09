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


_plants = [12, 15, 11, 14, 18, 10]
_salaries = [3000, 3200, 2800, 3100, 2900]
_ages = [3, 5, 4, 7, 6]


def _mean(v):
    return sum(v) / len(v)


def _svar(v):
    return sum((x - _mean(v)) ** 2 for x in v) / (len(v) - 1)


def _pvar(v):
    return sum((x - _mean(v)) ** 2 for x in v) / len(v)


def _function_check(fn_expected, what):
    def ok(fn):
        for values in ([12, 15, 11, 14, 18, 10], [1, 2, 3, 4], [5, 5, 5], [2, 4, 4, 4, 5, 5, 7, 9]):
            try:
                got = fn(list(values))
            except Exception as error:
                return False, f"Your function stopped with: {error}."
            if got is None or abs(float(got) - fn_expected(values)) > 1e-6:
                return False, f"For {values} the {what} is {round(fn_expected(values), 4)}, your function gives {got}."
        return True, ""
    return ok


def _cv(v):
    return (_svar(v) ** 0.5) / _mean(v)


_EXPECT = {
    1: (_function_check(_svar, "sample variance"), "Add up (value - mean) squared for every value, then divide by len(values) - 1."),
    2: (_function_check(_pvar, "population variance"), "It is the same sum as the sample variance, but divide by len(values)."),
    3: (_function_check(lambda v: _svar(v) ** 0.5, "standard deviation"), "Take the square root with ** 0.5 of sample_variance(values)."),
    4: (round(_svar(_plants) ** 0.5, 2), "Call std_dev(plants) and round to 2 decimals."),
    5: (_function_check(_cv, "coefficient of variation"), "Divide std_dev(values) by the mean, sum(values) / len(values)."),
    6: ([round(_cv(_salaries), 3), round(_cv(_ages), 3), "ages"], "Give cv_salaries, cv_ages (3 decimals) and the name of the data set with the bigger coefficient."),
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
