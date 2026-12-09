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

_n, _k = 2000, 10
_rng = np.random.default_rng(0)
_ratios = []
for _d in [2, 10, 100, 1000]:
    _points = _rng.random((500, _d))
    _query = _rng.random(_d)
    _dist = np.sqrt(((_points - _query) ** 2).sum(axis=1))
    _ratios.append(round(float(_dist.min() / _dist.max()), 3))

_EXPECT = {
    1: ([round((_k / _n) ** (1 / d), 3) for d in [2, 10, 100, 1000]], "Use (k / n) ** (1 / d) for each d and round to 3 decimals. The list has four numbers."),
    2: ([_k / 0.5 ** d for d in [2, 10, 20]], "n = k / L ** d with L = 0.5 and k = 10. For d = 2 that is 10 / 0.25 = 40."),
    3: (_ratios, "Keep the lines that make points and query as they are. Then distances = np.sqrt(((points - query) ** 2).sum(axis=1)) and append min / max, rounded to 3 decimals."),
    4: (int(sum(r > 0.5 for r in _ratios)), "Count how many numbers of answer_3 are bigger than 0.5."),
}


def _same(expected, answer, tol=0.006):
    """Compares an answer with the expected value; numbers get a small tolerance."""
    if isinstance(expected, dict):
        try:
            got = dict(answer)
        except Exception:
            return False
        return set(got) == set(expected) and all(_same(expected[k], got[k], tol) for k in expected)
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
    if answer is None:
        raise NotYet(f"Question {number}: no answer yet. {hint}")
    if callable(expected):
        ok, message = expected(answer)
        if not ok:
            raise NotYet(f"Question {number}: not yet. {message or hint} {hint if message else ''}".strip())
    elif not _same(expected, answer):
        raise NotYet(f"Question {number}: not yet. {hint}")
    print(f"Question {number}: Correct.")
