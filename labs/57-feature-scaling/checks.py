"""The checks of this lab. Each one works out the right answer from the data itself, then compares it with yours."""
import numpy as np
import pandas as pd


class NotYet(AssertionError):
    """A check that is not passed yet: shown as one friendly line, without the long error printout."""


def _show_short(shell, etype, value, tb, tb_offset=None):
    print(str(value))
    return []


try:   # inside Jupyter: show a failed check as one line
    get_ipython().set_custom_exc((NotYet,), _show_short)  # noqa: F821
except Exception:
    pass

_fruit = pd.DataFrame({
    "fruit": ["apple", "banana", "cherries", "melon", "grapes", "plum", "pineapple", "kiwi"],
    "weight_g": [182, 120, 250, 1400, 500, 66, 900, 75],
    "price_eur": [0.60, 0.30, 4.50, 3.20, 3.80, 0.25, 2.90, 0.45],
})


def _mm(s):
    s = pd.Series(s, dtype=float)
    return ((s - s.min()) / (s.max() - s.min())).to_numpy()


def _std(s):
    s = pd.Series(s, dtype=float)
    return ((s - s.mean()) / s.std(ddof=0)).to_numpy()


def _fn_checker(good, tests, hint):
    def ok(fn):
        for t in tests:
            try:
                got = np.asarray(fn(pd.Series(t, dtype=float)), dtype=float)
            except Exception as error:
                return False, f"Your function stopped with: {error}."
            if got.shape != (len(t),) or not np.allclose(got, good(t), atol=1e-6):
                return False, hint
        return True, ""
    return ok


_TESTS = [[2, 4, 6, 10], [100, 20, 55, 60, 7], [0.5, 1.5, 9.0]]
_mm_table = np.column_stack([_mm(_fruit["weight_g"]), _mm(_fruit["price_eur"])])


def _ok_fruit_mm(df):
    try:
        got = np.asarray(pd.DataFrame(df)[["weight_g", "price_eur"]], dtype=float)
    except Exception:
        return False, "fruit_mm needs the two columns weight_g and price_eur."
    return got.shape == _mm_table.shape and bool(np.allclose(got, _mm_table, atol=1e-6)), "Scale each column with min_max: the smallest becomes 0 and the biggest 1."


def _ok_sk(arr):
    try:
        got = np.asarray(arr, dtype=float)
    except Exception:
        return False, "scaled_sk should be the result of fit_transform."
    want = np.column_stack([_std(_fruit["weight_g"]), _std(_fruit["price_eur"])])
    return got.shape == want.shape and bool(np.allclose(got, want, atol=1e-6)), ""


_a, _b = _fruit.loc[0, ["weight_g", "price_eur"]].to_numpy(dtype=float), _fruit.loc[1, ["weight_g", "price_eur"]].to_numpy(dtype=float)
_dist_raw = round(float(np.sqrt(((_a - _b) ** 2).sum())), 2)
_dist_scaled = round(float(np.sqrt(((_mm_table[0] - _mm_table[1]) ** 2).sum())), 3)
_out_prices = list(_fruit["price_eur"]) + [95.0]
_squeezed = round(float(_mm(_out_prices)[:8].max()), 3)

_EXPECT = {
    1: (_fn_checker(_mm, _TESTS, "The smallest value must become 0 and the biggest 1: (x - min) / (max - min)."), "(values - values.min()) / (values.max() - values.min())."),
    2: (_ok_fruit_mm, "pd.DataFrame({\"weight_g\": min_max(fruit[\"weight_g\"]), \"price_eur\": min_max(fruit[\"price_eur\"])})."),
    3: (_fn_checker(_std, _TESTS, "The result needs a mean of 0 and a standard deviation of 1 (with ddof=0): (x - mean) / std."), "(values - values.mean()) / values.std(ddof=0)."),
    4: (_ok_sk, "StandardScaler().fit_transform(fruit[[\"weight_g\", \"price_eur\"]])."),
    5: (_dist_raw, "Square the two differences, add them, take the square root: np.sqrt(((a - b) ** 2).sum())."),
    6: (_dist_scaled, "Use the rows 0 and 1 of fruit_mm, the same distance formula, rounded to 3 decimals."),
    7: (_squeezed, "Run min_max on fruit_out[\"price_eur\"], take the first 8 values with .iloc[:8], then .max()."),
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
