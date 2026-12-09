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

_homes = pd.read_csv("data/homes.csv")
_corr = _homes[["size_m2", "rooms", "age_years", "price"]].corr()
_numeric = [c for c in _homes.columns if _homes[c].dtype.kind in "if"]


def _ok_numeric(answer):
    try:
        return set(answer) == set(_numeric) and len(list(answer)) == len(_numeric), "Some columns are missing or are not numbers. Compare with homes.dtypes."
    except TypeError:
        return False, "Give a list of column names."


def _ok_corr(df):
    if not isinstance(df, pd.DataFrame) or df.shape != (4, 4):
        return False, "The correlation table should have 4 rows and 4 columns."
    try:
        got = df.loc[list(_corr.index), list(_corr.columns)].to_numpy(dtype=float)
    except Exception:
        return False, "Use the four columns size_m2, rooms, age_years and price."
    return bool(np.allclose(got, _corr.to_numpy(dtype=float), atol=1e-6)), ""


_strongest = _corr["price"].drop("price").abs().idxmax()

_EXPECT = {
    1: ((int(_homes.shape[0]), int(_homes.shape[1])), "homes.shape gives (rows, columns)."),
    2: ("regression", "The price is a continuous number, so the problem is a regression."),
    3: (_ok_numeric, "Look at homes.dtypes: the number types are int64 and float64, text is anything else."),
    4: (round(float(_homes["price"].max() / _homes["price"].median()), 1), "Divide homes[\"price\"].max() by homes[\"price\"].median() and round to 1 decimal."),
    5: ({k: int(v) for k, v in _homes["type"].value_counts().items()}, "homes[\"type\"].value_counts()."),
    6: (1, "len(homes[\"country\"].value_counts()) counts the different countries."),
    7: (_ok_corr, "homes[[\"size_m2\", \"rooms\", \"age_years\", \"price\"]].corr()."),
    8: (str(_strongest), "Take corr_table[\"price\"], drop the price row, use .abs() and look for the biggest number (idxmax() gives its name)."),
    9: (round(float(_corr.loc["age_years", "price"]), 2), "Read the age_years row and the price column of corr_table, rounded to 2 decimals."),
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
