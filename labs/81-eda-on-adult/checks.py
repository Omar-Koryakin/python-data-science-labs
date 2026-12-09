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


def _same(expected, answer, tol=0.0015):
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

from pathlib import Path

_D = Path(__file__).resolve().parent / "data"
_cols = ["age", "workclass", "fnlwgt", "education", "education-num", "marital-status", "occupation",
         "relationship", "race", "sex", "capital-gain", "capital-loss", "hours-per-week", "native-country", "target"]
_data = pd.read_csv(_D / "adult_sample.csv", header=None, names=_cols)
_test = pd.read_csv(_D / "adult_test_sample.csv", header=None, names=_cols).iloc[1:].copy()
_test["age"] = pd.to_numeric(_test["age"])
_test["target"] = _test["target"].str.rstrip(".")


def _ok_loaded(got):
    if not isinstance(got, pd.DataFrame):
        return False, "Give a pandas table."
    if list(got.columns) != _cols:
        return False, "The columns do not have the right names yet: age, workclass, fnlwgt and so on."
    if got.shape != _data.shape:
        return False, f"The table should have {_data.shape[0]} rows and {_data.shape[1]} columns. Did the first person become the header?"
    if str(got.iloc[0, 0]) != str(_data.iloc[0, 0]):
        return False, "The first row is not the first person. Use header=None."
    return True, ""


def _ok_clean(got):
    if not isinstance(got, pd.DataFrame) or list(got.columns) != _cols:
        return False, "Give the test table with the same 15 column names."
    if len(got) != len(_test):
        return False, f"Expected {len(_test)} people. Did you drop the first (note) row, and only that row?"
    if not pd.api.types.is_numeric_dtype(got["age"]):
        return False, "The age column is still text. Use pd.to_numeric."
    if set(got["target"].unique()) != {"<=50K", ">50K"}:
        return False, "The labels should be exactly <=50K and >50K, with no dot at the end."
    return True, ""


_n_num = sum(pd.api.types.is_numeric_dtype(_data[c]) for c in _cols)

_EXPECT = {
    1: (_ok_loaded, "Use pd.read_csv with header=None and names=columns."),
    2: (_ok_loaded, "Read the file with header=None, then write data_b.columns = columns."),
    3: ([_n_num, len(_cols) - _n_num], "Count the columns that describe() shows (numbers) and the rest (text). Give [n_numeric, n_text]."),
    4: (_data["target"].value_counts().to_dict(), "value_counts() on the target column, then .to_dict()."),
    5: ([round(float((_data["target"] == ">50K").mean()), 3), round(float(_data["target"].value_counts(normalize=True).max()), 3)],
        "The share is (data[\"target\"] == \">50K\").mean(); the baseline is the biggest share from value_counts(normalize=True). Round to 3 decimals."),
    6: (_ok_clean, "Drop the first row with .iloc[1:], convert age with pd.to_numeric, and strip the dot from target."),
    7: ([round(float((_test["target"] == ">50K").mean()), 3), int((_test["workclass"] == "?").sum())],
        "The share is a mean of a True/False test; the count is the sum of (test_clean[\"workclass\"] == \"?\"). Give [test_share_high, missing_workclass]."),
}
