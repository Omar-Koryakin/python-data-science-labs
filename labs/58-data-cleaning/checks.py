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

_raw = pd.read_csv("data/flats.csv")
_dedup = _raw.drop_duplicates()
_clean = _dedup.drop(columns=["owner_name", "currency"]).copy()
_step1 = _clean["heating"].str.strip().str.lower()
_final = _step1.replace({"elec": "electric"})
_counts1 = {k: int(v) for k, v in _step1.value_counts().items()}
_counts2 = {k: int(v) for k, v in _final.value_counts().items()}
_median = float(_clean["rent"].median())
_filled = _clean["rent"].fillna(_median)


def _ok_dedup(df):
    if not isinstance(df, pd.DataFrame):
        return False, "flats must stay a DataFrame."
    if len(df) != len(_dedup):
        return False, f"flats has {len(df)} rows, after removing the repeated rows it should have {len(_dedup)}."
    return True, ""


def _ok_drop(df):
    if not isinstance(df, pd.DataFrame):
        return False, "flats must stay a DataFrame."
    if "owner_name" in df.columns or "currency" in df.columns:
        return False, "owner_name or currency is still in the table."
    return list(df.columns) == list(_clean.columns) and len(df) == len(_clean), "Keep all the other columns and all the rows left after step 1."


def _heating_counts(df):
    if not isinstance(df, pd.DataFrame) or "heating" not in df.columns:
        return None
    return {k: int(v) for k, v in df["heating"].value_counts().items()}


def _ok_case(df):
    got = _heating_counts(df)
    if got is None:
        return False, "flats needs the heating column."
    return got in (_counts1, _counts2), "Strip the spaces and make the text lower case, so that Gas, gas and ' gas ' count as one."


def _ok_final(df):
    got = _heating_counts(df)
    if got is None:
        return False, "flats needs the heating column."
    return got == _counts2, "Three kinds should be left: gas, electric and district heating. Replace elec with electric."


def _ok_filled(series):
    try:
        got = pd.Series(series).astype(float)
    except Exception:
        return False, "rent_filled must be a column of numbers."
    if len(got) != len(_filled) or got.isna().any():
        return False, "rent_filled must have no gaps and keep all the rows."
    return bool(np.allclose(got.to_numpy(), _filled.to_numpy())), "Fill with the median of the rent column: flats[\"rent\"].median()."


_EXPECT = {
    1: (_ok_dedup, "flats = flats.drop_duplicates()."),
    2: (_ok_drop, "flats = flats.drop(columns=[\"owner_name\", \"currency\"])."),
    3: (_ok_case, "flats[\"heating\"] = flats[\"heating\"].str.strip().str.lower()."),
    4: (_ok_final, "flats[\"heating\"] = flats[\"heating\"].replace({\"elec\": \"electric\"})."),
    5: (int(_clean["rent"].isna().sum()), "flats[\"rent\"].isna().sum() counts the missing values."),
    6: (_ok_filled, "flats[\"rent\"].fillna(flats[\"rent\"].median())."),
    7: ({"dropped": round(float(_clean["rent"].mean()), 1), "filled": round(float(_filled.mean()), 1)}, "The dropped mean is flats.dropna(subset=[\"rent\"])[\"rent\"].mean(); the filled mean is rent_filled.mean()."),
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
