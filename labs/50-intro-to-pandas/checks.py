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

_bakery = pd.read_csv("data/bakery.csv")


def _ok_team(df):
    if not isinstance(df, pd.DataFrame):
        return False, "team must be a pandas DataFrame, made with pd.DataFrame({...})."
    if list(df.columns) != ["name", "age", "city"]:
        return False, "The columns must be name, age and city, in that order."
    if df.shape[0] != 3 or list(df["name"]) != ["Lena", "Omar", "Sofia"] or list(df["age"]) != [29, 41, 35]:
        return False, "The three rows are not right yet. Look at the names and ages in the text above."
    return list(df["city"]) == ["Berlin", "Cairo", "Lisbon"], ""


def _ok_bakery(df):
    if not isinstance(df, pd.DataFrame):
        return False, "bakery must be a DataFrame, the result of pd.read_csv."
    if list(df.columns)[:5] != list(_bakery.columns) or len(df) != len(_bakery):
        return False, "The table does not look like the bakery file. Read data/bakery.csv with pd.read_csv."
    return True, ""


def _ok_profit(df):
    if not isinstance(df, pd.DataFrame) or "profit_per_unit" not in df.columns:
        return False, "There is no column called profit_per_unit in bakery yet."
    return bool(np.allclose(df["profit_per_unit"], _bakery["price"] - _bakery["cost"])), "The numbers are not price minus cost."


def _ok_renamed(df):
    if not isinstance(df, pd.DataFrame) or "sold" not in df.columns:
        return False, "There is no column called sold in bakery yet."
    if "units" in df.columns:
        return False, "The old name units is still there. Rename the column, do not add a new one."
    return bool(np.allclose(df["sold"], _bakery["units"])), ""


def _ok_revenue(df):
    if not isinstance(df, pd.DataFrame) or "revenue" not in df.columns:
        return False, "There is no column called revenue in bakery yet."
    return bool(np.allclose(df["revenue"], _bakery["price"] * _bakery["units"])), "Revenue is the price times the units sold."


_EXPECT = {
    1: (_ok_team, "Use pd.DataFrame({\"name\": [...], \"age\": [...], \"city\": [...]})."),
    2: (41, "Take the age column with team[\"age\"] and call .max() on it."),
    3: (_ok_bakery, "pd.read_csv(\"data/bakery.csv\") gives the table."),
    4: (list(_bakery.tail(3)["item"]), "bakery.tail(3)[\"item\"].tolist() gives the names of the last three rows."),
    5: (_ok_profit, "Write bakery[\"profit_per_unit\"] = bakery[\"price\"] - bakery[\"cost\"]."),
    6: (_ok_renamed, "Use bakery.rename(columns={\"units\": \"sold\"}) and keep the result."),
    7: (_ok_revenue, "Write bakery[\"revenue\"] = bakery[\"price\"] * bakery[\"sold\"]."),
    8: (float((_bakery["price"] * _bakery["units"]).max()), "Take the revenue column and call .max() on it."),
    9: (str(_bakery["units"].dtype), "Use str(bakery[\"sold\"].dtype); whole numbers are int64."),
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
