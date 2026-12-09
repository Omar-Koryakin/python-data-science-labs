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

_rides = pd.read_csv("data/rides.csv")
_members = pd.read_csv("data/members.csv")
_joined = pd.merge(_rides, _members, on="member_id")


def _ok_two(df):
    if not isinstance(df, pd.DataFrame):
        return False, "Use double square brackets so the result is a DataFrame."
    return list(df.columns) == ["minutes", "distance_km"] and len(df) == len(_rides), "You need exactly those two columns and all 20 rows."


def _ids(df):
    return list(df["ride_id"]) if isinstance(df, pd.DataFrame) and "ride_id" in df.columns else None


def _ok_slice(df):
    if _ids(df) is None:
        return False, "Return a DataFrame with all the columns, a block of rows cut with iloc."
    return _ids(df) == list(_rides.iloc[5:10]["ride_id"]), "Rows 5, 6, 7, 8 and 9 are wanted: iloc[5:10] stops before 10."


def _ok_long(df):
    if _ids(df) is None:
        return False, "Return a DataFrame with all the columns, only the long rides."
    return _ids(df) == list(_rides[_rides["minutes"] > 30]["ride_id"]), "Keep the rides where minutes is greater than 30."


def _ok_joined(df):
    if not isinstance(df, pd.DataFrame):
        return False, "joined must be a DataFrame made by pd.merge."
    if "name" not in df.columns or "plan" not in df.columns:
        return False, "The joined table needs the member columns name and plan. Join rides with members."
    return len(df) == len(_rides), "All 20 rides must stay in the table."


_EXPECT = {
    1: (_ok_two, "rides[[\"minutes\", \"distance_km\"]] with two pairs of square brackets."),
    2: (_ok_slice, "rides.iloc[5:10] gives rows 5 to 9."),
    3: (_ok_long, "rides[rides[\"minutes\"] > 30]."),
    4: (round(float(_rides["minutes"].mean()), 2), "rides[\"minutes\"].mean(), then round(..., 2)."),
    5: (round(float(_rides["distance_km"].describe()["50%"]), 2), "Take the 50% entry of rides[\"distance_km\"].describe()."),
    6: ({k: int(v) for k, v in _rides["station"].value_counts().items()}, "rides[\"station\"].value_counts() counts every station."),
    7: (_ok_joined, "pd.merge(rides, members, on=\"member_id\")."),
    8: (int(_joined.loc[_joined["plan"] == "premium", "minutes"].sum()), "joined.loc[joined[\"plan\"] == \"premium\", \"minutes\"].sum()."),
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
