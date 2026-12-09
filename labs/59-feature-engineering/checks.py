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

_schools = pd.read_csv("data/schools.csv")
_commuters = pd.read_csv("data/commuters.csv")
_visits = pd.read_csv("data/visits.csv")
_wide = _visits.pivot_table(index="user", columns="city", values="days", aggfunc="sum", fill_value=0)


def _col_check(name, expected, hint):
    def ok(df):
        if not isinstance(df, pd.DataFrame) or name not in df.columns:
            return False, f"There is no column called {name} yet."
        try:
            got = np.asarray(df[name], dtype=float)
        except Exception:
            return False, f"The column {name} must hold numbers."
        return got.shape == (len(expected),) and bool(np.allclose(got, expected, atol=1e-6)), hint
    return ok


def _ok_dummies(df):
    if not isinstance(df, pd.DataFrame):
        return False, "dummies must be a DataFrame, the result of pd.get_dummies."
    if sorted(df.columns) != ["bike", "bus", "car", "train"]:
        return False, "You need one column for each kind of transport: bike, bus, car and train."
    want = pd.get_dummies(_commuters["transport"]).astype(int)
    return bool((df[list(want.columns)].astype(int).to_numpy() == want.to_numpy()).all()), "Each row must have a 1 in the column of its own transport and 0 elsewhere."


def _ok_wide(df):
    if not isinstance(df, pd.DataFrame):
        return False, "wide must be a DataFrame made by pivot_table."
    if not set(_wide.columns) <= set(df.columns) or len(df) != len(_wide):
        return False, "There should be one row per user and one column per city (Istanbul, Madrid, Roma)."
    try:
        return bool(np.allclose(df.loc[list(_wide.index), list(_wide.columns)].to_numpy(dtype=float), _wide.to_numpy(dtype=float))), "Add the days with aggfunc=\"sum\" and put a 0 where there are no visits (fill_value=0)."
    except Exception:
        return False, "The rows must be the users, and the index should be the user."


_EXPECT = {
    1: (_col_check("score", (_schools["n_schools"] * _schools["median_quality"]).to_numpy(), "The score is n_schools times median_quality."), "schools[\"n_schools\"] * schools[\"median_quality\"]."),
    2: (_col_check("students_per_school", (_schools["students"] / _schools["n_schools"]).to_numpy(), "Divide students by n_schools, not the other way round."), "schools[\"students\"] / schools[\"n_schools\"]."),
    3: (_col_check("remote", _commuters["works_from_home"].map({"yes": 1, "no": 0}).to_numpy(), "Yes must become 1 and no must become 0."), "commuters[\"works_from_home\"].map({\"yes\": 1, \"no\": 0})."),
    4: (_ok_dummies, "pd.get_dummies(commuters[\"transport\"])."),
    5: (_ok_wide, "visits.pivot_table(index=\"user\", columns=\"city\", values=\"days\", aggfunc=\"sum\", fill_value=0)."),
    6: (_col_check("total_days", _wide.sum(axis=1).to_numpy(), "total_days is wide.sum(axis=1), the three cities added for each user."), "wide[\"total_days\"] = wide.sum(axis=1)."),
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
