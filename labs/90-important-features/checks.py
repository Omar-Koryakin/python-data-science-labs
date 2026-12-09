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

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

_w = load_wine()
_x = pd.DataFrame(_w.data, columns=_w.feature_names)
_xtr, _xte, _ytr, _yte = train_test_split(_x, _w.target, test_size=0.3, random_state=2)
_clf = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=0).fit(_xtr, _ytr)
_imp = pd.DataFrame({"names": _xtr.columns, "importance": _clf.feature_importances_}).sort_values("importance", ascending=False).reset_index(drop=True)
_top = _imp["names"].head(3).tolist()


def _score(cols):
    model = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=0).fit(_xtr[cols], _ytr)
    return round(float(model.score(_xte[cols], _yte)), 3)


def _ok_table(got):
    if not isinstance(got, pd.DataFrame) or not {"names", "importance"} <= set(got.columns):
        return False, "Make a table with the two columns names and importance."
    if len(got) != 13:
        return False, "The table should have one row for each of the 13 measurements."
    values = got["importance"].to_numpy(dtype=float)
    if not np.all(values[:-1] >= values[1:]):
        return False, "Sort it from the biggest importance to the smallest: sort_values(\"importance\", ascending=False)."
    if got["names"].iloc[0] != _imp["names"].iloc[0] or abs(values[0] - _imp["importance"].iloc[0]) > 1e-6:
        return False, "The first row should be the most important measurement of this tree, with its importance."
    return True, ""


def _ok_top(answer):
    try:
        names, share = answer
    except Exception:
        return False, "Give [top_names, top3_share]."
    if list(names) != _top:
        return False, "top_names should hold the three best names in order, from the sorted table."
    if abs(float(share) - round(float(_imp["importance"].head(3).sum()), 3)) > 0.0015:
        return False, "top3_share is the sum of the three best importances, rounded to 3 decimals."
    return True, ""


_EXPECT = {
    1: (_ok_table, "pd.DataFrame({\"names\": x_train.columns, \"importance\": clf.feature_importances_}), then sort_values(\"importance\", ascending=False).reset_index(drop=True)."),
    2: ([round(float(_imp["importance"].sum()), 3), int((_imp["importance"] == 0).sum())], "Add up the importance column and round it; count the rows where it equals 0."),
    3: (_ok_top, "df_importance[\"names\"].head(3).tolist() gives the names; sum the first three importances."),
    4: ([_score(_top), round(float(_clf.score(_xte, _yte)), 3)], "Fit a new DecisionTreeClassifier (same settings) on x_train[top_names] and score it on x_test[top_names]."),
    5: (_score(_top[:1]), "Same as before but with only the first name: x_train[top_names[:1]] and x_test[top_names[:1]]."),
}
