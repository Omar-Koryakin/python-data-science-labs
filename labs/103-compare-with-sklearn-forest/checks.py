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


from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

_rng = np.random.default_rng(12)
_n = 500
_c = pd.DataFrame({
    "age": _rng.integers(18, 75, _n),
    "monthly_bill": _rng.normal(45, 15, _n).round(1),
    "years_with_us": _rng.integers(0, 12, _n),
    "city": _rng.choice(["Amber", "Birch", "Cedar"], _n),
    "plan": _rng.choice(["basic", "plus", "max"], _n),
})
_c.loc[:40, "city"] = "Delta"
_risk = 0.04 * (_c["monthly_bill"] - 45) - 0.25 * _c["years_with_us"] + 0.8 * (_c["plan"] == "basic") + 0.6 * (_c["city"] == "Cedar")
_c["left"] = (_risk + _rng.normal(0, 0.8, _n) > 0.2).astype(int)
_X, _y = _c.drop(columns="left"), _c["left"]
_Xtr, _Xte, _ytr, _yte = _X.iloc[:350], _X.iloc[350:], _y.iloc[:350], _y.iloc[350:]
_Etr = pd.get_dummies(_Xtr, dtype=int)
_Ete = pd.get_dummies(_Xte, dtype=int)
_missing = [c for c in _Etr.columns if c not in _Ete.columns]
_Ete = _Ete.reindex(columns=_Etr.columns, fill_value=0)
_forest = RandomForestClassifier(n_estimators=100, random_state=0).fit(_Etr, _ytr)
_tree = DecisionTreeClassifier(random_state=0).fit(_Etr, _ytr)

_EXPECT = {
    1: (_missing, "Compare the column names of the two encoded tables: which names are in X_train_enc.columns but not in X_test_enc.columns?"),
    2: (_Etr.shape[1], "After reindex the test table has exactly the columns of the training table."),
    3: (round(float(_forest.score(_Ete, _yte)), 3), "RandomForestClassifier(n_estimators=100, random_state=0).fit(X_train_enc, y_train), then .score(X_test_enc, y_test)."),
    4: (round(float(_tree.score(_Ete, _yte)), 3), "DecisionTreeClassifier(random_state=0).fit(X_train_enc, y_train), then .score(X_test_enc, y_test)."),
    5: (str(_Etr.columns[int(np.argmax(_forest.feature_importances_))]), "np.argmax on forest.feature_importances_ gives the position; X_train_enc.columns[position] gives the name."),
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
