"""The checks of this lab. Each one works out the right answer from the data itself, then compares it with yours."""
import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import Normalizer


class NotYet(AssertionError):
    """A check that is not passed yet: shown as one friendly line, without the long error printout."""


def _show_short(shell, etype, value, tb, tb_offset=None):
    print(str(value))
    return []


try:   # inside Jupyter: show a failed check as one line
    get_ipython().set_custom_exc((NotYet,), _show_short)  # noqa: F821
except Exception:
    pass

_w = datasets.load_wine()
_Xtr, _Xte, _ytr, _yte = train_test_split(_w.data, _w.target, test_size=0.2, shuffle=True, random_state=7)
_norm = Normalizer().fit(_Xtr)

_EXPECT = {
    1: ((178, 14), "Build the table with pd.DataFrame(data=np.c_[wine.data, wine.target], columns=...) and read wine_df.shape."),
    2: (_w.feature_names[int(np.argmax(_w.data.mean(axis=0)))],
        "Drop the target column, call describe(), take the row called mean and ask idxmax() for the name."),
    3: ({str(n): int((_w.target == i).sum()) for i, n in enumerate(_w.target_names)},
        "Map the numbers to names with .map(names), then use value_counts() and to_dict()."),
    4: ((len(_Xtr), len(_Xte)), "Use test_size=0.2, shuffle=True and random_state=7, then len() of the two training and test sets."),
    5: (_Xtr[0], "Check that you used random_state=7 and shuffle=True, then take X_train[0]."),
    6: (_norm.transform(_Xtr), "Create Normalizer(), fit it on X_train, then transform X_train and keep the result."),
    7: (_norm.transform(_Xte), "Transform the test set with the same normalizer that you fitted on the training set."),
    8: (int(np.argmax(_norm.transform(_Xtr).mean(axis=0))), "Use X_train_n.mean(axis=0).argmax() and give the number."),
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
