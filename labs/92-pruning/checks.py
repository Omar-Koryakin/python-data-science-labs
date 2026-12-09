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

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

_x, _y = make_moons(n_samples=400, noise=0.35, random_state=0)
_xtr, _xte, _ytr, _yte = train_test_split(_x, _y, test_size=0.3, random_state=0)
_clf = DecisionTreeClassifier(random_state=0).fit(_xtr, _ytr)
_alphas = _clf.cost_complexity_pruning_path(_xtr, _ytr).ccp_alphas[:-1]
_leaves, _trs, _tes = [], [], []
for _a in _alphas:
    _m = DecisionTreeClassifier(random_state=0, ccp_alpha=_a).fit(_xtr, _ytr)
    _leaves.append(int(_m.get_n_leaves()))
    _trs.append(round(float(_m.score(_xtr, _ytr)), 3))
    _tes.append(round(float(_m.score(_xte, _yte)), 3))
_full = [round(float(_clf.score(_xtr, _ytr)), 3), round(float(_clf.score(_xte, _yte)), 3), int(_clf.get_n_leaves())]
_best = max(_tes)
_bi = max(i for i, s in enumerate(_tes) if s == _best)


def _ok_alphas(answer):
    try:
        alphas, n = answer
        alphas = np.asarray(alphas, dtype=float)
    except Exception:
        return False, "Give [ccp_alphas, n_alphas]."
    if alphas.shape != _alphas.shape:
        return False, f"There should be {len(_alphas)} alphas. Remember to leave out the last one with [:-1]."
    if not np.allclose(alphas, _alphas, atol=1e-9):
        return False, "These are not the alphas of the pruning path. Use path.ccp_alphas of the full tree."
    if int(n) != len(_alphas):
        return False, "n_alphas is the length of ccp_alphas."
    return True, ""


_EXPECT = {
    1: (_full, "DecisionTreeClassifier(random_state=0) with no limits, fit on x_train and y_train; clf.score gives accuracy; clf.get_n_leaves() gives the leaves."),
    2: (_ok_alphas, "clf.cost_complexity_pruning_path(x_train, y_train).ccp_alphas, and drop the last one with [:-1]."),
    3: ([_leaves, _trs, _tes], "Loop over ccp_alphas: model = DecisionTreeClassifier(random_state=0, ccp_alpha=alpha), fit, then get_n_leaves() and score() on the train and test sets (rounded to 3 decimals)."),
    4: ([min(_leaves), _tes[_leaves.index(min(_leaves))]], "min(leaves) is the smallest tree; look up its test score at the same position in test_scores."),
    5: ([_best, round(float(_alphas[_bi]), 4), _leaves[_bi]], "best_score = max(test_scores); among the positions with that score take the largest alpha; read its leaves from leaves."),
    6: ([round(_best - _full[1], 3), round((_full[2] - _leaves[_bi]) / _full[2], 3)], "improvement = best_score - full_tree[1]; leaves_removed = (full_tree[2] - best_leaves) / full_tree[2]."),
}
