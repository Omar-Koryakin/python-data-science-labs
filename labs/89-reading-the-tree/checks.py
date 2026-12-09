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

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_graphviz, export_text

_c = load_breast_cancer()
_x = pd.DataFrame(_c.data, columns=_c.feature_names)
_xtr, _xte, _ytr, _yte = train_test_split(_x, _c.target, test_size=0.3, random_state=1)
_names = _xtr.columns.tolist()
_clf = DecisionTreeClassifier(criterion="entropy", max_depth=2, random_state=0).fit(_xtr, _ytr)
_clf3 = DecisionTreeClassifier(criterion="gini", max_depth=3, random_state=0).fit(_xtr, _ytr)


def _root(model):
    return _names[model.tree_.feature[0]], round(float(model.tree_.threshold[0]), 2)


def _ok_step1(answer):
    try:
        names, model = answer
    except Exception:
        return False, "Give [feature_names, clf]."
    if list(names) != _names:
        return False, "feature_names should be the list of the 30 column names of x_train: x_train.columns.tolist()."
    try:
        ok = model.tree_.max_depth == 2 and model.criterion == "entropy" and list(model.feature_names_in_) == _names
    except Exception:
        return False, "clf must be a DecisionTreeClassifier that you created and fitted on x_train and y_train."
    if not ok:
        return False, "Use criterion=\"entropy\" and max_depth=2, and fit on x_train."
    return True, ""


def _ok_dot(text):
    if not isinstance(text, str) or "digraph Tree" not in text:
        return False, "dot_text should be the text returned by export_graphviz with out_file=None."
    if _root(_clf)[0] not in text or "samples = 398" not in text:
        return False, "This graph is not from the right tree. Use feature_names and the fitted clf."
    if "class = benign" not in text:
        return False, "Add class_names=[\"malignant\", \"benign\"] so the graph shows the class names."
    return True, ""


def _ok_rules(answer):
    try:
        rules, feature, threshold = answer
    except Exception:
        return False, "Give [rules, root_feature, root_threshold]."
    if not isinstance(rules, str) or rules.strip() != export_text(_clf, feature_names=_names).strip():
        return False, "rules should be export_text(clf, feature_names=feature_names)."
    want = _root(_clf)
    if str(feature).strip().lower() != want[0]:
        return False, "Read the first line of the rules: the measurement name comes right after the first |---."
    try:
        if abs(float(threshold) - want[1]) > 0.006:
            return False, "The number in the first line, rounded to 2 decimals."
    except Exception:
        return False, "root_threshold should be a number."
    return True, ""


def _ok_deeper(answer):
    try:
        feature, threshold, leaves = answer
        want = _root(_clf3)
    except Exception:
        return False, "Give [root_feature_3, root_threshold_3, n_leaves_3]."
    if str(feature).strip().lower() != want[0]:
        return False, "The first question of the new tree names another measurement. Read the first line of its rules."
    try:
        if abs(float(threshold) - want[1]) > 0.006:
            return False, "The number in the first line of the new tree, rounded to 2 decimals."
        if int(leaves) != int(_clf3.get_n_leaves()):
            return False, f"Count the lines with class: in the rules of the new tree (rules3.count(\"class:\"))."
    except Exception:
        return False, "Give numbers for the threshold and the leaf count."
    return True, ""


_first = str(_c.target_names[_clf.predict(_xte.iloc[[0]])[0]])
_EXPECT = {
    1: (_ok_step1, "feature_names = x_train.columns.tolist(); clf = DecisionTreeClassifier(criterion=\"entropy\", max_depth=2, random_state=0); clf.fit(x_train, y_train)."),
    2: (_ok_dot, "export_graphviz(clf, out_file=None, feature_names=feature_names, class_names=[\"malignant\", \"benign\"], filled=True)."),
    3: (_ok_rules, "rules = export_text(clf, feature_names=feature_names); the first line holds the first question."),
    4: ([int(_clf.get_n_leaves()), _first], "rules.count(\"class:\") counts the leaves; clf.predict(x_test.iloc[[0]])[0] is 0 or 1, and cancer.target_names turns it into a name."),
    5: (_ok_deeper, "Fit the gini tree with max_depth=3, print its export_text, and read the first line; count the class: lines."),
    6: (round(float(_clf3.score(_xte, _yte)), 3), "clf3.score(x_test, y_test), rounded to 3 decimals."),
}
