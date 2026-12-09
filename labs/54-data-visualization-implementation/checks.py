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

from sklearn.datasets import load_wine

_wine = load_wine(as_frame=True).frame
_counts = np.histogram(_wine["alcohol"], bins=6)[0]
_class_counts = [int(v) for v in _wine["target"].value_counts().sort_index()]
_medians = [round(float(_wine.loc[_wine["target"] == c, "alcohol"].median()), 2) for c in (0, 1, 2)]


def _ok_labels(ax):
    try:
        ok = bool(ax.get_title().strip()) and bool(ax.get_xlabel().strip()) and bool(ax.get_ylabel().strip())
    except Exception:
        return False, "Run the cell that draws the histogram first, then set the labels on ax."
    return ok, "Set all three: a title, an x label and a y label."


def _heights(ax):
    return [float(p.get_height()) for p in getattr(ax, "patches", [])]


def _ok_hist(ax):
    if not hasattr(ax, "patches"):
        return False, "ax2 must be the chart, the result of .plot(kind=\"hist\", bins=6)."
    return bool(np.allclose(_heights(ax), _counts)), "The bar heights are not the counts of 6 bins of alcohol."


def _ok_bar(ax):
    if not hasattr(ax, "patches"):
        return False, "ax3 must be the chart, the result of .plot(kind=\"bar\")."
    return bool(np.allclose(_heights(ax), _class_counts)), "The bars should show the number of wines in class 0, 1 and 2."


def _ok_scatter(ax):
    try:
        points = np.asarray(ax.collections[0].get_offsets(), dtype=float)
    except Exception:
        return False, "No points found in ax4. Draw them with ax4.scatter(x, y)."
    want = _wine[["alcohol", "color_intensity"]].to_numpy(dtype=float)
    return points.shape == want.shape and bool(np.allclose(points, want)), "Put alcohol on the x axis and color_intensity on the y axis."


def _ok_box(ax):
    lines = getattr(ax, "lines", [])
    if len(lines) < 9:
        return False, "No boxes found in ax5. Draw them with ax5.boxplot(groups)."
    medians = [float(np.median(_wine.loc[_wine["target"] == c, "alcohol"])) for c in (0, 1, 2)]
    found = [any(len(l.get_ydata()) == 2 and np.allclose(l.get_ydata(), [m, m]) for l in lines) for m in medians]
    return all(found), "The median lines are not at the class medians. Give boxplot the list of three groups."


_EXPECT = {
    1: (_counts, "Write counts, edges, bars = ax.hist(wine[\"alcohol\"], bins=6)."),
    2: (_ok_labels, "Use ax.set_title(...), ax.set_xlabel(...) and ax.set_ylabel(...)."),
    3: (_ok_hist, "wine[\"alcohol\"].plot(kind=\"hist\", bins=6)."),
    4: (_ok_bar, "wine[\"target\"].value_counts().sort_index().plot(kind=\"bar\")."),
    5: (_ok_scatter, "ax4.scatter(wine[\"alcohol\"], wine[\"color_intensity\"])."),
    6: (_medians, "Take the alcohol of the rows where target is 0, 1 and 2, call .median() and round to 2 decimals."),
    7: (_ok_box, "ax5.boxplot(groups), with groups the list of three Series."),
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
