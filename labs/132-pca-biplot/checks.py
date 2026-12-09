"""The checks of this lab. Each one works out the right answer from the data itself, then compares it with yours."""
import numpy as np
import pandas as pd
from sklearn import datasets


class NotYet(AssertionError):
    """A check that is not passed yet: shown as one friendly line, without the long error printout."""


def _show_short(shell, etype, value, tb, tb_offset=None):
    print(str(value))
    return []


try:   # inside Jupyter: show a failed check as one line
    get_ipython().set_custom_exc((NotYet,), _show_short)  # noqa: F821
except Exception:
    pass


def _arr(expected, sign_safe=False, atol=1e-6):
    """A check for a number array. sign_safe: a column of a PCA result may come out with the opposite sign."""
    expected = np.asarray(expected, dtype=float)

    def ok(answer):
        try:
            got = np.asarray(answer, dtype=float)
        except Exception:
            return False, "Give numbers (a NumPy array)."
        if got.shape != expected.shape:
            return False, f"Your answer has shape {got.shape}, the right shape is {expected.shape}."
        if sign_safe:
            return bool(np.allclose(np.abs(got), np.abs(expected), atol=atol, rtol=1e-5)), ""
        return bool(np.allclose(got, expected, atol=atol, rtol=1e-5)), ""
    return ok


def _num(expected, tol=0.0015):
    def ok(answer):
        if isinstance(answer, (str, bytes, bool, np.bool_)) or answer is None:
            return False, "Give a number."
        try:
            return abs(float(answer) - float(expected)) <= tol, ""
        except Exception:
            return False, "Give a number."
    return ok


def _whole(expected):
    def ok(answer):
        try:
            return int(answer) == int(expected) and float(answer) == int(expected), ""
        except Exception:
            return False, "Give a whole number."
    return ok


def _word(expected):
    def ok(answer):
        return isinstance(answer, str) and answer.strip().lower() == expected.lower(), "Give the name as text, for example \"proline\"."
    return ok


def _sign_equal(got, expected, atol=1e-6):
    return np.allclose(np.abs(np.asarray(got, dtype=float)), np.abs(np.asarray(expected, dtype=float)), atol=atol, rtol=1e-5)


def _eig_sorted(cov):
    values, vectors = np.linalg.eigh(cov)
    order = np.argsort(values)[::-1]
    return values[order], vectors[:, order]


from sklearn.decomposition import PCA as _PCA
from sklearn.preprocessing import StandardScaler as _SS

_wine = datasets.load_wine()
_names = ["alcohol", "malic_acid", "total_phenols", "flavanoids", "color_intensity", "proline"]
_frame = pd.DataFrame(_wine.data, columns=_wine.feature_names)[_names]
_scaled = _SS().fit_transform(_frame)
_p = _PCA().fit(_scaled)
_scores = _p.transform(_scaled)
_ratios = _p.explained_variance_ratio_
_coeffs = _p.components_[:2].T
_scales = [1 / (_scores[:, k].max() - _scores[:, k].min()) for k in range(2)]
_pts = _scores[:, :2] * _scales
_pc1 = _names[int(np.argmax(np.abs(_p.components_[0])))]
_pc2 = _names[int(np.argmax(np.abs(_p.components_[1])))]
_cum = np.cumsum(_ratios)
_n80 = int(np.argmax(_cum >= 0.80)) + 1
_far = int(np.argmax(np.abs(_scores[:, 0])))

_EXPECT = {
    1: (_arr(_scaled), "StandardScaler().fit_transform(frame) gives a table where every column has mean 0 and standard deviation 1."),
    2: (_arr(_scores, sign_safe=True), "pca = PCA() keeps all components. Then scores = pca.fit_transform(scaled)."),
    3: (_arr(_ratios), "The share of variance of each component is in pca.explained_variance_ratio_."),
    4: (_arr(_coeffs, sign_safe=True), "pca.components_[:2] has 2 rows and 6 columns. Add .T to get 6 rows (one per feature) and 2 columns."),
    5: (_arr(_scales), "For each of the two components: 1 divided by (scores[:, k].max() - scores[:, k].min())."),
    6: (_arr(_pts, sign_safe=True), "Multiply scores[:, :2] by the list scales: every column by its own scale."),
    7: (_word(_pc1), "Use names[np.argmax(np.abs(pca.components_[0]))]."),
    8: (_word(_pc2), "Use names[np.argmax(np.abs(pca.components_[1]))]."),
    9: (_arr(_cum), "np.cumsum(ratios) adds the shares up one by one; the last one is 1."),
    10: (_whole(_n80), "Find the first position where the cumulative share reaches 0.80. Remember that counting starts at 0, but the number of components starts at 1."),
    11: (_whole(_far), "np.argmax(np.abs(scores[:, 0])) gives the row number of the largest absolute score."),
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
