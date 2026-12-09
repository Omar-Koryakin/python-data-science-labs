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

_sizes = np.array([45, 60, 72, 85, 95, 110, 125, 140], dtype=float)
_y = np.array([150, 185, 225, 250, 290, 325, 370, 410], dtype=float)
_x = (_sizes - _sizes.mean()) / _sizes.std()
_X = np.column_stack([np.ones(len(_x)), _x])


def _cost(X, y, theta):
    return float(np.sum((X @ theta - y) ** 2) / (2 * len(y)))


def _grad(X, y, theta):
    return X.T @ (X @ theta - y) / len(y)


def _gd(X, y, lr, steps):
    theta, costs = np.zeros(X.shape[1]), []
    for _ in range(steps):
        theta = theta - lr * _grad(X, y, theta)
        costs.append(_cost(X, y, theta))
    return theta, costs


_rng = np.random.default_rng(3)
_Xt = np.column_stack([np.ones(6), _rng.normal(size=(6, 2))])
_yt = _rng.normal(size=6) * 10
_tt = np.array([1.0, -2.0, 0.5])


def _ok_gradient(fn):
    for X, y, t in [(_X, _y, np.array([100.0, 20.0])), (_Xt, _yt, _tt)]:
        try:
            got = np.asarray(fn(X, y, t), dtype=float).ravel()
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        if got.shape != (len(t),):
            return False, "Return one number for every theta."
        if not np.allclose(got, _grad(X, y, t), atol=1e-6):
            return False, "The numbers are not the gradient yet. Use X.T @ (X @ theta - y) / m."
    return True, ""


def _ok_step(fn):
    for X, y, t, lr in [(_X, _y, np.array([100.0, 20.0]), 0.1), (_Xt, _yt, _tt, 0.05)]:
        before = t.copy()
        try:
            got = np.asarray(fn(X, y, t, lr), dtype=float).ravel()
        except Exception as error:
            return False, f"Your function stopped with: {error}."
        if not np.allclose(t, before):
            return False, "Do not change the old theta in place, return a new array."
        if got.shape != t.shape or not np.allclose(got, t - lr * _grad(X, y, t), atol=1e-6):
            return False, "The new theta is the old theta minus lr times the gradient."
    return True, ""


def _ok_loop(fn):
    for lr, steps in [(0.1, 20), (0.3, 5)]:
        try:
            theta, costs = fn(_X, _y, lr, steps)
        except Exception as error:
            return False, f"Your function stopped with: {error}. Return two things: theta, costs."
        want_theta, want_costs = _gd(_X, _y, lr, steps)
        if len(costs) != steps:
            return False, f"The list of costs needs one number for every step ({steps} here)."
        if not np.allclose(np.asarray(theta, dtype=float), want_theta, atol=1e-6) or not np.allclose(costs, want_costs, rtol=1e-6):
            return False, "Start with zeros, take a step, then save the cost of the new theta, and repeat."
    return True, ""


_theta_normal = np.linalg.inv(_X.T @ _X) @ _X.T @ _y
_start = _cost(_X, _y, np.zeros(2))
_diverged = [lr for lr in [0.01, 0.5, 2.5] if _gd(_X, _y, lr, 30)[1][-1] > _start]
_theta_long = _gd(_X, _y, 0.5, 200)[0]

_EXPECT = {
    1: (_ok_gradient, "X.T @ (X @ theta - y) / len(y)."),
    2: (_ok_step, "return theta - lr * gradient(X, y, theta)."),
    3: (_ok_loop, "Inside a for loop: theta = gradient_step(...), then costs.append(cost(X, y, theta))."),
    4: (_gd(_X, _y, 0.1, 50)[0], "gradient_descent(X, y, 0.1, 50) returns theta and the costs; keep the theta in theta_gd."),
    5: (_diverged, "Run gradient_descent for each rate, take the last cost with [1][-1] and compare it with cost(X, y, np.zeros(2))."),
    6: (_theta_normal, "np.linalg.inv(X.T @ X) @ X.T @ y."),
    7: (bool(np.all(np.abs(_theta_long - _theta_normal) < 0.001)), "Compare with np.abs(theta_long - theta_normal) < 0.001 for every number."),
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
