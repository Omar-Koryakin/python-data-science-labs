"""The checks of this lab. Each one works out the right answer itself, then compares it with yours."""
import numpy as np


class NotYet(AssertionError):
    """A check that is not passed yet: shown as one friendly line, without the long error printout."""


def _show_short(shell, etype, value, tb, tb_offset=None):
    if isinstance(value, NameError):
        print(f"Not yet: {value}. Write the code of the step above and run its cell first, then run this check again.")
    else:
        print(str(value))
    return []


try:   # inside Jupyter: show a failed check as one line
    get_ipython().set_custom_exc((NotYet, NameError), _show_short)  # noqa: F821
except Exception:
    pass


def _make(cls, *args):
    try:
        return cls(*args), ""
    except Exception as error:
        return None, f"Creating an object stopped with: {error}."


def _is_class(cls):
    return isinstance(cls, type)


def _book(cls):
    if not _is_class(cls):
        return False, "Book must be a class: start with the line class Book:"
    a, message = _make(cls, "Dune", 412)
    if message:
        return False, message
    b, message = _make(cls, "Tiny", 30)
    if message:
        return False, message
    if getattr(a, "title", None) != "Dune" or getattr(a, "pages", None) != 412:
        return False, "Store the inputs with self.title = title and self.pages = pages."
    if b.title != "Tiny" or a.title != "Dune":
        return False, "Each object must keep its own data: use self.title, not a plain variable."
    return True, ""


def _bike(cls):
    if not _is_class(cls):
        return False, "Bike must be a class: start with the line class Bike:"
    a, message = _make(cls, "red")
    if message:
        return False, message
    b, message = _make(cls, "blue")
    if message:
        return False, message
    if getattr(a, "colour", None) != "red" or b.colour != "blue":
        return False, "Store the colour with self.colour = colour inside __init__."
    if getattr(cls, "wheels", None) != 2 or "wheels" in vars(a):
        return False, "Write wheels = 2 inside the class, outside __init__, so it is a class attribute."
    return True, ""


def _book_methods(answer):
    try:
        cls, dune_long, tiny_long = answer
    except Exception:
        return False, ""
    ok, message = _book(cls)
    if not ok:
        return False, message
    big, _ = _make(cls, "Big", 301)
    edge, _ = _make(cls, "Edge", 300)
    try:
        works = big.is_long() is True and edge.is_long() is False
    except Exception as error:
        return False, f"The method is_long stopped with: {error}."
    if not works:
        return False, "is_long must return True for more than 300 pages and False for 300 or fewer."
    return (dune_long is True and tiny_long is False), "dune is long (412 pages), tiny is not (30 pages)."


def _student(cls):
    if not _is_class(cls):
        return False, "Student must be a class: start with the line class Student:"
    a, message = _make(cls, "Ana", 72)
    if message:
        return False, message
    if getattr(a, "name", None) != "Ana" or getattr(a, "grade", None) != 72:
        return False, "Store self.name = name and self.grade = grade inside __init__."
    if getattr(cls, "school", None) != "City School" or "school" in vars(a):
        return False, "Write school = 'City School' inside the class, outside __init__."
    return True, ""


def _student_method(answer):
    try:
        cls, ana_passes, ben_passes = answer
    except Exception:
        return False, ""
    ok, message = _student(cls)
    if not ok:
        return False, message
    try:
        good = cls("X", 50).is_passing() is True and cls("Y", 49).is_passing() is False
    except Exception as error:
        return False, f"The method is_passing stopped with: {error}."
    if not good:
        return False, "is_passing must return True for 50 or more and False for less."
    return (ana_passes is True and ben_passes is False), "Ana (72) passes, Ben (41) does not."


_EXPECT = {
    1: (_book, "Write def __init__(self, title, pages): and set self.title and self.pages."),
    2: ((412, "Tiny"), "dune.pages is 412 and tiny.title is Tiny."),
    3: (_bike, "Put wheels = 2 right under the class line and self.colour = colour in __init__."),
    4: (_book_methods, "Write def is_long(self): return self.pages > 300 inside the class."),
    5: (_student, "Put school = 'City School' under the class line, then __init__(self, name, grade)."),
    6: (_student_method, "Write def is_passing(self): return self.grade >= 50, then create ana and ben."),
}


def _same(expected, answer, tol=0.006):
    """Compares an answer with the expected value; numbers get a small tolerance, text must match exactly."""
    if isinstance(expected, dict):
        if not isinstance(answer, dict):
            return False
        return set(answer) == set(expected) and all(_same(expected[k], answer[k], tol) for k in expected)
    if isinstance(expected, (list, tuple)):
        if not isinstance(answer, (list, tuple)) or type(answer) is not type(expected):
            return False
        return len(answer) == len(expected) and all(_same(e, g, tol) for e, g in zip(expected, answer))
    if isinstance(expected, (set, frozenset)):
        return isinstance(answer, (set, frozenset)) and set(answer) == set(expected)
    if isinstance(expected, (bool, np.bool_)):
        return isinstance(answer, (bool, np.bool_)) and bool(answer) == bool(expected)
    if isinstance(expected, str):
        return isinstance(answer, str) and answer == expected
    if expected is None:
        return answer is None
    if isinstance(answer, (str, bytes)) or answer is None or isinstance(answer, (bool, np.bool_)):
        return False
    if isinstance(expected, int) and isinstance(answer, float) and not float(answer).is_integer():
        return False
    try:
        return abs(float(answer) - float(expected)) <= (tol if isinstance(expected, float) else 0)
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
