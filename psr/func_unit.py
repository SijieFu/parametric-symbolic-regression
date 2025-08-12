""" """

from typing import Any, TypeVar

import numpy as np
import numpy.typing as npt

from .base import Operation, Variable, DelayedConstant, Constant


def add(*args: npt.NDArray | int | float) -> npt.NDArray | int | float:
    """
    Adds two arrays or numbers element-wise.

    Parameters
    ----------
    *args : npt.NDArray | int | float
        The arguments to add. Should contain exactly two elements.

    Returns
    -------
    npt.NDArray | int | float
        The element-wise sum of the two arguments.
    """
    if len(args) != 2:
        raise ValueError("The 'add' operation requires exactly two arguments.")
    return args[0] + args[1]


def sub(*args: npt.NDArray | int | float) -> npt.NDArray | int | float:
    """
    Subtracts the second argument from the first element-wise.

    Parameters
    ----------
    *args : npt.NDArray | int | float
        The arguments to subtract. Should contain exactly two elements.

    Returns
    -------
    npt.NDArray | int | float
        The element-wise difference of the two arguments.
    """
    if len(args) != 2:
        raise ValueError("The 'subtract' operation requires exactly two arguments.")
    return args[0] - args[1]


def mul(*args: npt.NDArray | int | float) -> npt.NDArray | int | float:
    """
    Multiplies two arrays or numbers element-wise.

    Parameters
    ----------
    *args : npt.NDArray | int | float
        The arguments to multiply. Should contain exactly two elements.

    Returns
    -------
    npt.NDArray | int | float
        The element-wise product of the two arguments.
    """
    if len(args) != 2:
        raise ValueError("The 'multiply' operation requires exactly two arguments.")
    return args[0] * args[1]


def div(*args: npt.NDArray | int | float) -> npt.NDArray | int | float:
    """
    Divides the first argument by the second element-wise.

    Parameters
    ----------
    *args : npt.NDArray | int | float
        The arguments to divide. Should contain exactly two elements.

    Returns
    -------
    npt.NDArray | int | float
        The element-wise quotient of the two arguments.
    """
    if len(args) != 2:
        raise ValueError("The 'divide' operation requires exactly two arguments.")
    try:
        return args[0] / args[1]
    except ZeroDivisionError:
        return float("nan")


def pow(*args: npt.NDArray | int | float) -> npt.NDArray | int | float:
    """
    Raises the first argument to the power of the second element-wise.

    Parameters
    ----------
    *args : npt.NDArray | int | float
        The arguments to exponentiate. Should contain exactly two elements.

    Returns
    -------
    npt.NDArray | int | float
        The element-wise result of raising the first argument to the power of the second.
    """
    if len(args) != 2:
        raise ValueError("The 'power' operation requires exactly two arguments.")
    return args[0] ** args[1]


def neg(*args: npt.NDArray | int | float) -> npt.NDArray | int | float:
    """
    Negates the input element-wise.

    Parameters
    ----------
    *args : npt.NDArray | int | float
        The arguments to negate. Should contain exactly one element.

    Returns
    -------
    npt.NDArray | int | float
        The element-wise negation of the input.
    """
    if len(args) != 1:
        raise ValueError("The 'negate' operation requires exactly one argument.")
    return -args[0]


def abs_(*args: npt.NDArray | int | float) -> npt.NDArray | int | float:
    """
    Computes the absolute value of the input element-wise.

    Parameters
    ----------
    *args : npt.NDArray | int | float
        The arguments to compute the absolute value. Should contain exactly one element.

    Returns
    -------
    npt.NDArray | int | float
        The element-wise absolute value of the input.
    """
    if len(args) != 1:
        raise ValueError("The 'absolute' operation requires exactly one argument.")
    return np.abs(args[0])


def reciprocal(*args: npt.NDArray | int | float) -> npt.NDArray | int | float:
    """
    Computes the reciprocal of the input element-wise.

    Parameters
    ----------
    *args : npt.NDArray | int | float
        The arguments to compute the reciprocal. Should contain exactly one element.

    Returns
    -------
    npt.NDArray | int | float
        The element-wise reciprocal of the input.
    """
    if len(args) != 1:
        raise ValueError("The 'reciprocal' operation requires exactly one argument.")
    try:
        return 1 / args[0]
    except ZeroDivisionError:
        return float("nan")


def log(*args: npt.NDArray | int | float) -> npt.NDArray | int | float:
    """
    Computes the natural logarithm of the input element-wise.

    Parameters
    ----------
    *args : npt.NDArray | int | float
        The arguments to compute the logarithm. Should contain exactly one element.

    Returns
    -------
    npt.NDArray | int | float
        The element-wise natural logarithm of the input.
    """
    if len(args) != 1:
        raise ValueError("The 'log' operation requires exactly one argument.")
    return np.log(args[0])


def exp(*args: npt.NDArray | int | float) -> npt.NDArray | int | float:
    """
    Computes the exponential of the input element-wise.

    Parameters
    ----------
    *args : npt.NDArray | int | float
        The arguments to compute the exponential. Should contain exactly one element.

    Returns
    -------
    npt.NDArray | int | float
        The element-wise exponential of the input.
    """
    if len(args) != 1:
        raise ValueError("The 'exponential' operation requires exactly one argument.")
    return np.exp(args[0])


def sqrt(*args: npt.NDArray | int | float) -> npt.NDArray | int | float:
    """
    Computes the square root of the input element-wise.

    Parameters
    ----------
    *args : npt.NDArray | int | float
        The arguments to compute the square root. Should contain exactly one element.

    Returns
    -------
    npt.NDArray | int | float
        The element-wise square root of the input.
    """
    if len(args) != 1:
        raise ValueError("The 'square_root' operation requires exactly one argument.")
    return np.sqrt(args[0])


Add = Operation(
    name="Add",
    arity=2,
    operation=add,
    formatter=(r"{0} + {1}", (True, True), True),
)
Sub = Operation(
    name="Sub",
    arity=2,
    operation=sub,
    formatter=(r"{0} - {1}", (True, True), True),
)
Mul = Operation(
    name="Mul",
    arity=2,
    operation=mul,
    formatter=(r"{0} * {1}", (True, True), True),
)
Div = Operation(
    name="Div",
    arity=2,
    operation=div,
    formatter=(r"{0} / {1}", (True, True), True),
)
Pow = Operation(
    name="Pow",
    arity=2,
    operation=pow,
    formatter=(r"{0} ^ {1}", (True, True), True),
)
Neg = Operation(
    name="Neg",
    arity=1,
    operation=neg,
    formatter=(r"-{0}", (True,), True),
)
Abs = Operation(
    name="Abs",
    arity=1,
    operation=abs_,
    formatter=(r"|{0}|", (False,), False),  # no brackets needed
)
Reciprocal = Operation(
    name="Reciprocal",
    arity=1,
    operation=reciprocal,
    formatter=(r"1 / {0}", (True,), True),
)
Log = Operation(
    name="Log",
    arity=1,
    operation=log,
    formatter=(r"log({0})", (False,), False),
)
Exp = Operation(
    name="Exp",
    arity=1,
    operation=exp,
    formatter=(r"exp({0})", (False,), False),
)
Sqrt = Operation(
    name="Sqrt",
    arity=1,
    operation=sqrt,
    formatter=(r"sqrt({0})", (False,), False),
)

X1 = Variable(index=0)
X2 = Variable(index=1)

C1 = DelayedConstant()

One = Constant(value=1)
