""" """

from itertools import zip_longest
from typing import Literal, overload, Sequence

import numpy as np
from numpy.typing import NDArray
from .base import Operation, Variable, Constant, DelayedConstant
from .typing import Number

NDArrayOrNumber = NDArray | float


def add_(
    a: NDArray | float, b: NDArray | float, *args: NDArray | float
) -> NDArray | float:
    """
    Adds two arrays or numbers element-wise.

    Parameters
    ----------
    a, b, *args : NDArray | float
        The arguments to add. Should contain exactly two elements. Extra arguments are ignored.

    Returns
    -------
    NDArray | float
        The element-wise sum of the two arguments.
    """
    return a + b


def sub_(
    a: NDArray | float, b: NDArray | float, *args: NDArray | float
) -> NDArray | float:
    """
    Subtracts the second argument from the first element-wise.

    Parameters
    ----------
    a, b, *args : NDArray | float
        The arguments to subtract. Should contain exactly two elements. Extra arguments are ignored.

    Returns
    -------
    NDArray | float
        The element-wise difference of the two arguments.
    """
    return a - b


def mul_(
    a: NDArray | float, b: NDArray | float, *args: NDArray | float
) -> NDArray | float:
    """
    Multiplies two arrays or numbers element-wise.

    Parameters
    ----------
    a, b, *args : NDArray | float
        The arguments to multiply. Should contain exactly two elements. Extra arguments are ignored.

    Returns
    -------
    NDArray | float
        The element-wise product of the two arguments.
    """
    return a * b


def div_(
    a: NDArray | float, b: NDArray | float, *args: NDArray | float
) -> NDArray | float:
    """
    Divides the first argument by the second element-wise.

    Parameters
    ----------
    a, b, *args : NDArray | float
        The arguments to divide. Should contain exactly two elements. Extra arguments are ignored.

    Returns
    -------
    NDArray | float
        The element-wise quotient of the two arguments.
    """
    try:
        return a / b
    except ZeroDivisionError:
        return float("nan")


def square_(a: NDArray | float, *args: NDArray | float) -> NDArray | float:
    """
    Computes the square of the input element-wise.

    Parameters
    ----------
    a, *args : NDArray | float
        The arguments to square. Should contain exactly one element. Extra arguments are ignored.

    Returns
    -------
    NDArray | float
        The element-wise square of the input.
    """
    return a**2


def pow_(
    a: NDArray | float, b: NDArray | float, *args: NDArray | float
) -> NDArray | float:
    """
    Raises the first argument to the power of the second element-wise.

    Parameters
    ----------
    a, b, *args : NDArray | float
        The arguments to exponentiate. Should contain exactly two elements. Extra arguments are
        ignored.

    Returns
    -------
    NDArray | float
        The element-wise result of raising the first argument to the power of the second.
    """
    return a**b


def neg_(a: NDArray | float, *args: NDArray | float) -> NDArray | float:
    """
    Negates the input element-wise.

    Parameters
    ----------
    a, *args : NDArray | float
        The arguments to negate. Should contain exactly one element. Extra arguments are ignored.

    Returns
    -------
    NDArray | float
        The element-wise negation of the input.
    """
    return -a


def _abs(a: NDArray | float, *args: NDArray | float) -> NDArray | float:
    """
    Computes the absolute value of the input element-wise.

    Parameters
    ----------
    a, *args : NDArray | float
        The arguments to compute the absolute value. Should contain exactly one element. Extra
        arguments are ignored.

    Returns
    -------
    NDArray | float
        The element-wise absolute value of the input.
    """
    return abs(a)


def reciprocal_(a: NDArray | float, *args: NDArray | float) -> NDArray | float:
    """
    Computes the reciprocal of the input element-wise.

    Parameters
    ----------
    a, *args : NDArray | float
        The arguments to compute the reciprocal. Should contain exactly one element. Extra arguments
        are ignored.

    Returns
    -------
    NDArray | float
        The element-wise reciprocal of the input.
    """
    try:
        return 1 / a
    except ZeroDivisionError:
        return float("nan")


def log_(a: NDArray | float, *args: NDArray | float) -> NDArray | float:
    """
    Computes the natural logarithm of the input element-wise.

    Parameters
    ----------
    a, *args : NDArray | float
        The arguments to compute the logarithm. Should contain exactly one element. Extra arguments
        are ignored.

    Returns
    -------
    NDArray | float
        The element-wise natural logarithm of the input.
    """
    return np.log(a)


def exp_(a: NDArray | float, *args: NDArray | float) -> NDArray | float:
    """
    Computes the exponential of the input element-wise.

    Parameters
    ----------
    a, *args : NDArray | float
        The arguments to compute the exponential. Should contain exactly one element. Extra
        arguments are ignored.

    Returns
    -------
    NDArray | float
        The element-wise exponential of the input.
    """
    return np.exp(a)


def sqrt_(a: NDArray | float, *args: NDArray | float) -> NDArray | float:
    """
    Computes the square root of the input element-wise.

    Parameters
    ----------
    a, *args : NDArray | float
        The arguments to compute the square root. Should contain exactly one element. Extra
        arguments are ignored.

    Returns
    -------
    NDArray | float
        The element-wise square root of the input.
    """
    return np.sqrt(a)


add = Operation(
    "add",
    arity=2,
    operation=add_,
    formatter=(r"{0} + {1}", (True, True), True),
    weight=1.0,
)
sub = Operation(
    "sub",
    arity=2,
    operation=sub_,
    formatter=(r"{0} - {1}", (True, True), True),
    weight=1.0,
)
mul = Operation(
    "mul",
    arity=2,
    operation=mul_,
    formatter=(r"{0} * {1}", (True, True), True),
    weight=1.0,
)
div = Operation(
    "div",
    arity=2,
    operation=div_,
    formatter=(r"{0} / {1}", (True, True), True),
    weight=1.0,
)
square = Operation(
    "square",
    arity=1,
    operation=square_,
    formatter=(r"{0} ^ 2", (True,), True),
    weight=1.0,
)
pow = Operation(
    "pow",
    arity=2,
    operation=pow_,
    formatter=(r"{0} ^ {1}", (True, True), True),
    weight=1.0,
)
neg = Operation(
    "neg",
    arity=1,
    operation=neg_,
    formatter=(r"-{0}", (True,), True),
    weight=1.0,
)
abs_ = Operation(
    "abs",
    arity=1,
    operation=_abs,
    formatter=(r"|{0}|", (False,), False),  # no brackets needed in'n'out
    weight=1.0,
)
reciprocal = Operation(
    "reciprocal",
    arity=1,
    operation=reciprocal_,
    formatter=(r"1 / {0}", (True,), True),
    weight=1.0,
)
log = Operation(
    "log",
    arity=1,
    operation=log_,
    formatter=(r"log({0})", (False,), False),  # no brackets needed in'n'out
    weight=1.0,
)
exp = Operation(
    "exp",
    arity=1,
    operation=exp_,
    formatter=(r"exp({0})", (False,), False),  # no brackets needed in'n'out
    weight=1.0,
)
sqrt = Operation(
    "sqrt",
    arity=1,
    operation=sqrt_,
    formatter=(r"sqrt({0})", (False,), False),  # no brackets needed in'n'out
    weight=1.0,
)


OperationOptions = Literal[
    "add",
    "sub",
    "mul",
    "div",
    "square",
    "pow",
    "neg",
    "abs",
    "reciprocal",
    "log",
    "exp",
    "sqrt",
]
builtin_operations: dict[OperationOptions, Operation] = {
    "add": add,
    "sub": sub,
    "mul": mul,
    "div": div,
    "square": square,
    "pow": pow,
    "neg": neg,
    "abs": abs_,
    "reciprocal": reciprocal,
    "log": log,
    "exp": exp,
    "sqrt": sqrt,
}


@overload
def get_operations(
    names: OperationOptions,
    weights: Sequence[int | float | None] | None = None,
) -> Operation: ...
@overload
def get_operations(
    names: Sequence[OperationOptions],
    weights: Sequence[int | float | None] | None = None,
) -> list[Operation]: ...


def get_operations(
    names: OperationOptions | Sequence[OperationOptions],
    weights: Sequence[int | float | None] | None = None,
) -> Operation | list[Operation]:
    """
    Get a list of built-in operations by their names and modify their weights.

    Parameters
    ----------
    names : OperationOptions | Sequence[OperationOptions]
        The names of the operations to retrieve.
    weights : Sequence[int | float | None] | None
        The weights to set the operations.

    > If custom weights are specified, they will be used to alter **existing operations** in place,
    if they were created previously and are in the class instances dictionary
    `~.base.func_unit.Operation._instances`.

    Returns
    -------
    Operation | list[Operation]
        The requested operation(s).

    Raises
    -------
    ValueError
        If no operation names are provided.
    """
    return_single = False
    if isinstance(names, str):
        names = [names]
        return_single = True
    elif len(names) == 0:
        raise ValueError("At least one operation name must be specified.")

    ops = [builtin_operations[name] for name in names]

    if weights is None:
        return ops[0] if return_single else ops

    for op, weight in zip(ops, weights):
        if weight is None:
            continue
        op.weight = weight

    return ops[0] if return_single else ops


@overload
def get_variables(
    indices: int,
    no_span: Literal[True],
    names: str | Sequence[str | None] | None = None,
    weights: Sequence[int | float | None] | None = None,
) -> Variable: ...
@overload
def get_variables(
    indices: int,
    no_span: Literal[False] = False,
    names: str | Sequence[str | None] | None = None,
    weights: Sequence[int | float | None] | None = None,
) -> list[Variable]: ...


def get_variables(
    indices: int | Sequence[int],
    no_span: bool = False,
    names: str | Sequence[str | None] | None = None,
    weights: Sequence[int | float | None] | None = None,
) -> Variable | list[Variable]:
    """
    Get a list of variables by their indices and modify their names/weights.

    Parameters
    ----------
    indices : int | Sequence[int]
        The max index or indices of the variables to retrieve.
        - `int`: The number of variables to retrieve/initialize. The indices will be [0, 1, ...,
        n-1]. This should be the number of features to expect in the input data `X`.

            If `no_span` is true, the integer will be intepreted as a single 0-based index.
        - `Sequence[int]`: A specific list of indices to retrieve. Should be a subset of [0, 1, ...,
        n-1], where `n` is the number of features to expect in the input data `X`.
    no_span : bool
        If true and the `indices` is an integer, it will be interpreted as a single 0-based index,
        instead of spanning the range.
    names : str | Sequence[str]
        The prefix or names of the variables to retrieve.
        - `str`: The prefix name to use for variables. See `~.base.func_unit.Variable.prefix` and
        `~.base.func_unit.IndexedFunction.prefix` for more details.
        - `Sequence[str | None]`: A specific list of names to use for variables. See
        `~.base.func_unit.Variable.name` for more details. The sequence will be padded with None to
        match the length of the index sequence. *This should not be a single string*.
        - `None`: If no name is provided, the default prefix `X` will be used.

    > If custom names or weights are specified, they will be used to alter **existing variables** in
    place, if they were created previously and are in the class instances dictionary
    `~.base.func_unit.Variable._instances`.

    Returns
    -------
    Variable | list[Variable]
        The requested variable(s).

    Raises
    -------
    ValueError
        If no variable indices are provided.
    """
    return_single = False
    if isinstance(indices, int):
        if no_span:
            indices = [indices]
            return_single = True
        else:
            indices = range(indices)

    n = len(indices)
    if n == 0:
        raise ValueError("At least one variable index must be specified.")

    vars = [Variable(idx) for idx in indices]

    if names is None:
        names = []
    elif isinstance(names, str):
        Variable.set(prefix=names)
        names = []
    else:
        names = names[:n]

    if weights is None:
        weights = []
    else:
        weights = weights[:n]

    for op, name, weight in zip_longest(vars, names, weights):
        if name is not None:
            op.name = name
        if weight is not None:
            op.weight = weight

    return vars[0] if return_single else vars


@overload
def get_constants(
    values: Number,
    names: Sequence[str | None] | None = None,
    weights: Sequence[int | float | None] | None = None,
) -> Constant: ...
@overload
def get_constants(
    values: Sequence[Number],
    names: Sequence[str | None] | None = None,
    weights: Sequence[int | float | None] | None = None,
) -> list[Constant]: ...


def get_constants(
    values: Number | Sequence[Number],
    names: Sequence[str | None] | None = None,
    weights: Sequence[int | float | None] | None = None,
) -> Constant | list[Constant]:
    """
    Get a list of constants by their values.

    Parameters
    ----------
    values : Number | Sequence[Number]
        The values of the constants to retrieve/initalize.
    names : Sequence[str | None] | None
        The names to assign to the constants. Typically, the names should be automatically generated
        as the string representations of the values. Make sure you understand the implications if
        providing custom names.
    weights : Sequence[int | float | None] | None
        The weights to assign to the constants.

    > If custom names or weights are specified, they will be used to alter **existing constants** in
    place, if they were created previously and are in the class instances dictionary
    `~.base.func_unit.Constant._instances`.

    Returns
    -------
    Constant | list[Constant]
        The requested constants.

    Raises
    ------
    ValueError
        If no values are specified.
    """
    return_single = False
    if not isinstance(values, Sequence):
        values = [values]
        return_single = True

    cs = [Constant(val) for val in values]
    n = len(cs)
    if n == 0:
        raise ValueError("At least one value must be specified.")

    names = [] if names is None else names[:n]
    weights = [] if weights is None else weights[:n]
    for c, name, weight in zip_longest(cs, names, weights):
        if name is not None:
            c.name = name
        if weight is not None:
            c.weight = weight

    return cs[0] if return_single else cs


# method 1: explicit subclass creation with subclassing parameters
class DelayedConstantPos(
    DelayedConstant, prefix="C_p", initial_guess=1.0, bounds=(0, None), weight=1.0
):
    pass


# method 2: built-in subclass creation with the class method
DelayedConstantNeg = DelayedConstant.create_subclass(
    "DelayedConstantNeg", prefix="C_n", initial_guess=-1.0, bounds=(None, 0), weight=1.0
)
DelayedConstantReal = DelayedConstant  # alias for real-valued constants
DelayedConstantOptions = Literal["C", "C_p", "C_n"] | str

SequenceOfDelayedConstantOptions = (
    list[DelayedConstantOptions]
    | tuple[DelayedConstantOptions]
    | set[DelayedConstantOptions]
    | frozenset[DelayedConstantOptions]
)


@overload
def get_delayed_constants(
    prefixes: DelayedConstantOptions,
    weights: Sequence[int | float | None] | None = None,
) -> DelayedConstant: ...
@overload
def get_delayed_constants(
    prefixes: SequenceOfDelayedConstantOptions,
    weights: Sequence[int | float | None] | None = None,
) -> list[DelayedConstant]: ...


def get_delayed_constants(
    prefixes: DelayedConstantOptions | SequenceOfDelayedConstantOptions,
    weights: Sequence[int | float | None] | None = None,
) -> DelayedConstant | list[DelayedConstant]:
    """
    Get a list of delayed constants by their prefixes and modify their weights. You must create
    subclasses of `DelayedConstant` first if you have custom implementations other than the built-in
    ones.

    The builtin prefixes include:
    - `C`: `~.func_unit.DelayedConstant` (initial_guess=0., bounds=(None, None))
    - `C_p`: `~.func_unit.DelayedConstantPos` (initial_guess=1., bounds=(0., None))
    - `C_n`: `~.func_unit.DelayedConstantNeg` (initial_guess=-1., bounds=(None, 0.))

    Parameters
    ----------
    prefixes : DelayedConstantOptions | Sequence[DelayedConstantOptions]
        The prefixes of the delayed constants to retrieve.
        - `str`: The prefix name to use for the delayed constants.
        - `Sequence[str]`: A specific list of prefixes to use for the delayed constants.

        **Note**: Each prefix must correspond to an existing subclass of `DelayedConstant`.
    weights : Sequence[int | float | None] | None
        The weights to set the delayed constants.

    > If custom weights are specified, they will be used to alter **existing delayed constants** in
    place.

    Returns
    -------
    DelayedConstant | list[DelayedConstant]
        The requested delayed constants.

    Raises
    ------
    ValueError
        If no prefixes are specified.
    """
    return_single = False
    if isinstance(prefixes, str):
        prefixes = [prefixes]
        return_single = True
    elif len(prefixes) == 0:
        raise ValueError("At least one prefix must be specified.")

    dcs: list[DelayedConstant] = []
    for prefix in prefixes:
        cls = DelayedConstant.get(prefix=prefix)
        if cls is None:
            raise KeyError(f"DelayedConstant of prefix '{prefix}' not found.")
        if not issubclass(cls, DelayedConstant):
            raise TypeError(
                f"Class '{cls.__name__}' is not a subclass of DelayedConstant."
            )
        dcs.append(cls())

    if weights is None:
        return dcs[0] if return_single else dcs

    for dc, weight in zip(dcs, weights):
        if weight is not None:
            dc.weight = weight

    return dcs[0] if return_single else dcs
