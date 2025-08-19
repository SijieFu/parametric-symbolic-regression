"""
utilities
"""

from typing import Any, Literal, Union, get_args, get_origin, overload

from .typing import ExpressionHow


class noquote_str(str):
    """
    A string with a `__repr__` method that returns the string without quotes.
    """

    def __repr__(self) -> str:
        return self.__str__()


@overload
def validate_expression_how(how: ExpressionHow, /) -> Literal[True]: ...
@overload
def validate_expression_how(how: Any, /) -> bool: ...


def validate_expression_how(how: Any, /) -> bool:
    """
    Validate the `how` parameter for :class:`~psr.expression.ExpressionTracker`.

    Parameters
    ----------
    how : ExpressionHow | Any
        The `how` parameter to validate.

    Returns
    -------
    bool
        True if the `how` parameter is valid, False otherwise.
    """
    if isinstance(how, str) or how is None:
        return True

    if how is None:
        return True

    if (
        isinstance(how, tuple)
        and len(how) == 2
        and all(isinstance(x, str) for x in how)
    ):
        return True
    return False
