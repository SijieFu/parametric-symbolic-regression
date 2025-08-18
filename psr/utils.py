"""
utilities
"""

from typing import Any

from .typing import ExpressionHow


class _noquote_str(str):
    """
    A string with a `__repr__` method that returns the string without quotes.
    """

    def __repr__(self) -> str:
        return self.__str__()


def _validate_expression_how(how: ExpressionHow | Any, /) -> bool:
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

    if isinstance(how, str):
        return True
    if (
        isinstance(how, tuple)
        and len(how) == 2
        and all(isinstance(h, str) for h in how)
    ):
        return True
    if how is None:
        return True
    return False
