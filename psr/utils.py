"""
utilities
"""

from typing import Any, Literal, NoReturn, Sequence, overload

import numpy as np
from numpy.typing import NDArray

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


@overload
def get_normalized_weights(weights: None, /, match: None = None) -> NoReturn: ...
@overload
def get_normalized_weights(
    weights: Sequence[float] | None, /, match: Sequence[Any] | None = None
) -> NDArray[np.float64]: ...


def get_normalized_weights(
    weights: Sequence[float] | None, /, match: Sequence[Any] | None = None
) -> NDArray[np.float64]:
    """
    Normalize weights to sum to 1.

    Parameters
    ----------
    weights : Sequence[float] | None
        The weights to normalize. If None, `match` sequence must be provided and the normalized
        weights will be uniform.
    match : Sequence[Any] | None
        Optional sequence to match the length of the returned weights.

    Returns
    -------
    Sequence[float]
        Normalized weights.

    Raises
    ------
    ValueError
        If the weights are negative or do not sum to 1, or if there is a length mismatch.
    """
    if weights is None:
        if match is None:
            raise ValueError("Match sequence must be provided if weights are None.")
        norm_w = np.ones_like(match, dtype=np.float64)
    else:
        norm_w = np.array(weights, dtype=np.float64)
        if np.any(norm_w < 0) or np.allclose(norm_w, 0):
            raise ValueError(
                "Weights cannot be negative and "
                "must contain at least one non-zero value."
            )
        if match is not None and len(norm_w) != len(match):
            raise ValueError("Match sequence must be the same length as weights.")

    norm_w /= np.sum(norm_w)
    return norm_w
