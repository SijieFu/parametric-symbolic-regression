"""
score functions and metrics
"""

from typing import Any, Literal, Protocol, Sequence, TypeAlias, overload

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)

Number: TypeAlias = int | float | np.int_ | np.float64 | np.integer | np.floating
NestedSequence: TypeAlias = Sequence[Number | Sequence["NestedSequence"]]
ArrayLike: TypeAlias = NDArray[Any] | NestedSequence
ArrayOrNumber: TypeAlias = ArrayLike | Number


class ScoreFunction(Protocol):
    """
    A protocol that defines the interface for a scoring function. This protocol is used to represent
    a callable object that computes a score based on the true and predicted values, with optional
    sample weights and additional keyword arguments.

    Methods
    -------
    __call__(y_true, y_pred, *, sample_weight=None, **kwargs) -> float : Computes the score given
        the true values, predicted values, and optional sample weights and additional parameters.

    Parameters
    ----------
    y_true : ArrayOrNumber
        The ground truth values.
    y_pred : ArrayOrNumber
        The predicted values.
    sample_weight : ArrayLike | None, default=None
        Optional array of weights to apply to individual samples. Defaults to None.
    **kwargs : Any
        Additional keyword arguments for the scoring function.

    Returns
    -------
    float
        The computed score as a floating-point number.
    """

    def __call__(
        self,
        y_true: ArrayOrNumber,
        y_pred: ArrayOrNumber,
        *,
        sample_weight: ArrayLike | None = None,
        **kwargs: Any,
    ) -> float: ...


class Scorer:
    """
    A class to encapsulate the scoring function and its parameters. The `__call__` method allows for
    easy invocation of the scoring function with the provided arguments, and the returned float
    value is always the greater the better.
    """

    def __init__(
        self,
        score_func: ScoreFunction,
        *,
        low: Number | None = None,
        high: Number | None = None,
        nan: Number | None = None,
        greater_is_better: bool = True,
    ) -> None:
        """
        Initialize the Scorer with the given parameters.

        Parameters
        ----------
        score_func : ScoreFunction
            The scoring function to use. The signature of the function should match the
            `ScoreFunction` protocol, which takes the following arguments:
                - `X`: The predicted values.
                - `y`: The true values.
                - `sample_weight`: Optional keyword argument for sample weights.
            The return value should always be a float. The return value will be further clipped to
            (low, high) definitions.
        low : Number | None, default=None (keyword-only)
            The lower bound for the returned value from the `score_func`.
        high : Number | None, default=None (keyword-only)
            The upper bound for the returned value from the `score_func`.
        nan : Number | None, default=None (keyword-only)
            The value to use when the returned value from the `score_func` is NaN.
        greater_is_better : bool, default=True (keyword-only)
            Whether a greater score is better. If False, the score will be negated. Note that `low`,
            `high`, and `nan` definitions are **not** dependent on `greater_is_better`.
        """
        self.score_func = score_func
        self.low = low
        self.high = high
        self.nan = float("nan" if nan is None else nan)
        self.greater_is_better = greater_is_better

    def __call__(
        self,
        y_true: ArrayOrNumber,
        y_pred: ArrayOrNumber,
        *,
        sample_weight: ArrayLike | None = None,
    ) -> float:
        """
        Call the scoring function with the provided arguments.

        Parameters
        ----------
        y_true : ArrayOrNumber
            The true values.
        y_pred : ArrayOrNumber
            The predicted values.
        sample_weight : ArrayLike | None, default=None (keyword-only)
            Sample weights for the scoring function.

        Returns
        -------
        float
            The computed score.
        """
        try:
            score = self.score_func(y_true, y_pred, sample_weight=sample_weight)
        except:
            score = float("nan")

        score = float(np.clip(score, self.low, self.high))
        if np.isnan(score):
            score = self.nan

        if self.greater_is_better:
            return score
        return -score


mean_absolute_error_scorer = Scorer(mean_absolute_error, greater_is_better=False)  # type: ignore
mean_squared_error_scorer = Scorer(mean_squared_error, greater_is_better=False)  # type: ignore
root_mean_squared_error_scorer = Scorer(
    root_mean_squared_error, greater_is_better=False  # type: ignore
)
r2_scorer = Scorer(r2_score, low=-1.0, high=1.0, nan=-1.0, greater_is_better=True)  # type: ignore

# all keys should be in lowercase
scorers = {
    "mae": mean_absolute_error_scorer,
    "mse": mean_squared_error_scorer,
    "rmse": root_mean_squared_error_scorer,
    "r2": r2_scorer,
}


@overload
def get_scorer(
    name: Literal["mae", "mse", "rmse", "r2"], default: Scorer | None = None, /
) -> Scorer: ...
@overload
def get_scorer(name: str, default: Scorer | None = None, /) -> Scorer | None: ...


def get_scorer(
    scoring: Literal["mae", "mse", "rmse", "r2"] | str, default: Scorer | None = None, /
) -> Scorer | None:
    """
    Get the scorer by name. If not found, return the default scorer.

    Parameters
    ----------
    scoring : Literal["mae", "mse", "rmse", "r2"] | str
        The name of the scorer to retrieve. The name is case-insensitive.
    default : Scorer | None, default=None
        The default scorer to return if the requested scorer is not found.

    Returns
    -------
    Scorer | None
        The requested scorer, or the default scorer if not found.
    """
    return scorers.get(scoring.lower(), default)
