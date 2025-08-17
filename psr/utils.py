"""
utilities
"""

from functools import wraps

from .typing import RngGeneratorSeed


class _noquote_str(str):
    """
    A string with a `__repr__` method that returns the string without quotes.
    """

    def __repr__(self) -> str:
        return self.__str__()


def _track_expression_builder(func):

    @wraps(func)
    def wrapper(
        parent_1,
        parent_2=None,
        /,
        *args,
        random_state: RngGeneratorSeed = None,
        return_tracker: bool = False,
        **kwargs,
    ):
        # Track the expression being built
        expression = func(
            parent_1, parent_2, *args, random_state=random_state, **kwargs
        )
        if not return_tracker:
            return expression

        try:
            from .expression import ExpressionTracker
        except ImportError as e:
            raise ImportError("ExpressionTracker is not available") from e

        tracker = ExpressionTracker(
            expression=expression,
            random_state=random_state if isinstance(random_state, int) else None,
            how=func.__name__,
            parent_1=parent_1,
            parent_2=parent_2,
        )
        return expression, tracker

    return wrapper
