"""
typing
"""

from typing import Any, Callable, Hashable, Literal, Protocol, Self, Sequence, TypedDict

from numpy.typing import NDArray
from scipy.optimize._constraints import LinearConstraint, NonlinearConstraint

# for now, Number only represent real values; complex values are not supported
Number = int | float


class _ArrayLike(Protocol):
    def __getitem__(self, *args: Any, **kwargs: Any) -> Self | Number | Any: ...

    def __len__(self) -> int: ...

    @property
    def shape(self) -> Sequence[int]: ...


ArrayLike = _ArrayLike | NDArray


class _ScipyConstraintA(TypedDict, total=True):
    type: str
    fun: Callable


class _ScipyConstraintB(TypedDict, total=False):
    jac: Callable
    args: Sequence


class _ScipyConstraintCombined(_ScipyConstraintA, _ScipyConstraintB):
    pass


_ScipyConstraint = LinearConstraint | NonlinearConstraint | _ScipyConstraintCombined


class _ScipyMinimizeOptions(TypedDict, total=False):
    maxiter: int
    disp: bool


class ScipyMinimizeOptions(TypedDict, total=False):
    method: str | None
    jac: Literal["2-point", "3-point", "cs"] | bool | Callable | None
    hess: Literal["2-point", "3-point", "cs"] | bool | Callable | None
    hessp: Callable | None
    constraints: _ScipyConstraint | list[_ScipyConstraint] | None
    tol: float | None
    options: _ScipyMinimizeOptions | None
    callback: Callable | None
