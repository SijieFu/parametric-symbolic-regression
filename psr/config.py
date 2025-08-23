"""
configuration for the parametric symbolic regression (PSR) package.
"""

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, ClassVar, Generator, Literal, Optional, TypeAlias

NumpyErrKeys: TypeAlias = Literal["all", "divide", "over", "under", "invalid"]
NumpyErrVals: TypeAlias = Optional[
    Literal["ignore", "raise", "warn", "call", "print", "log"]
]
NumpyErrState: TypeAlias = dict[NumpyErrKeys, NumpyErrVals]


@dataclass
class Config:
    """
    Configuration for the PSR package.
    """

    # class variables to control the PSR environment
    _context_lock: ClassVar[bool] = False  # to prevent nested context managers
    _inplace_update: ClassVar[bool] = False  # see `inplace_update()`
    _allow_singleton: ClassVar[bool] = True  # see `sandbox()`
    _multiprocessing: ClassVar[bool] = False  # see `multiprocess()`

    # numpy error state for when evaluating an :class:`psr.expression.Expression`
    np_errstate: NumpyErrState = field(default_factory=lambda: {"all": "ignore"})

    # random noise level for the initial guess of a DelayedConstant
    initial_guess_noise_scale: float | None = 1.0

    @classmethod
    @contextmanager
    def sandbox(cls) -> Generator[None, None, None]:
        """
        Context manager for sandboxing the PSR environment.
        """
        if cls._context_lock:
            raise RuntimeError(
                "Cannot enter sandbox mode while context is locked. "
                "Nested context managers are not allowed."
            )

        try:
            cls._context_lock = True
            cls._allow_singleton = False
            yield
        finally:
            cls._context_lock = False
            cls._allow_singleton = True

    @classmethod
    @contextmanager
    def inplace_update(cls) -> Generator[None, None, None]:
        """ """
        if cls._context_lock:
            raise RuntimeError(
                "Cannot enable inplace update while context is locked. "
                "Nested context managers are not allowed."
            )

        try:
            cls._context_lock = True
            cls._inplace_update = True
            yield
        finally:
            cls._context_lock = False
            cls._inplace_update = False

    @classmethod
    @contextmanager
    def multiprocessing(cls) -> Generator[None, None, None]:
        """
        Context manager for enabling multiprocessing in the PSR environment.
        """
        if cls._context_lock:
            raise RuntimeError(
                "Cannot enable multiprocessing while context is locked. "
                "Nested context managers are not allowed."
            )

        try:
            cls._context_lock = True
            cls._multiprocessing = True
            yield
        finally:
            cls._context_lock = False
            cls._multiprocessing = False


config = Config()
