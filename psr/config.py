"""
configuration for the parametric symbolic regression (PSR) package.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from typing import ClassVar, Generator


@dataclass
class Config:
    """
    Configuration for the PSR package.
    """

    # class variables to control the PSR environment
    _allow_singleton: ClassVar[bool] = True  # see `sandbox()`
    _multiprocessing: ClassVar[bool] = False  # see `multiprocess()`

    @classmethod
    @contextmanager
    def sandbox(cls) -> Generator[None, None, None]:
        """
        Context manager for sandboxing the PSR environment.
        """
        if cls._multiprocessing:
            raise RuntimeError(
                "Cannot enter sandbox mode while multiprocessing is enabled."
            )

        cls._allow_singleton = False
        try:
            yield
        finally:
            cls._allow_singleton = True

    @classmethod
    @contextmanager
    def inplace_update(cls) -> Generator[None, None, None]:
        """ """
        raise NotImplementedError

    @classmethod
    @contextmanager
    def multiprocessing(cls) -> Generator[None, None, None]:
        """
        Context manager for enabling multiprocessing in the PSR environment.
        """
        if not cls._allow_singleton:
            raise RuntimeError(
                "Cannot enable multiprocessing while singleton functions are disallowed."
            )

        cls._multiprocessing = True
        try:
            yield
        finally:
            cls._multiprocessing = False


config = Config()
