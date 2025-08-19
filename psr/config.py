"""
configuration for the parametric symbolic regression (PSR) package.
"""

from dataclasses import dataclass
from typing import Any

from numpy.typing import NDArray

from .collection import PSRCollection


@dataclass
class Config:
    """
    Configuration for the PSR package.
    """

    # the collection for random selection of function units in building expressions
    psr_collection: PSRCollection[NDArray[Any]] = PSRCollection()
