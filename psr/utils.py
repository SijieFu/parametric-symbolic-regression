"""
utilities
"""


class _no_quote_str(str):
    """
    A string with a `__repr__` method that returns the string without quotes.
    """

    def __repr__(self) -> str:
        return self.__str__()
