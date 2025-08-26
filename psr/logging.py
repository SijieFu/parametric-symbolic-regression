"""
logging module
"""

import logging
import sys


def _create_logger(name: str | None = None) -> logging.Logger:
    """
    Create a logger for the given name.

    Parameters
    ----------
    name : str | None
        The name of the logger. If None, the logger will be named "PSR".

    Returns
    -------
    logging.Logger
        The created logger.
    """
    logger = logging.getLogger(name or "PSR")
    logger.setLevel(logging.DEBUG)  # Set the default logging level

    # Create a handler that writes log messages to stdout
    stdout_handler = logging.StreamHandler(sys.stdout)
    stdout_handler.setLevel(logging.DEBUG)  # Set the handler's logging level

    # Create a formatter and set it for the handler
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    stdout_handler.setFormatter(formatter)

    logger.addHandler(stdout_handler)

    return logger


logger = _create_logger()
"""
The global logger instance for the `psr` module.
"""
