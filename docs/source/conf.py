# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import os
import sys


sys.path.insert(0, os.path.abspath("../.."))

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "parametric-sr"
copyright = "2025, Sijie Fu"
author = "Sijie Fu"
release = "0.1.0"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",  # auto-document from docstrings
    "sphinx.ext.napoleon",  # support NumPy and Google docstrings
    "sphinx_autodoc_typehints",  # show type hints
    "sphinx.ext.viewcode",  # add links to source code
    "numpydoc",  # robust NumPy doc parsing
]

# Use NumPy style via napoleon
napoleon_google_docstring = False
napoleon_numpy_docstring = True

# Type hints
autodoc_typehints = "description"  # move hints into doc body

templates_path = ["_templates"]
exclude_patterns = []

autosummary_generate = True
autosummary_imported_members = False
autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
    "inherited-members": True,
    # include module-level exported names from __all__
    "exported-members": True,
}

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
