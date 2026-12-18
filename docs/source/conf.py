project = "gmrtbeam"
html_theme = "furo"
author = "Ujjwal Panda"
master_doc = "contents"
exclude_patterns = [""]
copyright = "2025, Ujjwal Panda"
html_baseurl = "https://astrogewgaw.com/gmrtbeam"

source_suffix = {
    ".md": "markdown",
    ".rst": "restructuredtext",
}

extensions = [
    "nbsphinx",
    "myst_parser",
    "sphinx_sitemap",
    "sphinx_copybutton",
    "sphinx.ext.autodoc",
    "sphinx.ext.viewcode",
    "sphinx.ext.napoleon",
    "sphinx_autodoc_typehints",
    "sphinx.ext.autosectionlabel",
]

# NOTE: Execute only notebooks without stored outputs, so the docs build stays fast.
nbsphinx_execute = "auto"
autodoc_member_order = "bysource"
autosectionlabel_prefix_document = True
