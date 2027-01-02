"""Sphinx configuration for the PyMC-Forecast documentation."""

import base64
import io
import json
import shutil

from PIL import Image, ImageOps

from pymc_forecast import __version__

project = "PyMC-Forecast"
copyright = "2026, PyMC Labs"
author = "PyMC Labs"
version = __version__
release = __version__

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "myst_nb",
    "sphinx_copybutton",
    "sphinx_design",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "jupyter_execute", "**.ipynb_checkpoints"]

# -- Autodoc / napoleon ------------------------------------------------------

autodoc_typehints = "none"
autodoc_member_order = "bysource"
autosummary_generate = True
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_param = True
napoleon_use_rtype = False
napoleon_preprocess_types = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "xarray": ("https://docs.xarray.dev/en/stable/", None),
    "arviz": ("https://python.arviz.org/en/stable/", None),
    "pymc": ("https://www.pymc.io/projects/docs/en/stable/", None),
}

# -- MyST / notebooks --------------------------------------------------------

# Notebooks are committed fully executed; render their stored outputs.
nb_execution_mode = "off"
# dollarmath renders the `$...$` / `$$...$$` math in the notebook markdown cells.
myst_enable_extensions = ["amsmath", "colon_fence", "deflist", "dollarmath", "substitution"]

# -- HTML output -------------------------------------------------------------

html_theme = "pydata_sphinx_theme"
html_title = "PyMC-Forecast"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_theme_options = {
    "github_url": "https://github.com/pymc-labs/pymc-forecast",
    "use_edit_page_button": False,
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "secondary_sidebar_items": ["page-toc"],
}
html_context = {
    "github_user": "pymc-labs",
    "github_repo": "pymc-forecast",
    "github_version": "main",
    "doc_path": "docs",
}

# -- Example gallery ---------------------------------------------------------


def write_thumbnails(app):
    """Write one figure of each example notebook to ``examples/thumbnails``.

    The first PNG figure of the cell tagged ``thumbnail`` (the tag of numpyro_forecast),
    or else the last PNG figure of the notebook.
    """
    examples = app.srcdir / "examples"
    shutil.rmtree(examples / "thumbnails", ignore_errors=True)
    (examples / "thumbnails").mkdir()
    for path in examples.glob("*.ipynb"):
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        tagged = [c for c in cells if "thumbnail" in c["metadata"].get("tags", [])]
        figures = [
            output["data"]["image/png"]
            for cell in tagged or cells
            for output in cell.get("outputs", [])
            if "image/png" in output.get("data", {})
        ]
        if figures:
            figure = Image.open(io.BytesIO(base64.b64decode(figures[0 if tagged else -1])))
            thumbnail = ImageOps.pad(figure, (700, 420), color="white")
            thumbnail.save(examples / "thumbnails" / f"{path.stem}.png")


def setup(app):
    app.connect("builder-inited", write_thumbnails)
