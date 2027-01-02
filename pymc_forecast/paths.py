"""Where the dataset files are: the folder of a checkout, and the same folder on GitHub.

``DATA_DIR`` exists only in a checkout or the sdist, because the wheel leaves it out. It is
resolved from the package, not from the working directory, which belongs to the user's project.

A released wheel downloads from its own release tag, so a release tag must stay. ``main`` is the
fallback, so a renamed folder needs its new name here.
"""

from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
DATA_URL = "https://raw.githubusercontent.com/pymc-labs/pymc-forecast/{ref}/pymc_forecast/data"
