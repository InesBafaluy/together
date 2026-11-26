"""Write a study's CSV to the shared results directory and to stdout."""

import sys
from contextlib import contextmanager
from pathlib import Path


class _ResultStream:
    def __init__(self, file):
        self.file = file

    def write(self, text):
        self.file.write(text)
        return sys.stdout.write(text)

    def flush(self):
        self.file.flush()
        sys.stdout.flush()


@contextmanager
def result_csv(script_path):
    """Open results/<script stem>.csv relative to the market_design folder."""
    directory = Path(__file__).resolve().parent / "results"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (Path(script_path).stem + ".csv")
    with path.open("w", encoding="utf-8", newline="") as file:
        yield _ResultStream(file)
