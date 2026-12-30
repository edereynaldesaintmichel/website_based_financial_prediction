"""Apply the candidate in a temporary module directory, never in the checkout."""

import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path


HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "mlm_training_pipeline"
PATCH = HERE / "fp8_tail.patch"


@contextmanager
def stage():
    with tempfile.TemporaryDirectory(dir=HERE) as name:
        target = Path(name) / SRC.name
        target.mkdir()
        for file in ("annual_engine.py", "annual_fp8.py", "annual_train.py"):
            shutil.copyfile(SRC / file, target / file)
        # The production trainer now includes this patch.
        if "def _groups(" not in (target / "annual_engine.py").read_text():
            subprocess.run(
                ["patch", "-s", "-f", "-F", "0", "-p1", "-i", str(PATCH)],
                cwd=name,
                check=True,
            )
        for path in target.glob("*.py"):
            compile(path.read_text(), str(path), "exec")
        yield target
