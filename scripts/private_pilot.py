"""Submit only the generated notebook to the authenticated user's private Kaggle workspace."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from build_notebooks import build


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cli", default="kaggle")
    parser.add_argument("owner")
    args = parser.parse_args()
    build()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)
        notebook = Path("notebooks/kaggle_research.ipynb")
        (path / notebook.name).write_bytes(notebook.read_bytes())
        metadata = dict(
            id=f"{args.owner}/simulafork-private-pilot",
            title="SimulaFork Private Pilot",
            code_file=notebook.name,
            language="python",
            kernel_type="notebook",
            is_private=True,
            enable_gpu=True,
            enable_internet=True,
            dataset_sources=[],
            competition_sources=[],
            kernel_sources=[],
        )
        (path / "kernel-metadata.json").write_text(json.dumps(metadata))
        subprocess.run(  # noqa: S603
            [
                args.cli,
                "kernels",
                "push",
                "-p",
                folder,
                "-t",
                "7200",
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
