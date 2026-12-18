"""Export five manuscript figures from their editable masters and archived panel artwork."""
import argparse
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--arial", type=Path, required=True, help="installed Arial regular TrueType file")
    parser.add_argument("--s1-rscript", help="optionally redraw S1 screening panels from aggregate source tables")
    args = parser.parse_args()
    output = args.out.resolve()
    if output.exists():
        parser.error("Choose a new output directory.")
    if not args.arial.is_file():
        parser.error("Pass an installed Arial TrueType file.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".artwork-") as temp:
        root = Path(temp) / "artwork"
        shutil.copytree(args.data / "artwork", root)
        shutil.copytree(Path(__file__).resolve().parent / "artwork", root, dirs_exist_ok=True)
        figures = Path(temp) / "figures"
        figures.mkdir()

        def run(path, *arguments):
            subprocess.run([sys.executable, str(root / path), *map(str, arguments)], check=True)

        run("Figure_1/code/export_figure1.py", root / "Figure_1/artwork/Figure_1.ai", figures / "Figure_1.pdf")
        s1 = root / "Figure_S1"
        spec = importlib.util.spec_from_file_location("s1_layout", s1 / "code/assemble_s1.py")
        layout = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(layout)
        s1_panels = s1 / "R_outputs"
        if args.s1_rscript:
            s1_panels = Path(temp) / "s1-screening"
            subprocess.run([args.s1_rscript, str(s1 / "code/04_lab2025_screening_overview.R"), str(s1_panels)], check=True, cwd=temp)
        layout.assemble(s1 / "artwork/Figure_S1_before_dataset_label.pdf", s1_panels, figures / "Figure_S1.pdf")
        run("Figure_S6/code/assemble_S6.py", root / "Figure_S6/R_outputs/S6b.pdf", figures / "Figure_S6.pdf")
        run("Figure_S7/code/punctuation.py", root / "Figure_S7/working_source/original_layout.pdf",
            figures / "Figure_S7.pdf", args.arial.resolve())
        run("Figure_S8/code/correct_axis_unit.py", figures / "Figure_S1.pdf", figures / "Figure_S8.pdf")
        figures.rename(output)


if __name__ == "__main__":
    main()
