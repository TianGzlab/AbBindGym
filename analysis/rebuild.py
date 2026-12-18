"""Rebuild manuscript artwork and supervised summary statistics from the revision data."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent


def zero_shot(data, output):
    sys.path.insert(0, str(HERE / "zero_shot_figures"))
    import figure2
    import s2
    import s3
    directory = output / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    for name, module in (("Figure_2", figure2), ("Figure_S2", s2), ("Figure_S3", s3)):
        module.draw(data / "zero_shot_figures", directory / (name + ".pdf"))


def supervised(data, output, rscript):
    scripts = HERE / "supervised_figures"
    f3, f4 = scripts / "fig3", scripts / "fig4"
    tables = output / "data"
    figures = output / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="abbindgym-figures-") as temp:
        work = Path(temp)
        native = work / "native"
        native.mkdir()
        env = dict(os.environ, MPLCONFIGDIR=str(work / "mpl"), PYTHONDONTWRITEBYTECODE="1")

        def run(*args):
            subprocess.run([str(value) for value in args], check=True, cwd=work, env=env)

        if not __debug__:
            raise RuntimeError("Run without -O.")
        env["ABBINDGYM_REVISION_DATA"] = str(data)
        env["RSCRIPT"] = str(rscript)
        stats_python = os.environ.get("ABBINDGYM_STATS_PYTHON", sys.executable)
        for group in (f3, f4):
            run(stats_python if group == f4 else sys.executable, group / "prepare_data.py", tables, "--inputs", data / "statistics")
        run(rscript, f3 / "draw.R", tables / "3a_scores.tsv", native, tables / "3a_display.tsv")
        run(stats_python, f3 / "draw.py", "--work", native, "--source-data", tables)
        run(sys.executable, f3 / "assemble.py", "--work", native, "--out", output)
        rank = work / "rank"
        fonts = env.get("ABBINDGYM_FONTS", "/System/Library/Fonts/Supplemental")
        run(sys.executable, HERE / "panels/rank_example.py", "--root", data, "--out", rank, "--fonts", fonts)
        shutil.copyfile(rank / "panel.pdf", output / "panels/S4d.pdf")
        shutil.copyfile(rank / "rank_summary.json", tables / "S4d_rank_summary.json")
        run(sys.executable, f3 / "assemble_s4.py", output, figures)
        run(rscript, f4 / "draw.R", tables, native, "4a", "4c", "4d")
        run(sys.executable, f4 / "export_panels.py", native, output / "panels", "4a", "4c", "4d")
        current = output / "fig4b_s9"
        run(sys.executable, HERE / "fig4b_s9/run.py", "--out", current, "--check-r")
        for name in ("4b_interval.tsv", "4b_model_scores.tsv"):
            shutil.copyfile(current / name, tables / name)
        for name in ("Figure_4.pdf", "Figure_S9.pdf"):
            shutil.copyfile(current / name, figures / name)
        shutil.copyfile(current / "Figure_4b.pdf", output / "panels/4b.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("zero-shot", "supervised", "all"))
    parser.add_argument("--data", type=Path, required=True, help="extracted revision-data folder")
    parser.add_argument("--out", type=Path, required=True, help="new directory for generated files")
    parser.add_argument("--rscript", default="Rscript")
    args = parser.parse_args()
    data, output = args.data.resolve(), args.out.resolve()
    rscript = shutil.which(args.rscript)
    if args.part in ("supervised", "all") and not rscript:
        parser.error("Rscript was not found. Pass the executable with --rscript.")
    if output.exists():
        parser.error("Choose a new output directory to keep previous outputs.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".abbindgym-", dir=output.parent) as temp:
        stage = Path(temp) / "results"
        if args.part in ("zero-shot", "all"):
            zero_shot(data, stage)
        if args.part in ("supervised", "all"):
            supervised(data, stage, rscript)
        stage.rename(output)


if __name__ == "__main__":
    main()
