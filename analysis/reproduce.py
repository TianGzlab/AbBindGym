"""Verify public inputs, rebuild summaries and assemble figures offline."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib
from tempfile import TemporaryDirectory

import numpy as np
from pypdf import PdfReader, PdfWriter
import pypdfium2

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
VERSION = tomllib.loads((CODE / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify_tree(root):
    rows = (root/"SHA256SUMS").read_text(encoding="utf-8").splitlines()
    seen = set()
    for row in rows:
        expected, rel = row.split("  ", 1)
        file = (root/rel).resolve()
        if root not in file.parents or file in seen or digest(file.read_bytes()) != expected:
            raise ValueError(f"Manifest check failed for {rel}")
        seen.add(file)
    if not seen:
        raise ValueError(f"Empty manifest in {root}")
    return len(seen)


def pixels(path):
    with pypdfium2.PdfDocument(path) as pdf:
        assert len(pdf) == 1
        page = pdf[0]
        bitmap = page.render(scale=4)
        try:
            return bitmap.to_numpy().copy()
        finally:
            bitmap.close()
            page.close()


def compare(a,b):
    x,y = pixels(a),pixels(b)
    if x.shape != y.shape or not np.array_equal(x,y):
        raise ValueError(f"Figure mismatch at 288 dpi for {a.name}. Check font and PDF library versions.")


def figures(data, root):
    out = root/"figures"
    shutil.copyfile(root/"assembled/Figure_1.pdf", out/"Figure_1.pdf")
    compare(out/"Figure_1.pdf", data/"artwork_reference/Figure_1.pdf")
    for name, expected in {
        "Figure_1":"b310a00422db11679231eed45b231f8f555816f7873ec57fb2c5883655b8584e",
        "Figure_3":"48399eaa3e017d0692573557d69e78f1af5612866dd17bdea10763f73b40a205",
        "Figure_S6":"289a3422b8f39ef630b155268f288c2f0a560b713806ea12412afbe61f66a8b8",
    }.items():
        page = PdfReader(out/(name+".pdf")).pages[0]
        assert digest(page.get_contents().get_data()) == expected, name
    assert "5 splits · seed 314" in PdfReader(out/"Figure_1.pdf").pages[0].extract_text()
    assert "23 eligible models" in PdfReader(out/"Figure_3.pdf").pages[0].extract_text()
    # Keep the reference layouts separate from platform-sensitive redraws.
    for name, title in {
        "Figure_2": "Figure 2",
        "Figure_S2": "Supplementary Figure S2 | a-h",
        "Figure_S3": "Supplementary Figure S3",
    }.items():
        src = data/"zero_shot_reference"/(name+".pdf")
        dst = out/(name+".pdf")
        pdf = PdfWriter(clone_from=PdfReader(src))
        try:
            pdf.add_metadata({"/Title": title})
            pdf.write(dst)
        finally:
            pdf.close()
        compare(dst, src)
    for name in ("Figure_S1","Figure_S7","Figure_S8"):
        shutil.copyfile(data/"artwork_reference"/(name+".pdf"),out/(name+".pdf"))
    s4 = data/"reference/02_Supplementary_Figures/Figure_S4"
    compare(out/"Figure_S4.pdf", s4/"Figure_S4.pdf")
    compare(root/"rebuilt/panels/S4d.pdf", s4/"panels/S4d.pdf")
    shutil.copyfile(data/"identity/AbELA_sequence_identity.pdf", out/"Figure_S5.pdf")
    (root/"Figure_4_layout.pdf").rename(out/"Figure_4.pdf")
    shutil.copyfile(root/"rebuilt/fig4b_s9/Figure_S9.pdf",out/"Figure_S9.pdf")
    for name in ("Figure_4.pdf", "Figure_S9.pdf"):
        compare(out/name, data/"panels"/name)
    expected = {f"Figure_{n}.pdf" for n in range(1, 5)} | {f"Figure_S{n}.pdf" for n in range(1, 10)}
    assert {f.name for f in out.glob("*.pdf")} == expected
    return {str(f.relative_to(root)):digest(f.read_bytes()) for f in sorted(out.glob("*.pdf"))}


def check_pair(data):
    tag = data / "VERSION"
    if not tag.is_file() or tag.read_text(encoding="utf-8").strip() != VERSION:
        raise ValueError(f"Use the companion data for AbBindGym {VERSION} in a fresh directory")
    scatter = data / "reference/01_Main_Figures/Figure_3/data/3e/3e_cross_regime.tsv"
    if digest(scatter.read_bytes()) != "238c5370acbf181a0a56d7894e2a26a6eae37cbb8e9be035b91faad5a0352367":
        raise ValueError("Use the companion data for the full-sequence WT-marginals comparison in S6_zero_shot.")
    # Old statistical inputs can survive extraction over a previous release.
    manifest = {row.split("  ", 1)[1] for row in (data / "SHA256SUMS").read_text().splitlines()}
    extra = [p.name for p in (data / "statistics").iterdir()
             if p.is_file() and p.suffix in {".csv", ".tsv", ".json", ".npz", ".gz"}
             and p.relative_to(data).as_posix() not in manifest]
    if extra:
        raise ValueError(f"Unlisted statistical inputs: {sorted(extra)}. Extract into a fresh directory.")


def run_all(data, archive, fonts, root):
    check_pair(data)
    counts = {p.name:verify_tree(p) for p in (CODE, data)}
    reports = root/"checks"
    reports.mkdir()
    env = dict(os.environ,PYTHONDONTWRITEBYTECODE="1",PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",ABBINDGYM_FONTS=str(fonts))
    def run(label, *args, cwd=root, python=sys.executable):
        print(label, flush=True)
        command = [python,"-B",*map(str,args)]
        process = subprocess.run(command,cwd=cwd,env=env,capture_output=True,text=True)
        (reports/(label+".txt")).write_text(process.stdout+process.stderr,encoding="utf-8")
        if process.returncode:
            sys.stderr.write((process.stdout+process.stderr)[-3200:])
            raise subprocess.CalledProcessError(process.returncode,command)
        return process.stdout

    run("input_tests","-m","unittest","discover","-s","tests","-p","test_benchmark_inputs.py","-v",cwd=CODE)
    run("cpu_suite","-m","pytest","-q","-p","no:cacheprovider","tests",cwd=CODE,
        python=env.get("ABBINDGYM_STATS_PYTHON",sys.executable))
    run("deposit",HERE/"check_public_inputs.py","--archive",archive,"--data",data,"--out",reports/"public_folds.tsv")
    with (reports/"public_folds.tsv").open(encoding="utf-8", newline="") as f:
        tested = list(csv.DictReader(f, delimiter="\t"))
    settings = {r["setting"] for r in tested}
    blocked = {r["setting"] for r in tested if r["loader"] != "PASS"}
    assert len(settings) == 12 and len(tested) == 58 and not blocked
    run("S8B",HERE/"verify_s8b.py",data,"--workbook",next((data/"tables").glob("*_S8_*.xlsx")))
    rebuilt = root/"rebuilt"
    run("rebuild",HERE/"rebuild.py","all","--data",data,"--out",rebuilt)
    run("compare_supervised",HERE/"supervised_figures/verify.py","--release",data/"reference",
        "--rebuilt",rebuilt,"--report",reports/"supervised.json")
    supervised = json.loads((reports/"supervised.json").read_text())
    run("table_checks",HERE/"verify_tables.py","--data",data,"--current",rebuilt/"fig4b_s9","--out",root/"source_data")
    z = json.loads(run("zero_shot",HERE/"verify_figures.py","--data",data,"--rebuilt",rebuilt))
    artwork = {}
    for name, flags in [("assembled",[]),("redrawn",["--s1-rscript","Rscript"])]:
        run("artwork_"+name,HERE/"rebuild_artwork.py","--data",data,"--out",root/name,
            "--arial",fonts/"Arial.ttf",*flags)
        artwork[name] = json.loads(run("compare_"+name,HERE/"verify_figures.py","--data",data,
                                       "--rebuilt",root/name,"--artwork"))
    run("figures",HERE/"panels/figure_labels.py","--data",data,"--out",root/"figures")
    run("layout4",HERE/"panels/apply_fig4.py",rebuilt/"fig4b_s9/Figure_4.pdf")
    run("assemble_s4", HERE/"supervised_figures/fig3/assemble_s4.py", rebuilt, root/"figures",
        "--layout", data/"reference/02_Supplementary_Figures/Figure_S4/layout/S4abc.pdf")
    figure_hashes = figures(data,root)
    pdfs = supervised["pdfs"]
    assert all(v["ordered_text"]["identical"] for v in pdfs.values())
    summary = {
        "status":"offline_checks_passed", "package_version":VERSION, "fold_checks":len(tested),
        "manifest_verified_files":counts,
        "cpu_test_result":(reports/"cpu_suite.txt").read_text().strip().splitlines()[-1],
        "public_pairs":len(settings), "input_loader_pass":len(settings-blocked), "blocked":sorted(blocked),
        "supervised_tables":len(supervised["tables"]),
        "max_absolute_table_delta":max(t["largest_numeric_difference"] for t in supervised["tables"].values()),
        "supervised_text_matches":sum(p["ordered_text"]["identical"] for p in pdfs.values()),
        "supervised_pixel_differences_144dpi":[n for n,p in pdfs.items() if not p["release_vs_rebuilt"]["exact_at_native_size"]],
        "zero_shot":z, "artwork":artwork,
        "figure_matches_288dpi":["Figure_1","Figure_2","Figure_4","Figure_S2","Figure_S3","Figure_S4","S4d","Figure_S9"],
        "figure_sha256":figure_hashes, "S4d_assembled":True,
        "S5_source":"supplied identity figure", "identity_recomputed":False,
        "model_runs":0, "aggregate_checks":json.loads((root/"source_data/checks.json").read_text())}
    (root/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data","archive","fonts","out"):
        parser.add_argument("--"+key,required=True,type=Path)
    args = parser.parse_args()
    data, archive, fonts, out = (path.resolve() for path in (args.data,args.archive,args.fonts,args.out))
    if not __debug__ or os.getenv("PYTHONOPTIMIZE"):
        parser.error("Python assertions must be enabled")
    if out.exists() or out.is_symlink() or any(p in out.parents for p in (data,CODE)):
        parser.error("Use a new directory outside the input trees")
    for path in (archive,fonts/"Arial.ttf",fonts/"Arial Bold.ttf"):
        if not path.is_file():
            parser.error(f"Missing input {path}")
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent,prefix=".abbindgym-") as work:
        root = Path(work)/"result"
        root.mkdir()
        run_all(data,archive,fonts,root)
        if out.exists():
            raise FileExistsError(out)
        root.rename(out)
    print("Offline checks complete. See",out/"summary.json")


if __name__ == "__main__":
    main()
