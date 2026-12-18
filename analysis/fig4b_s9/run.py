"""Run the self-contained analysis. Usage: python run.py --out build --check-r"""
from pathlib import Path
import argparse
import os
import subprocess
import sys
from analyse import analyse, HERE, DATA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "build")
    parser.add_argument("--check-r", action="store_true", help="Also run independent base R calculations")
    parser.add_argument("--numbers-only", action="store_true", help="Skip graphics and font dependencies")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without Python -O so validation checks are active.")
    out = args.out.resolve()
    if out in (DATA, HERE) or DATA in out.parents:
        parser.error("Choose a separate output directory.")
    out.mkdir(exist_ok=True, parents=True)
    analyse(out)
    if args.check_r:
        r = subprocess.run([os.getenv("RSCRIPT", "Rscript"), "--vanilla", HERE / "check.R", out, DATA],
                           check=True, text=True, stdout=subprocess.PIPE)
        (out / "R_validation.txt").write_text(r.stdout, encoding="utf-8")
        print(r.stdout.strip())
    if not args.numbers_only:
        for name in ["draw_4b.py", "draw_s9.py"]:
            subprocess.run([sys.executable, "-B", HERE / name, out], check=True)
        import pypdfium2
        pdf = pypdfium2.PdfDocument(str(out / "Figure_S9.pdf"))
        image = pdf[0].render(scale=300 / 72).to_pil()
        image.save(out / "Figure_S9_300dpi.png", dpi=(300, 300))
        pdf.close()
    print("Outputs:", out)


if __name__ == "__main__":
    main()
