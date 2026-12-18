"""Draw the revised panels and the small comparison table. assemble.py adds panel letters."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import plot_style
from main_panels import assay_leaders, model_classes, structural_inputs
from supplement_panels import class_weights, public_pair_table

PANELS = [
    ("3b", "3b", model_classes, 8.36, 1.46),
    ("3c", "3c", structural_inputs, 4.76, 2.23),
    ("3d", "3d", assay_leaders, 3.48, 2.23),
    ("S4a", "S4a_table", public_pair_table, 8.36, .58),
    ("S4b", "S4b", class_weights, 4.22, 3.27),
]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--source-data", type=Path, required=True)
    parser.add_argument("panels", nargs="*", help="Printed panel IDs")
    args = parser.parse_args()
    plot_style.DATA = args.source_data
    args.work.mkdir(parents=True, exist_ok=True)
    for panel, name, render, width, height in PANELS:
        if args.panels and panel not in args.panels:
            continue
        fig = plt.figure(figsize=(width,height),facecolor="white")
        render(plot_style.Panel(fig))
        fig.savefig(args.work/(name+"_content.pdf"),metadata={"Creator":"AbBindGym","CreationDate":None,"ModDate":None})
        plt.close(fig)
