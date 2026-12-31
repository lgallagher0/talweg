# /// script
# dependencies = ["pymupdf==2.3"]
# ///
"""Combine the relabeled timing summary with seven original vector plots.

From a clone with the original commit in its history, run
    uv run docs/pictures/paper.py
    typst compile docs/slop.typ docs/slop.pdf

The second command alone rebuilds the paper from the checked-in plots.
Use --svg DIR to also export individual drawings for editing.

pictures/summary.pdf is the revised first plot, with both slop presets named.
This copies published artwork. It cannot recover the underlying measurements.
results.py draws separate summary charts from results.json for benchmarks.md.
See docs/benchmarks.md for instructions on collecting new measurements.
"""

import argparse
from pathlib import Path
import subprocess

import pymupdf

DOCS = Path(__file__).resolve().parents[1]
SOURCE = "c305440874148a9975d42970fbb0fa3c69d6fb87:docs/slop.pdf"
# Original figures 1 and 3 through 9. Figure 2 was a solver diagram.
NAMES = ("ratios", "evaluations", "control", "horizon", "mpc", "ceres",
         "threads", "quadrotor")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--svg", type=Path, help="directory for individual plots")
  args = parser.parse_args()
  data = subprocess.check_output(["git", "show", SOURCE], cwd=DOCS)
  with pymupdf.open(stream=data, filetype="pdf") as doc:
    # Each top-level Form XObject contains a complete plot with its own fonts.
    forms = [(xref, box) for page in doc
             for xref, _, parent, box in page.get_xobjects() if parent == 0]
    if len(forms) != len(NAMES):
      raise ValueError(f"Expected {len(NAMES)} plots, found {len(forms)}")
    first = len(doc)
    for xref, box in forms:
      page = doc.new_page(width=box[2], height=box[3])
      doc.xref_set_key(page.xref, "Resources", f"<</XObject <</F {xref} 0 R>>>>")
      stream = doc.get_new_xref()
      doc.update_object(stream, "<<>>")
      doc.update_stream(stream, b"/F Do")
      page.set_contents(stream)
    doc.select(range(first + 1, len(doc)))
    with pymupdf.open(DOCS / "pictures" / "summary.pdf") as summary:
      doc.insert_pdf(summary, start_at=0)
    doc.set_metadata({})
    doc.save(DOCS / "plots.pdf", garbage=4, deflate=True, no_new_id=True)
    if args.svg:
      args.svg.mkdir(parents=True, exist_ok=True)
      for page, name in zip(doc, NAMES):
        (args.svg / f"{name}.svg").write_text(page.get_svg_image(), encoding="utf-8")


if __name__ == "__main__":
  main()
