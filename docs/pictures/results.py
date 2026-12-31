#!/usr/bin/env python3
"""Draws ratios.svg and mpc.svg from results.json, all in this folder."""

import json
import math
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
WIDTH = 480
INK, MUTED, GRID, SLOP = "#2c2c2c", "#5f5e5a", "#e4e4e0", "#257de0"


def text(x, y, words, anchor="start", color=INK, more=""):
  return (f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
          f'fill="{color}" {more}>{words}</text>')


def line(x1, y1, x2, y2, color, width=1):
  return (f'<path d="M{x1:.1f} {y1:.1f} L{x2:.1f} {y2:.1f}" '
          f'stroke="{color}" stroke-width="{width}"/>')


def write(name, title, description, height, parts):
  head = (
      f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" '
      f'height="{height}" viewBox="0 0 {WIDTH} {height}" role="img" '
      "font-family=\"-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif\" "
      f'font-size="13">\n<title>{title}</title>\n<desc>{description}</desc>\n'
      f'<rect x="0.5" y="0.5" width="{WIDTH - 1}" height="{height - 1}" rx="8" '
      'fill="#ffffff" stroke="#d1d9e0"/>\n')
  (HERE / name).write_text(head + "\n".join(parts) + "\n</svg>\n")


def ratios(data):
  left, right, top, step = 232, 420, 78, 21
  low, high = math.log(0.2), math.log(16)
  place = lambda r: left + (right - left) * (math.log(r) - low) / (high - low)
  marks, y = [], top
  for group in data["ratios"]:
    y += 27
    marks.append(text(16, y, f'{group["solver"]} <tspan font-weight="400" fill='
                      f'"{MUTED}">against {group["preset"]}</tspan>',
                      more='font-weight="600"'))
    for label, count, ratio in group["rows"]:
      y += step
      x = place(ratio)
      marks += [
          text(16, y, f'{label} <tspan fill="{MUTED}">({count})</tspan>'),
          line(place(1), y - 4.5, x, y - 4.5, MUTED, 2),
          f'<circle cx="{x:.1f}" cy="{y - 4.5:.1f}" r="4.5" fill="{INK}"/>',
          text(464, y, f"{ratio:.3g}" if ratio >= 10 else f"{ratio:.2f}", "end")]
  bottom = y + 10
  parts = [text(16, 26, "Time of the other solver divided by slop's",
                more='font-weight="600"'),
           text(16, 50, "(number of problems)", color=MUTED),
           text(place(1) - 8, 50, "slop slower", "end", MUTED),
           text(place(1) + 8, 50, "slop faster", "start", MUTED)]
  # The heading of a group runs over the grid.
  for tick in (0.25, 0.5, 1, 2, 4, 8, 16):
    x = place(tick)
    parts += [line(x, top, x, bottom, MUTED if tick == 1 else GRID,
                   1.5 if tick == 1 else 1),
              text(x, top - 6, f"{tick:g}", "middle", MUTED, 'font-size="12"')]
  halo = [m.replace("<text ", '<text stroke="#ffffff" stroke-width="5" '
                    'paint-order="stroke" ', 1)
          if m.startswith("<text") else m for m in marks]
  parts += halo + [text(16, bottom + 24, data["measured"], color=MUTED,
                        more='font-size="12"')]
  rows = "; ".join(f'{g["solver"]} against {g["preset"]}, {label}: {ratio}'
                   for g in data["ratios"] for label, _, ratio in g["rows"])
  write("ratios.svg", "Time of other solvers divided by slop's", rows,
        round(bottom + 38), parts)


def mpc(data):
  left, right, y = 96, 330, 26
  parts = [text(16, y, "Median time per warm-started MPC solve",
                more='font-weight="600"'),
           text(464, y, "solved", "end", MUTED)]
  for panel in data["mpc"]:
    y += 30
    parts.append(text(16, y, panel["robot"], more='font-weight="600"'))
    longest = max(time for _, time, _ in panel["rows"])
    start = y + 7
    for solver, time, solved in panel["rows"]:
      y += 22
      end = left + (right - left) * time / longest
      parts += [
          text(16, y, solver),
          f'<path d="M{left} {y - 12} H{end - 4:.1f} q4 0 4 4 v7 q0 4 -4 4 '
          f'H{left} z" fill="{SLOP if solver == "slop" else "#8f8e89"}"/>',
          text(end + 7, y, f"{time:.3g} ms" if time >= 1 else f"{time:.2f} ms"),
          text(464, y, solved, "end", MUTED)]
    parts.append(line(left, start, left, y + 6, MUTED))
  y += 32
  parts.append(text(16, y, data["measured"], color=MUTED,
                    more='font-size="12"'))
  rows = "; ".join(f'{p["robot"]}, {solver}: {time} ms, solved {solved}'
                   for p in data["mpc"] for solver, time, solved in p["rows"])
  write("mpc.svg", "Median time per warm-started MPC solve", rows, y + 14, parts)


def main():
  data = json.loads((HERE / "results.json").read_text())
  ratios(data)
  mpc(data)


if __name__ == "__main__":
  main()
