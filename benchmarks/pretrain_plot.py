"""Render an accessible SVG using the checked Phase 7 summary and earlier SGD results."""
import argparse
import json
from math import ceil, floor
from pathlib import Path
from statistics import median
from xml.sax.saxutils import escape


def render(result, phase5, phase6):
    dark, muted, grid = "#102840", "#486078", "#dce4ee"
    colors = {"lt-full": "#007968", "compile": "#4657bc", "eager": "#b9591e"}
    labels = {"lt-full": "LiteTorch", "compile": "PyTorch compile", "eager": "PyTorch eager"}
    order = ("lt-full", "compile", "eager")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="588" viewBox="0 0 1120 588" '
           'role="img" aria-labelledby="title desc">',
           '<title id="title">GPT-2 Small training on one RTX 4090</title>',
           '<desc id="desc">BF16 AdamW throughput, validation loss by elapsed time, and historical '
           'SGD step timings. Full tables and protocol are in the Phase 7 report.</desc>',
           '<rect width="1120" height="588" fill="#fff"/>',
           '<g font-family="Arial, Helvetica, sans-serif" style="font-variant-numeric:tabular-nums">']

    def text(x, y, msg, size=14, color=muted, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{color}" text-anchor="{anchor}">{escape(msg)}</text>')

    def line(x, y, end, bottom, color=grid, style=""):
        svg.append(f'<line x1="{x}" y1="{y}" x2="{end}" y2="{bottom}" stroke="{color}" {style}/>')

    text(40, 37, "LITETORCH     /     SINGLE GPU TRAINING", 13, colors["lt-full"], 700)
    text(40, 79, "GPT-2 Small  ·  BF16 AdamW", 33, dark, 700)
    text(1080, 51, "RTX 4090     /     124.4M parameters     /     1 × 1,024", 16, dark, 600, "end")
    text(1080, 78, "Tiny Shakespeare bytes     ·     3,000 updates     ·     three seeds", 15, muted, 400, "end")
    line(40, 104, 1080, 104)
    text(40, 142, "Steady training throughput", 21, dark, 700)
    text(40, 167, "Training tokens/s after the first 20 updates", 14)
    text(556, 142, "Validation loss by elapsed time", 21, dark, 700)
    text(556, 167, "From step 500 onward, including startup and evaluation", 14)

    curves = result["median_curve_step_s_loss"]
    points = [r for r in curves if r[0] >= 500]
    xmax = max(20, ceil(max(max(r[1::2]) for r in points) / 20) * 20)
    ymin = floor(min(min(r[2::2]) for r in points) * 10) / 10
    ymax = ceil(max(max(r[2::2]) for r in points) * 10) / 10
    left, top, right, bottom = 609, 206, 1062, 387

    def x(t):
        return round(left + t / xmax * (right - left), 2)

    def y(loss):
        return round(bottom - (loss - ymin) / (ymax - ymin) * (bottom - top), 2)

    for i in range(round(10 * (ymax - ymin)) + 1):
        v = ymin + i / 10
        yy = y(v)
        line(left, yy, right, yy)
        text(left - 12, yy + 5, f"{v:.1f}", anchor="end")
    for i in range(5):
        t = xmax * i // 4
        text(x(t), bottom + 23, f"{t} s", anchor="middle")
    seeds = [k for k in result["metrics"] if k.isnumeric()]
    rates = {b: median(result["metrics"][s][i][result["columns"].index("steady_tps")] for s in seeds)
             for i, b in enumerate(result["backends"])}
    for row, backend in enumerate(order):
        color = colors[backend]
        i = result["backends"].index(backend)
        values = [(x(r[2*i + 1]), y(r[2*i + 2])) for r in points]
        coords = " ".join(f"{a},{b}" for a, b in values)
        dash = ("", 'stroke-dasharray="8 4"', 'stroke-dasharray="3 3"')[row]
        svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.7" '
                   f'stroke-linejoin="round" {dash}/>')
        a, b = values[-1]
        svg.append(f'<circle cx="{a}" cy="{b}" r="4" fill="{color}"/>')
        yy = 221 + row * 74
        line(40, yy - 5, 67, yy - 5, color, 'stroke-width="3" ' + dash)
        text(78, yy, labels[backend], 16, dark, 600)
        text(473, yy, f"{rates[backend]:,}", 18, color, 700, "end")
        width = round(433 * rates[backend] / max(rates.values()), 2)
        for w, fill in [(433, "#eef2f6"), (width, color)]:
            svg.append(f'<rect x="40" y="{yy + 12}" width="{w}" height="14" rx="3" fill="{fill}"/>')

    line(40, 443, 1080, 443)
    text(40, 477, "Earlier SGD benchmarks", 18, dark, 700)
    text(40, 503, "Fixed input, p50 ms per step", 14)
    stages = [("Phase 4", phase5["phase4_ms"]["bfloat16"]),
              ("Phase 5", phase5["steps"]["native-bfloat16"][0]),
              ("Phase 6", median(phase6["repeat_p50_ms"]["graph-bfloat16"]))]
    for i, (name, ms) in enumerate(stages):
        xx = 335 + 250 * i
        text(xx, 476, name, 14, muted, 600)
        text(xx, 511, f"{ms:.2f} ms", 25, dark, 700)
        line(xx, 529, xx + round(210 * ms / stages[0][1]), 529, "#7591ae", 'stroke-width="6"')
    text(40, 568, "AdamW charts use medians across seeds. Each compile run starts with empty compiler caches.", 14)
    return "\n".join([*svg, "</g></svg>", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    folder = Path(__file__).parent / "results/rtx-4090-training"
    parser.add_argument("--summary", type=Path, default=folder / "phase7.json")
    parser.add_argument("--output", type=Path, default=folder.parents[2] / "docs/media/phase7.svg")
    args = parser.parse_args()
    svg = render(*(json.loads(p.read_text()) for p in (args.summary, folder / "phase5.json", folder / "phase6.json")))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(svg)


if __name__ == "__main__":
    main()
