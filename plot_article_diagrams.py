"""
Draw figures 1 (example of a query) and 2 (architecture) of the article.

    python plot_article_diagrams.py

The architecture is also saved as an Excalidraw file, to edit it by hand.
"""

import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
IMAGES = HERE.parent / "VisualInteligenceTemplate" / "Imgs"
DPI = 600
plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]

INK, GRAY = "#1e1e1e", ("#495057", "#f1f3f5")
BLUE, ORANGE = ("#364fc7", "#dbe4ff"), ("#d9480f", "#fff0e0")
PURPLE, SKY = ("#5f3dc4", "#efe9ff"), ("#1971c2", "#d0ebff")
RED, GREEN = ("#c92a2a", "#ffe8e8"), ("#2b8a3e", "#d3f9d8")
WHITE = "#ffffff"


class Diagram:
    """The same shapes drawn in a PNG and in an Excalidraw file"""

    def __init__(self, width, height, inches):
        self.fig, self.ax = plt.subplots(figsize=(inches, inches * height / width))
        self.ax.set_position([0, 0, 1, 1])
        self.ax.set_xlim(0, width)
        self.ax.set_ylim(height, 0)
        self.ax.axis("off")
        self.points = inches * 72 / width  # Size of one unit in points
        self.elements = []

    def _element(self, kind, x, y, w, h, stroke, fill="transparent", **extra):
        n = len(self.elements)
        self.elements.append({
            "id": f"e{n}", "type": kind, "x": x, "y": y, "width": w, "height": h, "angle": 0,
            "strokeColor": stroke, "backgroundColor": fill, "fillStyle": "solid", "strokeWidth": 2,
            "strokeStyle": "solid", "roughness": 0, "opacity": 100, "groupIds": [], "frameId": None,
            "roundness": None, "seed": n + 1, "version": 1, "versionNonce": n + 1, "isDeleted": False,
            "boundElements": [], "updated": 1, "link": None, "locked": False, **extra,
        })

    def box(self, x, y, w, h, colors, text="", title="", fill=None):
        stroke, background = colors
        fill = fill or background
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=stroke, linewidth=0.8))
        self._element("rectangle", x, y, w, h, stroke, fill)
        if title:
            self.text(x + w / 2, y + 24, title, 22, stroke, bold=True)
        if text:
            self.text(x + w / 2, y + h / 2, text, 20, INK)

    def text(self, x, y, text, size, color, bold=False):
        self.ax.text(x, y, text, fontsize=size * self.points, color=color, ha="center", va="center",
                     linespacing=1.2, fontweight="bold" if bold else "normal")
        lines = text.split("\n")
        w, h = max(map(len, lines)) * size * 0.52, len(lines) * size * 1.25
        self._element("text", x - w / 2, y - h / 2, w, h, color, text=text, originalText=text,
                      fontSize=size, fontFamily=2, textAlign="center", verticalAlign="middle",
                      containerId=None, autoResize=True, lineHeight=1.25)

    def arrow(self, *points, color="#343a40"):
        xs, ys = zip(*points)
        self.ax.plot(xs[:-1], ys[:-1], color=color, linewidth=0.9, solid_capstyle="butt")
        self.ax.annotate("", points[-1], points[-2], arrowprops=dict(
            arrowstyle="-|>,head_width=0.18,head_length=0.36", color=color, linewidth=0.9, shrinkA=0, shrinkB=0))
        x0, y0 = points[0]
        self._element("arrow", x0, y0, max(xs) - min(xs), max(ys) - min(ys), color,
                      points=[[x - x0, y - y0] for x, y in points], lastCommittedPoint=None,
                      startBinding=None, endBinding=None, startArrowhead=None,
                      endArrowhead="triangle", elbowed=False)

    def save(self, png, excalidraw):
        self.fig.savefig(png, dpi=DPI)
        with open(excalidraw, "w", encoding="utf-8") as f:
            json.dump({"type": "excalidraw", "version": 2, "source": "", "elements": self.elements,
                       "appState": {"viewBackgroundColor": WHITE}, "files": {}}, f, indent=1)
        print(f"✓ {png}\n✓ {excalidraw}")


def plot_architecture():
    d = Diagram(1420, 760, inches=6.9)

    # Index construction
    d.box(5, 55, 140, 70, GRAY, "Video\ndatabase")
    d.box(205, 5, 675, 170, BLUE, title="Video decomposition")
    for x, name in ((230, "Full video"), (445, "Scenes"), (660, "Clips")):
        d.box(x, 70, 195, 70, BLUE, name, fill=WHITE)
    d.arrow((145, 90), (205, 90))
    d.arrow((425, 105), (445, 105), color=BLUE[0])
    d.arrow((640, 105), (660, 105), color=BLUE[0])

    d.box(5, 225, 425, 285, ORANGE, title="Text encoding")
    d.box(35, 280, 365, 80, ORANGE, "Dense captions\nLLaVA-NeXT-Video-7B", fill=WHITE)
    d.box(35, 405, 365, 80, ORANGE, "Caption vectors (768D)\nSBERT", fill=WHITE)
    d.arrow((217, 360), (217, 405), color=ORANGE[0])

    d.box(455, 225, 425, 285, PURPLE, title="Visual encoding")
    d.box(485, 280, 365, 80, PURPLE, "Sampled frames\n3 per second", fill=WHITE)
    d.box(485, 405, 365, 80, PURPLE, "Visual vectors (768D)\nCLIP ViT-L/14", fill=WHITE)
    d.arrow((667, 360), (667, 405), color=PURPLE[0])
    d.arrow((317, 175), (317, 225))
    d.arrow((667, 175), (667, 225))

    d.box(5, 560, 875, 195, GRAY, title="Hierarchical index")
    d.box(35, 620, 365, 100, GRAY, "Captions and their vectors\nfor videos, scenes, and clips", fill=WHITE)
    d.box(485, 620, 365, 100, GRAY, "Visual vectors", fill=WHITE)
    d.arrow((217, 510), (217, 560))
    d.arrow((667, 510), (667, 560))

    # Search
    d.box(965, 5, 450, 55, GRAY, "Text query")
    d.box(965, 100, 450, 75, GRAY, "Query encoding\nSBERT and CLIP text encoder")
    d.arrow((1190, 60), (1190, 100))
    d.arrow((1190, 175), (1190, 215))

    d.box(965, 215, 450, 305, SKY, title="Scoring of every clip")
    signals = [("Meaning\nSBERT", 985, 265), ("Keywords\nBM25", 1200, 265),
               ("Images\nCLIP", 985, 350), ("Context\nscene and video", 1200, 350)]
    for name, x, y in signals:
        d.box(x, y, 195, 72, SKY, name, fill=WHITE)
    d.box(985, 452, 410, 50, SKY, "Weighted average", fill=WHITE)
    d.arrow((1190, 422), (1190, 452), color=SKY[0])
    d.arrow((880, 657), (922, 657), (922, 367), (965, 367))

    d.box(965, 560, 450, 80, RED, "Reranking of the 50 best clips\nMiniLM cross-encoder")
    d.arrow((1190, 520), (1190, 560))
    d.box(965, 680, 450, 75, GREEN, "Best clips with their\nstart and end times")
    d.arrow((1190, 640), (1190, 680))

    d.save(IMAGES / "model_architecture.png", HERE.parent / "model_architecture_v2.excalidraw")


def plot_query_example():
    with open(HERE / "ground_truth_dataset.json", encoding="utf-8") as f:
        query = json.load(f)["queries"][0]
    clip = query["relevant_clips"][0]
    rows = [
        ("Query ID", query["id"]),
        ("Query text", query["query_text"]),
        ("Category", query["category"]),
        ("Video ID", clip["video_id"]),
        ("Clip ID", clip["clip_id"]),
        ("Start time", f"{clip['t_start']:.2f} s"),
        ("End time", f"{clip['t_end']:.2f} s"),
        ("Description", clip["description"]),
    ]
    rows = [(label, textwrap.wrap(value, 46)) for label, value in rows]
    step, gap = 0.138, 0.07  # Inches
    height = sum(len(lines) * step + gap for _, lines in rows) + gap
    fig, ax = plt.subplots(figsize=(3.31, height))
    ax.set_position([0, 0, 1, 1])
    ax.set_xlim(0, 3.31)
    ax.set_ylim(height, 0)
    ax.axis("off")
    y = gap
    for i, (label, lines) in enumerate(rows):
        if i:
            ax.plot([0.05, 3.26], [y - gap / 2] * 2, color="#e7e7e7", linewidth=0.6)
        ax.text(0.08, y, label, fontsize=7.5, va="top", color=INK, fontweight="bold")
        for line in lines:
            ax.text(0.83, y, line, fontsize=7.5, va="top", color=INK)
            y += step
        y += gap
    ax.add_patch(Rectangle((0.01, 0.01), 3.29, height - 0.02, fill=False, edgecolor="#c2c2c2", linewidth=0.8))
    fig.savefig(IMAGES / "figure_queries.png", dpi=DPI)
    print(f"✓ {IMAGES / 'figure_queries.png'}")


if __name__ == "__main__":
    plot_architecture()
    plot_query_example()
