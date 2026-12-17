"""
Evaluate HiDeCap-RAG on the public benchmark Charades-STA.

LLaVA describes each video every 2 seconds and CLIP reads a frame every half second.
Both are placed on the same time grid, made of short cells. For a query, every cell gets a score from the same
signals as the main system (SBERT, BM25, CLIP, cross-encoder), and the answer is the
run of cells that stands out the most from the rest of the video. Its start and end
are therefore predicted, and not taken from clips that were cut in advance.

Run from the Code folder, in this order:

    python -m benchmark.charades_sta check    --videos <folder> --annotations <folder>
    python -m benchmark.charades_sta index    --videos <folder> --annotations <folder> --split dev
    python -m benchmark.charades_sta tune     --annotations <folder>
    python -m benchmark.charades_sta index    --videos <folder> --annotations <folder> --split test
    python -m benchmark.charades_sta evaluate --annotations <folder>

`dev` is a sample of videos of the official TRAIN split. The settings are chosen on it
and the test split is only read by `evaluate`. `index` can be stopped and started again.
"""

import argparse
import itertools
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

CAPTION_STEP = 2.0  # Seconds between two captions
CONTEXT = 1.0       # Seconds added on each side of this step for the frames of its caption
FRAMES = 8          # Frames given to the captioning model for one caption
FRAME_STEP = 0.5    # Seconds between two CLIP frames
DEV_VIDEOS = 200
SEED = 42
PROMPTS = {
    # name: (prompt, longest answer in tokens)
    "long": (
        "Describe in one or two sentences what the person is doing in this video, "
        "which objects they use, and the place.", 80),
    "short": (
        "In one short sentence, say only what action the person is doing and with which object. "
        "Do not describe the room, the clothes, or the mood.", 40),
}
SIGNALS = ("dense", "lexical", "visual", "rerank")
IOUS = (0.3, 0.5, 0.7)

OUT = Path(__file__).resolve().parent / "charades_sta"
MODELS = Path(__file__).resolve().parents[1] / "models" / "Models"


# ============================================================================
# DATA
# ============================================================================

def read_annotations(folder: Path, split: str):
    """[(video id, start, end, query)] of the official file of a split"""
    name = f"charades_sta_{split}.txt"
    path = next((p for p in Path(folder).rglob("*.txt") if p.name.lower() == name), None)
    if path is None:
        raise SystemExit(f"{name} was not found in {folder}")
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if "##" in line:
            left, query = line.split("##", 1)
            video, start, end = left.split()
            rows.append((video, float(start), float(end), query.strip()))
    return rows


def load_split(folder: Path, split: str):
    if split == "test":
        return read_annotations(folder, "test")
    rows = read_annotations(folder, "train")
    videos = sorted({r[0] for r in rows})
    chosen = set(random.Random(SEED).sample(videos, min(DEV_VIDEOS, len(videos))))
    return [r for r in rows if r[0] in chosen]


def find_videos(folder: Path):
    return {p.stem: p for p in Path(folder).rglob("*.mp4")}


def video_duration(path: Path) -> float:
    import cv2
    cap = cv2.VideoCapture(str(path))
    fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    return count / fps if fps > 0 else 0.0


def read_frames(path: Path, rate: float = 4.0):
    """RGB frames at a fixed rate, their times, and the duration of the video"""
    import cv2
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, times, i, target = [], [], 0, 0.0
    while cap.grab():
        if i / fps >= target:
            ok, frame = cap.retrieve()
            if ok:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                times.append(i / fps)
            target += 1 / rate
        i += 1
    cap.release()
    return frames, np.array(times), i / fps


# ============================================================================
# INDEX
# ============================================================================

class Captioner:
    """LLaVA-NeXT-Video: one caption for each group of frames"""

    def __init__(self, path: str, four_bit: bool, prompt: str):
        import torch
        from transformers import (
            BitsAndBytesConfig, LlavaNextVideoForConditionalGeneration, LlavaNextVideoProcessor
        )
        self.torch = torch
        self.processor = LlavaNextVideoProcessor.from_pretrained(path)
        self.processor.tokenizer.padding_side = "left"
        options = {"torch_dtype": torch.float16, "device_map": {"": 0}}
        if four_bit:
            options["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
            )
        self.model = LlavaNextVideoForConditionalGeneration.from_pretrained(path, **options).eval()
        text, self.max_tokens = PROMPTS[prompt]
        self.prompt = f"USER: <video>\n{text} ASSISTANT:"

    def __call__(self, clips):
        inputs = self.processor(
            text=[self.prompt] * len(clips), videos=clips, padding=True, return_tensors="pt"
        ).to(self.model.device, self.torch.float16)
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=self.max_tokens, do_sample=False)
        texts = self.processor.batch_decode(
            output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )
        return [t.strip() for t in texts]


class FrameEncoder:
    """CLIP ViT-L/14, the visual encoder of the main system"""

    def __init__(self):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = CLIPProcessor.from_pretrained(MODELS / "CLIP_ViT_L_14")
        self.model = CLIPModel.from_pretrained(MODELS / "CLIP_ViT_L_14").to(self.device).eval()

    def unload(self):
        del self.model
        if self.device == "cuda":
            self.torch.cuda.empty_cache()

    def _normalize(self, x):
        return (x / x.norm(dim=-1, keepdim=True)).float().cpu().numpy()

    def images(self, frames):
        with self.torch.inference_mode():
            inputs = self.processor(images=frames, return_tensors="pt").to(self.device)
            pooled = self.model.vision_model(pixel_values=inputs["pixel_values"]).pooler_output
            return self._normalize(self.model.visual_projection(pooled))

    def texts(self, queries):
        parts = []
        with self.torch.inference_mode():
            for i in range(0, len(queries), 128):
                inputs = self.processor(
                    text=queries[i:i + 128], return_tensors="pt", padding=True, truncation=True
                ).to(self.device)
                pooled = self.model.text_model(
                    input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]
                ).pooler_output
                parts.append(self._normalize(self.model.text_projection(pooled)))
        return np.concatenate(parts)


def count_cells(duration: float, step: float) -> int:
    return max(1, int(np.ceil(duration / step - 0.25)))   # A very short last cell is dropped


def caption_path(video: str, prompt: str) -> Path:
    return OUT / f"captions_{prompt}" / f"{video}.json"


def index(args):
    """Write one file per video, so that a stopped run continues where it was"""
    from tqdm import tqdm
    paths = find_videos(args.videos)
    wanted = sorted({r[0] for r in load_split(args.annotations, args.split)})[:args.limit]
    missing = [v for v in wanted if v not in paths]
    if missing:
        raise SystemExit(f"{len(missing)} videos are missing, for example {missing[:5]}")
    for folder in (OUT / "clip", caption_path("", args.prompt).parent):
        folder.mkdir(parents=True, exist_ok=True)

    # One model at a time: both together do not fit in 16 GB of GPU memory
    todo = [v for v in wanted if not (OUT / "clip" / f"{v}.npy").exists()]
    if todo:
        encoder = FrameEncoder()
        for video in tqdm(todo, desc="CLIP"):
            frames, times, duration = read_frames(paths[video])
            if not frames:
                raise SystemExit(f"{paths[video]} cannot be read")
            moments = (np.arange(count_cells(duration, FRAME_STEP)) + 0.5) * FRAME_STEP
            picks = [int(np.abs(times - m).argmin()) for m in moments]
            features = [encoder.images([frames[i] for i in picks[k:k + 32]]) for k in range(0, len(picks), 32)]
            np.save(OUT / "clip" / f"{video}.npy", np.concatenate(features).astype(np.float32))
        encoder.unload()

    todo = [v for v in wanted if not caption_path(v, args.prompt).exists()]
    print(f"{len(wanted)} videos in {args.split}, {len(todo)} to describe")
    if not todo:
        return
    captioner = Captioner(args.llava, args.four_bit, args.prompt)
    for video in tqdm(todo, desc="Captions"):
        frames, times, duration = read_frames(paths[video])
        groups = []
        for c in range(count_cells(duration, CAPTION_STEP)):
            start, end = c * CAPTION_STEP - CONTEXT, (c + 1) * CAPTION_STEP + CONTEXT
            inside = np.where((times >= start) & (times < end))[0]
            if len(inside) == 0:
                inside = np.array([len(frames) - 1])
            picks = inside[np.linspace(0, len(inside) - 1, FRAMES).round().astype(int)]
            groups.append(np.stack([frames[i] for i in picks]))
        captions = []
        for i in range(0, len(groups), args.batch):
            captions += captioner(groups[i:i + args.batch])
        caption_path(video, args.prompt).write_text(
            json.dumps({"duration": duration, "captions": captions}, ensure_ascii=False), encoding="utf-8"
        )


# ============================================================================
# SCORES
# ============================================================================

class Corpus:
    """Captions and frames of the videos of a split, and their scores for every query"""

    def __init__(self, rows, prompt):
        self.rows = rows
        self.videos = sorted({r[0] for r in rows})
        self.duration, self.captions, self.caption_of, self.visual = {}, [], {}, {}
        for v in self.videos:
            path = caption_path(v, prompt)
            if not path.exists() or not (OUT / "clip" / f"{v}.npy").exists():
                raise SystemExit(f"{v} is not indexed yet: run `index` first")
            data = json.loads(path.read_text(encoding="utf-8"))
            first = len(self.captions)
            self.captions += data["captions"]
            self.caption_of[v] = slice(first, len(self.captions))
            self.duration[v] = data["duration"]
            self.visual[v] = np.load(OUT / "clip" / f"{v}.npy")

    def compute(self):
        """
        For each query, {signal: scores over the video of the query}: one score per frame
        for "visual" and one score per caption for the others.
        """
        import torch
        from sentence_transformers import CrossEncoder, SentenceTransformer
        from videoRetrieval.lexical_retrieval import BM25Index

        queries = [r[3] for r in self.rows]
        sbert = SentenceTransformer(str(MODELS / "SentenceTransformer_MPNet"))
        encode = lambda texts: sbert.encode(
            texts, batch_size=128, normalize_embeddings=True, convert_to_numpy=True
        )
        query_text, caption_text = encode(queries), encode(self.captions)
        query_clip = FrameEncoder().texts(queries)
        bm25 = BM25Index(self.captions)

        pairs = [(r[3], c) for r in self.rows for c in self.captions[self.caption_of[r[0]]]]
        reranker = CrossEncoder(str(MODELS / "CrossEncoder_MiniLM"))
        logits = np.asarray(reranker.predict(
            pairs, batch_size=256, show_progress_bar=False, activation_fn=torch.nn.Identity()
        )).reshape(-1)

        scores, used = [], 0
        for q, (video, _, _, text) in enumerate(self.rows):
            own = self.caption_of[video]
            count = own.stop - own.start
            scores.append({
                "dense": caption_text[own] @ query_text[q],
                "lexical": bm25.score(text)[own],
                "visual": self.visual[video] @ query_clip[q],
                "rerank": logits[used:used + count],
            })
            used += count
        return scores


def on_grid(values, source_step, step, cells):
    """Scores measured every `source_step` seconds, averaged or repeated on cells of `step` seconds"""
    if source_step <= step:
        size = int(round(step / source_step))
        return np.array([
            values[min(c * size, len(values) - 1):(c + 1) * size].mean() for c in range(cells)
        ])
    position = ((np.arange(cells) + 0.5) * step / source_step).astype(int)
    return values[np.minimum(position, len(values) - 1)]


def fuse(signals, weights):
    """Weighted average of standardized signals, as in the main system"""
    total = np.zeros(len(signals[0]))
    for s, w in zip(signals, weights):
        total += w * (s - s.mean()) / (s.std() + 1e-9)
    return total / sum(weights)


# ============================================================================
# START AND END
# ============================================================================

def locate(scores: np.ndarray, duration: float, gamma: float, step: float):
    """
    Run of cells that stands out the most: the difference between the mean score inside
    and outside, times (n_in * n_out / n) ** gamma. A higher gamma favors longer answers.
    """
    n = len(scores)
    if n == 1:
        return 0.0, duration
    total = np.concatenate([[0.0], np.cumsum(scores)])
    start, stop = np.triu_indices(n + 1, k=1)
    inside = stop - start
    keep = inside < n
    start, stop, inside = start[keep], stop[keep], inside[keep]
    outside = n - inside
    part = total[stop] - total[start]
    contrast = part / inside - (total[-1] - part) / outside
    best = np.argmax(contrast * (inside * outside / n) ** gamma)
    end = duration if stop[best] == n else stop[best] * step
    return float(start[best] * step), float(end)


def iou(a, b):
    overlap = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return overlap / union if union > 0 else 0.0


def predict(corpus, scores, weights, gamma, step):
    """Answers when the video is known. `gamma=None` returns the best single cell"""
    names = [s for s in SIGNALS if weights.get(s, 0) > 0]
    answers = []
    for (video, *_), own in zip(corpus.rows, scores):
        duration = corpus.duration[video]
        cells = count_cells(duration, step)
        fused = fuse(
            [on_grid(own[s], FRAME_STEP if s == "visual" else CAPTION_STEP, step, cells) for s in names],
            [weights[s] for s in names]
        )
        if gamma is None:
            best = int(np.argmax(fused))
            answers.append((best * step, min((best + 1) * step, duration)))
        else:
            answers.append(locate(fused, duration, gamma, step))
    return answers


def overlaps(rows, answers):
    return np.array([iou(a, (r[1], r[2])) for a, r in zip(answers, rows)])


def summary(values, rows=None, rounds=2000):
    """R1@IoU and mean IoU in %, with a 95% interval that resamples the videos"""
    def metrics(x):
        return [100 * float((x >= t).mean()) for t in IOUS] + [100 * float(x.mean())]
    names = [f"R1@{t}" for t in IOUS] + ["mIoU"]
    result = dict(zip(names, metrics(values)))
    if rows is not None:
        groups = defaultdict(list)
        for i, r in enumerate(rows):
            groups[r[0]].append(i)
        groups = [np.array(g) for g in groups.values()]
        rng = np.random.default_rng(SEED)
        samples = np.array([
            metrics(values[np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])])
            for _ in range(rounds)
        ])
        low, high = np.percentile(samples, [2.5, 97.5], axis=0)
        result["ci95"] = {n: [float(a), float(b)] for n, a, b in zip(names, low, high)}
    return result


# ============================================================================
# COMMANDS
# ============================================================================

def check(args):
    paths = find_videos(args.videos)
    print(f"{len(paths)} mp4 files in {args.videos}")
    for split in ("train", "test"):
        try:
            rows = read_annotations(args.annotations, split)
        except SystemExit as error:
            print(f"{split}: {error}")
            continue
        videos = {r[0] for r in rows}
        print(f"{split}: {len(rows)} queries, {len(videos)} videos, {len(videos - set(paths))} videos missing")


def tune(args):
    """
    Choose the settings on videos of the train split, for the prompt given by --prompt.
    The best score of a search is optimistic, so the same search is also repeated on five
    groups of videos: the settings are chosen on four groups and scored on the last one.
    """
    corpus = Corpus(load_split(args.annotations, "dev"), args.prompt)
    scores = corpus.compute()
    captions = [(d, l, r) for d in (0, 0.25, 0.5, 1) for l in (0, 0.25) for r in (0, 0.25, 0.5)]
    grid = [
        ({"dense": d, "lexical": l, "visual": v, "rerank": r}, gamma, step)
        for d, l, r in captions for v in (0, 1) if d + l + r + v > 0
        for gamma in (0.5, 0.75, 1.0, 1.25, 1.5) for step in (0.5, 1.0, 2.0)
    ]
    values = np.stack([overlaps(corpus.rows, predict(corpus, scores, *g)) for g in grid])

    order = {v: i for i, v in enumerate(random.Random(SEED).sample(corpus.videos, len(corpus.videos)))}
    fold = np.array([order[r[0]] % 5 for r in corpus.rows])
    groups = {
        "Everything": [True] * len(grid),
        "Images only": [g[0]["visual"] > 0 and sum(g[0].values()) == g[0]["visual"] for g in grid],
        "Captions only": [g[0]["visual"] == 0 for g in grid],
    }
    report, held_out = {}, {}
    for name, allowed in groups.items():
        allowed = np.flatnonzero(allowed)
        best = allowed[values[allowed].mean(1).argmax()]
        held_out[name] = np.zeros(len(corpus.rows))
        for k in range(5):
            chosen = allowed[values[allowed][:, fold != k].mean(1).argmax()]
            held_out[name][fold == k] = values[chosen][fold == k]
        weights, gamma, step = grid[best]
        report[name] = {
            "weights": weights, "gamma": gamma, "step": step,
            "dev": summary(values[best]), "cross_validation": summary(held_out[name], corpus.rows),
        }
        numbers = "  ".join(f"{k} {v:5.2f}" for k, v in list(report[name]["cross_validation"].items())[:4])
        print(f"{name:14s} {numbers}   {weights} gamma={gamma} step={step}")
    for other in ("Images only", "Captions only"):
        low, middle, high = interval(held_out["Everything"] - held_out[other], corpus.rows)
        print(f"Everything - {other}: {middle:+.2f} mIoU [{low:+.2f}, {high:+.2f}]")

    result = {"prompt": args.prompt, **report["Everything"], "report": report,
              "dev_queries": len(corpus.rows), "dev_videos": len(corpus.videos)}
    (OUT / f"settings_{args.prompt}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.save(OUT / f"dev_iou_{args.prompt}.npy", np.stack([held_out[n] for n in groups]))


def interval(difference, rows, rounds=2000):
    """95% interval and median of a mean difference in points, resampling the videos"""
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r[0]].append(i)
    groups = [np.array(g) for g in groups.values()]
    rng = np.random.default_rng(SEED)
    means = [
        100 * difference[np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])].mean()
        for _ in range(rounds)
    ]
    return np.percentile(means, [2.5, 50, 97.5])


def train_prior(rows, duration):
    """Span most often right in the train split, as fractions of the video. It ignores the query"""
    spans = np.array([(s / duration[v], min(e / duration[v], 1.0)) for v, s, e, _ in rows if v in duration])
    grid = [(a, b) for a in np.arange(0, 1, 0.05) for b in np.arange(a + 0.05, 1.0001, 0.05)]
    def score(span):
        overlap = np.clip(np.minimum(spans[:, 1], span[1]) - np.maximum(spans[:, 0], span[0]), 0, None)
        union = np.maximum(spans[:, 1], span[1]) - np.minimum(spans[:, 0], span[0])
        return (overlap / union).mean()
    return max(grid, key=score)


def evaluate(args):
    settings = json.loads((OUT / f"settings_{args.prompt}.json").read_text(encoding="utf-8"))
    weights, gamma, step = settings["weights"], settings["gamma"], settings["step"]
    corpus = Corpus(load_split(args.annotations, "test"), args.prompt)
    scores = corpus.compute()
    rows, duration = corpus.rows, corpus.duration

    dev_rows = load_split(args.annotations, "dev")
    dev_duration = {
        v: json.loads(caption_path(v, args.prompt).read_text(encoding="utf-8"))["duration"]
        for v in {r[0] for r in dev_rows}
    }
    a, b = train_prior(dev_rows, dev_duration)

    runs = {
        "Full system": predict(corpus, scores, weights, gamma, step),
        "Best single cell (no start and end prediction)": predict(corpus, scores, weights, None, CAPTION_STEP),
        "Whole video": [(0.0, duration[r[0]]) for r in rows],
        "Usual position in the train split (query ignored)": [
            (a * duration[r[0]], b * duration[r[0]]) for r in rows
        ],
    }
    active = [s for s in SIGNALS if weights[s] > 0]
    for s in SIGNALS:
        runs[f"Only {s}"] = predict(corpus, scores, {s: 1}, gamma, step)
    if len(active) > 1:
        for s in active:
            runs[f"Without {s}"] = predict(corpus, scores, {**weights, s: 0}, gamma, step)

    results = {"settings": settings, "queries": len(rows), "videos": len(corpus.videos), "runs": {}}
    for name, answers in runs.items():
        results["runs"][name] = r = summary(overlaps(rows, answers), rows)
        print(f"{name:52s}" + "  ".join(f"{k} {r[k]:5.2f}" for k in list(r)[:4]))
    (OUT / "results_test.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    full = runs["Full system"]
    (OUT / "predictions_test.json").write_text(json.dumps([
        {"video": v, "query": q, "truth": [s, e], "answer": list(p)} for (v, s, e, q), p in zip(rows, full)
    ], indent=1), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["check", "index", "tune", "evaluate"])
    parser.add_argument("--videos", type=Path)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--prompt", choices=list(PROMPTS), default="short")
    parser.add_argument("--llava", default=str(MODELS / "LLaVA_NEXT_7B"))
    parser.add_argument("--four-bit", action="store_true", help="Less GPU memory (needs bitsandbytes)")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Only the first videos, to try the program")
    args = parser.parse_args()
    if args.command in ("check", "index") and args.videos is None:
        parser.error(f"{args.command} needs --videos")
    {"check": check, "index": index, "tune": tune, "evaluate": evaluate}[args.command](args)


if __name__ == "__main__":
    main()
