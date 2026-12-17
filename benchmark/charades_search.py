"""
Search a moment in all the Charades-STA videos at once. The video of the query is not given.

The index is the one of benchmark.charades_corpus. Every clip receives the signals of the main
system (SBERT, BM25, CLIP, and the captions of its scene and video), and the CLIP similarity of
its scene and video. A moment is one clip or several clips in a row of the same video. All the
moments of all the videos are ranked together:

    score = in * n^g + d * (in - out) * (n * m / (n + m))^g

with in and out the mean score of the n clips inside and the m clips outside the moment.

    python -m benchmark.charades_search tune     --annotations <folder>     (dev, chooses the settings)
    python -m benchmark.charades_search evaluate --annotations <folder>     (test, reads them)

Recall@K at IoU t is the share of queries with, in the first K moments, at least one moment of
the right video whose IoU with the true moment is t or more.
"""

import argparse
import contextlib
import io
import itertools
import json
from pathlib import Path

import numpy as np

from benchmark.charades_corpus import OUT
from benchmark.charades_sta import MODELS, SEED, interval, load_split

SIGNALS = ("dense", "lexical", "visual", "context", "visual_context")
KS, IOUS = (1, 10, 100), (0.5, 0.7)
METRICS = [(k, t) for t in IOUS for k in KS]
GAMMAS, DELTAS = (0.25, 0.5), (1.0, 2.0, 4.0)
OVERLAPS = (0.5, 0.3, 0.7)     # A moment is dropped if it overlaps more with a better one (1 keeps all)
SYSTEMS = {                    # Each one gets its own settings on dev
    "ours": lambda w: w["dense"] and w["visual"],
    "without images": lambda w: not w["visual"],
    "without captions": lambda w: w["visual"] and not (w["dense"] or w["lexical"] or w["context"]),
    "without video and scene levels":
        lambda w: w["dense"] and w["visual"] and not (w["context"] or w["visual_context"]),
    "only BM25": lambda w: w["lexical"] and not (w["dense"] or w["visual"] or w["context"]),
    "only SBERT": lambda w: w["dense"] and not (w["lexical"] or w["visual"] or w["context"]),
}
GRID = [
    weights for weights in (
        dict(zip(SIGNALS, w)) for w in itertools.product((0, 1), (0, 0.5), (0, 0.5, 1), (0, 0.4, 1), (0, 0.5, 1))
    ) if any(belongs(weights) for belongs in SYSTEMS.values())
    and (weights["dense"] or weights["lexical"] or weights["visual"])
    and (weights["visual"] or not weights["visual_context"])
]


class Search:
    """Signals of every clip for every query, and the list of all the moments"""

    def __init__(self, rows, index):
        self.rows = rows
        clips = index.clip_metadata
        self.names = sorted({m["video_id"] for m in clips})
        of_video = {v: [] for v in self.names}
        for i, m in enumerate(clips):
            of_video[m["video_id"]].append(i)
        order, first, last, video, self.ranges, position = [], [], [], [], {}, 0
        for v, name in enumerate(self.names):
            own = sorted(of_video[name], key=lambda i: clips[i]["t_start"])
            begin = len(first)
            for a in range(len(own)):
                for b in range(a, len(own)):
                    first.append(position + a)
                    last.append(position + b + 1)
            video += [v] * (len(first) - begin)
            self.ranges[name] = (begin, len(first), position, position + len(own))
            position += len(own)
            order += own
        self.order, self.first, self.last = np.array(order), np.array(first), np.array(last)
        self.video = np.array(video)
        self.start = np.array([clips[i]["t_start"] for i in order])[self.first]
        self.end = np.array([clips[i]["t_end"] for i in order])[self.last - 1]
        low = np.array([self.ranges[n][2] for n in self.names])[self.video]
        high = np.array([self.ranges[n][3] for n in self.names])[self.video]
        self.low, self.high = low, high
        self.inside = (self.last - self.first).astype(np.float32)
        self.outside = (high - low - self.inside).astype(np.float32)
        self.signals = None

        # Moments of the right video that are good enough, for every query and IoU
        self.right = []
        for name, start, end, _ in rows:
            a, b = self.ranges[name][:2]
            shared = np.clip(np.minimum(self.end[a:b], end) - np.maximum(self.start[a:b], start), 0, None)
            union = np.maximum(self.end[a:b], end) - np.minimum(self.start[a:b], start)
            overlap = shared / np.maximum(union, 1e-9)
            self.right.append([a + np.where(overlap >= t)[0] for t in IOUS])

    def compute(self, index, text_vectors, image_vectors):
        """Clip signals, standardized for each query over all the clips, as in HierarchicalSearch"""
        from videoRetrieval.lexical_retrieval import BM25Index
        clips = index.clip_metadata
        vectors = {
            level: getattr(index, f"{level}_index").reconstruct_n(0, getattr(index, f"{level}_index").ntotal)
            for level in ("video", "scene", "clip")
        }
        videos = {m["video_id"]: i for i, m in enumerate(index.video_metadata)}
        scenes = {m["segment_id"]: i for i, m in enumerate(index.scene_metadata)}
        of_video = [videos[m["video_id"]] for m in clips]
        of_scene = [scenes[m["segment_id"].rsplit("_clip_", 1)[0]] for m in clips]
        bm25 = BM25Index([" ".join(m["captions"]) for m in clips])
        images = lambda metadata: np.stack([m["visual_embedding"] for m in metadata])
        raw = {
            "dense": text_vectors @ vectors["clip"].T,
            "lexical": np.stack([bm25.score(r[3]) for r in self.rows]),
            "visual": image_vectors @ images(clips).T,
            "context": (text_vectors @ vectors["video"].T)[:, of_video]
            + (text_vectors @ vectors["scene"].T)[:, of_scene],
            "visual_context": (image_vectors @ images(index.video_metadata).T)[:, of_video]
            + (image_vectors @ images(index.scene_metadata).T)[:, of_scene],
        }
        self.signals = {
            k: ((v - v.mean(1, keepdims=True)) / (v.std(1, keepdims=True) + 1e-9))[:, self.order].astype(np.float32)
            for k, v in raw.items()
        }

    def means(self, clip_scores):
        """Mean inside each moment, and difference with the rest of its video"""
        total = np.concatenate(
            [np.zeros((len(clip_scores), 1)), np.cumsum(clip_scores, axis=1, dtype=np.float64)], axis=1
        )
        own = total[:, self.last] - total[:, self.first]
        rest = total[:, self.high] - total[:, self.low] - own
        inside = own / self.inside
        contrast = np.where(self.outside > 0, inside - rest / np.maximum(self.outside, 1), 0)
        return inside.astype(np.float32), contrast.astype(np.float32)

    def score(self, inside, contrast, gamma, delta):
        both = self.inside * self.outside / (self.inside + self.outside)
        return inside * self.inside ** gamma + delta * contrast * both ** gamma

    def ranks(self, scores, queries):
        """Rank of the best right moment among all the moments (infinite if there is none)"""
        result = np.full((len(queries), len(IOUS)), np.inf)
        for i, q in enumerate(queries):
            for j, right in enumerate(self.right[q]):
                if len(right):
                    result[i, j] = 1 + np.count_nonzero(scores[i] > scores[i][right].max())
        return result

    def ranks_without_copies(self, scores, queries, limit):
        """Same rank, in a list where the moments too close to a better one are removed"""
        result = np.full((len(queries), len(IOUS)), np.inf)
        for i, q in enumerate(queries):
            count = min(3000, scores.shape[1])
            best = np.argpartition(-scores[i], count - 1)[:count]
            best = best[np.argsort(-scores[i][best], kind="stable")]
            right = [set(r.tolist()) for r in self.right[q]]
            kept, position = {}, 0
            for s in best.tolist():
                others = kept.setdefault(self.video[s], [])
                start, end = self.start[s], self.end[s]
                if any(
                    min(end, e) - max(start, b) > limit * (max(end, e) - min(start, b)) for b, e in others
                ):
                    continue
                others.append((start, end))
                position += 1
                for j in range(len(IOUS)):
                    if result[i, j] == np.inf and s in right[j]:
                        result[i, j] = position
                if position == max(KS):
                    break
        return result


def hits(ranks):
    """[queries, 6]: is a right moment in the first K?"""
    return np.stack([ranks[:, IOUS.index(t)] <= k for k, t in METRICS], axis=1)


def combine(parts, weights):
    return [sum(weights[k] * parts[k][i] for k in SIGNALS if weights[k]) for i in (0, 1)]


def load(args, split):
    from hierarchicalIndex.hierarchical_vector_index import HierarchicalVectorIndex
    from sentence_transformers import SentenceTransformer
    from benchmark.charades_sta import FrameEncoder
    with contextlib.redirect_stdout(io.StringIO()):
        index = HierarchicalVectorIndex(embedding_dim=768)
        index.load(str(OUT / f"index_{split}"))
    rows = load_split(args.annotations, split)
    search = Search(rows, index)
    queries = [r[3] for r in rows]
    sbert = SentenceTransformer(str(MODELS / "SentenceTransformer_MPNet"))
    text = sbert.encode(queries, batch_size=128, normalize_embeddings=True)
    search.compute(index, text, FrameEncoder().texts(queries))
    possible = [100 * np.mean([len(r[j]) > 0 for r in search.right]) for j in range(len(IOUS))]
    print(f"{split}: {len(rows)} queries, {len(search.names)} videos, {len(search.order)} clips, "
          f"{len(search.first)} moments. Best possible recall: {possible[0]:.1f} (IoU 0.5), {possible[1]:.1f} (0.7)")
    return search


def tune(args):
    """Choose the settings of each system on the dev videos"""
    from tqdm import tqdm
    search = load(args, "dev")
    queries = range(len(search.rows))
    parts = {k: search.means(v) for k, v in search.signals.items()}
    tried = []                                          # [(settings, hits)]

    def attempt(weights, inside, contrast, gamma, delta, limit):
        scores = search.score(inside, contrast, gamma, delta)
        found = hits(search.ranks_without_copies(scores, queries, limit)).astype(np.float32)
        tried.append(({**weights, "gamma": gamma, "delta": delta, "overlap": limit}, found))

    def ranking(belongs):
        return sorted((t for t in tried if belongs(t[0])), key=lambda t: -t[1].mean())

    for weights in tqdm(GRID, desc="Settings"):
        inside, contrast = combine(parts, weights)
        for gamma, delta in itertools.product(GAMMAS, DELTAS):
            attempt(weights, inside, contrast, gamma, delta, OVERLAPS[0])

    chosen = {}
    for name, belongs in SYSTEMS.items():
        for settings, _ in ranking(belongs)[:10]:
            weights = {k: settings[k] for k in SIGNALS}
            for limit in OVERLAPS[1:]:
                attempt(weights, *combine(parts, weights), settings["gamma"], settings["delta"], limit)
        chosen[name], found = ranking(belongs)[0]
        show(name, found, chosen[name])
    (OUT / "search_settings.json").write_text(json.dumps(chosen, indent=1), encoding="utf-8")


def evaluate(args):
    """Score every system once on the test videos, with the settings of dev"""
    from tqdm import tqdm
    chosen = json.loads((OUT / "search_settings.json").read_text(encoding="utf-8"))
    search = load(args, "test")
    total, results = len(search.rows), {}
    everything = {name: np.zeros((total, len(IOUS))) for name in [*chosen, "random order"]}
    full = {name: np.zeros((total, len(IOUS))) for name in everything}
    rng = np.random.default_rng(SEED)
    for begin in tqdm(range(0, total, 32), desc="Queries"):
        queries = range(begin, min(begin + 32, total))
        block = slice(begin, begin + 32)
        parts = {k: search.means(v[block]) for k, v in search.signals.items()}
        for name in everything:
            if name == "random order":
                scores, limit = rng.random((len(queries), len(search.first)), dtype=np.float32), 1.0
            else:
                s = chosen[name]
                scores, limit = search.score(*combine(parts, s), s["gamma"], s["delta"]), s["overlap"]
            full[name][block] = search.ranks(scores, queries)
            everything[name][block] = (
                full[name][block] if limit == 1 else search.ranks_without_copies(scores, queries, limit)
            )
    found = {name: hits(r).astype(np.float32) for name, r in everything.items()}
    for name, values in found.items():
        median = np.median(full[name], axis=0)
        show(name, values, chosen.get(name), median)
        results[name] = {
            "settings": chosen.get(name),
            "recall": {f"R@{k}, IoU={t}": float(100 * values[:, i].mean()) for i, (k, t) in enumerate(METRICS)},
            "recall_95": {f"R@{k}, IoU={t}": interval(values[:, i], search.rows)[[0, 2]].tolist()
                          for i, (k, t) in enumerate(METRICS)},
            "median_rank": dict(zip(map(str, IOUS), median.tolist())),
            "gain_of_ours_95": None if name == "ours" else {
                f"R@{k}, IoU={t}": interval(found["ours"][:, i] - values[:, i], search.rows).tolist()
                for i, (k, t) in enumerate(METRICS)},
        }
    (OUT / "search_results_test.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


def show(name, values, settings, median=None):
    scores = 100 * values.mean(axis=0)
    line = " | ".join(
        f"IoU {t}: " + " ".join(f"R@{k} {scores[METRICS.index((k, t))]:5.2f}" for k in KS) for t in IOUS
    )
    print(f"{name:34s} {line}" + ("" if median is None else f" | median rank {median[0]:.0f} {median[1]:.0f}"))
    print(f"{'':34s} {settings}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["tune", "evaluate"])
    parser.add_argument("--annotations", type=Path, required=True)
    args = parser.parse_args()
    {"tune": tune, "evaluate": evaluate}[args.command](args)


if __name__ == "__main__":
    main()
