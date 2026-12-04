"""
evaluate.py - Complete Evaluation Script for Video RAG System

Usage (from the project root):
    python -m evaluation.evaluate --index <merged index> --dataset ground_truth_dataset.json
    python -m evaluation.evaluate ... --quick               # First 100 queries, to check the setup
    python -m evaluation.evaluate ... --split dev --ablation  # Compare configurations
    python -m evaluation.evaluate ... --split test          # Numbers to report

Choose the configuration on the dev split and report the test split: the two splits
share no video.
"""

import argparse
import hashlib
import json
import time
import numpy as np
import torch
from dataclasses import asdict, replace
from pathlib import Path
from typing import Dict, List
from datetime import datetime
from tqdm import tqdm

from dataStructures.data_structures import SearchConfig
from evaluation.dataset import EvaluationDataset
from evaluation.metrics import Metrics

K_VALUES = [1, 5, 10, 20, 50]
IOU_THRESHOLDS = [0.3, 0.5, 0.7]

FULL = SearchConfig()
ABLATIONS = {
    "SBERT only": replace(FULL, lexical_weight=0, visual_weight=0, context_weight=0, rerank_weight=0),
    "BM25 only": replace(FULL, dense_weight=0, visual_weight=0, context_weight=0, rerank_weight=0),
    "CLIP only": replace(FULL, dense_weight=0, lexical_weight=0, context_weight=0, rerank_weight=0),
    "Full without BM25": replace(FULL, lexical_weight=0),
    "Full without CLIP": replace(FULL, visual_weight=0),
    "Full without context": replace(FULL, context_weight=0),
    "Full without re-ranking": replace(FULL, rerank_weight=0),
    "Full": FULL,
}


def select_split(queries: List[Dict], split: str) -> List[Dict]:
    """Split by video (about 1/4 dev, 3/4 test), identical on every machine"""
    if split == "all":
        return queries

    def is_dev(query):
        video_id = query["relevant_clips"][0]["video_id"]
        return int(hashlib.md5(video_id.encode()).hexdigest(), 16) % 4 == 0

    return [q for q in queries if is_dev(q) == (split == "dev")]


def check_index(index, queries: List[Dict]):
    """Stop if the index is not the one the dataset was built from"""
    clips = {m["segment_id"]: m for m in index.clip_metadata}
    bad = 0
    for query in queries:
        for gt in query["relevant_clips"]:
            meta = clips.get(gt["clip_id"])
            if (meta is None or abs(meta["t_start"] - gt["t_start"]) > 0.01
                    or abs(meta["t_end"] - gt["t_end"]) > 0.01):
                bad += 1
    if bad:
        raise SystemExit(
            f"✗ Wrong index: {bad} ground-truth clips are missing from it or have other timestamps.\n"
            f"  Use the merged index of the 64 videos (metadata/)."
        )


def check_text_encoder(index, query_encoder, samples: int = 20):
    """
    Stop if SBERT does not give the vectors stored in the index. The search would still
    run, with a useless dense signal hidden behind BM25.
    """
    similarities = []
    for i in np.linspace(0, len(index.clip_metadata) - 1, samples, dtype=int):
        caption = index.clip_metadata[i]["captions"][0]
        vector = query_encoder.encode_text(caption).detach().cpu().numpy().reshape(-1)
        similarities.append(vector @ index.clip_index.reconstruct(int(i)) / np.linalg.norm(vector))
    similarity = float(np.median(similarities))
    print(f"SBERT check: similarity with the index = {similarity:.3f} (expected: 1.000)")
    if not similarity > 0.95:
        raise SystemExit(
            "✗ The SBERT model does not match the index.\n"
            "  Run: python models/download_models.py   (it finds and replaces damaged files)"
        )


# ============================================================================
# MAIN EVALUATOR
# ============================================================================

class VideoRAGEvaluator:
    """
    Runs every query once and computes all metrics from the same results
    """
    
    def __init__(self, pipeline, queries: List[Dict]):
        self.pipeline = pipeline
        self.queries = queries
    
    def run_queries(self, config: SearchConfig, warmup_runs: int = 5) -> List[Dict]:
        """
        Search every query and keep what is needed to check the metrics afterwards.
        An error stops the evaluation: skipping a failed query would inflate the scores.
        """
        def search(query):
            return self.pipeline.search(
                query_text=query["query_text"], top_k=max(K_VALUES), config=config, verbose=False
            )

        for query in self.queries[:warmup_runs]:
            search(query)
        
        records = []
        for query in tqdm(self.queries, desc="Running queries"):
            start = time.perf_counter()
            results = search(query)
            latency_ms = (time.perf_counter() - start) * 1000
            
            record = {
                "query_id": query["id"],
                "ground_truth": [c["clip_id"] for c in query["relevant_clips"]],
                "predictions": [r["segment_id"] for r in results],
                "latency_ms": latency_ms,
                "iou": 0.0,
                "temporal_distance": None,
            }
            # Time spans are comparable only inside the same video
            if results:
                top = results[0]
                for gt in query["relevant_clips"]:
                    if gt["video_id"] != top["video_id"]:
                        continue
                    iou = Metrics.temporal_iou(top["t_start"], top["t_end"], gt["t_start"], gt["t_end"])
                    distance = abs((top["t_start"] + top["t_end"]) - (gt["t_start"] + gt["t_end"])) / 2
                    record["iou"] = max(record["iou"], iou)
                    if record["temporal_distance"] is None or distance < record["temporal_distance"]:
                        record["temporal_distance"] = distance
            records.append(record)
        return records
    
    @staticmethod
    def compute_metrics(records: List[Dict]) -> Dict:
        """Compute every metric from the per-query records"""
        retrieval = {}
        
        def add(name, values):
            retrieval[name] = float(np.mean(values))
            retrieval[f"{name}_std"] = float(np.std(values))
        
        pairs = [(r["predictions"], set(r["ground_truth"])) for r in records]
        for k in K_VALUES:
            add(f"recall@{k}", [Metrics.recall_at_k(p, gt, k) for p, gt in pairs])
        add("map", [Metrics.average_precision(p, gt) for p, gt in pairs])
        add("mrr", [Metrics.reciprocal_rank(p, gt) for p, gt in pairs])
        
        ious = np.array([r["iou"] for r in records])
        distances = [r["temporal_distance"] for r in records if r["temporal_distance"] is not None]
        retrieval["correct_video@1"] = len(distances) / len(records)
        temporal = {
            "mean_iou": float(np.mean(ious)),
            "median_iou": float(np.median(ious)),
            # Seconds, over the queries whose first result is in the right video
            "mean_temporal_distance": float(np.mean(distances)) if distances else None,
            "median_temporal_distance": float(np.median(distances)) if distances else None,
        }
        for threshold in IOU_THRESHOLDS:
            temporal[f"recall@iou{threshold}"] = float(np.mean(ious >= threshold))
        
        latencies = np.array([r["latency_ms"] for r in records])
        performance = {
            "mean_latency_ms": float(np.mean(latencies)),
            **{f"p{p}_latency_ms": float(np.percentile(latencies, p)) for p in (50, 90, 95, 99)},
            "std_latency_ms": float(np.std(latencies)),
            "qps": float(1000 / np.mean(latencies)),
        }
        return {"retrieval": retrieval, "temporal": temporal, "performance": performance}


def print_summary(name: str, metrics: Dict):
    r, t = metrics["retrieval"], metrics["temporal"]
    print(
        f"{name:26}" + "".join(f"  R@{k} {r[f'recall@{k}'] * 100:6.2f}" for k in K_VALUES)
        + f"  MRR {r['mrr']:.3f}  mIoU {t['mean_iou']:.3f}"
        + f"  {metrics['performance']['mean_latency_ms']:.0f} ms"
    )


def save_json(path: Path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"✓ Saved: {path}")


# ============================================================================
# MAIN SCRIPT
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Evaluate Video RAG System")
    parser.add_argument('--index', type=str, required=True, help='Path to the merged video index')
    parser.add_argument('--dataset', type=str, required=True, help='Path to evaluation dataset (JSON)')
    parser.add_argument('--output', type=str, default='./eval_results', help='Output directory for results')
    parser.add_argument('--split', choices=['all', 'dev', 'test'], default='all')
    parser.add_argument('--ablation', action='store_true', help='Compare configurations instead of running only the full system')
    parser.add_argument('--quick', action='store_true', help='Only the first 100 queries')
    parser.add_argument('--full', action='store_true', help='All queries (default, kept for older commands)')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    
    # Imported here so that the helpers above can be used without loading the models
    from inference.videoRAG import VideoRAG
    
    queries = select_split(EvaluationDataset(args.dataset).get_queries(), args.split)
    if args.quick:
        queries = queries[:100]
    
    pipeline = VideoRAG(index_path=args.index, device=args.device)
    check_index(pipeline.index, queries)
    check_text_encoder(pipeline.index, pipeline.query_encoder)
    evaluator = VideoRAGEvaluator(pipeline, queries)
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = ("" if args.split == "all" else f"_{args.split}") + ("_quick" if args.quick else "")
    metadata = {
        "timestamp": datetime.now().isoformat(),
        "dataset": args.dataset,
        "index": args.index,
        "split": args.split,
        "num_queries": len(queries),
    }
    
    if args.ablation:
        results = {}
        for name, config in ABLATIONS.items():
            print(f"\n{name}")
            results[name] = evaluator.compute_metrics(evaluator.run_queries(config))
        print(f"\n{len(queries)} queries, split: {args.split}")
        for name, metrics in results.items():
            print_summary(name, metrics)
        save_json(output_dir / f"ablation_results{suffix}.json", {**results, "metadata": metadata})
        return
    
    records = evaluator.run_queries(FULL)
    metrics = evaluator.compute_metrics(records)
    print(f"\n{len(queries)} queries, split: {args.split}")
    print_summary("Full", metrics)
    
    metadata["config"] = asdict(FULL)
    save_json(output_dir / f"evaluation_results{suffix}.json", {**metrics, "metadata": metadata})
    # One entry per query: every reported number can be recomputed from this file
    save_json(output_dir / f"per_query_results{suffix}.json", records)


if __name__ == "__main__":
    main()
