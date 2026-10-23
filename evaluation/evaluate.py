"""
evaluate.py - Complete Evaluation Script for Video RAG System

Usage:
    python evaluate.py --index ./my_index --dataset eval_data.json
    python evaluate.py --index ./my_index --quick  # Quick evaluation
    python evaluate.py --index ./my_index --full   # Full evaluation
"""

import argparse
import json
import sys
import time
import numpy as np
from pathlib import Path
from typing import Dict, List
from datetime import datetime
from tqdm import tqdm
import matplotlib.pyplot as plt

# Force UTF-8 output on Windows (charmap codec can't handle [OK], [!], etc.)
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

from inference.videoRAG import VideoRAG

from evaluation.dataset import EvaluationDataset
from evaluation.metrics import Metrics


# ============================================================================
# MAIN EVALUATOR
# ============================================================================

class VideoRAGEvaluator:
    """
    Complete evaluator for Video RAG system
    """

    def __init__(
        self,
        pipeline: VideoRAG,
        dataset: EvaluationDataset,
        output_dir: str = "./eval_results"
    ):
        self.pipeline = pipeline
        self.dataset = dataset
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.checkpoint_path = self.output_dir / "checkpoint.json"

        self.results = {
            'retrieval': {},
            'temporal': {},
            'performance': {},
            'metadata': {
                'timestamp': datetime.now().isoformat(),
                'dataset': str(dataset.dataset_path),
                'num_queries': len(dataset.get_queries())
            }
        }

    # -------------------------------------------------------------------------
    # CHECKPOINT HELPERS
    # -------------------------------------------------------------------------

    def _load_checkpoint(self) -> Dict:
        if not self.checkpoint_path.exists():
            return {}
        try:
            with open(self.checkpoint_path, 'r', encoding='utf-8') as f:
                ckpt = json.load(f)
            print(f"[OK] Checkpoint loaded from: {self.checkpoint_path}")
            return ckpt
        except json.JSONDecodeError:
            # File was corrupted mid-write (process killed during save)
            corrupted = self.checkpoint_path.with_suffix('.corrupted.json')
            self.checkpoint_path.rename(corrupted)
            print(f"[!] Checkpoint file was corrupted — starting fresh. Corrupted file saved as: {corrupted.name}")
            return {}

    def _save_checkpoint(self, ckpt: Dict):
        # Write to a temp file first, then atomically replace the real checkpoint
        # to avoid corruption if the process is killed mid-write.
        tmp_path = self.checkpoint_path.with_suffix('.tmp.json')
        with open(tmp_path, 'w', encoding='utf-8') as f:
            json.dump(ckpt, f, indent=2)
        tmp_path.replace(self.checkpoint_path)

    def _mark_section_done(self, section: str, metrics: Dict):
        """Mark a section as done in the checkpoint, keeping only its metrics (not raw data)."""
        ckpt = self._load_checkpoint()
        ckpt[section] = {'done': True, 'metrics': metrics}
        self._save_checkpoint(ckpt)

    def archive_checkpoint(self):
        """Rename checkpoint.json -> checkpoint_v<N>.json. Call after all sections finish."""
        if not self.checkpoint_path.exists():
            return
        version = 1
        while True:
            archive = self.output_dir / f"checkpoint_v{version}.json"
            if not archive.exists():
                break
            version += 1
        self.checkpoint_path.rename(archive)
        print(f"[OK] Checkpoint archived as: {archive.name}")

    # -------------------------------------------------------------------------
    # RETRIEVAL EVALUATION
    # -------------------------------------------------------------------------

    def evaluate_retrieval(
        self,
        k_values: List[int] = [1, 5, 10, 20],
        top_k: int = 20
    ) -> Dict:
        print("\n" + "="*80)
        print("EVALUATING RETRIEVAL PERFORMANCE")
        print("="*80)

        queries = self.dataset.get_queries()

        # Load checkpoint — skip entirely if already marked done
        ckpt = self._load_checkpoint()
        ret_ckpt = ckpt.get('retrieval', {})
        if ret_ckpt.get('done'):
            print("  [Checkpoint] Retrieval already completed — skipping.")
            metrics = ret_ckpt['metrics']
            self.results['retrieval'] = metrics
            return metrics

        done_ids          = set(ret_ckpt.get('completed_query_ids', []))
        all_predictions   = ret_ckpt.get('all_predictions', [])
        all_ground_truths = ret_ckpt.get('all_ground_truths', [])

        if done_ids:
            print(f"  Resuming from checkpoint: {len(done_ids)}/{len(queries)} queries already done.")

        remaining = [q for q in queries if q['id'] not in done_ids]

        for query_data in tqdm(remaining, desc="Running queries",
                               initial=len(done_ids), total=len(queries)):
            query_id   = query_data['id']
            query_text = query_data['query_text']

            try:
                results = self.pipeline.search(
                    query_text=query_text,
                    top_k=top_k,
                    verbose=False
                )

                predictions  = [r['segment_id'] for r in results if '_clip_' in r['segment_id']]
                ground_truth = list(self.dataset.get_ground_truth(query_id))

                all_predictions.append(predictions)
                all_ground_truths.append(ground_truth)
                done_ids.add(query_id)

                # Save checkpoint after every query
                ckpt['retrieval'] = {
                    'completed_query_ids': list(done_ids),
                    'all_predictions':     all_predictions,
                    'all_ground_truths':   all_ground_truths,
                }
                self._save_checkpoint(ckpt)

            except Exception as e:
                print(f"\n[!] Error processing query {query_id}: {e}")
                continue

        # Filter out scene-level predictions (ground truths are always clip IDs)
        all_predictions = [
            [p for p in preds if '_clip_' in p]
            for preds in all_predictions
        ]

        # Calculate metrics
        metrics = {}

        for k in k_values:
            recalls = [
                Metrics.recall_at_k(preds, gt, k)
                for preds, gt in zip(all_predictions, all_ground_truths)
            ]
            metrics[f'recall@{k}']     = float(np.mean(recalls))
            metrics[f'recall@{k}_std'] = float(np.std(recalls))

        aps = [
            Metrics.average_precision(preds, gt)
            for preds, gt in zip(all_predictions, all_ground_truths)
        ]
        metrics['map']     = float(np.mean(aps))
        metrics['map_std'] = float(np.std(aps))

        rrs = [
            Metrics.reciprocal_rank(preds, gt)
            for preds, gt in zip(all_predictions, all_ground_truths)
        ]
        metrics['mrr']     = float(np.mean(rrs))
        metrics['mrr_std'] = float(np.std(rrs))

        self.results['retrieval'] = metrics

        print("\n" + "-"*80)
        print("RETRIEVAL METRICS")
        print("-"*80)
        for k in k_values:
            recall = metrics[f'recall@{k}']
            print(f"  Recall@{k:2d}: {recall:.4f} ({recall*100:.2f}%)")
        print(f"  mAP:        {metrics['map']:.4f}")
        print(f"  MRR:        {metrics['mrr']:.4f}")
        print("-"*80)

        self._mark_section_done('retrieval', metrics)
        return metrics

    # -------------------------------------------------------------------------
    # TEMPORAL LOCALIZATION EVALUATION
    # -------------------------------------------------------------------------

    def evaluate_temporal_localization(
        self,
        iou_thresholds: List[float] = [0.3, 0.5, 0.7]
    ) -> Dict:
        print("\n" + "="*80)
        print("EVALUATING TEMPORAL LOCALIZATION")
        print("="*80)

        queries = self.dataset.get_queries()

        # Load checkpoint — skip entirely if already marked done
        ckpt = self._load_checkpoint()
        tmp_ckpt = ckpt.get('temporal', {})
        if tmp_ckpt.get('done'):
            print("  [Checkpoint] Temporal localization already completed — skipping.")
            metrics = tmp_ckpt['metrics']
            self.results['temporal'] = metrics
            return metrics

        done_ids           = set(tmp_ckpt.get('completed_query_ids', []))
        ious               = tmp_ckpt.get('ious', [])
        temporal_distances = tmp_ckpt.get('temporal_distances', [])

        if done_ids:
            print(f"  Resuming from checkpoint: {len(done_ids)}/{len(queries)} queries already done.")

        remaining = [q for q in queries if q['id'] not in done_ids]

        for query_data in tqdm(remaining, desc="Evaluating localization",
                               initial=len(done_ids), total=len(queries)):
            query_id   = query_data['id']
            query_text = query_data['query_text']

            gt_annotation = self.dataset.get_temporal_annotation(query_id)
            if not gt_annotation:
                done_ids.add(query_id)
                continue

            try:
                results = self.pipeline.search(
                    query_text=query_text,
                    top_k=1,
                    verbose=False
                )

                if not results:
                    done_ids.add(query_id)
                    continue

                pred = results[0]

                iou = Metrics.temporal_iou(
                    pred['t_start'], pred['t_end'],
                    gt_annotation['t_start'], gt_annotation['t_end']
                )
                ious.append(iou)

                pred_center = (pred['t_start'] + pred['t_end']) / 2
                gt_center   = (gt_annotation['t_start'] + gt_annotation['t_end']) / 2
                temporal_distances.append(abs(pred_center - gt_center))

                done_ids.add(query_id)

                # Save checkpoint after every query
                ckpt['temporal'] = {
                    'completed_query_ids': list(done_ids),
                    'ious':                ious,
                    'temporal_distances':  temporal_distances,
                }
                self._save_checkpoint(ckpt)

            except Exception as e:
                print(f"\n[!] Error processing query {query_id}: {e}")
                continue

        # Calculate metrics
        metrics = {
            'mean_iou':                float(np.mean(ious))               if ious else 0.0,
            'median_iou':              float(np.median(ious))             if ious else 0.0,
            'mean_temporal_distance':  float(np.mean(temporal_distances)) if temporal_distances else 0.0,
            'median_temporal_distance':float(np.median(temporal_distances))if temporal_distances else 0.0,
        }

        for threshold in iou_thresholds:
            correct  = sum(1 for iou in ious if iou >= threshold)
            accuracy = correct / len(ious) if ious else 0.0
            metrics[f'accuracy@iou{threshold}'] = float(accuracy)

        self.results['temporal'] = metrics

        print("\n" + "-"*80)
        print("TEMPORAL LOCALIZATION METRICS")
        print("-"*80)
        print(f"  Mean IoU:               {metrics['mean_iou']:.4f}")
        print(f"  Median IoU:             {metrics['median_iou']:.4f}")
        print(f"  Mean Temporal Distance: {metrics['mean_temporal_distance']:.2f}s")
        for threshold in iou_thresholds:
            acc = metrics[f'accuracy@iou{threshold}']
            print(f"  Accuracy@IoU{threshold}:       {acc:.4f} ({acc*100:.2f}%)")
        print("-"*80)

        self._mark_section_done('temporal', metrics)
        return metrics

    # -------------------------------------------------------------------------
    # PERFORMANCE EVALUATION (no checkpoint — fast, stateless)
    # -------------------------------------------------------------------------

    def evaluate_performance(
        self,
        num_runs: int = 100,
        warmup_runs: int = 10
    ) -> Dict:
        print("\n" + "="*80)
        print("EVALUATING PERFORMANCE")
        print("="*80)

        queries = [q['query_text'] for q in self.dataset.get_queries()]

        print("Warming up...")
        for i in range(warmup_runs):
            self.pipeline.search(
                query_text=queries[i % len(queries)],
                top_k=10,
                verbose=False
            )

        print(f"Measuring latency ({num_runs} runs)...")
        latencies = []

        for i in tqdm(range(num_runs)):
            query = queries[i % len(queries)]
            start = time.time()
            self.pipeline.search(query_text=query, top_k=10, verbose=False)
            latencies.append((time.time() - start) * 1000)

        metrics = {
            'mean_latency_ms':   float(np.mean(latencies)),
            'median_latency_ms': float(np.median(latencies)),
            'min_latency_ms':    float(np.min(latencies)),
            'max_latency_ms':    float(np.max(latencies)),
            'p50_latency_ms':    float(np.percentile(latencies, 50)),
            'p90_latency_ms':    float(np.percentile(latencies, 90)),
            'p95_latency_ms':    float(np.percentile(latencies, 95)),
            'p99_latency_ms':    float(np.percentile(latencies, 99)),
            'std_latency_ms':    float(np.std(latencies)),
            'qps':               float(1000 / np.mean(latencies))
        }

        self.results['performance'] = metrics

        print("\n" + "-"*80)
        print("PERFORMANCE METRICS")
        print("-"*80)
        print(f"  Mean Latency:   {metrics['mean_latency_ms']:.2f}ms")
        print(f"  Median Latency: {metrics['median_latency_ms']:.2f}ms")
        print(f"  P95 Latency:    {metrics['p95_latency_ms']:.2f}ms")
        print(f"  P99 Latency:    {metrics['p99_latency_ms']:.2f}ms")
        print(f"  Throughput:     {metrics['qps']:.2f} QPS")
        print("-"*80)

        return metrics

    # -------------------------------------------------------------------------
    # REPORT / SAVE / PLOT
    # -------------------------------------------------------------------------

    def generate_report(self):
        report_path = self.output_dir / "evaluation_report.md"

        report = f"""# Video RAG System - Evaluation Report

## Metadata

- **Date**: {self.results['metadata']['timestamp']}
- **Dataset**: {self.results['metadata']['dataset']}
- **Number of Queries**: {self.results['metadata']['num_queries']}

---

## Retrieval Performance

| Metric | Score | Percentage |
|--------|-------|------------|
"""
        if 'retrieval' in self.results and self.results['retrieval']:
            for k in [1, 5, 10, 20]:
                key = f'recall@{k}'
                if key in self.results['retrieval']:
                    value = self.results['retrieval'][key]
                    report += f"| Recall@{k} | {value:.4f} | {value*100:.2f}% |\n"
            if 'map' in self.results['retrieval']:
                v = self.results['retrieval']['map']
                report += f"| mAP | {v:.4f} | {v*100:.2f}% |\n"
            if 'mrr' in self.results['retrieval']:
                v = self.results['retrieval']['mrr']
                report += f"| MRR | {v:.4f} | {v*100:.2f}% |\n"

        report += "\n---\n\n## Temporal Localization\n\n"
        if 'temporal' in self.results and self.results['temporal']:
            report += "| Metric | Value |\n|--------|-------|\n"
            for key, value in self.results['temporal'].items():
                if 'accuracy' in key:
                    report += f"| {key} | {value:.4f} ({value*100:.2f}%) |\n"
                else:
                    report += f"| {key} | {value:.4f} |\n"

        report += "\n---\n\n## Performance\n\n"
        if 'performance' in self.results and self.results['performance']:
            report += "| Metric | Value |\n|--------|-------|\n"
            for key, value in self.results['performance'].items():
                report += f"| {key} | {value:.2f} |\n"

        report += "\n---\n\n## Conclusions\n\nAdd your analysis and conclusions here.\n"

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)

        print(f"\n[OK] Report saved to: {report_path}")

    def save_results(self):
        results_path = self.output_dir / "evaluation_results.json"
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2)
        print(f"[OK] Results saved to: {results_path}")
        self.archive_checkpoint()

    def plot_results(self):
        try:
            if 'retrieval' in self.results:
                fig, axes = plt.subplots(1, 2, figsize=(12, 5))

                k_values = [1, 5, 10, 20]
                recalls  = [self.results['retrieval'].get(f'recall@{k}', 0) for k in k_values]
                axes[0].plot(k_values, recalls, marker='o', linewidth=2)
                axes[0].set_xlabel('K')
                axes[0].set_ylabel('Recall@K')
                axes[0].set_title('Recall@K Performance')
                axes[0].grid(True, alpha=0.3)

                if 'performance' in self.results:
                    perf = self.results['performance']
                    percentiles = ['p50', 'p90', 'p95', 'p99']
                    values = [perf.get(f'{p}_latency_ms', 0) for p in percentiles]
                    axes[1].bar(percentiles, values)
                    axes[1].set_ylabel('Latency (ms)')
                    axes[1].set_title('Latency Percentiles')
                    axes[1].grid(True, alpha=0.3, axis='y')

                plt.tight_layout()
                plot_path = self.output_dir / "evaluation_plots.png"
                plt.savefig(plot_path, dpi=300, bbox_inches='tight')
                print(f"[OK] Plots saved to: {plot_path}")

        except Exception as e:
            print(f"[!] Could not generate plots: {e}")


# ============================================================================
# MAIN SCRIPT
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Evaluate Video RAG System")

    parser.add_argument('--index',   type=str, required=True, help='Path to video index')
    parser.add_argument('--dataset', type=str, help='Path to evaluation dataset (JSON)')
    parser.add_argument('--quick',   action='store_true', help='Run quick evaluation')
    parser.add_argument('--full',    action='store_true', help='Run full evaluation (all metrics)')
    parser.add_argument('--output',  type=str, default='./eval_results', help='Output directory')
    parser.add_argument('--device',  type=str, default='cuda', choices=['cuda', 'cpu'])

    args = parser.parse_args()

    print("Loading pipeline...")
    pipeline = VideoRAG(index_path=args.index, device=args.device)

    if args.dataset:
        print(f"Loading dataset: {args.dataset}")
        dataset = EvaluationDataset(args.dataset)
    else:
        print("No dataset provided. Creating sample dataset...")
        sample_data = {"queries": [{"id": "q1", "text": "test query", "relevant_clips": []}]}
        dataset_path = Path(args.output) / "sample_dataset.json"
        dataset_path.parent.mkdir(exist_ok=True)
        with open(dataset_path, 'w') as f:
            json.dump(sample_data, f)
        dataset = EvaluationDataset(str(dataset_path))

    evaluator = VideoRAGEvaluator(
        pipeline=pipeline,
        dataset=dataset,
        output_dir=args.output
    )

    if args.quick:
        print("\n>>> Running QUICK evaluation...")
        evaluator.evaluate_retrieval(k_values=[1, 5, 10], top_k=10)
        evaluator.evaluate_performance(num_runs=20)

    elif args.full:
        print("\n>>> Running FULL evaluation...")
        evaluator.evaluate_retrieval(k_values=[1, 5, 10, 20, 50], top_k=50)
        evaluator.evaluate_temporal_localization()
        evaluator.evaluate_performance(num_runs=200)

    else:
        print("\n>>> Running STANDARD evaluation...")
        evaluator.evaluate_retrieval(k_values=[1, 5, 10, 20])
        evaluator.evaluate_performance(num_runs=100)

    evaluator.save_results()
    evaluator.generate_report()
    evaluator.plot_results()

    print("\n" + "="*80)
    print("[DONE] EVALUATION COMPLETE!")
    print("="*80)
    print(f"\nResults saved to: {args.output}")
    print(f"  - evaluation_results.json")
    print(f"  - evaluation_report.md")
    print(f"  - evaluation_plots.png")
    print()


if __name__ == "__main__":
    main()
