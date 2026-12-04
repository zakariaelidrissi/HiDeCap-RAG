import torch
import numpy as np
from typing import Dict, List, Optional
from dataStructures.data_structures import QueryContext, SearchConfig, SearchResult
from hierarchicalIndex.hierarchical_vector_index import HierarchicalVectorIndex
from videoRetrieval.lexical_retrieval import BM25Index


# ============================================================================
# SECTION 2: HIERARCHICAL HYBRID SEARCH
# ============================================================================

def fuse_scores(signals: List[np.ndarray], weights: List[float]) -> np.ndarray:
    """
    Weighted average of signals whose scales differ (cosine, BM25, CLIP, logits).
    Each signal is standardized first, so a clear winner keeps its lead, which a
    fusion of ranks would erase. NaN means "unknown" and counts as an average score.
    """
    fused = np.zeros(len(signals[0]), dtype=np.float64)
    for scores, weight in zip(signals, weights):
        standardized = (scores - np.nanmean(scores)) / (np.nanstd(scores) + 1e-9)
        fused += weight * np.nan_to_num(standardized, nan=0.0)
    return fused / sum(weights)


class HierarchicalSearch:
    """
    Scores every segment of a level (clip or scene) with several signals.

    The video and scene levels act as context that raises or lowers a clip. They do
    not discard clips: a vague video caption can no longer hide the right clip.
    """

    def __init__(self, index: HierarchicalVectorIndex):
        self.index = index
        self._levels: Dict[str, Dict] = {}

    def _get_level(self, level: str) -> Dict:
        """Data derived from the metadata of a level, computed once per index"""
        metadata = getattr(self.index, f"{level}_metadata")
        cached = self._levels.get(level)
        if cached is not None and cached["metadata"] is metadata and cached["size"] == len(metadata):
            return cached

        visual = [m.get("visual_embedding") for m in metadata]
        dim = next((len(v) for v in visual if v is not None), 1)
        video_pos = {m["video_id"]: i for i, m in enumerate(self.index.video_metadata)}
        scene_pos = {m["segment_id"]: i for i, m in enumerate(self.index.scene_metadata)}

        data = {
            "metadata": metadata,
            "size": len(metadata),
            "bm25": BM25Index([" ".join(m.get("captions") or []) for m in metadata]),
            "has_visual": np.array([v is not None for v in visual]),
            "visual": np.stack([v if v is not None else np.zeros(dim) for v in visual]).astype(np.float32),
            "video_of": np.array([video_pos[m["video_id"]] for m in metadata]),
            "scene_of": np.array([
                scene_pos[m["segment_id"].rsplit("_clip_", 1)[0]] for m in metadata
            ]),
        }
        self._levels[level] = data
        return data

    def search(
        self,
        config: SearchConfig,
        query_text: Optional[str] = None,
        text_embedding: Optional[torch.Tensor] = None,
        clip_embedding: Optional[torch.Tensor] = None,
        query_context: Optional[QueryContext] = None,
        level: str = "clip",
        top_k: int = 50
    ) -> List[SearchResult]:
        """
        Args:
            config: Weight of each signal
            query_text: Query text (BM25)
            text_embedding: SBERT embedding of the query
            clip_embedding: CLIP embedding of the query text or image
            query_context: Filters on duration and video
            level: "clip" or "scene"
            top_k: Number of candidates to return

        Returns:
            Candidates, best first
        """
        data = self._get_level(level)
        metadata = data["metadata"]
        if not metadata:
            return []

        signals, weights = [], []
        dense = np.zeros(len(metadata), dtype=np.float32)
        visual = np.zeros(len(metadata), dtype=np.float32)

        if text_embedding is not None:
            dense = self.index.score_all(text_embedding, level)
            context = (
                self.index.score_all(text_embedding, "video")[data["video_of"]]
                + self.index.score_all(text_embedding, "scene")[data["scene_of"]]
            )
            signals += [dense, context]
            weights += [config.dense_weight, config.context_weight]

        if query_text:
            signals.append(data["bm25"].score(query_text))
            weights.append(config.lexical_weight)

        if clip_embedding is not None and data["has_visual"].any():
            visual = data["visual"] @ clip_embedding.detach().cpu().numpy().reshape(-1)
            signals.append(np.where(data["has_visual"], visual, np.nan))
            weights.append(config.visual_weight)

        active = [(s, w) for s, w in zip(signals, weights) if w > 0]
        if not active:
            raise ValueError("No active search signal for this query: check SearchConfig.")
        fused = fuse_scores([s for s, _ in active], [w for _, w in active])

        results = []
        for i in np.argsort(-fused, kind="stable"):
            meta = metadata[i]
            if not self._matches(meta, query_context):
                continue
            results.append(SearchResult(
                video_id=meta["video_id"],
                scene_id=meta["segment_id"].rsplit("_clip_", 1)[0],
                clip_id=meta["segment_id"] if level == "clip" else None,
                segment_id=meta["segment_id"],
                segment_type=level,
                t_start=meta["t_start"],
                t_end=meta["t_end"],
                duration=meta["t_end"] - meta["t_start"],
                overall_score=float(fused[i]),
                visual_score=float(visual[i]),
                text_score=float(dense[i]),
                caption_score=float(dense[i]),
                captions=meta.get("captions") or []
            ))
            if len(results) == top_k:
                break
        return results

    @staticmethod
    def _matches(meta: Dict, context: Optional[QueryContext]) -> bool:
        """Check the query filters on the segment itself"""
        if context is None:
            return True
        duration = meta["t_end"] - meta["t_start"]
        return (
            (context.min_duration is None or duration >= context.min_duration)
            and (context.max_duration is None or duration <= context.max_duration)
            and (context.video_ids is None or meta["video_id"] in context.video_ids)
        )
