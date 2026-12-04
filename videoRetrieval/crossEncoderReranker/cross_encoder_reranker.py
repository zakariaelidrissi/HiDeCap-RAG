import torch
import numpy as np
from typing import List
from dataStructures.data_structures import SearchResult, Models
from models.load_model import LoadModel
from videoRetrieval.hierarchical_search import fuse_scores

# ============================================================================
# SECTION 5: RE-RANKING
# ============================================================================

class CrossEncoderReranker:
    """
    Re-ranking with a Cross-Encoder for maximum precision
    """
    
    def __init__(
        self,
        model_name: str = Models.CROSS_ENCODER_MODEL,
        model_cache_dir = Models.CROSS_ENCODER_MODEL_PATH,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        Args:
            model_name: Pre-trained cross-encoder model
            device: Device (cuda/cpu)
        """
        self.device = device
        print(f"Loading the Cross-Encoder: {model_name}")

        lm = LoadModel()
        
        self.model = lm.loadModel(model_name=model_name, model_path=model_cache_dir)
        
        print(f"✓ Cross-Encoder loaded on {self.device}")
    
    def rerank(
        self,
        query_text: str,
        results: List[SearchResult],
        weight: float = 1.0
    ) -> List[SearchResult]:
        """
        Re-rank candidates by fusing their retrieval score with the cross-encoder score
        
        Args:
            query_text: Query text
            results: Candidates, best first
            weight: Weight of the cross-encoder against the retrieval score
        
        Returns:
            Re-ranked results
        """
        if not results:
            return results

        # Raw logits: a sigmoid would push most scores to 0 or 1
        logits = np.asarray(self.model.predict(
            [[query_text, " ".join(r.captions)] for r in results],
            batch_size=64,
            show_progress_bar=False,
            activation_fn=torch.nn.Identity()
        )).reshape(-1)

        retrieval = np.array([r.overall_score for r in results])
        fused = fuse_scores([retrieval, logits], [1.0, weight])
        
        for result, score, logit in zip(results, fused, logits):
            result.overall_score = float(score)
            result.confidence = float(1 / (1 + np.exp(-logit)))
        
        return sorted(results, key=lambda r: r.overall_score, reverse=True)


class TemporalCoherenceChecker:
    """
    Remove near-duplicate segments from the results
    """
    
    @staticmethod
    def remove_duplicates(
        results: List[SearchResult],
        max_iou: float = 0.7
    ) -> List[SearchResult]:
        """
        Drop a segment when a better-ranked one covers almost the same time span
        
        Args:
            results: Results, best first
            max_iou: Temporal IoU from which two segments are duplicates
        """
        kept: List[SearchResult] = []
        for r in results:
            duplicate = False
            for k in kept:
                if k.video_id != r.video_id:
                    continue
                overlap = min(k.t_end, r.t_end) - max(k.t_start, r.t_start)
                union = max(k.t_end, r.t_end) - min(k.t_start, r.t_start)
                if overlap > 0 and overlap / union >= max_iou:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(r)
        return kept
