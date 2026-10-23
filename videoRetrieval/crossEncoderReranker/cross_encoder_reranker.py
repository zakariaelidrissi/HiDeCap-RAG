import torch
import numpy as np
from typing import List
from collections import defaultdict
from dataStructures.data_structures import SearchResult, Models
from models.load_model import LoadModel

# ============================================================================
# SECTION 5: RE-RANKING & FUSION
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
        
        print(f"[OK] Cross-Encoder loaded on {self.device}")
    
    def rerank(
        self,
        query_text: str,
        results: List[SearchResult],
        top_k: int = 20
    ) -> List[SearchResult]:
        """
        Re-rank results using the cross-encoder
        
        Args:
            query_text: Query text
            results: Results to re-rank
            top_k: Number of results to re-rank
        
        Returns:
            Re-ranked results
        """
        print(f"\n[Cross-Encoder Re-ranking] Re-ranking {min(top_k, len(results))} results...")

        # Only use top-k for re-ranking
        candidates = results[:top_k]
        
        # Prepare the pairs (query, caption + transcript)
        pairs = []
        for result in candidates:
            parts = []
            if result.captions:
                parts.append(" ".join(result.captions))
            if result.transcripts:
                parts.append(" ".join(result.transcripts))
            pairs.append([query_text, " ".join(parts)])
        
        # Predict scores
        scores = self.model.predict(
            pairs,
            batch_size=16,
            show_progress_bar=False
        )
        
        # Update results
        for result, score in zip(candidates, scores):
            normalized_score = 1 / (1 + np.exp(-score))  # Sigmoid
            result.overall_score = float(normalized_score)
        
        # Sort by new score
        candidates.sort(key=lambda x: x.overall_score, reverse=True)
        
        print("[OK] Re-ranking completed")
        return candidates + results[top_k:]


class TemporalCoherenceChecker:
    """
    Verify and improve the temporal coherence of the results
    """
    
    @staticmethod
    def check_temporal_overlap(results: List[SearchResult]) -> List[SearchResult]:
        """
        Detect and resolve temporal overlaps
        
        Args:
            results: Results to be checked
        
        Returns:
            Results without excessive overlaps
        """

        # Group by video
        by_video = defaultdict(list)
        for r in results:
            by_video[r.video_id].append(r)
        
        cleaned_results = []
        
        for video_id, video_results in by_video.items():
            # Sort by time
            video_results.sort(key=lambda x: x.t_start)
            
            # Remove temporal duplicates
            filtered = [video_results[0]]
            for result in video_results[1:]:
                last = filtered[-1]
                
                # If overlap > 50%, keep the best score
                overlap = max(0, min(last.t_end, result.t_end) - max(last.t_start, result.t_start))
                duration = min(last.duration, result.duration)

                if duration <= 0 or overlap / duration < 0.5:
                    filtered.append(result)
                elif result.overall_score > last.overall_score:
                    filtered[-1] = result
            
            cleaned_results.extend(filtered)
        
        return cleaned_results
    
    @staticmethod
    def promote_continuous_segments(results: List[SearchResult]) -> List[SearchResult]:
        """
        Promote temporally continuous segments
        
        Args:
            results: Results to analyze
        
        Returns:
            Results boosted for temporal continuity
        """

        # Group by video
        by_video = defaultdict(list)
        for r in results:
            by_video[r.video_id].append(r)
        
        for video_id, video_results in by_video.items():
            video_results.sort(key=lambda x: x.t_start)
            
            for i in range(len(video_results) - 1):
                current = video_results[i]
                next_result = video_results[i + 1]
                
                gap = next_result.t_start - current.t_end
                if 0 <= gap < 5:
                    boost = 0.05
                    current.overall_score += boost
                    next_result.overall_score += boost
        
        return results


class ResultFusion:
    """
    Fuse the different scores to obtain the final ranking
    """
    
    @staticmethod
    def fuse_multimodal_and_reranking(
        results: List[SearchResult],
        multimodal_weight: float = 0.6,
        reranking_weight: float = 0.4
    ) -> List[SearchResult]:
        """
        Fuse multimodal and re-ranking scores
        
        Args:
            results: Results with multimodal and re-ranking scores
            multimodal_weight: Weight of the multimodal score
            reranking_weight: Weight of the re-ranking score
        
        Returns:
            Results with the final fused score
        """

        for result in results:
            reranking_score = result.overall_score
            
            multimodal_score = (
                result.visual_score * 0.5 +
                result.text_score   * 0.5
            ) if (result.visual_score + result.text_score) > 0 else reranking_score
            
            result.overall_score = (
                multimodal_weight * multimodal_score +
                reranking_weight * reranking_score
            )
            
            result.confidence = result.overall_score
        
        return results