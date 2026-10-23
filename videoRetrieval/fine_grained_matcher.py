import torch.nn.functional as F
import numpy as np
from typing import List, Optional
from dataStructures.data_structures import SearchResult
from multimodalEncoding.text_embedder import TextEmbedder

# ============================================================================
# SECTION 3: FINE-GRAINED MATCHING
# ============================================================================

class FineGrainedMatcher:
    """
    Close correlation with temporal and contextual analysis
    """
    
    def __init__(self, text_embedder:TextEmbedder):
        self.text_embedder = text_embedder
    
    def compute_caption_similarity(
        self,
        query_text: str,
        result: SearchResult
    ) -> float:
        """
        Calculate the semantic similarity with the captions
        
        Args:
            query_text: Request text
            result: Result to be evaluated
        
        Returns:
            Similarity score [0, 1]
        """
        if not result.captions:
            return 0.0
        
        # Encode the request and captions
        query_emb = self.text_embedder.model.encode(
            query_text,
            convert_to_tensor=True
        )
        
        caption_texts = result.captions
        caption_embs = self.text_embedder.model.encode(
            caption_texts,
            convert_to_tensor=True
        )
        
        # Calculate the cosine similarity
        similarities = F.cosine_similarity(
            query_emb.unsqueeze(0),
            caption_embs,
            dim=1
        )
        
        # Choose the best similarity
        max_sim = similarities.max().item()
        return max_sim
    
    def compute_temporal_score(
        self,
        result: SearchResult,
        preferred_duration: Optional[float] = None
    ) -> float:
        """
        Score based on time duration
        
        Args:
            result: Result to be evaluated
            preferred_duration: Preferred duration (None = no preference)
        
        Returns:
           Temporal score [0, 1]
        """
        if preferred_duration is None:
            return 1.0
        
        duration = result.duration
        
        ratio = min(duration, preferred_duration) / max(duration, preferred_duration)
        return ratio
    
    def compute_contextual_score(
        self,
        result: SearchResult,
        all_results: List[SearchResult]
    ) -> float:
        """
        Contextual score based on neighboring results
        
        Args:
            result: Result to be evaluated
            all_results: All results
        
        Returns:
            Contextual score [0, 1]
        """
        # Find the clips that are temporally adjacent.
        neighbors = []
        for other in all_results:
            if other.video_id == result.video_id and other.segment_id != result.segment_id:
                # Check if they are close in time (< 10 seconds)
                if abs(other.t_start - result.t_end) < 10 or abs(result.t_start - other.t_end) < 10:
                    neighbors.append(other)
        
        if not neighbors:
            return 0.5
        
        neighbor_scores = [n.overall_score for n in neighbors]
        context_score = np.mean(neighbor_scores)
        
        return context_score
    
    def refine_results(
        self,
        query_text: str,
        results: List[SearchResult],
        preferred_duration: Optional[float] = None
    ) -> List[SearchResult]:
        """
        Refine the results with detailed analysis
        
        Args:
            query_text: Request text
            results: Results to refine
            preferred_duration: Preferred duration
        
        Returns:
            Results with refined scores
        """
        print(f"\n[Fine-Grained Matching] Performing detailed analysis of {len(results)} results...")
        
        for result in results:
            caption_sim = self.compute_caption_similarity(query_text, result)
            result.caption_score = caption_sim
            
            temporal_score = self.compute_temporal_score(result, preferred_duration)
            
            contextual_score = self.compute_contextual_score(result, results)
            
            result.overall_score = (
                0.5 * result.overall_score +
                0.3 * caption_sim +         
                0.1 * temporal_score +      
                0.1 * contextual_score      
            )
        
        print("[OK] Refined scores calculated")
        return results