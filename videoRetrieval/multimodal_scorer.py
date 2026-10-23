import torch
import torch.nn.functional as F
from typing import Dict, List, Optional

# ============================================================================
# SECTION 4: MULTIMODAL SCORING
# ============================================================================

class MultimodalScorer:
    """
    Compute separate scores for each modality and fuse them with weighting
    """
    
    def __init__(
        self,
        visual_encoder,
        audio_encoder,
        text_embedder,
        weights: Optional[Dict[str, float]] = None
    ):
        """
        Args:
            visual_encoder: Visual encoder (CLIP)
            audio_encoder: Audio encoder (Whisper)
            text_embedder: Text encoder (SBERT)
            weights: Weighting {visual, audio, text}
        """

        self.visual_encoder = visual_encoder
        self.audio_encoder = audio_encoder
        self.text_embedder = text_embedder
        
        self.weights = weights or {
            "visual": 0.4,
            "audio": 0.3,
            "text": 0.3
        }
    
    def compute_visual_similarity(
        self,
        query_visual_emb: Optional[torch.Tensor],
        result_visual_emb: torch.Tensor
    ) -> float:
        """
        Compute visual similarity
        
        Args:
            query_visual_emb: Visual embedding of the query
            result_visual_emb: Visual embedding of the result
        
        Returns:
            Similarity score [0, 1]
        """

        if query_visual_emb is None:
            return 0.0
        
        similarity = F.cosine_similarity(
            query_visual_emb.unsqueeze(0),
            result_visual_emb.unsqueeze(0),
            dim=1
        ).item()
        
        # Normalize to [0, 1]
        return (similarity + 1) / 2
    
    def compute_audio_similarity(
        self,
        query_audio_emb: Optional[torch.Tensor],
        result_audio_emb: torch.Tensor
    ) -> float:
        """
        Compute audio similarity
        
        Args:
            query_audio_emb: Audio embedding of the query
            result_audio_emb: Audio embedding of the result
        
        Returns:
            Similarity score [0, 1]
        """

        if query_audio_emb is None:
            return 0.0
        
        similarity = F.cosine_similarity(
            query_audio_emb.unsqueeze(0),
            result_audio_emb.unsqueeze(0),
            dim=1
        ).item()
        
        return (similarity + 1) / 2
    
    def compute_text_similarity(
        self,
        query_text_emb: torch.Tensor,
        result_text_emb: torch.Tensor
    ) -> float:
        """
        Compute text similarity
        
        Args:
            query_text_emb: Text embedding of the query
            result_text_emb: Text embedding of the result
        
        Returns:
            Similarity score [0, 1]
        """

        similarity = F.cosine_similarity(
            query_text_emb.unsqueeze(0),
            result_text_emb.unsqueeze(0),
            dim=1
        ).item()
        
        return (similarity + 1) / 2
    
    def compute_multimodal_scores(
        self,
        query_embeddings: Dict[str, torch.Tensor],
        result_embeddings: Dict[str, torch.Tensor]
    ) -> Dict[str, float]:
        """
        Compute all modality scores
        
        Args:
            query_embeddings: Dict containing visual, audio, text embeddings
            result_embeddings: Dict containing visual, audio, text embeddings
        
        Returns:
            Dict with scores for each modality
        """

        scores = {}
        
        if "visual" in query_embeddings and "visual" in result_embeddings:
            scores["visual"] = self.compute_visual_similarity(
                query_embeddings["visual"],
                result_embeddings["visual"]
            )
        else:
            scores["visual"] = 0.0
        
        if "audio" in query_embeddings and "audio" in result_embeddings:
            scores["audio"] = self.compute_audio_similarity(
                query_embeddings["audio"],
                result_embeddings["audio"]
            )
        else:
            scores["audio"] = 0.0
        
        if "text" in query_embeddings and "text" in result_embeddings:
            scores["text"] = self.compute_text_similarity(
                query_embeddings["text"],
                result_embeddings["text"]
            )
        else:
            scores["text"] = 0.0
        
        return scores
    
    def fuse_scores(self, scores: Dict[str, float]) -> float:
        """
        Fuse scores using weighting
        
        Args:
            scores: Dict with modality-specific scores
        
        Returns:
            Fused score
        """
        # Normalize weights for the available modalities
        available_modalities = [m for m in scores.keys() if scores[m] > 0]
        
        if not available_modalities:
            return 0.0
        
        total_weight = sum(self.weights[m] for m in available_modalities)
        
        fused_score = sum(
            self.weights[m] * scores[m]
            for m in available_modalities
        ) / total_weight
        
        return fused_score
    
    def set_adaptive_weights(self, query_modalities: List[str]):
        """
        Adjust weights based on the query modalities
        
        Args:
            query_modalities: List of modalities present in the query
        """
        if "visual" in query_modalities and len(query_modalities) == 1:
            self.weights = {"visual": 0.7, "audio": 0.15, "text": 0.15}
        elif "audio" in query_modalities and len(query_modalities) == 1:
            self.weights = {"visual": 0.2, "audio": 0.6, "text": 0.2}
        elif "text" in query_modalities and len(query_modalities) == 1:
            self.weights = {"visual": 0.3, "audio": 0.2, "text": 0.5}
        else:
            self.weights = {"visual": 0.4, "audio": 0.3, "text": 0.3}