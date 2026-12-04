import torch
from typing import List, Optional
from datetime import datetime
import json
from videoRetrieval.hierarchical_search import HierarchicalSearch
from videoRetrieval.crossEncoderReranker.cross_encoder_reranker import CrossEncoderReranker, TemporalCoherenceChecker
from dataStructures.data_structures import QueryContext, SearchConfig, SearchResult


# ============================================================================
# PARTIE 6: COMPLETE SEARCH SYSTEM
# ============================================================================

class VideoRetrievalSystem:
    """
    Complete video search system:
    query encoding, hierarchical hybrid search, cross-encoder re-ranking
    """

    
    def __init__(
        self,
        index,
        query_encoder,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        Args:
            index: HierarchicalVectorIndex
            query_encoder: MultimodalQueryEncoder
            device: Device (cuda/cpu)
        """

        self.device = device
        self.index = index
        self.query_encoder = query_encoder
        self.hierarchical_search = HierarchicalSearch(index)
        self.reranker = CrossEncoderReranker(device=device)
        
        print("✓ VideoRetrievalSystem initialized")
    
    def search(
        self,
        query_text: Optional[str] = None,
        query_image_path: Optional[str] = None,
        query_audio_path: Optional[str] = None,
        top_k: int = 10,
        query_context: Optional[QueryContext] = None,
        enable_reranking: bool = True,
        enable_temporal_coherence: bool = True,
        min_confidence: float = 0.0,
        level: str = "clip",
        config: SearchConfig = SearchConfig()
    ) -> List[SearchResult]:
        """
        Complete search in the video database
        
        Args:
            query_text: Text query
            query_image_path: Path to query image
            query_audio_path: Not supported (the index holds no audio embedding)
            top_k: Number of final results
            query_context: Filtering context
            enable_reranking: Enable re-ranking
            enable_temporal_coherence: Remove near-duplicate segments
            min_confidence: Drop results whose confidence is lower (0 keeps all)
            level: "clip" or "scene"
            config: Weight of each search signal
        
        Returns:
            Ordered list of SearchResult
        """
        if query_audio_path:
            raise ValueError("Audio queries are not supported: the index holds no audio embedding.")

        # Generated or pasted queries often come wrapped in quotes
        query_text = (query_text or "").strip().strip('"').strip() or None
        if not query_text and not query_image_path:
            raise ValueError("A text or image query is required.")

        # ===== STEP 1: ENCODE THE QUERY =====
        text_embedding = self.query_encoder.encode_text(query_text) if query_text else None
        clip_embedding = None
        if query_image_path:
            clip_embedding = self.query_encoder.encode_image(query_image_path)
        elif config.visual_weight > 0:
            clip_embedding = self.query_encoder.encode_text_for_images(query_text)

        # ===== STEP 2: HIERARCHICAL HYBRID SEARCH =====
        candidates = self.hierarchical_search.search(
            config=config,
            query_text=query_text,
            text_embedding=text_embedding,
            clip_embedding=clip_embedding,
            query_context=query_context,
            level=level,
            top_k=max(top_k, config.rerank_top_n)
        )
        for c in candidates:
            c.confidence = max(c.text_score, 0.0)

        # ===== STEP 3: RE-RANKING =====
        if enable_reranking and query_text and config.rerank_weight > 0:
            n = config.rerank_top_n
            candidates = (
                self.reranker.rerank(query_text, candidates[:n], config.rerank_weight)
                + candidates[n:]
            )

        # ===== STEP 4: DUPLICATES AND FINAL SELECTION =====
        if enable_temporal_coherence:
            candidates = TemporalCoherenceChecker.remove_duplicates(candidates)

        results = [r for r in candidates if r.confidence >= min_confidence][:top_k]

        print(f"\nTop-{len(results)} results for: {query_text or query_image_path}")
        for i, r in enumerate(results):
            r.rank = i + 1
            print(f"\n  Rank {r.rank}: {r.segment_id} | Time: [{r.t_start:.1f}s - {r.t_end:.1f}s]")
            print(f"    Score: {r.overall_score:.4f} | Confidence: {r.confidence:.4f} | V={r.visual_score:.3f} T={r.text_score:.3f}")
            if r.captions:
                print(f"    Caption: {r.captions[0][:80]}...")
        
        return results
    
    def export_results(
        self,
        results: List[SearchResult],
        output_path: str,
        format: str = "json"
    ):
        """
        Export results to a file
        
        Args:
            results: Results to export
            output_path: Path to the output file
            format: Format (json, csv)
        """

        if format == "json":
            output_data = {
                "query_time": datetime.now().isoformat(),
                "num_results": len(results),
                "results": [r.to_dict() for r in results]
            }
            
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        elif format == "csv":
            import csv
            with open(output_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "rank", "video_id", "segment_id", "t_start", "t_end",
                    "overall_score", "visual_score", "audio_score", "text_score",
                    "caption"
                ])
                
                for r in results:
                    writer.writerow([
                        r.rank, r.video_id, r.segment_id, r.t_start, r.t_end,
                        r.overall_score, r.visual_score, r.audio_score, r.text_score,
                        r.captions[0] if r.captions else ""
                    ])
        
        print(f"✓ Results exported to: {output_path}")