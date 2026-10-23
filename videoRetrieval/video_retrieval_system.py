import torch
import torch.nn.functional as F
from typing import List, Optional
from datetime import datetime
import json
from videoRetrieval.hierarchical_search import HierarchicalSearch
from videoRetrieval.fine_grained_matcher import FineGrainedMatcher
from videoRetrieval.multimodal_scorer import MultimodalScorer
from videoRetrieval.crossEncoderReranker.cross_encoder_reranker import CrossEncoderReranker, TemporalCoherenceChecker, ResultFusion
from dataStructures.data_structures import QueryContext, SearchResult


# ============================================================================
# PARTIE 6: COMPLETE SEARCH SYSTEM
# ============================================================================

class VideoRetrievalSystem:
    """
    Complete video search system
    Integrates all components: coarse retrieval, hierarchical search,
    fine-grained matching, multimodal scoring, and re-ranking
    """

    
    def __init__(
        self,
        index,
        text_embedder,
        visual_encoder,
        audio_encoder,
        query_encoder,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        Args:
            index: HierarchicalVectorIndex
            text_embedder: TextEmbedder
            visual_encoder: DirectEmbeddingEncoder (visual)
            audio_encoder: DirectEmbeddingEncoder (audio)
            query_encoder: MultimodalQueryEncoder
            device: Device (cuda/cpu)
        """

        self.device = device
        
        self.index = index
        self.text_embedder = text_embedder
        self.visual_encoder = visual_encoder
        self.audio_encoder = audio_encoder
        self.query_encoder = query_encoder
        
        self.hierarchical_search = HierarchicalSearch(index, text_embedder)
        self.fine_matcher = FineGrainedMatcher(text_embedder)
        self.multimodal_scorer = MultimodalScorer(
            visual_encoder, audio_encoder, text_embedder
        )
        self.reranker = CrossEncoderReranker(device=device)
        
        print("[OK] VideoRetrievalSystem initialized")
    
    def search(
        self,
        query_text: Optional[str] = None,
        query_image_path: Optional[str] = None,
        query_audio_path: Optional[str] = None,
        top_k: int = 10,
        query_context: Optional[QueryContext] = None,
        enable_reranking: bool = True,
        enable_temporal_coherence: bool = True,
        min_score_threshold: float = 0.35
    ) -> List[SearchResult]:
        """
        Complete search in the video database
        
        Args:
            query_text: Text query
            query_image_path: Path to query image
            query_audio_path: Path to query audio
            top_k: Number of final results
            query_context: Filtering context
            enable_reranking: Enable re-ranking
            enable_temporal_coherence: Enable temporal coherence check
        
        Returns:
            Ordered list of SearchResult
        """
        print("\n" + "="*70)
        print("VIDEO RETRIEVAL SYSTEM - COMPLETE SEARCH")
        print("="*70)

        # ===== STEP 1: ENCODE THE QUERY =====
        print("\n[1/7] Encoding the query...")
        query_embedding_obj = self.query_encoder.encode_query(
            text=query_text,
            image_path=query_image_path,
            audio_path=query_audio_path
        )
        
        # Use text embedding for initial search
        query_embedding = query_embedding_obj.text_embedding
        if query_embedding is None:
            # If no text, use visual or audio.
            query_embedding = query_embedding_obj.visual_embedding or query_embedding_obj.audio_embedding
        
        # ===== STEP 2: HIERARCHICAL SEARCH (Coarse-to-Fine) =====
        print("\n[2/7] Hierarchical search (Coarse-to-Fine)...")
        candidates = self.hierarchical_search.coarse_to_fine_search(
            query_embedding,
            top_k_videos=50,
            top_k_scenes=15,
            top_k_clips=10,
            query_context=query_context,
            include_scenes=True
        )
        
        print(f"\n-> {len(candidates)} candidate clips after hierarchical search")

        # ===== STEP 3: FINE-GRAINED MATCHING =====
        print("\n[3/7] Fine-Grained Matching...")
        if query_text:
            candidates = self.fine_matcher.refine_results(
                query_text,
                candidates,
                preferred_duration=None
            )
        
        # ===== STEP 4: CLIP VISUAL SCORING =====
        print("\n[4/7] CLIP Visual Scoring...")

        if query_text:
            # Encode the query text with CLIP's text encoder
            clip_inputs = self.query_encoder.clip_processor(
                text=[query_text],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77
            ).to(self.device)

            with torch.no_grad():
                text_outputs = self.query_encoder.clip_model.text_model(
                    input_ids=clip_inputs['input_ids'],
                    attention_mask=clip_inputs['attention_mask']
                )
                clip_text_emb = self.query_encoder.clip_model.text_projection(
                    text_outputs.pooler_output
                )
                clip_text_emb = clip_text_emb / clip_text_emb.norm(dim=-1, keepdim=True)
            clip_text_emb = clip_text_emb.squeeze(0)

            # Build a fast lookup: segment_id -> metadata
            clip_meta_lookup = {m['segment_id']: m for m in self.index.clip_metadata}

            for candidate in candidates:
                meta = clip_meta_lookup.get(candidate.segment_id)
                if meta and meta.get('visual_embedding') is not None:
                    vis_emb = torch.tensor(
                        meta['visual_embedding'], dtype=torch.float32
                    ).to(self.device)
                    clip_score = F.cosine_similarity(
                        clip_text_emb.unsqueeze(0), vis_emb.unsqueeze(0)
                    ).item()
                    clip_score = (clip_score + 1) / 2  # normalize to [0, 1]
                    candidate.visual_score = clip_score
                    # 50% SBERT text retrieval score + 50% CLIP visual score
                    candidate.overall_score = (
                        0.5 * candidate.overall_score + 0.5 * clip_score
                    )
                else:
                    candidate.visual_score = 0.0
                candidate.text_score = candidate.overall_score
                candidate.audio_score = 0.0
        
        # ===== STEP 5: RE-RANKING =====
        if enable_reranking and query_text:
            print("\n[5/7] Cross-Encoder Re-ranking...")
            candidates = self.reranker.rerank(
                query_text,
                candidates,
                top_k=min(100, len(candidates))
            )
        else:
            print("\n[5/7] Re-ranking disabled, moving to the next step...")

        # ===== STEP 6: SCORE FUSION =====
        print("\n[6/7] Fusing scores...")
        candidates = ResultFusion.fuse_multimodal_and_reranking(
            candidates,
            multimodal_weight=0.5,
            reranking_weight=0.5
        )
        
        # ===== STEP 7: TEMPORAL COHERENCE CHECK =====
        if enable_temporal_coherence:
            print("\n[7/7] Checking temporal coherence...")
            candidates = TemporalCoherenceChecker.check_temporal_overlap(candidates)
            candidates = TemporalCoherenceChecker.promote_continuous_segments(candidates)
        else:
            print("\n[7/7] Temporal coherence disabled...")

        # ===== FINAL RANKING =====
        print("\n" + "="*70)
        print("FINAL RANKING")
        print("="*70)

        candidates.sort(key=lambda x: x.overall_score, reverse=True)

        # Filter out results below the relevance threshold
        above_threshold = [r for r in candidates if r.overall_score >= min_score_threshold]
        final_results = (above_threshold if above_threshold else candidates)[:top_k]

        for i, result in enumerate(final_results):
            result.rank = i + 1
        
        if not above_threshold:
            print(f"\n[!] No results above threshold ({min_score_threshold}). Returning best available.")
        print(f"\nTop-{len(final_results)} results:")
        for result in final_results:
            print(f"\n  Rank {result.rank}: {result.segment_id} [{result.segment_type.upper()}]")
            print(f"    Score: {result.overall_score:.4f} | Confidence: {result.confidence:.4f}")
            print(f"    Video: {result.video_id} | Time: [{result.t_start:.1f}s - {result.t_end:.1f}s] ({result.duration:.1f}s)")
            print(f"    Scores: V={result.visual_score:.3f} A={result.audio_score:.3f} T={result.text_score:.3f}")
            if result.captions:
                print(f"    Caption: {result.captions[0][:80]}...")
        
        print("\n" + "="*70)
        print("SEARCH COMPLETED")
        print("="*70 + "\n")
        
        return final_results
    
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
        
        print(f"[OK] Results exported to: {output_path}")