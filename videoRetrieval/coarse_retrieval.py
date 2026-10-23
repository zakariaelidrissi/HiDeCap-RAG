import torch
from typing import Dict, List, Optional, Tuple
from dataStructures.data_structures import QueryContext, SearchResult
from hierarchicalIndex.hierarchical_vector_index import HierarchicalVectorIndex
from multimodalEncoding.text_embedder import TextEmbedder


# ============================================================================
# SECTION 1: COARSE RETRIEVAL
# ============================================================================

class CoarseRetrieval:
    """
    Initial coarse search
    - Search over global captions
    - Metadata filtering
    - Fast ANN search
    """

    
    def __init__(self, index:HierarchicalVectorIndex, text_embedder:TextEmbedder):
        """
        Args:
            index: HierarchicalVectorIndex
            text_embedder: TextEmbedder
        """
        self.index = index
        self.text_embedder = text_embedder
    
    def metadata_filter(
        self,
        results: List[Tuple[float, Dict]],
        query_context: Optional[QueryContext] = None
    ) -> List[Tuple[float, Dict]]:
        """
        Filter results based on metadata
        
        Args:
            results: List of (score, metadata)
            query_context: Filtering context
        
        Returns:
            Filtered results
        """

        if query_context is None:
            return results
        
        filtered = []
        for score, metadata in results:
            if query_context.min_duration is not None:
                duration = metadata.get("t_end", 0) - metadata.get("t_start", 0)
                if duration < query_context.min_duration:
                    continue
            
            if query_context.max_duration is not None:
                duration = metadata.get("t_end", 0) - metadata.get("t_start", 0)
                if duration > query_context.max_duration:
                    continue
            
            if query_context.video_ids is not None:
                if metadata.get("video_id") not in query_context.video_ids:
                    continue
            
            filtered.append((score, metadata))
        
        return filtered
    
    def retrieve_top_videos(
        self,
        query_embedding: torch.Tensor,
        top_k: int = 100,
        query_context: Optional[QueryContext] = None
    ) -> List[SearchResult]:
        """
        Retrieve the top-K most similar videos
        
        Args:
            query_embedding: Query embedding
            top_k: Number of videos to retrieve
            query_context: Filtering context
        
        Returns:
            List of SearchResult
        """
        print(f"\n[Coarse Retrieval] Retrieving Top-{top_k} videos...")

        
        results = self.index.search(
            query_embedding,
            level="video",
            top_k=top_k * 2
        )
        
        results = self.metadata_filter(results, query_context)
        
        results = results[:top_k]
        
        search_results = []
        for score, metadata in results:
            result = SearchResult(
                video_id=metadata["video_id"],
                segment_id=metadata["segment_id"],
                segment_type="video",
                t_start=metadata["t_start"],
                t_end=metadata["t_end"],
                duration=metadata["t_end"] - metadata["t_start"],
                overall_score=score,
                caption_score=score,
                captions=metadata.get("captions", [])
            )
            search_results.append(result)
        
        print(f"[OK] Found {len(search_results)} candidate videos")

        return search_results