import torch
from typing import List, Optional
from collections import defaultdict
from dataStructures.data_structures import QueryContext, SearchResult
from videoRetrieval.coarse_retrieval import CoarseRetrieval
from hierarchicalIndex.hierarchical_vector_index import HierarchicalVectorIndex
from multimodalEncoding.text_embedder import TextEmbedder


# ============================================================================
# SECTION 2: HIERARCHICAL SEARCH (Coarse-to-Fine)
# ============================================================================

class HierarchicalSearch:
    """
    Hierarchical search coarse-to-fine
    Video -> Scene -> Clip
    """
    
    def __init__(self, index:HierarchicalVectorIndex, text_embedder:TextEmbedder):
        self.index = index
        self.text_embedder = text_embedder
    
    def search_scenes_in_videos(
        self,
        query_embedding: torch.Tensor,
        video_results: List[SearchResult],
        top_k_per_video: int = 5
    ) -> List[SearchResult]:
        """
        Scene-level search in candidate videos
        
        Args:
            query_embedding: Request embedding
            video_results: Candidate videos for coarse retrieval
            top_k_per_video: Number of scenes per video
        
        Returns:
            List of SearchResults at the scene level
        """
        print(f"\n[Hierarchical Search - Scene Level] Searching within scenes...")
        
        video_ids = [r.video_id for r in video_results]
        
        all_scene_results = self.index.search(
            query_embedding,
            level="scene",
            top_k=len(video_ids) * top_k_per_video * 2
        )
        
        filtered_scenes = []
        for score, metadata in all_scene_results:
            if metadata["video_id"] in video_ids:
                result = SearchResult(
                    video_id=metadata["video_id"],
                    scene_id=metadata["segment_id"],
                    segment_id=metadata["segment_id"],
                    segment_type="scene",
                    t_start=metadata["t_start"],
                    t_end=metadata["t_end"],
                    duration=metadata["t_end"] - metadata["t_start"],
                    overall_score=score,
                    caption_score=score,
                    captions=metadata.get("captions", [])
                )
                filtered_scenes.append(result)
        
        scenes_by_video = defaultdict(list)
        for scene in filtered_scenes:
            scenes_by_video[scene.video_id].append(scene)
        
        final_scenes = []
        for video_id, scenes in scenes_by_video.items():
            final_scenes.extend(sorted(scenes, key=lambda x: x.overall_score, reverse=True)[:top_k_per_video])
        
        print(f"[OK] Found {len(final_scenes)} candidate scenes")
        return final_scenes
    
    def search_clips_in_scenes(
        self,
        query_embedding: torch.Tensor,
        scene_results: List[SearchResult],
        top_k_per_scene: int = 3
    ) -> List[SearchResult]:
        """
        Search at the clip level within candidate scenes
        
        Args:
            query_embedding: Query embedding
            scene_results: Candidate scenes
            top_k_per_scene: Number of clips per scene
        
        Returns:
            List of SearchResult at the clip level
        """
        print(f"\n[Hierarchical Search - Clip Level] Searching within clips...")

        
        scene_ids = [r.scene_id for r in scene_results]
        
        all_clip_results = self.index.search(
            query_embedding,
            level="clip",
            top_k=len(scene_ids) * top_k_per_scene * 2
        )
        
        filtered_clips = []
        for score, metadata in all_clip_results:
            parts = metadata["segment_id"].rsplit("_clip_", 1)
            if len(parts) != 2:
                continue
            parent_scene = parts[0]

            if parent_scene in scene_ids:
                result = SearchResult(
                    video_id=metadata["video_id"],
                    scene_id=parent_scene,
                    clip_id=metadata["segment_id"],
                    segment_id=metadata["segment_id"],
                    segment_type="clip",
                    t_start=metadata["t_start"],
                    t_end=metadata["t_end"],
                    duration=metadata["t_end"] - metadata["t_start"],
                    overall_score=score,
                    caption_score=score,
                    captions=metadata.get("captions", [])
                )
                filtered_clips.append(result)
        
        clips_by_scene = defaultdict(list)
        for clip in filtered_clips:
            clips_by_scene[clip.scene_id].append(clip)
        
        final_clips = []
        for scene_id, clips in clips_by_scene.items():
            final_clips.extend(sorted(clips, key=lambda x: x.overall_score, reverse=True)[:top_k_per_scene])
        
        print(f"[OK] Found {len(final_clips)} candidate clips")
        return final_clips
    
    def coarse_to_fine_search(
        self,
        query_embedding: torch.Tensor,
        top_k_videos: int = 100,
        top_k_scenes: int = 5,
        top_k_clips: int = 3,
        query_context: Optional[QueryContext] = None,
        include_scenes: bool = True
    ) -> List[SearchResult]:
        """
        Complete hierarchical search
        
        Args:
            query_embedding: Query embedding
            top_k_videos: Number of videos to retrieve
            top_k_scenes: Number of scenes per video
            top_k_clips: Number of clips per scene
            query_context: Filtering context
        
        Returns:
            Final list of candidate clips
        """
        print("\n" + "="*60)
        print("HIERARCHICAL SEARCH (Coarse-to-Fine)")
        print("="*60)

        
        # Level 1: Videos
        coarse_retriever = CoarseRetrieval(self.index, self.text_embedder)
        video_results = coarse_retriever.retrieve_top_videos(
            query_embedding,
            top_k=top_k_videos,
            query_context=query_context
        )
        
        # Level 2: Scenes
        scene_results = self.search_scenes_in_videos(
            query_embedding,
            video_results,
            top_k_per_video=top_k_scenes
        )
        
        # Level 3: Clips
        clip_results = self.search_clips_in_scenes(
            query_embedding,
            scene_results,
            top_k_per_scene=top_k_clips
        )
        
        print("\n" + "="*60)
        print("Hierarchical Pipeline Summary:")
        print(f"  Videos: {top_k_videos} -> Scenes: {len(scene_results)} -> Clips: {len(clip_results)}")
        if include_scenes:
            print(f"  Returning scenes + clips as candidates ({len(scene_results) + len(clip_results)} total)")
        print("="*60)

        if include_scenes:
            return scene_results + clip_results
        return clip_results