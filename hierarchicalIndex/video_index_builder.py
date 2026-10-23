import torch
from typing import Dict, List
from multimodalEncoding.multimodal_encoding_pipeline import MultimodalEncodingPipeline
from hierarchicalIndex.hierarchical_vector_index import HierarchicalVectorIndex

# ============================================================================
# SECTION 7: Complete Index Construction System
# ============================================================================

class VideoIndexBuilder:
    """
    Complete system to build a hierarchical index from raw videos
    """
    
    def __init__(
        self,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.device = device
        
        self.encoding_pipeline = MultimodalEncodingPipeline(device=device)

        self.index = HierarchicalVectorIndex(embedding_dim=768)
        self.index.fusion_module = self.encoding_pipeline.fusion_module

        print("[OK] VideoIndexBuilder Initialized")
    
    def build_index_from_hierarchy(
        self,
        video_hierarchy: Dict,
        video_id: str
    ):
        """
        Build the index from a video hierarchy
        
        Args:
            video_hierarchy: Video decomposition hierarchy
            video_id: Video identifier
        """

        print(f"\n{'='*60}")
        print(f"Index construction for: {video_id}")
        print(f"{'='*60}")
        
        # 1. Process the video to obtain embeddings
        embeddings = self.encoding_pipeline.process_video(video_hierarchy)
        
        # 2. Add to the hierarchical index
        print("\nAdd to the vector index...")
        self.index.add_video_embeddings(embeddings["video"])
        self.index.add_scene_embeddings(embeddings["scenes"])
        self.index.add_clip_embeddings(embeddings["clips"])
        
        print(f"[OK] Index built for {video_id}")
        print(f"  Total videos: {self.index.video_index.ntotal}")
        print(f"  Total scenes: {self.index.scene_index.ntotal}")
        print(f"  Total clips: {self.index.clip_index.ntotal}")
        print(f"{'='*60}\n")
    
    def build_index_from_multiple_videos(
        self,
        video_hierarchies: List[Dict],
        video_ids: List[str]
    ):
        """
        Build the index from multiple videos
        
        Args:
            video_hierarchies: List of video hierarchies
            video_ids: List of corresponding video identifiers
        """

        print(f"\n{'='*60}")
        print(f"Index construction for {len(video_ids)} videos")
        print(f"{'='*60}\n")
        
        for hierarchy, vid_id in zip(video_hierarchies, video_ids):
            self.build_index_from_hierarchy(hierarchy, vid_id)
        
        print("\n" + "="*60)
        print("Final Index:")
        stats = self.index.get_stats()
        print(f"  - Indexed videos: {stats['num_videos']}")
        print(f"  - Indexed scenes: {stats['num_scenes']}")
        print(f"  - Indexed clips: {stats['num_clips']}")
        print(f"  - Dimension: {stats['embedding_dim']}")
        print("="*60 + "\n")
    
    def save_index(self, save_dir: str):
        """Save the index"""
        self.index.save(save_dir)
    
    def load_index(self, load_dir: str):
        """Load an existing index"""
        self.index.load(load_dir)