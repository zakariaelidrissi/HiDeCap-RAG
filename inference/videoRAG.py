"""
========================================================================
COMPLETE END-TO-END VIDEO RAG PIPELINE
========================================================================

Pipeline Flow:
Query → Database Videos → Hierarchical Decomposition → 
Multimodal Encoding → Text Embedding & Fusion → Hierarchical Indexing → 
Vector Store → Hierarchical Hybrid Search → Re-Ranking → Final Output

Author: Video RAG System
Date: 2026
========================================================================
"""

import torch
from pathlib import Path
from typing import List, Dict, Optional
import json
from datetime import datetime
import sys
from multimodalQuery.multimodal_query_encoder import MultimodalQueryEncoder
from hierarchicalDecomposer.hierarchical_video_decomposer import HierarchicalVideoDecomposer
from multimodalEncoding.multimodal_encoding_pipeline import MultimodalEncodingPipeline
from hierarchicalIndex.hierarchical_vector_index import HierarchicalVectorIndex
from videoRetrieval.video_retrieval_system import VideoRetrievalSystem
from dataStructures.data_structures import QueryContext, SearchConfig

# ============================================================================
# COMPLETE END-TO-END PIPELINE
# ============================================================================

class VideoRAG:
    """
    Complete end-to-end pipeline for Video RAG
    
    Integrates all system components:
    1. Query Encoding
    2. Video Decomposition
    3. Multimodal Encoding
    4. Hierarchical Indexing
    5. Vector Store
    6. Retrieval & Re-ranking
    """
    
    def __init__(
        self,
        index_path: Optional[str] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        build_mode: bool = False
    ):
        """
        Args:
            index_path: Path to the index (None to create a new one)
            device: Device (cuda/cpu)
            build_mode: If True, index build mode
        """

        self.device = device
        self.build_mode = build_mode
        self.index_path = index_path
        
        print("\n" + "="*80)
        print("Initialization of the complete Video RAG pipeline")
        print("="*80)
        
        self._initialize_components()
        
        if not build_mode and index_path:
            self._load_index()
        
        print("\n✓ Pipeline initialized successfully!")
        print("="*80 + "\n")
    
    def _initialize_components(self):
        """Initializes all pipeline components"""        
        
        self.query_encoder = MultimodalQueryEncoder(device=self.device)
        self.index = HierarchicalVectorIndex(embedding_dim=768)
        
        # Only needed to index videos: captioning alone loads a 7B model
        if self.build_mode:
            self.video_decomposer = HierarchicalVideoDecomposer(
                frame_sample_rate=3,
                min_clip_duration=2.0,
                max_clip_duration=4.0,
                motion_threshold=1.5,
                scene_threshold=27.0,
                use_transnetv2=True
            )
            self.encoding_pipeline = MultimodalEncodingPipeline(device=self.device)
        
        self.retrieval_system = VideoRetrievalSystem(
            index=self.index,
            query_encoder=self.query_encoder,
            device=self.device
        )
    
    def _load_index(self):
        """Load an existing index"""
        print(f"\n[Loading] Loading index from: {self.index_path}")
        self.index.load(self.index_path)
        print("✓ Index loaded successfully")
        print(f"  - Videos: {self.index.video_index.ntotal}")
        print(f"  - Scenes: {self.index.scene_index.ntotal}")
        print(f"  - Clips: {self.index.clip_index.ntotal}")
    
    # ========================================================================
    # Section 1: BUILDING THE INDEX (Build Mode)
    # ========================================================================
    
    def build_index_from_videos(
        self,
        video_paths: List[str],
        video_ids: List[str],
        save_path: str
    ):
        """
        Builds the complete index from raw video footage
        
        Pipeline:
        Videos → Decomposition → Encoding → Indexing → Save
        
        Args:
            video_paths: List of paths to the videos
            video_ids: List of matching identifiers
            save_path: Path to save the index
        """
        print("\n" + "="*80)
        print("CONSTRUCTING THE INDEX FROM VIDEOS")
        print("="*80)
        print(f"Number of videos: {len(video_paths)}")
        print(f"Destination: {save_path}")
        print("="*80 + "\n")
        
        total_start_time = datetime.now()
        
        for i, (video_path, video_id) in enumerate(zip(video_paths, video_ids)):
            print(f"\n{'='*80}")
            print(f"VIDEO PROCESSING {i+1}/{len(video_paths)}: {video_id}")
            print(f"{'='*80}")
            
            step_start = datetime.now()
            
            # STEP 1: Hierarchical decomposition
            print(f"\n[STEP 1/{3}] Hierarchical decomposition of the video...")
            hierarchy = self.video_decomposer.decompose_video(
                video_path=video_path,
                video_id=video_id,
                extract_frames=True,
                extract_audio=False
            )
            
            # ÉTAPE 2: Encodage multimodal
            print(f"\n[STEP 2/{3}] Multimodal encoding...")
            embeddings = self.encoding_pipeline.process_video(hierarchy)
            
            # ÉTAPE 3: Ajout à l'index
            print(f"\n[STEP 3/{3}] Addition to the hierarchical index...")
            self.index.add_video_embeddings(embeddings["video"])
            self.index.add_scene_embeddings(embeddings["scenes"])
            self.index.add_clip_embeddings(embeddings["clips"])
            
            step_duration = (datetime.now() - step_start).total_seconds()
            print(f"\n✓ Video {video_id} processed in {step_duration:.1f}s")
            print(f"  - Scenes: {len(embeddings['scenes'])}")
            print(f"  - Clips: {len(embeddings['clips'])}")
        
        # Save the index
        print(f"\n{'='*80}")
        print("Index Saving")
        print(f"{'='*80}")
        self.index.save(save_path)
        
        total_duration = (datetime.now() - total_start_time).total_seconds()
        
        # Final statistics
        stats = self.index.get_stats()
        print(f"\n{'='*80}")
        print("CONSTRUCTION COMPLETED - STATISTICS")
        print(f"{'='*80}")
        print(f"Total time: {total_duration:.1f}s ({total_duration/60:.1f} min)")
        print(f"Indexed videos: {stats['num_videos']}")
        print(f"Indexed scenes: {stats['num_scenes']}")
        print(f"Indexed clips: {stats['num_clips']}")
        print(f"Dimension: {stats['embedding_dim']}")
        print(f"Saved Index: {save_path}")
        print(f"{'='*80}\n")
    
    # ========================================================================
    # Section 2: SEARCH (Query Mode)
    # ========================================================================
    
    def search(
        self,
        query_text: Optional[str] = None,
        query_image_path: Optional[str] = None,
        query_audio_path: Optional[str] = None,
        top_k: int = 10,
        min_duration: Optional[float] = None,
        max_duration: Optional[float] = None,
        video_ids: Optional[List[str]] = None,
        enable_reranking: bool = True,
        enable_temporal_coherence: bool = True,
        min_confidence: float = 0.0,
        level: str = "clip",
        config: SearchConfig = SearchConfig(),
        verbose: bool = True
    ) -> List[Dict]:
        """
        Full search in the video database
        
        Pipeline:
        Query → Encoding → Hierarchical Hybrid Search → Re-Ranking → Output
        
        Args:
            query_text: Text query
            query_image_path: Reference image
            query_audio_path: Reference audio
            top_k: Number of results
            min_duration: Minimum clip duration
            max_duration: Maximum clip length
            video_ids: Limit to certain videos
            enable_reranking: Enable re-ranking
            enable_temporal_coherence: Remove near-duplicate segments
            min_confidence: Drop results whose confidence is lower (0 keeps all)
            level: "clip" or "scene"
            config: Weight of each search signal
            verbose: Show details
        
        Returns:
            List of results (dictionaries)
        """
        if not verbose:
            # Temporarily disable printing
            import os
            original_stdout = sys.stdout
            sys.stdout = open(os.devnull, 'w')
        
        try:            
            
            query_context = QueryContext(
                min_duration=min_duration,
                max_duration=max_duration,
                video_ids=video_ids
            )
            
            # Perform the search
            results = self.retrieval_system.search(
                query_text=query_text,
                query_image_path=query_image_path,
                query_audio_path=query_audio_path,
                top_k=top_k,
                query_context=query_context,
                enable_reranking=enable_reranking,
                enable_temporal_coherence=enable_temporal_coherence,
                min_confidence=min_confidence,
                level=level,
                config=config
            )
            
            # Convert to dictionaries
            results_dict = [r.to_dict() for r in results]
            
            return results_dict
        
        finally:
            if not verbose:
                sys.stdout.close()
                sys.stdout = original_stdout
    
    def batch_search(
        self,
        queries: List[Dict],
        top_k: int = 10,
        output_path: Optional[str] = None
    ) -> List[List[Dict]]:
        """
        Batch search for multiple queries
        
        Args:
            queries: List of query dictionaries
                     [{text: "...", image: "...", audio: "..."}]
            top_k: Number of results per query
            output_path: Path to save results
        
        Returns:
            List of results lists
        """
        print("\n" + "="*80)
        print(f"SEARCH BY LOTS: {len(queries)} queries")
        print("="*80 + "\n")
        
        all_results = []
        
        for i, query in enumerate(queries):
            print(f"\n--- Query {i+1}/{len(queries)} ---")
            print(f"Text: {query.get('text', 'N/A')}")
            
            results = self.search(
                query_text=query.get('text'),
                query_image_path=query.get('image'),
                query_audio_path=query.get('audio'),
                top_k=top_k,
                verbose=False
            )
            
            all_results.append(results)
            print(f"✓ Found {len(results)} results")
        
        # Save if requested
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump({
                    'num_queries': len(queries),
                    'queries': queries,
                    'results': all_results,
                    'timestamp': datetime.now().isoformat()
                }, f, indent=2, ensure_ascii=False)
            print(f"\n✓ Saved results: {output_path}")
        
        print("\n" + "="*80)
        print("BATCH SEARCH CLOSED")
        print("="*80 + "\n")
        
        return all_results
    
    # ========================================================================
    # Section 3: UTILITIES
    # ========================================================================
    
    def get_index_statistics(self) -> Dict:
        """Returns the index statistics"""
        return self.index.get_stats()
    
    def export_results(
        self,
        results: List[Dict],
        output_path: str,
        format: str = "json"
    ):
        """
        Export results
        
        Args:
            results: Results to export
            output_path: File path
            format: json or csv
        """
        if format == "json":
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump({
                    'num_results': len(results),
                    'results': results,
                    'timestamp': datetime.now().isoformat()
                }, f, indent=2, ensure_ascii=False)
        
        elif format == "csv":
            import csv
            with open(output_path, 'w', newline='', encoding='utf-8') as f:
                if results:
                    writer = csv.DictWriter(f, fieldnames=results[0].keys())
                    writer.writeheader()
                    writer.writerows(results)
        
        print(f"✓ Exported results: {output_path}")

# ============================================================================
# INTERACTIVE SCRIPT
# ============================================================================

class InteractivePipeline:
    """Interactive interface for the pipeline"""
    
    def __init__(self):
        self.pipeline = None
    
    def run(self):
        """Launch the interactive interface"""

        print("""
        ╔════════════════════════════════════════════════════════════════════════╗
        ║                                                                        ║
        ║         VIDEO RAG PIPELINE - COMPLETE END-TO-END SYSTEM                ║
        ║                                                                        ║
        ║  Query → Decomposition → Encoding → Indexing → Retrieval → Output      ║
        ║                                                                        ║
        ╚════════════════════════════════════════════════════════════════════════╝
        """)
        
        while True:
            print("\n--- MENU ---")
            print("1. Build a new index")
            print("2. Load an existing index")
            print("3. Search (text)")
            print("4. Search (multimodal)")
            print("5. Batch search")
            print("6. Show statistics")
            print("7. Exit")
            
            choice = input("\nYour choice: ")
            
            if choice == "1":
                self._build_index()
            elif choice == "2":
                self._load_index()
            elif choice == "3":
                self._text_search()
            elif choice == "4":
                self._multimodal_search()
            elif choice == "5":
                self._batch_search()
            elif choice == "6":
                self._show_stats()
            elif choice == "7":
                print("\nGoodbye!")
                break
            else:
                print("\nInvalid choice!")
    
    def _build_index(self):
        """Build an index"""
        print("\n--- Index building ---")
        video_dir = input("Video directory: ")
        save_path = input("Backup path: ")
        
        # Find all videos
        video_files = list(Path(video_dir).glob("*.mp4"))
        video_paths = [str(f) for f in video_files]
        video_ids = [f.stem for f in video_files]
        
        self.pipeline = VideoRAG(build_mode=True)
        self.pipeline.build_index_from_videos(video_paths, video_ids, save_path)
        
        print("\n✓ Index constructed!")
    
    def _load_index(self):
        """Load an index"""
        print("\n--- Loading index ---")
        index_path = input("Index path: ")
        
        self.pipeline = VideoRAG(index_path=index_path)
        print("\n✓ Index loaded!")
    
    def _text_search(self):
        """Text search"""
        if not self.pipeline:
            print("\n⚠ Please load an index first!")
            return
        
        print("\n--- Text search ---")
        query = input("Your query: ")
        top_k = int(input("Number of results (10): ") or "10")
        
        results = self.pipeline.search(query_text=query, top_k=top_k)
        
        print(f"\n✓ {len(results)} results found:")
        for i, r in enumerate(results[:5], 1):
            print(f"\n{i}. {r['segment_id']}")
            print(f"   Score: {r['overall_score']:.4f}")
            print(f"   Time: [{r['t_start']:.1f}s - {r['t_end']:.1f}s]")
    
    def _multimodal_search(self):
        """Multimodal search"""
        if not self.pipeline:
            print("\n⚠ Please load an index first!")
            return
        
        print("\n--- Multimodal search ---")
        query_text = input("Text (optional): ") or None
        query_image = input("Image (optional): ") or None
        top_k = int(input("Number of results (10): ") or "10")
        
        results = self.pipeline.search(
            query_text=query_text,
            query_image_path=query_image,
            top_k=top_k
        )
        
        print(f"\n✓ {len(results)} results found")
    
    def _batch_search(self):
        """Batch search"""
        if not self.pipeline:
            print("\n⚠ Please load an index first!")
            return
        
        print("\n--- Batch search ---")
        queries_file = input("JSON file of requests: ")
        
        with open(queries_file, 'r') as f:
            queries = json.load(f)
        
        results = self.pipeline.batch_search(
            queries=queries,
            output_path="batch_results.json"
        )
        
        print(f"\n✓ {len(results)} requests processed")
    
    def _show_stats(self):
        """Shows statistics"""
        if not self.pipeline:
            print("\n⚠ Please load an index first!")
            return
        
        stats = self.pipeline.get_index_statistics()
        
        print("\n--- Index statistics ---")
        for key, value in stats.items():
            print(f"  {key}: {value}")
