import torch
import torch.nn as nn
import numpy as np
import faiss
from typing import Dict, List, Tuple
from pathlib import Path
import pickle
from dataStructures.data_structures import MultimodalEmbedding

# ============================================================================
# SECTION 6: Hierarchical Indexing with FAISS
# ============================================================================

class HierarchicalVectorIndex:
    """
    Hierarchical Vector Indexing with FAISS
    """
    
    def __init__(self, embedding_dim: int = 768, use_gpu: bool = False):
        self.embedding_dim = embedding_dim
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_gpu = use_gpu and torch.cuda.is_available()
        
        print(f"Initializing HierarchicalVectorIndex:")
        print(f"  Embedding dim: {embedding_dim}")
        print(f"  Device: {self.device}")
        print(f"  Use GPU for FAISS: {self.use_gpu}")
        '''
        self.query_proj = nn.Linear(768, embedding_dim).to(self.device)

        # Initialiser les poids correctement
        nn.init.xavier_uniform_(self.query_proj.weight)
        nn.init.zeros_(self.query_proj.bias)

        # Mettre en mode eval (pas d'entraînement)
        self.query_proj.eval()
        '''
        self.fusion_module = None

        # Create 3 FAISS indexes (one per level)
        if self.use_gpu:
            # Configuration GPU FAISS
            res = faiss.StandardGpuResources()
            
            # Créer index CPU puis le transférer sur GPU
            video_cpu = faiss.IndexFlatIP(embedding_dim)
            scene_cpu = faiss.IndexFlatIP(embedding_dim)
            clip_cpu = faiss.IndexFlatIP(embedding_dim)
            
            self.video_index = faiss.index_cpu_to_gpu(res, 0, video_cpu)
            self.scene_index = faiss.index_cpu_to_gpu(res, 0, scene_cpu)
            self.clip_index = faiss.index_cpu_to_gpu(res, 0, clip_cpu)
        else:
            # Index CPU (Inner Product = cosine après normalisation)
            self.video_index = faiss.IndexFlatIP(embedding_dim)
            self.scene_index = faiss.IndexFlatIP(embedding_dim)
            self.clip_index = faiss.IndexFlatIP(embedding_dim)
        
        # Store the metadata
        self.video_metadata = []
        self.scene_metadata = []
        self.clip_metadata = []
        
        print(f"✓ Hierarchical index created (dim={embedding_dim})")
    
    def _normalize_and_verify(self, vec: np.ndarray, name: str = "vector") -> np.ndarray:
        """
        Normalise un vecteur et vérifie qu'il est valide
        """
        if np.isnan(vec).any():
            raise ValueError(f"{name} contains NaN values!")
        if np.isinf(vec).any():
            raise ValueError(f"{name} contains Inf values!")
        
        norm = np.linalg.norm(vec)
        
        if norm < 1e-10:
            print(f"Warning: {name} has near-zero norm ({norm:.2e})")
            vec = np.random.randn(len(vec)).astype(np.float32)
            norm = np.linalg.norm(vec)
        
        # Normaliser
        vec = vec / norm
        
        final_norm = np.linalg.norm(vec)
        if abs(final_norm - 1.0) > 1e-4:
            print(f"Warning: {name} normalization failed (norm={final_norm:.6f})")
        
        return vec.astype(np.float32)
    
    def add_video_embeddings(self, embeddings: List[MultimodalEmbedding]):
        """Add video-level embeddings avec vérifications"""
        print(f"Adding {len(embeddings)} video embeddings...")
        
        for i, emb in enumerate(embeddings):
            try:
                # Récupérer l'embedding
                # vec = emb.fused_embedding.cpu().numpy()
                vec = emb.text_embedding.cpu().numpy()
                
                # Normaliser et vérifier
                vec = self._normalize_and_verify(vec, f"video_{i}")
                
                # Ajouter à l'index
                self.video_index.add(vec.reshape(1, -1))
                
                # Stocker les métadonnées
                self.video_metadata.append({
                    "segment_id": emb.segment_id,
                    "video_id": emb.video_id,
                    "t_start": emb.t_start,
                    "t_end": emb.t_end,
                    "captions": [c.text for c in emb.captions] if emb.captions else [],
                    "visual_embedding": emb.visual_embedding.cpu().numpy() if emb.visual_embedding is not None else None
                })
                
            except Exception as e:
                print(f"Error adding video embedding {i}: {type(e).__name__}: {e}")
                continue
        
        print(f"✓ Added {self.video_index.ntotal} video embeddings")
    
    def add_scene_embeddings(self, embeddings: List[MultimodalEmbedding]):
        """Add scene-level embeddings avec vérifications"""
        print(f"Adding {len(embeddings)} scene embeddings...")
        
        for i, emb in enumerate(embeddings):
            try:
                # vec = emb.fused_embedding.cpu().numpy()
                vec = emb.text_embedding.cpu().numpy()
                vec = self._normalize_and_verify(vec, f"scene_{i}")
                
                self.scene_index.add(vec.reshape(1, -1))
                self.scene_metadata.append({
                    "segment_id": emb.segment_id,
                    "video_id": emb.video_id,
                    "t_start": emb.t_start,
                    "t_end": emb.t_end,
                    "captions": [c.text for c in emb.captions] if emb.captions else [],
                    "visual_embedding": emb.visual_embedding.cpu().numpy() if emb.visual_embedding is not None else None
                })
            except Exception as e:
                print(f"Error adding scene embedding {i}: {type(e).__name__}: {e}")
                continue
        
        print(f"✓ Added {self.scene_index.ntotal} scene embeddings")
    
    def add_clip_embeddings(self, embeddings: List[MultimodalEmbedding]):
        """Add clip-level embeddings avec vérifications"""
        print(f"Adding {len(embeddings)} clip embeddings...")
        
        for i, emb in enumerate(embeddings):
            try:
                # vec = emb.fused_embedding.cpu().numpy()
                vec = emb.text_embedding.cpu().numpy()
                vec = self._normalize_and_verify(vec, f"clip_{i}")
                
                self.clip_index.add(vec.reshape(1, -1))
                self.clip_metadata.append({
                    "segment_id": emb.segment_id,
                    "video_id": emb.video_id,
                    "t_start": emb.t_start,
                    "t_end": emb.t_end,
                    "captions": [c.text for c in emb.captions] if emb.captions else [],
                    "visual_embedding": emb.visual_embedding.cpu().numpy() if emb.visual_embedding is not None else None
                })
            except Exception as e:
                print(f"Error adding clip embedding {i}: {type(e).__name__}: {e}")
                continue
        
        print(f"✓ Added {self.clip_index.ntotal} clip embeddings")
    
    def search(
        self,
        query_embedding: torch.Tensor,
        level: str = "clip",
        top_k: int = 10,
        verbose: bool = False
    ) -> List[Tuple[float, Dict]]:
        """
        Search in the index
        
        Args:
            query_embedding: Query embedding (768D ou 512D)
            level: "video", "scene", or "clip"
            top_k: Number of results
            verbose: Print debug info
        
        Returns:
            List of (score, metadata)
        """
        
        if verbose:
            print(f"\nSearching at {level} level (top_k={top_k})")
            print(f"  Query embedding shape: {query_embedding.shape}")
        
        query_embedding = query_embedding.to(self.device)
        
        with torch.no_grad():
            query_dim = query_embedding.shape[-1] if len(query_embedding.shape) > 0 else query_embedding.numel()
            
            if verbose:
                print(f"  Query dimension: {query_dim}")
            '''
            if query_dim == 768:
                if verbose:
                    print(f"  Projecting 768D -> {self.embedding_dim}D")
                query_embedding = self.query_proj(query_embedding)
            elif query_dim != self.embedding_dim:
                raise ValueError(
                    f"Query embedding dimension mismatch: "
                    f"expected {self.embedding_dim} or 768, got {query_dim}"
                )
            '''
            if query_dim != self.embedding_dim:
                if query_dim == 768 and self.fusion_module is not None:
                    if verbose:
                        print(f"  Projecting 768D -> {self.embedding_dim}D via fusion module")
                    query_embedding = self.fusion_module(text_emb=query_embedding)
                else:
                    raise ValueError(
                        f"Query embedding dimension mismatch: "
                        f"expected {self.embedding_dim}, got {query_dim}"
                    )

        query_vec = query_embedding.cpu().numpy()
        query_vec = self._normalize_and_verify(query_vec, "query")
        query_vec = query_vec.reshape(1, -1)
        
        if verbose:
            print(f"  Query norm after normalization: {np.linalg.norm(query_vec):.6f}")
        
        if level == "video":
            index = self.video_index
            metadata = self.video_metadata
        elif level == "scene":
            index = self.scene_index
            metadata = self.scene_metadata
        else:
            index = self.clip_index
            metadata = self.clip_metadata
        
        if verbose:
            print(f"  Index size: {index.ntotal} entries")
        
        if index.ntotal == 0:
            print(f"Warning: {level} index is empty!")
            return []
        
        try:
            scores, indices = index.search(query_vec, min(top_k, index.ntotal))
        except Exception as e:
            print(f"Search error: {e}")
            return []
        
        if verbose:
            print(f"  Score range: [{scores[0].min():.4f}, {scores[0].max():.4f}]")
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0 and idx < len(metadata): 
                results.append((float(score), metadata[idx]))
            else:
                if verbose:
                    print(f"Warning: Invalid index {idx}")
        
        if verbose:
            print(f"  Returning {len(results)} results")
        
        return results
    
    def score_all(self, query_embedding: torch.Tensor, level: str = "clip") -> np.ndarray:
        """
        Cosine similarity between the query and every entry of a level.
        Scores are aligned with the metadata list of that level.
        """
        index = getattr(self, f"{level}_index")
        query_vec = self._normalize_and_verify(
            query_embedding.detach().cpu().numpy().reshape(-1), "query"
        ).reshape(1, -1)

        scores, indices = index.search(query_vec, index.ntotal)
        aligned = np.empty(index.ntotal, dtype=np.float32)
        aligned[indices[0]] = scores[0]
        return aligned
    
    def save(self, save_dir: str):
        """
        Save the index and metadata
        """
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        print(f"Saving index to {save_dir}...")
        
        # ====================================================================
        # Sauvegarder les FAISS indexes
        # ====================================================================
        
        if self.use_gpu:
            video_cpu = faiss.index_gpu_to_cpu(self.video_index)
            scene_cpu = faiss.index_gpu_to_cpu(self.scene_index)
            clip_cpu = faiss.index_gpu_to_cpu(self.clip_index)
            
            faiss.write_index(video_cpu, str(save_path / "video_index.faiss"))
            faiss.write_index(scene_cpu, str(save_path / "scene_index.faiss"))
            faiss.write_index(clip_cpu, str(save_path / "clip_index.faiss"))
        else:
            faiss.write_index(self.video_index, str(save_path / "video_index.faiss"))
            faiss.write_index(self.scene_index, str(save_path / "scene_index.faiss"))
            faiss.write_index(self.clip_index, str(save_path / "clip_index.faiss"))
        
        with open(save_path / "video_metadata.pkl", "wb") as f:
            pickle.dump(self.video_metadata, f)
        with open(save_path / "scene_metadata.pkl", "wb") as f:
            pickle.dump(self.scene_metadata, f)
        with open(save_path / "clip_metadata.pkl", "wb") as f:
            pickle.dump(self.clip_metadata, f)
        
        torch.save({
            'embedding_dim': self.embedding_dim,
            'device': str(self.device)
        }, save_path / "query_projection.pt")
        
        stats = self.get_stats()
        with open(save_path / "index_stats.json", "w") as f:
            import json
            json.dump(stats, f, indent=2)
        
        print(f"✓ Index saved:")
        print(f"  - Videos: {stats['num_videos']}")
        print(f"  - Scenes: {stats['num_scenes']}")
        print(f"  - Clips: {stats['num_clips']}")
        print(f"  - Dimension: {stats['embedding_dim']}")
    
    def load(self, load_dir: str):
        """
        Load the index and metadata
        """
        load_path = Path(load_dir)
        
        if not load_path.exists():
            raise FileNotFoundError(f"Index directory not found: {load_dir}")
        
        print(f"Loading index from {load_dir}...")
        
        video_cpu = faiss.read_index(str(load_path / "video_index.faiss"))
        scene_cpu = faiss.read_index(str(load_path / "scene_index.faiss"))
        clip_cpu = faiss.read_index(str(load_path / "clip_index.faiss"))
        
        if self.use_gpu:
            res = faiss.StandardGpuResources()
            self.video_index = faiss.index_cpu_to_gpu(res, 0, video_cpu)
            self.scene_index = faiss.index_cpu_to_gpu(res, 0, scene_cpu)
            self.clip_index = faiss.index_cpu_to_gpu(res, 0, clip_cpu)
        else:
            self.video_index = video_cpu
            self.scene_index = scene_cpu
            self.clip_index = clip_cpu
        
        with open(load_path / "video_metadata.pkl", "rb") as f:
            self.video_metadata = pickle.load(f)
        with open(load_path / "scene_metadata.pkl", "rb") as f:
            self.scene_metadata = pickle.load(f)
        with open(load_path / "clip_metadata.pkl", "rb") as f:
            self.clip_metadata = pickle.load(f)
        
        proj_path = load_path / "query_projection.pt"
        if proj_path.exists():
            print("✓ Index projection config loaded")
        
        stats = self.get_stats()
        print(f"✓ Index loaded:")
        print(f"  - Videos: {stats['num_videos']}")
        print(f"  - Scenes: {stats['num_scenes']}")
        print(f"  - Clips: {stats['num_clips']}")
        print(f"  - Dimension: {stats['embedding_dim']}")
    
    def get_stats(self) -> Dict:
        """Return the index statistics"""
        return {
            "num_videos": self.video_index.ntotal,
            "num_scenes": self.scene_index.ntotal,
            "num_clips": self.clip_index.ntotal,
            "embedding_dim": self.embedding_dim
        }
    
    def diagnose(self):
        """
        Diagnostic de l'index pour déboguer
        """
        print("\n" + "="*80)
        print("INDEX DIAGNOSTIC")
        print("="*80)
        
        stats = self.get_stats()
        print(f"\nStatistics:")
        for key, value in stats.items():
            print(f"  {key}: {value}")
        
        if self.clip_metadata:
            print(f"\nSample clip metadata:")
            for i, meta in enumerate(self.clip_metadata[:3]):
                print(f"  Clip {i+1}:")
                print(f"    ID: {meta['segment_id']}")
                print(f"    Video: {meta['video_id']}")
                print(f"    Time: [{meta['t_start']:.1f}s - {meta['t_end']:.1f}s]")
                if meta['captions']:
                    print(f"    Caption: {meta['captions'][0][:60]}...")
        
        print(f"\nTest search with random query:")
        test_query = torch.randn(768).to(self.device)
        results = self.search(test_query, level="clip", top_k=5, verbose=True)
        
        print("\n" + "="*80)

        return results