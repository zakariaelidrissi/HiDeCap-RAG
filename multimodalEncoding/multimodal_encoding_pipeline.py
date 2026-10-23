import torch
import numpy as np
from typing import Dict, List
from multimodalEncoding.dense_captioning_model import DenseCaptioningModel
from multimodalEncoding.direct_embedding_encoder import DirectEmbeddingEncoder
from multimodalEncoding.text_embedder import TextEmbedder
from multimodalEncoding.cross_modal_attention_fusion import CrossModalAttentionFusion
from dataStructures.data_structures import MultimodalEmbedding

# ============================================================================
# SECTION 5: PIPELINE COMPLET
# ============================================================================

class MultimodalEncodingPipeline:
    """
    Complete pipeline for encoding videos into multimodal embeddings
    """
    
    def __init__(
        self,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.device = device
        
        print("\n" + "="*60)
        print("Initializing the Multimodal Encoding Pipeline")
        print("="*60)
        
        self.captioning_model = DenseCaptioningModel(device=self.device)
        self.direct_encoder = DirectEmbeddingEncoder(device=self.device)
        self.text_embedder = TextEmbedder(device=self.device)
        
        self.fusion_module = CrossModalAttentionFusion(
            visual_dim=self.direct_encoder.visual_dim,
            audio_dim=self.direct_encoder.audio_dim,
            text_dim=self.text_embedder.embedding_dim,
            hidden_dim=768,
            output_dim=768,
            num_heads=12,
        ).to(self.device)

        self.fusion_module.eval()
        
        print("="*60 + "\n")
    
    def process_video(
        self,
        video_hierarchy: Dict
    ) -> Dict[str, List[MultimodalEmbedding]]:
        """
        Processes a complete video and generates all the embeddings.
        
        Args:
            video_hierarchy: Video hierarchy (from HierarchicalVideoDecomposer)
        
        Returns:
            Dictionary with embeddings by level
        """
        print("\n" + "="*60)
        print("Multimodal video processing")
        print("="*60)
        
        embeddings_dict = {
            "video": [],
            "scenes": [],
            "clips": []
        }
        
        print("\n[1/4] Caption generation...")
        global_caption = self.captioning_model.generate_global_caption(video_hierarchy)
        scene_captions = self.captioning_model.generate_scene_captions(video_hierarchy)
        temporal_captions = self.captioning_model.generate_temporal_captions(video_hierarchy)
        
        print("\n[2/4] Embedding captions...")
        global_caption_emb = self.text_embedder.embed_captions([global_caption])[0]
        scene_caption_embs = self.text_embedder.embed_captions(scene_captions)
        temporal_caption_embs = self.text_embedder.embed_captions(temporal_captions)
        
        print("\n[3/4] Generation of multimodal embeddings...")
        
        # Level 1: Global video
        video_segment = video_hierarchy["video"][0]
        # Collect some clips to represent the video
        sample_clips = video_hierarchy["clips"][::max(1, len(video_hierarchy["clips"])//5)]
        
        all_frames = []
        all_audio = []
        for clip in sample_clips:
            if clip.frames:
                all_frames.extend(clip.frames)
            if clip.audio is not None:
                all_audio.append(clip.audio)
        
        if all_frames:
            video_visual_emb = self.direct_encoder.encode_visual(all_frames[:10])
        else:
            video_visual_emb = None
        
        print(f"Total frames for video encoding: {len(all_frames)}")
        
        if all_audio:
            combined_audio = np.concatenate(all_audio)
            video_audio_emb = self.direct_encoder.encode_audio(combined_audio)
        else:
            video_audio_emb = None
        
        with torch.no_grad():
            video_fused_emb = self.fusion_module(
                visual_emb=video_visual_emb,
                audio_emb=video_audio_emb,
                text_emb=global_caption_emb
            )
        
        video_multimodal = MultimodalEmbedding(
            segment_id=video_segment.segment_id,
            segment_type="video",
            video_id=video_segment.video_id,
            visual_embedding=video_visual_emb,
            audio_embedding=video_audio_emb,
            text_embedding=global_caption_emb,
            caption_embedding=global_caption_emb,
            fused_embedding=video_fused_emb,
            t_start=0.0,
            t_end=video_segment.duration,
            captions=[global_caption]
        )
        embeddings_dict["video"].append(video_multimodal)

        print(f"[OK] Video-level embedding generated with {len(all_frames)} frames and {len(all_audio)} audio segments")
        
        # Level 2: Scenes
        for i, scene in enumerate(video_hierarchy["scenes"]):
            scene_caption_emb = scene_caption_embs[i] if i < len(scene_caption_embs) else None
            
            # Find the clips of this scene
            scene_clips = [c for c in video_hierarchy["clips"] if c.parent_id == scene.segment_id]
            
            scene_frames = []
            scene_audio = []
            for clip in scene_clips:
                if clip.frames:
                    scene_frames.extend(clip.frames)
                if clip.audio is not None:
                    scene_audio.append(clip.audio)
            
            scene_visual_emb = self.direct_encoder.encode_visual(scene_frames) if scene_frames else None

            # print(f"Scene {scene.segment_id}: {len(scene_frames)} frames, {len(scene_audio)} audio segments")

            scene_audio_emb = self.direct_encoder.encode_audio(
                np.concatenate(scene_audio)
            ) if scene_audio else None
            
            with torch.no_grad():
                scene_fused_emb = self.fusion_module(
                    visual_emb=scene_visual_emb,
                    audio_emb=scene_audio_emb,
                    text_emb=scene_caption_emb
                )
            
            scene_multimodal = MultimodalEmbedding(
                segment_id=scene.segment_id,
                segment_type="scene",
                video_id=scene.video_id,
                visual_embedding=scene_visual_emb,
                audio_embedding=scene_audio_emb,
                text_embedding=scene_caption_emb,
                caption_embedding=scene_caption_emb,
                fused_embedding=scene_fused_emb,
                t_start=scene.t_start,
                t_end=scene.t_end,
                captions=[scene_captions[i]] if i < len(scene_captions) else []
            )
            embeddings_dict["scenes"].append(scene_multimodal)

            # print(f"[OK] Scene-level embedding generated with {len(scene_frames)} frames and {len(scene_audio)} audio segments")
        
        # Level 3: Clips
        for i, clip in enumerate(video_hierarchy["clips"]):
            clip_caption_emb = temporal_caption_embs[i] if i < len(temporal_caption_embs) else None
            
            clip_visual_emb = self.direct_encoder.encode_visual(clip.frames) if clip.frames and len(clip.frames) > 0 else None

            # print(f"Clip {clip.segment_id}: {len(clip.frames) if clip.frames else 0} frames, {'audio' if clip.audio is not None else 'no audio'}")

            clip_audio_emb = self.direct_encoder.encode_audio(clip.audio) if clip.audio is not None else None
            
            # Transcription
            transcript = ""
            if clip.audio is not None:
                transcript = self.direct_encoder.transcribe_audio(clip.audio)
            
            with torch.no_grad():
                clip_fused_emb = self.fusion_module(
                    visual_emb=clip_visual_emb,
                    audio_emb=clip_audio_emb,
                    text_emb=clip_caption_emb
                )
            
            clip_multimodal = MultimodalEmbedding(
                segment_id=clip.segment_id,
                segment_type="clip",
                video_id=clip.video_id,
                visual_embedding=clip_visual_emb,
                audio_embedding=clip_audio_emb,
                text_embedding=clip_caption_emb,
                caption_embedding=clip_caption_emb,
                fused_embedding=clip_fused_emb,
                t_start=clip.t_start,
                t_end=clip.t_end,
                captions=[temporal_captions[i]] if i < len(temporal_captions) else []
            )
            embeddings_dict["clips"].append(clip_multimodal)

            # print(f"[OK] Clip-level embedding generated with {len(clip.frames)} frames and {'audio' if clip.audio is not None else 'no audio'}")
        
        print("\n[4/4] [OK] Processing completed!")
        print(f"  - Video embeddings: {len(embeddings_dict['video'])}")
        print(f"  - Scene embeddings: {len(embeddings_dict['scenes'])}")
        print(f"  - Clip embeddings: {len(embeddings_dict['clips'])}")
        print("="*60 + "\n")
        
        return embeddings_dict