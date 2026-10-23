import torch
from PIL import Image
import numpy as np
from typing import List
from dataStructures.data_structures import Models
from models.load_model import LoadModel

# ============================================================================
# SECTION 2: DIRECT EMBEDDINGS
# ============================================================================

class DirectEmbeddingEncoder:
    """
    Encode visual, audio, and text elements directly without using captions
    """
    
    def __init__(
        self,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.device = device
        print("Loading direct encoders...")
        
        lm = LoadModel()

        # Visual Encoder (CLIP)
        self.visual_processor, self.visual_model = lm.loadModel(model_name=Models.CLIP_MODEL, model_path=Models.CLIP_MODEL_PATH)        
        self.visual_dim = self.visual_model.config.projection_dim
        
        # Audio Encoder (Whisper)
        self.audio_processor, self.audio_model = lm.loadModel(model_name=Models.WHISPER_MODEL, model_path=Models.WHISPER_MODEL_PATH)
        self.audio_dim = self.audio_model.config.d_model
        
        print(f"[OK] Direct Encoders")
        print(f"  - Visual dim: {self.visual_dim}")
        print(f"  - Audio dim: {self.audio_dim}")
    
    def encode_visual(self, frames: List[np.ndarray]) -> torch.Tensor:
        """
        Encode the visual frames with CLIP
        
        Args:
            frames: List of frames (numpy RGB arrays)
        
        Returns:
            Medium visual embedding
        """        
        
        embeddings = []
        
        for frame in frames:
            image = Image.fromarray(frame)
            inputs = self.visual_processor(
                images=image,
                return_tensors="pt"
            ).to(self.device)
            
            with torch.no_grad():
                vision_outputs = self.visual_model.vision_model(**inputs)
                image_features = vision_outputs.pooler_output

                image_features = self.visual_model.visual_projection(image_features)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                embeddings.append(image_features)

        if not embeddings:
            return None

        # Max-pooling across frames: preserves the strongest signal from any frame,
        # which is better than mean-pooling for action/gesture retrieval.
        stacked = torch.stack(embeddings).squeeze(1)  # [n_frames, dim]
        max_embedding = stacked.max(dim=0).values      # [dim]
        max_embedding = max_embedding / max_embedding.norm(dim=-1, keepdim=True)
        return max_embedding
    
    def encode_audio(self, audio: np.ndarray, sample_rate: int = 16000) -> torch.Tensor:
        """
        Encode the audio with Whisper
        
        Args:
            audio: Array numpy audio
            sample_rate: Sampling rate
        
        Returns:
            Audio embedding
        """
        inputs = self.audio_processor(
            audio,
            sampling_rate=sample_rate,
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            encoder_outputs = self.audio_model.model.encoder(
                inputs.input_features
            )
            audio_embedding = encoder_outputs.last_hidden_state.mean(dim=1)
        
        return audio_embedding.squeeze(0)
    
    def transcribe_audio(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        """
        Transcribe the audio into text
        
        Args:
            audio: Array numpy audio
            sample_rate: Sampling rate
        
        Returns:
            Text transcription
        """
        inputs = self.audio_processor(
            audio,
            sampling_rate=sample_rate,
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            generated_ids = self.audio_model.generate(inputs.input_features)
        
        transcription = self.audio_processor.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )[0]
        
        return transcription