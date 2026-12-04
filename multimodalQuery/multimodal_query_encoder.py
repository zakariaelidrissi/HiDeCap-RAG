import torch
import librosa
from typing import Optional
from dataStructures.data_structures import QueryEmbedding, Models
from models.load_model import LoadModel


class MultimodalQueryEncoder:
    """
    Multimodal query encoder
    Supports: text, image, audio
    """

    
    def __init__(
        self,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.device = device
        
        print("Loading templates...")
        
        lm = LoadModel()

        # 1. Text Encoder (SBERT/MPNet)
        self.text_encoder = lm.loadModel(model_name=Models.SENTENCE_TRANSFORMER_MODEL, model_path=Models.SENTENCE_TRANSFORMER_MODEL_PATH)
        self.text_encoder.to(self.device)
        self.embedding_dim = self.text_encoder.get_sentence_embedding_dimension()
        
        # 2. Visual Encoder (CLIP)
        self.clip_processor, self.clip_model = lm.loadModel(model_name=Models.CLIP_MODEL, model_path=Models.CLIP_MODEL_PATH)
        self.visual_dim = self.clip_model.config.projection_dim
        
        # 3. Audio Encoder (Whisper)
        self.whisper_processor, self.whisper_model = lm.loadModel(model_name=Models.WHISPER_MODEL, model_path=Models.WHISPER_MODEL_PATH)            
        self.audio_dim = self.whisper_model.config.d_model
        
        print(f"✓ Models loaded on {device}")
        print(f"  - Text dim: {self.embedding_dim}")
        print(f"  - Visual dim: {self.visual_dim}")
        print(f"  - Audio dim: {self.audio_dim}")
    
    def encode_text(self, text: str) -> torch.Tensor:
        """
        Encode a text query
        
        Args:
            text: Query text
        
        Returns:
            Tensor of shape [text_dim]
        """

        with torch.no_grad():
            embedding = self.text_encoder.encode(
                text,
                convert_to_tensor=True,
                device=self.device
            )
        return embedding
    
    def encode_text_for_images(self, text: str) -> torch.Tensor:
        """
        Encode a text query with CLIP, to compare it with video frames
        
        Args:
            text: Query text
        
        Returns:
            Tensor of shape [visual_dim]
        """
        inputs = self.clip_processor(
            text=[text], return_tensors="pt", truncation=True, max_length=77
        ).to(self.device)
        
        with torch.no_grad():
            pooled = self.clip_model.text_model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"]
            ).pooler_output
            features = self.clip_model.text_projection(pooled)
            features = features / features.norm(dim=-1, keepdim=True)
        
        return features.squeeze(0)
    
    def encode_image(self, image_path: str) -> torch.Tensor:
        """
        Encode a query image
        
        Args:
            image_path: Path to the image
        
        Returns:
            Tensor of shape [visual_dim]
        """


        from PIL import Image
        image = Image.open(image_path).convert("RGB")
        
        # Prétraiter avec CLIP
        inputs = self.clip_processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Encoder
        with torch.no_grad():
            # Explicit projection: get_image_features() changed its return type in transformers 5
            pooled = self.clip_model.vision_model(pixel_values=inputs["pixel_values"]).pooler_output
            image_features = self.clip_model.visual_projection(pooled)
            # Normaliser
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        return image_features.squeeze(0)
    
    def encode_audio(self, audio_path: str, sample_rate: int = 16000) -> torch.Tensor:
        """
        Encode a query audio file
        
        Args:
            audio_path: Path to the audio file
            sample_rate: Sampling rate (Whisper uses 16kHz)
        
        Returns:
            Tensor of shape [audio_dim]
        """


        audio, sr = librosa.load(audio_path, sr=sample_rate)
        
        inputs = self.whisper_processor(
            audio,
            sampling_rate=sample_rate,
            return_tensors="pt"
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Encoder
        with torch.no_grad():
            encoder_outputs = self.whisper_model.encoder(**inputs)
            # Time average to obtain a fixed vector
            audio_embedding = encoder_outputs.last_hidden_state.mean(dim=1)
        
        return audio_embedding.squeeze(0)
    
    def encode_query(
        self,
        text: Optional[str] = None,
        image_path: Optional[str] = None,
        audio_path: Optional[str] = None
    ) -> QueryEmbedding:
        """
        Encode a multimodal query
        
        Args:
            text: Text query (optional)
            image_path: Path to query image (optional)
            audio_path: Path to query audio (optional)
        
        Returns:
            QueryEmbedding containing all available embeddings
        """

        query_emb = QueryEmbedding(modalities=[])
        
        # Encode each modality present
        if text:
            print(f"Encoding text: '{text}'")
            query_emb.text_embedding = self.encode_text(text)
            query_emb.modalities.append("text")
        
        if image_path:
            print(f"Encoding image: {image_path}")
            query_emb.visual_embedding = self.encode_image(image_path)
            query_emb.modalities.append("visual")
        
        if audio_path:
            print(f"Encoding audio: {audio_path}")
            query_emb.audio_embedding = self.encode_audio(audio_path)
            query_emb.modalities.append("audio")
        
        if not query_emb.modalities:
            raise ValueError("At least one modality must be provided!")
        
        print(f"✓ Query encoded with modalities: {query_emb.modalities}")
        return query_emb
    
