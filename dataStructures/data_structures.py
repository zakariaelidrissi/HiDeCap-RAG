import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime

# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class Caption:
    """Structure for storing captions"""
    text: str
    level: str  # "global", "scene", "clip"
    segment_id: str
    t_start: Optional[float] = None
    t_end: Optional[float] = None
    confidence: Optional[float] = None


@dataclass
class MultimodalEmbedding:
    """Structure for multimodal embeddings"""
    segment_id: str
    segment_type: str  # "video", "scene", "clip"
    
    # Embeddings directs
    visual_embedding: Optional[torch.Tensor] = None
    audio_embedding: Optional[torch.Tensor] = None
    text_embedding: Optional[torch.Tensor] = None
    
    # Caption embeddings
    caption_embedding: Optional[torch.Tensor] = None
    
    # Merged embedding
    fused_embedding: Optional[torch.Tensor] = None
    
    # Metadata
    video_id: str = ""
    t_start: float = 0.0
    t_end: float = 0.0
    captions: List[Caption] = field(default_factory=list)


@dataclass
class IndexEntry:
    """Entry in the vector index"""
    idx: int
    segment_id: str
    video_id: str
    segment_type: str
    t_start: float
    t_end: float
    embedding: np.ndarray
    metadata: Dict = field(default_factory=dict)

@dataclass
class VideoSegment:
    """Structure for a video segment"""
    video_id: str
    segment_type: str  # "video", "scene", "clip"
    segment_id: str
    t_start: float
    t_end: float
    duration: float
    parent_id: Optional[str] = None
    frames: Optional[List[np.ndarray]] = None
    audio: Optional[np.ndarray] = None

@dataclass
class QueryEmbedding:
    """Structure to store the query embeddings"""
    text_embedding: Optional[torch.Tensor] = None
    visual_embedding: Optional[torch.Tensor] = None
    audio_embedding: Optional[torch.Tensor] = None
    # modalities: List[str] = None
    modalities: List[str] = field(default_factory=list)

@dataclass(frozen=True)
class Models:
    # CrossEncoder_MiniLM for Re-ranking
    CROSS_ENCODER_MODEL: str = "ms-marco-MiniLM-L-6-v2"
    CROSS_ENCODER_MODEL_PATH: str = "models/Models/CrossEncoder_MiniLM"

    # Text Encoder
    SENTENCE_TRANSFORMER_MODEL: str = "all-mpnet-base-v2"
    SENTENCE_TRANSFORMER_MODEL_PATH: str = "models/Models/SentenceTransformer_MPNet"

    # Visual model
    CLIP_MODEL: str = "clip-vit-large-patch14"
    CLIP_MODEL_PATH: str = "models/Models/CLIP_ViT_L_14"

    # Audio model
    WHISPER_MODEL: str = "whisper-base"
    WHISPER_MODEL_PATH: str = "models/Models/Whisper_Base"
    
    # frame captions
    LLAMA3_MODEL: str = "cogvlm2-llama3-caption"
    LLAMA3_MODEL_PATH: str = "models/Models/cogvlm2_llama3"

    BLIP2_MODEL : str = "blip2-opt-2.7b"
    BLIP2_MODEL_PATH: str = "models/Models/BLIP2"
    
    # clip captions
    VIDEO_LLAVA_7B_MODEL: str = "Video_LLaVA_7B"
    VIDEO_LLAVA_7B_MODEL_PATH: str = "models/Models/Video_LLaVA_7B"
    
    SHARE_CAPTIONER_MODEL: str = "ShareCaptioner_Video"
    SHARE_CAPTIONER_MODEL_PATH: str = "models/Models/ShareCaptioner_Video"
    
    # scene captions
    LLAVA_NEXT_7B_MODEL: str = "LLaVA-NeXT-Video-7B-hf"
    LLAVA_NEXT_7B_MODEL_PATH: str = "models/Models/LLaVA_NEXT_7B"
    
    # final video description
    LLAVA_NEXT_34B_MODEL: str = "llava-next-34b-hf"
    LLAVA_NEXT_34B_MODEL_PATH: str = "models/Models/LLaVA_NEXT_34B"

# ============================================================================
# DATA STRUCTURES FOR RESULTS
# ============================================================================

@dataclass
class SearchResult:
    """Detailed search result"""
    video_id: str
    scene_id: Optional[str] = None
    clip_id: Optional[str] = None
    segment_id: str = ""
    segment_type: str = "clip"   # "clip" or "scene"

    # Timestamps
    t_start: float = 0.0
    t_end: float = 0.0
    duration: float = 0.0
    
    # Scores
    overall_score: float = 0.0
    visual_score: float = 0.0
    audio_score: float = 0.0
    text_score: float = 0.0
    caption_score: float = 0.0
    
    # Metadata
    captions: List[str] = field(default_factory=list)
    transcripts: List[str] = field(default_factory=list)
    confidence: float = 0.0
    rank: int = 0
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "video_id": self.video_id,
            "scene_id": self.scene_id,
            "clip_id": self.clip_id,
            "segment_id": self.segment_id,
            "segment_type": self.segment_type,
            "t_start": self.t_start,
            "t_end": self.t_end,
            "duration": self.duration,
            "overall_score": self.overall_score,
            "modality_scores": {
                "visual": self.visual_score,
                "audio": self.audio_score,
                "text": self.text_score,
                "caption": self.caption_score
            },
            "captions": self.captions,
            "transcripts": self.transcripts,
            "confidence": self.confidence,
            "rank": self.rank
        }


@dataclass
class QueryContext:
    """Query context for filtering"""
    min_duration: Optional[float] = None
    max_duration: Optional[float] = None
    video_ids: Optional[List[str]] = None
    date_range: Optional[Tuple[datetime, datetime]] = None
    tags: Optional[List[str]] = None


@dataclass(frozen=True)
class SearchConfig:
    """
    Weights of the signals fused by the search (0 disables a signal).
    Change them only from results on the dev split, never on the test split.
    """
    dense_weight: float = 1.0     # SBERT similarity between query and caption
    lexical_weight: float = 1.0   # BM25 keyword match between query and caption
    visual_weight: float = 0.2    # CLIP similarity between query and frames
    context_weight: float = 0.2   # SBERT similarity of the parent scene and video
    rerank_weight: float = 1.0    # Cross-encoder
    rerank_top_n: int = 50        # Number of candidates seen by the cross-encoder
