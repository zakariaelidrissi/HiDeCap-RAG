import torch
from typing import List
from dataStructures.data_structures import Caption, Models
from models.load_model import LoadModel

# ============================================================================
# SECTION 4: TEXT EMBEDDING
# ============================================================================

class TextEmbedder:
    """
    Encode captions into embeddings with SBERT/MPNet
    """
    
    def __init__(
        self,
        model_name: str = Models.SENTENCE_TRANSFORMER_MODEL,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.device = device
        print(f"Loading text embedder: {model_name}")

        lm = LoadModel()
        
        self.model = lm.loadModel(model_name=Models.SENTENCE_TRANSFORMER_MODEL, model_path=Models.SENTENCE_TRANSFORMER_MODEL_PATH)
        self.model.to(self.device)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        
        print(f"[OK] Text embedder loaded (dim={self.embedding_dim})")
    
    def embed_captions(self, captions: List[Caption]) -> torch.Tensor:
        """
        Encode a list of captions
        
        Args:
            captions: List of captions
        
        Returns:
            Embeddings tensor [num_captions, embedding_dim]
        """
        texts = [cap.text for cap in captions]
        
        with torch.no_grad():
            embeddings = self.model.encode(
                texts,
                convert_to_tensor=True,
                device=self.device,
                show_progress_bar=False
            )
        
        return embeddings