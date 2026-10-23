import torch
import torch.nn as nn
from typing import Optional
import torch.nn.functional as F

# ============================================================================
# SECTION 3: MULTIMODAL FUSION
# ============================================================================

class CrossModalAttentionFusion(nn.Module):
    """
    Merges multimodal embeddings via cross-modal attention
    """
    
    def __init__(
        self,
        visual_dim: int = 768,
        audio_dim: int = 512,
        text_dim: int = 768,
        hidden_dim: int = 512,
        output_dim: int = 512,
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()

        print(f"Initializing CrossModalAttentionFusion:")
        print(f"  Visual: {visual_dim} -> {hidden_dim}")
        print(f"  Audio:  {audio_dim} -> {hidden_dim}")
        print(f"  Text:   {text_dim} -> {hidden_dim}")
        print(f"  Output: {output_dim}")

        self.visual_proj = nn.Sequential(
            nn.Linear(visual_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.modality_weights = nn.Parameter(torch.ones(3) / 3.0)

        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim)
        )
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(output_dim)

        self._init_weights()
    
    def _init_weights(self):

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(
        self,
        visual_emb: Optional[torch.Tensor] = None,
        audio_emb: Optional[torch.Tensor] = None,
        text_emb: Optional[torch.Tensor] = None,
        return_attention_weights: bool = False
    ) -> torch.Tensor:
        """
        Fuse multimodal embeddings
        
        Args:
            visual_emb: Visual embedding [visual_dim]
            audio_emb: Audio embedding [audio_dim]
            text_emb: Text embedding [text_dim]
            return_attention_weights: If True, also returns attention weights
        
        Returns:
            Fused embedding [output_dim]
        """

        embeddings = []
        modality_indices = []
        
        # Project each available modality
        if visual_emb is not None:
            visual_emb = self.visual_proj(visual_emb)
            visual_emb = F.normalize(visual_emb, p=2, dim=-1)
            embeddings.append(visual_emb)
            modality_indices.append(0)
        
        if audio_emb is not None:
            audio_emb = self.audio_proj(audio_emb)
            audio_emb = F.normalize(audio_emb, p=2, dim=-1)
            embeddings.append(audio_emb)
            modality_indices.append(1)
        
        if text_emb is not None:
            text_emb = self.text_proj(text_emb)
            text_emb = F.normalize(text_emb, p=2, dim=-1)
            embeddings.append(text_emb)
            modality_indices.append(2)
        
        if not embeddings:
            raise ValueError("At least one modality must be provided")
        
        # Stack of embeddings [batch=1, num_modalities, hidden_dim]
        x = torch.stack(embeddings).unsqueeze(0)
        
        # Self-attention between modalities
        attn_output, attn_weights = self.cross_attention(x, x, x)
        x = self.norm1(x + attn_output)

        active_weights = self.modality_weights[modality_indices]
        active_weights = F.softmax(active_weights, dim=0)
        
        # Weighted average of the categories
        weighted_embeddings = x.squeeze(0) * active_weights.unsqueeze(1)
        fused = weighted_embeddings.sum(dim=0)
        
        # Final screening
        output = self.output_proj(fused)
        output = F.normalize(output, p=2, dim=-1)

        if return_attention_weights:
            return output, attn_weights
        
        return output
    
    def get_modality_weights(self) -> dict:
        """Retourne les poids appris pour chaque modalité"""
        weights = F.softmax(self.modality_weights, dim=0)
        return {
            'visual': weights[0].item(),
            'audio': weights[1].item(),
            'text': weights[2].item()
        }