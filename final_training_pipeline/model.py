"""GrowthPredictor variants for different aggregator architectures."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch.nn as nn
import torch.nn.functional as F

from cls_aggregator_jepa.aggregator import CLSAggregator as JEPAAggregator
from cls_aggregator_training_pipeline.aggregator import CLSAggregator as CLSTokenAggregator


class GrowthPredictor(nn.Module):
    """JEPA aggregator variant: returns per-position (B, N, D), we mean-pool."""

    def __init__(self, aggregator: JEPAAggregator = None, hidden_size: int = 768):
        super().__init__()
        self.aggregator = aggregator or JEPAAggregator(hidden_size=hidden_size)

        self.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, cls_tokens, attention_mask=None):
        per_pos = self.aggregator(cls_tokens, padding_mask=attention_mask)

        if attention_mask is not None:
            m = attention_mask.to(per_pos.dtype).unsqueeze(-1)
            doc_emb = (per_pos * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)
        else:
            doc_emb = per_pos.mean(dim=1)

        prediction = self.head(doc_emb).squeeze(-1)
        return {"prediction": prediction, "doc_embedding": doc_emb}

    def compute_loss(self, prediction, targets):
        return F.mse_loss(prediction, targets)


class GrowthPredictorCLS(nn.Module):
    """CLS-token aggregator variant: returns (B, D) directly."""

    def __init__(self, aggregator: CLSTokenAggregator = None, hidden_size: int = 768):
        super().__init__()
        self.aggregator = aggregator or CLSTokenAggregator(hidden_size=hidden_size)

        self.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, cls_tokens, attention_mask=None):
        doc_emb = self.aggregator(cls_tokens, attention_mask=attention_mask)
        prediction = self.head(doc_emb).squeeze(-1)
        return {"prediction": prediction, "doc_embedding": doc_emb}

    def compute_loss(self, prediction, targets):
        return F.mse_loss(prediction, targets)
