"""WebStatsPredictor: frozen T5-style encoder (CLS embedding) + linear head.

Encodes only the website-statistics tokens of each document through the
pre-trained T5 encoder, takes the CLS embedding, and predicts growth rate.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F

from financial_bert import FinancialModernBertConfig
from t5_style_training_pipeline.decoder import T5StyleModel


PRETRAINED_ID = "answerdotai/ModernBERT-base"


class WebStatsPredictor(nn.Module):

    def __init__(self, encoder_model: T5StyleModel, hidden_size: int = 768):
        super().__init__()
        self.encoder_model = encoder_model
        self.head = build_head(hidden_size)

    @torch.no_grad()
    def encode(self, input_ids, is_number_mask, number_values, attention_mask):
        """Run frozen T5 encoder, return CLS vector (B, D)."""
        embeds = self.encoder_model._build_embeds(
            input_ids, number_values, is_number_mask,
            self.encoder_model._get_encoder_tok_embeddings(),
            self.encoder_model.encoder.number_embedder,
        )
        out = self.encoder_model.encoder.modernbert(
            inputs_embeds=embeds, attention_mask=attention_mask,
        )
        return out.last_hidden_state[:, 0, :].float()

    def forward(self, input_ids, is_number_mask, number_values,
                attention_mask=None):
        cls_emb = self.encode(input_ids, is_number_mask, number_values,
                              attention_mask)
        prediction = self.head(cls_emb).squeeze(-1)
        return {"prediction": prediction, "doc_embedding": cls_emb}

    def compute_loss(self, prediction, targets):
        return F.mse_loss(prediction, targets)


def build_head(hidden_size=768):
    """Build the regression head (must match WebStatsPredictor.__init__)."""
    return nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(hidden_size, 128),
        nn.GELU(),
        nn.Linear(128, 1),
    )


def load_encoder(checkpoint_path, device):
    """Load frozen T5 encoder from checkpoint (same as cls_aggregator pipeline)."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = FinancialModernBertConfig.from_pretrained(PRETRAINED_ID)
    config.num_magnitude_bins = ckpt["args"].get("num_magnitude_bins", 128)

    model = T5StyleModel(config)
    state_dict = {k.removeprefix("_orig_mod."): v
                  for k, v in ckpt["model_state_dict"].items()
                  if not k.removeprefix("_orig_mod.").startswith("decoder.")}
    del ckpt
    model.load_state_dict(state_dict, strict=False)
    del state_dict

    model.encoder.eval()
    for p in model.encoder.parameters():
        p.requires_grad_(False)
    del model.decoder
    torch.cuda.empty_cache()

    model.to(device)
    n_enc = sum(p.numel() for p in model.encoder.parameters()) / 1e6
    print(f"  Loaded T5 encoder: {n_enc:.1f}M params (frozen)")
    return model, config


def build_web_stats_predictor(checkpoint_path, device):
    encoder_model, config = load_encoder(checkpoint_path, device)
    predictor = WebStatsPredictor(
        encoder_model=encoder_model,
        hidden_size=config.hidden_size,
    )
    n_head = sum(p.numel() for p in predictor.head.parameters())
    print(f"  WebStatsPredictor: head {n_head} params")
    return predictor
