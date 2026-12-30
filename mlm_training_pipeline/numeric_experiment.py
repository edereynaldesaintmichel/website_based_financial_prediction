"""Optional copy distribution for the FinancialModernBert magnitude head."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class NumericPointer(nn.Module):
    """Mix NumberHead predictions with nearby values visible in this input.

    Use the *corrupted* input magnitudes, including random replacements. A
    query never copies its own position, even if it was left unchanged. A
    separate softmax slot puts mass on the original head and handles rows
    with no valid source. All tensor shapes are independent of mask density.
    """

    def __init__(self, config, width=64):
        super().__init__()
        self.lower = config.magnitude_min
        self.upper = config.magnitude_max
        self.n_bins = config.num_magnitude_bins
        self.scale = width**-0.5
        self.key = nn.Linear(config.hidden_size, width, bias=False)
        self.query = nn.Linear(config.hidden_size, width + 5)
        # Start with locality and no random semantic preference. The initial
        # gate odds are (base perplexity / number of bins) ** 1.25.
        nn.init.zeros_(self.query.weight)
        nn.init.zeros_(self.query.bias)
        with torch.no_grad():
            self.query.bias[-5:] = self.query.bias.new_tensor(
                [-1.25 * math.log(self.n_bins), -0.5, 0.7, -0.4, -1.5]
            )

    def forward(self, mag_logits, hidden, masked_numbers, is_number, positions):
        """Return [B,K,M] logits for the same two-bin loss as NumberHead.

        mag_logits has shape [B,K,M], hidden [B,S,H], masked_numbers and
        is_number [B,S], and positions [B,K] indexes into the sequence.
        """
        x = masked_numbers.float()
        numeric = is_number.bool()
        visible = numeric & (x >= self.lower) & (x <= self.upper)
        # Two nonzero entries per visible value, as in the training targets.
        z = (x.masked_fill(~visible, self.lower) - self.lower) / (self.upper - self.lower)
        bins = torch.arange(self.n_bins, device=x.device)
        values = (1 - (z.unsqueeze(-1) * (self.n_bins - 1) - bins).abs()).relu()

        states = hidden.gather(1, positions.unsqueeze(-1).expand(-1, -1, hidden.size(-1)))
        q = self.query(states)
        gate, token, hop, match, blur = q[..., -5:].float().split(1, -1)
        scores = torch.bmm(q[..., :-5], self.key(hidden).transpose(1, 2)).float() * self.scale

        # Consecutive numeric slots can be separated by long text in filings.
        # Learn the relative importance of token and numeric-slot distances.
        offset = torch.arange(x.size(1), device=x.device) - positions.unsqueeze(-1)
        rank = numeric.cumsum(1, dtype=torch.int32)
        hops = rank.unsqueeze(1) - rank.gather(1, positions).unsqueeze(-1)
        scores = scores - F.softplus(token) * offset.abs().float().log1p()
        scores = scores - F.softplus(hop) * hops.abs().clamp_min(1).float().log()

        # Let a new, uncertain NumberHead rely on copies while preserving the
        # confident predictions of an already-trained finance checkpoint.
        base_logp = F.log_softmax(mag_logits.float(), -1)
        probs = base_logp.exp()
        entropy = -(probs * base_logp).sum(-1, keepdim=True)
        gate = gate + 1.25 * entropy
        # Compare each source to the most likely contextual prediction.
        relative = probs / probs.amax(-1, keepdim=True)
        agreement = torch.bmm(relative, values.transpose(1, 2)).float()
        scores = scores + gate + F.softplus(match) * agreement.clamp_min(1e-3).log()
        valid = visible.unsqueeze(1) & (offset != 0)
        scores = scores.masked_fill(~valid, -torch.inf)
        log_weights = F.log_softmax(F.pad(scores, (0, 1)), -1)
        copied = torch.bmm(log_weights[..., :-1].exp(), values).float()

        # Neighboring periods often report similar but unequal amounts. A
        # query can spread some copy mass to the adjacent magnitude bins.
        pad = F.pad(copied, (1, 1), mode="replicate")
        neighbor = (pad[..., :-2] + pad[..., 2:]) * 0.5
        copied = torch.lerp(copied, neighbor, blur.sigmoid())
        base = base_logp + log_weights[..., -1:]
        # Keep the base logits exact for unsupported bins, even in the tails.
        supported = copied > 0
        copy_logp = copied.masked_fill(~supported, 1.0).log()
        return torch.where(supported, torch.logaddexp(base, copy_logp), base)
