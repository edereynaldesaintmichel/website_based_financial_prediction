"""
Experiment: does ModernBERT's embedding space preserve the natural ordering
of integers?

Embeds every integer from 9234 to 9334 through ModernBERT-base, computes
cosine distance to the lower bound (9234) and upper bound (9334), and plots
the relative distance d(x, lower) / (d(x, lower) + d(x, upper)) against the
natural sequence position.  In a numerate embedding space this would be a
straight line from 0 to 1.

Usage:
    python -m tests.test_modernbert_numeracy
"""

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from transformers import AutoModel, AutoTokenizer

MODEL_ID = "answerdotai/ModernBERT-base"
LOWER = 9234
UPPER = 9334


def embed_numbers(model, tokenizer, numbers, device):
    texts = [str(n) for n in numbers]
    enc = tokenizer(texts, padding=True, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model(**enc)
    hidden = out.last_hidden_state  # (B, L, D)
    mask = enc["attention_mask"].unsqueeze(-1).float()
    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
    return F.normalize(pooled, dim=-1)


def cosine_distance(a, b):
    return 1.0 - F.cosine_similarity(a, b, dim=-1)


def main():
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    print(f"Loading {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID).to(device).eval()

    numbers = list(range(LOWER, UPPER + 1))
    embeddings = embed_numbers(model, tokenizer, numbers, device)

    lower_emb = embeddings[0].unsqueeze(0)   # 9234
    upper_emb = embeddings[-1].unsqueeze(0)  # 9334

    d_lower = cosine_distance(embeddings, lower_emb)
    d_upper = cosine_distance(embeddings, upper_emb)
    relative = (d_lower / (d_lower + d_upper)).cpu().numpy()

    ideal = [(n - LOWER) / (UPPER - LOWER) for n in numbers]

    # Show tokenization for a few examples
    print("\nTokenization samples:")
    for n in [LOWER, LOWER + 1, LOWER + 50, UPPER - 1, UPPER]:
        tokens = tokenizer.tokenize(str(n))
        print(f"  {n} -> {tokens}")

    print(f"\nRelative distances (first/last 5):")
    for i in list(range(5)) + list(range(len(numbers) - 5, len(numbers))):
        print(f"  {numbers[i]:5d}  ideal={ideal[i]:.3f}  actual={relative[i]:.3f}")

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(numbers, ideal, "k--", alpha=0.5, label="ideal (linear)")
    ax.plot(numbers, relative, "o-", markersize=2, linewidth=0.8,
            label="ModernBERT")
    ax.set_xlabel("Integer")
    ax.set_ylabel("d(x, 9234) / [d(x, 9234) + d(x, 9334)]")
    ax.set_title("ModernBERT numeracy: relative cosine distance between bounds")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path = "tests/test_modernbert_numeracy.png"
    fig.savefig(out_path, dpi=150)
    print(f"\nPlot saved to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
