"""
Train an MLP on website statistics to predict 5-year company growth rates.

Walk-forward setup:
  - Train on cc_data/stats/ (2018 crawl) → growth_rates_2018_to_2021
  - Evaluate on cc_data/stats_2021/ (2021 crawl) → growth_rates_2021_to_2025

Usage:
    source env/bin/activate
    python website_stats_mlp/train_mlp.py
"""

import json
import os
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import tldextract

REPO_ROOT = Path(__file__).resolve().parent.parent

STATS_DIR_2018 = REPO_ROOT / "cc_data" / "stats"
STATS_DIR_2021 = REPO_ROOT / "cc_data" / "stats_2021"
GROWTH_TRAIN = REPO_ROOT / "final_training_pipeline" / "walk_forward_2021" / "growth_rates_2018_to_2021.json"
GROWTH_TEST = REPO_ROOT / "final_training_pipeline" / "walk_forward_2021" / "growth_rates_2021_to_2025.json"
CH_JSON_DIRS = [
    REPO_ROOT / "training_data" / "raw" / "companies_house_json",
    REPO_ROOT / "output" / "json_50plus_employees",
]
SEC_META = REPO_ROOT / "SEC_pipeline" / "output" / "company_meta.json"

NUMERIC_FEATURES = [
    "table_element_count", "meta_tag_count", "stylesheet_count",
    "total_node_count", "button_count", "video_count",
    "open_graph_tag_count", "canvas_count", "footer_link_count",
    "inline_style_count", "inner_html_length", "total_element_count",
    "list_element_count", "total_script_byte_size", "aria_attribute_count",
    "media_query_count", "iframe_count", "inner_text_length",
    "inline_script_count", "total_css_byte_size", "external_script_count",
    "form_count", "role_attribute_count", "nav_link_count",
    "document_byte_size", "css_rule_count", "input_count",
    "total_link_count", "tabindex_count", "svg_count", "image_count",
    "json_ld_type_count", "heading_count", "max_dom_depth",
    "nav_depth_levels", "max_children_count", "std_dom_depth",
    "mean_dom_depth", "tag_entropy", "html_to_text_ratio",
    "mean_children_count", "canonical_tag_present", "has_json_ld",
    "semantic_tag_ratio", "interactive_density", "unique_external_domains",
    "alt_text_coverage", "internal_link_ratio", "total_image_byte_size",
    "image_to_doc_size_ratio", "unique_tag_count",
]

NUM_FEATURES = len(NUMERIC_FEATURES)


# ── Domain-to-ID mapping ─────────────────────────────────────────────────────

def normalize_domain(url: str) -> str | None:
    if not url.startswith("http"):
        url = "https://" + url
    ext = tldextract.extract(url)
    if ext.domain and ext.suffix:
        return f"{ext.domain}.{ext.suffix}".lower()
    return None


def build_domain_to_id() -> dict[str, str]:
    mapping = {}

    # UK: Companies House JSONs → extract company_number from filename, domain from identifier.websites
    for ch_dir in CH_JSON_DIRS:
        if not ch_dir.is_dir():
            continue
        for fname in ch_dir.iterdir():
            if not fname.suffix == ".json":
                continue
            m = re.search(r"_(\w{6,8})_\d{8}_parsed", fname.name)
            if not m:
                continue
            comp_num = m.group(1)
            try:
                data = json.loads(fname.read_text())
                websites = data.get("identifier", {}).get("websites", [])
                if websites:
                    domain = normalize_domain(websites[0])
                    if domain:
                        mapping[domain] = comp_num
            except Exception:
                continue

    # SEC: CIK → website
    if SEC_META.exists():
        meta = json.loads(SEC_META.read_text())
        for cik, info in meta.items():
            url = info.get("website", "")
            if url:
                domain = normalize_domain(url)
                if domain:
                    mapping[domain] = cik

    return mapping


# ── Load stats ────────────────────────────────────────────────────────────────

def load_stats(stats_dir: Path, domain_to_id: dict, growth_rates: dict) -> tuple[np.ndarray, np.ndarray, list[str]]:
    X_rows = []
    y_rows = []
    ids_used = []

    for fpath in sorted(stats_dir.glob("*.json")):
        domain = fpath.stem  # e.g. "121socialcare.co.uk"
        company_id = domain_to_id.get(domain)
        if company_id is None:
            continue
        if company_id not in growth_rates:
            continue

        try:
            stats = json.loads(fpath.read_text())
        except Exception:
            continue

        row = []
        for feat in NUMERIC_FEATURES:
            val = stats.get(feat)
            if val is None or val is False:
                row.append(0.0)
            elif val is True:
                row.append(1.0)
            else:
                row.append(float(val))

        X_rows.append(row)
        y_rows.append(growth_rates[company_id])
        ids_used.append(company_id)

    return np.array(X_rows, dtype=np.float32), np.array(y_rows, dtype=np.float32), ids_used


# ── MLP ───────────────────────────────────────────────────────────────────────

class GrowthMLP(nn.Module):
    def __init__(self, input_dim: int, h1: int = 64, h2: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


# ── Training ──────────────────────────────────────────────────────────────────

def train(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int = 100,
    lr: float = 1e-3,
    batch_size: int = 256,
    val_ratio: float = 0.1,
):
    # Hold out 10% of training data as in-distribution val set
    n = len(X_train)
    perm = np.random.default_rng(42).permutation(n)
    n_val = int(n * val_ratio)
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    X_val_raw, y_val_raw = X_train[val_idx], y_train[val_idx]
    X_train_raw, y_train_raw = X_train[train_idx], y_train[train_idx]

    # Normalize features using train split statistics
    mean = X_train_raw.mean(axis=0)
    std = X_train_raw.std(axis=0)
    std[std < 1e-8] = 1.0
    X_train_norm = (X_train_raw - mean) / std
    X_val_norm = (X_val_raw - mean) / std
    X_test_norm = (X_test - mean) / std

    X_tr = torch.from_numpy(X_train_norm)
    y_tr = torch.from_numpy(y_train_raw)
    X_va = torch.from_numpy(X_val_norm)
    y_va = torch.from_numpy(y_val_raw)
    X_te = torch.from_numpy(X_test_norm)
    y_te = torch.from_numpy(y_test)

    dataset = TensorDataset(X_tr, y_tr)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = GrowthMLP(NUM_FEATURES)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Train: {len(X_train_raw)}, Val (held-out in-dist): {len(X_val_raw)}, Test (OOD): {len(X_test)}")
    print(f"Features: {NUM_FEATURES}, Epochs: {epochs}, LR: {lr}, Batch: {batch_size}\n")

    best_val_mse = float("inf")
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for xb, yb in loader:
            pred = model(xb)
            loss = loss_fn(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(xb)
        train_mse = epoch_loss / len(X_train_raw)

        model.eval()
        with torch.no_grad():
            val_mse = loss_fn(model(X_va), y_va).item()
            test_mse = loss_fn(model(X_te), y_te).item()

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:>3d}  train={train_mse:.6f}  val={val_mse:.6f}  test={test_mse:.6f}")

    print(f"\nBest val MSE: {best_val_mse:.6f} (epoch {best_epoch})")

    # Final evaluation
    model.eval()
    with torch.no_grad():
        val_preds = model(X_va).numpy()
        test_preds = model(X_te).numpy()

    return val_preds, y_val_raw, test_preds, y_test, mean, std, model


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(preds: np.ndarray, actual: np.ndarray, label: str = "Test (OOD)"):
    mse = ((preds - actual) ** 2).mean()
    mae = np.abs(preds - actual).mean()
    ss_res = ((preds - actual) ** 2).sum()
    ss_tot = ((actual - actual.mean()) ** 2).sum()
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    corr = np.corrcoef(preds, actual)[0, 1] if len(preds) > 1 else float("nan")

    print(f"\n{'='*60}")
    print(f"{label} Evaluation ({len(actual)} companies)")
    print(f"{'='*60}")
    print(f"  MSE:         {mse:.6f}")
    print(f"  MAE:         {mae:.6f}")
    print(f"  R²:          {r2:.4f}")
    print(f"  Correlation: {corr:.4f}")
    print(f"\n  Actual  — mean={actual.mean():.4f}  std={actual.std():.4f}")
    print(f"  Preds   — mean={preds.mean():.4f}  std={preds.std():.4f}")

    # Baseline: predict mean
    mean_pred = np.full_like(actual, actual.mean())
    mean_mse = ((mean_pred - actual) ** 2).mean()
    print(f"\n  Baseline (predict mean): MSE={mean_mse:.6f}")
    print(f"  Baseline (predict median): MSE={((np.median(actual) - actual)**2).mean():.6f}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("Building domain → company ID mapping...")
    domain_to_id = build_domain_to_id()
    print(f"  {len(domain_to_id)} domain mappings")

    print("\nLoading growth rates...")
    growth_train = json.loads(GROWTH_TRAIN.read_text())
    growth_test = json.loads(GROWTH_TEST.read_text())
    print(f"  Train labels: {len(growth_train)}, Test labels: {len(growth_test)}")

    print("\nLoading 2018 stats (train)...")
    X_train, y_train, ids_train = load_stats(STATS_DIR_2018, domain_to_id, growth_train)
    print(f"  Matched: {len(X_train)} companies")

    print("\nLoading 2021 stats (test)...")
    X_test, y_test, ids_test = load_stats(STATS_DIR_2021, domain_to_id, growth_test)
    print(f"  Matched: {len(X_test)} companies")

    if len(X_train) == 0 or len(X_test) == 0:
        print("ERROR: No data matched. Check paths and mappings.")
        return

    val_preds, val_actual, test_preds, test_actual, mean, std, model = train(
        X_train, y_train, X_test, y_test, epochs=1000,
    )
    evaluate(val_preds, val_actual, label="Val (held-out in-distribution)")
    evaluate(test_preds, test_actual, label="Test (OOD, 2021→2025)")

    # Save model + normalization params
    out_dir = Path(__file__).resolve().parent / "checkpoints"
    out_dir.mkdir(exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "feature_mean": mean,
        "feature_std": std,
        "feature_names": NUMERIC_FEATURES,
    }, out_dir / "mlp_web_stats.pt")
    print(f"\nModel saved to {out_dir / 'mlp_web_stats.pt'}")


if __name__ == "__main__":
    main()
