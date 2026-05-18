"""
Compare T5-encoder CLS representations of web-stats text against
structured web-stats vectors (PCA'd to 90 % variance explained).

Fits:
  1. Linear regression   CLS → PCA(structured)
  2. 1-layer MLP         CLS → PCA(structured)

Reports per-component and aggregate R² / Pearson correlation.

Usage:
    source env/bin/activate
    python -m final_training_pipeline.cls_vs_structured \
        --data mlm_data/documents.pt \
        --encoder-checkpoint checkpoints/t5_cls/checkpoint_epoch5/full_model.pt \
        --stats-dir cc_data/stats
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from split_utils import split_documents
from final_training_pipeline.web_stats_model import build_web_stats_predictor
from final_training_pipeline.train_web_stats import (
    find_marker, extract_web_stats_chunk,
    form_encoding_batches, encode_dataset, WEB_STATS_MARKER,
)
from chunk_utils import get_token_info

REPO_ROOT = Path(__file__).resolve().parent.parent
PRETRAINED_ID = "answerdotai/ModernBERT-base"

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


# ── Domain mappings ──────────────────────────────────────────────────────────

def normalize_domain_uk(raw):
    if not raw or not isinstance(raw, str):
        return None
    if not raw.startswith("http"):
        raw = "http://" + raw
    from urllib.parse import urlparse
    netloc = urlparse(raw).netloc.lower().removeprefix("www.")
    return netloc if netloc else None


def build_id_to_domain() -> dict[str, str]:
    """company_id → normalized domain (same logic as append_website_stats)."""
    mapping = {}

    for ch_dir in CH_JSON_DIRS:
        if not ch_dir.is_dir():
            continue
        for fname in ch_dir.iterdir():
            if fname.suffix != ".json":
                continue
            m = re.search(r"_(\d{6,8})_", fname.name)
            if not m:
                continue
            company_number = m.group(1)
            try:
                data = json.loads(fname.read_text())
                websites = data.get("identifier", {}).get("websites", [])
                if websites:
                    domain = normalize_domain_uk(websites[0])
                    if domain:
                        mapping[company_number] = domain
            except Exception:
                continue

    if SEC_META.exists():
        meta = json.loads(SEC_META.read_text())
        for cik, info in meta.items():
            url = info.get("website", "")
            if url:
                domain = normalize_domain_uk(url)
                if domain:
                    mapping[cik] = domain

    return mapping


def extract_company_id(filename: str) -> str | None:
    if filename.endswith(".txt"):
        return None
    m = re.search(r"_(\d{6,8})_\d{8}", filename)
    if m:
        return m.group(1)
    m = re.match(r"^(\d+)_", filename)
    return m.group(1) if m else None


# ── Load structured stats vector for a domain ───────────────────────────────

def load_structured_vector(stats_dir: Path, domain: str) -> np.ndarray | None:
    fpath = stats_dir / f"{domain}.json"
    if not fpath.exists():
        return None
    try:
        stats = json.loads(fpath.read_text())
    except Exception:
        return None
    row = []
    for feat in NUMERIC_FEATURES:
        val = stats.get(feat)
        if val is None or val is False:
            row.append(0.0)
        elif val is True:
            row.append(1.0)
        else:
            row.append(float(val))
    return np.array(row, dtype=np.float32)


# ── Build matched dataset ────────────────────────────────────────────────────

def build_matched_dataset(documents, id_to_domain, stats_dir, cls_id, sep_id):
    """Return (web_stats_chunks, structured_vectors) for matched documents."""
    chunks = []
    structured = []
    n_no_id = 0
    n_no_domain = 0
    n_no_stats_marker = 0
    n_no_stats_file = 0

    for doc in documents:
        company_id = extract_company_id(doc["source_file"])
        if company_id is None:
            n_no_id += 1
            continue
        domain = id_to_domain.get(company_id)
        if domain is None:
            n_no_domain += 1
            continue

        pos = find_marker(doc["input_ids"], WEB_STATS_MARKER)
        if pos < 0:
            n_no_stats_marker += 1
            continue

        vec = load_structured_vector(stats_dir, domain)
        if vec is None:
            n_no_stats_file += 1
            continue

        chunk = extract_web_stats_chunk(doc, pos, cls_id, sep_id)
        chunks.append(chunk)
        structured.append(vec)

    print(f"  Matched: {len(chunks)} documents")
    print(f"  Skipped: {n_no_id} no company_id, {n_no_domain} no domain, "
          f"{n_no_stats_marker} no stats marker, {n_no_stats_file} no stats file")
    return chunks, np.array(structured, dtype=np.float32)


# ── Encode chunks ────────────────────────────────────────────────────────────

@torch.no_grad()
def encode_chunks(predictor, chunks, token_budget, device):
    """Encode chunks into CLS embeddings, preserving order."""
    dummy_rates = [0.0] * len(chunks)
    items = list(zip(chunks, dummy_rates))
    embs, _ = encode_dataset(predictor, items, token_budget, device)
    return embs.numpy()


# ── Evaluation ───────────────────────────────────────────────────────────────

def eval_regression(Y_true, Y_pred, label):
    n_components = Y_true.shape[1]

    per_comp_r2 = []
    per_comp_corr = []
    for j in range(n_components):
        ss_res = ((Y_true[:, j] - Y_pred[:, j]) ** 2).sum()
        ss_tot = ((Y_true[:, j] - Y_true[:, j].mean()) ** 2).sum()
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        corr = np.corrcoef(Y_true[:, j], Y_pred[:, j])[0, 1] if len(Y_true) > 1 else float("nan")
        per_comp_r2.append(r2)
        per_comp_corr.append(corr)

    ss_res_all = ((Y_true - Y_pred) ** 2).sum()
    ss_tot_all = ((Y_true - Y_true.mean(axis=0)) ** 2).sum()
    r2_all = 1.0 - ss_res_all / ss_tot_all

    print(f"\n{'='*60}")
    print(f"{label}")
    print(f"{'='*60}")
    print(f"  Overall R²:          {r2_all:.4f}")
    print(f"  Mean per-comp R²:    {np.mean(per_comp_r2):.4f}")
    print(f"  Mean per-comp corr:  {np.mean(per_comp_corr):.4f}")
    print(f"  Per-component R²:    min={min(per_comp_r2):.4f}  "
          f"median={np.median(per_comp_r2):.4f}  max={max(per_comp_r2):.4f}")
    print(f"  Per-component corr:  min={min(per_comp_corr):.4f}  "
          f"median={np.median(per_comp_corr):.4f}  max={max(per_comp_corr):.4f}")

    return r2_all, per_comp_r2, per_comp_corr


# ── MLP training ─────────────────────────────────────────────────────────────

class LinearMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.net(x)


def train_mlp(X_train, Y_train, X_val, Y_val, hidden_dim=256, epochs=200, lr=1e-3):
    input_dim = X_train.shape[1]
    output_dim = Y_train.shape[1]

    X_tr = torch.from_numpy(X_train)
    Y_tr = torch.from_numpy(Y_train)
    X_va = torch.from_numpy(X_val)
    Y_va = torch.from_numpy(Y_val)

    model = LinearMLP(input_dim, hidden_dim, output_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    best_val_loss = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        pred = model(X_tr)
        loss = loss_fn(pred, Y_tr)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_va), Y_va).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 50 == 0 or epoch == 1:
            print(f"    Epoch {epoch:>4d}  train={loss.item():.6f}  val={val_loss:.6f}")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred_val = model(X_va).numpy()
    return pred_val, model


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="Path to documents.pt")
    parser.add_argument("--encoder-checkpoint", required=True,
                        help="Path to T5-style checkpoint (full_model.pt)")
    parser.add_argument("--stats-dir", required=True,
                        help="Directory of <domain>.json stats files")
    parser.add_argument("--token-budget", type=int, default=8192)
    parser.add_argument("--pca-variance", type=float, default=0.90,
                        help="Cumulative variance explained for PCA (default: 0.90)")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # --- ID-to-domain mapping ---
    print("\nBuilding company_id → domain mapping...")
    id_to_domain = build_id_to_domain()
    print(f"  {len(id_to_domain)} mappings")

    # --- Load documents ---
    print(f"\nLoading documents from {args.data}...")
    t0 = time.time()
    documents = torch.load(args.data, map_location="cpu", weights_only=False)
    print(f"  {len(documents)} documents ({time.time() - t0:.1f}s)")

    train_docs, val_docs = split_documents(documents, args.val_ratio)
    del documents
    print(f"  Split: {len(train_docs)} train, {len(val_docs)} val")

    token_info = get_token_info(PRETRAINED_ID)
    cls_id = token_info["cls_id"]
    sep_id = token_info["sep_id"]

    stats_dir = Path(args.stats_dir)

    # --- Build matched datasets ---
    print("\nBuilding matched dataset (train)...")
    train_chunks, train_structured = build_matched_dataset(
        train_docs, id_to_domain, stats_dir, cls_id, sep_id)
    print("\nBuilding matched dataset (val)...")
    val_chunks, val_structured = build_matched_dataset(
        val_docs, id_to_domain, stats_dir, cls_id, sep_id)
    del train_docs, val_docs

    if len(train_chunks) == 0 or len(val_chunks) == 0:
        print("ERROR: No matched data.")
        return

    # --- Encode through T5 ---
    print(f"\nBuilding encoder...")
    predictor = build_web_stats_predictor(args.encoder_checkpoint, device)
    predictor = predictor.to(device)

    print("\nEncoding train set...")
    t0 = time.time()
    train_cls = encode_chunks(predictor, train_chunks, args.token_budget, device)
    print(f"  {train_cls.shape} ({time.time() - t0:.1f}s)")

    print("Encoding val set...")
    t0 = time.time()
    val_cls = encode_chunks(predictor, val_chunks, args.token_budget, device)
    print(f"  {val_cls.shape} ({time.time() - t0:.1f}s)")

    del predictor
    torch.cuda.empty_cache()

    # --- Normalize structured features & PCA ---
    mean = train_structured.mean(axis=0)
    std = train_structured.std(axis=0)
    std[std < 1e-8] = 1.0
    train_struct_norm = (train_structured - mean) / std
    val_struct_norm = (val_structured - mean) / std

    pca = PCA(n_components=args.pca_variance, svd_solver="full")
    train_pca = pca.fit_transform(train_struct_norm)
    val_pca = pca.transform(val_struct_norm)
    n_components = pca.n_components_
    print(f"\nPCA: {len(NUMERIC_FEATURES)} features → {n_components} components "
          f"({pca.explained_variance_ratio_.sum():.2%} variance explained)")

    # --- Normalize CLS embeddings ---
    cls_mean = train_cls.mean(axis=0)
    cls_std = train_cls.std(axis=0)
    cls_std[cls_std < 1e-8] = 1.0
    train_cls_norm = (train_cls - cls_mean) / cls_std
    val_cls_norm = (val_cls - cls_mean) / cls_std

    # --- 1. Linear regression (Ridge) ---
    print("\nFitting Ridge regression (CLS → PCA structured)...")
    ridge = Ridge(alpha=1.0)
    ridge.fit(train_cls_norm, train_pca)
    pred_linear = ridge.predict(val_cls_norm)
    eval_regression(val_pca, pred_linear, "Ridge Regression (CLS → PCA structured)")

    # --- 2. 1-layer MLP ---
    print("\nTraining 1-layer MLP (CLS → PCA structured)...")
    pred_mlp, mlp_model = train_mlp(
        train_cls_norm, train_pca, val_cls_norm, val_pca,
        hidden_dim=256, epochs=300, lr=1e-3,
    )
    eval_regression(val_pca, pred_mlp, "1-layer MLP (CLS → PCA structured)")

    # --- Baseline: random CLS → how much R² by chance? ---
    print("\nBaseline: shuffled CLS embeddings...")
    rng = np.random.default_rng(42)
    shuffled_cls = train_cls_norm[rng.permutation(len(train_cls_norm))]
    ridge_baseline = Ridge(alpha=1.0)
    ridge_baseline.fit(shuffled_cls, train_pca)
    pred_baseline = ridge_baseline.predict(val_cls_norm)
    eval_regression(val_pca, pred_baseline, "Baseline (shuffled CLS, Ridge)")


if __name__ == "__main__":
    main()
