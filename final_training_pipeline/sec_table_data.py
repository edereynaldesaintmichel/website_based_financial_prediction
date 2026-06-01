"""Render SEC `flat_data.pt` rows as HTML financial tables.

`flat_data.pt` is a dict with:
  - "fields":  list[str] of 101 column names (CamelCase), e.g. "costOfRevenue".
  - "data":    float32 tensor (N, 101) of raw values (may contain NaN). The
               last two columns are "calendarYear" and "reportedCurrency"
               (the latter holds an integer index into "currency_indices").
  - "currency_indices": dict[str, int] mapping currency code -> index.

Each row is rendered as an HTML table of (humanised field name, value) rows:

    <table><tr><td>Cost of Revenue</td><td>...</td></tr>...</table>

Two flavours of value formatting:
  - render_table_financialbert: numbers wrapped in <number>...</number> tags so
    FinancialBertTokenizer encodes them as log-magnitude number tokens (sign is
    emitted as a leading '-' text token, matching the model's design).
  - render_table_vanilla: numbers written in US notation ("1,200") as plain
    text, for vanilla ModernBERT.

The regression target is the matrix of numeric financial fields (everything
except calendarYear and reportedCurrency, which are rendered for context only).
"""
import re

import numpy as np
import torch

CALENDAR_YEAR_FIELD = "calendarYear"
CURRENCY_FIELD = "reportedCurrency"
CONTEXT_FIELDS = (CALENDAR_YEAR_FIELD, CURRENCY_FIELD)

# Acronyms / abbreviations that the generic CamelCase splitter mangles.
_ACRONYM_OVERRIDES = {
    "ebitda": "EBITDA",
    "ebitdaratio": "EBITDA Ratio",
    "eps": "EPS",
    "epsdiluted": "EPS Diluted",
}
# Joining words kept lower-case unless they start the phrase.
_SMALL_WORDS = {"of", "and", "for", "to", "in", "on", "by", "with"}


# ── Field-name humanisation ──────────────────────────────────────────────────

def humanize(name: str) -> str:
    """CamelCase / PascalCase field name -> readable phrase.

    "costOfRevenue" -> "Cost of Revenue"
    "propertyPlantEquipmentNet" -> "Property Plant Equipment Net"
    """
    if name in _ACRONYM_OVERRIDES:
        return _ACRONYM_OVERRIDES[name]
    # Insert spaces at lower→upper and acronym→Word boundaries.
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name)
    spaced = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", spaced)
    words = spaced.split()
    out = []
    for i, w in enumerate(words):
        if i > 0 and w.lower() in _SMALL_WORDS:
            out.append(w.lower())
        else:
            out.append(w[0].upper() + w[1:])
    return " ".join(out)


# ── Data loading ─────────────────────────────────────────────────────────────

def load_flat_data(path):
    """Return (fields, data_tensor, idx_to_currency)."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    fields = list(blob["fields"])
    data = blob["data"]
    idx_to_currency = {idx: code for code, idx in blob["currency_indices"].items()}
    return fields, data, idx_to_currency


def target_field_indices(fields):
    """Indices of the numeric financial fields used as the regression target."""
    return [i for i, f in enumerate(fields) if f not in CONTEXT_FIELDS]


def build_target_matrix(data, fields):
    """Return (matrix (N, F_num), feature_names) of numeric financial fields.

    NaN / inf are mapped to 0.0 (matching how missing structured features were
    previously handled).
    """
    idx = target_field_indices(fields)
    mat = data[:, idx].float()
    mat = torch.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0).numpy().astype(np.float32)
    names = [fields[i] for i in idx]
    return mat, names


# ── Value formatting ─────────────────────────────────────────────────────────

def _safe(v):
    return v if np.isfinite(v) else 0.0


def _currency_code(v, idx_to_currency):
    return idx_to_currency.get(int(v), "USD") if np.isfinite(v) else "USD"


def format_us(v) -> str:
    """US number notation: '1,200' for 1.2e3, '0.6756' for a ratio."""
    v = _safe(v)
    if float(v).is_integer():
        return f"{int(v):,}"
    return f"{v:,.4f}".rstrip("0").rstrip(".")


# ── Table rendering ──────────────────────────────────────────────────────────

def _cell_pairs(row, fields, labels, idx_to_currency, number_fmt):
    """(label, value-string) pair for each field — the cell contents of the
    rendered table, before any HTML wrapping."""
    pairs = []
    for i, f in enumerate(fields):
        v = row[i].item()
        if f == CURRENCY_FIELD:
            val = _currency_code(v, idx_to_currency)
        elif f == CALENDAR_YEAR_FIELD:
            val = str(int(_safe(v)))
        else:
            val = number_fmt(v)
        pairs.append((labels[i], val))
    return pairs


def _rows(row, fields, labels, idx_to_currency, number_fmt):
    return [f"<tr><td>{label}</td><td>{val}</td></tr>"
            for label, val in _cell_pairs(row, fields, labels, idx_to_currency, number_fmt)]


def table_rows_financialbert(row, fields, labels, idx_to_currency):
    """Cell-content grid (list of [label, value] rows) for the FinancialBERT
    table — feeds tokenizer.tokenize_table_rows, skipping HTML render + parse.

    Equivalent to render_table_financialbert followed by parse_table_grid, but
    without building/parsing the HTML string."""
    return [[label, val] for label, val
            in _cell_pairs(row, fields, labels, idx_to_currency, _number_tag)]


def _number_tag(v) -> str:
    """Wrap a value for FinancialBertTokenizer (sign as text, magnitude in tag)."""
    v = _safe(v)
    if v < 0:
        return f"-<number>{-v:g}</number>"
    return f"<number>{v:g}</number>"


def render_table_financialbert(row, fields, labels, idx_to_currency):
    """HTML table with <number> tags (log-magnitude tokens) for FinancialBERT."""
    return "<table>" + "".join(
        _rows(row, fields, labels, idx_to_currency, _number_tag)) + "</table>"


def render_table_vanilla(row, fields, labels, idx_to_currency):
    """HTML table with US-formatted numbers for vanilla ModernBERT."""
    return "<table>" + "".join(
        _rows(row, fields, labels, idx_to_currency, format_us)) + "</table>"
