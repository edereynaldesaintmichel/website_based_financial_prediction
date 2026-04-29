#!/usr/bin/env python3
"""Append website statistics table to tagged financial report markdown files.

For each .md in --tagged-dir, resolves the company's website domain, looks up
the pre-computed stats JSON from --stats-dir, and appends a shuffled HTML table
with number-tagged values.

Supports two modes:
  SEC:  --company-meta points to company_meta.json  (CIK → {website: ...})
  UK:   --company-json-dir points to directory of parsed JSONs (identifier.websites)

Usage:
  # SEC
  python append_website_stats.py \
      --tagged-dir training_data/processed/SEC_10k_markdown_tagged_2021 \
      --stats-dir cc_data/stats_2021 \
      --company-meta SEC_pipeline/output/company_meta.json

  # UK
  python append_website_stats.py \
      --tagged-dir training_data/processed/companies_house_markdown_tagged_2021 \
      --stats-dir cc_data/stats_2021 \
      --company-json-dir /Users/eloireynal/Downloads/json_50plus_employees
"""

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlm_training_pipeline.tag_numbers import tag_numbers_in_text


def normalize_domain(raw) -> str | None:
    if not raw or not isinstance(raw, str):
        return None
    if not raw.startswith("http"):
        raw = "http://" + raw
    netloc = urlparse(raw).netloc.lower().removeprefix("www.")
    return netloc if netloc else None


def snake_to_title(key: str) -> str:
    return key.replace("_", " ").title()


def format_value(val) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, (int, float)):
        return tag_numbers_in_text(str(val))
    return str(val)


def build_stats_table(stats: dict) -> str:
    rows = []
    for key, val in stats.items():
        if key == "heading_distribution":
            continue
        label = snake_to_title(key)
        rows.append((label, format_value(val)))

    random.shuffle(rows)

    lines = [
        "\n\n## Website Statistics\n",
        "<table>",
        "  <tr><th>Item</th><th>Value</th></tr>",
    ]
    for label, val in rows:
        lines.append(f"  <tr><td>{label}</td><td>{val}</td></tr>")
    lines.append("</table>")

    if "heading_distribution" in stats:
        heading_rows = []
        for h, count in stats["heading_distribution"].items():
            heading_rows.append((tag_numbers_in_text(h), format_value(count)))
        random.shuffle(heading_rows)
        lines.append("")
        lines.append("<table>")
        lines.append("  <tr><th>Header Type</th><th>Value</th></tr>")
        for label, val in heading_rows:
            lines.append(f"  <tr><td>{label}</td><td>{val}</td></tr>")
        lines.append("</table>")

    return "\n".join(lines)


def load_sec_domain_map(meta_path: str) -> dict[str, str]:
    """CIK (str) → normalized domain."""
    meta = json.loads(Path(meta_path).read_text())
    mapping = {}
    for cik, info in meta.items():
        domain = normalize_domain(info.get("website", ""))
        if domain:
            mapping[cik] = domain
    return mapping


def load_uk_domain_map(json_dir: str) -> dict[str, str]:
    """Company number (str, zero-padded) → normalized domain."""
    mapping = {}
    for fname in os.listdir(json_dir):
        if not fname.endswith(".json"):
            continue
        m = re.search(r"_(\d{6,8})_", fname)
        if not m:
            continue
        company_number = m.group(1)
        try:
            data = json.loads(Path(json_dir, fname).read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        websites = data.get("identifier", {}).get("websites", [])
        if websites:
            domain = normalize_domain(websites[0])
            if domain:
                mapping[company_number] = domain
    return mapping


def extract_company_id_sec(filename: str) -> str | None:
    """'1000230_2018-12-19.md' → '1000230'"""
    m = re.match(r"^(\d+)_", filename)
    return m.group(1) if m else None


def extract_company_id_uk(filename: str) -> str | None:
    """'Prod224_0050_00331602_20170630.md' → '00331602'"""
    m = re.search(r"_(\d{6,8})_\d{8}", filename)
    return m.group(1) if m else None


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tagged-dir", required=True,
                        help="Directory of tagged .md files to append stats to")
    parser.add_argument("--stats-dir", required=True,
                        help="Directory of <domain>.json stats files")
    parser.add_argument("--company-meta",
                        help="SEC company_meta.json (CIK→website)")
    parser.add_argument("--company-json-dir",
                        help="UK Companies House parsed JSON directory")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print counts without writing")
    args = parser.parse_args()

    if not args.company_meta and not args.company_json_dir:
        parser.error("Provide --company-meta (SEC) or --company-json-dir (UK)")

    is_sec = bool(args.company_meta)

    if is_sec:
        domain_map = load_sec_domain_map(args.company_meta)
        extract_id = extract_company_id_sec
    else:
        domain_map = load_uk_domain_map(args.company_json_dir)
        extract_id = extract_company_id_uk

    tagged_dir = Path(args.tagged_dir)
    stats_dir = Path(args.stats_dir)
    files = sorted(tagged_dir.glob("*.md"))

    appended = 0
    replaced = 0
    skipped_no_id = 0
    skipped_no_domain = 0
    skipped_no_stats = 0

    for f in files:
        text = f.read_text(encoding="utf-8")

        company_id = extract_id(f.name)
        if not company_id:
            skipped_no_id += 1
            continue

        domain = domain_map.get(company_id)
        if not domain:
            skipped_no_domain += 1
            continue

        stats_path = stats_dir / f"{domain}.json"
        if not stats_path.exists():
            skipped_no_stats += 1
            continue

        had_stats = "## Website Statistics" in text
        if had_stats:
            text = text[:text.index("\n\n## Website Statistics")]

        if args.dry_run:
            (replaced if had_stats else appended)
            replaced += had_stats
            appended += not had_stats
            continue

        stats = json.loads(stats_path.read_text())
        table = build_stats_table(stats)
        f.write_text(text + table, encoding="utf-8")
        replaced += had_stats
        appended += not had_stats

    print(f"Appended:         {appended:>6,}")
    print(f"Replaced:         {replaced:>6,}")
    print(f"No company ID:    {skipped_no_id:>6,}")
    print(f"No domain mapped: {skipped_no_domain:>6,}")
    print(f"No stats file:    {skipped_no_stats:>6,}")
    print(f"Total files:      {len(files):>6,}")


if __name__ == "__main__":
    main()
