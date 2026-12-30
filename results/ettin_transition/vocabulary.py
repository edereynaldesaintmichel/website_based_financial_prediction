"""Rebuild the target selector's ID-to-piece lookup from the donor tokenizer."""

import argparse
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    raw = json.dumps(
        [tokenizer.decode([i]) for i in range(50368)], ensure_ascii=False
    ).encode()
    if (
        hashlib.sha256(raw).hexdigest()
        != "f2ae7f4d04b6df5b42d5cfe9f7fdb33bb0f517daebffcb3ed37a9a2bafe9daa5"
    ):
        raise ValueError("Unexpected donor tokenizer or decoding")
    Path(__file__).with_name("vocab.json").write_bytes(raw)


if __name__ == "__main__":
    main()
