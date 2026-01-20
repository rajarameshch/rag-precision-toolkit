from __future__ import annotations
import sys, yaml
from pathlib import Path

REQUIRED_TOP = ["data", "chunking", "embeddings", "retrieval", "rerank"]

def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/validate_config.py <config.yaml>")
        raise SystemExit(2)
    cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
    for k in REQUIRED_TOP:
        if k not in cfg:
            raise ValueError(f"Missing required config section: {k}")
    print("Config OK")

if __name__ == "__main__":
    main()
