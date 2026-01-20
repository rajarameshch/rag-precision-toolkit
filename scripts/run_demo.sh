#!/usr/bin/env bash
set -euo pipefail
python -m rag_precision_toolkit.cli run-demo --config examples/config.local.yaml
python -m rag_precision_toolkit.cli evaluate --qrels examples/qrels.json --runs out/run.json
