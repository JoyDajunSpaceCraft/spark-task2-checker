#!/usr/bin/env bash
# Download the two public, human-labelled data sets from their authors' repositories.
# Usage: bash training/download_data.sh [target_dir]     (default: data/raw)
set -euo pipefail
OUT="${1:-data/raw}"
mkdir -p "$OUT/scifact" "$OUT/healthver"

# SciFact (claims: CC BY 4.0; abstracts: ODC-By 1.0) - https://github.com/allenai/scifact
curl -fsSL -o "$OUT/scifact/data.tar.gz" https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz
tar -xzf "$OUT/scifact/data.tar.gz" -C "$OUT/scifact" --strip-components=1 data/claims_train.jsonl data/claims_dev.jsonl data/corpus.jsonl
rm "$OUT/scifact/data.tar.gz"

# HealthVer (CC BY 4.0) - https://github.com/sarrouti/HealthVer
for s in train dev test; do
  curl -fsSL -o "$OUT/healthver/healthver_$s.csv" "https://raw.githubusercontent.com/sarrouti/HealthVer/master/data/healthver_$s.csv"
done
ls -l "$OUT/scifact" "$OUT/healthver"
