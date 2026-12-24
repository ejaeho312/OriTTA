#!/usr/bin/env bash
# Download the ImageNet anchors into anchors/ and verify all checksums.
set -euo pipefail
cd "$(dirname "$0")/.."
URL=https://huggingface.co/datasets/hjaeho/oritta-anchors/resolve/main
for f in anchors_imagenetc_ceonly_pc1.pt anchors_imagenetc_vit_ceonly_pc1.pt; do
  [ -f "anchors/$f" ] || curl -L --fail -o "anchors/$f" "$URL/$f"
done
(cd anchors && sha256sum -c SHA256SUMS)
