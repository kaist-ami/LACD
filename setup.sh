#!/usr/bin/env bash
# Install one backbone and apply the LA-CD changes to a pinned ScaLR checkout.
set -euo pipefail
cd "$(dirname "$0")"

case "${1:-dinov2}" in
    dinov2) env=lacd-train; dir=experiments ;;
    dinov3) env=lacd-dinov3; dir=dinov3 ;;
    *) echo "Usage: bash setup.sh [dinov2|dinov3]" >&2; exit 2 ;;
esac
if [[ -e "$dir/ScaLR" ]]; then
    echo "Expected a fresh checkout without $dir/ScaLR" >&2
    exit 1
fi
conda env create -n "$env" -f experiments/environment.yml
run=(conda run --no-capture-output -n "$env")
"${run[@]}" python -m pip check
git clone https://github.com/valeoai/ScaLR.git "$dir/ScaLR"
git -C "$dir/ScaLR" switch --detach 044bde447a4b2f2a82d3bab9f05a1eae3dec3e46
git -C "$dir/ScaLR" apply "$PWD/experiments/lacd.patch"
if [[ "$dir" == dinov3 ]]; then
    git clone https://github.com/facebookresearch/dinov3.git dinov3/dinov3
    git -C dinov3/dinov3 switch --detach ffb4bb89c6558ca3244655c25a3955d01788b732
    "${run[@]}" python -m unittest discover -s dinov3
else
    "${run[@]}" python experiments/ScaLR/distill.py --help
    "${run[@]}" python evaluation/test_scores.py
fi
echo "Ready: conda activate $env"
