#!/usr/bin/env bash
# Runs every CaMCheX experiment for the MIMIC-CXR reproduction, one JSON per run.
#
# Usage (from anywhere):
#   ROOT=/path/to/mimic-cxr-subset CACHE=/path/to/private/cache \
#       bash examples/camchex_mimic_cxr/run_all.sh
#
# Settings (environment variables):
#   ROOT     required. MIMIC-CXR-JPG folder made by make_subset.py.
#   CACHE    required. Private folder for PyHealth's processed cache.
#   OUT      where JSON results and logs go. Default: ./camchex_results
#   SEEDS    seeds to run. Default: "0 1 2" (the paper averages 3 seeds).
#   TIERS    which experiments. Default: "main uones".
#              main  = single_view, multi_view, multi_view_dropout (U-Zeros)
#              uones = multi_view trained and scored with U-Ones labels
#   QUICK=1  one short epoch per run, to check timing before the real runs.
#   EXTRA    extra flags for the example, e.g. "--image-size 256 --max-train 5000".
#   PRETRAINED=0  start from random weights instead of ImageNet (testing only).
#
# A run whose JSON already exists is skipped, so rerun the same command after
# a disconnect to continue. Delete a JSON to redo that run.
#
# The JSON files hold only settings, counts and aggregate scores. They are the
# only files to share. Never share anything under ROOT or CACHE.

set -euo pipefail

: "${ROOT:?Set ROOT to the MIMIC-CXR-JPG subset folder}"
: "${CACHE:?Set CACHE to a private cache folder}"
OUT="${OUT:-$PWD/camchex_results}"
SEEDS="${SEEDS:-0 1 2}"
TIERS="${TIERS:-main uones}"
EXTRA="${EXTRA:-}"
PYTHON="${PYTHON:-python}"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"

COMMON=(--root "$ROOT" --cache-dir "$CACHE")
if [[ "${PRETRAINED:-1}" == "1" ]]; then
    COMMON+=(--pretrained)  # ImageNet weights, as in our proposal
fi
if [[ "${QUICK:-0}" == "1" ]]; then
    COMMON+=(--epochs 1 --steps-per-epoch 20)
    OUT="$OUT/quick"
    mkdir -p "$OUT"
    echo "QUICK mode: timing check only. Do not report these numbers."
fi

run() {
    local name="$1"
    shift
    local json="$OUT/$name.json"
    if [[ -f "$json" ]]; then
        echo "skip $name (found $json)"
        return
    fi
    echo "=== $name  ($(date '+%H:%M:%S'))"
    local start=$SECONDS
    # shellcheck disable=SC2086
    (cd "$REPO" && "$PYTHON" -m examples.mimic4_cxr_study_classification_camchex \
        "${COMMON[@]}" "$@" $EXTRA --output-json "$json.partial") \
        2>&1 | tee "$OUT/$name.log"
    mv "$json.partial" "$json"
    echo "=== $name done in $(( (SECONDS - start) / 60 )) min"
}

for seed in $SEEDS; do
    for tier in $TIERS; do
        case "$tier" in
            main)
                run "main_seed$seed" --seed "$seed"
                ;;
            uones)
                run "uones_seed$seed" --seed "$seed" \
                    --models multi_view --uncertain-as-positive
                ;;
            *)
                echo "Unknown tier: $tier" >&2
                exit 1
                ;;
        esac
    done
done

echo
echo "All runs finished. Results: $OUT"
echo "Send the *.json files in that folder (nothing else) to the team."
