#!/bin/bash

if [ $# -lt 2 ] || [ $# -gt 3 ]; then
    echo "Usage: $0 <raw_input_directory> <output_directory> [num_workers]"
    exit 1
fi

export FSLOUTPUTTYPE=NIFTI

RAW_DIR="${1%/}"
BASE_OUT_DIR="${2%/}"
N_WORKERS="${3:-3}"   # Default: 3 workers

BET_DIR="$BASE_OUT_DIR/bet"
AFFINE_DIR="$BASE_OUT_DIR/affine_bet"
TRANSF_DIR="$BASE_OUT_DIR/transforms"
WARPED_DIR="$BASE_OUT_DIR/warped_bet"

mkdir -p "$BET_DIR" "$AFFINE_DIR" "$TRANSF_DIR" "$WARPED_DIR"

REF_BRAIN="${FSLDIR}/data/standard/MNI152_T1_2mm_brain"

process_subject() {
    local raw_f="$1"
    local base
    base=$(basename "$raw_f")

    local BET_OUT="$BET_DIR/bet_${base}"
    local AFFINE_MAT="$TRANSF_DIR/bet_${base}_affine_transf.mat"
    local AFFINE_OUT="$AFFINE_DIR/affine_bet_${base}"
    local TMP_CLAMPED="$TRANSF_DIR/tmp_clamped_${base}"
    local NONLINEAR_COEF="$TRANSF_DIR/bet_${base}_nonlinear_transf.nii"
    local WARPED_OUT="$WARPED_DIR/warped_bet_${base}"

    echo "[START] $base"

    # 1. BET (reuse existing output if already present, otherwise compute it)
    if [ ! -s "$BET_OUT" ]; then
        bet "$raw_f" "$BET_OUT" -B -f 0.3 -g -0.05
    fi

    # 2. FLIRT
    if [ ! -s "$AFFINE_MAT" ] || [ ! -s "$AFFINE_OUT" ]; then
        flirt -ref "$REF_BRAIN" \
              -in "$BET_OUT" \
              -omat "$AFFINE_MAT" \
              -out "$AFFINE_OUT" \
              -dof 12
    fi

    # 3. Clip outliers at the 99th percentile
    local P99
    P99=$(fslstats "$raw_f" -P 99 | tr -d '[:space:]')
    fslmaths "$raw_f" -sub "$P99" -uthr 0 -add "$P99" "$TMP_CLAMPED"

    # 4. FNIRT
    fnirt --in="$TMP_CLAMPED" \
          --aff="$AFFINE_MAT" \
          --cout="$NONLINEAR_COEF" \
          --config=T1_2_MNI152_2mm \
          --warpres=16,16,16 \
          --lambda=400,200,150,100,80,60

    rm -f "$TMP_CLAMPED"

    # 5. APPLYWARP (trilinear interpolation)
    applywarp --ref="$REF_BRAIN" \
              --in="$BET_OUT" \
              --warp="$NONLINEAR_COEF" \
              --out="$WARPED_OUT" \
              --interp=trilinear

    echo "[DONE]  $base"
}

FILES=("$RAW_DIR"/*.nii)
echo "Starting pipeline on ${#FILES[@]} files with $N_WORKERS parallel workers..."
SECONDS=0

for raw_f in "${FILES[@]}"; do
    [ -e "$raw_f" ] || continue

    # Wait for a free worker slot
    while [ "$(jobs -rp | wc -l)" -ge "$N_WORKERS" ]; do
        sleep 0.5
    done

    process_subject "$raw_f" &
done

# Wait for all workers to finish
wait

echo "Pipeline completed in $SECONDS seconds. Output saved in: $WARPED_DIR"