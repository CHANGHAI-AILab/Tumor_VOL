#!/usr/bin/env bash
# Automated segmentation only. Neither output is a radiologist-reviewed mask.
set -euo pipefail
umask 077
input=${1:?expected CT directory and new output directory}
out=${2:?expected new output directory}
: "${nnUNet_results:?set nnUNet_results to the parent of Dataset024_tumor}"
here=$(cd "$(dirname "$0")" && pwd)
model="$nnUNet_results/Dataset024_tumor/nnUNetTrainer__nnUNetPlans__3d_fullres"
pp="$model/crossval_results_folds_0_1_2_3_4"

shopt -s nullglob
cases=("$input"/*.nii.gz)
if (( ${#cases[@]} == 0 )); then echo 'No input CTs.' >&2; exit 1; fi
for ct in "${cases[@]}"; do
    [[ -f $ct && ${ct##*/} == ?*_0000.nii.gz ]] || {
        echo 'Use a CT-only folder with one <case>_0000.nii.gz per case.' >&2; exit 1;
    }
done
python "$here/../tools/verify_weights.py" "$nnUNet_results"
mkdir -- "$out"
nnUNetv2_predict -d Dataset024_tumor -i "$input" -o "$out/raw" \
    -f 0 1 2 3 4 -tr nnUNetTrainer -c 3d_fullres -p nnUNetPlans \
    -chk checkpoint_final.pth -device "${DEVICE:-cuda}" -npp 1 -nps 1
nnUNetv2_apply_postprocessing -i "$out/raw" -o "$out/masks" \
    -pp_pkl_file "$pp/postprocessing.pkl" -plans_json "$model/plans.json" \
    -dataset_json "$model/dataset.json" -np 1
for ct in "${cases[@]}"; do
    name=${ct##*/}
    [[ -s "$out/masks/${name%_0000.nii.gz}.nii.gz" ]] || {
        echo 'Missing postprocessed mask.' >&2; exit 1;
    }
done
python "$here/measure_masks.py" --masks "$out/masks" --label 1 --out "$out/measurements.csv"
