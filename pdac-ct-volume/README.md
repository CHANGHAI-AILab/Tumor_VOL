# PDAC CT volume: automated segmentation and measurement

The study team has confirmed permission to publish the code and inference
weights of the January 2021 manuscript model. See `LICENSE` for the status
of downstream use and redistribution terms. This workflow
segments new CTs and measures the automated masks. It does not reproduce
manual review or historical study results. No clinical data, reference masks
or individual measurements are distributed here. Download the separate
inference weights from [GitHub Releases](https://github.com/CHANGHAI-AILab/Tumor_VOL/releases).
See the [model card](configs/model_card.md) for provenance and limitations.

## Synthetic example without weights

Run from `pdac-ct-volume/` in Bash. The environment file specifies a proposed
CUDA 12.1 target, not a reconstruction of the training environment.

```bash
conda env create -f environment.yml
conda activate pdac-ct-volume
python -m pytest -q tests
work=$(mktemp -d)
python scripts/make_synthetic_case.py --out "$work/demo"
python scripts/measure_masks.py --masks "$work/demo/reference" --label 1 --out "$work/reference.csv"
```

The **reference** ellipsoid measures 15.0685 cm^3 and 4.0624 cm (voxel
corners). The artificial CT is not a clinical phantom. The model returned
an empty mask for this input in a GPU smoke test. That tests execution only.

## Model weights and inference

Use the matching `pdac-ct-volume-code.zip` and `pdac-ct-volume-weights.zip`
from the same release. Only use trusted
artifacts: checkpoints and pickle files can execute code. Verify the manifest
against a trusted source before use. A digest does not establish provenance.

Extract the code archive and run the examples from `pdac-ct-volume`.
Extract the separate weights archive outside the code directory. It contains
only the eight inference files below. Do not commit weights to Git.

```text
<results>/Dataset024_tumor/nnUNetTrainer__nnUNetPlans__3d_fullres/
    dataset.json
    plans.json
    crossval_results_folds_0_1_2_3_4/postprocessing.pkl
    fold_0/checkpoint_final.pth
    fold_1/checkpoint_final.pth
    fold_2/checkpoint_final.pth
    fold_3/checkpoint_final.pth
    fold_4/checkpoint_final.pth
```

The [manifest](configs/weights.sha256) is relative to the trainer directory.
The release manifest is specific to the inference export. Training logs,
optimizer state and validation data are not included. Use the `results`
directory from the extracted archive, not a training directory.

```bash
export nnUNet_results=/path/to/results
python tools/verify_weights.py "$nnUNet_results"
bash scripts/run_inference.sh "$work/demo/ct" "$work/prediction"
```

Use an absolute results root and a new output directory outside the project.
The wrapper verifies the eight files, predicts with folds 0-4, applies the
stored postprocessing and measures label 1. Default device: CUDA; `DEVICE=cpu`
selects CPU. Outputs: `raw/`, `masks/` and `measurements.csv`. Keep all
outputs private, including logs and generated JSON. Review the masks and
warnings; `empty_mask` is not evidence of absence of disease.

## From a DICOM series

For the manuscript protocol, an imaging specialist must select a single
pancreatic parenchymal (late arterial, typically 35-45 s after contrast)
series with 1 mm reconstruction thickness and 1 mm interval. Do not substitute
portal venous or delayed images. Confirm phase, reconstruction and HU values
against the acquisition record. The model's training phase is unverified.

Use only authorized, already de-identified conventional single-frame CT
slices in one directory. Conversion is not de-identification or phase
detection. The converter uses GDCM series ordering and SimpleITK intensity
scaling, checks slice positions, thickness and interval, and writes a float
NIfTI without resampling. Inspect geometry and intensities before inference.

```bash
python scripts/dicom_to_nifti.py /path/to/one_series "$work/ct/caseA_0000.nii.gz"
bash scripts/run_inference.sh "$work/ct" "$work/automated"
```

For preconverted CTs, supply one `<case>_0000.nii.gz` per case in a CT-only
directory. Never use hospital identifiers as case names.

## Reviewed masks and agreement

Keep manually reviewed versions separate. Use masks on the same grid as the
CT and matching filenames for reference and test masks. Check pair counts.

```bash
python scripts/measure_masks.py --masks "$work/reviewed" --label 1 --out "$work/reviewed.csv"
python scripts/overlap.py --ref "$work/manual" --test "$work/reviewed" --label 1 --out "$work/overlap.csv"
python scripts/agreement.py --csv "$work/paired.csv" --a reader1_cm3 --b reader2_cm3
```

`volume_cm3` is the selected voxel count times the absolute determinant of
the direction matrix scaled by spacing in mm, divided by 1000. No mask
resampling is performed. `max_axial_diameter_cm` is the largest slice-wise
Feret diameter of voxel corners projected onto the axial plane. It is not a
reader caliper measurement. Check the slice index, spacing and warnings.

## Release controls

Run `python tools/check_no_data.py` from `pdac-ct-volume/`. In a Git clone,
run `python tools/check_no_data.py --staged` there to check staged changes
within this directory. Automated checks do not replace manual review.
Citation details and downstream licensing terms have not been finalized.
