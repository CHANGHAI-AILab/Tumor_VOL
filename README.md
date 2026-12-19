# Tumor_VOL

The [PDAC CT volume workflow](pdac-ct-volume/README.md) segments pancreatic
ductal adenocarcinoma on CT with a five-fold nnU-Net v2 ensemble. It measures
tumor volume in cm³ and maximum axial diameter in cm from the resulting masks.

## Getting started

1. Open the [release downloads](https://github.com/CHANGHAI-AILab/Tumor_VOL/releases).
   Download `pdac-ct-volume-code.zip`, `pdac-ct-volume-weights.zip` and
   `SHA256SUMS.txt` from the same release. The weights are separate from the
   Git repository. The synthetic measurement example needs only the code.
2. In a Bash shell with Conda installed, verify and extract the files in a
   new directory, then run the checks below.

```bash
sha256sum -c SHA256SUMS.txt
unzip pdac-ct-volume-code.zip
unzip pdac-ct-volume-weights.zip
export nnUNet_results="$PWD/results"
cd pdac-ct-volume
conda env create -f environment.yml
conda activate pdac-ct-volume
python tools/verify_weights.py "$nnUNet_results"
python -m pytest -q tests
```

Follow the [input and inference instructions](pdac-ct-volume/README.md#model-weights-and-inference)
for CT series selection, segmentation, postprocessing and measurement. The
workflow uses the pinned dependencies in `pdac-ct-volume/environment.yml`.
The existing top-level nnU-Net source directories and utilities are separate.

## Research scope

The workflow generates automated masks for review. It does not reproduce
historical reader edits or the study's final measurements. The study team
identified the model as a component of software registered under 2024SR1384229.
The release version identifies this inference package only. See the
[model card](pdac-ct-volume/configs/model_card.md) for the team's account
of model history, limitations of the available evidence and runtime checks.

No clinical images, patient records or reviewed masks accompany the package.
Use only trusted model files and authorized, de-identified inputs. This is a
research workflow and is unsuitable for clinical decisions. See the
[publication notice](pdac-ct-volume/LICENSE) for the status of use and
redistribution terms.
