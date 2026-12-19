# Dataset024_tumor: PDAC CT segmentation

The study team manually confirmed that these are the weights of the January
2021 model used in the manuscript. This is a team attestation, not independent
verification of the original model lock or study measurements. Research only,
not for clinical decisions. The study team confirmed permission to publish
the code and inference weights. The weights are packaged separately.

## Training date and export history

- Original model training: **January 2021**, according to the study team's
  manual review. The team attributed the 2026-12-14 to 2026-12-15 timestamps
  in the previous logs to an incorrect system clock. The revised logs and
  checkpoint timestamps show January 2-3, 2021. These corrected dates are
  not independent evidence of when the model was locked.
- The release contains inference-only exports of the five final checkpoints.
  The network tensors match both the original and date-corrected exports.
  The release hashes differ from the training files because training state
  and logs are excluded. The release manifest covers the inference files.
- The current export identifies nnU-Net v2. The earlier export documentation
  specified v2.5.1, [released in July 2024](https://pypi.org/project/nnunetv2/2.5.1/).
  Fold debug files report PyTorch 2.13.0+cu130. These versions describe the
  available files, not a verified January 2021 training environment. The
  export history still requires documentation.

## Evidence from the available export

- All five fold logs reach epoch 999.
- Input: one CT channel. The tumor label is 1. This inference package
  omits training sample counts and internal cross-validation scores.
- There were 81 exact identifier matches and 84 after removing leading zeros
  (83 upfront surgery, 1 neoadjuvant). The study team manually checked all 84
  matches and confirmed different examination dates in each pair. Different
  dates alone do not establish patient-level independence.
- Architecture: six-stage PlainConvUNet, nnUNetTrainer, nnUNetPlans,
  3d_fullres. SimpleITKIO, CTNormalization, target spacing (z,y,x)
  0.800/0.677/0.677 mm, patch 96 x 160 x 160. These are network settings,
  not the CT acquisition parameters.
- Inference: five final checkpoints, default mirroring, keep the largest
  connected tumor component. Internal cross-validation does not establish
  the accuracy of unedited masks in the clinical study cohort.
- [SHA-256 inventory](weights.sha256) and [portable settings](inference_information.json).

## Unresolved provenance

The claimed January 2021 lock, 28,045 examinations, 11 source centers,
patient-level partitioning, annotation review and exclusion of study centers
have not been verified for these files. Training phase and acquisition details
are not established. The automated outputs have not been linked to the final
reviewed masks or the recorded study volumes.

## Runtime checks

The proposed environment targets Python 3.11 and PyTorch 2.4.0+cu121 and has
not been validated as a complete installation. A separate GPU smoke test used
Python 3.11.15, nnunetv2 2.5.1, dynamic-network-architectures 0.3.1, PyTorch
2.11.0+cu128, NumPy 2.4.6 and SimpleITK 2.5.5 with trusted local checkpoints
and legacy deserialization. The synthetic CT produced an empty mask. A separate
connected-component test retained 27 of 28 foreground voxels. Neither test
establishes clinical accuracy or equivalence to a historical model.

## Software registration

The study team confirmed that the January 2021 PDAC segmentation model was
incorporated into software for automated quantification of pancreatic tumors
(V1.0), registered in China on 2024-09-18 under **2024SR1384229**. The
registration identifies the software, not an individual checkpoint. It does
not grant permission to distribute the code or weights.

A [pancreatic neuroendocrine tumor study](https://doi.org/10.1186/s13244-026-02250-3)
cites the same registration for nnMamba V1.0. This does not establish that
the two studies used the same architecture or weights. The PDAC export
specifies PlainConvUNet.

## Related patent records

Claim 1 of [CN118380136B](https://patents.google.com/patent/CN118380136B/zh)
includes CT tumor and vessel segmentation for peripancreatic neural invasion.
Claim 1 of [CN121053462B](https://patents.google.com/patent/CN121053462B/zh)
uses CT tumor masks for neuroendocrine tumor grading. The published application
[CN121053463A](https://patents.google.com/patent/CN121053463A/zh) describes
Mamba U-Net segmentation and volume features for cystic pancreatic tumors.
These records do not establish identity with the PDAC weights, coverage of
this implementation, or permission to distribute weights or code.
