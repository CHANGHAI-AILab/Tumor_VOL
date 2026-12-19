"""Verify model files without loading any serialized objects."""
import argparse
import hashlib
from pathlib import Path

MODEL = Path('Dataset024_tumor/nnUNetTrainer__nnUNetPlans__3d_fullres')
MANIFEST = Path(__file__).resolve().parents[1] / 'configs/weights.sha256'
CV = 'crossval_results_folds_0_1_2_3_4'
REQUIRED = ['dataset.json', 'plans.json', f'{CV}/postprocessing.pkl'] + [
    f'fold_{i}/checkpoint_final.pth' for i in range(5)]
ARCHIVE = [f'{CV}/{name}.json' for name in ('dataset', 'plans', 'postprocessing')] + [
    f'fold_{i}/checkpoint_best.pth' for i in range(5)]


def checksums(root, full):
    for relative in REQUIRED + (ARCHIVE if full else []):
        file = root / MODEL / relative
        if not file.is_file():
            raise SystemExit(f'Missing model file: {relative}')
        with file.open('rb') as stream:
            yield relative, hashlib.file_digest(stream, 'sha256').hexdigest()


def verify(root, full=False):
    entries = MANIFEST.read_text(encoding='ascii').splitlines()
    expected = dict(line.split('  ')[::-1] for line in entries)
    if len(entries) != len(expected) or set(expected) not in (set(REQUIRED), set(REQUIRED + ARCHIVE)):
        raise SystemExit('Invalid model manifest')
    if full and len(expected) == len(REQUIRED):
        raise SystemExit('Inference-only manifest: omit --full')
    for relative, digest in checksums(root, full):
        if expected[relative] != digest:
            raise SystemExit(f'SHA-256 mismatch: {relative}')
    print(f'Verified {16 if full else 8} model files.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results_root', type=Path)
    parser.add_argument('--full', action='store_true', help='include archival files')
    args = parser.parse_args()
    verify(args.results_root, args.full)
