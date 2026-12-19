import numpy as np
import pytest
import SimpleITK as sitk

from scripts.dicom_to_nifti import convert
from tools import verify_weights as weights


def series(folder, interval):
    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    for i in range(3):
        image = sitk.GetImageFromArray(np.full((8, 9), i * 100 - 50, np.int16))
        image.SetSpacing((.7, .8))
        image.SetMetaData('0008|0060', 'CT')
        image.SetMetaData('0020|000d', '2.25.100')
        image.SetMetaData('0020|000e', '2.25.101')
        image.SetMetaData('0020|0037', r'1\0\0\0\1\0')
        image.SetMetaData('0020|0032', '\\'.join(('0', '0', str(i * interval))))
        image.SetMetaData('0018|0050', '1')
        writer.SetFileName(str(folder / f'slice{3-i}.dcm'))
        writer.Execute(image)


def test_dicom_conversion(tmp_path):
    series(tmp_path, 1)
    path = tmp_path / 'ct' / 'test_0000.nii.gz'
    convert(tmp_path, path)
    image = sitk.ReadImage(str(path))
    assert image.GetSize() == (9, 8, 3)
    assert np.allclose(image.GetSpacing(), (.7, .8, 1))
    assert np.array_equal(sitk.GetArrayViewFromImage(image)[:, 0, 0], [-50, 50, 150])
    with pytest.raises(ValueError, match='new'):
        convert(tmp_path, path)


def test_wrong_interval(tmp_path):
    series(tmp_path, 2)
    with pytest.raises(ValueError, match='interval'):
        convert(tmp_path, tmp_path / 'test_0000.nii.gz')


def test_manifest(tmp_path, monkeypatch):
    for name in weights.REQUIRED + weights.ARCHIVE:
        path = tmp_path / weights.MODEL / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'synthetic')
    manifest = tmp_path / 'test.sha256'
    manifest.write_text(''.join(f'{h}  {n}\n' for n, h in weights.checksums(tmp_path, True)))
    monkeypatch.setattr(weights, 'MANIFEST', manifest)
    weights.verify(tmp_path, full=True)
    (tmp_path / weights.MODEL / weights.ARCHIVE[0]).unlink()
    weights.verify(tmp_path)
    with pytest.raises(SystemExit, match='Missing'):
        weights.verify(tmp_path, full=True)
    manifest.write_text(''.join(f'{h}  {n}\n' for n, h in weights.checksums(tmp_path, False)))
    weights.verify(tmp_path)
    with pytest.raises(SystemExit, match='Inference-only'):
        weights.verify(tmp_path, full=True)
    original = manifest.read_text()
    for broken in (original.split('\n', 1)[1], original + original):
        manifest.write_text(broken)
        with pytest.raises(SystemExit, match='Invalid'):
            weights.verify(tmp_path)
    manifest.write_text(original)
    (tmp_path / weights.MODEL / weights.REQUIRED[-1]).write_bytes(b'changed')
    with pytest.raises(SystemExit, match='mismatch'):
        weights.verify(tmp_path)
