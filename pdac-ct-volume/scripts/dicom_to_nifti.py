"""Convert one preselected, de-identified CT series without resampling."""
import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def convert(source, output):
    if output.exists() or not output.name.endswith('_0000.nii.gz'):
        raise ValueError('Specify a new <case>_0000.nii.gz file')
    reader = sitk.ImageSeriesReader()
    series = reader.GetGDCMSeriesIDs(str(source))
    if len(series) != 1:
        raise ValueError('Provide exactly one preselected CT series')
    files = reader.GetGDCMSeriesFileNames(str(source), series[0])
    if len(files) < 2:
        raise ValueError('Expected multiple single-frame CT slices')
    reader.SetFileNames(files)
    reader.MetaDataDictionaryArrayUpdateOn()
    reader.SetOutputPixelType(sitk.sitkFloat32)
    image = reader.Execute()
    if image.GetDimension() != 3 or image.GetSize()[2] != len(files):
        raise ValueError('Expected one 3D stack')
    for i in range(len(files)):
        if reader.GetMetaData(i, '0008|0060').strip() != 'CT':
            raise ValueError('Expected CT modality')
        thickness = float(reader.GetMetaData(i, '0018|0050'))
        position = np.fromstring(reader.GetMetaData(i, '0020|0032'), sep='\\')
        expected = image.TransformIndexToPhysicalPoint((0, 0, i))
        if not np.isclose(thickness, 1, atol=.01) or not np.isclose(image.GetSpacing()[2], 1, atol=.01):
            raise ValueError('Expected 1 mm thickness and interval; check reconstruction')
        if position.size != 3 or not np.allclose(position, expected, atol=.01, rtol=0):
            raise ValueError('Irregular or tilted slice stack; check source geometry')
    clean = sitk.GetImageFromArray(sitk.GetArrayViewFromImage(image))
    clean.CopyInformation(image)
    output.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(clean, str(output))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    convert(args.source, args.output)
