#!/usr/bin/env python3
"""
测试胰腺和肿瘤mask合并脚本

此脚本可以帮助你快速验证mask合并功能
"""

import os
import numpy as np
import nibabel as nib
from pathlib import Path

def create_test_data(base_dir="test_merge_data"):
    """
    创建测试数据
    
    Args:
        base_dir: 基础目录
    """
    print("创建测试数据...")
    
    # 创建目录
    folder_a = os.path.join(base_dir, "p_matched_nii_files_pst")
    folder_b = os.path.join(base_dir, "p_matched_nii_files_tumor")
    output = os.path.join(base_dir, "output")
    
    os.makedirs(folder_a, exist_ok=True)
    os.makedirs(folder_b, exist_ok=True)
    os.makedirs(output, exist_ok=True)
    
    # 创建测试mask数据 (64x64x64)
    shape = (64, 64, 64)
    affine = np.eye(4)
    
    # 患者列表
    patients = [i.split('.')[0] for i in os.listdir('p_matched_nii_files_pst')]
    
    for patient_id in patients:
        # 创建胰腺mask (文件夹A)
        # Label 1: 胰腺 (中心区域)
        # Label 2: 胰管 (细长区域)
        # Label 3: 结石 (小区域)
        pancreas_mask = np.zeros(shape, dtype=np.uint8)
        
        # 胰腺 (label=1): 中心大区域
        pancreas_mask[20:44, 20:44, 20:44] = 1
        
        # 胰管 (label=2): 中心细长区域
        pancreas_mask[30:34, 30:34, 20:44] = 2
        
        # 结石 (label=3): 小区域
        pancreas_mask[25:28, 25:28, 25:28] = 3
        
        # 保存胰腺mask
        pancreas_path = os.path.join(folder_a, f"{patient_id}.nii.gz")
        pancreas_img = nib.Nifti1Image(pancreas_mask, affine)
        nib.save(pancreas_img, pancreas_path)
        print(f"  创建: {pancreas_path}")
        
        # 为前两个患者创建肿瘤mask (文件夹B)
        # 第三个患者没有肿瘤mask
    
    print(f"\n测试数据已创建在: {base_dir}")
    print(f"  文件夹A: {folder_a} (3个患者)")
    print(f"  文件夹B: {folder_b} (2个患者)")
    print()
    
    return folder_a, folder_b, output


def verify_merged_masks(output_dir):
    """
    验证合并后的mask
    
    Args:
        output_dir: 输出目录
    """
    print("="*60)
    print("验证合并结果...")
    print("="*60)
    
    output_files = list(Path(output_dir).glob("*.nii.gz"))
    
    if len(output_files) == 0:
        print("错误: 输出目录中没有文件!")
        return
    
    print(f"找到 {len(output_files)} 个输出文件\n")
    
    for output_file in sorted(output_files):
        print(f"文件: {output_file.name}")
        
        # 加载mask
        img = nib.load(str(output_file))
        data = img.get_fdata()
        
        # 统计标签
        unique, counts = np.unique(data, return_counts=True)
        label_dict = dict(zip(unique, counts))
        
        print(f"  形状: {data.shape}")
        print(f"  标签统计:")
        print(f"    背景 (0): {label_dict.get(0, 0):,} 体素")
        print(f"    胰腺 (1): {label_dict.get(1, 0):,} 体素")
        print(f"    胰管 (2): {label_dict.get(2, 0):,} 体素")
        print(f"    结石 (3): {label_dict.get(3, 0):,} 体素")
        print(f"    肿瘤 (4): {label_dict.get(4, 0):,} 体素")
        
        # 检查是否符合预期
        has_tumor = label_dict.get(4, 0) > 0
        if has_tumor:
            print(f"  ✓ 成功合并肿瘤标签")
        else:
            print(f"  - 无肿瘤标签 (可能该患者没有肿瘤mask)")
        
        print()
    
    print("="*60)
    print("验证完成!")
    print("="*60)


def main():
    """主函数"""
    import subprocess
    import sys
    
    print("="*60)
    print("胰腺和肿瘤Mask合并测试")
    print("="*60)
    print()
    
    # 创建测试数据
    folder_a, folder_b, output = create_test_data()
    
    # 运行合并脚本
    print("运行合并脚本...")
    print("="*60)
    
    cmd = [
        sys.executable,
        "merge_pancreas_tumor_masks.py",
        "--folder_a", folder_a,
        "--folder_b", folder_b,
        "--output", output
    ]
    
    result = subprocess.run(cmd, capture_output=False)
    
    if result.returncode != 0:
        print("\n错误: 合并脚本执行失败!")
        return
    
    # 验证结果
    print()
    verify_merged_masks(output)
    
    # 提示用户
    print("\n测试数据位置:")
    print(f"  文件夹A: {folder_a}")
    print(f"  文件夹B: {folder_b}")
    print(f"  输出: {output}")
    print("\n你可以使用ITK-SNAP或3D Slicer查看这些mask文件")


if __name__ == "__main__":
    main()

