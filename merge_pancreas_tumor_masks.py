"""
合并胰腺CT的mask文件
文件夹A: label1=胰腺, label2=胰管, label3=结石
文件夹B: label1=肿瘤
合并后: label1=胰腺, label2=胰管, label3=结石, label4=肿瘤
重叠部分优先分配给肿瘤(label4)
"""

import os
import nibabel as nib
import numpy as np
from pathlib import Path
from tqdm import tqdm


def merge_masks(folder_a, folder_b, output_folder):
    """
    合并两个文件夹中的mask文件
    
    Args:
        folder_a: 包含胰腺、胰管、结石mask的文件夹
        folder_b: 包含肿瘤mask的文件夹
        output_folder: 输出文件夹
    """
    # 创建输出文件夹
    os.makedirs(output_folder, exist_ok=True)
    
    # 获取文件夹A中的所有.nii.gz文件
    folder_a_path = Path(folder_a)
    folder_b_path = Path(folder_b)
    
    mask_files_a = list(folder_a_path.glob("*.nii.gz"))
    
    print(f"文件夹A中找到 {len(mask_files_a)} 个mask文件")
    
    processed_count = 0
    skipped_count = 0
    
    for mask_file_a in tqdm(mask_files_a, desc="处理mask文件"):
        # 获取文件名（患者_检查日期.nii.gz）
        filename = mask_file_a.name
        
        # 在文件夹B中查找对应的文件
        mask_file_b = folder_b_path / filename
        
        try:
            # 读取文件夹A的mask
            nii_a = nib.load(str(mask_file_a))
            mask_a = nii_a.get_fdata().astype(np.uint8)
            
            # 创建新的合并mask，初始化为文件夹A的数据
            merged_mask = mask_a.copy()
            
            # 如果文件夹B中存在对应文件，读取并合并
            if mask_file_b.exists():
                nii_b = nib.load(str(mask_file_b))
                mask_b = nii_b.get_fdata().astype(np.uint8)
                
                # 检查尺寸是否匹配
                if mask_a.shape != mask_b.shape:
                    print(f"\n警告: {filename} 的尺寸不匹配")
                    print(f"  文件夹A: {mask_a.shape}")
                    print(f"  文件夹B: {mask_b.shape}")
                    skipped_count += 1
                    continue
                
                # 将文件夹B的肿瘤标签(label1)转换为label4
                # 先找出肿瘤的位置（mask_b中label为1的位置）
                tumor_mask = (mask_b == 1)
                
                # 在合并的mask中，将肿瘤位置设置为4
                # 这会覆盖掉原有的label（实现肿瘤优先）
                merged_mask[tumor_mask] = 4
                
                print(f"\n处理 {filename}:")
                print(f"  胰腺体素数 (label1): {np.sum(merged_mask == 1)}")
                print(f"  胰管体素数 (label2): {np.sum(merged_mask == 2)}")
                print(f"  结石体素数 (label3): {np.sum(merged_mask == 3)}")
                print(f"  肿瘤体素数 (label4): {np.sum(merged_mask == 4)}")
            else:
                # 如果文件夹B中没有对应文件，只使用文件夹A的数据
                print(f"\n注意: {filename} 在文件夹B中未找到，仅使用文件夹A的数据")
            
            # 保存合并后的mask
            output_path = Path(output_folder) / filename
            merged_nii = nib.Nifti1Image(merged_mask, nii_a.affine, nii_a.header)
            nib.save(merged_nii, str(output_path))
            
            processed_count += 1
            
        except Exception as e:
            print(f"\n错误: 处理 {filename} 时出错: {str(e)}")
            skipped_count += 1
            continue
    
    print(f"\n完成!")
    print(f"成功处理: {processed_count} 个文件")
    print(f"跳过: {skipped_count} 个文件")


def check_merged_mask(mask_file):
    """
    检查合并后的mask文件，显示每个label的统计信息
    
    Args:
        mask_file: mask文件路径
    """
    nii = nib.load(mask_file)
    mask = nii.get_fdata().astype(np.uint8)
    
    print(f"\n检查文件: {mask_file}")
    print(f"尺寸: {mask.shape}")
    print(f"唯一标签: {np.unique(mask)}")
    
    label_names = {
        0: "背景",
        1: "胰腺",
        2: "胰管",
        3: "结石",
        4: "肿瘤"
    }
    
    for label in np.unique(mask):
        count = np.sum(mask == label)
        name = label_names.get(label, f"未知label{label}")
        print(f"  {name} (label{label}): {count} 个体素")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="合并胰腺和肿瘤mask文件")
    parser.add_argument("--folder_a", type=str, required=True,
                        help="文件夹A路径（包含胰腺、胰管、结石mask）")
    parser.add_argument("--folder_b", type=str, required=True,
                        help="文件夹B路径（包含肿瘤mask）")
    parser.add_argument("--output", type=str, required=True,
                        help="输出文件夹路径")
    parser.add_argument("--check", type=str, default=None,
                        help="检查指定的合并后mask文件")
    
    args = parser.parse_args()
    
    if args.check:
        # 检查模式
        check_merged_mask(args.check)
    else:
        # 合并模式
        print("="*60)
        print("合并胰腺CT mask文件")
        print("="*60)
        print(f"文件夹A (胰腺/胰管/结石): {args.folder_a}")
        print(f"文件夹B (肿瘤): {args.folder_b}")
        print(f"输出文件夹: {args.output}")
        print("="*60)
        
        merge_masks(args.folder_a, args.folder_b, args.output)
        
        print("\n" + "="*60)
        print("提示: 可以使用 --check 参数检查合并后的文件")
        print("示例: python merge_pancreas_tumor_masks.py --check output/患者_日期.nii.gz")
        print("="*60)

