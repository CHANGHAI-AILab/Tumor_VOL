import pandas as pd
import os
import shutil
import glob

def organize_data_by_conclusion():
    """
    Organize CT images and masks by conclusion type (1 or 2) from Excel file.
    """
    # File paths
    excel_file = r"D:\20251015_lwb\新辅矛盾原始数据(1).xlsx"
    ct_dir = r"E:\lwb\p_matched_nii_files"
    seg_dir = r"E:\lwb\p_matched_nii_files_pst_tumor"
    
    # Output directories
    output_base = r"D:\20251015_lwb\organized_data"
    conclusion1_dir = os.path.join(output_base, "1")
    conclusion2_dir = os.path.join(output_base, "2")
    
    # Create output directories
    os.makedirs(os.path.join(conclusion1_dir, "image"), exist_ok=True)
    os.makedirs(os.path.join(conclusion1_dir, "mask"), exist_ok=True)
    os.makedirs(os.path.join(conclusion2_dir, "image"), exist_ok=True)
    os.makedirs(os.path.join(conclusion2_dir, "mask"), exist_ok=True)
    
    print("="*60)
    print("DATA ORGANIZATION BY CONCLUSION TYPE")
    print("="*60)
    
    # Read Excel file and filter IDs
    print("Reading Excel file to filter patient IDs...")
    try:
        df = pd.read_excel(excel_file)
        print(f"Excel file loaded successfully. Total rows: {len(df)}")
        print(f"Columns: {df.columns.tolist()}")
        
        # Filter rows where '结论相反' is 1 or 2
        filtered_df = df[df['结论相反'].isin([1, 2])]
        print(f"Filtered {len(filtered_df)} rows where '结论相反' = 1 or 2")
        
        # Create mapping of ID to conclusion type
        id_to_conclusion = dict(zip(filtered_df['ID'].astype(str), filtered_df['结论相反']))
        target_ids = list(id_to_conclusion.keys())
        print(f"Target IDs: {target_ids}")
        print(f"ID to conclusion mapping: {id_to_conclusion}")
        
    except Exception as e:
        print(f"Error reading Excel file: {e}")
        return
    
    # Find all CT images
    all_ct_files = glob.glob(os.path.join(ct_dir, "*.nii.gz"))
    print(f"\nFound {len(all_ct_files)} total CT files in {ct_dir}")
    
    # Counters for statistics
    conclusion1_count = 0
    conclusion2_count = 0
    missing_files = []
    
    # Process each target ID
    for target_id in target_ids:
        conclusion_type = id_to_conclusion[target_id]
        print(f"\nProcessing ID: {target_id} (Conclusion: {conclusion_type})")
        
        # Find all matching CT files for this ID
        matching_ct_files = []
        for ct_path in all_ct_files:
            filename = os.path.basename(ct_path)
            if filename.startswith(str(target_id) + "_"):
                matching_ct_files.append((ct_path, filename))
        
        if not matching_ct_files:
            print(f"  ⚠️  No CT files found for ID: {target_id}")
            missing_files.append(f"CT: {target_id}")
            continue
        
        print(f"  Found {len(matching_ct_files)} CT file(s) for ID {target_id}")
        
        # Process each matching file pair
        files_processed = 0
        for ct_path, filename in matching_ct_files:
            # Find corresponding segmentation file
            seg_path = os.path.join(seg_dir, filename)
            
            if not os.path.exists(seg_path):
                print(f"  ⚠️  Segmentation file not found: {filename}")
                missing_files.append(f"Segmentation: {filename}")
                continue
            
            # Determine output directory based on conclusion type
            if conclusion_type == 1:
                output_image_dir = os.path.join(conclusion1_dir, "image")
                output_mask_dir = os.path.join(conclusion1_dir, "mask")
            else:  # conclusion_type == 2
                output_image_dir = os.path.join(conclusion2_dir, "image")
                output_mask_dir = os.path.join(conclusion2_dir, "mask")
            
            # Copy CT image
            ct_dest = os.path.join(output_image_dir, filename)
            try:
                shutil.copy2(ct_path, ct_dest)
                print(f"  ✓ Copied CT: {filename}")
            except Exception as e:
                print(f"  ✗ Error copying CT {filename}: {e}")
                continue
            
            # Copy segmentation mask
            seg_dest = os.path.join(output_mask_dir, filename)
            try:
                shutil.copy2(seg_path, seg_dest)
                print(f"  ✓ Copied Mask: {filename}")
                files_processed += 1
            except Exception as e:
                print(f"  ✗ Error copying mask {filename}: {e}")
                continue
        
        # Update counters
        if files_processed > 0:
            if conclusion_type == 1:
                conclusion1_count += files_processed
            else:
                conclusion2_count += files_processed
            print(f"  → Processed {files_processed} file pairs for ID {target_id}")
    
    # Print summary
    print("\n" + "="*60)
    print("ORGANIZATION COMPLETE!")
    print("="*60)
    print(f"Conclusion 1 (folder '1'): {conclusion1_count} file pairs")
    print(f"Conclusion 2 (folder '2'): {conclusion2_count} file pairs")
    print(f"Total processed: {conclusion1_count + conclusion2_count} file pairs")
    
    if missing_files:
        print(f"\nMissing files ({len(missing_files)}):")
        for missing in missing_files:
            print(f"  - {missing}")
    
    print(f"\nOutput structure:")
    print(f"  {output_base}/")
    print(f"  ├── 1/")
    print(f"  │   ├── image/  ({conclusion1_count} CT files)")
    print(f"  │   └── mask/   ({conclusion1_count} mask files)")
    print(f"  └── 2/")
    print(f"      ├── image/  ({conclusion2_count} CT files)")
    print(f"      └── mask/   ({conclusion2_count} mask files)")
    
    # Verify file counts
    print(f"\nVerification:")
    try:
        conclusion1_images = len(glob.glob(os.path.join(conclusion1_dir, "image", "*.nii.gz")))
        conclusion1_masks = len(glob.glob(os.path.join(conclusion1_dir, "mask", "*.nii.gz")))
        conclusion2_images = len(glob.glob(os.path.join(conclusion2_dir, "image", "*.nii.gz")))
        conclusion2_masks = len(glob.glob(os.path.join(conclusion2_dir, "mask", "*.nii.gz")))
        
        print(f"  Conclusion 1 - Images: {conclusion1_images}, Masks: {conclusion1_masks}")
        print(f"  Conclusion 2 - Images: {conclusion2_images}, Masks: {conclusion2_masks}")
        
        if conclusion1_images == conclusion1_masks and conclusion2_images == conclusion2_masks:
            print("  ✓ All image-mask pairs are complete!")
        else:
            print("  ⚠️  Some image-mask pairs may be missing!")
            
    except Exception as e:
        print(f"  Error during verification: {e}")

if __name__ == "__main__":
    organize_data_by_conclusion()
