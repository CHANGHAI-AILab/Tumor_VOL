import numpy as np
import nibabel as nib
from skimage import measure
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import os
import glob
from scipy import ndimage
import pandas as pd

def apply_window_level(ct_image, window_center=50, window_width=350):
    """
    Apply window/level (窗宽窗位) to CT image.
    
    Args:
        ct_image: CT image array
        window_center: Window center/level (窗位)
        window_width: Window width (窗宽)
    
    Returns:
        Normalized image in range [0, 1]
    """
    min_value = window_center - window_width / 2
    max_value = window_center + window_width / 2
    
    # Clip values to window range
    windowed = np.clip(ct_image, min_value, max_value)
    
    # Normalize to [0, 1]
    if max_value != min_value:
        windowed = (windowed - min_value) / (max_value - min_value)
    else:
        windowed = np.zeros_like(windowed)
    
    return windowed


def find_largest_tumor_slice(tumor_mask):
    """
    Find the slice with the largest tumor area.
    
    Args:
        tumor_mask: 3D numpy array with tumor label (label 4)
    
    Returns:
        slice_idx: Index of the slice with largest tumor area
        max_area: Maximum tumor area found
    """
    max_area = 0
    slice_idx = 0
    
    for i in range(tumor_mask.shape[2]):
        slice_data = tumor_mask[:, :, i]
        tumor_area = np.sum(slice_data == 4)  # Label 4 is tumor
        
        if tumor_area > max_area:
            max_area = tumor_area
            slice_idx = i
    
    return slice_idx, max_area


def visualize_2d_tumor_slice(ct_image, segmentation, patient_id, save_dir=r"D:\20251015_lwb\2D_results", conclusion_type=None):
    """
    Visualize the CT slice with the largest tumor area.
    Save as separate JPG images with window/level adjustment.
    
    Args:
        ct_image: 3D numpy array of CT image
        segmentation: 3D numpy array of segmentation (labels 1,2,3,4)
        patient_id: Patient identifier
        save_dir: Directory to save results
        conclusion_type: Type of conclusion (1 or 2) for subfolder organization
    """
    # Create subdirectories based on conclusion type
    if conclusion_type is not None:
        base_dir = os.path.join(save_dir, f"conclusion_{conclusion_type}")
    else:
        base_dir = save_dir
    
    # Create 3 subdirectories for 2D results
    ct_original_dir = os.path.join(base_dir, "ct_original")
    ct_overlay_dir = os.path.join(base_dir, "ct_overlay")
    segmentation_dir = os.path.join(base_dir, "segmentation")
    
    os.makedirs(ct_original_dir, exist_ok=True)
    os.makedirs(ct_overlay_dir, exist_ok=True)
    os.makedirs(segmentation_dir, exist_ok=True)
    
    # Find the slice with largest tumor
    slice_idx, tumor_area = find_largest_tumor_slice(segmentation)
    print(f"Largest tumor slice: {slice_idx}, tumor area: {tumor_area} voxels")
    
    # Extract the slice
    ct_slice = ct_image[:, :, slice_idx]
    seg_slice = segmentation[:, :, slice_idx]
    
    # Apply window/level (窗位50, 窗宽350)
    ct_windowed = apply_window_level(ct_slice, window_center=50, window_width=350)
    
    # Keep original labels separate for 2D visualization
    seg_relabeled = seg_slice.copy()
    
    # --- 1. Original CT image with window/level ---
    fig1, ax1 = plt.subplots(1, 1, figsize=(8, 8))
    # Rotate 180 degrees
    ct_display = np.rot90(ct_windowed.T, k=2)
    ax1.imshow(ct_display, cmap='gray', origin='lower', vmin=0, vmax=1)
    ax1.set_title(f'CT Image (WL: 50/350, Slice {slice_idx})', fontsize=14, fontweight='bold')
    ax1.axis('off')
    plt.tight_layout()
    jpg_path_1 = os.path.join(ct_original_dir, f"{patient_id}_ct_original.jpg")
    plt.savefig(jpg_path_1, dpi=300, bbox_inches='tight', format='jpg')
    plt.close()
    print(f"  ✓ Saved: {jpg_path_1}")
    
    # --- 2. CT with segmentation overlay ---
    fig2, ax2 = plt.subplots(1, 1, figsize=(8, 8))
    # Rotate 180 degrees
    ax2.imshow(ct_display, cmap='gray', origin='lower', vmin=0, vmax=1)
    
    # Create colored overlay
    # Using Nature journal color palette (same as 3D)
    overlay = np.zeros((*ct_windowed.T.shape, 4))
    
    # Label 1: Pancreatic Duct (gray #808080)
    mask_duct = (seg_relabeled == 1).T
    overlay[mask_duct] = [128/255, 128/255, 128/255, 0.6]  # Gray with 60% opacity
    
    # Label 2: Pancreas (golden #FFD166)
    mask_pancreas = (seg_relabeled == 2).T
    overlay[mask_pancreas] = [255/255, 209/255, 102/255, 0.4]  # Golden yellow with 40% opacity
    
    # Label 3: Stone (royal blue #4169E1)
    mask_stone = (seg_relabeled == 3).T
    overlay[mask_stone] = [65/255, 105/255, 225/255, 0.7]  # Royal blue with 70% opacity
    
    # Label 4: Tumor (purple #9B59B6)
    mask_tumor = (seg_relabeled == 4).T
    overlay[mask_tumor] = [155/255, 89/255, 182/255, 0.5]  # Purple with 50% opacity
    
    # Rotate overlay 180 degrees
    overlay_display = np.rot90(overlay, k=2)
    ax2.imshow(overlay_display, origin='lower')
    ax2.set_title('CT with Segmentation Overlay', fontsize=14, fontweight='bold')
    ax2.axis('off')
    plt.tight_layout()
    jpg_path_2 = os.path.join(ct_overlay_dir, f"{patient_id}_ct_overlay.jpg")
    plt.savefig(jpg_path_2, dpi=300, bbox_inches='tight', format='jpg')
    plt.close()
    print(f"  ✓ Saved: {jpg_path_2}")
    
    # --- 3. Segmentation only ---
    fig3, ax3 = plt.subplots(1, 1, figsize=(8, 8))
    seg_colored = np.zeros((*ct_windowed.T.shape, 3))
    seg_colored[mask_duct] = [128/255, 128/255, 128/255]      # Pancreatic duct - gray
    seg_colored[mask_pancreas] = [255/255, 209/255, 102/255]  # Pancreas - golden yellow
    seg_colored[mask_stone] = [65/255, 105/255, 225/255]      # Stone - royal blue
    seg_colored[mask_tumor] = [155/255, 89/255, 182/255]      # Tumor - purple
    
    # Rotate 180 degrees
    seg_display = np.rot90(seg_colored, k=2)
    ax3.imshow(seg_display, origin='lower')
    ax3.set_title('Segmentation Labels', fontsize=14, fontweight='bold')
    ax3.axis('off')
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=[128/255, 128/255, 128/255], label='Pancreatic Duct (1)'),
        Patch(facecolor=[255/255, 209/255, 102/255], label='Pancreas (2)'),
        Patch(facecolor=[65/255, 105/255, 225/255], label='Stone (3)'),
        Patch(facecolor=[155/255, 89/255, 182/255], label='Tumor (4)')
    ]
    ax3.legend(handles=legend_elements, loc='upper right', fontsize=10)
    
    plt.tight_layout()
    jpg_path_3 = os.path.join(segmentation_dir, f"{patient_id}_segmentation.jpg")
    plt.savefig(jpg_path_3, dpi=300, bbox_inches='tight', format='jpg')
    plt.close()
    print(f"  ✓ Saved: {jpg_path_3}")
    
    print(f"✓ 2D visualization complete: 3 separate JPG files saved")


def visualize_3d_segmentation(segmentation, patient_id, save_dir=r"D:\20251015_lwb\3D_results", conclusion_type=None):
    """
    Create 3D visualization of pancreatic duct, pancreas, stones, and tumor.
    
    Args:
        segmentation: 3D numpy array of segmentation (labels 1,2,3,4)
        patient_id: Patient identifier
        save_dir: Directory to save results
        conclusion_type: Type of conclusion (1 or 2) for subfolder organization
    """
    # Create subdirectory based on conclusion type
    if conclusion_type is not None:
        save_dir = os.path.join(save_dir, f"conclusion_{conclusion_type}")
    
    os.makedirs(save_dir, exist_ok=True)
    
    fig = go.Figure()
    
    # Keep original labels separate - no merging
    seg_merged = segmentation.copy()
    
    # Define structures with their labels, names, colors, and opacity
    # Using Nature journal color palette
    structures = [
        {'label': 1, 'name': 'Pancreatic Duct', 'color': '#808080', 'opacity': 0.6},          # Gray
        {'label': 2, 'name': 'Pancreas', 'color': '#FFD166', 'opacity': 0.4},                 # Golden yellow
        {'label': 3, 'name': 'Stone', 'color': '#4169E1', 'opacity': 0.7},                    # Royal blue
        {'label': 4, 'name': 'Tumor', 'color': '#9B59B6', 'opacity': 0.5},                    # Purple
    ]
    
    # Process each structure
    for struct in structures:
        label = struct['label']
        mask = (seg_merged == label).astype(np.uint8)
        
        # Check if the structure exists
        if np.sum(mask) == 0:
            print(f"Warning: {struct['name']} (label {label}) not found in segmentation")
            continue
        
        print(f"Processing {struct['name']} (label {label})...")
        
        try:
            # Apply Gaussian smoothing to both structures for smoother surfaces
            print(f"  Applying Gaussian smoothing...")
            mask_float = mask.astype(np.float32)
            
            if label == 4:
                # Tumor: stronger smoothing for better appearance
                mask_smoothed = ndimage.gaussian_filter(mask_float, sigma=1.5)
                verts, faces, _, _ = measure.marching_cubes(mask_smoothed, level=0.3)
            elif label == 3:
                # Stone: moderate smoothing
                mask_smoothed = ndimage.gaussian_filter(mask_float, sigma=1.0)
                verts, faces, _, _ = measure.marching_cubes(mask_smoothed, level=0.4)
            elif label == 1:
                # Pancreatic duct: light smoothing to preserve details
                mask_smoothed = ndimage.gaussian_filter(mask_float, sigma=0.8)
                verts, faces, _, _ = measure.marching_cubes(mask_smoothed, level=0.4)
            else:
                # Pancreas: moderate smoothing to maintain structure details
                mask_smoothed = ndimage.gaussian_filter(mask_float, sigma=1.2)
                verts, faces, _, _ = measure.marching_cubes(mask_smoothed, level=0.4)
            
            # Add mesh to figure
            fig.add_trace(go.Mesh3d(
                x=verts[:, 0],
                y=verts[:, 1],
                z=verts[:, 2],
                i=faces[:, 0],
                j=faces[:, 1],
                k=faces[:, 2],
                color=struct['color'],
                opacity=struct['opacity'],
                name=struct['name'],
                lighting=dict(
                    ambient=0.6,
                    diffuse=1.0,
                    specular=0.4,
                    roughness=0.5
                ),
                lightposition=dict(x=1000, y=1000, z=2000),
                hoverinfo='name'
            ))
            
            print(f"  ✓ {struct['name']}: {len(verts)} vertices, {len(faces)} faces")
            
        except Exception as e:
            print(f"  ✗ Error processing {struct['name']}: {e}")
            continue
    
    # Update layout
    fig.update_layout(
        title=dict(
            text=f"Patient {patient_id} - 3D Pancreas Segmentation",
            font=dict(size=20, color='black'),
            x=0.5,
            xanchor='center'
        ),
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            aspectmode='data',
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.5)
            )
        ),
        showlegend=True,
        legend=dict(
            x=0.02,
            y=0.98,
            bgcolor='rgba(255, 255, 255, 0.8)',
            bordercolor='black',
            borderwidth=1,
            font=dict(size=12)
        ),
        paper_bgcolor='white',
        plot_bgcolor='white',
        width=1200,
        height=900
    )
    
    # Save as HTML
    html_path = os.path.join(save_dir, f"{patient_id}_3d_segmentation.html")
    fig.write_html(html_path)
    
    print(f"✓ 3D visualization saved to: {html_path}")


def process_patient(ct_path, seg_path, patient_id, conclusion_type=None):
    """
    Process a single patient: create both 2D and 3D visualizations.
    
    Args:
        ct_path: Path to CT image file
        seg_path: Path to segmentation file
        patient_id: Patient identifier
        conclusion_type: Type of conclusion (1 or 2) for subfolder organization
    """
    print(f"\n{'='*60}")
    print(f"Processing Patient: {patient_id}")
    print(f"{'='*60}")
    
    # Load data
    print("Loading CT image...")
    ct_img = nib.load(ct_path)
    ct_data = ct_img.get_fdata()
    
    print("Loading segmentation...")
    seg_img = nib.load(seg_path)
    seg_data = seg_img.get_fdata().astype(np.int32)
    
    # Print data information
    print(f"CT image shape: {ct_data.shape}")
    print(f"Segmentation shape: {seg_data.shape}")
    print(f"Unique labels in segmentation: {np.unique(seg_data)}")
    
    # Check label counts
    for label in [1, 2, 3, 4]:
        count = np.sum(seg_data == label)
        label_names = {1: 'Pancreatic Duct', 2: 'Pancreas', 3: 'Stone', 4: 'Tumor'}
        print(f"  Label {label} ({label_names[label]}): {count} voxels")
    
    # Create 2D visualization
    print("\n--- Creating 2D Visualization ---")
    visualize_2d_tumor_slice(ct_data, seg_data, patient_id, conclusion_type=conclusion_type)
    
    # Create 3D visualization
    print("\n--- Creating 3D Visualization ---")
    visualize_3d_segmentation(seg_data, patient_id, conclusion_type=conclusion_type)
    
    print(f"\n✓ Patient {patient_id} processing complete!")


def main():
    """
    Main function to process all patients.
    """
    ct_dir = r"E:\lwb\p_matched_nii_files"
    seg_dir = r"E:\lwb\p_matched_nii_files_pst_tumor"
    excel_file = r"D:\20251015_lwb\新辅矛盾原始数据(1).xlsx"
    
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
        print("Processing all files instead...")
        target_ids = None
        id_to_conclusion = None
    
    # Find all CT images
    all_ct_files = glob.glob(os.path.join(ct_dir, "*.nii.gz"))
    
    if not all_ct_files:
        print(f"No CT images found in {ct_dir}")
        return
    
    # Filter CT files based on target IDs
    if target_ids:
        ct_files = []
        ct_file_info = []  # Store (path, patient_id, conclusion_type)
        for ct_path in all_ct_files:
            filename = os.path.basename(ct_path)
            # Check if any target ID is in the filename
            for target_id in target_ids:
                if filename.startswith(str(target_id) + "_"):
                    patient_id = filename.replace(".nii.gz", "")
                    conclusion_type = id_to_conclusion[target_id]
                    ct_files.append(ct_path)
                    ct_file_info.append((ct_path, patient_id, conclusion_type))
                    break
        
        print(f"\nFound {len(all_ct_files)} total CT files")
        print(f"Filtered to {len(ct_files)} files matching target IDs")
        
        if not ct_files:
            print("No matching files found for the filtered IDs!")
            return
    else:
        ct_files = all_ct_files
        ct_file_info = [(path, os.path.basename(path).replace(".nii.gz", ""), None) for path in all_ct_files]
        print(f"Found {len(ct_files)} CT image(s)")
    
    
    # Process each patient
    for ct_path, patient_id, conclusion_type in ct_file_info:
        # Find corresponding segmentation file
        filename = os.path.basename(ct_path)
        seg_path = os.path.join(seg_dir, filename)
        
        if not os.path.exists(seg_path):
            print(f"\nWarning: Segmentation file not found for {patient_id}")
            print(f"Expected path: {seg_path}")
            continue
        
        try:
            if conclusion_type==2:
                process_patient(ct_path, seg_path, patient_id, conclusion_type)
        except Exception as e:
            print(f"\n✗ Error processing {patient_id}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print("\n" + "="*60)
    print("ALL PROCESSING COMPLETE!")
    print("="*60)
    print(f"2D visualizations saved in: {os.path.abspath('2D_results')}")
    print(f"3D visualizations saved in: {os.path.abspath('3D_results')}")


if __name__ == "__main__":
    main()

