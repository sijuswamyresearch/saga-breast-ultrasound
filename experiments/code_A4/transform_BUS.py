import os
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

# =====================================================================
# CONFIGURATION
# =====================================================================
SOURCE_DIR = Path("/dist_home/siju/AFS/BUS/BUS-UCLM/")          # Path to downloaded external data
OUTPUT_DIR = Path("/dist_home/siju/AFS/BUS-UCLM/") # Target generalization folder

# Class mapping dict
CLASS_MAP = {"normal": "normal", "benign": "benign", "malignant": "malignant"}

# Create target directory layout
out_images = OUTPUT_DIR / "images"
out_masks = OUTPUT_DIR / "masks"
out_images.mkdir(parents=True, exist_ok=True)
out_masks.mkdir(parents=True, exist_ok=True)

# 1. FIX: Explicitly parse using a semicolon delimiter
df = pd.read_csv(SOURCE_DIR / "INFO.csv", sep=";")

# Clean up whitespace from column headers and string values
df.columns = df.columns.str.strip()
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].astype(str).str.strip()

print(f"Parsed CSV Columns: {list(df.columns)}")
print(f"Processing {len(df)} files into filename-prefix layout...")

for idx, row in df.iterrows():
    # 2. FIX: Map exact column headers from your CSV ('Image' and 'Label')
    img_base_name = row["Image"]
    raw_class = row["Label"].lower()
    
    if raw_class not in CLASS_MAP:
        continue
        
    busi_class = CLASS_MAP[raw_class]
    
    # 3. FIX: Safely check for .png vs .jpg variants in the actual folder structure
    img_path = SOURCE_DIR / "images" / img_base_name
    if not img_path.exists():
        # Fallback if extensions differ in layout
        alt_path = SOURCE_DIR / "images" / f"{Path(img_base_name).stem}.png"
        if alt_path.exists():
            img_path = alt_path
            
    # Establish dynamic mask path variant matching the image file stem
    stem = Path(img_path).stem
    mask_path = SOURCE_DIR / "masks" / f"{stem}.png" 
    if not mask_path.exists():
        mask_path = SOURCE_DIR / "masks" / f"{img_base_name}"

    # 4. Standardize filenames matching Layout A format
    new_img_name = f"{busi_class}_id_{idx}.png"
    new_mask_name = f"{busi_class}_id_{idx}_mask.png"
    
    # 5. Process image (convert to grayscale)
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is not None:
        cv2.imwrite(str(out_images / new_img_name), img)
        
    # 6. Process mask (convert multi-channel RGB to clean binary layout)
    mask_rgb = cv2.imread(str(mask_path))
    if mask_rgb is not None:
        # Sum color channels: any non-black pixel maps to foreground lesion
        mask_binary = (np.sum(mask_rgb, axis=-1) > 0).astype(np.uint8) * 255
        cv2.imwrite(str(out_masks / new_mask_name), mask_binary)

print(f"Formatting complete! Target folders successfully saved at: {OUTPUT_DIR}")
