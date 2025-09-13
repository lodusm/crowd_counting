import os
import scipy.io as sio
import h5py
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image
from glob import glob

def generate_density_map(img_shape, points, sigma=15):
    density = np.zeros(img_shape, dtype=np.float32)
    for point in points:
        x = min(int(point[0]), img_shape[1] - 1)
        y = min(int(point[1]), img_shape[0] - 1)
        density[y, x] = 1
    return gaussian_filter(density, sigma=sigma)


# Example usage for Part A test
def convert_mat_to_h5(gt_folder, img_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    gt_files = glob(os.path.join(gt_folder, '*.mat'))

    if not gt_files:
        print(f"No .mat files found in: {gt_folder}")
        return

    print(f"Found {len(gt_files)} files in {gt_folder}")
    
    for gt_path in gt_files:
        base = os.path.basename(gt_path).replace('.mat', '').replace('GT_', '')
        mat = sio.loadmat(gt_path)
        points = mat["image_info"][0, 0][0, 0][0]
        img_path = os.path.join(img_folder, base + ".jpg")
        
        if not os.path.exists(img_path):
            print(f"❌ Image not found: {img_path}")
            continue
        
        img = Image.open(img_path)
        density = generate_density_map(img.size[::-1], points)
        
        out_path = os.path.join(output_folder, base + ".h5")
        with h5py.File(out_path, 'w') as hf:
            hf.create_dataset('density', data=density)
        print(f"✓ Converted {base}.mat → {base}.h5")

convert_mat_to_h5(
    gt_folder='ShanghaiTech/part_B/test_data/ground-truth',
    img_folder='ShanghaiTech/part_B/test_data/images',
    output_folder='ShanghaiTech/part_B/test_data/ground-truth-h5'
)