import os
import cv2
from PIL import Image
import hashlib
import matplotlib.pyplot as plt

# Update this path to your correct images folder
DATASET_ROOT = r'C:\Users\user\Videos\MLproject\test_images'


def get_image_filepaths(dataset_root):
    if not os.path.isdir(dataset_root):
        print(f"Folder does not exist: {dataset_root}")
        return []
    filepaths = [os.path.join(dataset_root, f) for f in os.listdir(dataset_root)
                 if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    return filepaths

def check_image_integrity(filepaths):
    bad_files = []
    for path in filepaths:
        try:
            img = Image.open(path)
            img.verify()
        except Exception:
            bad_files.append(path)
    return bad_files

def detect_duplicates(filepaths):
    hashes = {}
    duplicates = []
    for path in filepaths:
        with open(path, 'rb') as f:
            filehash = hashlib.sha1(f.read()).hexdigest()
        if filehash in hashes:
            duplicates.append((path, hashes[filehash]))
        else:
            hashes[filehash] = path
    return duplicates

def show_images(filepaths):
    import math
    n = len(filepaths)
    cols = 3
    rows = math.ceil(n / cols)
    plt.figure(figsize=(cols*3, rows*3))
    for i, img_path in enumerate(filepaths):
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        plt.subplot(rows, cols, i+1)
        plt.imshow(img)
        plt.axis('off')
        plt.title(os.path.basename(img_path))
    plt.tight_layout()
    plt.show()

filepaths = get_image_filepaths(DATASET_ROOT)
if not filepaths:
    print("No images found or folder missing.")
else:
    print("Number of images:", len(filepaths))
    bad_files = check_image_integrity(filepaths)
    print("Corrupted images:", bad_files if bad_files else "None")
    duplicates = detect_duplicates(filepaths)
    print("Duplicates found:", duplicates if duplicates else "None")
    show_images(filepaths)
