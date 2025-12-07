import zipfile
from pathlib import Path

# ---------- Paths ----------
project_dir = Path(__file__).parent.parent
dataset_dir = project_dir / "dataset"
dataset_dir.mkdir(exist_ok=True)

# ---------- Crop Recommendation ZIP ----------
crop_zip = project_dir / "Crop_recommendation.zip"

if crop_zip.exists():
    with zipfile.ZipFile(crop_zip, 'r') as zip_ref:
        zip_ref.extractall(dataset_dir)
        extracted_file = dataset_dir / "Crop_recommendation.csv"
        new_name = dataset_dir / "Crop_recommendation_new.csv"
        if extracted_file.exists():
            extracted_file.rename(new_name)
            print(f"✅ Crop Recommendation dataset extracted as {new_name.name}")
        else:
            print("⚠️ Crop_recommendation.csv not found in ZIP")
else:
    print("⚠️ Crop_recommendation.zip not found in MLproject folder")

# ---------- Crop Yield ZIP ----------
yield_zip = project_dir / "crop_yield.zip"

if yield_zip.exists():
    with zipfile.ZipFile(yield_zip, 'r') as zip_ref:
        zip_ref.extractall(dataset_dir)
        extracted_file = dataset_dir / "crop_yield.csv"
        new_name = dataset_dir / "crop_yield_new.csv"
        if extracted_file.exists():
            extracted_file.rename(new_name)
            print(f"✅ Crop Yield dataset extracted as {new_name.name}")
        else:
            print("⚠️ crop_yield.csv not found in ZIP")
else:
    print("⚠️ crop_yield.zip not found in MLproject folder")
