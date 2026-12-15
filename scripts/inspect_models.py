
import os
import tempfile
import joblib
import numpy as np
from pathlib import Path

# ==========================================
# 1. ENVIRONMENT CONFIGURATION
# ==========================================

os.environ["TEMP"] = r"D:\Temp"
os.environ["TMP"] = r"D:\Temp"
os.environ["JOBLIB_TEMP_FOLDER"] = r"D:\Temp"

BASE = Path(r"D:\Ecosound-AI\models")

FILES = {
    "CHANGE DETECTION": BASE / "ecological_change_detection_model.pkl",
    "GENERALIZATION": BASE / "Generalization_Evaluation" / "generalization_model.joblib",
}

print("=" * 65)
print("ECOSOUND AI - MODEL INSPECTION")
print("=" * 65)

print("Temporary directory:", tempfile.gettempdir())
print("Model directory:", BASE)


# ==========================================
# 2. INSPECT MODEL OBJECTS
# ==========================================

def inspect_object(name, obj, indent="  "):

    print(f"\n{indent}Component: {name}")
    print(f"{indent}Type: {type(obj)}")

    if hasattr(obj, "get_params"):
        print(f"{indent}Parameters: {obj.get_params()}")

    if hasattr(obj, "n_features_in_"):
        print(f"{indent}Expected features: {obj.n_features_in_}")

    if hasattr(obj, "feature_names_in_"):
        print(f"{indent}Feature names: {obj.feature_names_in_}")

    if hasattr(obj, "named_steps"):
        print(f"{indent}Pipeline steps:")
        for step_name, step_obj in obj.named_steps.items():
            inspect_object(step_name, step_obj, indent + "    ")

    if hasattr(obj, "estimators_"):
        print(f"{indent}Number of estimators: {len(obj.estimators_)}")

    if isinstance(obj, dict):
        print(f"{indent}Dictionary keys: {list(obj.keys())}")

        for key, value in obj.items():

            if isinstance(value, dict):
                inspect_object(key, value, indent + "  ")

            elif isinstance(value, (list, tuple)):
                print(f"\n{indent}  {key}: {type(value)}")
                print(f"{indent}  Length: {len(value)}")

                for i, item in enumerate(value[:5]):
                    inspect_object(f"{key}[{i}]", item, indent + "    ")

            else:
                inspect_object(key, value, indent + "  ")


def inspect_model(label, path):

    print("\n" + "=" * 65)
    print(label)
    print("=" * 65)

    if not path.exists():
        print("FILE NOT FOUND:", path)
        return

    print("File:", path.name)
    print("Size:", round(path.stat().st_size / (1024 * 1024), 2), "MB")

    try:
        model_data = joblib.load(path)

        print("\nMODEL LOADED SUCCESSFULLY")
        inspect_object("ROOT MODEL", model_data)

    except Exception as error:
        print("MODEL LOADING ERROR:", repr(error))


# ==========================================
# 3. INSPECT BOTH TRAINED MODELS
# ==========================================

for label, path in FILES.items():
    inspect_model(label, path)


# ==========================================
# 4. INSPECT EMBEDDINGS
# ==========================================

print("\n" + "=" * 65)
print("EMBEDDING INSPECTION")
print("=" * 65)

EMBEDDING_FILES = [
    "Temporal_Aggregation/recording_embeddings.npy",
    "Temporal_Aggregation/site_date_mean_embeddings.npy",
    "Temporal_Aggregation/site_date_std_embeddings.npy",
]

for filename in EMBEDDING_FILES:

    path = BASE / filename

    print("\nFile:", filename)

    if not path.exists():
        print("FILE NOT FOUND")
        continue

    try:
        arr = np.load(path, mmap_mode="r")

        print("Shape:", arr.shape)
        print("Data type:", arr.dtype)

        if arr.ndim == 2:
            print("Number of observations:", arr.shape[0])
            print("Embedding dimensions:", arr.shape[1])

    except Exception as error:
        print("EMBEDDING ERROR:", repr(error))


# ==========================================
# 5. COMPLETION
# ==========================================

print("\n" + "=" * 65)
print("INSPECTION COMPLETE")
print("=" * 65)