import pandas as pd
import requests
from pathlib import Path

# =====================================
# PROJECT DATA FOLDER
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FOLDER = BASE_DIR / "01_Dataset" / "Original_Dataset"

# =====================================
# DATASET 1: STORE SALES
# =====================================

print("\n========== DATASET 1: STORE SALES ==========")

dataset_1 = {
    "train": pd.read_csv(DATA_FOLDER / "Dataset_1_Store_Sales" / "train.csv"),
    "test": pd.read_csv(DATA_FOLDER / "Dataset_1_Store_Sales" / "test.csv"),
    "stores": pd.read_csv(DATA_FOLDER / "Dataset_1_Store_Sales" / "stores.csv"),
    "transactions": pd.read_csv(DATA_FOLDER / "Dataset_1_Store_Sales" / "transactions.csv"),
    "holidays": pd.read_csv(DATA_FOLDER / "Dataset_1_Store_Sales" / "holidays_events.csv"),
    "oil": pd.read_csv(DATA_FOLDER / "Dataset_1_Store_Sales" / "oil.csv")
}

for name, df in dataset_1.items():
    print(name, ":", df.shape)


# =====================================
# DATASET 2: INVENTORY
# =====================================

print("\n========== DATASET 2: INVENTORY ==========")

dataset_2 = pd.read_csv(
    DATA_FOLDER / "Dataset_2_Inventory" / "retail_store_inventory.csv"
)

print("Inventory:", dataset_2.shape)


# =====================================
# DATASET 3: PROMOTION ROI
# =====================================

print("\n========== DATASET 3: PROMOTION ROI ==========")

dataset_3 = pd.read_csv(
    DATA_FOLDER / "Dataset_3_Promotion_ROI" /
    "fmcg_promo_roi_synthetic_dataset_v2.csv"
)

print("Promotion ROI:", dataset_3.shape)


# =====================================
# OPENDOSM API INTEGRATION
# =====================================

print("\n========== OPENDOSM API ==========")

API_URL = "https://api.data.gov.my/data-catalogue?id=iowrt"

try:
    response = requests.get(API_URL, timeout=30)
    response.raise_for_status()

    api_data = response.json()
    api_df = pd.DataFrame(api_data)

    api_df["date"] = pd.to_datetime(api_df["date"])

    # Save API data
    API_FOLDER = DATA_FOLDER / "API"
    API_FOLDER.mkdir(parents=True, exist_ok=True)

    api_df.to_csv(
        API_FOLDER / "opendosm_iowrt.csv",
        index=False
    )

    print("OpenDOSM API connected successfully!")
    print("API shape:", api_df.shape)
    print("Columns:", api_df.columns.tolist())
    print("API data saved successfully!")

except requests.exceptions.RequestException as error:
    print("API connection error:", error)

except (ValueError, KeyError) as error:
    print("API data processing error:", error)


# =====================================
# COMPLETION
# =====================================

print("\n========== DATA INGESTION COMPLETED ==========")
