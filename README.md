# SQITK3073 Group Project

## Project title
**Retail Sales Analytics: Demand Forecasting and Promotion Optimisation Dashboard**

This project combines retail sales, inventory, promotion ROI and OpenDOSM market information. It uses Python for data collection and cleaning, SQLite for data storage, forecasting and promotion modelling, and Streamlit for the dashboard.

**Some datasets are synthetic. Dataset 1 is based on Ecuador store-sales data, while OpenDOSM provides Malaysian market context. They do not all describe the same country or retail operation; consider this limitation when interpreting results.

## 1. Folder arrangement

```text
SQITK3073_Group_Project/
├── 01_Dataset/
│   ├── Original_Dataset/
│   │   ├── Dataset_1_Store_Sales/
│   │   ├── Dataset_2_Inventory/
│   │   ├── Dataset_3_Promotion_ROI/
│   │   └── API/
│   └── Cleaned_Dataset/
│       ├── Dataset_1_Store_Sales/
│       ├── Dataset_2_Inventory/
│       ├── Dataset_3_Promotion_ROI/
│       └── API/
├── 02_Data_Collection/
│   ├── data_ingestion.py
│   └── data_sources.md
├── 03_Data_Cleaning/
│   ├── database.py
│   └── data_pipeline.py
├── 04_Sales_Forecasting/
│   ├── forecasting.py
│   └── Sales_Forecasting_Output/
├── 05_Promotion_Optimisation/
│   ├── promo_model.py
│   └── Promotion_Output/
├── 06_Dashboard/
│   └── app.py
├── sales_analytics.db
├── requirements.txt
├── README.md
└── .gitignore
```

## 2. Software and packages

Use Python 3.10+. 
Install the required packages from the project root: 

```bash
python -m pip install -r requirements.txt
```

## 3. Run the project
Run the follwoing scripts:

### Step 1 – Data collection
- reads the source datasets and attempts to retrieve OpenDOSM data.
```bash
python "02_Data_Collection/data_ingestion.py"
```

### Step 2 – Data cleaning and database preparation
- Cleans the original datasets, saves CSVs files to `01_Dataset/Cleaned_Dataset/`, and updates the database.
```bash
python "03_Data_Cleaning/data_pipeline.py"
```

### Step 3 – Sales forecasting
- Forecast files are saved in `04_Sales_Forecasting/Sales_Forecasting_Output/`.
```bash
python "04_Sales_Forecasting/forecasting.py"
```

### Step 4 – Promotion optimisation
- Saves promotion output in `05_Promotion_Optimisation/Promotion_Output/`.
```bash
python "05_Promotion_Optimisation/promo_model.py"
```

### Step 5 – Dashboard
- Launches the interactive Streamlit dashboard in browser
```bash
streamlit run "06_Dashboard/app.py"
```

## 4. Use SQL
The project uses SQLite database (`sales_analytics.db`)in the project root to store cleaned datasets, sales forecasting and prootion optimisation results.

## 5. Troubleshooting
| Problem | What to check |
|---|---|
| `ModuleNotFoundError` | Run `python -m pip install -r requirements.txt`. |
| `FileNotFoundError` | Ensure the file is in the correct numbered folder with the exact expected name. |
| `no such table` | Run `03_Data_Cleaning/data_pipeline.py` before the forecasting, promotion or dashboard steps. |
| OpenDOSM connection error | Check the internet connection. If the existing API CSV is available, the cleaning pipeline can use that local file. |
| Dashboard has missing results | Run the data-cleaning, forecasting and promotion scripts before starting the dashboard. |

