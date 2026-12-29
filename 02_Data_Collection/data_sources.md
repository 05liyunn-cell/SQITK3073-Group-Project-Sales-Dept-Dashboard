
# SQITK3073 Group Project
## Data Sources Documentation

**Project Title:** Retail Supermarket Sales Demand Forecasting and Promotion Optimisation Dashboard

**Prepared by:** Member 1 - Project Lead, Data Sourcing & Open API Integration

### 1. Dataset 1: Store Sales – Time Series Forecasting
- Source: Kaggle
- Dataset/Competition: Store Sales - Time Series Forecasting
- Platform: https://www.kaggle.com/competitions/store-sales-time-series-forecasting
- Data type: Historical retail sales data
- Number of rows:
  - Train: 3,000,888
  - Test: 28,512
- Main variables: Date, Store Number, Product Family, Sales, On Promotion
- Purpose: To analyse historical sales patterns, seasonal trends and promotional effects to support sales demand forecasting.
- Location: Ecuador

### 2. Dataset 2: Retail Store Inventory
- Source: Kaggle
- Dataset: Retail Store Inventory Forecasting Dataset
- Platform: https://www.kaggle.com/datasets/anirudhchauhan/retail-store-inventory-forecasting-dataset
- Data type: Synthetic retail inventory data
- Number of rows: 73,100
- Main variables: Date, Store ID, Product ID, Inventory Level, Units Sold, Price, Discount
- Purpose: To analyse inventory levels, product demand and stock management.

### 3. Dataset 3: FMCG Promotion ROI
- Source: GitHub
- Repository: FMCG Promotional ROI Case Study
- Platform: https://github.com/Codinu/fmcg-promotional-roi-case-study
- Data type: Synthetic promotional data
- Number of rows: 9,360
- Main variables: Product, Category, Promo Type, Actual Sales, Baseline Sales, Promo Cost, Promo ROI
- Purpose: To evaluate promotional performance, sales uplift and return on investment.

### 4. OpenDOSM API
- Source: Department of Statistics Malaysia (DOSM)
- Dataset: Wholesale and Retail Trade (iowrt)
- Catalogue: https://open.dosm.gov.my/data-catalogue/iowrt
- API Endpoint: https://api.data.gov.my/data-catalogue?id=iowrt
- Number of records retrieved: 302
- Main variables: Date, Sales, Series, Volume, Volume Seasonally Adjusted
- Purpose: To provide additional market information and understand broader wholesale and retail trade trends in Malaysia.

### 5. Data Collection Method
- CSV datasets are loaded using Pandas.
- OpenDOSM data is retrieved using the Requests library.
- API responses are converted into Pandas DataFrames.
- Retrieved API data is saved as a CSV file for further analysis.

### 6. Data Limitations and Assumptions
- Dataset 1 represents retail sales in Ecuador.
- Dataset 2 and Dataset 3 contain synthetic data.
- OpenDOSM provides national-level statistics for Malaysia.
- The datasets represent different geographical areas and have different data structures.
- The datasets should not be directly combined without considering their differences.
