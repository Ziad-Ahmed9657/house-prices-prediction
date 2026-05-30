# 🏠 House Prices - Advanced Regression Techniques

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.x-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red)
![Kaggle](https://img.shields.io/badge/Kaggle-Competition-20BEFF)

A Machine Learning project that predicts house prices using Linear Regression, built as part of the [House Prices - Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) Kaggle competition.

---

## 📊 Project Overview

The goal of this project is to predict the final price of residential homes in Ames, Iowa based on 76 features describing every aspect of the house.

**Model Performance:**
- ✅ R2 Score: **0.85**
- ✅ Mean CV RMSE: **0.15**
- ✅ Cross Validation: **5-Fold**

---

## 🗺️ Project Workflow

![Workflow](Project%20Workflow.PNG)

```
1. Import Libraries
        ↓
2. Load Data (train.csv & test.csv)
        ↓
3. EDA (Exploratory Data Analysis)
   ├── Missing Values
   ├── Duplicates
   ├── Outliers
   ├── Correlation
   └── Distribution
        ↓
4. Preprocessing
   ├── Handling Missing Values
   ├── Log Transform (log1p)
   ├── Label Encoding
   └── Feature Selection (18 features)
        ↓
5. Feature Scaling (StandardScaler)
        ↓
6. Modelling (Linear Regression)
        ↓
7. Evaluation (R2, RMSE, Cross Validation)
        ↓
8. Prediction & Submission File
        ↓
9. Streamlit App
```

---

## 📁 Project Structure

```
1- Linear regression (E-commerse Project)/
│
├── 📓 Code.ipynb                              # Main Jupyter Notebook
├── 🐍 House Prices web app.py                 # Streamlit Web App
│
├── 📦 Saved Models
│   ├── linear_regression_model.pkl            # Trained Linear Regression Model
│   ├── scaler.pkl                             # Fitted StandardScaler
│   └── encoders.pkl                           # Fitted LabelEncoders
│
├── 🗜️ house-prices-advanced-regression-techn.zip  # Original Kaggle Dataset
│
├── 📁 Dataset/
│   ├── train.csv                              # Original Training Data (1460 rows, 76 features)
│   ├── test.csv                               # Original Test Data (1459 rows)
│   ├── Train_data_cleaned.csv                 # Cleaned Training Data
│   ├── Test_data_cleaned.csv                  # Cleaned Test Data
│   ├── submission.csv                         # Final Kaggle Submission File
│   ├── sample_submission.csv                  # Kaggle Sample Submission
│   └── data_description.txt                   # Features Description
│
├── 🖼️ Project Workflow.PNG                    # Project Workflow Diagram
└── 📄 Text.txt                                # Notes
```

---

## 🔍 Selected Features (18 Features)

| Feature | Description |
|---|---|
| `OverallQual` | Overall material and finish quality (1-10) |
| `GrLivArea` | Above ground living area (sqft) |
| `GarageCars` | Number of cars in garage |
| `GarageArea` | Garage area (sqft) |
| `TotalBsmtSF` | Total basement area (sqft) |
| `1stFlrSF` | First floor area (sqft) |
| `YearBuilt` | Year house was built |
| `FullBath` | Number of full bathrooms |
| `YearRemodAdd` | Year of last remodel |
| `TotRmsAbvGrd` | Total rooms above ground |
| `GarageType` | Type of garage (Attchd, Detchd, etc.) |
| `GarageFinish` | Garage finish quality |
| `KitchenQual` | Kitchen quality |
| `BsmtQual` | Basement quality |
| `ExterQual` | Exterior finish quality |
| `Fireplaces` | Number of fireplaces |
| `LotArea` | Total lot area (sqft) |
| `MasVnrArea` | Masonry veneer area (sqft) |

---

## ⚙️ Preprocessing Steps

### Missing Values Strategy
| Column | Strategy | Reason |
|---|---|---|
| `BsmtQual`, `BsmtCond`, etc. | `NoBsmt` | No basement exists |
| `GarageType`, `GarageFinish`, etc. | `NoGarage` | No garage exists |
| `GarageCars`, `GarageArea`, `GarageYrBlt` | `0` | No garage = 0 |
| `FireplaceQu` | `NoFireplace` | No fireplace exists |
| `MasVnrType` | `None` | No masonry veneer |
| `MasVnrArea` | `0` | No area = 0 |
| `LotFrontage` | Neighborhood Median | Similar houses in same area |
| `Electrical` | Mode | Most common value |

### Log Transform (log1p)
Applied to skewed features to reduce outlier effect:
```
GarageArea, 1stFlrSF, LotArea, TotalBsmtSF, GrLivArea, LotFrontage, SalePrice
```

---

## 🌐 Streamlit App

The app has two pages:

**🏠 Prediction Page** — Enter house details and get predicted price

**📊 Model Evaluation Page** — View R2 Score, RMSE, Cross Validation results, and Actual vs Predicted chart

### Run the App
```bash
streamlit run "House Prices web app.py"
```

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/your-username/house-prices-prediction.git
cd house-prices-prediction
```

### 2. Install requirements
```bash
pip install pandas numpy matplotlib seaborn scikit-learn streamlit joblib
```

### 3. Run the Notebook
Open `Code.ipynb` in Jupyter and run all cells.

### 4. Run the Streamlit App
```bash
streamlit run "House Prices web app.py"
```

---

## 📦 Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
streamlit
joblib
```

---

## 🔗 Links

- 📊 [Kaggle Competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
- 📓 [Notebook](Code.ipynb)
- 🐍 [Streamlit App](House%20Prices%20web%20app.py)
