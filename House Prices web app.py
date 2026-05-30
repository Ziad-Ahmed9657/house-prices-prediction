# Importing necessary libraries that will be used in the web app
import streamlit as st
import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
import joblib 
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import cross_val_score

# load pkl files
model = joblib.load('linear_regression_model.pkl')
encoder = joblib.load('encoders.pkl')
scaler = joblib.load('scaler.pkl')

# Original categorical values 
garage_type_mapping   = ["2Types", "Attchd", "Basment", "BuiltIn", "CarPort", "Detchd", "NoGarage"]
garage_finish_options = ["Fin", "NoGarage", "RFn", "Unf"]
kitchen_qual_options  = ["Ex", "Fa", "Gd", "TA"]
bsmt_qual_options     = ["Ex", "Fa", "Gd", "NoBsmt", "TA"]
exter_qual_options    = ["Ex", "Fa", "Gd", "TA"]

page = st.sidebar.selectbox("Choose a page", ["Prediction page 🏠", "Model Evaluation page 📊"])

# =====================
# Prediction Page
# =====================
if page == "Prediction page 🏠":
    st.title("House Price Prediction 🏠")
    st.write("Please fill in the details of the house to predict its price.")

    col1, col2 = st.columns(2)

    with col1:
        OverallQual  = st.selectbox("Overall Quality", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        GrLivArea    = st.number_input("Living Area (sqft)", 500, 6000, 1500)
        GarageCars   = st.slider("Garage Cars", 0, 4, 2)
        GarageArea   = st.number_input("Garage Area (sqft)", 0, 1500, 400)      
        TotalBsmtSF  = st.number_input("Total Basement Area (sqft)", 0, 3000, 800)
        FirstFlrSF   = st.number_input("1st Floor (sqft)", 300, 4000, 1000)
        YearBuilt    = st.number_input("Year Built", 1872, 2024, 2000)
        FullBath     = st.slider("Full Bathrooms", 0, 4, 2)
        YearRemodAdd = st.number_input("Year Remodeled", 1950, 2024, 2000)
        TotRmsAbvGrd = st.number_input("Total Rooms Above Ground", 2, 14, 6)

    with col2:
        GarageType   = st.selectbox("Garage Type", garage_type_mapping)
        GarageFinish = st.selectbox("Garage Finish", garage_finish_options)
        kitchen_qual = st.selectbox("Kitchen Quality", kitchen_qual_options)
        BsmtQual     = st.selectbox("Basement Quality", bsmt_qual_options)
        ExterQual    = st.selectbox("Exterior Quality", exter_qual_options)      
        Fireplaces   = st.slider("Number of Fireplaces", 0, 4, 1)
        LotArea      = st.number_input("Lot Area (sqft)", 1000, 50000, 8000)
        MasVnrArea   = st.number_input("Masonry Veneer Area (sqft)", 0, 1500, 0)

    if st.button("Predict Price"):
        # Encoding for the categorical features
        GarageType_encoded   = encoder['GarageType'].transform([GarageType])[0]
        GarageFinish_encoded = encoder['GarageFinish'].transform([GarageFinish])[0]
        kitchen_qual_encoded = encoder['KitchenQual'].transform([kitchen_qual])[0]
        BsmtQual_encoded     = encoder['BsmtQual'].transform([BsmtQual])[0]
        ExterQual_encoded    = encoder['ExterQual'].transform([ExterQual])[0]     

        input_data = pd.DataFrame([{
            'OverallQual' : OverallQual,
            'GrLivArea'   : np.log1p(GrLivArea),
            'GarageCars'  : GarageCars,
            'GarageArea'  : np.log1p(GarageArea),
            'TotalBsmtSF' : np.log1p(TotalBsmtSF),
            '1stFlrSF'    : np.log1p(FirstFlrSF),
            'YearBuilt'   : YearBuilt,
            'FullBath'    : FullBath,
            'YearRemodAdd': YearRemodAdd,
            'TotRmsAbvGrd': TotRmsAbvGrd,
            'GarageType'  : GarageType_encoded,
            'GarageFinish': GarageFinish_encoded,
            'KitchenQual' : kitchen_qual_encoded,
            'BsmtQual'    : BsmtQual_encoded,
            'ExterQual'   : ExterQual_encoded,
            'Fireplaces'  : Fireplaces,
            'LotArea'     : np.log1p(LotArea),
            'MasVnrArea'  : MasVnrArea
        }])

        # Scale والـ Predict
        input_scaled = scaler.transform(input_data)
        prediction   = np.expm1(model.predict(input_scaled)[0])
        st.success(f"💰 Predicted Price: ${prediction:,.0f}")

# =====================
# Evaluation Page
# =====================
elif page == "Model Evaluation page 📊":                                          # ✅ غيرنا اسم الصفحة
    st.title("📊 Model Evaluation")

    data     = pd.read_csv('Dataset/Train_data_cleaned.csv')
    X        = data.drop(columns=['SalePrice'])
    y        = data['SalePrice']
    X_scaled = scaler.transform(X)
    train_pred = model.predict(X_scaled)

    r2   = r2_score(y, train_pred)
    rmse = np.sqrt(mean_squared_error(y, train_pred))

    col1, col2 = st.columns(2)
    col1.metric("R2 Score", f"{r2:.4f}")
    col2.metric("RMSE",     f"{rmse:.4f}")

    st.subheader("Cross Validation (5-Fold)")
    cv_r2 = cross_val_score(model, X_scaled, y, cv=5, scoring='r2')
    st.write(f"Mean R2: **{cv_r2.mean():.4f}** ± {cv_r2.std():.4f}")

    st.subheader("Actual vs Predicted")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y, train_pred, alpha=0.5)
    ax.plot([y.min(), y.max()], [y.min(), y.max()], color='red')
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title("Actual vs Predicted")
    st.pyplot(fig)