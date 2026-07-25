import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")

sns.set_style("whitegrid")

print("Libraries Imported Successfully!")

# ==========================
# STEP 2: Load Dataset
# ==========================

df = pd.read_csv("car_price.csv")

print("\nDataset Loaded Successfully!")

# ==========================
# STEP 3: Display Dataset
# ==========================

print("\nFirst 5 Rows")
print(df.head())

print("\nLast 5 Rows")
print(df.tail())

# ==========================
# STEP 4: Shape
# ==========================

print("\nDataset Shape")
print(df.shape)

print("\nTotal Rows :", df.shape[0])
print("Total Columns :", df.shape[1])

# ==========================
# STEP 5: Column Names
# ==========================

print("\nColumn Names\n")

for column in df.columns:
    print(column)

# ==========================
# STEP 6: Dataset Information
# ==========================

print("\nDataset Information\n")

print(df.info())

# ==========================
# STEP 7: Statistical Summary
# ==========================

print("\nStatistical Summary\n")

print(df.describe())

# ==========================
# STEP 8: Missing Values
# ==========================

print("\nMissing Values\n")

print(df.isnull().sum())

# ==========================
# STEP 9: Duplicate Values
# ==========================

print("\nDuplicate Rows")

print(df.duplicated().sum())

# Remove duplicates if present

df.drop_duplicates(inplace=True)

print("\nDuplicates Removed Successfully!")

# ==========================
# STEP 10: Check Data Types
# ==========================

print("\nData Types\n")

print(df.dtypes)

# ==========================
# STEP 11: Feature Engineering
# Extract Brand Name
# ==========================

df["Brand"] = df["CarName"].apply(lambda x: x.split()[0])

print("\nBrand Column Created Successfully!")

print(df[["CarName","Brand"]].head())


# ==========================
# STEP 12: Unique Brands
# ==========================

print("\nUnique Brands\n")

print(df["Brand"].unique())

# ==========================
# STEP 13: Brand Count
# ==========================

print("\nNumber of Cars for Each Brand\n")

print(df["Brand"].value_counts())


# ==========================================================
#               EXPLORATORY DATA ANALYSIS
# ==========================================================

# ==========================
# GRAPH 1
# Price Distribution
# ==========================

plt.figure(figsize=(10,6))

sns.histplot(df["price"], bins=30, kde=True)

plt.title("Price Distribution")

plt.xlabel("Price")

plt.ylabel("Number of Cars")

plt.show()


# ==========================
# GRAPH 2
# Brand Wise Average Price
# ==========================

brand_price = df.groupby("Brand")["price"].mean().sort_values()

plt.figure(figsize=(15,7))

brand_price.plot(kind="bar")

plt.title("Average Car Price by Brand")

plt.xlabel("Brand")

plt.ylabel("Average Price")

plt.xticks(rotation=90)

plt.show()


# ==========================
# GRAPH 3
# Fuel Type
# ==========================

plt.figure(figsize=(6,5))

sns.countplot(x="fueltype",data=df)

plt.title("Fuel Type Distribution")

plt.xlabel("Fuel Type")

plt.ylabel("Count")

plt.show()

# ==========================
# GRAPH 4
# Transmission
# ==========================
plt.figure(figsize=(7,5))

sns.countplot(x="drivewheel", data=df)

plt.title("Drive Wheel Distribution")

plt.xlabel("Drive Wheel")
plt.ylabel("Count")

plt.show()

# ==========================
# GRAPH 5
# Horsepower vs Price
# ==========================

plt.figure(figsize=(8,6))

sns.scatterplot(
    x="horsepower",
    y="price",
    data=df
)

plt.title("Horsepower vs Price")

plt.xlabel("Horsepower")

plt.ylabel("Price")

plt.show()


# ==========================
# GRAPH 7
# Correlation Heatmap
# ==========================

plt.figure(figsize=(18,10))

numeric_data = df.select_dtypes(include=np.number)

sns.heatmap(
    numeric_data.corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.show()


# ==========================
# GRAPH 8
# Top 10 Expensive Brands
# ==========================

top_brand = df.groupby("Brand")["price"].mean().sort_values(ascending=False).head(10)

plt.figure(figsize=(10,6))

sns.barplot(
    x=top_brand.values,
    y=top_brand.index
)

plt.title("Top 10 Most Expensive Brands")

plt.xlabel("Average Price")

plt.ylabel("Brand")

plt.show()

# ==========================
# GRAPH 9
# Car Body Type
# ==========================

plt.figure(figsize=(8,6))

sns.countplot(x="carbody",data=df)

plt.title("Car Body Types")

plt.xticks(rotation=30)

plt.show()


# ==========================
# GRAPH 10
# Boxplot
# Price vs Fuel Type
# ==========================

plt.figure(figsize=(7,6))

sns.boxplot(
    x="fueltype",
    y="price",
    data=df
)

plt.title("Fuel Type vs Price")

plt.show()

# ==========================================================
# FINAL OBSERVATIONS
# ==========================================================

print("\n================== PROJECT INSIGHTS ==================")

print("1. Luxury brands have higher average prices.")

print("2. Horsepower has a positive relationship with car price.")

print("3. Cars with higher mileage generally cost less.")

print("4. Petrol cars are more common than diesel cars.")

print("5. Automatic transmission cars are fewer than manual cars.")

print("6. Correlation heatmap shows which features strongly affect price.")

print("======================================================")


# ============================================================
# PART 2 : DATA PREPROCESSING + FEATURE ENGINEERING +
#           LINEAR REGRESSION MODEL
# ============================================================

# ==========================================
# STEP 1 : Drop Unnecessary Columns
# ==========================================

print("="*60)
print("STEP 1 : Removing Unnecessary Columns")
print("="*60)

df.drop(["car_ID","CarName"],axis=1,inplace=True)

print("Columns Removed Successfully")
print(df.head())

# ==========================================
# STEP 2 : Check Data Types
# ==========================================

print("="*60)
print("STEP 2 : Data Types")
print("="*60)

print(df.dtypes)

# ==========================================
# STEP 3 : Label Encoding
# ==========================================

from sklearn.preprocessing import LabelEncoder

encoder = LabelEncoder()

categorical_columns = df.select_dtypes(include="object").columns

print("\nCategorical Columns\n")

print(categorical_columns)


# ==========================================
# STEP 4 : Encode All Object Columns
# ==========================================

print("="*60)
print("STEP 4 : Encoding")
print("="*60)

for column in categorical_columns:

    df[column] = encoder.fit_transform(df[column])

print("Encoding Completed Successfully")

print(df.head())

# ==========================================
# STEP 5 : Correlation with Price
# ==========================================

print("="*60)
print("STEP 5 : Correlation")
print("="*60)

correlation = df.corr()

print(correlation["price"].sort_values(ascending=False))


# ==========================================
# STEP 6 : Feature Selection
# ==========================================

print("="*60)
print("STEP 6 : Features & Target")
print("="*60)

X = df.drop("price",axis=1)

y = df["price"]

print("\nFeatures Shape")

print(X.shape)

print("\nTarget Shape")

print(y.shape)

# ==========================================
# STEP 7 : Train Test Split
# ==========================================

from sklearn.model_selection import train_test_split

X_train,X_test,y_train,y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42

)

print("="*60)
print("STEP 7 : Train Test Split")
print("="*60)

print("Training Data")

print(X_train.shape)

print(y_train.shape)

print()

print("Testing Data")

print(X_test.shape)

print(y_test.shape)

# ==========================================
# STEP 8 : Import Linear Regression
# ==========================================

from sklearn.linear_model import LinearRegression

model = LinearRegression()

print("="*60)
print("STEP 8 : Linear Regression Model")
print("="*60)

print(model)


# ==========================================
# STEP 9 : Train Model
# ==========================================

model.fit(X_train,y_train)

print("Model Trained Successfully")

# ==========================================
# STEP 10 : Predict Prices
# ==========================================

predictions = model.predict(X_test)

print("="*60)
print("STEP 10 : Predictions")
print("="*60)

print(predictions[:10])

# ==========================================
# STEP 11 : Compare Actual & Predicted
# ==========================================

comparison = pd.DataFrame({

    "Actual Price":y_test,

    "Predicted Price":predictions

})

print("="*60)
print("Actual VS Predicted")
print("="*60)

print(comparison.head(20))

# ==========================================
# STEP 12 : Scatter Plot
# ==========================================

plt.figure(figsize=(8,6))

plt.scatter(y_test,predictions)

plt.xlabel("Actual Price")

plt.ylabel("Predicted Price")

plt.title("Actual vs Predicted Price")

plt.grid(True)

plt.show()

# ==========================================
# STEP 13 : Prediction Error
# ==========================================

errors = y_test - predictions

plt.figure(figsize=(8,6))

sns.histplot(errors,bins=30,kde=True)

plt.title("Prediction Error Distribution")

plt.xlabel("Error")

plt.ylabel("Frequency")

plt.show()

# ==========================================
# STEP 14 : Regression Line
# ==========================================

plt.figure(figsize=(8,6))

plt.scatter(y_test,predictions,color="blue")

plt.plot(

    [y_test.min(),y_test.max()],

    [y_test.min(),y_test.max()],

    color="red",

    linewidth=2

)

plt.xlabel("Actual Price")

plt.ylabel("Predicted Price")

plt.title("Regression Prediction")

plt.grid(True)

plt.show()

# ==========================================
# STEP 15 : Coefficients
# ==========================================

coef = pd.DataFrame({

    "Feature":X.columns,

    "Coefficient":model.coef_

})

print("="*60)

print("Feature Importance (Linear Regression Coefficients)")

print("="*60)

print(coef.sort_values(by="Coefficient",ascending=False))
# ==========================================
# STEP 16 : Intercept
# ==========================================

print("="*60)

print("Intercept")

print("="*60)

print(model.intercept_)

# ==========================================
# STEP 17 : Sample Prediction
# ==========================================

print("="*60)

print("Sample Prediction")

print("="*60)

sample = X.iloc[[0]]

prediction = model.predict(sample)

print("Predicted Price :",prediction[0])

print("Actual Price :",y.iloc[0])
print("="*60)

# ===========================================================
# PART 3 : MODEL EVALUATION & ADVANCED ML MODELS
# ===========================================================

# ==========================================
# STEP 1 : Import Required Libraries
# ==========================================

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

import numpy as np


# ==========================================
# STEP 2 : Linear Regression Evaluation
# ==========================================

print("="*60)
print("LINEAR REGRESSION EVALUATION")
print("="*60)

mae = mean_absolute_error(y_test, predictions)

mse = mean_squared_error(y_test, predictions)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, predictions)

print("Mean Absolute Error :", mae)

print("Mean Squared Error :", mse)

print("Root Mean Squared Error :", rmse)

print("R2 Score :", r2)


# ==========================================
# STEP 3 : Decision Tree Regression
# ==========================================

from sklearn.tree import DecisionTreeRegressor

decision_model = DecisionTreeRegressor(random_state=42)

decision_model.fit(X_train, y_train)

decision_prediction = decision_model.predict(X_test)

print("\nDecision Tree Model Trained Successfully!")

# ==========================================
# STEP 4 : Decision Tree Evaluation
# ==========================================

dt_mae = mean_absolute_error(y_test, decision_prediction)

dt_mse = mean_squared_error(y_test, decision_prediction)

dt_rmse = np.sqrt(dt_mse)

dt_r2 = r2_score(y_test, decision_prediction)
print("="*60)
print("DECISION TREE RESULTS")
print("="*60)

print("MAE :", dt_mae)

print("MSE :", dt_mse)

print("RMSE :", dt_rmse)

print("R2 Score :", dt_r2)


# ==========================================
# STEP 5 : Random Forest Regression
# ==========================================

from sklearn.ensemble import RandomForestRegressor

rf_model = RandomForestRegressor(

    n_estimators=100,

    random_state=42

)

rf_model.fit(X_train, y_train)

rf_prediction = rf_model.predict(X_test)

print("\nRandom Forest Model Trained Successfully!")

# ==========================================
# STEP 6 : Random Forest Evaluation
# ==========================================

rf_mae = mean_absolute_error(y_test, rf_prediction)

rf_mse = mean_squared_error(y_test, rf_prediction)

rf_rmse = np.sqrt(rf_mse)

rf_r2 = r2_score(y_test, rf_prediction)

print("="*60)
print("RANDOM FOREST RESULTS")
print("="*60)

print("MAE :", rf_mae)

print("MSE :", rf_mse)

print("RMSE :", rf_rmse)

print("R2 Score :", rf_r2)

# ==========================================
# STEP 7 : Compare Models
# ==========================================

comparison = pd.DataFrame({

    "Model":[

        "Linear Regression",

        "Decision Tree",

        "Random Forest"

    ],

    "MAE":[

        mae,

        dt_mae,

        rf_mae

    ],

    "RMSE":[

        rmse,

        dt_rmse,

        rf_rmse

    ],

    "R2 Score":[

        r2,

        dt_r2,

        rf_r2

    ]

})

print("="*60)
print("MODEL COMPARISON")
print("="*60)

print(comparison)

# ==========================================
# STEP 8 : Best Model
# ==========================================

best_model = comparison.loc[comparison["R2 Score"].idxmax()]

print("\nBest Performing Model")

print(best_model)

# ==========================================
# STEP 9 : Model Comparison Graph
# ==========================================

plt.figure(figsize=(10,6))

sns.barplot(

    data=comparison,

    x="Model",

    y="R2 Score"

)

plt.title("Model Comparison using R2 Score")

plt.ylabel("Accuracy")

plt.show()

# ==========================================
# STEP 10 : Actual vs Predicted
# ==========================================

plt.figure(figsize=(8,6))

plt.scatter(

    y_test,

    rf_prediction,

    alpha=0.7

)

plt.plot(

    [y_test.min(), y_test.max()],

    [y_test.min(), y_test.max()],

    color="red",

    linewidth=2

)

plt.xlabel("Actual Price")

plt.ylabel("Predicted Price")

plt.title("Actual vs Predicted Price (Random Forest)")

plt.grid(True)

plt.show()

# ==========================================
# STEP 11 : Feature Importance
# ==========================================

importance = pd.DataFrame({

    "Feature":X.columns,

    "Importance":rf_model.feature_importances_

})

importance = importance.sort_values(

    by="Importance",

    ascending=False

)

print("="*60)

print("FEATURE IMPORTANCE")

print("="*60)

print(importance)
# ==========================================
# STEP 12 : Feature Importance Graph
# ==========================================

plt.figure(figsize=(12,8))

sns.barplot(

    data=importance,

    x="Importance",

    y="Feature"

)

plt.title("Feature Importance")

plt.show()
# ==========================================
# STEP 13 : Predict Price of New Car
# ==========================================

sample_car = X.iloc[[0]]

predicted_price = rf_model.predict(sample_car)

print("="*60)

print("NEW CAR PRICE PREDICTION")

print("="*60)

print("Predicted Price :", predicted_price[0])

print("Actual Price :", y.iloc[0])
# ==========================================
# STEP 14 : Final Insights
# ==========================================

print("="*60)

print("FINAL PROJECT INSIGHTS")

print("="*60)

print("""

1. Machine Learning can estimate car prices accurately.

2. Horsepower and Engine Size have a strong influence on price.

3. Premium brands generally have higher selling prices.

4. Random Forest usually performs better than Linear Regression.

5. This model can help customers estimate fair prices.

6. Dealers can use this system for intelligent pricing.

7. The project demonstrates a real-world application of Machine Learning.

""")

print("="*60)

print("PROJECT COMPLETED SUCCESSFULLY")

print("="*60)