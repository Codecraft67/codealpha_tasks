# ==========================================================
# SALES PREDICTION USING PYTHON
# PART 1 : DATA COLLECTION + DATA CLEANING + EDA
# ==========================================================

# ==========================================================
# STEP 1 : Import Libraries
# ==========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")

sns.set_style("whitegrid")

print("="*60)
print("LIBRARIES IMPORTED SUCCESSFULLY")
print("="*60)

# ==========================================================
# STEP 2 : Load Dataset
# ==========================================================

df = pd.read_csv("advertising.csv")

print("\nDataset Loaded Successfully!")

# ==========================================================
# STEP 3 : Display First Rows
# ==========================================================

print("\nFirst Five Rows\n")

print(df.head())

# ==========================================================
# STEP 4 : Display Last Rows
# ==========================================================

print("\nLast Five Rows\n")

print(df.tail())

# ==========================================================
# STEP 5 : Dataset Shape
# ==========================================================

print("\nDataset Shape")

print(df.shape)

print("\nTotal Rows :",df.shape[0])

print("Total Columns :",df.shape[1])

# ==========================================================
# STEP 6 : Column Names
# ==========================================================

print("\nColumn Names\n")

for column in df.columns:

    print(column)

# ==========================================================
# STEP 7 : Dataset Information
# ==========================================================

print("\nDataset Information\n")

print(df.info())

# ==========================================================
# STEP 8 : Statistical Summary
# ==========================================================

print("\nStatistical Summary\n")

print(df.describe())

# ==========================================================
# STEP 9 : Missing Values
# ==========================================================

print("\nMissing Values\n")

print(df.isnull().sum())

# ==========================================================
# STEP 10 : Duplicate Rows
# ==========================================================

print("\nDuplicate Rows")

print(df.duplicated().sum())

df.drop_duplicates(inplace=True)

print("\nDuplicates Removed Successfully!")

# ==========================================================
# STEP 11 : Data Types
# ==========================================================

print("\nData Types\n")

print(df.dtypes)

# ==========================================================
# STEP 12 : Correlation Matrix
# ==========================================================

print("\nCorrelation Matrix\n")

print(df.corr())

# ==========================================================
#                 EXPLORATORY DATA ANALYSIS
# ==========================================================

# ==========================================================
# GRAPH 1 : Sales Distribution
# ==========================================================

plt.figure(figsize=(8,5))

sns.histplot(df["Sales"],bins=20,kde=True,color="blue")

plt.title("Sales Distribution")

plt.xlabel("Sales")

plt.ylabel("Count")

plt.show()

# ==========================================================
# GRAPH 2 : TV Advertising vs Sales
# ==========================================================

plt.figure(figsize=(8,5))

sns.scatterplot(

x="TV",

y="Sales",

data=df,

s=80

)

plt.title("TV Advertising vs Sales")

plt.xlabel("TV Advertisement Budget")

plt.ylabel("Sales")

plt.show()

# ==========================================================
# GRAPH 3 : Radio Advertising vs Sales
# ==========================================================

plt.figure(figsize=(8,5))

sns.scatterplot(

x="Radio",

y="Sales",

data=df,

s=80

)

plt.title("Radio Advertising vs Sales")

plt.xlabel("Radio Advertisement Budget")

plt.ylabel("Sales")

plt.show()

# ==========================================================
# GRAPH 4 : Newspaper Advertising vs Sales
# ==========================================================

plt.figure(figsize=(8,5))

sns.scatterplot(

x="Newspaper",

y="Sales",

data=df,

s=80

)

plt.title("Newspaper Advertising vs Sales")

plt.xlabel("Newspaper Advertisement Budget")

plt.ylabel("Sales")

plt.show()

# ==========================================================
# GRAPH 5 : Correlation Heatmap
# ==========================================================

plt.figure(figsize=(8,6))

sns.heatmap(

df.corr(),

annot=True,

cmap="coolwarm"

)

plt.title("Correlation Heatmap")

plt.show()

# ==========================================================
# GRAPH 6 : Boxplot
# ==========================================================

plt.figure(figsize=(7,5))

sns.boxplot(

data=df

)

plt.title("Boxplot of Dataset")

plt.show()

# ==========================================================
# GRAPH 7 : Pairplot
# ==========================================================

sns.pairplot(df)

plt.show()

# ==========================================================
# GRAPH 8 : TV Distribution
# ==========================================================

plt.figure(figsize=(8,5))

sns.histplot(df["TV"],bins=20,kde=True)

plt.title("TV Advertising Distribution")

plt.show()

# ==========================================================
# GRAPH 9 : Radio Distribution
# ==========================================================

plt.figure(figsize=(8,5))

sns.histplot(df["Radio"],bins=20,kde=True)

plt.title("Radio Advertising Distribution")

plt.show()

# ==========================================================
# GRAPH 10 : Newspaper Distribution
# ==========================================================

plt.figure(figsize=(8,5))

sns.histplot(df["Newspaper"],bins=20,kde=True)

plt.title("Newspaper Advertising Distribution")

plt.show()

# ==========================================================
# FINAL INSIGHTS
# ==========================================================

print("\n==================== PROJECT INSIGHTS ====================")

print("1. TV advertising has the strongest positive relationship with Sales.")

print("2. Radio advertising also contributes positively to Sales.")

print("3. Newspaper advertising has a weaker relationship with Sales.")

print("4. No major missing values are present in the dataset.")

print("5. Dataset is clean and ready for Machine Learning.")

print("6. Correlation heatmap helps identify important features.")

print("7. The dataset can now be used to train regression models.")

print("==========================================================")


# ==========================================================
# SALES PREDICTION USING PYTHON
# PART 2 : PREPROCESSING + LINEAR REGRESSION
# ==========================================================

# ==========================================================
# STEP 1 : Display Dataset
# ==========================================================

print("="*60)
print("FIRST 5 ROWS")
print("="*60)

print(df.head())

# ==========================================================
# STEP 2 : Features and Target
# ==========================================================

# Features (Independent Variables)
X = df[["TV", "Radio", "Newspaper"]]

# Target (Dependent Variable)
y = df["Sales"]

print("="*60)
print("FEATURES")
print("="*60)

print(X.head())

print("="*60)
print("TARGET")
print("="*60)

print(y.head())

# ==========================================================
# STEP 3 : Train Test Split
# ==========================================================

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,
    test_size=0.20,
    random_state=42

)

print("="*60)
print("TRAIN TEST SPLIT")
print("="*60)

print("Training Features :", X_train.shape)
print("Testing Features :", X_test.shape)

print("Training Labels :", y_train.shape)
print("Testing Labels :", y_test.shape)

# ==========================================================
# STEP 4 : Import Linear Regression
# ==========================================================

from sklearn.linear_model import LinearRegression

model = LinearRegression()

print("="*60)
print("LINEAR REGRESSION MODEL")
print("="*60)

print(model)

# ==========================================================
# STEP 5 : Train Model
# ==========================================================

model.fit(X_train, y_train)

print("\nModel Trained Successfully!")

# ==========================================================
# STEP 6 : Model Coefficients
# ==========================================================

print("="*60)
print("MODEL COEFFICIENTS")
print("="*60)

coef = pd.DataFrame({

    "Feature": X.columns,
    "Coefficient": model.coef_

})

print(coef)

print("\nIntercept :", model.intercept_)

# ==========================================================
# STEP 7 : Prediction
# ==========================================================

prediction = model.predict(X_test)

print("="*60)
print("FIRST 10 PREDICTIONS")
print("="*60)

print(prediction[:10])

# ==========================================================
# STEP 8 : Actual vs Predicted
# ==========================================================

comparison = pd.DataFrame({

    "Actual Sales": y_test.values,
    "Predicted Sales": prediction

})

print("="*60)
print("ACTUAL VS PREDICTED")
print("="*60)

print(comparison.head(15))

# ==========================================================
# STEP 9 : Scatter Plot
# ==========================================================

plt.figure(figsize=(8,6))

plt.scatter(

    y_test,
    prediction,
    color="blue"

)

plt.plot(

    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red",
    linewidth=2

)

plt.xlabel("Actual Sales")

plt.ylabel("Predicted Sales")

plt.title("Actual vs Predicted Sales")

plt.grid(True)

plt.show()

# ==========================================================
# STEP 10 : Error Distribution
# ==========================================================

errors = y_test - prediction

plt.figure(figsize=(8,6))

sns.histplot(

    errors,
    bins=20,
    kde=True

)

plt.title("Prediction Error Distribution")

plt.xlabel("Prediction Error")

plt.ylabel("Frequency")

plt.show()

# ==========================================================
# STEP 11 : Predict Sales for New Data
# ==========================================================

new_data = pd.DataFrame({

    "TV": [180],
    "Radio": [35],
    "Newspaper": [45]

})

new_prediction = model.predict(new_data)

print("="*60)
print("NEW SALES PREDICTION")
print("="*60)

print("Advertising Budget")
print(new_data)

print("\nPredicted Sales :", round(new_prediction[0],2))

# ==========================================================
# STEP 12 : Save Predictions
# ==========================================================

comparison.to_csv("Sales_Predictions.csv", index=False)

print("\nPredictions saved as Sales_Predictions.csv")

# ==========================================================
# PART 2 COMPLETED
# ==========================================================

print("="*60)
print("PART 2 COMPLETED SUCCESSFULLY")
print("="*60)


# ==========================================================
# SALES PREDICTION USING PYTHON
# PART 3 : MODEL EVALUATION & ADVANCED MODELS
# ==========================================================

# ==========================================================
# STEP 1 : Import Required Libraries
# ==========================================================

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
import numpy as np

# ==========================================================
# STEP 2 : Linear Regression Evaluation
# ==========================================================

print("="*60)
print("LINEAR REGRESSION RESULTS")
print("="*60)

mae = mean_absolute_error(y_test, prediction)
mse = mean_squared_error(y_test, prediction)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, prediction)

print("Mean Absolute Error :", round(mae,3))
print("Mean Squared Error :", round(mse,3))
print("Root Mean Squared Error :", round(rmse,3))
print("R2 Score :", round(r2,3))

# ==========================================================
# STEP 3 : Decision Tree Regression
# ==========================================================

decision_model = DecisionTreeRegressor(random_state=42)

decision_model.fit(X_train, y_train)

decision_prediction = decision_model.predict(X_test)

print("\nDecision Tree Model Trained Successfully!")

# ==========================================================
# STEP 4 : Decision Tree Evaluation
# ==========================================================

dt_mae = mean_absolute_error(y_test, decision_prediction)
dt_mse = mean_squared_error(y_test, decision_prediction)
dt_rmse = np.sqrt(dt_mse)
dt_r2 = r2_score(y_test, decision_prediction)

print("="*60)
print("DECISION TREE RESULTS")
print("="*60)

print("MAE :", round(dt_mae,3))
print("MSE :", round(dt_mse,3))
print("RMSE :", round(dt_rmse,3))
print("R2 Score :", round(dt_r2,3))

# ==========================================================
# STEP 5 : Random Forest Regression
# ==========================================================

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_prediction = rf_model.predict(X_test)

print("\nRandom Forest Model Trained Successfully!")

# ==========================================================
# STEP 6 : Random Forest Evaluation
# ==========================================================

rf_mae = mean_absolute_error(y_test, rf_prediction)
rf_mse = mean_squared_error(y_test, rf_prediction)
rf_rmse = np.sqrt(rf_mse)
rf_r2 = r2_score(y_test, rf_prediction)

print("="*60)
print("RANDOM FOREST RESULTS")
print("="*60)

print("MAE :", round(rf_mae,3))
print("MSE :", round(rf_mse,3))
print("RMSE :", round(rf_rmse,3))
print("R2 Score :", round(rf_r2,3))

# ==========================================================
# STEP 7 : Model Comparison Table
# ==========================================================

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

# ==========================================================
# STEP 8 : Best Model
# ==========================================================

best_model = comparison.loc[comparison["R2 Score"].idxmax()]

print("\nBest Performing Model\n")

print(best_model)

# ==========================================================
# STEP 9 : R2 Comparison Graph
# ==========================================================

plt.figure(figsize=(8,5))

plt.bar(
    comparison["Model"],
    comparison["R2 Score"]
)

plt.title("Model Comparison (R2 Score)")

plt.xlabel("Models")

plt.ylabel("R2 Score")

plt.show()

# ==========================================================
# STEP 10 : Feature Importance
# ==========================================================

importance = pd.DataFrame({

    "Feature": X.columns,

    "Importance": rf_model.feature_importances_

})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("="*60)
print("FEATURE IMPORTANCE")
print("="*60)

print(importance)

# ==========================================================
# STEP 11 : Feature Importance Graph
# ==========================================================

plt.figure(figsize=(8,5))

plt.barh(

    importance["Feature"],

    importance["Importance"]

)

plt.title("Feature Importance")

plt.xlabel("Importance Score")

plt.ylabel("Features")

plt.show()

# ==========================================================
# STEP 12 : Actual vs Predicted
# ==========================================================

plt.figure(figsize=(8,6))

plt.scatter(
    y_test,
    rf_prediction
)

plt.plot(

    [y_test.min(), y_test.max()],

    [y_test.min(), y_test.max()],

    color="red",

    linewidth=2

)

plt.xlabel("Actual Sales")

plt.ylabel("Predicted Sales")

plt.title("Actual vs Predicted Sales")

plt.grid(True)

plt.show()

# ==========================================================
# STEP 13 : Predict Sales for New Advertisement
# ==========================================================

new_campaign = pd.DataFrame({

    "TV":[250],

    "Radio":[40],

    "Newspaper":[60]

})

future_sales = rf_model.predict(new_campaign)

print("="*60)
print("FUTURE SALES PREDICTION")
print("="*60)

print(new_campaign)

print("\nPredicted Sales :", round(future_sales[0],2))

# ==========================================================
# STEP 14 : Business Insights
# ==========================================================

print("\n")
print("="*60)
print("BUSINESS INSIGHTS")
print("="*60)

print("1. TV advertising has the strongest impact on Sales.")

print("2. Radio advertising also contributes significantly.")

print("3. Newspaper advertising has the least impact.")

print("4. Increasing TV advertising budget is likely to increase sales.")

print("5. Random Forest generally provides the best prediction accuracy.")

print("6. Businesses can optimize marketing budgets using Machine Learning.")

print("7. This model can help forecast future sales before launching campaigns.")

# ==========================================================
# STEP 15 : Save Comparison
# ==========================================================

comparison.to_csv("Model_Comparison.csv", index=False)

print("\nModel comparison saved as 'Model_Comparison.csv'")

# ==========================================================
# PROJECT COMPLETED
# ==========================================================

print("\n")
print("="*60)
print("SALES PREDICTION PROJECT COMPLETED SUCCESSFULLY")
print("="*60)