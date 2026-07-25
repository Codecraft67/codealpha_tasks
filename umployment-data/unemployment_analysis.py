# ==========================================
# TASK 2: Unemployment Analysis with Python
# ==========================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Graph Style
sns.set_style("whitegrid")

# ------------------------------------------
# Load Dataset
# ------------------------------------------
df = pd.read_csv("unemployment.csv")

print("="*50)
print("FIRST 5 ROWS")
print("="*50)
print(df.head())

# ------------------------------------------
# Dataset Information
# ------------------------------------------
print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nDataset Info:")
print(df.info())

# ------------------------------------------
# Missing Values
# ------------------------------------------
print("\nMissing Values:")
print(df.isnull().sum())

# Remove Missing Values
df = df.dropna()

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# ------------------------------------------
# Rename Columns (Remove Spaces)
# ------------------------------------------
df.columns = [
    "Region",
    "Date",
    "Frequency",
    "Estimated_Unemployment_Rate",
    "Estimated_Employed",
    "Estimated_Labour_Participation_Rate",
    "Area"
]

# ------------------------------------------
# Convert Date
# ------------------------------------------
df["Date"] = pd.to_datetime(df["Date"])

# Extract Year & Month
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month_name()

# ------------------------------------------
# Statistical Summary
# ------------------------------------------
print("\nStatistical Summary")
print(df.describe())

# ------------------------------------------
# Average Unemployment Rate
# ------------------------------------------
print("\nAverage Unemployment Rate")
print(df["Estimated_Unemployment_Rate"].mean())

# ==========================================
# Visualization 1
# Average Unemployment by Year
# ==========================================

yearly = df.groupby("Year")["Estimated_Unemployment_Rate"].mean()

plt.figure(figsize=(8,5))
plt.plot(yearly.index,
         yearly.values,
         marker='o',
         linewidth=3)

plt.title("Average Unemployment Rate by Year")
plt.xlabel("Year")
plt.ylabel("Unemployment Rate (%)")
plt.grid(True)

plt.show()

# ==========================================
# Visualization 2
# Covid Impact
# ==========================================

plt.figure(figsize=(10,5))

sns.barplot(
    data=df,
    x="Year",
    y="Estimated_Unemployment_Rate",
    estimator=np.mean
)

plt.title("Covid-19 Impact on Unemployment")

plt.show()

# ==========================================
# Visualization 3
# Top States by Unemployment
# ==========================================

state_avg = (
    df.groupby("Region")["Estimated_Unemployment_Rate"]
    .mean()
    .sort_values(ascending=False)
)

plt.figure(figsize=(12,8))

sns.barplot(
    x=state_avg.values,
    y=state_avg.index
)

plt.title("Average Unemployment Rate by State")

plt.xlabel("Unemployment Rate")

plt.ylabel("State")

plt.show()

# ==========================================
# Visualization 4
# Area Wise
# ==========================================

plt.figure(figsize=(6,5))

sns.boxplot(
    data=df,
    x="Area",
    y="Estimated_Unemployment_Rate"
)

plt.title("Urban vs Rural Unemployment")

plt.show()

# ==========================================
# Visualization 5
# Monthly Trend
# ==========================================

monthly = (
    df.groupby("Month")["Estimated_Unemployment_Rate"]
    .mean()
)

month_order = [
    "January","February","March","April",
    "May","June","July","August",
    "September","October","November","December"
]

monthly = monthly.reindex(month_order)

plt.figure(figsize=(12,5))

sns.lineplot(
    x=monthly.index,
    y=monthly.values,
    marker="o"
)

plt.xticks(rotation=45)

plt.title("Monthly Unemployment Trend")

plt.xlabel("Month")

plt.ylabel("Unemployment Rate")

plt.show()

# ==========================================
# Visualization 6
# Heatmap
# ==========================================

plt.figure(figsize=(8,6))

numeric_df = df.select_dtypes(include=["number"])

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.show()

# ==========================================
# Insights
# ==========================================

print("\n" + "="*50)
print("PROJECT INSIGHTS")
print("="*50)

print("""
1. Covid-19 period shows higher unemployment rates.

2. Some states experienced much higher unemployment than others.

3. Urban and Rural unemployment rates differ.

4. Monthly unemployment trends indicate seasonal fluctuations.

5. Correlation heatmap helps identify relationships between employment,
   labour participation and unemployment.

6. These insights can help governments formulate better employment
   and economic policies.
""")