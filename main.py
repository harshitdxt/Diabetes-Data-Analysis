import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("diabetes_dataset.csv")

# Remove unnecessary index column if present
if "Unnamed: 0" in df.columns:
    df.drop(columns=["Unnamed: 0"], inplace=True)


print("=" * 50)
print("DATASET OVERVIEW")
print("=" * 50)

print("\nShape of Dataset:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values (Before Cleaning):")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

# DATA CLEANING

print("\nRemoving Duplicate Rows...")
df = df.drop_duplicates()

print("Removing Missing Values...")
df = df.dropna()

print("\nDataset Shape After Cleaning:")
print(df.shape)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nDuplicate Rows After Cleaning:")
print(df.duplicated().sum())


#EDA


print("\nCategorical Feature Summary")

categorical_columns = df.select_dtypes(include=["object", "string"]).columns
for column in categorical_columns:
    print("\n" + "=" * 40)
    print(column)
    print("=" * 40)
    print(df[column].value_counts())


# Age Distribution

plt.figure(figsize=(8,5))

sns.histplot(
    data=df,
    x="Age",
    kde=True,
    color="steelblue"
)

plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")

plt.tight_layout()
plt.show()

# STEP 6: VISUALIZATION 2
# BMI vs Blood Pressure

plt.figure(figsize=(8,5))

plt.scatter(
    df["BMI"],
    df["Blood_Pressure_Systolic"],
    color="purple",
    alpha=0.6
)

plt.title("BMI vs Blood Pressure")
plt.xlabel("BMI")
plt.ylabel("Blood Pressure")

plt.tight_layout()
plt.show()

# Family History vs BMI

plt.figure(figsize=(8,5))

sns.boxplot(
    data=df,
    x="Family_History_of_Diabetes",
    y="BMI"
)

plt.title("BMI by Family History")

plt.tight_layout()
plt.show()

# Histograms of Numeric Features

df.hist(figsize=(15,12))

plt.suptitle("Distribution of Numerical Features", fontsize=16)

plt.tight_layout()

plt.show()


# CORRELATION HEATMAP

numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(12,8))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()


#SUMMARY


print("\n" + "=" * 50)
print("PROJECT SUMMARY")
print("=" * 50)

print(f"Final Dataset Shape : {df.shape}")
print(f"Total Features      : {df.shape[1]}")
print(f"Total Records       : {df.shape[0]}")
