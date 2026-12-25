import pyodbc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler


##Importing data from sql

driver = [d for d in pyodbc.drivers() if "SQL Server" in d][-1]
conn_str = (
    f"DRIVER={{{driver}}};"
    "SERVER=.\\SQLEXPRESS;"
    "DATABASE=SuperstoreDB;"
    "Trusted_Connection=yes;"
    "TrustServerCertificate=yes;"
)

with pyodbc.connect(conn_str) as conn:
    df = pd.read_sql("SELECT * FROM dbo.vw_Superstore_Clean;", conn)

print(df.shape)


# Method A: Standard pandas bracket filtering
west_discounted = df[(df["Region"] == "West") & (df["Discount"] > 0.2)]

# Method B: .query() (cleaner & feels just like R filter!)
west_discounted_q = df.query("Region == 'West' and Discount > 0.2")

print(f"Filtered rows: {len(west_discounted_q)}")


# Direct column creation (most common in Python)
df["Revenue_Per_Unit"] = (df["Sales"] / df["Quantity"]).round(2)

# Conditional column (like R's ifelse / case_when) using numpy or pandas
df["Discount_Tier"] = df["Discount"].apply(
    lambda d: "Heavy (40%+)" if d >= 0.4 else ("Moderate (10-39%)" if d > 0 else "No Discount")
)

df[["Product_Name", "Sales", "Quantity", "Revenue_Per_Unit", "Discount_Tier"]].head()


# Equivalent to:
# df %>%
#   group_by(Region, Category) %>%
#   summarise(Total_Sales = sum(Sales), Total_Profit = sum(Profit), Avg_Margin = mean(Profit_Margin_Pct)) %>%
#   arrange(desc(Total_Profit))

region_cat_summary = (
    df.groupby(["Region", "Category"], as_index=False)
      .agg(
          Order_Lines=("Row_ID", "count"),
          Total_Sales=("Sales", "sum"),
          Total_Profit=("Profit", "sum"),
          Avg_Margin_Pct=("Profit_Margin_Pct", "mean")
      )
      .round({"Total_Sales": 2, "Total_Profit": 2, "Avg_Margin_Pct": 2})
      .sort_values(by="Total_Profit", ascending=False)
)

print(region_cat_summary)


# Equivalent to ggplot(region_cat_summary, aes(x = Region, y = Total_Profit, fill = Category)) + geom_col(position = "dodge")
plt.figure(figsize=(10, 5))
sns.barplot(
    data=region_cat_summary,
    x="Region",
    y="Total_Profit",
    hue="Category",
    palette="viridis"
)
plt.title("Total Profit by Region & Category")
plt.ylabel("Total Profit ($)")
plt.axhline(0, color="black", linewidth=0.8)
plt.tight_layout()
plt.show()

df["Order_Year"].unique()

summaries_2017=(
        df.query("Order_Year==2017")
          .groupby("Discount_Tier",as_index=False)
             .agg(
                   Total_Orders=("Order_ID","nunique"),
                   Total_Sales=("Sales","sum"),
                   Avg_Profit=("Profit","mean")
             )
             .round({"Total_Sales": 2,"Avg_Profit": 2})
             .sort_values(by="Avg_Profit", ascending=False)
)
print(summaries_2017)

# Set clean visual style
sns.set_theme(style="whitegrid")
plt.figure(figsize=(8, 5))

# Create bar chart of Average Profit by Discount Tier
ax = sns.barplot(
    data=summaries_2017,
    x="Discount_Tier",
    y="Avg_Profit",
    hue="Discount_Tier",
    palette=["#2ecc71", "#3498db", "#e74c3c"],  # Green, Blue, Red
    legend=False
)

# Add exact dollar labels on top/bottom of each bar
for container in ax.containers:
    ax.bar_label(container, fmt="$%.2f", padding=4, fontweight="bold")

# Add zero-profit baseline & clean titles
plt.axhline(0, color="black", linewidth=1)
plt.title("Average Profit per Order Line by Discount Tier (2017)", fontsize=13, fontweight="bold", pad=12)
plt.xlabel("Discount Tier", fontsize=11)
plt.ylabel("Average Profit ($)", fontsize=11)
plt.tight_layout()
plt.show()

## plt.savefig("discount_profit_2017.png", dpi=300, bbox_inches="tight")

# Table 1: Actual 2017 Sales by Region (aggregated from your SQL DataFrame df)
actual_sales = (
    df.query("Order_Year == 2017")
      .groupby("Region", as_index=False)
      .agg(
          Actual_Sales=("Sales", "sum"),
          Actual_Profit=("Profit", "sum")
      )
      .round(2)
)

# Table 2: Regional Managers & 2017 Sales Targets (simulating an external lookup table)
regional_targets = pd.DataFrame({
    "Region": ["West", "East", "Central", "South", "North"],  # Notice "North" has no sales in Superstore!
    "Regional_Manager": ["Anna Andreadi", "Chuck Magee", "Tamara Chand", "Cassandra Brandow", "Liam Vance"],
    "Sales_Target": [240000, 210000, 150000, 130000, 90000]
})

print("--- Actual Sales ---")
print(actual_sales)
print("\n--- Regional Targets ---")
print(regional_targets)

# 1. INNER MERGE: Keeps ONLY regions present in BOTH tables (4 rows — drops "North")
inner_merged = pd.merge(
    actual_sales,
    regional_targets,
    on="Region",
    how="inner"
)

# 2. LEFT MERGE (from regional_targets): Keeps ALL 5 target regions, filling missing sales with NaN (Python's NULL)
left_merged = pd.merge(
    regional_targets,
    actual_sales,
    on="Region",
    how="left"
)

print("--- Inner Merge (4 Regions) ---")
print(inner_merged)
print("\n--- Left Merge (All 5 Target Regions — Notice NaN for North!) ---")
print(left_merged)


# A challenge

left_merged["Target_Attainment"]=(left_merged["Actual_Sales"]/left_merged["Sales_Target"]*100).round(1)
left_merged=(left_merged.fillna(0)
.sort_values(by="Target_Attainment", ascending=False)
)

print(left_merged)


# Prevent wide table wrapping in Positron console
pd.set_option("display.width", 1000)
pd.set_option("display.max_columns", None)

# 1. Inspect numeric summary statistics
numeric_cols = ["Sales", "Quantity", "Discount", "Profit", "Shipping_Days", "Profit_Margin_Pct"]
print(df[numeric_cols].describe().round(2))

# 2. Compute Pearson correlation matrix
corr_matrix = df[numeric_cols].corr().round(2)
print("\n--- Correlation Matrix ---")
print(corr_matrix)

# Visualize as a Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", center=0, fmt=".2f", linewidths=0.5)
plt.title("Correlation Heatmap of Superstore Metrics", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.show()


# 3. Discount vs. Profit Margin regression trend
plt.figure(figsize=(9, 5))
sns.regplot(
    data=df,
    x="Discount",
    y="Profit_Margin_Pct",
    scatter_kws={"alpha": 0.25, "color": "#3498db"},
    line_kws={"color": "#e74c3c", "linewidth": 2.5}
)
plt.axhline(0, color="black", linestyle="--", linewidth=1)
plt.title("Impact of Discount Rate on Profit Margin (%)", fontsize=13, fontweight="bold")
plt.xlabel("Discount Rate (0.0 = 0%, 0.8 = 80%)")
plt.ylabel("Profit Margin (%)")
plt.tight_layout()
#plt.savefig("discount_profit_regression.png", dpi=300, bbox_inches="tight")
plt.show()

#import os
#print(os.getcwd()) #check which drive is image saved

# 4A. Visual Outlier Inspection via Boxplot by Category
plt.figure(figsize=(9, 5))
sns.boxplot(data=df, x="Category", y="Profit", palette="Set2")
plt.axhline(0, color="black", linestyle="--", linewidth=0.8)
plt.title("Profit Distribution & Extreme Outliers by Category", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.show()

# 4B. Programmatic Outlier Detection using the IQR Rule on Profit
Q1 = df["Profit"].quantile(0.25)
Q3 = df["Profit"].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

extreme_losses = df[df["Profit"] < lower_bound].sort_values("Profit", ascending=True)
print(f"\nIQR Profit Bounds: ${lower_bound:.2f} to ${upper_bound:.2f}")
print(f"Total Extreme Loss Outliers: {len(extreme_losses)}")
print(extreme_losses[["Order_ID", "Product_Name", "Category", "Sales", "Discount", "Profit"]].head(5))


Subcategory_Avg_Discount=(df.groupby("Sub_Category",as_index=False)
                         .agg(Avg_Discount=("Discount","mean"),
                              Total_Profit=("Profit","sum"))
                              .round({"Avg_Discount":2})
                              .sort_values(by="Avg_Discount",ascending=False)
)

print(Subcategory_Avg_Discount)