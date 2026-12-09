import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris

# Set Plot Style
sns.set_theme(style="whitegrid", palette="viridis")

# Load Dataset
iris = load_iris()

df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["species"] = pd.Categorical.from_codes(
    iris.target, iris.target_names
)

# Create Charts Folder
import os
os.makedirs("charts", exist_ok=True)

# ==================================
# 1. BAR CHART
# ==================================

plt.figure(figsize=(9, 5))

sns.barplot(
    data=df,
    x="species",
    y="sepal length (cm)",
    hue="species",
    palette="viridis",
    errorbar=None,
    legend=False
)

plt.title("Average Sepal Length by Flower Species")
plt.xlabel("Flower Species")
plt.ylabel("Average Sepal Length (cm)")

plt.tight_layout()
plt.savefig("charts/bar_chart.png")
plt.show()

# ==================================
# 2. SCATTER PLOT
# ==================================

plt.figure(figsize=(9, 5))

sns.scatterplot(
    data=df,
    x="sepal length (cm)",
    y="petal length (cm)",
    hue="species",
    palette="viridis",
    s=80
)

plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")

plt.tight_layout()
plt.savefig("charts/scatter_plot.png")
plt.show()

print("Bar Chart and Scatter Plot created successfully!")
# ==================================
# 3. HISTOGRAM
# ==================================

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="sepal length (cm)",
    hue="species",
    palette="viridis",
    kde=True,
    bins=20
)

plt.title("Distribution of Sepal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig("charts/histogram.png")
plt.show()
# ==================================
# 4. BOX PLOT
# ==================================

plt.figure(figsize=(9, 5))

sns.boxplot(
    data=df,
    x="species",
    y="petal length (cm)",
    hue="species",
    palette="magma",
    legend=False
)

plt.title("Petal Length Distribution by Species")
plt.xlabel("Flower Species")
plt.ylabel("Petal Length (cm)")

plt.tight_layout()
plt.savefig("charts/box_plot.png")
plt.show()
# ==================================
# 5. CORRELATION HEATMAP
# ==================================

plt.figure(figsize=(9, 6))

correlation = df.select_dtypes(include="number").corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    linewidths=0.5,
    fmt=".2f"
)

plt.title("Iris Dataset Correlation Heatmap")

plt.tight_layout()
plt.savefig("charts/correlation_heatmap.png")
plt.show()

print("\nCorrelation Matrix:")
print(correlation)

print("\nAll Visualizations Created Successfully!")
