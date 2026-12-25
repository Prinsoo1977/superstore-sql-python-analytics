import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from matplotlib.patches import Ellipse
import matplotlib.transforms as transforms

# PCA Analysis
# 1. Select numeric features and drop any rows with missing values
features = ["Sales", "Quantity", "Discount", "Profit", "Shipping_Days", "Profit_Margin_Pct"]
pca_df = df[features + ["Category"]].dropna().copy()

# 2. Standardize features (crucial so large dollar scales don't dominate PCA)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(pca_df[features])

# 3. Fit PCA with 2 Principal Components
pca = PCA(n_components=2)
pc_scores = pca.fit_transform(X_scaled)

pca_df["PC1"] = pc_scores[:, 0]
pca_df["PC2"] = pc_scores[:, 1]

# Print explained variance ratio
var_pc1, var_pc2 = pca.explained_variance_ratio_ * 100
print(f"Explained Variance — PC1: {var_pc1:.1f}%, PC2: {var_pc2:.1f}% (Total: {var_pc1 + var_pc2:.1f}%)")

# Print feature loadings (how strongly each variable drives PC1 and PC2)
loadings = pd.DataFrame(
    pca.components_.T,
    columns=["PC1", "PC2"],
    index=features
).round(3)
print("\n--- PCA Feature Loadings ---")
print(loadings)

# 4. Build the PCA Biplot (Scatter of PC1 vs PC2 + Feature Loading Arrows)
plt.figure(figsize=(10, 7))
sns.scatterplot(
    data=pca_df,
    x="PC1",
    y="PC2",
    hue="Category",
    alpha=0.35,
    palette="Set2",
    s=30
)

# Scale arrows cleanly to match the scatter cloud
scale_x = pca_df["PC1"].abs().max() * 0.85
scale_y = pca_df["PC2"].abs().max() * 0.85

for i, feature in enumerate(features):
    lx = pca.components_[0, i] * scale_x
    ly = pca.components_[1, i] * scale_y
    plt.arrow(0, 0, lx, ly, color="#c0392b", alpha=0.9, head_width=0.25, head_length=0.3, linewidth=1.8)
    plt.text(lx * 1.12, ly * 1.12, feature, color="#922b21", fontsize=10, fontweight="bold", ha="center", va="center")

plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
plt.axvline(0, color="gray", linestyle="--", linewidth=0.8)
plt.title(f"PCA Biplot of Superstore Transactions (PC1: {var_pc1:.1f}% | PC2: {var_pc2:.1f}%)", fontsize=13, fontweight="bold")
plt.xlabel(f"Principal Component 1 ({var_pc1:.1f}% Variance)")
plt.ylabel(f"Principal Component 2 ({var_pc2:.1f}% Variance)")
plt.legend(title="Category", loc="upper right")
plt.tight_layout()
plt.show()


#KMean clustering analysis 
# Test k from 1 to 8 on the standardized features (X_scaled) from your PCA step
inertia = []
k_range = range(1, 9)

for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertia.append(km.inertia_)

plt.figure(figsize=(8, 4))
plt.plot(k_range, inertia, marker="o", linewidth=2, color="#2980b9")
plt.title("Elbow Method for Optimal Number of Order Clusters (k)", fontsize=12, fontweight="bold")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia (Within-Cluster Sum of Squares)")
plt.xticks(k_range)
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.show()


# 1. Fit K-Means with 3 clusters
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
pca_df["Cluster"] = kmeans.fit_predict(X_scaled)

# 2. Profile each cluster's average metrics to understand what each group represents
cluster_profile = (
    pca_df.groupby("Cluster", as_index=False)
          .agg(
              Order_Count=("Sales", "count"),
              Avg_Sales=("Sales", "mean"),
              Avg_Quantity=("Quantity", "mean"),
              Avg_Discount=("Discount", "mean"),
              Avg_Profit=("Profit", "mean"),
              Avg_Margin_Pct=("Profit_Margin_Pct", "mean")
          )
          .round(2)
)

print("--- K-Means Cluster Profiles ---")
print(cluster_profile)


# Map numeric cluster IDs (0, 1, 2) dynamically to descriptive business personas
# (Sort by Avg_Profit & Avg_Sales so labels always match the right cluster regardless of random seed)
sorted_clusters = cluster_profile.sort_values(by=["Avg_Profit", "Avg_Sales"], ascending=[True, False])["Cluster"].tolist()

persona_map = {
    sorted_clusters[0]: "1. Deep-Discount Loss Makers",
    sorted_clusters[1]: "2. Standard Everyday Orders",
    sorted_clusters[2]: "3. High-Value Profit Drivers"
}
pca_df["Order_Persona"] = pca_df["Cluster"].map(persona_map)

# Transform K-Means centroids into PCA 2D space so we can plot them
centroids_pca = pca.transform(kmeans.cluster_centers_)

plt.figure(figsize=(10, 7))
sns.scatterplot(
    data=pca_df,
    x="PC1",
    y="PC2",
    hue="Order_Persona",
    palette=["#e74c3c", "#3498db", "#2ecc71"],
    alpha=0.45,
    s=35
)

# Plot cluster centroids
plt.scatter(
    centroids_pca[:, 0],
    centroids_pca[:, 1],
    s=220,
    c="black",
    marker="X",
    label="Cluster Centroids"
)

# Overlay feature loading arrows
scale_x = pca_df["PC1"].abs().max() * 0.85
scale_y = pca_df["PC2"].abs().max() * 0.85

for i, feature in enumerate(features):
    lx = pca.components_[0, i] * scale_x
    ly = pca.components_[1, i] * scale_y
    plt.arrow(0, 0, lx, ly, color="#2c3e50", alpha=0.85, head_width=0.22, head_length=0.28, linewidth=1.6)
    plt.text(lx * 1.13, ly * 1.13, feature, color="#1a252f", fontsize=9.5, fontweight="bold", ha="center", va="center")

plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
plt.axvline(0, color="gray", linestyle="--", linewidth=0.8)
plt.title("K-Means Order Segmentation Projected onto PCA Biplot", fontsize=13, fontweight="bold")
plt.xlabel(f"Principal Component 1 ({var_pc1:.1f}% Variance)")
plt.ylabel(f"Principal Component 2 ({var_pc2:.1f}% Variance)")
plt.legend(title="Data-Driven Order Persona", loc="upper right")
plt.tight_layout()
plt.show()


# 1. Create a clean Dichotomous (Binary) Categorical Variable
pca_df["Outcome_Segment"] = np.where(pca_df["Profit"] > 0, "Profitable (Profit > $0)", "Loss-Making (Profit <= $0)")

# 2. Helper function to draw a 95% Confidence Ellipse (Oval) around a 2D point cloud
def plot_confidence_ellipse(x, y, ax, n_std=2.0, facecolor="none", **kwargs):
    """
    Draws an ellipse representing n_std standard deviations (~95% confidence at n_std=2.0)
    of the covariance between x and y.
    """
    cov = np.cov(x, y)
    pearson = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
    
    ell_radius_x = np.sqrt(1 + pearson)
    ell_radius_y = np.sqrt(1 - pearson)
    ellipse = Ellipse((0, 0), width=ell_radius_x * 2, height=ell_radius_y * 2, facecolor=facecolor, **kwargs)

    scale_x = np.sqrt(cov[0, 0]) * n_std
    mean_x = np.mean(x)

    scale_y = np.sqrt(cov[1, 1]) * n_std
    mean_y = np.mean(y)

    transf = (
        transforms.Affine2D()
        .rotate_deg(45)
        .scale(scale_x, scale_y)
        .translate(mean_x, mean_y)
    )
    ellipse.set_transform(transf + ax.transData)
    return ax.add_patch(ellipse)

# 3. Build the Dichotomous PCA Biplot with Confidence Ovals
fig, ax = plt.subplots(figsize=(10, 7))

palette = {
    "Profitable (Profit > $0)": "#2ecc71",   # Emerald Green
    "Loss-Making (Profit <= $0)": "#e74c3c"  # Crimson Red
}

# Plot scatter points
sns.scatterplot(
    data=pca_df,
    x="PC1",
    y="PC2",
    hue="Outcome_Segment",
    palette=palette,
    alpha=0.30,
    s=28,
    ax=ax
)

# Overlay shaded 95% Confidence Ovals for each dichotomous group
for label, color in palette.items():
    subset = pca_df[pca_df["Outcome_Segment"] == label]
    # Shaded translucent fill
    plot_confidence_ellipse(
        subset["PC1"], subset["PC2"], ax,
        n_std=2.0, facecolor=color, alpha=0.14, edgecolor="none"
    )
    # Crisp outer oval border
    plot_confidence_ellipse(
        subset["PC1"], subset["PC2"], ax,
        n_std=2.0, facecolor="none", edgecolor=color, linewidth=2.2, linestyle="-"
    )

# 4. Overlay Feature Loading Arrows
scale_x = pca_df["PC1"].abs().max() * 0.85
scale_y = pca_df["PC2"].abs().max() * 0.85

for i, feature in enumerate(features):
    lx = pca.components_[0, i] * scale_x
    ly = pca.components_[1, i] * scale_y
    ax.arrow(0, 0, lx, ly, color="#1a252f", alpha=0.9, head_width=0.22, head_length=0.28, linewidth=1.8, zorder=5)
    ax.text(
        lx * 1.13, ly * 1.13, feature,
        color="#1a252f", fontsize=10, fontweight="bold",
        ha="center", va="center", zorder=6,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.75)
    )

ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
ax.axvline(0, color="gray", linestyle="--", linewidth=0.8)
ax.set_title(f"Dichotomous PCA Biplot with 95% Confidence Ovals (PC1: {var_pc1:.1f}% | PC2: {var_pc2:.1f}%)", fontsize=13, fontweight="bold")
ax.set_xlabel(f"Principal Component 1 ({var_pc1:.1f}% Variance)")
ax.set_ylabel(f"Principal Component 2 ({var_pc2:.1f}% Variance)")
ax.legend(title="Order Financial Outcome", loc="upper right", frameon=True)
plt.tight_layout()
#plt.savefig("pca_biplot_ovals.png", dpi=300, bbox_inches="tight")
plt.show()


##Another way to show pac biplot
import numpy as np
from pca import pca
from matplotlib.patches import Ellipse
import matplotlib.transforms as transforms
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def fviz_pca_biplot(data, features, groups, addEllipses=True):
    X_scaled = StandardScaler().fit_transform(data[features])
    pca = PCA(n_components=2).fit(X_scaled)
    pcs = pca.transform(X_scaled)
    var = pca.explained_variance_ratio_ * 100

    fig, ax = plt.subplots(figsize=(9, 6))
    palette = sns.color_palette("Set1", n_colors=len(np.unique(groups)))
    sns.scatterplot(x=pcs[:, 0], y=pcs[:, 1], hue=groups, palette=palette, alpha=0.35, ax=ax)

    if addEllipses:
        for grp, col in zip(np.unique(groups), palette):
            x, y = pcs[groups == grp, 0], pcs[groups == grp, 1]
            cov = np.cov(x, y)
            r = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
            ell = Ellipse((0, 0), np.sqrt(1 + r) * 2, np.sqrt(1 - r) * 2,
                          facecolor=col, alpha=0.15, edgecolor=col, lw=2)
            ell.set_transform(transforms.Affine2D().rotate_deg(45)
                              .scale(np.sqrt(cov[0, 0]) * 2, np.sqrt(cov[1, 1]) * 2)
                              .translate(x.mean(), y.mean()) + ax.transData)
            ax.add_patch(ell)

    scale = np.abs(pcs).max(axis=0) * 0.8
    for i, f in enumerate(features):
        lx, ly = pca.components_[0, i] * scale[0], pca.components_[1, i] * scale[1]
        ax.arrow(0, 0, lx, ly, color="black", head_width=0.2, lw=1.5)
        ax.text(lx * 1.12, ly * 1.12, f, fontweight="bold", ha="center")

    ax.set(xlabel=f"PC1 ({var[0]:.1f}%)", ylabel=f"PC2 ({var[1]:.1f}%)", title="PCA Biplot")
    plt.tight_layout()
    plt.show()

features = ["Sales", "Quantity", "Discount", "Profit", "Shipping_Days", "Profit_Margin_Pct"]
clean_df = df[features].dropna()
groups = np.where(clean_df["Profit"] > 0, "Profitable", "Loss-Making")

fviz_pca_biplot(clean_df, features, groups, addEllipses=True)


#Machine learning models

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

dat_df2= pd.read_csv(r"C:\Users\posei\Downloads\Superstore.csv", encoding="latin1")
dat_df2.head()

# 1. Select predictors and drop any missing rows
feature_cols = ["Sales", "Quantity", "Discount", "Segment", "Category", "Region", "Ship Mode"]
model_df = dat_df2[feature_cols + ["Profit"]].dropna().copy()

# 2. One-hot encode categorical columns (drop_first=True prevents multicollinearity in linear/logistic regression)
X = pd.get_dummies(model_df[feature_cols], drop_first=True, dtype=float)

# 3. Define targets: Continuous Profit (Regression) & Binary Profitable Flag (Classification)
y_reg = model_df["Profit"]
y_clf = (model_df["Profit"] > 0).astype(int)  # 1 = Profitable, 0 = Loss-Making

# 4. Split into 80% Train and 20% Test sets
X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
    X, y_reg, y_clf, test_size=0.20, random_state=42
)

# 5. Scale features (important for Linear & Logistic Regression convergence/coefficients)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Training rows: {X_train.shape[0]} | Testing rows: {X_test.shape[0]} | Features: {X.shape[1]}")


from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, root_mean_squared_error

# Fit Multiple Linear Regression
lin_reg = LinearRegression()
lin_reg.fit(X_train_scaled, y_reg_train)

# Predict & Evaluate on Test Set
y_reg_pred = lin_reg.predict(X_test_scaled)
r2 = r2_score(y_reg_test, y_reg_pred)
rmse = root_mean_squared_error(y_reg_test, y_reg_pred)

print(f"Multiple Linear Regression -> Test R²: {r2:.3f} | Test RMSE: ${rmse:.2f}")

# Inspect top standardized coefficients (which features drive Profit most)
coef_df = pd.DataFrame({
    "Feature": X.columns,
    "Standardized_Coef": lin_reg.coef_
}).sort_values(by="Standardized_Coef", ascending=False)

print("\n--- Linear Regression Top Coefficients ---")
print(coef_df.head(5))
print(coef_df.tail(3))


from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report

# 1. Initialize the 3 classification models
classifiers = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Bagging Classifier": BaggingClassifier(
        estimator=DecisionTreeClassifier(random_state=42),
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
}

# 2. Train, predict, and evaluate each model
results_list = []

for name, clf in classifiers.items():
    # Use scaled features for Logistic Regression; raw encoded features work great for Tree/Ensemble models
    X_tr = X_train_scaled if name == "Logistic Regression" else X_train
    X_te = X_test_scaled if name == "Logistic Regression" else X_test

    clf.fit(X_tr, y_clf_train)
    y_pred = clf.predict(X_te)
    y_prob = clf.predict_proba(X_te)[:, 1]

    results_list.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_clf_test, y_pred), 4),
        "F1_Score": round(f1_score(y_clf_test, y_pred), 4),
        "ROC_AUC": round(roc_auc_score(y_clf_test, y_prob), 4)
    })

comparison_df = pd.DataFrame(results_list).sort_values(by="ROC_AUC", ascending=False)
print("\n--- Classification Model Comparison ---")
print(comparison_df)

# Detailed report for the winning Random Forest model
rf_model = classifiers["Random Forest"]
print("\n--- Random Forest Classification Report ---")
print(classification_report(y_clf_test, rf_model.predict(X_test), target_names=["Loss-Making (0)", "Profitable (1)"]))

# Visualising Random Forest Feature Importance
import matplotlib.pyplot as plt
import seaborn as sns

feat_imp = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
}).sort_values(by="Importance", ascending=False).head(10)

plt.figure(figsize=(9, 5))
sns.barplot(data=feat_imp, x="Importance", y="Feature", hue="Feature", palette="viridis", legend=False)
plt.title("Top 10 Most Important Features Predicting Order Profitability (Random Forest)", fontsize=12, fontweight="bold")
plt.xlabel("Relative Feature Importance")
plt.ylabel("")
plt.tight_layout()
plt.show()

# ROC curves 
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import RocCurveDisplay

sns.set_theme(style="whitegrid")
fig, ax = plt.subplots(figsize=(8, 6))

colors = {
    "Logistic Regression": "#e74c3c",  # Red
    "Bagging Classifier": "#2980b9",   # Blue
    "Random Forest": "#27ae60"         # Green
}

# Plot ROC curve for each trained classifier
for name, clf in classifiers.items():
    X_te = X_test_scaled if name == "Logistic Regression" else X_test
    RocCurveDisplay.from_estimator(
        clf,
        X_te,
        y_clf_test,
        name=name,
        curve_kwargs={"color": colors[name], "linewidth": 2.2},
        ax=ax
    )

# Add random-guess diagonal reference line
ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1.2, label="Random Guess (AUC = 0.50)")

ax.set_title("ROC Curve Comparison: Predicting Order Profitability", fontsize=13, fontweight="bold")
ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11)
ax.legend(loc="lower right", frameon=True)
plt.tight_layout()
#plt.savefig("roc_curve_comparison.png", dpi=300, bbox_inches="tight")
plt.show()

#Hyperparameter tunning
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report

# 1. Define hyperparameter search grid (3 x 3 x 2 x 2 = 36 combinations x 5 folds = 180 fits)
param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [8, 12, None],
    "min_samples_split": [2, 10],
    "max_features": ["sqrt", None]
}

# 2. Run 5-fold GridSearchCV
grid_search = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42, n_jobs=-1),
    param_grid=param_grid,
    cv=5,
    scoring="roc_auc",
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train, y_clf_train)

# 3. Inspect best parameters & cross-validated score
print("\n--- Best Hyperparameters Found ---")
print(grid_search.best_params_)
print(f"Best 5-Fold CV ROC-AUC: {grid_search.best_score_:.4f}")

# 4. Evaluate tuned model on the held-out Test Set
best_rf = grid_search.best_estimator_
y_tuned_pred = best_rf.predict(X_test)
y_tuned_prob = best_rf.predict_proba(X_test)[:, 1]

print("\n--- Tuned Random Forest Test Performance ---")
print(f"Test Accuracy : {accuracy_score(y_clf_test, y_tuned_pred):.4f}")
print(f"Test F1-Score : {f1_score(y_clf_test, y_tuned_pred):.4f}")
print(f"Test ROC-AUC  : {roc_auc_score(y_clf_test, y_tuned_prob):.4f}")
print("\n--- Tuned Classification Report ---")
print(classification_report(y_clf_test, y_tuned_pred, target_names=["Loss-Making (0)", "Profitable (1)"]))

# Plot confusion matrix
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

fig, ax = plt.subplots(figsize=(7, 5.5))

# Plot Confusion Matrix from your tuned Random Forest estimator
ConfusionMatrixDisplay.from_estimator(
    best_rf,                      # Use rf_model here if you didn't run GridSearchCV
    X_test,
    y_clf_test,
    display_labels=["Loss-Making (0)", "Profitable (1)"],
    cmap="Blues",
  #  values_format="d",            # Displays clean whole integers instead of scientific notation
    normalize="true",        #for % across row
    values_format=".1%",      #for %across row
    ax=ax
)

ax.grid(False)                    # Removes white gridlines that can overlap heatmap cells
ax.set_title("Confusion Matrix: Tuned Random Forest (Test Set)", fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("Predicted Outcome", fontsize=11)
ax.set_ylabel("Actual Outcome", fontsize=11)
plt.tight_layout()
plt.savefig("confusion_matrix_rf.png", dpi=300, bbox_inches="tight")
#plt.show()
