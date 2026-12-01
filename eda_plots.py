import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

sns.set_theme(style="whitegrid", context="notebook")

def plot_grade_distribution(df):
    fig, ax = plt.subplots(figsize=(6, 4), dpi=120)
    sns.histplot(df["G3"], bins=20, kde=True, color="#2563eb", edgecolor="white", alpha=0.8, ax=ax)
    ax.axvline(10, color="#dc2626", linestyle="--", linewidth=1.8, label="Pass Threshold (10)")
    ax.set_title("Final Grade (G3) Distribution", fontweight="bold", pad=12)
    ax.set_xlabel("Final Grade (0 - 20)")
    ax.set_ylabel("Number of Students")
    ax.legend(frameon=True)
    sns.despine()
    return fig

def plot_g2_vs_g3(df):
    fig, ax = plt.subplots(figsize=(6, 4), dpi=120)
    palette = {0: "#ef4444", 1: "#10b981"}
    sns.scatterplot(
        data=df, x="G2", y="G3", hue="Pass", palette=palette,
        s=65, alpha=0.85, edgecolor="white", ax=ax
    )
    ax.axhline(10, color="#64748b", linestyle=":", linewidth=1.3)
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles, ["Fail (<10)", "Pass (≥10)"], title="Outcome", frameon=True)
    ax.set_title("Mid-Term Grade (G2) vs Final Grade (G3)", fontweight="bold", pad=12)
    ax.set_xlabel("2nd Period Grade (G2)")
    ax.set_ylabel("Final Grade (G3)")
    sns.despine()
    return fig

def plot_correlation_heatmap(df):
    cols = ["G1", "G2", "G3", "failures", "absences", "studytime", "Parent_Edu", "Total_Alcohol", "goout"]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
        vmin=-1, vmax=1, center=0, linewidths=0.8, cbar_kws={"shrink": 0.8}, ax=ax
    )
    ax.set_title("Feature Correlation Matrix with Final Grade (G3)", fontweight="bold", pad=12)
    return fig

def plot_actual_vs_predicted(y_actual, y_pred):
    fig, ax = plt.subplots(figsize=(6, 4), dpi=120)
    ax.scatter(y_actual, y_pred, color="#7c3aed", alpha=0.75, edgecolor="white", s=60)
    min_val, max_val = 0, 20
    ax.plot([min_val, max_val], [min_val, max_val], color="#dc2626", linestyle="--", linewidth=1.8, label="Perfect Prediction")
    ax.set_title("Random Forest: Actual vs. Predicted G3", fontweight="bold", pad=12)
    ax.set_xlabel("Actual Final Grade (G3)")
    ax.set_ylabel("Predicted Final Grade (G3)")
    ax.legend(frameon=True)
    sns.despine()
    return fig

def plot_model_comparison(df_metrics, metric_col, title, palette="crest"):
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=120)
    bars = sns.barplot(data=df_metrics, x="Model", y=metric_col, hue="Model", palette=palette, legend=False, ax=ax)
    for container in bars.containers:
        ax.bar_label(container, fmt="%.3f", padding=3, fontsize=9, fontweight="bold")
    ax.set_ylim(0, df_metrics[metric_col].max() * 1.15)
    ax.set_title(title, fontweight="bold", pad=12)
    ax.set_xlabel("")
    sns.despine()
    return fig

def plot_feature_importance(rf_model, feature_names):
    importances = pd.Series(rf_model.feature_importances_, index=feature_names)
    top10 = importances.sort_values(ascending=False).head(10)
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=120)
    colors = sns.color_palette("mako", len(top10))
    bars = ax.barh(top10.index, top10.values, color=colors)
    ax.invert_yaxis()
    ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
    ax.set_xlim(0, top10.max() * 1.18)
    ax.set_title("Top 10 Most Influential Student Features", fontweight="bold", pad=12)
    ax.set_xlabel("Relative Importance Score")
    sns.despine()
    return fig
