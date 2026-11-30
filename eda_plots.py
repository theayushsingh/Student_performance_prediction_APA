import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def plot_grade_distribution(df):
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(df["G3"], bins=20, kde=True, color="royalblue", ax=ax)
    ax.set_title("Final Grade (G3) Distribution")
    ax.set_xlabel("Final Grade (0-20)")
    return fig

def plot_g2_vs_g3(df):
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.scatterplot(data=df, x="G2", y="G3", hue="Pass", palette="coolwarm", ax=ax)
    ax.set_title("2nd Period Grade (G2) vs Final Grade (G3)")
    return fig

def plot_model_comparison(df_metrics, metric_col, title, palette="viridis"):
    fig, ax = plt.subplots(figsize=(8, 3.5))
    sns.barplot(data=df_metrics, x="Model", y=metric_col, palette=palette, ax=ax)
    ax.set_title(title)
    return fig

def plot_feature_importance(rf_model, feature_names):
    importances = pd.Series(rf_model.feature_importances_, index=feature_names)
    top10 = importances.sort_values(ascending=False).head(10)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    top10.plot(kind="barh", color="teal", ax=ax)
    ax.invert_yaxis()
    ax.set_title("Top 10 Most Important Features")
    return fig
