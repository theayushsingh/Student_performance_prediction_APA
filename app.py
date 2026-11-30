import streamlit as st
import pandas as pd
from sklearn.metrics import accuracy_score
import data_preprocessing as prep
import model_training as trainer
import eda_plots as plots

st.set_page_config(page_title="Student Performance ML", layout="wide")
st.title("Early Prediction of Student Academic Performance")
st.markdown("**B.Tech 3rd Year — Applied Predictive Analysis Project**")

try:
    raw_df, encoded_df = prep.get_cleaned_data()
except FileNotFoundError:
    st.error("student-mat.csv not found! Please place it in the same folder as app.py.")
    st.stop()

res_with = trainer.train_and_evaluate(include_grades=True)
res_without = trainer.train_and_evaluate(include_grades=False)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Data & EDA",
    "2. Regression Models",
    "3. Classification Models",
    "4. Research Extension",
    "5. Live Predictor"
])

with tab1:
    st.subheader("Cleaned Dataset & Feature Engineering")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Students", raw_df.shape[0])
    c2.metric("Total Features", raw_df.shape[1])
    c3.metric("Pass Rate (G3 >= 10)", f"{raw_df['Pass'].mean()*100:.1f}%")
    
    st.dataframe(raw_df.head(8))
    
    col1, col2 = st.columns(2)
    with col1:
        st.pyplot(plots.plot_grade_distribution(raw_df))
    with col2:
        st.pyplot(plots.plot_g2_vs_g3(raw_df))

with tab2:
    st.subheader("Regression Task: Predicting Exact Final Grade (G3)")
    st.dataframe(res_with["reg_df"], use_container_width=True)
    st.pyplot(plots.plot_model_comparison(res_with["reg_df"], "R2 Score", "Regression R2 Score Comparison", "viridis"))

with tab3:
    st.subheader("Classification Task: Predicting Pass vs Fail")
    st.dataframe(res_with["clf_df"], use_container_width=True)
    st.pyplot(plots.plot_model_comparison(res_with["clf_df"], "ROC-AUC", "Classification ROC-AUC Comparison", "magma"))

with tab4:
    st.subheader("Research-Paper Extensions")
    st.markdown("#### A. With G1/G2 vs. Without G1/G2 (Early Prediction)")
    col1, col2 = st.columns(2)
    with col1:
        st.write("**With G1 & G2 (Mid-Term Available)**")
        st.dataframe(res_with["clf_df"][["Model", "Accuracy", "F1-Score", "ROC-AUC"]])
    with col2:
        st.write("**Without G1 & G2 (Start of Semester)**")
        st.dataframe(res_without["clf_df"][["Model", "Accuracy", "F1-Score", "ROC-AUC"]])
        
    st.markdown("#### B. Feature Importance")
    st.pyplot(plots.plot_feature_importance(res_with["rf_clf"], res_with["X_columns"]))
    
    st.markdown("#### C. Fairness Analysis Across Gender")
    X_test_s = res_with["scaler"].transform(res_with["X_test"])
    preds = res_with["rf_clf"].predict(X_test_s)
    
    eval_df = res_with["X_test"].copy()
    eval_df["Actual"] = res_with["yc_test"].values
    eval_df["Predicted"] = preds
    
    f_acc = accuracy_score(eval_df[eval_df["sex"] == 0]["Actual"], eval_df[eval_df["sex"] == 0]["Predicted"])
    m_acc = accuracy_score(eval_df[eval_df["sex"] == 1]["Actual"], eval_df[eval_df["sex"] == 1]["Predicted"])
    
    c1, c2, c3 = st.columns(3)
    c1.metric("Female Accuracy", f"{f_acc*100:.1f}%")
    c2.metric("Male Accuracy", f"{m_acc*100:.1f}%")
    c3.metric("Fairness Gap", f"{abs(f_acc - m_acc)*100:.1f}%")

with tab5:
    st.subheader("Live Student Grade & Risk Predictor")
    c1, c2, c3 = st.columns(3)
    g1 = c1.slider("1st Period Grade (G1)", 0, 20, 12)
    g2 = c2.slider("2nd Period Grade (G2)", 0, 20, 13)
    failures = c3.selectbox("Past Class Failures", [0, 1, 2, 3])
    
    c4, c5, c6 = st.columns(3)
    studytime = c4.selectbox("Study Time (1: <2h, 4: >10h)", [1, 2, 3, 4], index=1)
    absences = c5.slider("School Absences", 0, 75, 4)
    higher = c6.selectbox("Wants Higher Education?", ["yes", "no"])
    
    if st.button("Predict Performance", type="primary"):
        X_base = encoded_df[res_with["X_columns"]]
        sample = X_base.median().to_frame().T
        sample["G1"] = g1
        sample["G2"] = g2
        sample["failures"] = failures
        sample["studytime"] = studytime
        sample["absences"] = absences
        sample["higher"] = 1 if higher == "yes" else 0
        
        sample_s = res_with["scaler"].transform(sample)
        pred_g3 = res_with["rf_reg"].predict(sample_s)[0]
        pred_pass = res_with["rf_clf"].predict(sample_s)[0]
        pred_prob = res_with["rf_clf"].predict_proba(sample_s)[0][1]
        
        st.success(f"**Predicted Final Grade (G3):** {pred_g3:.2f} / 20")
        if pred_pass == 1:
            st.info(f"**Status:** PASS (Probability: {pred_prob*100:.1f}%)")
        else:
            st.error(f"**Status:** AT-RISK / FAIL (Pass Probability: {pred_prob*100:.1f}%)")
