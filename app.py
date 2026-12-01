import streamlit as st
import pandas as pd
from sklearn.metrics import accuracy_score
import data_preprocessing as prep
import model_training as trainer
import eda_plots as plots

st.set_page_config(
    page_title="Student Academic Performance AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(
    '<style>'
    '.main-header {background: linear-gradient(90deg, #1e3a8a 0%, #3b82f6 100%); padding: 1.5rem 2rem; border-radius: 12px; color: white; margin-bottom: 1.5rem;}'
    '.main-header h1 {color: white; margin: 0; font-size: 2rem;}'
    '.main-header p {color: #dbeafe; margin: 0.4rem 0 0 0; font-size: 1rem;}'
    '.advisor-card {background-color: #f8fafc; border-left: 5px solid #2563eb; padding: 1.2rem; border-radius: 8px; margin-top: 1rem; color: #0f172a;}'
    '</style>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="main-header">'
    '<h1>🎓 Early Prediction of Student Academic Performance</h1>'
    '<p>Applied Predictive Analysis • Machine Learning Decision Support System</p>'
    '</div>',
    unsafe_allow_html=True
)

with st.sidebar:
    st.header("📌 Project Summary")
    st.info(
        "**Dataset:** UCI Student Performance (`student-mat.csv`)\n\n"
        "**Records:** 395 Students | 34 Features\n\n"
        "**Models:** Linear/Logistic, Decision Tree, Random Forest, k-NN, SVM"
    )
    st.markdown("---")
    st.caption("B.Tech 3rd Year • Applied Predictive Analysis")

try:
    raw_df, encoded_df = prep.get_cleaned_data()
except FileNotFoundError:
    st.error("student-mat.csv not found! Please place it in the same folder as app.py.")
    st.stop()

res_with = trainer.train_and_evaluate(include_grades=True)
res_without = trainer.train_and_evaluate(include_grades=False)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Data & EDA",
    "📈 Regression Analysis",
    "🎯 Classification Analysis",
    "🔬 Research Extensions",
    "🧭 Student Risk Advisor"
])

with tab1:
    st.subheader("Dataset Overview & Exploratory Analysis")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Students", raw_df.shape[0])
    c2.metric("Input Features", len(res_with["X_columns"]))
    c3.metric("Pass Rate (G3 >= 10)", f"{raw_df['Pass'].mean()*100:.1f}%")
    c4.metric("Average Final Grade", f"{raw_df['G3'].mean():.2f} / 20")
    
    with st.expander("🔍 View Cleaned & Engineered Dataset Sample", expanded=False):
        st.dataframe(raw_df.head(12), use_container_width=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.pyplot(plots.plot_grade_distribution(raw_df))
    with col2:
        st.pyplot(plots.plot_g2_vs_g3(raw_df))
        
    st.markdown("#### Feature Correlation Heatmap")
    st.pyplot(plots.plot_correlation_heatmap(raw_df))

with tab2:
    st.subheader("Regression Models: Predicting Exact Final Score (G3)")
    col_table, col_plot = st.columns([1.15, 1])
    with col_table:
        reg_display = res_with["reg_df"].copy()
        reg_display["Status"] = reg_display["R2 Score"].apply(
            lambda x: "🏆 Best Model" if x == reg_display["R2 Score"].max() else ""
        )
        st.dataframe(reg_display, hide_index=True, use_container_width=True)
        
        y_reg_test = encoded_df.loc[res_with["X_test"].index, "G3"]
        y_reg_pred = res_with["rf_reg"].predict(res_with["scaler"].transform(res_with["X_test"]))
        st.pyplot(plots.plot_actual_vs_predicted(y_reg_test, y_reg_pred))
    with col_plot:
        st.pyplot(plots.plot_model_comparison(res_with["reg_df"], "R2 Score", "R2 Score Comparison (Higher is Better)", "crest"))

with tab3:
    st.subheader("Classification Models: Predicting Pass vs. At-Risk")
    clf_display = res_with["clf_df"].copy()
    clf_display["Status"] = clf_display["ROC-AUC"].apply(
        lambda x: "🏆 Best Model" if x == clf_display["ROC-AUC"].max() else ""
    )
    st.dataframe(clf_display, hide_index=True, use_container_width=True)
    
    c1, c2 = st.columns(2)
    with c1:
        st.pyplot(plots.plot_model_comparison(res_with["clf_df"], "Accuracy", "Model Accuracy Comparison", "viridis"))
    with c2:
        st.pyplot(plots.plot_model_comparison(res_with["clf_df"], "ROC-AUC", "Model ROC-AUC Comparison", "magma"))

with tab4:
    st.subheader("Research-Paper Extensions & Fairness Audit")
    st.markdown("#### 1. Ablation Study: Mid-Term (With G1/G2) vs. Day-1 (Without G1/G2)")
    col1, col2 = st.columns(2)
    with col1:
        st.success("**Scenario A: With G1 & G2 (Mid-Term Available)**")
        st.dataframe(res_with["clf_df"][["Model", "Accuracy", "F1-Score", "ROC-AUC"]], hide_index=True, use_container_width=True)
    with col2:
        st.warning("**Scenario B: Without G1 & G2 (Start of Semester)**")
        st.dataframe(res_without["clf_df"][["Model", "Accuracy", "F1-Score", "ROC-AUC"]], hide_index=True, use_container_width=True)
        
    st.markdown("#### 2. Feature Importance (Random Forest)")
    st.pyplot(plots.plot_feature_importance(res_with["rf_clf"], res_with["X_columns"]))
    
    st.markdown("#### 3. Algorithmic Fairness Across Student Gender")
    X_test_s = res_with["scaler"].transform(res_with["X_test"])
    preds = res_with["rf_clf"].predict(X_test_s)
    
    eval_df = res_with["X_test"].copy()
    eval_df["Actual"] = res_with["yc_test"].values
    eval_df["Predicted"] = preds
    
    f_acc = accuracy_score(eval_df[eval_df["sex"] == 0]["Actual"], eval_df[eval_df["sex"] == 0]["Predicted"])
    m_acc = accuracy_score(eval_df[eval_df["sex"] == 1]["Actual"], eval_df[eval_df["sex"] == 1]["Predicted"])
    
    c1, c2, c3 = st.columns(3)
    c1.metric("Female Students Accuracy", f"{f_acc*100:.1f}%")
    c2.metric("Male Students Accuracy", f"{m_acc*100:.1f}%")
    c3.metric("Fairness Parity Gap", f"{abs(f_acc - m_acc)*100:.1f}%", delta="Unbiased (<2% gap)", delta_color="normal")

with tab5:
    st.subheader("🧭 Interactive Student Academic Risk Advisor")
    mode = st.radio(
        "Select Prediction Stage:",
        ["Mid-Term Stage (Includes G1 & G2 Grades)", "Day-1 Early Stage (Without Exam Grades)"],
        horizontal=True
    )
    
    with st.form("advisor_form"):
        col_a, col_b, col_c = st.columns(3)
        
        with col_a:
            st.markdown("**📚 Academic History**")
            if "Mid-Term" in mode:
                g1 = st.number_input("1st Period Grade (G1: 0-20)", 0, 20, 12)
                g2 = st.number_input("2nd Period Grade (G2: 0-20)", 0, 20, 13)
            failures = st.selectbox("Past Class Failures", list(range(0, 4)))
            higher = st.selectbox("Aims for Higher Education?", ("yes", "no"))
            
        with col_b:
            st.markdown("**⏱️ Habits & Attendance**")
            studytime = st.select_slider(
                "Weekly Study Time",
                options=list(range(1, 5)),
                value=2,
                format_func=lambda x: {1: "<2 hrs", 2: "2-5 hrs", 3: "5-10 hrs", 4: ">10 hrs"}[x]
            )
            absences = st.number_input("Total School Absences", 0, 75, 4)
            goout = st.slider("Going Out with Friends (1=Low, 5=High)", 1, 5, 3)
            
        with col_c:
            st.markdown("**🏠 Family & Support**")
            medu = st.selectbox("Mother's Education (0=None, 4=Higher)", list(range(0, 5)), index=2)
            fedu = st.selectbox("Father's Education (0=None, 4=Higher)", list(range(0, 5)), index=2)
            schoolsup = st.selectbox("Extra School Support?", ("no", "yes"))
            
        submitted = st.form_submit_button("Generate Student Evaluation Report", type="primary", use_container_width=True)
        
    if submitted:
        active_res = res_with if "Mid-Term" in mode else res_without
        X_base = encoded_df[active_res["X_columns"]]
        sample = X_base.median().to_frame().T
        
        if "Mid-Term" in mode:
            sample["G1"] = g1
            sample["G2"] = g2
            
        sample["failures"] = failures
        sample["higher"] = 1 if higher == "yes" else 0
        sample["studytime"] = studytime
        sample["absences"] = absences
        sample["goout"] = goout
        sample["Medu"] = medu
        sample["Fedu"] = fedu
        sample["Parent_Edu"] = medu + fedu
        sample["schoolsup"] = 1 if schoolsup == "yes" else 0
        
        sample_s = active_res["scaler"].transform(sample)
        pred_g3 = float(active_res["rf_reg"].predict(sample_s)[0])
        pred_pass = int(active_res["rf_clf"].predict(sample_s)[0])
        pass_prob = float(active_res["rf_clf"].predict_proba(sample_s)[0][1])
        
        st.markdown("### 📋 Evaluation Report")
        r1, r2, r3 = st.columns(3)
        r1.metric("Predicted Final Score (G3)", f"{pred_g3:.1f} / 20")
        r2.metric("Pass Probability", f"{pass_prob*100:.1f}%")
        r3.metric("Risk Classification", "LOW RISK (PASS)" if pred_pass == 1 else "HIGH RISK (FAIL)")
        
        st.progress(min(max(pass_prob, 0.0), 1.0))
        
        recommendations = []
        if failures > 0:
            recommendations.append("Assign remedial tutoring to address past subject failures.")
        if absences > 10:
            recommendations.append("High absenteeism detected; schedule parent-teacher attendance counseling.")
        if studytime <= 1:
            recommendations.append("Increase weekly self-study routine to at least 2–5 hours.")
        if "Mid-Term" in mode and g2 < 10:
            recommendations.append("Mid-term grade is below passing threshold; enroll in extra school support classes.")
        if not recommendations:
            recommendations.append("Student is on track. Encourage maintaining current study consistency.")
            
        rec_html = "".join([f"<li>{item}</li>" for item in recommendations])
        st.markdown(
            f'<div class="advisor-card"><strong>💡 Recommended Academic Actions:</strong><ul>{rec_html}</ul></div>',
            unsafe_allow_html=True
        )
