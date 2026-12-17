import io, zipfile, urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="wide")
COLS = ["studytime", "failures", "absences", "G1", "G2"]

@st.cache_data
def load_data():
    url = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
    outer = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url).read()))
    inner = zipfile.ZipFile(io.BytesIO(outer.read("student.zip")))
    return pd.read_csv(inner.open("student-por.csv"), sep=";")

@st.cache_resource
def train(df):
    X_train, X_test, y_train, y_test = train_test_split(df[COLS], df["G3"], test_size=0.2, random_state=42)
    sc = StandardScaler().fit(X_train)
    A = np.c_[np.ones(len(X_train)), sc.transform(X_train)]
    B = np.c_[np.ones(len(X_test)), sc.transform(X_test)]
    y = y_train.to_numpy()

    # Normal Equation
    theta_ne = np.linalg.pinv(A.T @ A) @ A.T @ y
    # Gradient Descent
    theta_gd, costs = np.zeros(A.shape[1]), []
    for _ in range(1000):
        error = A @ theta_gd - y
        theta_gd -= 0.05 * (A.T @ error) / len(y)
        costs.append(np.mean(error ** 2) / 2)

    lin = LinearRegression().fit(X_train, y_train)
    preds = {"Normal Equation": B @ theta_ne, "Gradient Descent": B @ theta_gd,
             "Linear (sklearn)": lin.predict(X_test),
             "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1)).fit(X_train, y_train).predict(X_test),
             "Lasso": make_pipeline(StandardScaler(), Lasso(alpha=0.05)).fit(X_train, y_train).predict(X_test)}
    scores = pd.DataFrame([{"Model": n,
                            "RMSE": np.sqrt(np.mean((y_test - p) ** 2)),
                            "R2": 1 - np.sum((y_test - p) ** 2) / np.sum((y_test - y_test.mean()) ** 2)}
                           for n, p in preds.items()])

    yc_train, yc_test = (y_train >= 10).astype(int), (y_test >= 10).astype(int)
    grid = GridSearchCV(make_pipeline(StandardScaler(), KNeighborsClassifier()),
                        {"kneighborsclassifier__n_neighbors": list(range(3, 32, 2)),
                         "kneighborsclassifier__metric": ["euclidean", "manhattan"]},
                        scoring="roc_auc", cv=5).fit(X_train, yc_train)
    return lin, grid.best_estimator_, grid.best_params_, scores, costs, X_test, yc_test

df = load_data()
lin, knn, params, scores, costs, X_test, yc_test = train(df)

st.title("🎓 Student Performance Predictor")
st.caption("Machine Learning Lab Project | Shaheer Mujtaba (017014), IIU Islamabad")
tab1, tab2, tab3 = st.tabs(["Prediction", "Data Analysis", "Model Results"])

with tab1:
    c1, c2 = st.columns(2)
    study = c1.slider("Study time (1 = kam, 4 = zyada)", 1, 4, 2)
    fail = c1.slider("Pichle failures", 0, 3, 0)
    absent = c1.slider("Absences", 0, 32, 4)
    g1 = c2.slider("Term 1 marks (G1)", 0, 20, 11)
    g2 = c2.slider("Term 2 marks (G2)", 0, 20, 11)
    threshold = c2.slider("Pass threshold", 0.1, 0.9, 0.5)
    if st.button("Predict", type="primary"):
        row = pd.DataFrame([[study, fail, absent, g1, g2]], columns=COLS)
        marks = float(np.clip(lin.predict(row)[0], 0, 20))
        prob = knn.predict_proba(row)[0, 1]
        m1, m2 = st.columns(2)
        m1.metric("Predicted final marks", f"{marks:.1f} / 20")
        m2.metric("KNN pass score", f"{prob:.0%}")
        if prob >= threshold:
            st.success("Result: PASS ✅")
        else:
            st.error("Result: FAIL ❌")

with tab2:
    a, b, c = st.columns(3)
    a.metric("Students", len(df))
    b.metric("Average marks", f"{df['G3'].mean():.2f}")
    c.metric("Pass rate", f"{(df['G3'] >= 10).mean():.0%}")
    st.dataframe(df.head())
    st.subheader("Final marks distribution")
    st.bar_chart(df["G3"].value_counts().sort_index())
    st.subheader("Average marks by study time")
    st.bar_chart(df.groupby("studytime")["G3"].mean())
    st.subheader("Correlation")
    st.dataframe(df[COLS + ["G3"]].corr().round(2))

with tab3:
    st.subheader("Regression models")
    st.dataframe(scores.round(3), hide_index=True)
    st.subheader("Gradient Descent cost")
    st.line_chart(costs)
    st.subheader("KNN classification")
    p = knn.predict_proba(X_test)[:, 1]
    st.write(f"Best K: {params['kneighborsclassifier__n_neighbors']}, "
             f"Metric: {params['kneighborsclassifier__metric']}, AUC: {roc_auc_score(yc_test, p):.3f}")
    cm = confusion_matrix(yc_test, (p >= threshold).astype(int), labels=[0, 1])
    st.write("Confusion matrix (upar wale threshold par)")
    st.dataframe(pd.DataFrame(cm, index=["Actual Fail", "Actual Pass"], columns=["Pred Fail", "Pred Pass"]))
    fpr, tpr, _ = roc_curve(yc_test, p)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(fpr, tpr)
    ax.plot([0, 1], [0, 1], "--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    st.pyplot(fig, use_container_width=False)
