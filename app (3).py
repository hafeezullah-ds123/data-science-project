import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.svm import SVR, SVC
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import r2_score, accuracy_score, make_scorer

st.set_page_config(page_title="Advanced AutoML Pipeline", layout="wide")
st.title("🚀 Advanced AutoML Pipeline (Pro Version)")

# ================= Upload =================
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.dataframe(df.head())

    target_col = st.selectbox("🎯 Select Target Column", df.columns)

    if target_col:
        df = df.dropna(subset=[target_col])

        # ================= Detect Problem =================
        if df[target_col].dtype in ["int64", "float64"] and df[target_col].nunique() > 10:
            problem_type = "Regression"
        else:
            problem_type = "Classification"

        st.success(f"Detected: **{problem_type}**")

        # ================= Cleaning =================
        df = df.drop_duplicates()

        num_cols_all = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
        if target_col in num_cols_all:
            num_cols_all.remove(target_col)

        def remove_outliers_iqr(data, cols):
            for c in cols:
                Q1, Q3 = data[c].quantile([0.25, 0.75])
                IQR = Q3 - Q1
                data = data[(data[c] >= Q1 - 1.5*IQR) & (data[c] <= Q3 + 1.5*IQR)]
            return data

        df = remove_outliers_iqr(df, num_cols_all)

        X = df.drop(columns=[target_col])
        y = df[target_col]

        if problem_type == "Classification":
            y = LabelEncoder().fit_transform(y)

        num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
        cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

        # ================= Preprocessing =================
        preprocessor = ColumnTransformer([
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="mean")),
                ("scaler", StandardScaler())
            ]), num_cols),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore"))
            ]), cat_cols)
        ])

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # ================= Models =================
        if problem_type == "Regression":
            models = {
                "Linear Regression": LinearRegression(),
                "Decision Tree": DecisionTreeRegressor(),
                "Random Forest": RandomForestRegressor(random_state=42),
                "SVM": SVR()
            }
            scoring = make_scorer(r2_score)
        else:
            models = {
                "Logistic Regression": LogisticRegression(max_iter=1000),
                "Decision Tree": DecisionTreeClassifier(),
                "Random Forest": RandomForestClassifier(random_state=42),
                "SVM": SVC(),
                "Naive Bayes": GaussianNB()
            }
            scoring = make_scorer(accuracy_score)

        # ================= CV Evaluation =================
        st.subheader("📊 Model Comparison")

        best_score, best_pipe, best_name = -np.inf, None, None

        for name, model in models.items():
            pipe = Pipeline([("prep", preprocessor), ("model", model)])
            try:
                cv = min(5, len(y_train))
                if problem_type == "Classification":
                    cv = min(cv, np.bincount(y_train).min())

                scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring=scoring)
                score = scores.mean()
                st.write(f"**{name}** → {score:.4f}")

                if score > best_score:
                    best_score, best_pipe, best_name = score, pipe, name
            except:
                st.warning(f"{name} failed CV")

        st.success(f"🏆 Best Base Model: **{best_name}**")

        # ================= Hyperparameter Tuning =================
        st.subheader("⚙️ Hyperparameter Tuning")

        param_grids = {
            "Random Forest": {"model__n_estimators": [50, 100], "model__max_depth": [None, 10]},
            "Decision Tree": {"model__max_depth": [None, 5, 10]},
            "SVM": {"model__C": [0.1, 1]}
        }

        if best_name in param_grids:
            grid = GridSearchCV(
                best_pipe,
                param_grids[best_name],
                cv=3,
                scoring=scoring
            )
            grid.fit(X_train, y_train)
            best_pipe = grid.best_estimator_
            st.info(f"Best Params: {grid.best_params_}")
        else:
            best_pipe.fit(X_train, y_train)

        # ================= Feature Importance =================
        st.subheader("📈 Feature Importance")

        model = best_pipe.named_steps["model"]

        if hasattr(model, "feature_importances_"):
            features = best_pipe.named_steps["prep"].get_feature_names_out()
            imp = model.feature_importances_

            fi = pd.DataFrame({"Feature": features, "Importance": imp}).sort_values(
                "Importance", ascending=False
            ).head(20)

            st.bar_chart(fi.set_index("Feature"))

        elif hasattr(model, "coef_"):
            features = best_pipe.named_steps["prep"].get_feature_names_out()
            coef = np.abs(model.coef_).flatten()

            fi = pd.DataFrame({"Feature": features, "Importance": coef}).sort_values(
                "Importance", ascending=False
            ).head(20)

            st.bar_chart(fi.set_index("Feature"))

        else:
            st.info("Feature importance not supported for this model.")

        # ================= Save Model =================
        joblib.dump(best_pipe, "best_model.pkl")
        st.download_button(
            "⬇️ Download Trained Model (.pkl)",
            data=open("best_model.pkl", "rb"),
            file_name="best_model.pkl"
        )

        st.success("✅ Advanced AutoML Pipeline Completed")
