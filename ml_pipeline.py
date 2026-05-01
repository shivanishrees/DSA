"""
ML Pipeline — hardcoded for healthcare_dataset.csv
====================================================
Speed decisions:
 - NO cross_val_score in train loop (was 9 extra model fits = 80% of total time)
 - Preprocessing fully vectorised — zero .apply() calls
 - Fixed lookup dicts for blood type / gender (no LabelEncoder overhead)
 - RF: 100 trees, n_jobs=-1 (all cores)
 - HistGradientBoostingClassifier instead of GradientBoostingClassifier (10-40x faster)
 - LR: saga solver, max_iter=300
 - float32 arrays (half RAM vs float64)
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings("ignore")

# ── Fixed mappings — YOUR dataset's exact values ───────────────────────────
BLOOD_TYPE_MAP = {"A+": 0, "A-": 1, "AB+": 2, "AB-": 3,
                  "B+": 4, "B-": 5,  "O+": 6, "O-": 7}
GENDER_MAP     = {"Male": 0, "Female": 1}
AGE_BINS       = [0, 17, 35, 55, 75, 200]
AGE_LABELS     = [0,  1,  2,  3,   4]

DATASET_FILENAME = "healthcare_dataset.csv"


def load_dataset(app_dir: str) -> pd.DataFrame:
    path = os.path.join(app_dir, DATASET_FILENAME)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            f"Place '{DATASET_FILENAME}' in the application folder."
        )
    return pd.read_csv(path)


class DiseaseRiskML:
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.trained = False
        self.models: dict = {}
        self.results: dict = {}
        self.feature_names: list = []
        self.label_enc = LabelEncoder()
        self.scaler    = StandardScaler()
        self._hosp_map: dict = {}
        self._ins_map:  dict = {}
        self.X_train = self.X_test = self.y_train = self.y_test = None
        self.feature_importances: dict = {}

    # ── Vectorised preprocessing — NO .apply() ────────────────────────────
    def _preprocess(self):
        df = self.df

        age_group   = pd.cut(df["Age"], bins=AGE_BINS,
                             labels=AGE_LABELS, right=True
                             ).astype(float).fillna(2)
        gender_enc  = df["Gender"].map(GENDER_MAP).fillna(0)
        bt_enc      = df["Blood Type"].map(BLOOD_TYPE_MAP).fillna(0)

        dates       = pd.to_datetime(df["Date of Admission"], errors="coerce")
        admit_month = dates.dt.month.fillna(6)
        admit_year  = dates.dt.year.fillna(2021)

        billing_log = np.log1p(df["Billing Amount"].clip(lower=0).fillna(0))

        # Build maps from the actual unique values in THIS dataset
        self._hosp_map = {h: i for i, h in
                          enumerate(sorted(df["Hospital"].dropna().unique()))}
        self._ins_map  = {v: i for i, v in
                          enumerate(sorted(df["Insurance Provider"].dropna().unique()))}
        hosp_enc = df["Hospital"].map(self._hosp_map).fillna(0)
        ins_enc  = df["Insurance Provider"].map(self._ins_map).fillna(0)

        self.feature_names = [
            "Age", "Age_Group", "Gender", "Blood_Type",
            "Billing_Log", "Admit_Month", "Admit_Year",
            "Hospital", "Insurance",
        ]

        X = np.column_stack([
            df["Age"].fillna(df["Age"].median()).values,
            age_group.values,
            gender_enc.values,
            bt_enc.values,
            billing_log.values,
            admit_month.values,
            admit_year.values,
            hosp_enc.values,
            ins_enc.values,
        ]).astype(np.float32)

        y = self.label_enc.fit_transform(
            df["Medical Condition"].fillna("Unknown")
        )
        return self.scaler.fit_transform(X), y

    # ── Train — single 80/20 split, no CV loop ────────────────────────────
    def train_all(self) -> dict:
        X, y = self._preprocess()

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        model_defs = {
            "Random Forest": RandomForestClassifier(
                n_estimators=100, max_depth=10,
                min_samples_leaf=5, class_weight="balanced",
                random_state=42, n_jobs=-1
            ),
            "Logistic Regression": LogisticRegression(
                solver="saga", max_iter=300, C=1.0,
                class_weight="balanced", random_state=42, n_jobs=-1
            ),
            "Gradient Boosting": HistGradientBoostingClassifier(
                max_iter=100, max_depth=6,
                learning_rate=0.1, min_samples_leaf=20,
                random_state=42
            ),
        }

        acc_results = {}
        for name, model in model_defs.items():
            model.fit(self.X_train, self.y_train)
            self.models[name] = model

            y_pred  = model.predict(self.X_test)
            y_train_pred = model.predict(self.X_train)
            test_acc  = float(accuracy_score(self.y_test,  y_pred))
            train_acc = float(accuracy_score(self.y_train, y_train_pred))

            self.results[name] = {
                "accuracy":              test_acc,
                "cv_mean":               test_acc,   # shown in dashboard as Test Acc
                "cv_std":                abs(train_acc - test_acc),
                "classification_report": classification_report(
                    self.y_test, y_pred,
                    target_names=self.label_enc.classes_, zero_division=0
                ),
                "confusion_matrix":      confusion_matrix(self.y_test, y_pred),
                "y_pred":                y_pred,
            }
            acc_results[f"{name} Test Acc"] = round(test_acc, 4)

        self.feature_importances = dict(zip(
            self.feature_names,
            self.models["Random Forest"].feature_importances_
        ))
        self.trained = True
        return acc_results

    # ── Predict for one patient ────────────────────────────────────────────
    def predict_risk(self, age: int, gender: str, blood_type: str,
                     billing_amount: float,
                     hospital: str = "",
                     insurance: str = "",
                     admit_month: int = 6,
                     admit_year: int  = 2024,
                     model_name: str  = "Random Forest") -> list:
        if not self.trained:
            raise RuntimeError("Train the models first.")

        age_grp = next(
            (lbl for (lo, hi), lbl in
             zip(zip(AGE_BINS, AGE_BINS[1:]), AGE_LABELS) if lo < age <= hi),
            2
        )
        row = np.array([[
            float(age), float(age_grp),
            float(GENDER_MAP.get(gender, 0)),
            float(BLOOD_TYPE_MAP.get(blood_type, 0)),
            float(np.log1p(max(billing_amount, 0))),
            float(admit_month), float(admit_year),
            float(self._hosp_map.get(hospital, 0)),
            float(self._ins_map.get(insurance, 0)),
        ]], dtype=np.float32)

        proba   = self.models[model_name].predict_proba(
            self.scaler.transform(row)
        )[0]
        classes = self.label_enc.classes_
        top     = np.argsort(proba)[::-1][:5]
        return [(classes[i], round(float(proba[i]) * 100, 1)) for i in top]
