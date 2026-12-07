"""
GST Tax Evasion Detection and Economic Anomaly Prediction System
ML Service - FastAPI Backend
"""
import json
import os
import pickle
import time
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")

app = FastAPI(title="GST Fraud Detection ML Service")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
DATA_CACHE = {}
MODELS_CACHE = {}
RESULTS_CACHE = {}

OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================
# DATA GENERATION
# ============================================================
def generate_gst_dataset(n_samples=5000, seed=42):
    """Generate synthetic GST transaction dataset"""
    np.random.seed(seed)
    
    states = [
        "Maharashtra", "Gujarat", "Karnataka", "Tamil Nadu", "Uttar Pradesh",
        "Rajasthan", "Madhya Pradesh", "West Bengal", "Telangana", "Haryana",
        "Delhi", "Punjab", "Kerala", "Andhra Pradesh", "Bihar",
        "Odisha", "Chhattisgarh", "Jharkhand", "Uttarakhand", "Himachal Pradesh"
    ]
    
    industries = [
        "Manufacturing", "Trading", "IT Services", "Textiles", "Chemicals",
        "Food Processing", "Construction", "Pharmaceuticals", "Automobile",
        "Electronics", "Steel", "Cement", "Agriculture", "Logistics",
        "Mining", "Petroleum", "Banking", "Healthcare", "Education", "Retail"
    ]
    
    fraud_rate = 0.15
    n_fraud = int(n_samples * fraud_rate)
    n_genuine = n_samples - n_fraud
    
    data = []
    base_date = datetime(2022, 1, 1)
    
    # Generate genuine transactions
    for i in range(n_genuine):
        state = np.random.choice(states)
        industry = np.random.choice(industries)
        annual_turnover = np.random.lognormal(mean=12, sigma=1.5)
        transaction_amount = np.random.lognormal(mean=9, sigma=1.2)
        gst_rate = np.random.choice([0.05, 0.12, 0.18, 0.28])
        gst_amount = transaction_amount * gst_rate
        
        intra_state = np.random.random() > 0.4
        if intra_state:
            cgst = gst_amount / 2
            sgst = gst_amount / 2
            igst = 0
        else:
            cgst = 0
            sgst = 0
            igst = gst_amount
        
        itc_claimed = gst_amount * np.random.uniform(0.6, 1.0)
        itc_utilized = itc_claimed * np.random.uniform(0.7, 1.0)
        
        filing_delay = np.random.choice([0, 0, 0, 1, 1, 2, 3, 5], p=[0.3, 0.25, 0.15, 0.1, 0.08, 0.05, 0.04, 0.03])
        prev_violations = np.random.choice([0, 0, 0, 0, 1], p=[0.7, 0.1, 0.08, 0.07, 0.05])
        tx_frequency = np.random.poisson(lam=15) + 1
        
        invoice_date = base_date + timedelta(days=np.random.randint(0, 730))
        
        data.append({
            "taxpayer_id": f"TP{10000 + i:06d}",
            "gstin": f"{np.random.randint(10,37):02d}AABC{np.random.randint(1000,9999)}C1Z{np.random.randint(0,9)}",
            "invoice_number": f"INV-{np.random.randint(100000, 999999)}",
            "invoice_date": invoice_date.strftime("%Y-%m-%d"),
            "seller_id": f"S{np.random.randint(1000,9999)}",
            "buyer_id": f"B{np.random.randint(1000,9999)}",
            "transaction_amount": round(transaction_amount, 2),
            "gst_amount": round(gst_amount, 2),
            "cgst": round(cgst, 2),
            "sgst": round(sgst, 2),
            "igst": round(igst, 2),
            "tax_filing_history": np.random.choice(["Regular", "Regular", "Regular", "Delayed", "Missing"], p=[0.6, 0.15, 0.1, 0.1, 0.05]),
            "industry_type": industry,
            "state": state,
            "return_filing_delay": filing_delay,
            "itc_claimed": round(itc_claimed, 2),
            "itc_utilized": round(itc_utilized, 2),
            "previous_violations": prev_violations,
            "annual_turnover": round(annual_turnover, 2),
            "transaction_frequency": tx_frequency,
            "fraud_label": 0
        })
    
    # Generate fraudulent transactions
    for i in range(n_fraud):
        state = np.random.choice(states, p=[0.17, 0.12, 0.08, 0.08, 0.08, 0.06, 0.05, 0.05, 0.05, 0.04,
                                              0.04, 0.03, 0.03, 0.03, 0.02, 0.02, 0.02, 0.015, 0.01, 0.005])
        industry = np.random.choice(industries, p=[0.05, 0.2, 0.05, 0.15, 0.1, 0.05, 0.1, 0.05, 0.03, 0.03,
                                                     0.03, 0.03, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01, 0.01, 0.02])
        annual_turnover = np.random.lognormal(mean=10, sigma=2.0)
        transaction_amount = np.random.lognormal(mean=10, sigma=2.5)
        gst_rate = np.random.choice([0.05, 0.12, 0.18, 0.28], p=[0.1, 0.2, 0.4, 0.3])
        gst_amount = transaction_amount * gst_rate
        tx_frequency = np.random.poisson(lam=20) + 1
        filing_delay = np.random.randint(5, 30)
        prev_violations = np.random.randint(1, 4)
        
        # Fraud patterns: inflated ITC, circular trading, fake invoices
        fraud_type = np.random.choice(["inflated_itc", "circular_trading", "fake_invoice", "shell_company"])
        
        if fraud_type == "inflated_itc":
            itc_claimed = gst_amount * np.random.uniform(1.2, 3.0)
            itc_utilized = itc_claimed * np.random.uniform(0.5, 0.9)
            filing_delay = np.random.choice([5, 10, 15, 20, 30])
            prev_violations = np.random.randint(1, 5)
        elif fraud_type == "circular_trading":
            itc_claimed = gst_amount * np.random.uniform(0.9, 1.5)
            itc_utilized = itc_claimed * np.random.uniform(0.8, 1.2)
            tx_frequency = np.random.randint(50, 200)
            filing_delay = np.random.randint(0, 10)
            prev_violations = np.random.randint(0, 3)
        elif fraud_type == "fake_invoice":
            transaction_amount = np.random.lognormal(mean=11, sigma=2.0)
            gst_amount = transaction_amount * gst_rate
            itc_claimed = gst_amount * np.random.uniform(1.5, 4.0)
            itc_utilized = itc_claimed * np.random.uniform(0.3, 0.8)
            filing_delay = np.random.choice([0, 1, 30, 60])
            prev_violations = np.random.randint(0, 2)
        else:  # shell_company
            annual_turnover = np.random.lognormal(mean=8, sigma=1.0)
            itc_claimed = gst_amount * np.random.uniform(2.0, 5.0)
            itc_utilized = itc_claimed * np.random.uniform(0.1, 0.5)
            filing_delay = np.random.choice([30, 60, 90, 180])
            prev_violations = np.random.randint(2, 6)
            tx_frequency = np.random.randint(1, 5)
        
        intra_state = np.random.random() > 0.5
        if intra_state:
            cgst = gst_amount / 2
            sgst = gst_amount / 2
            igst = 0
        else:
            cgst = 0
            sgst = 0
            igst = gst_amount
        
        invoice_date = base_date + timedelta(days=np.random.randint(0, 730))
        
        data.append({
            "taxpayer_id": f"TP{20000 + i:06d}",
            "gstin": f"{np.random.randint(10,37):02d}XXYZ{np.random.randint(1000,9999)}C1Z{np.random.randint(0,9)}",
            "invoice_number": f"INV-{np.random.randint(100000, 999999)}",
            "invoice_date": invoice_date.strftime("%Y-%m-%d"),
            "seller_id": f"S{np.random.randint(1000,9999)}",
            "buyer_id": f"B{np.random.randint(1000,9999)}",
            "transaction_amount": round(transaction_amount, 2),
            "gst_amount": round(gst_amount, 2),
            "cgst": round(cgst, 2),
            "sgst": round(sgst, 2),
            "igst": round(igst, 2),
            "tax_filing_history": np.random.choice(["Delayed", "Missing", "Missing"], p=[0.3, 0.5, 0.2]),
            "industry_type": industry,
            "state": state,
            "return_filing_delay": filing_delay,
            "itc_claimed": round(itc_claimed, 2),
            "itc_utilized": round(itc_utilized, 2),
            "previous_violations": prev_violations,
            "annual_turnover": round(annual_turnover, 2),
            "transaction_frequency": tx_frequency,
            "fraud_label": 1
        })
    
    df = pd.DataFrame(data)

    # Include subtle fraud and legitimate irregularities so the benchmark is not trivially separable.
    rng = np.random.default_rng(seed)
    fraud_indices = df.index[df["fraud_label"] == 1].to_numpy()
    genuine_indices = df.index[df["fraud_label"] == 0].to_numpy()
    subtle_fraud = rng.choice(
        fraud_indices, size=int(len(fraud_indices) * 0.25), replace=False
    )
    irregular_genuine = rng.choice(
        genuine_indices, size=int(len(genuine_indices) * 0.08), replace=False
    )

    for indices, fraud_profile in (
        (subtle_fraud, True),
        (irregular_genuine, False),
    ):
        count = len(indices)
        delay_high = 9 if fraud_profile else 16
        itc_low, itc_high = (0.75, 1.35) if fraud_profile else (0.9, 1.6)
        filing_options = (
            ["Regular", "Regular", "Delayed"]
            if fraud_profile
            else ["Regular", "Delayed", "Missing"]
        )
        df.loc[indices, "return_filing_delay"] = rng.integers(0, delay_high, size=count)
        df.loc[indices, "previous_violations"] = rng.integers(0, 2, size=count)
        df.loc[indices, "itc_claimed"] = (
            df.loc[indices, "gst_amount"].to_numpy()
            * rng.uniform(itc_low, itc_high, size=count)
        )
        df.loc[indices, "itc_utilized"] = (
            df.loc[indices, "itc_claimed"].to_numpy()
            * rng.uniform(0.65, 1.05, size=count)
        )
        df.loc[indices, "transaction_frequency"] = rng.poisson(16, size=count) + 1
        df.loc[indices, "annual_turnover"] = rng.lognormal(
            mean=12, sigma=1.5, size=count
        )
        df.loc[indices, "tax_filing_history"] = rng.choice(
            filing_options, size=count
        )

    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


# ============================================================
# DATA PREPROCESSING
# ============================================================
def preprocess_data(df):
    """Preprocess the GST dataset"""
    # Feature engineering
    df["itc_ratio"] = df["itc_claimed"] / (df["gst_amount"] + 1)
    df["itc_utilization_rate"] = df["itc_utilized"] / (df["itc_claimed"] + 1)
    df["gst_to_amount_ratio"] = df["gst_amount"] / (df["transaction_amount"] + 1)
    df["turnover_per_tx"] = df["annual_turnover"] / (df["transaction_frequency"] + 1)
    df["is_intra_state"] = (df["igst"] == 0).astype(int)
    df["month"] = pd.to_datetime(df["invoice_date"]).dt.month
    df["quarter"] = pd.to_datetime(df["invoice_date"]).dt.quarter
    df["year"] = pd.to_datetime(df["invoice_date"]).dt.year
    
    # Encode categorical variables
    le_industry = LabelEncoder()
    le_state = LabelEncoder()
    le_filing = LabelEncoder()
    
    df["industry_encoded"] = le_industry.fit_transform(df["industry_type"])
    df["state_encoded"] = le_state.fit_transform(df["state"])
    df["filing_encoded"] = le_filing.fit_transform(df["tax_filing_history"])
    
    # Features for modeling
    feature_cols = [
        "transaction_amount", "gst_amount", "cgst", "sgst", "igst",
        "return_filing_delay", "itc_claimed", "itc_utilized",
        "previous_violations", "annual_turnover", "transaction_frequency",
        "itc_ratio", "itc_utilization_rate", "gst_to_amount_ratio",
        "turnover_per_tx", "is_intra_state", "industry_encoded",
        "state_encoded", "filing_encoded", "month", "quarter"
    ]
    
    X = df[feature_cols].copy()
    y = df["fraud_label"].copy()
    
    # Handle infinities and NaN
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0)
    
    return df, X, y, feature_cols, le_industry, le_state, le_filing


# ============================================================
# MODEL TRAINING
# ============================================================
def train_models(X_train, X_test, y_train, y_test, feature_cols):
    """Train all models and return results"""
    results = {}
    trained_models = {}
    
    models_config = {
        "Logistic Regression": LogisticRegression(
            max_iter=1500, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=160, max_depth=18, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=42, n_jobs=-1
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=160, max_depth=4, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.85, eval_metric="logloss",
            random_state=42, n_jobs=-1
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=160, num_leaves=31, learning_rate=0.05,
            class_weight="balanced", random_state=42, verbose=-1
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=4, class_weight="balanced",
            random_state=42
        ),
        "SVM": SVC(probability=True, class_weight="balanced", random_state=42),
        "Neural Network": MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True,
            random_state=42
        ),
    }
    
    for name, model in models_config.items():
        print(f"Training {name}...")
        started_at = time.perf_counter()
        model.fit(X_train, y_train)
        training_time = time.perf_counter() - started_at
        train_pred = model.predict(X_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred
        
        train_acc = accuracy_score(y_train, train_pred)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_prob) if len(np.unique(y_test)) > 1 else 0
        
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred)
        
        results[name] = {
            "training_accuracy": round(train_acc, 4),
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "roc_auc": round(roc_auc, 4),
            "training_time_seconds": round(training_time, 4),
            "training_samples_per_second": round(len(X_train) / max(training_time, 1e-9), 2),
            "confusion_matrix": cm.tolist(),
            "roc_curve": {
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist()
            },
            "y_pred": y_pred.tolist(),
            "y_prob": y_prob.tolist()
        }
        trained_models[name] = model
    
    return results, trained_models


# ============================================================
# ANOMALY DETECTION
# ============================================================
def detect_anomalies(X, feature_cols):
    """Run anomaly detection algorithms"""
    anomaly_results = {}
    
    # Isolation Forest
    print("Running Isolation Forest...")
    iso_forest = IsolationForest(contamination=0.15, random_state=42, n_jobs=-1)
    iso_preds = iso_forest.fit_predict(X)
    iso_scores = iso_forest.decision_function(X)
    anomaly_results["Isolation Forest"] = {
        "predictions": (iso_preds == -1).astype(int).tolist(),
        "scores": iso_scores.tolist(),
        "n_anomalies": int((iso_preds == -1).sum()),
        "anomaly_rate": round((iso_preds == -1).mean() * 100, 2)
    }
    
    # Local Outlier Factor
    print("Running LOF...")
    from sklearn.neighbors import LocalOutlierFactor
    lof = LocalOutlierFactor(contamination=0.15, n_jobs=-1)
    lof_preds = lof.fit_predict(X)
    lof_scores = lof.negative_outlier_factor_
    anomaly_results["LOF"] = {
        "predictions": (lof_preds == -1).astype(int).tolist(),
        "scores": lof_scores.tolist(),
        "n_anomalies": int((lof_preds == -1).sum()),
        "anomaly_rate": round((lof_preds == -1).mean() * 100, 2)
    }
    
    # One-Class SVM
    print("Running One-Class SVM...")
    from sklearn.svm import OneClassSVM
    ocsvm = OneClassSVM(nu=0.15, kernel="rbf")
    ocsvm_preds = ocsvm.fit_predict(X)
    ocsvm_scores = ocsvm.decision_function(X)
    anomaly_results["One-Class SVM"] = {
        "predictions": (ocsvm_preds == -1).astype(int).tolist(),
        "scores": ocsvm_scores.tolist(),
        "n_anomalies": int((ocsvm_preds == -1).sum()),
        "anomaly_rate": round((ocsvm_preds == -1).mean() * 100, 2)
    }
    
    # Ensemble anomaly detection
    all_preds = []
    for algo in anomaly_results:
        all_preds.append(np.array(anomaly_results[algo]["predictions"]))
    ensemble_preds = (np.sum(all_preds, axis=0) >= 2).astype(int)
    anomaly_results["Ensemble"] = {
        "predictions": ensemble_preds.tolist(),
        "n_anomalies": int(ensemble_preds.sum()),
        "anomaly_rate": round(ensemble_preds.mean() * 100, 2)
    }
    
    return anomaly_results


# ============================================================
# SHAP EXPLAINABILITY
# ============================================================
def compute_shap_values(trained_models, X_scaled, feature_cols, n_samples=500):
    """
    Compute SHAP feature importance.
    Uses TreeExplainer for compatible tree models and
    falls back safely if SHAP/XGBoost compatibility causes an error.
    """

    print("Computing SHAP values...")

    # Limit number of samples for faster computation
    X_sample = X_scaled[:min(n_samples, len(X_scaled))]

    # Try XGBoost first
    chosen_model = None
    chosen_name = None

    if "XGBoost" in trained_models:
        chosen_model = trained_models["XGBoost"]
        chosen_name = "XGBoost"
    else:
        # Fall back to Random Forest
        if "Random Forest" in trained_models:
            chosen_model = trained_models["Random Forest"]
            chosen_name = "Random Forest"

    if chosen_model is None:
        print("No suitable tree model available for SHAP.")
        return {
            "feature_importance": [],
            "method": "SHAP unavailable"
        }

    print(f"  Using {chosen_name} for SHAP analysis...")

    try:
        try:
            explainer = shap.TreeExplainer(chosen_model)
            shap_values = explainer.shap_values(X_sample)
        except Exception as e:
            if chosen_name != "XGBoost" or "Random Forest" not in trained_models:
                raise
            print(f"  XGBoost SHAP is incompatible; retrying with Random Forest: {e}")
            chosen_model = trained_models["Random Forest"]
            chosen_name = "Random Forest"
            shap_values = shap.TreeExplainer(chosen_model).shap_values(X_sample)

        # Handle binary classification SHAP output
        if isinstance(shap_values, list):
            values = shap_values[-1]
        elif len(getattr(shap_values, "shape", [])) == 3:
            values = shap_values[:, :, -1]
        else:
            values = shap_values

        # Mean absolute SHAP importance
        importance = np.abs(values).mean(axis=0)

        feature_importance = []

        for feature, value in zip(feature_cols, importance):
            feature_importance.append({
                "feature": feature,
                "importance": float(value)
            })

        # Sort by importance
        feature_importance.sort(
            key=lambda x: x["importance"],
            reverse=True
        )

        print("  SHAP computation completed successfully.")

        return {
            "feature_importance": feature_importance,
            "method": "TreeExplainer",
            "model": chosen_name
        }

    except Exception as e:

        print(f"  SHAP TreeExplainer failed: {e}")
        print("  Falling back to model feature importance...")

        # Safe fallback for tree models
        if hasattr(chosen_model, "feature_importances_"):

            importance = chosen_model.feature_importances_

            feature_importance = []

            for feature, value in zip(feature_cols, importance):
                feature_importance.append({
                    "feature": feature,
                    "importance": float(value)
                })

            feature_importance.sort(
                key=lambda x: x["importance"],
                reverse=True
            )

            return {
                "feature_importance": feature_importance,
                "method": "Tree Feature Importance (SHAP fallback)",
                "model": chosen_name,
                "warning": str(e)
            }

        # Last fallback
        return {
            "feature_importance": [],
            "method": "SHAP unavailable",
            "error": str(e)
        }
# ============================================================
# RISK SCORING
# ============================================================
def compute_risk_scores(df, anomaly_results, model_results, best_model_name, X, X_scaled, feature_cols, best_model):
    """Compute risk scores for taxpayers"""
    # Get best model predictions on full dataset
    y_prob_full = best_model.predict_proba(X_scaled)[:, 1] if hasattr(best_model, "predict_proba") else best_model.predict(X_scaled).astype(float)
    
    # Ensemble anomaly score
    anomaly_score = np.zeros(len(df))
    for algo in ["Isolation Forest", "LOF", "One-Class SVM"]:
        if algo in anomaly_results:
            preds = np.array(anomaly_results[algo]["predictions"])
            scores = np.array(anomaly_results[algo].get("scores", [0] * len(df)))
            # Normalize scores to 0-1
            if scores.min() != scores.max():
                norm_scores = (scores - scores.min()) / (scores.max() - scores.min())
            else:
                norm_scores = np.zeros(len(scores))
            anomaly_score += preds * 0.3 + norm_scores * 0.1
    
    # Risk score = 0.6 * fraud_probability + 0.25 * anomaly_score + 0.15 * rule_based
    # Rule-based: high ITC ratio, filing delays, previous violations
    rule_score = (
        (df["itc_ratio"] > 1.5).astype(float) * 0.3 +
        (df["return_filing_delay"] > 10).astype(float) * 0.2 +
        (df["previous_violations"] > 1).astype(float) * 0.3 +
        (df["tax_filing_history"] == "Missing").astype(float) * 0.2
    ).values
    
    risk_scores = 0.6 * y_prob_full + 0.25 * anomaly_score + 0.15 * rule_score
    risk_scores = np.clip(risk_scores, 0, 1)
    
    # Risk categories
    risk_categories = pd.cut(risk_scores, bins=[0, 0.3, 0.6, 0.8, 1.0],
                              labels=["Low", "Medium", "High", "Critical"])
    
    risk_df = pd.DataFrame({
        "taxpayer_id": df["taxpayer_id"],
        "gstin": df["gstin"],
        "state": df["state"],
        "industry_type": df["industry_type"],
        "fraud_probability": np.round(y_prob_full, 4),
        "anomaly_score": np.round(anomaly_score, 4),
        "risk_score": np.round(risk_scores, 4),
        "risk_category": risk_categories.astype(str),
        "transaction_amount": df["transaction_amount"],
        "itc_claimed": df["itc_claimed"],
        "previous_violations": df["previous_violations"],
        "return_filing_delay": df["return_filing_delay"],
        "actual_label": df["fraud_label"]
    })
    
    risk_df = risk_df.sort_values("risk_score", ascending=False).reset_index(drop=True)
    
    return risk_df


# ============================================================
# EDA COMPUTATIONS
# ============================================================
def compute_eda(df, feature_cols):
    """Compute EDA statistics"""
    eda = {}
    
    # Class distribution
    fraud_counts = df["fraud_label"].value_counts()
    eda["class_distribution"] = {
        "genuine": int(fraud_counts.get(0, 0)),
        "fraudulent": int(fraud_counts.get(1, 0)),
        "fraud_rate": round(df["fraud_label"].mean() * 100, 2)
    }
    
    # Correlation matrix (top features)
    corr_cols = ["transaction_amount", "gst_amount", "itc_claimed", "itc_utilized",
                  "return_filing_delay", "previous_violations", "annual_turnover",
                  "transaction_frequency", "itc_ratio", "fraud_label"]
    corr_matrix = df[corr_cols].corr().round(3)
    eda["correlation"] = {
        "features": corr_cols,
        "matrix": corr_matrix.values.tolist()
    }
    
    # Fraud trends by month
    df["invoice_date_parsed"] = pd.to_datetime(df["invoice_date"])
    monthly_fraud = df.groupby([df["invoice_date_parsed"].dt.to_period("M")]).agg(
        total=("fraud_label", "count"),
        fraud=("fraud_label", "sum")
    ).reset_index()
    monthly_fraud["month"] = monthly_fraud["invoice_date_parsed"].astype(str)
    eda["fraud_trends"] = {
        "months": monthly_fraud["month"].tolist(),
        "total_transactions": monthly_fraud["total"].tolist(),
        "fraud_transactions": monthly_fraud["fraud"].tolist(),
        "fraud_rate": (monthly_fraud["fraud"] / monthly_fraud["total"] * 100).round(2).tolist()
    }
    
    # Industry-wise fraud analysis
    industry_fraud = df.groupby("industry_type").agg(
        total=("fraud_label", "count"),
        fraud=("fraud_label", "sum"),
        avg_amount=("transaction_amount", "mean"),
        avg_itc_ratio=("itc_ratio", "mean")
    ).reset_index()
    industry_fraud["fraud_rate"] = (industry_fraud["fraud"] / industry_fraud["total"] * 100).round(2)
    eda["industry_analysis"] = {
        "industries": industry_fraud["industry_type"].tolist(),
        "total_transactions": industry_fraud["total"].tolist(),
        "fraud_transactions": industry_fraud["fraud"].tolist(),
        "fraud_rates": industry_fraud["fraud_rate"].tolist(),
        "avg_amounts": industry_fraud["avg_amount"].round(2).tolist(),
        "avg_itc_ratios": industry_fraud["avg_itc_ratio"].round(4).tolist()
    }
    
    # State-wise fraud analysis
    state_fraud = df.groupby("state").agg(
        total=("fraud_label", "count"),
        fraud=("fraud_label", "sum"),
        avg_amount=("transaction_amount", "mean")
    ).reset_index()
    state_fraud["fraud_rate"] = (state_fraud["fraud"] / state_fraud["total"] * 100).round(2)
    state_fraud = state_fraud.sort_values("fraud", ascending=False)
    eda["state_analysis"] = {
        "states": state_fraud["state"].tolist(),
        "total_transactions": state_fraud["total"].tolist(),
        "fraud_transactions": state_fraud["fraud"].tolist(),
        "fraud_rates": state_fraud["fraud_rate"].tolist(),
        "avg_amounts": state_fraud["avg_amount"].round(2).tolist()
    }
    
    # GST filing behavior
    filing_fraud = df.groupby("tax_filing_history").agg(
        total=("fraud_label", "count"),
        fraud=("fraud_label", "sum")
    ).reset_index()
    filing_fraud["fraud_rate"] = (filing_fraud["fraud"] / filing_fraud["total"] * 100).round(2)
    eda["filing_behavior"] = {
        "categories": filing_fraud["tax_filing_history"].tolist(),
        "totals": filing_fraud["total"].tolist(),
        "frauds": filing_fraud["fraud"].tolist(),
        "fraud_rates": filing_fraud["fraud_rate"].tolist()
    }
    
    # Transaction amount distribution by fraud label
    eda["amount_distribution"] = {
        "genuine_amounts": df[df["fraud_label"] == 0]["transaction_amount"].describe().round(2).to_dict(),
        "fraud_amounts": df[df["fraud_label"] == 1]["transaction_amount"].describe().round(2).to_dict()
    }
    
    # ITC ratio distribution
    eda["itc_distribution"] = {
        "genuine_itc": df[df["fraud_label"] == 0]["itc_ratio"].describe().round(4).to_dict(),
        "fraud_itc": df[df["fraud_label"] == 1]["itc_ratio"].describe().round(4).to_dict()
    }
    
    return eda


# ============================================================
# INITIALIZATION
# ============================================================
def initialize_system():
    """Initialize the entire system - generate data, train models, compute results"""
    print("=" * 60)
    print("GST Tax Evasion Detection System - Initializing...")
    print("=" * 60)
    
    # Generate data
    print("\n[1/6] Generating synthetic GST dataset...")
    df = generate_gst_dataset(n_samples=5000, seed=42)
    DATA_CACHE["df"] = df
    print(f"  Generated {len(df)} transactions ({df['fraud_label'].sum()} fraudulent)")
    
    # Preprocess
    print("\n[2/6] Preprocessing data...")
    df, X, y, feature_cols, le_industry, le_state, le_filing = preprocess_data(df)
    DATA_CACHE["X"] = X
    DATA_CACHE["y"] = y
    DATA_CACHE["feature_cols"] = feature_cols
    DATA_CACHE["le_industry"] = le_industry
    DATA_CACHE["le_state"] = le_state
    DATA_CACHE["le_filing"] = le_filing
    print(f"  {len(feature_cols)} features extracted")
    
    # Split before fitting preprocessing to keep test data isolated.
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train = pd.DataFrame(
        scaler.fit_transform(X_train_raw), columns=feature_cols, index=X_train_raw.index
    )
    X_test = pd.DataFrame(
        scaler.transform(X_test_raw), columns=feature_cols, index=X_test_raw.index
    )
    X_scaled = pd.DataFrame(
        scaler.transform(X), columns=feature_cols, index=X.index
    )
    DATA_CACHE["X_scaled"] = X_scaled
    DATA_CACHE["scaler"] = scaler
    DATA_CACHE["X_train"] = X_train
    DATA_CACHE["X_test"] = X_test
    DATA_CACHE["y_train"] = y_train
    DATA_CACHE["y_test"] = y_test
    
    # Train models
    print("\n[3/6] Training predictive models...")
    model_results, trained_models = train_models(X_train, X_test, y_train, y_test, feature_cols)
    RESULTS_CACHE["model_results"] = model_results
    MODELS_CACHE["models"] = trained_models
    
    # Find best model
    best_model_name = max(model_results, key=lambda x: model_results[x]["roc_auc"])
    MODELS_CACHE["best_model_name"] = best_model_name
    MODELS_CACHE["best_model"] = trained_models[best_model_name]
    print(f"  Best model: {best_model_name} (AUC: {model_results[best_model_name]['roc_auc']})")
    
    # Anomaly detection
    print("\n[4/6] Running anomaly detection...")
    anomaly_results = detect_anomalies(X_scaled, feature_cols)
    RESULTS_CACHE["anomaly_results"] = anomaly_results
    
    # SHAP explainability
    print("\n[5/6] Computing SHAP explanations...")
    shap_summary = compute_shap_values(trained_models, X_scaled, feature_cols, n_samples=500)
    RESULTS_CACHE["shap_summary"] = shap_summary
    
    # EDA
    print("\n[6/6] Computing EDA statistics...")
    eda = compute_eda(df, feature_cols)
    RESULTS_CACHE["eda"] = eda
    
    # Risk scoring
    print("\nComputing risk scores...")
    risk_df = compute_risk_scores(df, anomaly_results, model_results, best_model_name, X, X_scaled, feature_cols, MODELS_CACHE["best_model"])
    RESULTS_CACHE["risk_scores"] = risk_df
    
    # Overview KPIs
    total_transactions = len(df)
    total_fraud = int(df["fraud_label"].sum())
    total_amount = float(df["transaction_amount"].sum())
    fraud_amount = float(df[df["fraud_label"] == 1]["transaction_amount"].sum())
    
    RESULTS_CACHE["overview"] = {
        "total_transactions": total_transactions,
        "total_fraud": total_fraud,
        "fraud_rate": round(total_fraud / total_transactions * 100, 2),
        "total_amount": round(total_amount, 2),
        "fraud_amount": round(fraud_amount, 2),
        "fraud_amount_pct": round(fraud_amount / total_amount * 100, 2),
        "avg_fraud_amount": round(df[df["fraud_label"] == 1]["transaction_amount"].mean(), 2),
        "avg_genuine_amount": round(df[df["fraud_label"] == 0]["transaction_amount"].mean(), 2),
        "high_risk_taxpayers": int((risk_df["risk_category"] == "Critical").sum()),
        "medium_risk_taxpayers": int((risk_df["risk_category"] == "High").sum()),
        "best_model": best_model_name,
        "best_model_auc": model_results[best_model_name]["roc_auc"],
        "anomalies_detected": anomaly_results["Ensemble"]["n_anomalies"],
        "states_covered": int(df["state"].nunique()),
        "industries_covered": int(df["industry_type"].nunique()),
    }
    
    print("\n" + "=" * 60)
    print("System initialized successfully!")
    print("=" * 60)


# ============================================================
# API ENDPOINTS
# ============================================================
@app.get("/api/health")
def get_health():
    return {
        "status": "ok",
        "models_loaded": bool(MODELS_CACHE.get("models")),
    }


@app.get("/api/overview")
def get_overview():
    return RESULTS_CACHE.get("overview", {})


@app.get("/api/eda/class-distribution")
def get_class_distribution():
    eda = RESULTS_CACHE.get("eda", {})
    return eda.get("class_distribution", {})


@app.get("/api/eda/correlation")
def get_correlation():
    eda = RESULTS_CACHE.get("eda", {})
    return eda.get("correlation", {})


@app.get("/api/eda/fraud-trends")
def get_fraud_trends():
    eda = RESULTS_CACHE.get("eda", {})
    return eda.get("fraud_trends", {})


@app.get("/api/eda/industry-analysis")
def get_industry_analysis():
    eda = RESULTS_CACHE.get("eda", {})
    return eda.get("industry_analysis", {})


@app.get("/api/eda/state-analysis")
def get_state_analysis():
    eda = RESULTS_CACHE.get("eda", {})
    return eda.get("state_analysis", {})


@app.get("/api/eda/filing-behavior")
def get_filing_behavior():
    eda = RESULTS_CACHE.get("eda", {})
    return eda.get("filing_behavior", {})


@app.get("/api/eda/amount-distribution")
def get_amount_distribution():
    eda = RESULTS_CACHE.get("eda", {})
    return eda.get("amount_distribution", {})


@app.get("/api/eda/itc-distribution")
def get_itc_distribution():
    eda = RESULTS_CACHE.get("eda", {})
    return eda.get("itc_distribution", {})


@app.get("/api/models/comparison")
def get_model_comparison():
    model_results = RESULTS_CACHE.get("model_results", {})
    comparison = []
    for name, metrics in model_results.items():
        comparison.append({
            "model": name,
            "training_accuracy": metrics["training_accuracy"],
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"],
            "roc_auc": metrics["roc_auc"],
            "training_time_seconds": metrics["training_time_seconds"],
            "training_samples_per_second": metrics["training_samples_per_second"]
        })
    comparison.sort(key=lambda x: x["roc_auc"], reverse=True)
    return comparison


@app.get("/api/models/roc-curves")
def get_roc_curves():
    model_results = RESULTS_CACHE.get("model_results", {})
    curves = {}
    for name, metrics in model_results.items():
        curves[name] = {
            "fpr": metrics["roc_curve"]["fpr"],
            "tpr": metrics["roc_curve"]["tpr"],
            "auc": metrics["roc_auc"]
        }
    return curves


@app.get("/api/models/confusion-matrices")
def get_confusion_matrices():
    model_results = RESULTS_CACHE.get("model_results", {})
    matrices = {}
    for name, metrics in model_results.items():
        matrices[name] = metrics["confusion_matrix"]
    return matrices


@app.get("/api/anomaly/results")
def get_anomaly_results():
    return RESULTS_CACHE.get("anomaly_results", {})


@app.get("/api/anomaly/summary")
def get_anomaly_summary():
    anomaly_results = RESULTS_CACHE.get("anomaly_results", {})
    summary = {}
    for name, data in anomaly_results.items():
        summary[name] = {
            "n_anomalies": data["n_anomalies"],
            "anomaly_rate": data["anomaly_rate"]
        }
    return summary


@app.get("/api/risk/ranking")
def get_risk_ranking(limit: int = 100, category: str = None):
    risk_df = RESULTS_CACHE.get("risk_scores")
    if risk_df is None:
        return []
    result = risk_df.copy()
    if category and category != "All":
        result = result[result["risk_category"] == category]
    result = result.head(limit)
    return json.loads(result.to_json(orient="records"))


@app.get("/api/risk/summary")
def get_risk_summary():
    risk_df = RESULTS_CACHE.get("risk_scores")
    if risk_df is None:
        return {}
    return {
        "total": len(risk_df),
        "critical": int((risk_df["risk_category"] == "Critical").sum()),
        "high": int((risk_df["risk_category"] == "High").sum()),
        "medium": int((risk_df["risk_category"] == "Medium").sum()),
        "low": int((risk_df["risk_category"] == "Low").sum()),
        "avg_risk_score": round(float(risk_df["risk_score"].mean()), 4)
    }


@app.get("/api/explainability/shap")
def get_shap_feature_importance():
    shap_summary = RESULTS_CACHE.get("shap_summary", {})
    return shap_summary.get("feature_importance", [])


@app.get("/api/explainability/individual")
def get_individual_explanations():
    shap_summary = RESULTS_CACHE.get("shap_summary", {})
    return shap_summary.get("individual_explanations", [])


@app.get("/api/explainability/summary")
def get_shap_summary():
    shap_summary = RESULTS_CACHE.get("shap_summary", {})
    return {
        "feature_importance": shap_summary.get("feature_importance", [])[:15],
        "feature_names": shap_summary.get("feature_names", [])
    }


@app.get("/api/transactions")
def get_transactions(page: int = 1, limit: int = 50):
    df = DATA_CACHE.get("df")
    if df is None:
        return {"transactions": [], "total": 0}
    start = (page - 1) * limit
    end = start + limit
    subset = df.iloc[start:end]
    return {
        "transactions": json.loads(subset.to_json(orient="records")),
        "total": len(df),
        "page": page,
        "limit": limit
    }


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "models_loaded": len(MODELS_CACHE.get("models", {})),
        "best_model": MODELS_CACHE.get("best_model_name", "N/A"),
        "data_loaded": "df" in DATA_CACHE
    }


# ============================================================
# CSV UPLOAD & BATCH PREDICTION
# ============================================================
class PredictionInput(BaseModel):
    transaction_amount: float
    gst_amount: float
    cgst: float = 0
    sgst: float = 0
    igst: float = 0
    return_filing_delay: int = 0
    itc_claimed: float = 0
    itc_utilized: float = 0
    previous_violations: int = 0
    annual_turnover: float = 0
    transaction_frequency: int = 1
    tax_filing_history: str = "Regular"
    industry_type: str = "Trading"
    state: str = "Maharashtra"
    invoice_date: str = "2024-01-15"


def prepare_features_for_prediction(records):
    """Prepare features from raw transaction records for prediction"""
    df = pd.DataFrame(records)
    
    # Feature engineering (same as training)
    df["itc_ratio"] = df["itc_claimed"] / (df["gst_amount"] + 1)
    df["itc_utilization_rate"] = df["itc_utilized"] / (df["itc_claimed"] + 1)
    df["gst_to_amount_ratio"] = df["gst_amount"] / (df["transaction_amount"] + 1)
    df["turnover_per_tx"] = df["annual_turnover"] / (df["transaction_frequency"] + 1)
    df["is_intra_state"] = (df["igst"] == 0).astype(int)
    
    # Parse dates
    df["month"] = pd.to_datetime(df["invoice_date"], errors="coerce").dt.month.fillna(1).astype(int)
    df["quarter"] = ((df["month"] - 1) // 3 + 1).astype(int)
    
    # Encode categoricals using saved encoders
    le_industry = DATA_CACHE.get("le_industry")
    le_state = DATA_CACHE.get("le_state")
    le_filing = DATA_CACHE.get("le_filing")
    
    def safe_transform(le, values, default=0):
        if le is None:
            return [default] * len(values)
        result = []
        known_classes = set(le.classes_)
        for v in values:
            if v in known_classes:
                result.append(int(le.transform([v])[0]))
            else:
                result.append(default)
        return result
    
    df["industry_encoded"] = safe_transform(le_industry, df["industry_type"].values)
    df["state_encoded"] = safe_transform(le_state, df["state"].values)
    df["filing_encoded"] = safe_transform(le_filing, df["tax_filing_history"].values)
    
    feature_cols = DATA_CACHE.get("feature_cols", [
        "transaction_amount", "gst_amount", "cgst", "sgst", "igst",
        "return_filing_delay", "itc_claimed", "itc_utilized",
        "previous_violations", "annual_turnover", "transaction_frequency",
        "itc_ratio", "itc_utilization_rate", "gst_to_amount_ratio",
        "turnover_per_tx", "is_intra_state", "industry_encoded",
        "state_encoded", "filing_encoded", "month", "quarter"
    ])
    
    X = df[feature_cols].copy()
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0)
    
    return df, X, feature_cols


def compute_prediction_results(X, feature_cols, source="upload"):
    """Run predictions and anomaly detection on prepared features"""
    best_model = MODELS_CACHE.get("best_model")
    scaler = DATA_CACHE.get("scaler")
    
    if best_model is None or scaler is None:
        return {"error": "Models not loaded yet"}
    
    # Scale features using the trained scaler
    X_scaled = pd.DataFrame(scaler.transform(X), columns=feature_cols)
    
    # Fraud prediction
    y_prob = best_model.predict_proba(X_scaled)[:, 1] if hasattr(best_model, "predict_proba") else np.zeros(len(X))
    y_pred = (y_prob >= 0.5).astype(int)
    
    # Risk scoring
    risk_scores = y_prob.copy()
    risk_categories = pd.cut(risk_scores, bins=[0, 0.3, 0.6, 0.8, 1.0],
                              labels=["Low", "Medium", "High", "Critical"])
    
    return {
        "predictions": y_pred.tolist(),
        "fraud_probabilities": np.round(y_prob, 4).tolist(),
        "risk_scores": np.round(risk_scores, 4).tolist(),
        "risk_categories": risk_categories.astype(str).tolist(),
        "total_transactions": len(X),
        "predicted_fraud": int(y_pred.sum()),
        "predicted_genuine": int((y_pred == 0).sum()),
        "fraud_rate": round(float(y_pred.mean() * 100), 2),
        "avg_risk_score": round(float(risk_scores.mean()), 4),
        "critical_count": int((risk_categories == "Critical").sum()),
        "high_count": int((risk_categories == "High").sum()),
        "medium_count": int((risk_categories == "Medium").sum()),
        "low_count": int((risk_categories == "Low").sum()),
        "source": source,
    }


@app.post("/api/predict/single")
def predict_single(data: PredictionInput):
    """Predict fraud for a single transaction"""
    record = data.dict()
    _, X, feature_cols = prepare_features_for_prediction([record])
    result = compute_prediction_results(X, feature_cols, source="manual")
    
    return {
        "input": record,
        "prediction": int(result["predictions"][0]),
        "fraud_probability": result["fraud_probabilities"][0],
        "risk_score": result["risk_scores"][0],
        "risk_category": result["risk_categories"][0],
        "label": "FRAUDULENT" if result["predictions"][0] == 1 else "GENUINE",
    }


@app.post("/api/predict/upload")
async def predict_upload(file: UploadFile = File(...)):
    """Upload CSV and run batch prediction"""
    if not file.filename.endswith((".csv", ".CSV")):
        return {"error": "Please upload a CSV file"}
    
    try:
        contents = await file.read()
        from io import StringIO
        df = pd.read_csv(StringIO(contents.decode("utf-8")))
        
        # Check required columns
        required_cols = ["transaction_amount", "gst_amount", "itc_claimed", "itc_utilized",
                          "return_filing_delay", "previous_violations", "annual_turnover",
                          "transaction_frequency"]
        
        missing_cols = [c for c in required_cols if c not in df.columns]
        if missing_cols:
            return {
                "error": f"Missing required columns: {', '.join(missing_cols)}",
                "required_columns": required_cols,
                "optional_columns": ["cgst", "sgst", "igst", "tax_filing_history", 
                                      "industry_type", "state", "invoice_date"],
                "found_columns": list(df.columns)
            }
        
        # Fill optional columns with defaults
        defaults = {
            "cgst": 0, "sgst": 0, "igst": 0,
            "tax_filing_history": "Regular",
            "industry_type": "Trading",
            "state": "Maharashtra",
            "invoice_date": "2024-01-15"
        }
        for col, default in defaults.items():
            if col not in df.columns:
                df[col] = default
        
        # Convert to records and prepare features
        records = df.to_dict("records")
        df_processed, X, feature_cols = prepare_features_for_prediction(records)
        result = compute_prediction_results(X, feature_cols, source="csv_upload")
        
        # Add per-row results
        rows = []
        for i in range(len(records)):
            row = records[i].copy()
            row["fraud_prediction"] = result["predictions"][i]
            row["fraud_probability"] = result["fraud_probabilities"][i]
            row["risk_score"] = result["risk_scores"][i]
            row["risk_category"] = result["risk_categories"][i]
            rows.append(row)
        
        result["rows"] = rows
        result["columns"] = list(df.columns)
        result["filename"] = file.filename
        
        return result
        
    except Exception as e:
        return {"error": f"Failed to process CSV: {str(e)}"}


@app.get("/api/predict/template")
def get_csv_template():
    """Get CSV template with required columns"""
    template = pd.DataFrame([{
        "transaction_amount": 50000,
        "gst_amount": 9000,
        "cgst": 4500,
        "sgst": 4500,
        "igst": 0,
        "itc_claimed": 8500,
        "itc_utilized": 7000,
        "return_filing_delay": 0,
        "previous_violations": 0,
        "annual_turnover": 5000000,
        "transaction_frequency": 15,
        "tax_filing_history": "Regular",
        "industry_type": "Trading",
        "state": "Maharashtra",
        "invoice_date": "2024-01-15"
    }])
    return {
        "columns": list(template.columns),
        "sample_row": template.iloc[0].to_dict(),
        "required_columns": ["transaction_amount", "gst_amount", "itc_claimed", "itc_utilized",
                              "return_filing_delay", "previous_violations", "annual_turnover",
                              "transaction_frequency"],
        "optional_columns": ["cgst", "sgst", "igst", "tax_filing_history",
                              "industry_type", "state", "invoice_date"]
    }


@app.get("/api/sample-csv")
def download_sample_csv():
    """Generate and return a sample CSV for download"""
    from fastapi.responses import Response
    
    sample_data = pd.DataFrame([
        {"transaction_amount": 50000, "gst_amount": 9000, "cgst": 4500, "sgst": 4500, "igst": 0,
         "itc_claimed": 8500, "itc_utilized": 7000, "return_filing_delay": 0, "previous_violations": 0,
         "annual_turnover": 5000000, "transaction_frequency": 15, "tax_filing_history": "Regular",
         "industry_type": "Trading", "state": "Maharashtra", "invoice_date": "2024-01-15"},
        {"transaction_amount": 500000, "gst_amount": 90000, "cgst": 0, "sgst": 0, "igst": 90000,
         "itc_claimed": 250000, "itc_utilized": 120000, "return_filing_delay": 30, "previous_violations": 3,
         "annual_turnover": 2000000, "transaction_frequency": 5, "tax_filing_history": "Missing",
         "industry_type": "Textiles", "state": "Gujarat", "invoice_date": "2024-02-20"},
        {"transaction_amount": 25000, "gst_amount": 4500, "cgst": 2250, "sgst": 2250, "igst": 0,
         "itc_claimed": 4000, "itc_utilized": 3500, "return_filing_delay": 2, "previous_violations": 0,
         "annual_turnover": 3000000, "transaction_frequency": 20, "tax_filing_history": "Regular",
         "industry_type": "Manufacturing", "state": "Karnataka", "invoice_date": "2024-03-10"},
    ])
    
    csv_content = sample_data.to_csv(index=False)
    return Response(
        content=csv_content,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=gst_sample_template.csv"}
    )


# ============================================================
# STARTUP
# ============================================================
@app.on_event("startup")
async def startup_event():
    if "df" not in DATA_CACHE:
        initialize_system()


if __name__ == "__main__":
    import uvicorn
    initialize_system()
    uvicorn.run(app, host="0.0.0.0", port=3030)
