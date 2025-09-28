import pandas as pd
import numpy as np
import re
import string
import joblib
from collections import Counter
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from scipy.stats import entropy
import gradio as gr

# -------------------------
# Constants
# -------------------------
VOWELS = set("aeiou")
CONSONANTS = set(string.ascii_lowercase) - VOWELS
BENIGN_DIST = np.ones(26)/26  # uniform distribution for KL divergence

# -------------------------
# Feature functions
# -------------------------
def char_gini(s):
    counts = Counter(s)
    N = sum(counts.values())
    if N == 0: return 0
    return 1 - sum((c/N)**2 for c in counts.values())

def kl_divergence(s):
    counts = Counter([c for c in s if c.isalpha()])
    N = sum(counts.values())
    if N == 0: return 0
    dist = np.array([counts.get(chr(97+i), 0)/N for i in range(26)])
    return entropy(dist, BENIGN_DIST)

def max_cons_cluster(domain):
    return max((len(m.group()) for m in re.finditer(r"[bcdfghjklmnpqrstvwxyz]+", domain.lower())), default=0)

def vowel_count(domain):
    return sum(1 for c in domain if c in VOWELS)

def consonant_count(domain):
    return sum(1 for c in domain if c in CONSONANTS)

def pronounceability_score(domain):
    return vowel_count(domain) / (consonant_count(domain)+1)

def extract_features(domain):
    domain = str(domain).lower()
    return {
        "Max_Cons_Cluster": max_cons_cluster(domain),
        "Char_Gini": char_gini(domain),
        "KL_divergence": kl_divergence(domain),
        "Pronounceability": pronounceability_score(domain)
    }

def compute_features_for_dataset(df, domain_col="domain"):
    feature_rows = [extract_features(domain) for domain in df[domain_col]]
    return pd.DataFrame(feature_rows)

# -------------------------
# Training function
# -------------------------
def train_model(train_file, label_col="label", model_type="xgboost", save_model="dga_model.pkl"):
    df = pd.read_csv(train_file)
    X = df.drop(columns=[label_col, "domain"], errors="ignore")
    y = df[label_col]
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0)

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    if model_type == "xgboost":
        model = XGBClassifier(use_label_encoder=False, eval_metric="logloss")
    else:
        model = RandomForestClassifier(n_estimators=200, random_state=42)

    model.fit(X_train, y_train)
    preds = model.predict(X_val)

    print("Validation Accuracy:", accuracy_score(y_val, preds))
    print(classification_report(y_val, preds))

    joblib.dump(model, save_model)
    print(f"✅ Model saved to {save_model}")
    return model

# -------------------------
# Prediction function
# -------------------------
def predict_domains(domain_input=None, csv_file=None):
    if csv_file:
        df = pd.read_csv(csv_file.name)
        domain_col = "domain" if "domain" in df.columns else df.columns[0]
    else:
        domains = [d.strip() for d in domain_input.split(",") if d.strip()]
        df = pd.DataFrame({"domain": domains})
        domain_col = "domain"

    X_test = compute_features_for_dataset(df, domain_col)
    X_test = X_test.apply(pd.to_numeric, errors="coerce").fillna(0)

    model = joblib.load("dga_model.pkl")
    preds = model.predict(X_test)

    df["Prediction"] = preds
    return df

# -------------------------
# Gradio Interface
# -------------------------
iface = gr.Interface(
    fn=predict_domains,
    inputs=[
        gr.Textbox(lines=5, placeholder="Enter domains separated by commas", label="Domain Input"),
        gr.File(file_types=[".csv"], label="Or Upload CSV file with domain column")
    ],
    outputs=gr.Dataframe(headers=["domain", "Prediction"], label="Predictions"),
    title="DGA Domain Classifier",
    description="Predict whether domains are DGA/malicious or normal. Enter multiple domains separated by commas or upload a CSV."
)

# -------------------------
# Launch
# -------------------------
iface.launch()