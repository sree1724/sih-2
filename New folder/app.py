import gradio as gr
import pandas as pd
import joblib
from fastapi import FastAPI
import threading

# Load the model
model = joblib.load("dga_model.pkl")

# Features function (match your model training)
def extract_features(domain):
    import re, string
    from collections import Counter
    from scipy.stats import entropy
    VOWELS = set("aeiou")
    CONSONANTS = set(string.ascii_lowercase) - VOWELS
    BENIGN_DIST = [1/26]*26

    # Char Gini
    counts = Counter(domain)
    N = sum(counts.values())
    char_gini = 1 - sum((c/N)**2 for c in counts.values()) if N else 0

    # KL divergence
    counts_alpha = Counter([c for c in domain.lower() if c.isalpha()])
    N_alpha = sum(counts_alpha.values())
    dist = [counts_alpha.get(chr(97+i),0)/N_alpha for i in range(26)] if N_alpha else [0]*26
    kl_div = entropy(dist, BENIGN_DIST) if N_alpha else 0

    # Max consecutive consonants
    max_cons = max((len(m.group()) for m in re.finditer(r"[bcdfghjklmnpqrstvwxyz]+", domain.lower())), default=0)

    # Pronounceability
    vowels = sum(1 for c in domain if c in VOWELS)
    consonants = sum(1 for c in domain if c in CONSONANTS)
    pronounce = vowels / (consonants+1)

    return {
        "Max_Cons_Cluster": max_cons,
        "Char_Gini": char_gini,
        "KL_divergence": kl_div,
        "Pronounceability": pronounce
    }

def compute_features(df, col="domain"):
    rows = [extract_features(d) for d in df[col]]
    return pd.DataFrame(rows)

# Prediction function
def predict_domains(domain_input=None, csv_file=None):
    if csv_file:
        df = pd.read_csv(csv_file.name)
        domain_col = "domain" if "domain" in df.columns else df.columns[0]
    else:
        domains = [d.strip() for d in domain_input.split(",") if d.strip()]
        df = pd.DataFrame({"domain": domains})
        domain_col = "domain"

    X_test = compute_features(df, domain_col)
    preds = model.predict(X_test)
    df["Prediction"] = ["DGA / Malicious" if p else "Normal" for p in preds]
    return df

# Gradio Interface
iface = gr.Interface(
    fn=predict_domains,
    inputs=[
        gr.Textbox(lines=2, placeholder="Enter domain(s) separated by commas", label="Domain Input"),
        gr.File(file_types=[".csv"], label="Or Upload CSV with domain column")
    ],
    outputs=gr.Dataframe(headers=["domain", "Prediction"], label="Predictions"),
    title="DGA Domain Classifier",
    description="Predict whether domains are malicious (DGA) or normal."
)

# Launch Gradio on a thread
def launch_gradio():
    iface.launch(share=True, server_name="0.0.0.0", server_port=7860)

threading.Thread(target=launch_gradio, daemon=True).start()

# FastAPI app
app = FastAPI()

@app.get("/")
def home():
    return {"message": "Gradio DGA Domain Classifier is running. Open the share URL printed in console."}
