import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sentence_transformers import SentenceTransformer

# ==========================================
# SETUP E RIPRODUCIBILITÀ
# ==========================================
SEED = 42
np.random.seed(SEED)
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

# ==========================================
# 1. CARICAMENTO E PULIZIA FINALE
# ==========================================
df_q = pd.read_csv(OUTPUT_DIR / "quotes_clean.csv")
df_q["author"] = df_q["author"].fillna("Unknown").astype(str).str.rstrip(",").str.strip()
df_q["quote_clean"] = df_q["quote_clean"].fillna("").astype(str).str.strip()

# Rimuove eventuali quote rimaste vuote o troppo corte dopo lo strip delle virgolette
df_q = df_q[df_q["quote_clean"].str.len() > 2].reset_index(drop=True)
df_q.to_csv(OUTPUT_DIR / "quotes_clean.csv", index=False)

print(f"Quote valide pronte per il clustering: {len(df_q)}")

# ==========================================
# 2. PREPROCESSING DIFFERENZIATO (Lab 1.1)
# ==========================================
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def preprocess_for_tfidf(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words and len(w) > 2]
    return " ".join(tokens)

df_q["text_tfidf"] = df_q["quote_clean"].apply(preprocess_for_tfidf)

# ==========================================
# 3. RAPPRESENTAZIONI TESTUALI (Settimana 2)
# ==========================================
print("\nGenerazione rappresentazioni testuali...")

# A) Sparsa: TF-IDF
tfidf_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.85, sublinear_tf=True)
X_tfidf = tfidf_vec.fit_transform(df_q["text_tfidf"])

# B) Densa Latente: LSA / TruncatedSVD su TF-IDF (100 componenti)
svd = TruncatedSVD(n_components=100, random_state=SEED)
X_lsa = normalize(svd.fit_transform(X_tfidf))

# C) Densa Contestuale: Sentence-BERT (sul testo originale completo)
sbert_model = SentenceTransformer("all-MiniLM-L6-v2")
X_sbert = sbert_model.encode(df_q["quote_clean"].tolist(), show_progress_bar=False, normalize_embeddings=True)

# Salviamo gli embedding SBERT su disco così non dobbiamo ricalcolarli negli step successivi!
np.save(OUTPUT_DIR / "X_sbert.npy", X_sbert)

print(f"Shape TF-IDF: {X_tfidf.shape} | Shape LSA: {X_lsa.shape} | Shape SBERT: {X_sbert.shape}")

# ==========================================
# 4. CONFRONTO METRICHE INTERNE AL VARIARE DI K (K-Means)
# ==========================================
k_values = list(range(4, 17, 2))  # k = 4, 6, 8, 10, 12, 14, 16
results = []

representations = {
    "TF-IDF": X_tfidf,
    "LSA (SVD-100)": X_lsa,
    "Sentence-BERT": X_sbert
}

print("\nValutazione K-Means su k in", k_values)
for rep_name, X_rep in representations.items():
    for k in k_values:
        km = KMeans(n_clusters=k, init="k-means++", n_init=30, random_state=SEED)
        labels = km.fit_predict(X_rep)
        
        sil_cos = silhouette_score(X_rep, labels, metric="cosine")
        X_dense = X_rep.toarray() if hasattr(X_rep, "toarray") else X_rep
        ch = calinski_harabasz_score(X_dense, labels)
        db = davies_bouldin_score(X_dense, labels)
        
        results.append({
            "Representation": rep_name,
            "k": k,
            "Inertia": km.inertia_,
            "Silhouette_Cosine": sil_cos,
            "Calinski_Harabasz": ch,
            "Davies_Bouldin": db
        })

df_metrics = pd.DataFrame(results)
df_metrics.to_csv(OUTPUT_DIR / "clustering_k_selection.csv", index=False)
print("\n--- TABELLA METRICHE CLUSTERING ---")
print(df_metrics.to_string(index=False))

# Grafico confronto Silhouette Score per Rappresentazione
plt.figure(figsize=(10, 5))
sns.lineplot(data=df_metrics, x="k", y="Silhouette_Cosine", hue="Representation", marker="o", linewidth=2.2)
plt.title("Confronto Rappresentazioni Testuali: Silhouette Score (Cosine) al variare di k")
plt.xlabel("Numero di Cluster (k)")
plt.ylabel("Silhouette Score (Cosine)")
plt.xticks(k_values)
plt.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "05_clustering_representations_comparison.png")
plt.close()

print("\nCompletato! Grafico salvato in output/05_clustering_representations_comparison.png")