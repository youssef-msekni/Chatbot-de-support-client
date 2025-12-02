import os
from pathlib import Path

from datasets import load_dataset
from sentence_transformers import SentenceTransformer
import faiss
import ujson as json


DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

PASSAGES_PATH = DATA_DIR / "passages.jsonl"
INDEX_PATH = DATA_DIR / "index.faiss"


def build_passages():
    """
    Construit une liste de passages à partir du dataset
    NebulaByte/E-Commerce_Customer_Support_Conversations.

    Chaque passage est centré autour des messages de l'agent, avec
    la conversation complète comme contexte brut.
    """
    ds = load_dataset("NebulaByte/E-Commerce_Customer_Support_Conversations", split="train")

    passages = []
    pid = 0

    for row in ds:
        conversation = row["conversation"]
        issue_area = row.get("issue_area")
        issue_category = row.get("issue_category")
        issue_sub_category = row.get("issue_sub_category")
        issue_complexity = row.get("issue_complexity")
        customer_sentiment = row.get("customer_sentiment")
        product_category = row.get("product_category")

        # Heuristique simple : extraire les répliques de l'agent
        # (les lignes commençant par "Agent:" ou "Support:")
        lines = [l.strip() for l in conversation.splitlines() if l.strip()]
        agent_lines = [l for l in lines if l.lower().startswith(("agent:", "support:", "customer support:"))]

        if not agent_lines:
            # Si on ne trouve pas d'agent, on stocke la conversation entière comme passage
            agent_lines = [conversation.strip()]

        for agent_turn in agent_lines:
            content = agent_turn

            metadata = {
                "id": pid,
                "issue_area": issue_area,
                "issue_category": issue_category,
                "issue_sub_category": issue_sub_category,
                "issue_complexity": issue_complexity,
                "customer_sentiment": customer_sentiment,
                "product_category": product_category,
                "raw_conversation": conversation,
            }

            passages.append({"id": pid, "text": content, "metadata": metadata})
            pid += 1

    return passages


def save_passages(passages):
    with PASSAGES_PATH.open("w", encoding="utf-8") as f:
        for p in passages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")


def load_passages():
    passages = []
    if not PASSAGES_PATH.exists():
        return passages
    with PASSAGES_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            passages.append(json.loads(line))
    return passages


def build_index(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    print("Chargement des passages…")
    if PASSAGES_PATH.exists():
        passages = load_passages()
    else:
        passages = build_passages()
        save_passages(passages)

    texts = [p["text"] for p in passages]
    print(f"Nombre de passages: {len(texts)}")

    print(f"Chargement du modèle d'embedding: {model_name}")
    model = SentenceTransformer(model_name)

    print("Calcul des embeddings…")
    embeddings = model.encode(texts, batch_size=64, show_progress_bar=True, convert_to_numpy=True)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)

    # Normalisation pour que le produit scalaire corresponde au cosinus
    faiss.normalize_L2(embeddings)

    print("Construction de l'index FAISS…")
    index.add(embeddings)

    print(f"Enregistrement de l'index dans {INDEX_PATH}")
    faiss.write_index(index, str(INDEX_PATH))

    print("Terminé.")


if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    build_index()


