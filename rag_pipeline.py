import os
from pathlib import Path
from typing import Any, Dict, List

import faiss
import ujson as json
from sentence_transformers import SentenceTransformer, CrossEncoder


DATA_DIR = Path("data")
PASSAGES_PATH = DATA_DIR / "passages.jsonl"
INDEX_PATH = DATA_DIR / "index.faiss"
LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)
LOG_PATH = LOG_DIR / "requests.jsonl"


class RAGPipeline:
    def __init__(
        self,
        embed_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        cross_encoder_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_k: int = 20,
        top_n: int = 5,
    ) -> None:
        self.top_k = top_k
        self.top_n = top_n

        if not PASSAGES_PATH.exists() or not INDEX_PATH.exists():
            raise RuntimeError(
                "Les fichiers d'index n'existent pas encore. "
                "Exécutez d'abord `python build_index.py`."
            )

        self.passages = self._load_passages()
        self.embed_model = SentenceTransformer(embed_model_name)
        self.cross_encoder = CrossEncoder(cross_encoder_name)
        self.index = faiss.read_index(str(INDEX_PATH))

    @staticmethod
    def _load_passages() -> List[Dict[str, Any]]:
        passages: List[Dict[str, Any]] = []
        with PASSAGES_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                passages.append(json.loads(line))
        return passages

    def _retrieve(self, query: str) -> List[Dict[str, Any]]:
        """
        Étape 1 : retrieval rapide via embeddings / FAISS.
        """
        query_emb = self.embed_model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_emb)
        scores, indices = self.index.search(query_emb, self.top_k)
        scores = scores[0]
        indices = indices[0]

        candidates: List[Dict[str, Any]] = []
        for idx, score in zip(indices, scores):
            if idx < 0:
                continue
            p = self.passages[idx]
            candidates.append(
                {
                    "id": p["id"],
                    "text": p["text"],
                    "metadata": p.get("metadata", {}),
                    "retrieval_score": float(score),
                }
            )
        return candidates

    def _rerank(self, query: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Étape 2 : re-ranking des passages avec un cross-encoder (plus coûteux).
        """
        if not candidates:
            return []

        pairs = [(query, c["text"]) for c in candidates]
        scores = self.cross_encoder.predict(pairs)

        for c, s in zip(candidates, scores):
            c["rerank_score"] = float(s)

        candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
        return candidates[: self.top_n]

    @staticmethod
    def _compute_confidence(reranked: List[Dict[str, Any]]) -> float:
        if not reranked:
            return 0.0
        scores = [c.get("rerank_score", 0.0) for c in reranked]
        # Normalisation simple via min-max sur la plage observée
        min_s = min(scores)
        max_s = max(scores)
        if max_s == min_s:
            return 0.5
        # On prend la moyenne normalisée comme score global
        norm_scores = [(s - min_s) / (max_s - min_s) for s in scores]
        return float(sum(norm_scores) / len(norm_scores))

    @staticmethod
    def _decide_escalation(confidence: float) -> bool:
        """
        Heuristique :
        - < 0.4 : escalade recommandée
        - [0.4, 0.7) : possiblement incertain, escalade suggérée dans la réponse
        - >= 0.7 : pas d'escalade "forcée"
        Ici on renvoie un booléen "needs_human" (escalade forte).
        """
        return confidence < 0.4

    def _generate_answer_with_llm(self, query: str, context_passages: List[Dict[str, Any]]) -> str:
        """
        Point d'extension pour brancher un véritable LLM (OpenAI, modèle local, etc.).

        Pour l'instant, on génère une réponse structurée simple en se basant uniquement
        sur les passages récupérés, afin que le pipeline soit exécutable sans clé API.
        """
        if not context_passages:
            return (
                "Je ne trouve pas d'information suffisamment pertinente dans la base de connaissances. "
                "Je vous recommande de transférer ce cas à un agent humain."
            )

        bullet_points = []
        for p in context_passages:
            meta = p.get("metadata", {})
            area = meta.get("issue_area") or "Général"
            cat = meta.get("issue_category") or ""
            txt = p["text"]
            bullet_points.append(f"- [{area} / {cat}] {txt}")

        answer = (
            "Voici une réponse basée sur des cas similaires de support client :\n\n"
            "1. **Résumé du problème probable**\n"
            f"   - Votre demande semble liée à : {query}\n\n"
            "2. **Étapes proposées**\n"
            "   - Inspirez-vous des actions suivantes, observées dans des conversations similaires :\n"
            f"{chr(10).join('   ' + bp for bp in bullet_points[:3])}\n\n"
            "3. **Si le problème persiste**\n"
            "   - Notez les messages d'erreur exacts, les numéros de commande ou de ticket.\n"
            "   - Contactez un agent humain en fournissant ces détails pour une prise en charge avancée."
        )
        return answer

    @staticmethod
    def _log_request(payload: Dict[str, Any]) -> None:
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def answer_question(self, query: str) -> Dict[str, Any]:
        """
        Pipeline complet :
        - retrieval initial
        - re-ranking
        - calcul du score de confiance
        - génération de la réponse
        - logging
        """
        candidates = self._retrieve(query)
        reranked = self._rerank(query, candidates)
        confidence = self._compute_confidence(reranked)
        needs_human = self._decide_escalation(confidence)

        answer = self._generate_answer_with_llm(query, reranked)

        result = {
            "question": query,
            "answer": answer,
            "confidence": confidence,
            "needs_human": needs_human,
            "passages": reranked,
        }

        self._log_request(result)
        return result


if __name__ == "__main__":
    pipeline = RAGPipeline()
    q = "Je n'arrive pas à me connecter à mon compte, que puis-je faire ?"
    out = pipeline.answer_question(q)
    print("Réponse:", out["answer"])
    print("Score de confiance:", out["confidence"])
    print("Escalade recommandée:", out["needs_human"])


