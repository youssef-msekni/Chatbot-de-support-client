## Projet 3 – # Chatbot de Support Client

Ce dépôt contient un pipeline complet de Retrieval-Augmented Generation (RAG) construit autour du dataset `NebulaByte/E-Commerce_Customer_Support_Conversations`. Le système indexe les conversations de support, retrouve les passages pertinents, applique un re-ranking via cross-encoder et génère une réponse structurée avec estimation de confiance et recommandation d’escalade.

---

### 1. Prérequis

- **Python 3.10+** (les versions 3.9–3.11 ont été testées dans Colab)
- **pip** à jour (`python -m pip install --upgrade pip`)
- **Git** (si vous clonez le repo)
- Optionnel mais recommandé :
  - GPU compatible CUDA (pour accélérer l’encodage des embeddings)
  - Connexion internet stable 

---

### 2. Étapes d’installation

1. **Cloner le dépôt**  
   ```bash
   git clone https://github.com/med-amir-jlidi/projet-ds-nlp
   cd projet-ds-nlp
   ```

2. **Créer un environnement virtuel (optionnel mais conseillé)**  
   ```bash
   python -m venv .venv
   # Windows PowerShell
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```
---

### 3. Procédure d’exécution

- **Ouvrir Notebook principal** : `main.ipynb`
  - Excuter tous les cellule de ce notebook:
    1. Installation des dépendances
    2. Création des modules (`build_index.py`, `rag_pipeline.py`)
    3. Construction de l’index
    4. Initialisation du pipeline
    5. Tests interactifs (`chat()` fonction helper)
    6. Interface Gradio pour un chatbot web
    7. Logging et analyse des statistiques


---

### 4. Ressources complémentaires

- Documentation du rapport : `rapport_projet.pdf`
- Données générées :
  - `data/passages.jsonl` : contient les passages (chunks) centrés sur les messages **agent**.
  - `data/index.faiss`    : contient un index vectoriel FAISS.
  - `logs/requests.jsonl` : contient les interactions utlisateur, chatbot sont enregistrées dans ce fichier.

