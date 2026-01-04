# RAG PDF Explorer

Mini-projet pour poser des questions sur un PDF en utilisant un pipeline RAG.

## Objectif
- Extraire le texte d’un PDF
- Découper en chunks
- Créer des embeddings
- Rechercher les chunks les plus pertinents via FAISS

## Stack
- Python
- pypdf
- sentence-transformers
- FAISS (CPU)

## Usage
1. Copier ton PDF dans le dossier `docs/` (ex: `sample.pdf`)
2. Lancer le script :

```bash
python rag_pdf.py
