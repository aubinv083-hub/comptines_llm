
# MiniGPT_Story_FR

## Qu'est-ce que c'est ? 

MiniGPT_Story_FR est un modèle de langage développé from scratch avec PyTorch, spécialisé dans la génération d'histoires courtes en français.


## Comment ça marche ?

- Génération d'histoires à partir d'une trame définie par l'utilisateur.
- Génération autorégressive de tokens.
- Contrôle de la diversité avec Temperature, Top-k et Top-p.
- Sélection de la meilleure histoire par reranking.
- Sauvegarde et rechargement des modèles entraînés.


## Structure du projet

La construction du modèle se fait dans le fichier MiniGPT.ipynb afin de centraliser le processus.
Il fait office de "laboratoire", car, en pratique, le script de génération d'histoire appelé par le front, charge directement le modèle préenregistré. 

Arborescence temporaire. REste à ajouter entre autres les fichiers de génération d'histoire et du front-end.

```text
MiniGPT/
├── artifacts/
│   ├── ft2_model.pt
│   ├── tokenizer.json
│   └── training_history.json
├── backend/
│   ├── __init__.py
│   ├── config.py
│   ├── model.py
│   ├── loader.py
│   ├── generation.py
│   └── scoring.py
├── frontend/
│   └── xxx.py
├── .gitignore
├── config.toml
├── MiniGPT.ipynb
├── README.md
└── requirements.txt
```

| Fichier | Description |
|---|---|
| `artifacts/ft2_model.pt` | Poids du modèle après le second finetuning. |
| `artifacts/tokenizer.json` | Tokenizer BPE entraîné et vocabulaire associé. |
| `artifacts/training_history.json` | Historique des métriques d'entraînement et de validation. |
| `backend/__init__.py` | Backend déclaré comme package Python. |
| `backend/config.py` | Lecture du fichier TOML pour récupération des paramètres. |
| `backend/model.py` | Définition de l'architecture du Transformer. |
| `backend/loader.py` | Sauvegarde et chargement des checkpoints du modèle. |
| `backend/generation.py` | Génération et sélection du meilleur récit. |
| `backend/scoring.py` | Évaluation et classement des récits générés. |
| `frontend/xxx.py` | Interface utilisateur et bridge avec le backend. |
| `.gitignore` | Fichiers et dossiers exclus du suivi Git. |
| `config.toml` | Configuration centralisée des hyperparamètres et des chemins. |
| `MiniGPT.ipynb` | Préparation des données, entraînement, expérimentation et évaluation du modèle. |
| `README.md` | Présentation et documentation du projet. |
| `requirements.txt` | Liste des dépendances Python nécessaires à l'exécution. |


## Sources des données

- Wikisource :
  https://huggingface.co/datasets/OpenLLM-France/wikisource

- LeCarnet :
  https://huggingface.co/datasets/MaxLSB/LeCarnet


## Configuration

Les hyperparamètres du modèle, de l'entraînement et de la génération sont centralisés dans config.toml.


## Architecture du modèle

Le modèle repose sur une architecture Transformer
Decoder-Only de type GPT.

| Paramètre | Valeur |
|---|---:|
| Nombre de paramètres | 27.53 millions |
| Taille du vocabulaire | 4 000 |
| Fenêtre de contexte | 512 tokens |
| Dimension des embeddings | 512 |
| Nombre de blocs Transformer | 8 |
| Nombre de têtes d'attention | 8 |
| Dimension du FFN | 2 048 |
| Fonction d'activation | GELU |
| Dropout | 5 % |
| Tokenizer | Byte-Level BPE |
| Optimiseur | AdamW |

Le modèle utilise une attention causale multi-têtes, des embeddings positionnels appris, des connexions résiduelles, une architecture Pre-LayerNorm et le partage des poids entre les embeddings et la projection finale.


## Entraînement

L'apprentissage est réalisé en trois phases successives.

| Phase | Corpus | Objectif |
|---|---|---|
| Pretraining | Wikisource | Apprentissage du français |
| Finetuning 1 | LeCarnet | Apprentissage narratif |
| Finetuning 2 | LeCarnet | Approfondissement narratif |

Les corpus sont nettoyés, normalisés et dédupliqués avant leur tokenisation.

FT1 et FT2 utilisent des sous-ensembles distincts du corpus LeCarnet.

L'entraînement utilise :
- Cross-Entropy Loss : métrique d'évaluation qui mesure l'écart entre la prédiction du modèle et les tokens attendus pour orienter l'apprentissage.
- AdamW : optimizer standard, robuste à l'overfitting et généralise bien 
- Warmup et Cosine Decay : 
    - Warmup : Learning rate monte linéairement sur 0.33% à 0.5% respectivement du préentrainement et du finetuning pour stabiliser les poids, éviter les gradients instables au début.
    - Cosine Decay : Une fois le pic atteint, learning rate baisse progressivement selon une courbe cosinus pour éviter les arrêts brusques et favorisaer la stabilisation des poids.
- Gradient Clipping : éviter explosion des gradients. 
- Validation périodique : évaluation hors-échantillon pour éviter le surapprentissage
- Restauration des meilleurs poids : on garde la version du modèle avec la plus faible loss de validation et non celle issue de la dernière étape d'entrainement.


## Génération d'histoires

Le contrôle de la diversité des histoires s'opère via 3 canaux : 

- temperature : valeur faible favorise les tokens les plus probable, une valeur élevée l'originalité.
- top_k : limite la sélection aux k tokens les plus probables.
- top-p : limite la sélection au plus petit ensemble de tokens dont la probabilité cumulée atteint le seuil p.

Le modèle génère plusieurs suites ou continuations et les classe (reranking) selon les critères suivants :

- Répétitions de groupes de mots.
- Répétitions de phrases.
- Longueur de l'histoire.
- Ponctuation finale.
- Apparition de nouveaux noms propres.

Ce procédé permet d'obtenir la "meilleure" histoire parmi les histoires potentielles, selon des critères déterministes. 


## Evaluation

L'analyse de la loss de validation et de la perplexité (exp(loss)) permettent de détecter les signes de sous/sur-apprentissage.
Les capacités de génération du modèle sont évaluées de manière itérative en analysant la qualité des histoires produites selon trois critères : la maîtrise de la langue, la qualité narrative et la cohérence du récit.


## Utilisation

L'utilisateur écrit sa trame narrative (prompt) dans la zone dédiée de l'interface, envoie la requête au modèle et celui-ci termine son histoire sur 350 tokens max.


## Limites

- Taille limitée du modèle.
- Architecture simple.
- Cohérence narrative parfois insuffisante.
- Risque de changement de personnage. 


## Pistes d'améliorations

- Remplacer GELU par SwiGLU.
- Augmenter le nombre de paramètres.
- Amélioration du reranking.
- Amélioration de la qualité des données d'entraînement.


## Références

### Publications scientifiques

- **[1]** Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J.,
  Jones, L., Gomez, A. N., Kaiser, Ł. et Polosukhin, I. (2017).
  [Attention Is All You Need.](https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf)
  Advances in Neural Information Processing Systems (NeurIPS), vol. 30.

### Repo GitHub

- **[2]** kevinpdev. (2020).
  [GPT from Scratch](https://github.com/kevinpdev/gpt-from-scratch)
  GitHub.

- **[3]** OthersideAI. (2026).
  [tinyGPT](https://github.com/OthersideAI/tinyGPT)
  GitHub.

### Tutoriels

- **[4]** Karpathy, A. (2023).
  [Let's build GPT: from scratch, in code, spelled out.](https://www.youtube.com/watch?v=kCc8FmEb1nY)
  YouTube, tutoriel vidéo.

- **[5]** Code With Aarohi  (2025)
  [Build a Mini GPT From Scratch with PyTorch | Step-by-Step LLM Tutorial](https://www.youtube.com/watch?v=5BQZEQUL9-k)
  YouTube, tutoriel vidéo. 