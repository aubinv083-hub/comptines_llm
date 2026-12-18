# MiniGPT_Story_FR

MiniGPT_Story_FR est un modèle de langage développé et entraîné à partir de zéro avec PyTorch pour générer des histoires courtes en français. À partir des premières lignes d’un récit, le modèle produit une suite token par token. Cette méthode de génération est dite autorégressive.

## Installation et lancement

L’interface nécessite Python 3.11 ou une version ultérieure. Les commandes suivantes s’exécutent à la racine du dépôt, dans le dossier contenant `app.py`, avec l’environnement Python choisi pour le projet (par exemple `.venv`) activé.

### Installation des dépendances

```bash
python -m pip install -r requirements.txt
```

Si les poids du modèle sont absents après le clonage du dépôt, la commande suivante permet de les récupérer. Elle nécessite Git LFS.

```bash
git lfs pull
```

### Démarrage de l’interface

```bash
python app.py
```

L’interface Streamlit s’ouvre dans le navigateur. Le raccourci `Ctrl+C` dans le terminal arrête le serveur.

## Utilisation

Le champ **Ton début d’histoire** contient une proposition de départ. Le bouton **Générer l’histoire** lance la génération à partir du texte affiché. Ce texte peut être modifié librement ou remplacé par une autre proposition avec **Une autre idée**.

Le bouton **Télécharger** enregistre le dernier récit au format texte.

## Structure du projet

À la racine, [app.py](app.py) lance Streamlit et [requirements.txt](requirements.txt) liste les dépendances de l'interface. Le notebook sert à entraîner le modèle. L'interface charge directement les poids déjà entraînés.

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
│   ├── interface.py
│   ├── __init__.py
│   ├── style.css
│   └── test.py
├── .gitignore
├── config.toml
├── MiniGPT.ipynb
└── requirements.txt
```

| Fichier | Description |
|---|---|
| `artifacts/ft2_model.pt` | Poids du modèle après le second ajustement fin. |
| `artifacts/tokenizer.json` | Tokenizer BPE entraîné et vocabulaire associé. |
| `artifacts/training_history.json` | Historique des métriques d'entraînement et de validation. |
| `backend/__init__.py` | Déclaration du paquet Python du moteur de génération. |
| `backend/config.py` | Lecture des paramètres du fichier TOML. |
| `backend/model.py` | Définition de l'architecture du Transformer. |
| `backend/loader.py` | Sauvegarde et chargement des checkpoints du modèle. |
| `backend/generation.py` | Génération et sélection du meilleur récit. |
| `backend/scoring.py` | Évaluation et classement des récits générés. |
| `frontend/interface.py` | Interface Streamlit de rédaction et de lecture. |
| `frontend/__init__.py` | Déclaration du paquet Python de l’interface. |
| `frontend/style.css` | Typographie et mise en page de l’interface. |
| `frontend/test.py` | Essai de génération dans le terminal. |
| `.gitignore` | Fichiers et dossiers exclus du suivi Git. |
| `config.toml` | Hyperparamètres, chemins et réglages de Streamlit. |
| `MiniGPT.ipynb` | Préparation des données, entraînement, expérimentation et évaluation du modèle. |
| `requirements.txt` | Dépendances d'entraînement du notebook, dont PyTorch avec CUDA. |

## Sources des données

- [Wikisource](https://huggingface.co/datasets/OpenLLM-France/wikisource) pour le préentraînement.
- [LeCarnet](https://huggingface.co/datasets/MaxLSB/LeCarnet) pour les deux phases d’ajustement fin.

## Configuration

Le fichier [MiniGPT/config.toml](MiniGPT/config.toml) regroupe les paramètres du modèle, de l’entraînement et de la génération.

Au démarrage, `python app.py` transmet les sections `[streamlit.*]` à Streamlit. Toute modification de ces sections nécessite un redémarrage de l’application. Un lancement direct avec `streamlit run` ignore ces réglages.

## Architecture du modèle

Le modèle repose sur une architecture Transformer de type GPT composée uniquement de blocs décodeurs.

| Paramètre | Valeur |
|---|---:|
| Nombre de paramètres | 27,53 millions |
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

### Optimisation et validation

La fonction de perte par entropie croisée mesure l’écart entre les probabilités prédites et les tokens attendus. L’optimiseur AdamW met à jour les poids du modèle. L’écrêtage des gradients limite les variations excessives lors de ces mises à jour.

Le taux d’apprentissage augmente linéairement pendant les 200 premières étapes du préentraînement (0,33 % des étapes prévues) et les 300 premières étapes de chaque ajustement fin (0,5 %). Après cette phase de montée en régime (*warmup*), il décroît progressivement selon une courbe en cosinus.

Une évaluation périodique sur des données de validation permet de surveiller le surapprentissage. À la fin de chaque phase, les poids retenus sont ceux qui ont obtenu la plus faible perte de validation.

## Génération d’histoires

Trois paramètres contrôlent la diversité des suites générées.

| Paramètre | Effet sur le choix du prochain token |
|---|---|
| `temperature` | Une valeur faible favorise les tokens les plus probables. Une valeur élevée augmente les chances de sélectionner des tokens moins probables. |
| `top_k` | La sélection se limite aux *k* tokens les plus probables. |
| `top_p` | La sélection conserve les tokens par ordre décroissant de probabilité jusqu’à ce que leur probabilité cumulée atteigne le seuil *p*. |

Lorsque plusieurs suites sont demandées, une grille de critères fixes attribue un score à chaque récit. Le classement (*reranking*) tient compte des répétitions de groupes de mots et de phrases, de la longueur du récit, de la ponctuation finale et de l’apparition de nouveaux noms propres. L’interface affiche le récit qui obtient le meilleur score.

## Évaluation

Le suivi de la perte de validation et de la perplexité (`exp(perte)`) aide à repérer les signes de sous-apprentissage ou de surapprentissage.

L’évaluation qualitative repose sur la lecture régulière des histoires produites. Elle porte sur la maîtrise du français, la qualité narrative et la cohérence du récit.

## Réglages de l'interface

Le menu **Réglages** permet d'ajuster la créativité (température), la longueur maximale de la suite et le nombre de versions à comparer. Par défaut, l'interface génère une seule suite pour limiter l'attente. Avec plusieurs versions, le modèle les écrit successivement et affiche celle qui obtient le meilleur score. Chaque clic utilise une nouvelle graine aléatoire.

Le modèle dispose de 512 tokens, dont un pour le début de séquence. Avec la configuration fournie, la suite peut atteindre 350 tokens. Un début de plus de 461 tokens laisse moins de 50 tokens pour la suite et doit être raccourci.

## Tests de l’interface

Les trois tests de [test_interface.py](tests/test_interface.py) utilisent `pytest` et Streamlit `AppTest` pour vérifier le changement d’idée, le refus d’une trame vide et la génération avec les réglages choisis. Le chargement du modèle et la génération sont simulés avec `unittest.mock`. Aucun fichier de poids n’est nécessaire.

Les tests s’exécutent depuis la racine du dépôt avec la commande suivante.

```bash
python -m pytest tests/test_interface.py -v
```

## Limites

- Taille limitée du modèle.
- Architecture simple.
- Cohérence narrative parfois insuffisante.
- Risque de changement de personnage.

## Pistes d’amélioration

- Remplacement de GELU par SwiGLU.
- Augmentation du nombre de paramètres.
- Amélioration du classement des récits générés.
- Amélioration de la qualité des données d’entraînement.

## Références

### Publications scientifiques

- **[1]** Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J.,
  Jones, L., Gomez, A. N., Kaiser, Ł. et Polosukhin, I. (2017).
  *Attention Is All You Need*.
  Advances in Neural Information Processing Systems (NeurIPS), vol. 30.
  [Lien](https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf)

### Dépôts GitHub

- **[2]** kevinpdev. (2020).
  *GPT from Scratch*.
  GitHub.
  [Lien](https://github.com/kevinpdev/gpt-from-scratch)

- **[3]** OthersideAI. (2026).
  *tinyGPT*.
  GitHub.
  [Lien](https://github.com/OthersideAI/tinyGPT)

### Tutoriels

- **[4]** Karpathy, A. (2023).
  *Let's build GPT: from scratch, in code, spelled out.*
  YouTube, tutoriel vidéo.
  [Lien](https://www.youtube.com/watch?v=kCc8FmEb1nY)

- **[5]** Code With Aarohi (2025).
  *Build a Mini GPT From Scratch with PyTorch | Step-by-Step LLM Tutorial*
  YouTube, tutoriel vidéo.
  [Lien](https://www.youtube.com/watch?v=5BQZEQUL9-k)
