import random
from html import escape
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Il était une fois… · MiniGPT", page_icon="📖") # Titre + logo de l'onglet

with st.spinner("Démarrage de MiniGPT…"): # interface de chargement
    from MiniGPT.backend.config import FT2_MODEL_PATH, GENERATION_SETTINGS
    from MiniGPT.backend.generation import generate_story
    from MiniGPT.backend.loader import load_model, load_tokenizer


IDEES = [
    "Un soir, Léo le petit renard aperçut une étoile filante. Il ferma les yeux et fit un vœu.",
    "Un matin, Louise trouva une lettre sous sa porte. Elle venait de la Lune.",
    "Dans le grenier de son grand-père, Tom trouva un bateau en papier qui sentait la mer.",
    "Chaque soir, une étoile venait se poser sur le bord de la fenêtre de Nina.",
    "Le jour de ses sept ans, Léo comprit enfin ce que lui racontait son chat.",
] # petit stock d'idée de début d'histoire


@st.cache_resource(show_spinner="Chargement de MiniGPT…")
def charger_modele(): # fonction pour la génération de l'histoire
    if not FT2_MODEL_PATH.is_file() or FT2_MODEL_PATH.stat().st_size < 1024:
        raise FileNotFoundError("Modèle absent. Lance « git lfs pull » à la racine du projet.")
    tokenizer = load_tokenizer()
    return load_model(FT2_MODEL_PATH, tokenizer), tokenizer


def autre_idee(): # fonction pour les propositions de début d'histoire
    st.session_state.trame = random.choice([t for t in IDEES if t != st.session_state.trame])


st.html(Path(__file__).with_name("style.css")) # paramétrage du style du texte, de la couleur ect.. dans frontend/style.css (charge le fichier css dans la page)
st.session_state.setdefault("trame", IDEES[0])

titre, banana = st.columns([3, 2], vertical_alignment="center") # Audric elle est pour toi celle-là
with titre: # premier bloc de l'interface
    st.html('<div class="marque">MiniGPT</div>') # option de la class marque dans css pour le premier mot de l'interface
    st.title("Il était une fois…", anchor=False)
    st.write("Écris les premières lignes et laisse MiniGPT imaginer la suite.")

st.divider() # ligne de séparation

options = GENERATION_SETTINGS.copy()
with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"): # menu "Réglages"
    st.subheader("Ton début d’histoire", anchor=False, width="content")
    with st.popover("Réglages", icon=":material/tune:"):# menu des réglages
        options["temperature"] = st.slider(
            "Créativité", 0.3, 1.3, options["temperature"], 0.05,
            help="Plus la température est élevée, plus la suite est imprévisible.", # petit point d'intérrogation
        ) # réglage de la température
        options["max_new_tokens"] = st.slider(
            "Longueur maximale de la suite", options["min_new_tokens"],
            options["max_new_tokens"], options["max_new_tokens"], 10, format="%d tokens",
        ) # réglage du nombre de tokens, c'est à dire la longueur maximale de la suite de l'histoire
        options["n_candidates"] = st.number_input(
            "Versions à comparer", 1, options["n_candidates"], 1,
            help="MiniGPT garde la mieux notée. Chaque version prend un peu plus de temps.", # petit point d'intérrogation
        ) # réglage du nombre de version de suite, pour choisir la meilleure

# deuxième bloc de l'interface
trame = st.text_area(
    "Ton début d’histoire", key="trame", height=165, label_visibility="collapsed",
    placeholder="Un matin, en ouvrant les volets…",
).strip() # rectangle pour écrire le début d'histoire'

with st.container(horizontal=True, vertical_alignment="center"): # les boutons
    st.button("Une autre idée", icon=":material/casino:", on_click=autre_idee)
    st.button("Effacer", type="tertiary", on_click=st.session_state.update, kwargs={"trame": ""})
    st.space("stretch")
    generer = st.button("Générer l’histoire", key="generer", type="primary", icon=":material/ink_pen:")

if generer: # si on a appuyé sur le bouton "Générer l'histoire"
    if not trame:
        st.warning("Écris une première phrase ou choisis une idée.") # mais qu'il n'y a rien d'écrit dans le rectangle, alors...
    else:
        options["seed"] = random.randrange(2**32) # permet d'avoir une histoire différente à chaque fois, même avec une trame identique
        try:
            modele, tokenizer = charger_modele() # activation du modèle
            with st.spinner("MiniGPT écrit la suite…"):
                st.session_state.histoire = generate_story(modele, tokenizer, trame, **options) # génération de l'histoire'
        except (OSError, ValueError, RuntimeError) as erreur:
            st.error(str(erreur))

 # dernier bloc de l'interface : affichage de l'histoire
if "histoire" in st.session_state:
    histoire = st.session_state.histoire
    st.divider() # ligne de séparation du troisième bloc
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"): # configuration du texte
        st.subheader("Ton histoire", anchor=False, width="content")
        st.download_button("Télécharger", histoire, "histoire.txt", "text/plain",
                           icon=":material/download:", on_click="ignore") # bouton de téléchargement du texte généré
    st.html(f'<article class="histoire">{escape(histoire)}</article>') # affiche l'histoire générée avec application de mon style css, de style.css
