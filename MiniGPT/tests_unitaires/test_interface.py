from pathlib import Path # gestion des chemins
from unittest.mock import Mock # création de fausse fonction dont les appels peuvent être contrôlés
import pytest # gestion des tests_unitaires
import streamlit as st
from streamlit.testing.v1 import AppTest # simulation de l'execution de l'interface
from MiniGPT.backend import config, generation, loader # accès à différents modules


INTERFACE = Path(__file__).resolve().parents[1] / "frontend" / "interface.py" # on récupère le chemin vers l'interface


@pytest.fixture # préparation de l'environnement de test'
def interface(monkeypatch):
    # Simule les deux contrôles du fichier de poids sans écrire sur le disque.
    poids = Mock(spec=Path)
    poids.is_file.return_value = True
    poids.stat.return_value.st_size = 1024
    monkeypatch.setattr(config, "FT2_MODEL_PATH", poids)
    monkeypatch.setattr(loader, "load_tokenizer", Mock()) # simulation du tokenizer
    monkeypatch.setattr(loader, "load_model", Mock()) # simulation du model (architecture présente)
    monkeypatch.setattr(generation, "generate_story", Mock(return_value="La lune sourit.")) # on impose une réponse prédéfinie  à ma fonction de génération qui est "la lune sourit"

    st.cache_resource.clear() # on vide la mémoire du cache
    try:
        app = AppTest.from_file(str(INTERFACE)).run() # on lance une représentation de l'interface
        assert not app.exception # vérifie qu'aucune exception non gérée n'est apparue au démarrage de l'interface.
        yield app # transmission de l'interface pour les tests_unitaires
    finally:
        st.cache_resource.clear() # une fois que le test est terminé, le cache est vidé, même si le test a échoué

# Test 1 : on test que le bouton « Une autre idée » propose une nouvelle trame non vide et différente de la précédente.
def test_autre_idee(interface): # récupération de l'interface
    debut = interface.text_area(key="trame").value # récupère le contenu de la zone de texte de l'interface
    bouton = next(b for b in interface.button if b.label == "Une autre idée") # récupère le bouton dont le texte correspond à "Une autre idée
    bouton.click().run() # simule le clic sur le bouton d'un utilisateur, ce qui déclenche la fonction def autre_idee de interface.py

    assert not interface.exception # vérification qu'aucune exception non gérée n'est apparue pendant l'execution
    proposition = interface.text_area(key="trame").value
    assert proposition.strip() # la nouvelle proposition d'idée doit contenir du texte après la suppression des espaces
    assert proposition != debut # la nouvelle proposition doit être différente de la précédente

# Test 2 : on test que une trame vide ou composée d'espaces déclenche un avertissement sans charger le modèle.
def test_trame_vide(interface):
    interface.text_area(key="trame").set_value("   \n  ")
    interface.button(key="generer").click().run()

    assert not interface.exception # même chose que test 1
    assert interface.warning[0].value == "Écris une première phrase ou choisis une idée."
    loader.load_model.assert_not_called() # ici on vérifie que le modèle n'a jamais été chargé car nous n'avions rien écris
    generation.generate_story.assert_not_called() # ici on vérifie aussi que la génération d'une histoire n'a jamais été réellement demandée

# Test 3 : on test que les paramètres sélectionnés de l'interface sont correctements transmis au modèle et que l'histoire est sauvegardée et affichée.
def test_generation_avec_reglages(interface):
    interface.text_area(key="trame").set_value("  La nuit tombait.  ") # on rempli la zone de texte par " La nuit tombait. " ; avec les espaces pour les vérification de strip()
    reglages = {s.label: s for s in interface.slider} # permet de simuler les curseurs des options 1 & 2 dans les réglages
    reglages["Créativité"].set_value(0.9) # on établit que le curseur de temperature à 0.9
    reglages["Longueur maximale de la suite"].set_value(150) # on établit que la longueur maximale de la suite est de 150 tokens
    interface.number_input[0].set_value(3) # c'est la troisième option dans les réglages, on attribut on cette 3ème option la valeur 3
    interface.button(key="generer").click().run() # on génére l'histoire avec les options établis, en simulant un click sur le bouton "générer"
# les vérifications
    assert not interface.exception # même chose que test 1
    generation.generate_story.assert_called_once() # on vérifie que la fonction de génération a été appelée une seule fois, même avec 3 candidats
    appel = generation.generate_story.call_args # pour générer l'histoire on fait appel à deux types d'arguments : args et kwargs
    assert appel.args[2] == "La nuit tombait." # args : arguments positionnels ; 2 car 0=> Modele, 1=> Tokenizer, 2=> Trame : on vérifie donc que la trame est "La nuit tombait." sans les espaces
    assert appel.kwargs["temperature"] == pytest.approx(0.9) # kwargs : arguments nommés, car on spécifie que température == 0.9; test.approx car cela permet de comparer deux nombres avec une faible tolérance
    assert appel.kwargs["max_new_tokens"] == 150 # même chose, c'est un arguments nommés : on vérifie que la longueur maximale de la suite est de 150 tokens
    assert appel.kwargs["n_candidates"] == 3 # même chose, c'est un arguments nommés : on vérifie que la fonction de génération a bien reçu la demande de comparer 3 versions de la suite
    assert interface.session_state["histoire"] == "La lune sourit." # vérification qu'il y a bien une histoire enregistrée dans la memoire de l'interface (session state) et qu'elle est 'La lune sourit.'
    assert any("La lune sourit." in element.proto.body for element in interface.get("html")) # dernière vérification de la bonne écriture de l'intsruction html qui permet d'afficher l'histoire
