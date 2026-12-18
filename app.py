import os
import sys
import tomllib # permet de lire les fichiers TOML (ex : config.toml)
from pathlib import Path
from streamlit.web.cli import main_run

RACINE = Path(__file__).resolve().parent
DOSSIER_APP = RACINE / "MiniGPT"
CIBLE_APP = Path("frontend/interface.py")


def charger_options_streamlit(chemin_config: Path) -> dict[str, dict[str, object]]: # fonction de récupération des paramètres de config.toml
    with chemin_config.open("rb") as fichier: # lecture du fichier TOML en read binary (rb)
        donnees = tomllib.load(fichier) # transforme le fichier config.toml en dictionnaire
    return donnees.get("streamlit", {})


def lancer_streamlit(args: list[str]) -> None:
    os.chdir(DOSSIER_APP) # on change de directory, on se positionne au niveau de celui de interface.py
    options = charger_options_streamlit(Path("config.toml")) # on stock ma fonction précédente dans "options"

    with main_run.make_context("run", [str(CIBLE_APP), *args]) as contexte: # préparation de l'environnement de lancement de streamlit
        # utilisation de deux boucles for (imbriquées), pour parcourir les options de config.toml qui est maintenant un dictionnaire
        for section, valeurs in options.items():
            for cle, valeur in valeurs.items():
                param = f"{section}_{cle}"
                if param in contexte.params and contexte.params[param] is None: # condition qui effectue deux vérifications par rapport aux paramètres (reconnaissance & présence)
                    contexte.params[param] = valeur # si les deux conditions sont respectées alors on applique la valeur du fichier TOML

        main_run.invoke(contexte) # lancement de streamlit avec toutes les options de config.toml pris en compte


def main() -> None:
    lancer_streamlit(sys.argv[1:]) # permet de récupérer des arguments spécifiques qu'on aurait établis dans le terminal, par exemple le server.port ou theme.base  ect.


if __name__ == "__main__": # permet d'exectuer main() si on lance 'python app.py' directement, sans utiliser 'streamlit run'
    main()