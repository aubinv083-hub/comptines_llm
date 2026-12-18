# Interface minimaliste, utilisation dans le terminal

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from MiniGPT.backend.config import FT2_MODEL_PATH, GENERATION_SETTINGS
    from MiniGPT.backend.generation import generate_story
    from MiniGPT.backend.loader import load_model, load_tokenizer

    tokenizer = load_tokenizer()  # chargement du tokenizer entrainé
    model = load_model(FT2_MODEL_PATH, tokenizer)  # chargement du model entrainé (architecture + poids)
    trame = input("Ecris ton début d'histoire : ") # saisie de la trame

    print(generate_story(model, tokenizer, trame, **GENERATION_SETTINGS))



