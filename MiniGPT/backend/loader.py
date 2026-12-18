import hashlib
from dataclasses import asdict
from pathlib import Path
import torch
from tokenizers import Tokenizer
from .config import DEVICE, TOKENIZER_PATH
from .model import GPTConfig, MiniGPT


def load_model(path: Path, tokenizer: Tokenizer) -> MiniGPT:
    '''
    Recharge les poids et vérifie leur compatibilité avec le tokenizer.
    '''
    # on charge d'abord les poids sur CPU
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = GPTConfig(**checkpoint["config"])

    # vérif de la taille du vocab
    if config.vocab_size!=tokenizer.get_vocab_size():
        raise ValueError("Le vocabulaire ne correspond pas au checkpoint.")
    
    # Git peut convertir les fins de ligne du JSON en CRLF sous Windows.
    verif_hash = checkpoint.get("tokenizer_sha256")
    if verif_hash:
        raw = TOKENIZER_PATH.read_bytes()
        normalized = raw.replace(b"\r\n", b"\n")
        if verif_hash not in (hashlib.sha256(raw).hexdigest(), hashlib.sha256(normalized).hexdigest()):
            raise ValueError("Le tokenizer ne correspond pas au checkpoint.")
    
    # vérification des tokens spéciaux
    if any(tokenizer.token_to_id(tag) is None for tag in ("[UNK]", "[BOS]", "[EOS]", "[PAD]")):
        raise ValueError("Tokens spéciaux manquants.")
    
    # récrée le modèle avec la config du checkpoint
    model = MiniGPT(config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)

    return model.to(DEVICE).eval()

def load_tokenizer() -> Tokenizer:
    '''
    Charge le tokenizer en mémoire
    '''
    return Tokenizer.from_file(str(TOKENIZER_PATH))

def save_model(model: MiniGPT, path: Path) -> None:
    '''
    Enregistre les poids seuls, avec leur architecture et leur tokenizer associé.
    '''
    # sauvegarde des poids, de la config et de l'empreinte du tokenizer
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": asdict(model.config),
        "tokenizer_sha256": hashlib.sha256(TOKENIZER_PATH.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
    }

    # sauvegarde dans un fichier temporaire avant de remplacer le fichier final
    temp = path.with_suffix(".tmp")
    try:
        torch.save(checkpoint, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
