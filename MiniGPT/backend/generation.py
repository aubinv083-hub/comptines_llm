import re
import torch
from tokenizers import Tokenizer
from .model import MiniGPT
from .scoring import score_story
from .config import REPETITION_WINDOW

@torch.inference_mode()
def generate_text(model: MiniGPT, tokenizer: Tokenizer, prompt: str, max_new_tokens: int, min_new_tokens: int, temperature: float, top_k: int, top_p: float, repetition_penalty: float, seed: int) -> str:
    '''
    Génère la suite de la trame de manière autorégressive.
    '''
    device = next(model.parameters()).device
    # seed différente pour chaque candidat
    rng = torch.Generator(device=device).manual_seed(seed)
    # récupère EOS et les tokens à interdire (padding, inconnu et début de séq)
    eos = tokenizer.token_to_id("[EOS]")
    blocked = [tokenizer.token_to_id(t) for t in ("[PAD]", "[UNK]", "[BOS]")]
    # tokenisation de la trame avec BOS au début
    ids = [tokenizer.token_to_id("[BOS]")]+tokenizer.encode(prompt, add_special_tokens=False).ids
    generated = torch.tensor([ids], device=device)
    new_ids = []
    cache = {}
    model.eval()

    # génération d'un token à la fois
    for _ in range(max_new_tokens):
        logits, _ = model(generated, cache=cache)
        scores = logits[0, -1].float().clone()

        # pénalité sur les tokens récemment générés pour éviter les répétitions
        if new_ids:
            recent = list(set(new_ids[-REPETITION_WINDOW:]))
            recent_scores = scores[recent]
            scores[recent] = torch.where(recent_scores<0, recent_scores*repetition_penalty, recent_scores/repetition_penalty)

        scores[blocked] = -torch.inf
        # empêche EOS avant le nombre minimum de tokens
        if len(new_ids)<min_new_tokens:
            scores[eos] = -torch.inf

        # température règle la diversité des prédictions
        scores /= temperature
        # top-k: on garde les scores les plus élevés
        top_k_limit = min(top_k, scores.numel())
        threshold = torch.topk(scores, top_k_limit).values[-1]
        scores[scores<threshold] = -torch.inf
        # top-p: on garde les tokens jusqu'au seuil de probabilité cumulée
        sorted_scores, sorted_indices = scores.sort(descending=True)
        sorted_probabilities = sorted_scores.softmax(-1)
        cumulative_probabilities = sorted_probabilities.cumsum(-1)
        removed = cumulative_probabilities-sorted_probabilities>=top_p
        scores[sorted_indices[removed]] = -torch.inf

        # softmax puis tirage aléatoire du prochain token
        probabilities = scores.softmax(-1)
        token = torch.multinomial(probabilities, 1, generator=rng)
        token_id = token.item()
        # arret si le modèle prédit EOS
        if token_id==eos:
            break

        # ajoute le token au contexte pour prédire le suivant
        new_ids.append(token_id)
        generated = torch.cat((generated, token.view(1, 1)), dim=1)

    # décodage des nouveaux tokens en texte
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip()


def generate_story(model: MiniGPT, tokenizer: Tokenizer, trame: str, *, n_candidates: int, temperature: float, top_k: int, top_p: float, repetition_penalty: float, min_new_tokens: int, max_new_tokens: int, name_penalty: float, seed: int) -> str:
    '''
    Génère plusieurs continuations et sélectionne la meilleure.
    '''
    # limite la génération à la place dispo dans le contexte (dont BOS)
    prompt_length = len(tokenizer.encode(trame, add_special_tokens=False).ids)
    available_tokens = model.block_size-prompt_length-1
    if available_tokens < min_new_tokens:
        raise ValueError(f"Début trop long ({prompt_length} tokens). Réduis-le à {model.block_size - min_new_tokens - 1} tokens maximum.")
    max_new_tokens = min(max_new_tokens, available_tokens)

    # vérification des paramètres avant la génération
    if n_candidates<1 or not 0<=min_new_tokens<=max_new_tokens or max_new_tokens<1:
        raise ValueError("Nombre de candidats ou longueurs invalides.")
    if temperature<=0 or top_k<1 or not 0<top_p<=1 or repetition_penalty<1:
        raise ValueError("Paramètres de génération invalides.")

    # génère plusieurs suites avec des seeds différentes
    candidates = []
    for i in range(n_candidates):
        continuation = generate_text(model, tokenizer, trame, max_new_tokens, min_new_tokens, temperature, top_k, top_p, repetition_penalty, seed+i)
        candidates.append(continuation)

    # garde la meilleure continuation non vide
    best = max(candidates, key=lambda s: (bool(s), score_story(s, trame, tokenizer, name_penalty)))

    # Si la limite de tokens coupe une phrase, on s'arrête à la dernière phrase complète.
    endings = list(re.finditer(r'[.!?…](?:\s*[»”"])?', best))
    if endings:
        best = best[:endings[-1].end()]
    return trame.strip()+"\n\n"+best
