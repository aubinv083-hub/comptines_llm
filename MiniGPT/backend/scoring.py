import re
from tokenizers import Tokenizer
from backend.config import NGRAM_PENALTIES, ENDING_BONUS, SENTENCE_REPETITION_PENALTY, SHORT_STORY_PENALTY, MIN_SCORE_TOKENS

def repetition_rate(words: list[str], n: int) -> float:
    '''
    Mesure le taux de répétition des groupes de mots.
    '''
    # forme les groupes de n mots consécutifs
    grams = []
    for i in range(len(words)-n+1):
        grams.append(tuple(words[i:i+n]))
    if not grams:
        return 0.0
    # part des groupes déjà rencontrés
    return 1-len(set(grams))/len(grams)

def score_story(story: str, trame: str, tokenizer: Tokenizer, name_penalty: float) -> float:
    '''
    Évalue les répétitions, les nouveaux noms et la terminaison du récit.
    '''
    # récupère les mots et les phrases de la continuation
    words = re.findall(r"\b\w+\b", story.casefold())
    sentences = [s.strip() for s in re.split(r'[.!?…«»":\n]+', story) if s.strip()]
    mots_connus = set(re.findall(r"\b\w+\b", trame.casefold()))
    noms = set()
    # identifier potentiels noms propres : on cherche les mots avec une majuscule hors début de phrase
    for sentence in sentences:
        sentence_words = re.findall(r"\b\w+\b", sentence)
        for word in sentence_words[1:]:
            if word.istitle():
                noms.add(word.casefold())
    normalized = [" ".join(s.casefold().split()) for s in sentences]

    # bonus si se termine avec de la ponctuation
    complete_ending = bool(re.search(r'[.!?…][»"]?$', story))
    # pénalité pour répétitions de groupes de mots
    ngram_penalites = []
    for n, weight in NGRAM_PENALTIES:
        ngram_penalites.append(weight*repetition_rate(words, n))
    # taux de phrases répétées
    sentence_repetition = 1-len(set(normalized))/max(1, len(normalized))
    n_tokens = len(tokenizer.encode(story, add_special_tokens=False).ids)
    # noms détectés qui ne sont pas dans la trame
    noms_absents_trame = noms-mots_connus

    # calcul du score avec les différents bonus et malus
    score = ENDING_BONUS*complete_ending
    score = score-sum(ngram_penalites)
    score = score-SENTENCE_REPETITION_PENALTY*sentence_repetition
    score = score-SHORT_STORY_PENALTY*(n_tokens<MIN_SCORE_TOKENS)
    score = score-name_penalty*len(noms_absents_trame)
    return score