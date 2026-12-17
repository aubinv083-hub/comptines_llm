from tokenizers import Tokenizer
from backend.generation import generate_story
from backend.config import FT2_MODEL_PATH, TOKENIZER_PATH, GENERATION_SETTINGS
from backend.loader import load_model, load_tokenizer

tokenizer = load_tokenizer()
model = load_model(FT2_MODEL_PATH, tokenizer)
trame = input("Ecris ton début d'histoire : ")

print(generate_story(model, tokenizer, trame, **GENERATION_SETTINGS))