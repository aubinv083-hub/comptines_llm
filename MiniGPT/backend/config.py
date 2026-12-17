from pathlib import Path
import tomllib
import torch

ROOT = Path(__file__).resolve().parent.parent

with (ROOT/"config.toml").open("rb") as file:
    settings = tomllib.load(file)

SEED = settings["environment"]["SEED"]

# chemins
ARTIFACTS = ROOT/settings["paths"]["ARTIFACTS"]
MODEL_PATH = ROOT/settings["paths"]["MODEL_PATH"]
FT_MODEL_PATH = ROOT/settings["paths"]["FT_MODEL_PATH"]
FT2_MODEL_PATH = ROOT/settings["paths"]["FT2_MODEL_PATH"]
TOKENIZER_PATH = ROOT/settings["paths"]["TOKENIZER_PATH"]
HISTORY_PATH = ROOT/settings["paths"]["HISTORY_PATH"]

# architecture du transformer
VOCAB_SIZE = settings["architecture"]["VOCAB_SIZE"]
BLOCK_SIZE = settings["architecture"]["BLOCK_SIZE"]
N_EMBD = settings["architecture"]["N_EMBD"]
N_HEAD = settings["architecture"]["N_HEAD"]
N_LAYER = settings["architecture"]["N_LAYER"]
DROPOUT = settings["architecture"]["DROPOUT"]
INIT_STD = settings["architecture"]["INIT_STD"]

# specs import du dataset Wikisource
BASE_DATASET = settings["wikisource"]["BASE_DATASET"]
MAX_DOCUMENTS = settings["wikisource"]["MAX_DOCUMENTS"]
MIN_CHARACTERS = settings["wikisource"]["MIN_CHARACTERS"]
WIKISOURCE_SHUFFLE_BUFFER = settings["wikisource"]["WIKISOURCE_SHUFFLE_BUFFER"]
WIKISOURCE_VALIDATION_RATIO = settings["wikisource"]["WIKISOURCE_VALIDATION_RATIO"]

# specs import du dataset LeCarnet
STORY_DATASET = settings["lecarnet"]["STORY_DATASET"]
MAX_STORIES = settings["lecarnet"]["MAX_STORIES"]
MAX_STORIES_FT2 = settings["lecarnet"]["MAX_STORIES_FT2"]
MAX_VALIDATION_STORIES = settings["lecarnet"]["MAX_VALIDATION_STORIES"]
MIN_STORY_CHARACTERS = settings["lecarnet"]["MIN_STORY_CHARACTERS"]
MAX_STORY_CHARACTERS = settings["lecarnet"]["MAX_STORY_CHARACTERS"]
STORY_SELECTION_BATCH_SIZE = settings["lecarnet"]["STORY_SELECTION_BATCH_SIZE"]

# specs tokenization
BPE_MIN_FREQUENCY = settings["tokenization"]["BPE_MIN_FREQUENCY"]
TOKENIZATION_BATCH_SIZE = settings["tokenization"]["TOKENIZATION_BATCH_SIZE"]

# paramétrage préentrainement
PRETRAIN_STEPS = settings["pretraining"]["PRETRAIN_STEPS"]
PRETRAIN_LR = settings["pretraining"]["PRETRAIN_LR"]
PRETRAIN_WARMUP = settings["pretraining"]["PRETRAIN_WARMUP"]
PRETRAIN_EVAL_INTERVAL = settings["pretraining"]["PRETRAIN_EVAL_INTERVAL"]

# paramétrage fine tuning étape 1
FINETUNE_STEPS = settings["finetuning"]["FINETUNE_STEPS"]
FINETUNE_LR = settings["finetuning"]["FINETUNE_LR"]
FINETUNE_WARMUP = settings["finetuning"]["FINETUNE_WARMUP"]
FINETUNE_EVAL_INTERVAL = settings["finetuning"]["FINETUNE_EVAL_INTERVAL"]

# paramétrage fine tuning étape 2
FINETUNE2_STEPS = settings["finetuning2"]["FINETUNE2_STEPS"]
FINETUNE2_LR = settings["finetuning2"]["FINETUNE2_LR"]
FINETUNE2_WARMUP = settings["finetuning2"]["FINETUNE2_WARMUP"]
FINETUNE2_EVAL_INTERVAL = settings["finetuning2"]["FINETUNE2_EVAL_INTERVAL"]

# paramétrage early stopping
EARLY_STOP_PATIENCE = settings["early_stopping"]["EARLY_STOP_PATIENCE"]
EARLY_STOP_MIN_DELTA = settings["early_stopping"]["EARLY_STOP_MIN_DELTA"]
EARLY_STOP_MIN_STEPS = settings["early_stopping"]["EARLY_STOP_MIN_STEPS"]

# paramétrage optimisation
BATCH_SIZE = settings["optimization"]["BATCH_SIZE"]
EVAL_WINDOWS = settings["optimization"]["EVAL_WINDOWS"]
WEIGHT_DECAY = settings["optimization"]["WEIGHT_DECAY"]
BETAS = tuple(settings["optimization"]["BETAS"])
GRAD_CLIP = settings["optimization"]["GRAD_CLIP"]
IGNORE_INDEX = settings["optimization"]["IGNORE_INDEX"]
PADDING_MULTIPLE = settings["optimization"]["PADDING_MULTIPLE"]
NUM_WORKERS = settings["optimization"]["NUM_WORKERS"]
MIN_LR_RATIO = settings["optimization"]["MIN_LR_RATIO"]

# paramètres utilisés par scoring.py
ENDING_BONUS = settings["reranking"]["ENDING_BONUS"]
NGRAM_PENALTIES = settings["reranking"]["NGRAM_PENALTIES"]
SENTENCE_REPETITION_PENALTY = settings["reranking"]["SENTENCE_REPETITION_PENALTY"]
MIN_SCORE_TOKENS = settings["reranking"]["MIN_SCORE_TOKENS"]
SHORT_STORY_PENALTY = settings["reranking"]["SHORT_STORY_PENALTY"]

# paramètres de generation.py
GENERATION_SETTINGS = settings["GENERATION_SETTINGS"]
REPETITION_WINDOW = settings["reranking"]["REPETITION_WINDOW"]

# détection gpu ou cpu
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type=="cuda"
AMP_DTYPE = torch.bfloat16 if USE_AMP and torch.cuda.is_bf16_supported() else torch.float16
