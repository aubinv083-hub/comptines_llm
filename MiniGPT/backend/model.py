from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from .config import INIT_STD, IGNORE_INDEX


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int
    n_embd: int
    n_head: int
    n_layer: int
    dropout: float
    ffn_dim: int = 1408


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        '''
        Prépare les projections QKV: requêtes, clés et valeurs.
        '''
        super().__init__()
        self.n_head = config.n_head

        # taille d'une tête (512/8=64)
        self.head_dim = config.n_embd//config.n_head
        self.dropout = config.dropout

        # une seule couche pour calculer Q, K et V
        self.qkv = nn.Linear(config.n_embd, 3*config.n_embd)
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, cache: dict | None = None) -> torch.Tensor:
        '''
        Chaque position ne consulte que les tokens précédents et elle-même.
        '''
        batch_size, sequence_length, channels = x.shape

        # on récupère Q, K et V
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        # on découpe les vecteurs en 8 têtes de taille 64
        q = q.view(batch_size, sequence_length, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, sequence_length, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, sequence_length, self.n_head, self.head_dim).transpose(1, 2)

        # En génération, chaque couche réutilise les clés et valeurs du texte déjà lu.
        if cache is not None:
            if self in cache:
                prev_k, prev_v = cache[self]
                k = torch.cat((prev_k, k), dim=2)
                v = torch.cat((prev_v, v), dim=2)
            cache[self] = k, v

        # pas de dropout en génération
        attention_dropout = self.dropout if self.training else 0.0

        # Le dernier token seul peut consulter tout le contexte, sans masque.
        attention_output = F.scaled_dot_product_attention(q, k, v, is_causal=sequence_length > 1, dropout_p=attention_dropout)

        # on rassemble les 8 têtes pour revenir à 512 dimensions
        attention_output = attention_output.transpose(1, 2).contiguous().view(batch_size, sequence_length, channels)
        projected_output = self.proj(attention_output)

        return self.resid_dropout(projected_output)


class SwiGLU(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        '''
        FFN avec porte: silu(gate(x)) * up(x), puis retour à 512.
        '''
        super().__init__()
        self.gate = nn.Linear(config.n_embd, config.ffn_dim)
        self.up = nn.Linear(config.n_embd, config.ffn_dim)
        self.down = nn.Linear(config.ffn_dim, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # la porte décide quelle part de l'information passe
        hidden = F.silu(self.gate(x))*self.up(x)
        return self.dropout(self.down(hidden))


class TransformerBlock(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        '''
        Associe attention et réseau feed-forward dans un bloc pré-LN.
        '''
        super().__init__()

        # normalisation avant l'attention
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)

        # FFN SwiGLU: passage de 512 à 1408 puis retour à 512
        self.ffn = SwiGLU(config)

    def forward(self, x: torch.Tensor, cache: dict | None = None) -> torch.Tensor:
        '''
        Applique les deux sous-couches avec leurs connexions résiduelles.
        '''
        normalized_input = self.ln_1(x)
        attention_output = self.attn(normalized_input, cache)

        # connexion résiduelle pour garder l'information de départ
        x = x+attention_output

        # on normalise de nouveau avant le FFN
        normalized_attention = self.ln_2(x)
        ffn_output = self.ffn(normalized_attention)

        # deuxième connexion résiduelle
        return x+ffn_output


class MiniGPT(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        '''
        Construit le GPT avec embeddings de position appris et poids partagés.
        '''
        super().__init__()

        # vérif que les dimensions sont divisibles par le nombre de têtes
        if config.n_embd%config.n_head!=0:
            raise ValueError("La dimension des embeddings doit être divisible par le nombre de têtes.")

        self.config = config
        self.block_size = config.block_size

        # un vecteur de taille 512 pour chaque token du vocab
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)

        # un vecteur pour chaque position possible dans le contexte
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)

        self.dropout = nn.Dropout(config.dropout)

        # création des 8 blocs Transformer
        blocks = []
        for _ in range(config.n_layer):
            blocks.append(TransformerBlock(config))
        self.blocks = nn.Sequential(*blocks)

        # dernière normalisation avant la prédiction
        self.ln_final = nn.LayerNorm(config.n_embd)

        # passage de 512 dimensions aux 4000 tokens du vocab
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # mêmes poids utilisés en entrée et en sortie pour réduire le nombre de paramètres
        self.lm_head.weight = self.token_embedding.weight

        # init des poids du modèle
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        '''
        Initialise les matrices avec la même distribution que le modèle initial.
        '''
        # init aléatoire avec une loi normale
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=INIT_STD)

            # biais sont initialisés à 0
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, *, cache: dict | None = None) -> tuple:
        '''
        Renvoie les logits et, si disponibles, la loss des cibles non masquées.
        '''
        seq = idx.size(1)

        # vérif que la séquence ne dépasse pas les 512 tokens
        if seq>self.block_size:
            raise ValueError(f"Séquence {seq} > contexte max {self.block_size}")

        # Après la trame, seul le token qui vient d'être ajouté reste à traiter.
        start = seq - 1 if cache else 0
        positions = torch.arange(start, seq, device=idx.device)

        # récupération des embeddings des tokens et de leurs positions
        token_embeddings = self.token_embedding(idx[:, start:])
        position_embeddings = self.position_embedding(positions)

        # addition des deux embeddings pour prendre en compte l'ordre des tokens
        x = token_embeddings+position_embeddings
        x = self.dropout(x)

        # passage dans les 8 blocs Transformer
        for block in self.blocks:
            x = block(x, cache)
        x = self.ln_final(x)

        # on obtient un score pour chaque token du vocab
        logits = self.lm_head(x)
        loss = None

        # calcul de la loss seulement si on dispose des vraies réponses
        if targets is not None:

            # on rassemble les dimensions batch et séquence pour la cross entropy
            flat_logits = logits.reshape(-1, logits.size(-1))
            flat_targets = targets.reshape(-1)

            # comparaison entre les prédictions et les tokens attendus
            loss = F.cross_entropy(flat_logits, flat_targets, ignore_index=IGNORE_INDEX)

        return logits, loss