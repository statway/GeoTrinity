"""Per-image Transformer AE without diffusion or shared-reference attention."""

import torch
from torch import nn


class TransformerAE(nn.Module):
    """Encode 16 seven-by-seven patches into one latent, then decode that latent."""

    def __init__(self, *, emb_dim=128, num_heads=4, mlp_dim=256, num_layers=2,
                 dropout=0.1, min_val=0.0, max_val=1.0, scale_out=False):
        super().__init__()
        if emb_dim < 1 or num_heads < 1 or emb_dim % num_heads or num_layers < 1:
            raise ValueError('Positive dimensions/layers and emb_dim divisible by num_heads are required.')
        if not 0 <= dropout < 1 or not min_val < max_val:
            raise ValueError('Invalid dropout or output bounds.')
        self.emb_dim = emb_dim
        self.scale_out = scale_out
        self.input_proj = nn.Linear(49, emb_dim)
        self.encoder_position_embedding = nn.Parameter(torch.empty(1, 16, emb_dim))
        self.decoder_position_embedding = nn.Parameter(torch.empty(1, 16, emb_dim))
        nn.init.trunc_normal_(self.encoder_position_embedding, std=0.02)
        nn.init.trunc_normal_(self.decoder_position_embedding, std=0.02)

        def encoder_layers():
            return nn.ModuleList([
                nn.TransformerEncoderLayer(emb_dim, num_heads, mlp_dim, dropout,
                                           batch_first=True, activation='gelu', norm_first=True)
                for _ in range(num_layers)
            ])

        self.encoder = encoder_layers()
        self.encoder_norm = nn.LayerNorm(emb_dim)
        self.pool_query = nn.Parameter(torch.zeros(emb_dim, 1))
        self.encoder_post = nn.Sequential(nn.Linear(emb_dim, mlp_dim), nn.GELU(), nn.Linear(mlp_dim, emb_dim))
        self.decoder = encoder_layers()
        self.decoder_norm = nn.LayerNorm(emb_dim)
        self.decoder_expand = nn.Linear(emb_dim, 16 * emb_dim)
        self.output_proj = nn.Linear(emb_dim, 49)
        self.register_buffer('min_val', torch.tensor(float(min_val)))
        self.register_buffer('max_val', torch.tensor(float(max_val)))

    @staticmethod
    def tokenize(images):
        if images.ndim != 3 or tuple(images.shape[1:]) != (28, 28):
            raise ValueError('Expected images shaped (batch, 28, 28).')
        return images.reshape(-1, 4, 7, 4, 7).permute(0, 1, 3, 2, 4).reshape(-1, 16, 49)

    @staticmethod
    def restore(tokens):
        return tokens.reshape(-1, 4, 4, 7, 7).permute(0, 1, 3, 2, 4).reshape(-1, 28, 28)

    def encode(self, images):
        tokens = self.input_proj(self.tokenize(images)) + self.encoder_position_embedding
        for layer in self.encoder:
            tokens = layer(tokens)
        tokens = self.encoder_norm(tokens)
        scores = torch.matmul(tokens, self.pool_query) * (self.emb_dim ** -0.5)
        weights = torch.softmax(scores, dim=1)
        pooled = (weights * tokens).sum(dim=1)
        return self.encoder_post(pooled)

    def decode(self, latent):
        if latent.ndim != 2 or latent.shape[1] != self.emb_dim:
            raise ValueError('Expected one emb_dim-dimensional latent per image.')
        tokens = self.decoder_expand(latent).reshape(-1, 16, self.emb_dim)
        tokens = tokens + self.decoder_position_embedding
        for layer in self.decoder:
            tokens = layer(tokens)
        pixels = self.restore(self.output_proj(self.decoder_norm(tokens)))
        if self.scale_out:
            pixels = torch.sigmoid(pixels) * (self.max_val - self.min_val) + self.min_val
        return pixels

    def forward(self, images):
        latent = self.encode(images)
        return self.decode(latent), latent
