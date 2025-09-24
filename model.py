import math
import torch
import torch.nn as nn

PAD_VALUE = -1e9


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)  # (max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        seq_len = x.size(1)
        return x + self.pe[:seq_len].unsqueeze(0)


class SortNNTransformer(nn.Module):
    """
    Transformer-based scorer that outputs one score per input element.
    The model does NOT generate values — training/inference must reorder the original inputs
    according to scores (using torch.gather or advanced indexing).
    """

    def __init__(
        self,
        emb_dim: int = 64,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        use_pos: bool = True,
    ):
        super().__init__()
        self.emb_dim = emb_dim
        self.input_proj = nn.Linear(1, emb_dim)
        self.use_pos = use_pos
        if use_pos:
            self.pos_enc = PositionalEncoding(emb_dim, max_len=2048)

        # IMPORTANT: use batch_first=True to align shapes with (batch, seq_len, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=emb_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_head = nn.Linear(emb_dim, 1)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor = None) -> torch.Tensor:
        """
        x: (batch, seq_len) floats (use PAD_VALUE in padded positions)
        pad_mask: (batch, seq_len) boolean True where padded (same shape expected)
        returns: scores (batch, seq_len)
        """
        emb = self.input_proj(x.unsqueeze(-1)) * math.sqrt(
            self.emb_dim
        )  # (batch, seq_len, d)
        if self.use_pos:
            emb = self.pos_enc(emb)
        out = self.transformer(emb, src_key_padding_mask=pad_mask)  # batch_first=True
        scores = self.output_head(out).squeeze(-1)  # (batch, seq_len)
        return scores


__all__ = ["SortNNTransformer", "PAD_VALUE"]
