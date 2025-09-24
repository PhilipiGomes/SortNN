"""
Treinamento para SortNNTransformer.

Uso:
    python train.py [--paralel] [--fp16] [--epochs N] [--batch-size B] [--num-batches M]
"""
import argparse
import math
import random
from typing import Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from contextlib import nullcontext
from tqdm import tqdm
import matplotlib.pyplot as plt

from model import SortNNTransformer, PAD_VALUE

# Defaults (override via CLI)
DEFAULTS = {
    "EPOCHS": 60,
    "BATCH_SIZE": 64,
    "MIN_LIST_LEN": 2,
    "MAX_LIST_LEN_GEN": 500,
    "NUM_BATCHES": 200,
    "LEARNING_RATE": 1e-4,
}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def generate_batch_vectorized(
    batch_size: int,
    min_len: int,
    max_len: int,
    pad_value: float = PAD_VALUE,
    device: torch.device = DEVICE,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Gera batch vetorizado:
    outputs:
      inputs: (batch, seq_len) float (PAD_VALUE nas posições inválidas)
      targets_sorted: (batch, seq_len) float valores ordenados (stable), PAD_VALUE no final
      mask_float: (batch, seq_len) float (1.0 válido, 0.0 pad)
      ranks_norm: (batch, seq_len) float ranks normalizados [0,1] nas posições válidas
      lengths: (batch,) int tensor
    """
    lengths = torch.randint(min_len, max_len + 1, (batch_size,), device=device, dtype=torch.long)
    batch_max = int(lengths.max().item())

    vals = torch.randint(0, 100, (batch_size, batch_max), device=device).float()

    pos = torch.arange(batch_max, device=device).unsqueeze(0)  # (1, batch_max)
    mask_valid = pos < lengths.unsqueeze(1)  # (batch, batch_max) bool
    mask_float = mask_valid.float()

    inputs = vals.clone()
    inputs[~mask_valid] = pad_value

    index_bias = (pos.float() * 1e-6).unsqueeze(0)  # tie-break small bias
    scores_for_ranking = inputs.clone()
    scores_for_ranking[~mask_valid] = 1e9  # padded positions go to end
    scores_for_ranking = scores_for_ranking + index_bias

    sorted_indices = torch.argsort(scores_for_ranking, dim=1).long()  # (batch, batch_max)

    # robust batched indexing for sorted targets
    batch_idx = torch.arange(batch_size, device=device).unsqueeze(1).expand(-1, batch_max)  # (batch, batch_max)
    targets_sorted = inputs[batch_idx, sorted_indices]  # (batch, batch_max)

    # compute ranks: inverse permutation (position in sorted order for each original index)
    arange_pos = torch.arange(batch_max, device=device).unsqueeze(0).expand(batch_size, -1).float()
    ranks = torch.zeros_like(arange_pos)
    ranks[batch_idx, sorted_indices] = arange_pos  # ranks[b, original_index] = position_in_sorted

    lengths_minus1 = (lengths - 1).clamp(min=1).unsqueeze(1).float()
    ranks = ranks * mask_float
    ranks_norm = ranks / lengths_minus1  # normalized to [0,1]

    return inputs, targets_sorted, mask_float, ranks_norm, lengths


def train(
    epochs: int,
    batch_size: int,
    min_len: int,
    max_len_gen: int,
    num_batches: int,
    lr: float,
    use_paralel: bool = False,
    use_fp16: bool = False,
):
    model = SortNNTransformer(emb_dim=64, nhead=4, num_layers=4, dim_feedforward=256).to(DEVICE)

    if use_paralel:
        gpu_count = torch.cuda.device_count()
        if gpu_count > 1:
            model = nn.DataParallel(model)
            print(f"Using DataParallel on {gpu_count} GPUs")
        else:
            print("--paralel set but no multiple GPUs detected; continuing single-device")

    optimizer = optim.Adam(model.parameters(), lr=lr)

    use_fp16_cuda = use_fp16 and (DEVICE.type == "cuda")
    scaler = torch.amp.GradScaler() if use_fp16_cuda else None

    losses = []
    best_loss = float("inf")

    for epoch in tqdm(range(epochs), desc="Epochs"):
        epoch_loss = 0.0

        for _ in range(num_batches):
            inputs, targets_sorted, mask_float, ranks_norm, lengths = generate_batch_vectorized(
                batch_size, min_len, max_len_gen, pad_value=PAD_VALUE, device=DEVICE
            )

            # pad_mask_raw True where padded (batch, seq_len)
            pad_mask_raw = ~(mask_float.bool())

            # Since model uses batch_first=True, src_key_padding_mask expects (batch, seq_len)
            src_key_padding_mask = pad_mask_raw  # shape (batch, seq_len)

            model.train()
            optimizer.zero_grad()

            if use_fp16_cuda:
                # Mixed precision path (CUDA)
                with torch.cuda.amp.autocast():
                    scores = model(inputs, pad_mask=src_key_padding_mask)  # (batch, seq_len)
                    loss_matrix = (scores - ranks_norm) ** 2
                    masked_loss = (loss_matrix * mask_float).sum() / (mask_float.sum() + 1e-9)

                # backward / step with scaler
                scaler.scale(masked_loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                # Regular FP32 path (CPU or no fp16)
                with nullcontext():
                    scores = model(inputs, pad_mask=src_key_padding_mask)  # (batch, seq_len)
                    loss_matrix = (scores - ranks_norm) ** 2
                    masked_loss = (loss_matrix * mask_float).sum() / (mask_float.sum() + 1e-9)

                masked_loss.backward()
                optimizer.step()

            epoch_loss += float(masked_loss.detach().cpu().item())

        avg_loss = epoch_loss / num_batches
        losses.append(avg_loss)
        tqdm.write(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.6f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            state = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
            torch.save(state, "best_model.pt")

    try:
        plt.plot(losses)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training loss")
        plt.show()
        plt.savefig("TriningLoss.png")
    except Exception:
        pass

    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--paralel", action="store_true", help="Enable DataParallel if multiple GPUs present")
    parser.add_argument("--fp16", action="store_true", help="Enable mixed-precision (FP16) training on CUDA")
    parser.add_argument("--epochs", type=int, default=DEFAULTS["EPOCHS"])
    parser.add_argument("--batch-size", type=int, default=DEFAULTS["BATCH_SIZE"])
    parser.add_argument("--num-batches", type=int, default=DEFAULTS["NUM_BATCHES"])
    args = parser.parse_args()

    random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        min_len=DEFAULTS["MIN_LIST_LEN"],
        max_len_gen=DEFAULTS["MAX_LIST_LEN_GEN"],
        num_batches=args.num_batches,
        lr=DEFAULTS["LEARNING_RATE"],
        use_paralel=args.paralel,
        use_fp16=args.fp16,
    )
