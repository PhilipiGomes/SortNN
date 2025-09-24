"""
Sort utility that matches the new model API (SortNNTransformer).
- Imports SortNNTransformer and PAD_VALUE from model.py
- Does NOT require a global MAX_LIST_LEN: it accepts lists of any length and runs
  sort without padding when possible.
- Uses the same tie-breaker (tiny index bias) to preserve stability on equal values.

Usage: python sort.py
"""

import torch
from model import SortNNTransformer, PAD_VALUE

DEFAULT_MODEL_PATH = "best_model.pt"


def sort_with_model(input_list, model_path=DEFAULT_MODEL_PATH, device=None):
    """Sort a Python list of numbers using the trained SortNNTransformer.

    The model only produces scores; the function reorders the original input
    values with torch.gather so the network never invents numbers.

    Returns a list with the sorted values (ints when inputs were ints).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Construct model with the same hyperparameters used in training
    model = SortNNTransformer(emb_dim=64, nhead=4, num_layers=3, dim_feedforward=256).to(device)

    # Load weights
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    if len(input_list) == 0:
        return []

    # Prepare input tensor (batch size 1, seq_len = len(input_list))
    inputs = torch.tensor([input_list], dtype=torch.float32, device=device)

    with torch.no_grad():
        # No padding needed for single example, so pad_mask is None
        scores = model(inputs, pad_mask=None)  # (1, seq_len)

        # Tie-breaker for stability: tiny bias proportional to original index
        seq_len = inputs.size(1)
        index_bias = (torch.arange(seq_len, device=device, dtype=scores.dtype).unsqueeze(0) * 1e-6)
        scores = scores + index_bias

        # Get permutation by sorting scores ascending and gather original input values
        idx_sorted = torch.argsort(scores, dim=1)
        pred_sorted = torch.gather(inputs.unsqueeze(-1), 1, idx_sorted.unsqueeze(-1)).squeeze(-1)

    result = pred_sorted[0].cpu().tolist()

    # Convert floats that are integer-valued back to ints for nicer output
    def maybe_int(x):
        try:
            fx = float(x)
        except Exception:
            return x
        return int(fx) if fx.is_integer() else fx

    return [maybe_int(x) for x in result]


if __name__ == "__main__":
    import os
    print("Testing sort_with_model(), with random lists")
    user_input = input("Enter the number of elements in the random list (or press Enter to set to 20): ")
    import random
    input_list = [random.randint(0, 99) for _ in range(int(user_input) if user_input.strip().isdigit() else 20)]
    sorted_list = sort_with_model(input_list)
    flag = sorted_list == sorted(input_list)
    os.system('cls')
    print("Random list:","\t", input_list)
    print("Sorted list:","\t", sorted_list)
    print("Expected:","\t", sorted(input_list))
    print("Sorted correctly!" if flag else "Not sorted!")