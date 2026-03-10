import torch
import torch.nn as nn
import numpy as np
import math

# --- Configuration ---
MIN_VAL = -10.0
MAX_VAL = 10.0
PRECISION = 1  # 1 decimal place (e.g., 3.1)
NUM_BINS = int((MAX_VAL - MIN_VAL) * (10**PRECISION)) + 1

# Define our operator vocabulary
operators = ['<PAD>', '+', '-', '*', 'sin', 'cos', '=']
OP_TO_ID = {op: i for i, op in enumerate(operators)}
ID_TO_OP = {i: op for op, i in OP_TO_ID.items()}

VOCAB_SIZE = len(operators) + NUM_BINS

def float_to_token(value):
    """Quantizes a float to the nearest bin and returns its token ID."""
    # Clip value to be within our min/max range
    value = max(MIN_VAL, min(MAX_VAL, value))
    # Shift to a 0-based index and add the operator offset
    bin_idx = int(round((value - MIN_VAL) * (10**PRECISION)))
    return bin_idx + len(operators)

def token_to_float(token_id):
    """Converts a token ID back to a quantized float."""
    if token_id < len(operators):
        return ID_TO_OP[token_id]
    bin_idx = token_id - len(operators)
    return round(MIN_VAL + (bin_idx / (10**PRECISION)), PRECISION)
