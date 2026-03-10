import torch

from tokenizer import PRECISION, OP_TO_ID, MIN_VAL, MAX_VAL

SAMPLED_TERMS = 3
# Max sequence length: i terms * 6 tokens + (i-1) ops + '=' + Z
# Each term: * A func * B x
MAX_SEQ_LEN = SAMPLED_TERMS * 6 + (SAMPLED_TERMS - 1) + 1 + 1

# Pre-compute constants for vectorized generation
_N_OPS = len(OP_TO_ID)
_PAD = OP_TO_ID['<PAD>']
_PLUS = OP_TO_ID['+']
_MINUS = OP_TO_ID['-']
_MUL = OP_TO_ID['*']
_SIN = OP_TO_ID['sin']
_COS = OP_TO_ID['cos']
_EQ = OP_TO_ID['=']
_SCALE = 10 ** PRECISION


def _float_to_token_batch(values):
    """Vectorized float_to_token: (N, ...) float tensor -> (N, ...) long token tensor."""
    clamped = values.clamp(MIN_VAL, MAX_VAL)
    bin_idx = (clamped - MIN_VAL).mul(_SCALE).round().long()
    return bin_idx + _N_OPS


def generate_batch(batch_size, device='cpu'):
    """Generate a batch of equation sequences entirely with tensor ops.

    Returns: (batch_size, MAX_SEQ_LEN) long tensor
    """
    # Sample number of terms per example: 1 to SAMPLED_TERMS
    n_terms = torch.randint(1, SAMPLED_TERMS + 1, (batch_size,))

    # Sample all parameters for max terms (we'll mask unused ones)
    # Amplitudes A in [-2, 2], inner amplitudes B in [-2, 2], inputs x in [-3.1, 3.1]
    A = torch.empty(batch_size, SAMPLED_TERMS).uniform_(-2.0, 2.0)
    B = torch.empty(batch_size, SAMPLED_TERMS).uniform_(-2.0, 2.0)
    X = torch.empty(batch_size, SAMPLED_TERMS).uniform_(-3.1, 3.1)

    # Quantize to match tokenizer precision
    A = (A * _SCALE).round() / _SCALE
    B = (B * _SCALE).round() / _SCALE
    X = (X * _SCALE).round() / _SCALE

    # Sample sin/cos per term: 0=sin, 1=cos
    func_choice = torch.randint(0, 2, (batch_size, SAMPLED_TERMS))
    func_tokens = torch.where(func_choice == 0, _SIN, _COS)

    # Sample inter-term ops: 0=+, 1=-
    op_choice = torch.randint(0, 2, (batch_size, SAMPLED_TERMS - 1))
    op_tokens = torch.where(op_choice == 0, _PLUS, _MINUS)
    op_signs = torch.where(op_choice == 0, 1.0, -1.0)

    # Compute Z = sum of A[i] * func(B[i] * X[i]) with appropriate signs
    args = B * X
    sin_vals = torch.sin(args)
    cos_vals = torch.cos(args)
    term_vals = A * torch.where(func_choice == 0, sin_vals, cos_vals)

    # First term always positive, then apply ops
    Z = term_vals[:, 0].clone()
    for i in range(1, SAMPLED_TERMS):
        mask = n_terms > i  # this term exists
        Z += mask.float() * op_signs[:, i - 1] * term_vals[:, i]

    # Tokenize floats
    A_tok = _float_to_token_batch(A)
    B_tok = _float_to_token_batch(B)
    X_tok = _float_to_token_batch(X)
    Z_tok = _float_to_token_batch(Z)

    # Build sequences: all start as PAD, fill from the right
    # Max content length for k terms: (k-1) ops + k*6 tokens + '=' + Z = 7k
    # For SAMPLED_TERMS=3: max content = 21, MAX_SEQ_LEN = 22
    seqs = torch.full((batch_size, MAX_SEQ_LEN), _PAD, dtype=torch.long)

    for b in range(batch_size):
        k = int(n_terms[b].item())
        # Build content tokens for this example
        content = []
        # Inter-term ops come first in prefix notation
        for i in range(k - 1):
            content.append(int(op_tokens[b, i].item()))
        # Then each term: * A func * B x
        for i in range(k):
            content.extend([
                _MUL, int(A_tok[b, i].item()),
                int(func_tokens[b, i].item()),
                _MUL, int(B_tok[b, i].item()),
                int(X_tok[b, i].item()),
            ])
        content.append(_EQ)
        content.append(int(Z_tok[b].item()))

        # Right-align (left-pad with PAD)
        start = MAX_SEQ_LEN - len(content)
        seqs[b, start:] = torch.tensor(content, dtype=torch.long)

    return seqs.to(device)


def generate_equation_sequence():
    """Generate a single equation sequence (legacy, used for test sets)."""
    return generate_batch(1).squeeze(0)
