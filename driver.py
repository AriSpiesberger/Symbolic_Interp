import json
import os
from datetime import datetime

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from tokenizer import VOCAB_SIZE, OP_TO_ID, token_to_float, float_to_token, operators
from model import ToyMathTransformer
from generator import generate_batch, MAX_SEQ_LEN

# --- Hyperparameters ---
CONFIG = {
    "batch_size": 256,
    "num_steps": 50000000,
    "lr": 1e-5,
    "weight_decay": 0.01,
    "d_model": 64,
    "n_heads": 2,
    "n_layers": 4,
    "log_interval": 100,
    "checkpoint_interval": 50000,
    "eval_interval": 10000,
    "test_size": 500,
    "grad_accum_steps": 2,
}


def create_run_dir():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join("runs", timestamp)
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def compute_accuracy(logits, targets):
    preds = logits.argmax(dim=-1)
    return (preds == targets).float().mean().item()


def generate_test_set(n, device):
    """Pre-generate a fixed test set of n expressions."""
    print(f"Generating {n} test expressions...")
    seqs = generate_batch(n, device=device)
    print("  Test set ready.")
    return seqs


@torch.no_grad()
def evaluate(model, data, pad_id, loss_fn, batch_size=256, use_amp=False):
    """Evaluate model on a fixed dataset. Returns loss, accuracy, MAE."""
    model.eval()
    device = next(model.parameters()).device
    total_loss = 0.0
    total_acc = 0.0
    total_mae = 0.0
    n_batches = 0
    n_ops = len(OP_TO_ID)

    for i in range(0, len(data), batch_size):
        batch = data[i:i + batch_size]
        inputs = batch[:, :-1]
        targets = batch[:, 1:]

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(inputs, pad_id=pad_id)
        loss = loss_fn(logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1))

        # Final-token accuracy and MAE
        final_logits = logits[:, -1, :]
        target_Z = targets[:, -1]
        acc = compute_accuracy(final_logits, target_Z)

        pred_tokens = final_logits.argmax(dim=-1).cpu().numpy()
        true_tokens = target_Z.cpu().numpy()
        pred_vals = np.array([token_to_float(t) if t >= n_ops else float('nan') for t in pred_tokens])
        true_vals = np.array([token_to_float(t) if t >= n_ops else float('nan') for t in true_tokens])
        mae = np.nanmean(np.abs(pred_vals - true_vals))

        total_loss += loss.item()
        total_acc += acc
        total_mae += mae
        n_batches += 1

    model.train()
    return total_loss / n_batches, total_acc / n_batches, total_mae / n_batches


def plot_embedding_pca(model, run_dir, step=None):
    """Plot the first 2 PCA components of the token embedding space."""
    with torch.no_grad():
        embeddings = model.token_embedding.weight.cpu().numpy()

    pca = PCA(n_components=2)
    coords = pca.fit_transform(embeddings)

    n_ops = len(operators)

    # Split into operator tokens and numeric tokens
    op_coords = coords[:n_ops]
    num_coords = coords[n_ops:]

    # Get the float value for each numeric token for coloring
    num_values = np.array([token_to_float(i + n_ops) for i in range(len(num_coords))])

    fig, ax = plt.subplots(figsize=(12, 8))

    # Plot numeric tokens as a scatter colored by value
    sc = ax.scatter(
        num_coords[:, 0], num_coords[:, 1],
        c=num_values, cmap='coolwarm', s=8, alpha=0.7, zorder=2,
    )
    cbar = fig.colorbar(sc, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label('Numeric value', fontsize=11)

    # Plot operator tokens with distinct markers
    op_markers = {'<PAD>': 'X', '+': '^', '-': 'v', '*': 's', 'sin': 'D', 'cos': 'o', '=': 'P'}
    for i, op in enumerate(operators):
        marker = op_markers.get(op, 'o')
        ax.scatter(
            op_coords[i, 0], op_coords[i, 1],
            marker=marker, s=120, c='black',
            edgecolors='white', linewidths=1.2, zorder=3,
        )
        ax.annotate(
            op, (op_coords[i, 0], op_coords[i, 1]),
            textcoords="offset points", xytext=(8, 8),
            fontsize=11, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='wheat', alpha=0.8),
        )

    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} var)', fontsize=12)
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} var)', fontsize=12)
    title = 'Token Embedding Space (PCA)'
    if step is not None:
        title += f' — Step {step:,}'
    ax.set_title(title, fontsize=14)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    suffix = f"_{step}" if step is not None else ""
    plot_path = os.path.join(run_dir, f"embedding_pca{suffix}.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"  -> Saved embedding PCA plot: {plot_path}")


@torch.no_grad()
def collect_activations(model, data, pad_id, device, batch_size=64):
    """Run data through the model and collect activation caches for mech interp.

    Args:
        model: ToyMathTransformer
        data: (N, seq_len) tensor of token sequences
        pad_id: padding token id
        device: torch device
        batch_size: inference batch size

    Returns:
        logits: (N, seq_len-1, vocab) all logits
        cache: dict of (N, ...) tensors — all activation cache entries concatenated
    """
    model.eval()
    all_logits = []
    all_caches = {}

    for i in range(0, len(data), batch_size):
        batch = data[i:i + batch_size].to(device)
        inputs = batch[:, :-1]

        logits, cache = model.forward_with_cache(inputs, pad_id=pad_id)
        all_logits.append(logits.cpu())

        for key, val in cache.items():
            if key not in all_caches:
                all_caches[key] = []
            all_caches[key].append(val.cpu())

    all_logits = torch.cat(all_logits, dim=0)
    all_caches = {k: torch.cat(v, dim=0) for k, v in all_caches.items()}

    model.train()
    return all_logits, all_caches


@torch.no_grad()
def plot_function_eval(model, pad_id, run_dir, device, step=None, use_amp=False):
    """Evaluate the model on f(x) = 1.5*sin(1.0*x) + 0.8*cos(1.0*x) across x in [-3.1, 3.1] and plot.

    Also plots the residual stream projected to logits at each layer to show
    how the prediction develops through the network.
    """
    model.eval()

    A1, B1 = 1.5, 1.0  # first term: 1.5 * sin(1.0 * x)
    A2, B2 = 0.8, 1.0  # second term: 0.8 * cos(1.0 * x)
    x_values = np.arange(-3.1, 3.1 + 0.1, 0.1)
    x_values = np.round(x_values, 1)  # match tokenizer precision

    true_vals = A1 * np.sin(B1 * x_values) + A2 * np.cos(B2 * x_values)
    n_ops = len(OP_TO_ID)
    n_layers = len(model.transformer.layers)

    # resid_stream_preds[key] = list of predicted floats per x
    # keys: 'embed', 'layer_0', ..., 'layer_{n-1}', 'final'
    resid_keys = ['embed'] + [f'layer_{i}' for i in range(n_layers)] + ['final']
    resid_stream_preds = {k: [] for k in resid_keys}

    for x in x_values:
        # Build token sequence: + * A1 sin * B1 x * A2 cos * B2 x =
        seq = [
            OP_TO_ID['+'],
            OP_TO_ID['*'], float_to_token(A1), OP_TO_ID['sin'], OP_TO_ID['*'], float_to_token(B1), float_to_token(float(x)),
            OP_TO_ID['*'], float_to_token(A2), OP_TO_ID['cos'], OP_TO_ID['*'], float_to_token(B2), float_to_token(float(x)),
            OP_TO_ID['='],
        ]
        # Left-pad to MAX_SEQ_LEN - 1 (input length, since we strip the last token normally)
        pad_len = (MAX_SEQ_LEN - 1) - len(seq)
        seq = [OP_TO_ID['<PAD>']] * pad_len + seq

        inp = torch.tensor([seq], dtype=torch.long, device=device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            _, cache = model.forward_with_cache(inp, pad_id=pad_id)

        # Project each residual stream state through final_norm + unembed
        # Use highest-scoring numeric token (skip operator tokens) so we always get a value
        # Run inside autocast to match forward pass precision
        def _pred_from_resid(resid, already_normed=False):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                if not already_normed:
                    resid = model.final_norm(resid)
                logit = model.unembed(resid)
            logit_last = logit[0, -1, :].float()
            logit_last[:n_ops] = float('-inf')
            tok = logit_last.argmax(dim=-1).item()
            return token_to_float(tok)

        resid_stream_preds['embed'].append(_pred_from_resid(cache['embeddings']))
        for i in range(n_layers):
            resid_stream_preds[f'layer_{i}'].append(_pred_from_resid(cache[f'resid_post_L{i}']))
        # resid_final is already after final_norm — don't apply it again
        resid_stream_preds['final'].append(_pred_from_resid(cache['resid_final'], already_normed=True))

    # Convert to arrays
    resid_stream_arrs = {k: np.array(v, dtype=float) for k, v in resid_stream_preds.items()}

    # Print per-layer predictions for a handful of x values
    sample_indices = np.linspace(0, len(x_values) - 1, 8, dtype=int)
    print("  [Layer outputs] x -> embed | " + " | ".join(f"L{i}" for i in range(n_layers)) + " | final | true")
    for si in sample_indices:
        parts = [f"  x={x_values[si]:+.1f} ->"]
        parts.append(f" {resid_stream_arrs['embed'][si]:+6.2f}")
        for li in range(n_layers):
            parts.append(f" {resid_stream_arrs[f'layer_{li}'][si]:+6.2f}")
        parts.append(f" {resid_stream_arrs['final'][si]:+6.2f}")
        parts.append(f" {true_vals[si]:+6.2f}")
        print(" |".join(parts))

    # Side-by-side subplots: one per layer + final prediction
    n_panels = n_layers + 1  # layers + final
    cols = min(n_panels, 3)
    rows = (n_panels + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows), squeeze=False)

    cmap = plt.get_cmap('tab10')
    y_min = min(np.nanmin(true_vals), min(np.nanmin(resid_stream_arrs[f'layer_{i}']) for i in range(n_layers)),
                np.nanmin(resid_stream_arrs['final'])) - 0.3
    y_max = max(np.nanmax(true_vals), max(np.nanmax(resid_stream_arrs[f'layer_{i}']) for i in range(n_layers)),
                np.nanmax(resid_stream_arrs['final'])) + 0.3

    for panel_idx in range(n_panels):
        r, c = divmod(panel_idx, cols)
        ax = axes[r][c]
        ax.plot(x_values, true_vals, 'k-', linewidth=2, label='True')

        if panel_idx < n_layers:
            key = f'layer_{panel_idx}'
            ax.plot(x_values, resid_stream_arrs[key], '-',
                    color=cmap(panel_idx + 1), linewidth=1.8, label=f'After layer {panel_idx}')
            ax.set_title(f'After Layer {panel_idx}', fontsize=12)
        else:
            ax.plot(x_values, resid_stream_arrs['final'], '-',
                    color='red', linewidth=1.8, label='Final prediction')
            ax.set_title('Final Prediction', fontsize=12)

        ax.set_ylim(y_min, y_max)
        ax.set_xlabel('x', fontsize=10)
        ax.set_ylabel('f(x)', fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    # Hide unused subplots
    for panel_idx in range(n_panels, rows * cols):
        r, c = divmod(panel_idx, cols)
        axes[r][c].set_visible(False)

    suptitle = 'Residual Stream: 1.5·sin(1.0·x) + 0.8·cos(1.0·x)'
    if step is not None:
        suptitle += f' — Step {step:,}'
    fig.suptitle(suptitle, fontsize=14, y=1.01)
    fig.tight_layout()

    suffix = f"_{step}" if step is not None else ""
    plot_path = os.path.join(run_dir, f"function_eval{suffix}.png")
    fig.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  -> Saved function eval plot: {plot_path}")

    # Simple forward-pass prediction plot using model.forward() directly
    fwd_preds_clean = []
    for x in x_values:
        seq = [
            OP_TO_ID['+'],
            OP_TO_ID['*'], float_to_token(A1), OP_TO_ID['sin'], OP_TO_ID['*'], float_to_token(B1), float_to_token(float(x)),
            OP_TO_ID['*'], float_to_token(A2), OP_TO_ID['cos'], OP_TO_ID['*'], float_to_token(B2), float_to_token(float(x)),
            OP_TO_ID['='],
        ]
        pad_len = (MAX_SEQ_LEN - 1) - len(seq)
        seq = [OP_TO_ID['<PAD>']] * pad_len + seq
        inp = torch.tensor([seq], dtype=torch.long, device=device)
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(inp, pad_id=pad_id)
        tok = logits[0, -1, :].argmax(dim=-1).item()
        fwd_preds_clean.append(token_to_float(tok) if tok >= n_ops else float('nan'))

    fwd_arr = np.array(fwd_preds_clean, dtype=float)
    fig2, ax2 = plt.subplots(figsize=(12, 6))
    ax2.plot(x_values, true_vals, 'k-', label='True', linewidth=2.5, zorder=10)
    ax2.plot(x_values, fwd_arr, 'r-', linewidth=2, alpha=0.8,
             label='Model prediction', zorder=5)
    ax2.set_xlabel('x', fontsize=12)
    ax2.set_ylabel('f(x)', fontsize=12)
    title2 = 'Forward Pass: 1.5·sin(1.0·x) + 0.8·cos(1.0·x)'
    if step is not None:
        title2 += f' — Step {step:,}'
    ax2.set_title(title2, fontsize=14)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    fwd_plot_path = os.path.join(run_dir, f"function_forward{suffix}.png")
    fig2.savefig(fwd_plot_path, dpi=150)
    plt.close(fig2)
    print(f"  -> Saved forward pass plot: {fwd_plot_path}")

    model.train()


def main():
    run_dir = create_run_dir()

    # Save config
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(CONFIG, f, indent=2)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    model = ToyMathTransformer(
        vocab_size=VOCAB_SIZE,
        d_model=CONFIG["d_model"],
        n_heads=CONFIG["n_heads"],
        n_layers=CONFIG["n_layers"],
        max_seq_len=MAX_SEQ_LEN,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    optimizer_steps = CONFIG["num_steps"] // CONFIG["grad_accum_steps"]
    warmup_steps = 500
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1e-2, total_iters=warmup_steps)
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=optimizer_steps - warmup_steps, eta_min=1e-6)
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_steps])
    use_amp = (device == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)  # type: ignore[attr-defined]

    pad_id = OP_TO_ID['<PAD>']
    loss_fn = nn.CrossEntropyLoss(ignore_index=pad_id)
    log_path = os.path.join(run_dir, "metrics.jsonl")
    eval_log_path = os.path.join(run_dir, "eval_metrics.jsonl")

    # Pre-generate fixed test set
    test_data = generate_test_set(CONFIG["test_size"], device)

    best_test_loss = float('inf')

    print(f"Vocab size: {VOCAB_SIZE} | Max seq len: {MAX_SEQ_LEN}")
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Run dir: {run_dir}\n")

    accum_steps = CONFIG["grad_accum_steps"]

    for step in range(1, CONFIG["num_steps"] + 1):
        seqs = generate_batch(CONFIG["batch_size"], device=device)

        inputs = seqs[:, :-1]
        targets = seqs[:, 1:]

        with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
            logits = model(inputs, pad_id=pad_id)
            loss = loss_fn(logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1))

        scaler.scale(loss / accum_steps).backward()

        if step % accum_steps == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

        if step % CONFIG["log_interval"] == 0 or step == 1:
            # Accuracy on the final token (predicting Z after '=')
            final_logits = logits[:, -1, :]
            target_Z = targets[:, -1]
            acc = compute_accuracy(final_logits, target_Z)

            # Predicted vs actual Z values (as floats)
            pred_tokens = final_logits.argmax(dim=-1).cpu().numpy()
            true_tokens = target_Z.cpu().numpy()
            n_ops = len(OP_TO_ID)
            pred_vals = np.array([token_to_float(t) if t >= n_ops else float('nan') for t in pred_tokens])
            true_vals = np.array([token_to_float(t) if t >= n_ops else float('nan') for t in true_tokens])
            mean_abs_err = np.nanmean(np.abs(pred_vals - true_vals))

            # Show a few examples
            n_show = min(4, len(pred_vals))
            examples = " | ".join(
                f"{pred_vals[i]:+.1f} vs {true_vals[i]:+.1f}"
                for i in range(n_show)
            )

            record = {
                "step": step,
                "loss": round(loss.item(), 6),
                "accuracy": round(acc, 4),
                "mean_abs_error": round(float(mean_abs_err), 4),
            }
            with open(log_path, "a") as f:
                f.write(json.dumps(record) + "\n")

            current_lr = optimizer.param_groups[0]['lr']
            print(
                f"Step {step:>7d} | Loss: {record['loss']:.4f} | "
                f"Acc: {record['accuracy']:.4f} | "
                f"MAE: {record['mean_abs_error']:.2f} | "
                f"LR: {current_lr:.2e} | "
                f"[{examples}]"
            )

        # Evaluate on test set and save train/test metrics every eval_interval steps
        if step % CONFIG["eval_interval"] == 0:
            # Compute train loss on a fresh batch for comparison
            with torch.no_grad():
                train_batch = generate_batch(CONFIG["test_size"], device=device)
                train_loss, train_acc, train_mae = evaluate(model, train_batch, pad_id, loss_fn, use_amp=use_amp)

            test_loss, test_acc, test_mae = evaluate(model, test_data, pad_id, loss_fn, use_amp=use_amp)

            current_lr = optimizer.param_groups[0]['lr']
            eval_record = {
                "step": step,
                "train_loss": round(train_loss, 6),
                "train_accuracy": round(train_acc, 4),
                "train_mae": round(train_mae, 4),
                "test_loss": round(test_loss, 6),
                "test_accuracy": round(test_acc, 4),
                "test_mae": round(test_mae, 4),
                "lr": round(current_lr, 8),
            }
            with open(eval_log_path, "a") as f:
                f.write(json.dumps(eval_record) + "\n")

            print(
                f"\n  [EVAL step {step:,}] "
                f"Train loss: {train_loss:.4f} acc: {train_acc:.4f} mae: {train_mae:.2f} | "
                f"Test loss: {test_loss:.4f} acc: {test_acc:.4f} mae: {test_mae:.2f} | "
                f"LR: {current_lr:.2e}\n"
            )

            # Save best model
            if test_loss < best_test_loss:
                best_test_loss = test_loss
                best_path = os.path.join(run_dir, "model_best.pt")
                torch.save({
                    "step": step,
                    "test_loss": test_loss,
                    "test_accuracy": test_acc,
                    "test_mae": test_mae,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                }, best_path)
                print(f"  -> New best model (test_loss={test_loss:.4f}) saved: {best_path}")

            # Checkpoint
            ckpt_path = os.path.join(run_dir, f"checkpoint_{step}.pt")
            torch.save({
                "step": step,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
            }, ckpt_path)
            print(f"  -> Saved checkpoint: {ckpt_path}")

            # Embedding PCA plot
            plot_embedding_pca(model, run_dir, step)

            # Function evaluation plot
            plot_function_eval(model, pad_id, run_dir, torch.device(device), step, use_amp=use_amp)

    # Save final model and plot
    final_path = os.path.join(run_dir, "model_final.pt")
    torch.save(model.state_dict(), final_path)
    plot_embedding_pca(model, run_dir, step=CONFIG["num_steps"])
    plot_function_eval(model, pad_id, run_dir, torch.device(device), step=CONFIG["num_steps"], use_amp=use_amp)
    print(f"\nTraining complete. Run saved to: {run_dir}")


if __name__ == "__main__":
    main()
