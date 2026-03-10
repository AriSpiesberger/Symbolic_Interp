import torch
import torch.nn as nn


class ToyMathTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=2, max_seq_len=20):
        super().__init__()
        self.d_model = d_model

        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.final_norm = nn.LayerNorm(d_model)

        self.unembed = nn.Linear(d_model, vocab_size)

        # Cache causal mask and position indices (registered as buffers so they move with .to())
        causal_mask = torch.triu(torch.ones(max_seq_len, max_seq_len), diagonal=1).bool()
        # True = masked (blocked), used with nn.TransformerEncoder
        self.register_buffer('causal_mask', causal_mask)
        positions = torch.arange(max_seq_len)
        self.register_buffer('positions', positions)

    def forward(self, x, pad_id=0):
        seq_len = x.size(1)

        emb = self.token_embedding(x) + self.pos_embedding(self.positions[:seq_len].unsqueeze(0))

        causal_mask = self.causal_mask[:seq_len, :seq_len]
        padding_mask = (x == pad_id)

        hidden_states = self.transformer(emb, mask=causal_mask, is_causal=True, src_key_padding_mask=padding_mask)
        hidden_states = self.final_norm(hidden_states)

        logits = self.unembed(hidden_states)
        return logits

    @torch.no_grad()
    def forward_with_cache(self, x, pad_id=0):
        """Run the real forward pass with hooks to capture activations.

        Returns:
            logits: (batch, seq, vocab)
            cache: dict with keys:
                'embeddings':        (batch, seq, d_model) — token + pos embeddings
                'resid_pre_L{i}':    (batch, seq, d_model) — input to layer i
                'resid_post_L{i}':   (batch, seq, d_model) — output of layer i
                'resid_final':       (batch, seq, d_model) — after final layernorm
        """
        cache = {}
        hooks = []

        # Capture embeddings
        seq_len = x.size(1)
        positions = torch.arange(0, seq_len, device=x.device).unsqueeze(0).expand_as(x)
        cache['embeddings'] = self.token_embedding(x) + self.pos_embedding(positions)

        # Hook each transformer layer to capture pre/post residuals
        for i, layer in enumerate(self.transformer.layers):
            def _make_hook(idx):
                def hook(module, inp, out):
                    cache[f'resid_pre_L{idx}'] = inp[0]
                    cache[f'resid_post_L{idx}'] = out
                return hook
            hooks.append(layer.register_forward_hook(_make_hook(i)))

        # Hook final_norm to capture post-norm residual
        def _final_norm_hook(module, inp, out):
            cache['resid_final'] = out
        hooks.append(self.final_norm.register_forward_hook(_final_norm_hook))

        # Run the real forward pass
        logits = self.forward(x, pad_id=pad_id)

        # Clean up hooks
        for h in hooks:
            h.remove()

        return logits, cache
