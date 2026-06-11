# JEPA-KV Next-Token Prediction Loss

## Overview

JEPA-inspired auxiliary loss for AR transformers. Each token predicts the **next** token's KV state (not the average of all future tokens).

## Core Concept

```
pred_k[i] = aux_k_proj(h[i])  →  target = stop_grad(k[i+1])
pred_v[i] = aux_v_proj(h[i])  →  target = stop_grad(v[i+1])
loss = MSE(pred, target)
```

**Stop-grad on targets** - gradients only flow through `aux_k_proj`/`aux_v_proj`, not the model's actual projections.

## Usage

```python
from torchtune.modules.loss import JEPAKVPredictionLoss

jepa_loss = JEPAKVPredictionLoss(
    embed_dim=4096,
    num_kv_heads=8,
    head_dim=128,
    k_proj=model.layers[0].attn.k_proj,  # Reference (for targets)
    v_proj=model.layers[0].attn.v_proj,
    loss_weight=0.1,
)

# Forward pass
logits, hidden = model(tokens, return_hidden=True)
loss = ce_loss + jepa_loss(hidden, seq_lens=batch.get('seq_lens'))
```

## Training Results (TinyShakespeare)

| Method | CE Loss | Delta |
|--------|---------|-------|
| Baseline | 7.5943 | - |
| Next-token JEPA | 7.5930 | -0.0013 |

## Files

- `torchtune/modules/loss/jepa_kv_loss.py` - JEPAKVPredictionLoss class
- `torchtune/modules/loss/__init__.py` - Export added
