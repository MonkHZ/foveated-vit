"""NumPy reference of single-head foveated attention (no RoPE), used to check
the PyTorch module and the geometry against plain full attention."""
import numpy as np

from .geometry import FoveaGeometry


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def full_attention(q, k, v):
    d = q.shape[-1]
    return softmax(q @ k.T / np.sqrt(d)) @ v


def foveated_attention(q, k, v, geo: FoveaGeometry, size_bias: bool = True):
    """q, k, v: (N, d) patch tokens. Keys/values are pooled into the pyramid,
    each query sees only its selected cells. With size_bias a cell of n tokens
    gets +log(n) on its logit, so it carries the attention mass n identical
    tokens would."""
    d = q.shape[-1]
    kp, vp = geo.pool @ k, geo.pool @ v
    logits = q @ kp.T / np.sqrt(d)
    if size_bias:
        logits = logits + np.log(geo.counts)[None]
    logits = np.where(geo.mask, logits, -np.inf)
    return softmax(logits) @ vp


def local_attention(q, k, v, geo: FoveaGeometry):
    """Local-only control: each query attends to its full-resolution fovea
    (the level-0 cells it would select) and to nothing else."""
    d = q.shape[-1]
    fovea = geo.mask[:, geo.key_level == 0]          # level-0 cells are the tokens, row-major
    logits = np.where(fovea, q @ k.T / np.sqrt(d), -np.inf)
    return softmax(logits) @ v
