# 04 - The Transformer

**Official syllabus week covered:** Week 6 (self- and multi-head attention; positional encoding and layer normalisation; implementation of Transformers using PyTorch). See `../docs/course-coverage-matrix.md`.

## 1. Scaled dot-product attention
    Attention(Q,K,V) = softmax(Q K^T / sqrt(d_k)) V
Each token makes a query (what it looks for), a key (what it offers) and a value (what it passes on). [S16]

Why divide by sqrt(d_k)? If query/key components are independent with zero mean and unit variance, a dot product has variance d_k, so scores grow with d_k and push softmax into near-one-hot, tiny-gradient regions. Dividing by sqrt(d_k) restores unit variance. With d_k = 64 you divide by 8. [S16]

## 2. Multi-head attention
Run h attention heads in parallel, each with its own learned projections, concatenate, then apply an output projection W_O. With d_head = d_model / h the concatenation returns to width d_model.

Toy numbers: d_model = 960, h = 12 -> d_head = **80**; 12 x 80 = 960. If the Q, K, V and output projections are each 960 x 960, they hold 4 x 960² = **3,686,400** weights (biases ignored).

## 3. Position information
Self-attention without positions is permutation-**equivariant** (permuting the input permutes the output), so by itself it cannot tell word order; positions must be injected.

Sinusoidal encoding (original Transformer): for position p and 0-based dimension pair index i,
    PE(p, 2i)   = sin(p / 10000^(2i/d_model))
    PE(p, 2i+1) = cos(p / 10000^(2i/d_model))
Dimensions 2i and 2i+1 **share one frequency**. [S16]

Toy numbers: d_model = 128, p = 7, dimensions 10 and 11 -> i = 5, exponent 2i/d = 10/128 = 0.0781, angle = 7 / 10000^0.0781 ≈ 3.409 rad.
- PE(7,10) = sin(3.409) ≈ **-0.264**
- PE(7,11) = cos(3.409) ≈ **-0.965**
Implementations differ in layout (interleaved vs. sin-block then cos-block) and in 0- vs 1-based indexing; always state your convention. 

Rotary embeddings (RoPE) instead **rotate** query and key vectors by a position-dependent angle so their dot product depends on the relative offset; sinusoidal encodings are **added** to embeddings. [S18]

## 4. Masking, residuals, normalisation
- **Causal mask**: future positions get score -infinity before softmax, so their weights are exactly 0. Toy row: a token seeing two positions with scores [1, 2] and a masked third gets weights [0.269, 0.731, 0]. [S16]
- **Residual connections** give gradients a direct path through deep stacks.
- **LayerNorm** normalises across the feature dimension of each token, so it does not depend on batch size or other sequences in the batch (useful for variable length and small batches), unlike batch normalisation. [S17]
- Pre-LN (norm before each sub-layer) tends to train more stably than post-LN, which is why GPT-2 style models use it. [S17] [S22]

## 5. Self- vs cross-attention
Self-attention: Q, K, V all come from the same sequence. Cross-attention (encoder-decoder models): Q from the decoder, K and V from the encoder output. [S16]

## 6. Implementing a Transformer in PyTorch (Week 6) - concepts and a minimal sketch
Key implementation ideas (shapes use B = batch, T = sequence length, d = d_model, h = heads, dk = d/h):
1. **Embeddings + positions**: `nn.Embedding(vocab, d)` gives (B,T,d); add a position encoding of shape (T,d) (sinusoidal buffer, or a learned `nn.Embedding(max_len, d)`).
2. **Projections**: one linear layer can produce Q, K, V together (shape (B,T,3d)); split and reshape to (B,h,T,dk).
3. **Scores**: `q @ k.transpose(-2,-1) / sqrt(dk)` -> (B,h,T,T); apply the **causal mask** with `masked_fill(mask, -inf)` *before* softmax; for padded batches also mask padding positions.
4. **Merge heads**: weights @ v -> (B,h,T,dk), transpose and reshape to (B,T,d), then the output projection.
5. **Block**: residual connection around attention and around a position-wise feed-forward network, with `nn.LayerNorm` (pre-LN shown below).
6. **Output head**: a linear layer d -> vocab size gives logits for next-token prediction; the loss is cross-entropy on logits shifted by one position. [S16] [S93]

```python
import math, torch, torch.nn as nn

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.dk = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x, causal=True):                 # x: (B, T, d_model)
        B, T, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)         # each (B, T, d_model)
        split = lambda z: z.reshape(B, T, self.h, self.dk).transpose(1, 2)
        q, k, v = split(q), split(k), split(v)         # (B, h, T, dk)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dk)   # (B, h, T, T)
        if causal:
            mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
        w = scores.softmax(dim=-1)
        y = (w @ v).transpose(1, 2).reshape(B, T, -1)  # (B, T, d_model)
        return self.out(y)

class Block(nn.Module):                                # pre-LN Transformer block
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.ff(self.ln2(x))

def sinusoidal_pe(T, d_model):
    pos = torch.arange(T).unsqueeze(1)                 # (T, 1)
    i = torch.arange(0, d_model, 2)                    # even dimension indices
    ang = pos / (10000 ** (i / d_model))               # (T, d_model/2)
    pe = torch.zeros(T, d_model)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(ang), torch.cos(ang)
    return pe
```
**Verification status:** the PyTorch code was *not executed* (PyTorch was unavailable in the authoring environment). Its logic (head split/merge shapes, causal masking, and the positional-encoding formula, which reproduces the worked values in section 3) was checked with an equivalent NumPy implementation against a naive per-head loop. Run it yourself before relying on it. This is a teaching sketch (no dropout, no padding mask, no weight tying).

## Commonly confused
- Multi-head attention keeps total width; it does not multiply the output size by h.
- Added sinusoidal encodings vs. rotated Q/K (RoPE).
- LayerNorm (per token, features) vs. BatchNorm (across the batch).

## Self-check
0. For B=2, T=5, d=8, h=2, what are the shapes of `scores` and of the tensor after merging heads? *Answer: (2,2,5,5) and (2,5,8).*
1. d_model=512, h=8: d_head? Parameters in Q,K,V,O projections? *Answer: 64; 4 x 512² = 1,048,576.*
2. Why is the mask applied before softmax and not after? *Answer: setting scores to -infinity yields weights exactly 0 while the remaining weights still sum to 1.*
