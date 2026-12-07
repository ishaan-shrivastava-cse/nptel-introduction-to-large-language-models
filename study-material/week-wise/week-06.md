# Week 6: Transformers, Self-Attention, Multi-Head Attention, Positional Encoding, Layer Normalization and PyTorch Implementation

**Official syllabus topics:** Introduction to Transformers (self and multi-head attention; positional encoding and layer normalisation); implementation of Transformers using PyTorch.

**Read:** [04](../../notes/04-transformer.md)

**Practice:** [Week 6 questions](../practice/practice-questions-weeks-01-12.md#week-6)

## Checklist - can you...
- [ ] Scaled dot-product attention and why divide by sqrt(d_k)
- [ ] Multi-head shapes and parameter counts
- [ ] Sinusoidal positions vs RoPE; permutation equivariance
- [ ] Causal mask; residual connections; LayerNorm; pre-LN vs post-LN
- [ ] Shape bookkeeping when implementing in PyTorch

## Known limits of this repository for this week
PyTorch code is a teaching sketch (no dropout, no padding mask) and was not executed; encoder-decoder cross-attention implementation is not coded.

_Status: topic-level coverage checked against the public syllabus topic list; depth relative to the lectures has not been verified._
