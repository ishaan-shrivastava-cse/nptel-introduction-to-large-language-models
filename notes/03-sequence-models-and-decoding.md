# 03 - Sequence models, attention and decoding

**Official syllabus week covered:** Week 5 (neural language models with CNN and RNN; LSTM, GRU; sequence-to-sequence models, greedy decoding, beam search; nucleus, temperature and top-k sampling; attention in seq2seq). See `../docs/course-coverage-matrix.md`.

## 0. Neural language models: fixed-window, CNN and RNN (Week 5)
A **neural language model** estimates P(next word | context) from learned embeddings.
- **Fixed-window feed-forward LM** (Bengio-style): concatenate the embeddings of the previous k words, pass through a hidden layer, then softmax over the vocabulary. Parameters grow with k and context beyond k words is invisible. [S100]
- **CNN language model**: use a **causal** convolution (pad on the left so position t only sees positions <= t). One layer sees k tokens; stacking layers widens the **receptive field**. Toy: kernel 3, stride 1, no dilation, 4 stacked layers -> 1 + 4x2 = **9** tokens. With dilations 1, 2, 4, 8 -> 1 + 2x(1+2+4+8) = **31** tokens, so dilation reaches far with few layers. [S102] CNNs process all positions in parallel in training, unlike an RNN.
- **RNN language model**: carries a hidden state, so in principle unbounded context but with sequential computation and gradient problems (next section).
For CNN fundamentals (kernels, stride, padding, pooling) see note 01, section 5.

## 1. RNN, LSTM, GRU
An RNN reads tokens one at a time: `h_t = f(W_h h_{t-1} + W_x x_t + b)`, **sharing the same weights at every step**, so it handles any length. Training by backpropagation through time multiplies many Jacobians. Roughly, if their norms stay below 1 the gradient shrinks exponentially (vanishing); if they exceed 1 it can blow up (exploding). Long-range dependencies are hard to learn when gradients vanish. [S12]

**LSTM** adds a cell state with three gates (all sigmoid outputs in 0..1):
    f_t = forget gate, i_t = input gate, o_t = output gate
    c_t = f_t * c_(t-1) + i_t * c~_t          (c~_t = candidate content)
    h_t = o_t * tanh(c_t)                       (* = element-wise product)
The **output gate** decides how much of the cell state is exposed as the hidden state; the forget gate decides what to keep in the cell. [S10]

**GRU** merges these into two gates (update, reset) and has no separate cell state, so it has fewer parameters. [S11]

RNN language models beat fixed-window feed-forward LMs mainly because they accept arbitrary-length history and share weights across positions. [S01]

## 2. Seq2seq and attention
Encoder-decoder: the encoder reads the source, the decoder generates the target token by token. A basic version compresses the whole source into **one fixed-size vector**, a bottleneck that hurts long inputs. Attention lets the decoder build a **new context vector at every step** from all encoder states. Input and output lengths may differ. [S13] [S14]

Dot-product attention:
    e_i = s . h_i      alpha = softmax(e)      c = sum_i alpha_i h_i

### Worked example (toy)
Encoder states h1=[2,0], h2=[0,3], h3=[1,1]; decoder state s=[1,2].
- Scores: e1 = 2, e2 = 6, e3 = 1+2 = 3
- exp: 7.389, 403.43, 20.086 (sum 430.9)
- Weights alpha = [**0.017, 0.936, 0.047**] (sum = 1)
- Context c = 0.017*[2,0] + 0.936*[0,3] + 0.047*[1,1] ≈ **[0.081, 2.855]**
The context is dominated by h2 because its score is largest.

## 3. Decoding strategies
| Method | Idea |
|---|---|
| Greedy | take the argmax token at each step (same as beam size 1) |
| Beam search | keep the k highest-scoring partial sequences |
| Temperature | sample from softmax(z / T): T<1 sharper, T>1 flatter |
| Top-k | sample only from the k most probable tokens |
| Top-p (nucleus) | sample from the smallest set whose cumulative probability >= p [S15] |

Beam search vs greedy (toy): step 1 probabilities P(a) = 0.5, P(b) = 0.4, P(c) = 0.1. Step 2: after a, P(x|a) = 0.4, P(y|a) = 0.3, P(z|a) = 0.3; after b, P(x|b) = 0.9, P(y|b) = 0.05, P(z|b) = 0.05.
- Greedy picks a, then x: sequence probability 0.5 x 0.4 = **0.20**.
- Beam width 2 keeps {a (0.5), b (0.4)}, expands both, and keeps the best two of: ax 0.20, ay 0.15, az 0.15, bx **0.36**, by 0.02, bz 0.02 -> {bx, ax}. Best = **bx with 0.36 > 0.20**. Greedy can miss better sequences; beam search is still not guaranteed optimal. (Real systems add length normalisation because long sequences have smaller probability products.)

Temperature worked example, logits z = [2, 1, 0]:
| T | probabilities |
|---|---|
| 0.5 | 0.867, 0.117, 0.016 |
| 1 | 0.665, 0.245, 0.090 |
| 2 | 0.507, 0.307, 0.186 |
Lower T concentrates mass on the top token (less diverse); as T -> 0 the output approaches greedy; as T -> infinity it approaches uniform.

Top-k vs top-p, token probabilities [0.5, 0.2, 0.15, 0.1, 0.05]:
- top-k = 2 keeps {0.5, 0.2} always two tokens.
- top-p = 0.8: cumulative 0.5, 0.7, 0.85; the third token is the first to reach >= 0.8, so keep three tokens and renormalise: [0.588, 0.235, 0.176]. The kept-set size adapts to how peaked the distribution is.

## Commonly confused
- Gradient vanishing (norms < 1) vs. exploding (norms > 1).
- Forget gate (what the cell keeps) vs. output gate (what the hidden state exposes).
- Low temperature = more deterministic, **not** more diverse.
- Top-k (fixed count) vs. top-p (fixed probability mass).

## Self-check
1. s=[1,0], h1=[3,0], h2=[0,5]: weights? *Answer: scores 3 and 0, so weights = [0.953, 0.047].*
2. Why does attention help long sentences? *Answer: the decoder accesses all encoder states each step instead of one fixed summary vector.*
