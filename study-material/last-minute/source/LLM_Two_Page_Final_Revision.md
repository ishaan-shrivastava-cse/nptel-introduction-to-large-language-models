# Introduction to Large Language Models: Two-Page Final Revision

> Student-created summary for last-minute revision, organised by course week. It does not predict any assessment content. Always check the official syllabus and instructions.

## Weeks 1–3: Language foundations

- **Distributional semantics:** words in similar contexts have similar meanings. **Hypernym** = general (bird), **hyponym** = specific (sparrow), **meronym** = part (wheel of car), **holonym** = whole. **Polysemy** = related senses; **homonymy** = unrelated senses.
- **Language model:** $P(w_1,\dots,w_n)=\prod_i P(w_i\mid w_{<i})$. An $n$-gram model keeps only the last $n-1$ words (Markov assumption). Bigram estimate: $P(w_i\mid w_{i-1})=\frac{c(w_{i-1}w_i)}{c(w_{i-1})}$.
- **Perplexity:** $\mathrm{PP}=P(W)^{-1/N}=\exp\!\big(-\tfrac1N\sum\log P(w_i\mid w_{<i})\big)$. Lower is better. $P(W)=0\Rightarrow \mathrm{PP}=\infty$ (not 0). **Smoothing** (add-$k$, Good–Turing, Kneser–Ney) removes zeros; Kneser–Ney counts distinct contexts.
- *Worked example.* Corpus: "the cat sat", "the dog sat", "the cat ran". $P(\text{cat}\mid\text{the})=2/3$, $P(\text{sat}\mid\text{cat})=1/2$. Per-token probabilities $\tfrac12,\tfrac14,\tfrac14,\tfrac18$ give $\mathrm{PP}=256^{1/4}=4$.
- **Neural basics:** $\sigma(x)=\frac{1}{1+e^{-x}}$, $\sigma'=\sigma(1-\sigma)\le 0.25$; ReLU $=\max(0,x)$. Backpropagation computes gradients (chain rule); gradient descent uses them. L1 → sparse weights, L2 → small weights. Dropout is off at inference. Sigmoid for binary output, softmax for multi-class. A single linear unit cannot represent XOR.
- *Example:* $\sigma(2)=0.881$, $\sigma'(2)=0.881\times0.119=0.105$.

## Week 4: Word vectors and tokenization

| Idea | Remember |
|:----------|:--------------------------------------|
| CBOW | context words → predict centre word |
| Skip-gram | centre word → predict context words |
| One-hot vs dense | one-hot vectors are orthogonal (cosine 0); dense embeddings place similar words close |
| Negative sampling | replaces the full-vocabulary softmax by a few binary decisions |
| FastText | word vector = sum of character $n$-gram vectors, so handles unseen words |
| GloVe | fits global co-occurrence statistics |

Cosine: $\cos(a,b)=\frac{a\cdot b}{\Vert a\Vert\,\Vert b\Vert}$. *Example:* $a=(1,2,0,3)$, $b=(2,1,1,0)$: $a\cdot b=4$, $\cos=\frac{4}{\sqrt{14}\sqrt{6}}=0.436$.

**Subword tokenization.** BPE repeatedly merges the **most frequent** adjacent pair. WordPiece picks the pair maximising $\frac{f(AB)}{f(A)\,f(B)}$. Vocabulary after $m$ merges = base symbols + $m$ (e.g. $26+10=36$). *Example:* $f(AB)=30$, $f(A)=60$, $f(B)=50$ → score $0.01$. Subwords bound the vocabulary but do not make every word one token.

## Week 5: Sequence models and decoding

- **RNN:** one hidden state, same weights at every step; repeated Jacobian products cause vanishing (or exploding) gradients. **LSTM:** cell state + forget, input, output gates; $h_t=o_t\odot\tanh(c_t)$. **GRU:** update and reset gates, fewer parameters.
- **Seq2Seq:** encoder → fixed vector → decoder (bottleneck). **Attention** gives the decoder a fresh weighted context each step: $e_i=s\cdot h_i$, $\alpha=\mathrm{softmax}(e)$, $c=\sum_i\alpha_i h_i$.
- *Example:* $s=(2,0)$, $h_1=(1,1)$, $h_2=(0,3)$, $h_3=(2,-1)$ → $e=(2,0,4)$ → $\alpha=(0.117,\,0.016,\,0.867)$, $c=(1.85,\,-0.70)$.
- **Decoding:** greedy = argmax; beam = keep $k$ best partial sequences; top-$k$ = sample from $k$ best; top-$p$ = sample from the smallest set with mass $\ge p$ (probabilities $0.5,0.3,0.1,0.06,0.04$ with $p=0.85$ → keep 3 tokens, renormalised $0.556,0.333,0.111$).
- **Temperature:** $\mathrm{softmax}(z/T)$. Low $T$ → sharper, less diverse. Logits $(2,1,0)$: top probability $0.665$ at $T=1$, $0.867$ at $T=0.5$.

## Week 6: Transformer

- $\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\big(QK^{\top}/\sqrt{d_k}\big)V$. The $\sqrt{d_k}$ keeps dot products from growing with dimension.
- **Multi-head:** $d_{\mathrm{head}}=d_{\mathrm{model}}/h$; heads are concatenated and projected back to $d_{\mathrm{model}}$. *Example:* $960/12=80$.
- **Sinusoidal positions:** $PE_{(p,2i)}=\sin\!\big(p/10000^{2i/d}\big)$, $PE_{(p,2i+1)}=\cos(\text{same angle})$. *Example:* $p=7$, $d=64$, dims 6 and 7 → $i=3$, angle $=7/10000^{0.09375}=2.952$; values $\sin=0.189$, $\cos=-0.982$.
- **Order information.** Self-attention without positional information is **permutation-equivariant**: permuting the input tokens permutes the output rows in the same way, $\mathrm{SA}(PX)=P\,\mathrm{SA}(X)$. Each token's output ignores the order of the others, so the model needs positional encodings. (It is *invariant* only if the outputs are then pooled order-independently.) A causal mask breaks equivariance, since each position sees a different prefix.
- **RoPE** rotates $Q,K$ so the score depends on relative offset; sinusoidal encodings are added to inputs.
- **Residual connections** ease gradient flow; **LayerNorm** normalises each token over its features (no batch dependence). **Causal mask:** scores above the diagonal set to $-\infty$. **Cross-attention:** $Q$ from decoder, $K,V$ from encoder.

## Week 7: Pretrained model families

| Model | Type and objective |
|:--------|:--------------------------------------|
| ELMo | biLSTM, contextual; task-specific softmax weights over layers, scale $\gamma$ |
| BERT | encoder-only, bidirectional; masked LM (+ next-sentence prediction in the original) |
| GPT | decoder-only; causal LM $\prod_t P(w_t\mid w_{<t})$. GPT-2: pre-LN, 1024 context, 50,257 BPE tokens |
| BART | encoder–decoder; reconstructs corrupted text (deletion, infilling, shuffling) |
| T5 | encoder–decoder, text-to-text; span corruption with sentinels, C4 corpus |

`einsum('ij,ji->', A, B)` $=\mathrm{tr}(AB)$. *Example:* $A=[[1,2],[3,4]]$, $B=[[0,1],[5,2]]$ → $AB=[[10,5],[20,11]]$, trace $=10+11=21$.

## Week 8: Prompting and alignment

| Method | What changes |
|:----------|:--------------------------------------|
| Prompting, CoT, ToT | no weight update; CoT = one reasoning chain, ToT = branching search with backtracking |
| Instruction tuning | supervised fine-tuning on (instruction, response) pairs; loss usually on response tokens |
| RLHF | reward model from human preferences, then policy optimisation with a KL penalty |

- **Bradley–Terry:** $P(y_w\succ y_l)=\sigma(r_w-r_l)$; train by maximising $\log\sigma(r_w-r_l)$. *Example:* $r_w=1.2$, $r_l=0.4$ → $P=\sigma(0.8)=0.690$, loss $=-\ln 0.690=0.371$.
- **RLHF objective:** $\max_\pi\ \mathbb{E}[r]-\beta\,\mathrm{KL}(\pi\Vert\pi_{\mathrm{ref}})$; the KL term limits drift and reward hacking.
- **PPO-clip:** $\min\!\big(\rho A,\ \mathrm{clip}(\rho,1-\epsilon,1+\epsilon)A\big)$, $\rho=\pi_\theta/\pi_{\mathrm{old}}$. *Example* $\epsilon=0.2$, $\rho=1.5$: $A=2\to2.4$; $A=-2\to-3$.
- Policy gradients use the log-derivative trick; a baseline/advantage reduces variance; the reward need not be differentiable. **POSIX** (prompt sensitivity index) measures how much a response's log-likelihood changes when the prompt is replaced by an intent-preserving variant; more parameters or instruction tuning do not necessarily lower it, few-shot examples usually do.

## Week 9: Knowledge graphs, completion, evaluation, translation and rotation models

- A KG stores facts as triples $(s,r,o)$. **Completion** predicts missing triples by ranking candidates with a score $f(s,r,o)$. The local closed-world assumption treats unseen triples as false (noisy negatives).

| Model | Score $f(s,r,o)$ | Key property |
|:--------|:-------------------|:-------------------------|
| TransE | $-\Vert s+r-o\Vert$ | translation $s+r\approx o$; a symmetric relation forces $r\approx0$ |
| RotatE | $-\Vert s\odot r-o\Vert$, $\lvert r_i\rvert=1$ | rotation in complex space; symmetric only for angles $0,\pi$ |

- *TransE example:* $s=(1,0)$, $r=(2,1)$, $o=(3,2)$ → $s+r-o=(0,-1)$, so $f=-1$ (a perfect triple would give $0$).
- **Ranking metrics:** Hits@$K$ = share of queries with rank $\le K$; $\mathrm{RR}=1/\text{rank}$; $\mathrm{MRR}$ = mean $\mathrm{RR}$. *Example:* ranks $1,2,5,10$ → Hits@1 $=0.25$, Hits@3 $=0.5$, $\mathrm{MRR}=0.45$. Filtered ranks are never worse than raw ranks.
- **Margin loss** (higher score = better): $\max(0,\,m+f(\text{neg})-f(\text{pos}))$. *Example:* $m=1$, $f(\text{pos})=2.0$, $f(\text{neg})=1.4$ → loss $0.4$. For distances (smaller = better) swap the sign.

## Week 10: PEFT, quantisation, pruning, distillation, residual stream, interpretability

| Method | What is trained |
|:-----------|:-----------------------------------|
| Prompt tuning | soft prompt vectors at the input; model frozen |
| Prefix tuning | trainable key/value vectors at every layer |
| Adapters | small bottleneck modules inside blocks |
| LoRA | low-rank update $W'=W+BA$ (mergeable, no extra latency) |
| QLoRA | LoRA on a 4-bit quantised frozen base |

- **LoRA count:** $r(d+k)$. *Example:* $W\in\mathbb{R}^{1024\times4096}$, $r=16$ → $81{,}920$ vs $4{,}194{,}304$ ($1.95\%$).
- **Memory:** parameters $\times$ bits/8. *Example:* 13 B params → $26$ GB at 16-bit, $6.5$ GB at 4-bit (plus overhead).
- **PTQ:** quantise after training with a calibration set. **QAT:** simulate quantisation during training. Unstructured pruning keeps dense shapes, so little speed-up without sparse kernels; structured pruning removes heads/channels. Distillation: word-level (match token distributions) and sequence-level (train on teacher outputs).
- **Residual stream:** every attention and MLP layer reads from it and adds its output back. A **circuit** is a subgraph implementing a behaviour, tested by ablation. **Induction head** = previous-token head + later copying head.
- **QK / OV** (Elhage et al., 2021, column-vector convention): $W_{\mathrm{QK}}=W_Q^{\top}W_K$ decides *where* a head attends; $W_{\mathrm{OV}}=W_OW_V$ decides *what* it writes. Transposes differ with convention.

## Week 11: Multiplicative KG models, hierarchies, temporal KGs

| Model | Score $f(s,r,o)$ | Key property |
|:--------|:-------------------|:-------------------------|
| RESCAL | $s^{\top}M_r\,o$ | full matrix per relation |
| DistMult | $\sum_i s_ir_io_i$ | diagonal; always symmetric |
| ComplEx | $\mathrm{Re}\sum s\,r\,\bar o$ | conjugate → can be asymmetric |
| SimplE | mean of $(s,r,o)$, $(o,r^{-1},s)$ | two embeddings per entity |

- *Examples:* DistMult $s=(1,-1,2)$, $r=(3,0,1)$, $o=(2,5,3)$ → $12$ in either direction. ComplEx with $s=1+i$, $r=i$, $o=2$ → $f(s,r,o)=-2$, $f(o,r,s)=2$.
- **Hierarchies** (is-a) need transitivity and antisymmetry. **Poincaré embeddings** use the open unit ball: volume grows exponentially with radius, like the node count of a tree with depth; general concepts sit near the origin, specific ones near the boundary (norm $\approx$ depth). Best suited to tree-like data. **Order embeddings** model a partial order by coordinate-wise comparison.
- **Temporal KGs:** each fact carries time, e.g. $(s,r,o,t)$ with a timestamp or interval, so scoring and evaluation must depend on $t$.

## Week 12: Responsible LLMs

- Fairness, explainability, robustness, privacy, security. Bias comes from skewed, outdated or high-resource-dominated data. Mitigation: counterfactual augmentation, adversarial trigger prefixes, safety demonstrations in the prompt.
- **StereoSet:** $\mathrm{icat}=\mathrm{lms}\times\min(\mathrm{ss},100-\mathrm{ss})/50$ (Nadeem et al.). *Example:* $\mathrm{lms}=90$, $\mathrm{ss}=60$ → $90\times40/50=72$; $\mathrm{ss}=50$ is unbiased.

## Frequently confused

| A | B |
|:-------------------------|:-------------------------|
| probability $0$ | perplexity $0$ (actually $\infty$) |
| hypernym (general) | hyponym (specific) |
| CBOW: context → centre | Skip-gram: centre → context |
| low temperature = deterministic | high temperature = diverse |
| equivariant: output permutes with input | invariant: output unchanged |
| prefix tuning: K,V per layer | adapters: bottleneck modules |
| PTQ: after training | QAT: during training |
| DistMult: symmetric | ComplEx: conjugate, asymmetric |
| instruction tuning: no reward model | RLHF: reward model + KL |
| backpropagation: computes gradients | gradient descent: applies them |

**Statement-checking habit:** judge each statement on its own; watch for absolute words ("only", "never", "always", "guarantees"). For calculations write the formula, substitute, then check indices and units. Optional extensions (RAG and similar retrieval methods) are not covered here.
