# Practice questions (independently written)

These questions use invented names and numbers; they are not official NPTEL questions, answer keys, or predictions. Attempt each question before opening its answer. Weeks follow the current [official course-page outline](https://nptel.ac.in/courses/106102576). Supplementary extensions are clearly separated at the end.



## Week 1

**W1.1** List four stages of a generic NLP pipeline, and name one pre-processing step that could *hurt* a sentiment classifier.

<details><summary>Answer</summary>

Example stages: data collection, cleaning/pre-processing, representation, modelling, evaluation, deployment. Removing stop words can hurt: deleting 'not' turns 'not good' into 'good'.

</details>

**W1.2** Why does splitting text into sentences at every full stop fail? Give an example.

<details><summary>Answer</summary>

Abbreviations, decimals and initials contain full stops, e.g. 'Dr. Rao arrived.' would be split after 'Dr.'. Segmenters need context.

</details>

**W1.3** Classify each application as text classification, sequence labelling or generation: spam filtering, named-entity recognition, machine translation.

<details><summary>Answer</summary>

Spam filtering = text classification; named-entity recognition = sequence labelling; machine translation = generation (transduction).

</details>


## Week 2

**W2.1** Corpus: `<s> a b a b a c </s>`. Estimate P(b|a) and P(c|a) with maximum likelihood.

<details><summary>Answer</summary>

a is followed by b, b, c, so P(b|a) = 2/3 and P(c|a) = 1/3.

</details>

**W2.2** Same corpus, vocabulary of predictable types {a, b, c, </s>} (V = 4). Add-one smoothed P(c|a)?

<details><summary>Answer</summary>

(1+1)/(3+4) = 2/7 = 0.286.

</details>

**W2.3** A model assigns probabilities 0.5, 0.25, 0.125, 0.125 to four consecutive tokens. Perplexity?

<details><summary>Answer</summary>

P = 0.001953; PP = P^(-1/4) = 512^(1/4) = 4.757.

</details>

**W2.4** Absolute discounting with d = 0.5, c(v,w) = 4, c(v) = 12, and v followed by 3 distinct words. Give the discounted probability of w and the back-off weight.

<details><summary>Answer</summary>

(4 - 0.5)/12 = 0.2917; lambda(v) = 0.5 x 3/12 = 0.125.

</details>

**W2.5** Why does Kneser-Ney use continuation counts for the lower-order distribution?

<details><summary>Answer</summary>

A word that is frequent but appears in few distinct contexts (e.g. only after one particular word) is a poor guess for a fresh context; the number of different contexts is a better signal than raw frequency.

</details>


## Week 3

**W3.1** A network has 10 inputs, one hidden layer of 5 units and 2 outputs (biases included). How many parameters?

<details><summary>Answer</summary>

(10x5+5) + (5x2+2) = 67.

</details>

**W3.2** Convolution with W = 64, K = 7, P = 3, S = 2. Output size?

<details><summary>Answer</summary>

floor((64-7+6)/2)+1 = 32.

</details>

**W3.3** One sigmoid neuron, squared-error loss 0.5(a-t)^2, x = 1, w = 0, b = 0, t = 1. Compute dL/dw and the weight after one step with learning rate 1.

<details><summary>Answer</summary>

z = 0, a = 0.5, dL/dz = (0.5-1) x 0.25 = -0.125, dL/dw = -0.125; new w = 0 - 1 x (-0.125) = 0.125.

</details>

**W3.4** In PyTorch, why call `optimizer.zero_grad()` every iteration?

<details><summary>Answer</summary>

Gradients accumulate in `.grad` across `backward()` calls; without clearing them each step uses the sum of old and new gradients.

</details>


## Week 4

**W4.1** Cosine similarity of a = [2,1,0] and b = [1,0,3].

<details><summary>Answer</summary>

a.b = 2; |a| = sqrt5, |b| = sqrt10; cos = 2/sqrt50 = 0.2828.

</details>

**W4.2** BPE on words cat x5, cats x2, bat x4 (start from characters). What are the first two merges and the vocabulary size after them?

<details><summary>Answer</summary>

Pair counts: (a,t) = 11, (c,a) = 7, (b,a) = 4, (t,s) = 2 -> merge (a,t) = 'at' (11). Then (c,at) = 7, (b,at) = 4, (at,s) = 2 -> merge 'cat' (7). Base vocabulary {c,a,t,s,b} = 5 symbols, so 5 + 2 = 7.

</details>

**W4.3** How does fastText give a vector for a word never seen in training?

<details><summary>Answer</summary>

A word vector is composed from vectors of its character n-grams (and the word if known), so an unseen word's n-grams usually exist.

</details>

**W4.4** Why does word2vec use negative sampling?

<details><summary>Answer</summary>

It replaces the expensive softmax over the whole vocabulary by a few binary real-vs-noise decisions per example.

</details>


## Week 5

**W5.1** LSTM step: f = 0.5, i = 0.8, o = 0.9, previous cell 2, candidate -1. Compute the new cell state and hidden state.

<details><summary>Answer</summary>

c = 0.5x2 + 0.8x(-1) = 0.2; h = 0.9 tanh(0.2) = 0.1776.

</details>

**W5.2** Logits [1, 0] with temperature 0.5. Probabilities?

<details><summary>Answer</summary>

softmax([2, 0]) = [0.8808, 0.1192].

</details>

**W5.3** Probabilities [0.4, 0.3, 0.2, 0.1] with top-p = 0.65. Which tokens are kept and what is the renormalised distribution?

<details><summary>Answer</summary>

Cumulative 0.4, 0.7 -> keep the first two; renormalised [0.571, 0.429].

</details>

**W5.4** Why can beam search beat greedy decoding?

<details><summary>Answer</summary>

Greedy commits to the locally best token; a slightly worse first token can lead to a much better full sequence. Beam search keeps several partial sequences (still not guaranteed optimal).

</details>


## Week 6

**W6.1** d_model = 1200, h = 15. Head width and parameters in the Q, K, V and output projections (no biases)?

<details><summary>Answer</summary>

d_head = 80; 4 x 1200^2 = 5,760,000.

</details>

**W6.2** A query at position 2 has scores [2, 0, 5] over positions 1-3 in a causal decoder. Attention weights?

<details><summary>Answer</summary>

Position 3 is masked: softmax([2,0]) = [0.8808, 0.1192] and 0 for position 3.

</details>

**W6.3** Layer-normalise [2, 4, 6] (ignore epsilon and the learned scale/shift).

<details><summary>Answer</summary>

mean 4, variance 8/3 = 2.667, std 1.6330; result [-1.2247, 0.0, 1.2247].

</details>

**W6.4** Why divide attention scores by sqrt(d_k)?

<details><summary>Answer</summary>

Dot-product variance grows with d_k, pushing softmax towards saturation and tiny gradients; scaling keeps the variance near 1.

</details>


## Week 7

**W7.1** BERT-style masking selects 15% of 200 tokens. Using the 80/10/10 rule, how many are replaced by [MASK], by a random token, and left unchanged?

<details><summary>Answer</summary>

30 tokens are selected: 24 [MASK], 3 random, 3 unchanged.

</details>

**W7.2** What does `np.einsum('ij,j->i', A, v)` compute for A = [[1,2],[3,4]], v = [1,1]?

<details><summary>Answer</summary>

A matrix-vector product: [3, 7].

</details>

**W7.3** In Hugging Face, what is the role of `attention_mask` when you batch sentences of different lengths?

<details><summary>Answer</summary>

It marks real tokens (1) versus padding (0) so padding is ignored by attention.

</details>

**W7.4** Name one task where an encoder-only model is natural and one where a decoder-only model is natural.

<details><summary>Answer</summary>

Encoder-only: classification or tagging (e.g. sentiment). Decoder-only: open-ended text generation.

</details>


## Week 8

**W8.1** Bradley-Terry with r_w = 3 and r_l = 1. Probability that the chosen response is preferred, and the loss?

<details><summary>Answer</summary>

sigma(2) = 0.8808; loss = -log sigma(2) = 0.1269.

</details>

**W8.2** PPO-clip with epsilon = 0.1. Compute the objective for (ratio 1.3, advantage +1.5) and (ratio 0.7, advantage +1.5).

<details><summary>Answer</summary>

First: min(1.95, 1.1x1.5 = 1.65) = 1.65. Second: min(1.05, 0.9x1.5 = 1.35) = 1.05.

</details>

**W8.3** State one difference between instruction tuning and RLHF.

<details><summary>Answer</summary>

Instruction tuning is supervised fine-tuning on (instruction, response) pairs with no reward model; RLHF trains a reward model from human preferences and optimises the policy against it with a KL constraint.

</details>

**W8.4** Five sampled reasoning chains end in answers 17, 15, 17, 17, 19. What does self-consistency return?

<details><summary>Answer</summary>

The majority answer, 17 (3 of 5).

</details>


## Week 9 — Knowledge graphs, completion and translation/rotation

**W9.1** TransE with s = [0,1], r = [1,1], o = [1,3]: compute s + r - o and its L2 distance.

<details><summary>Answer</summary>

[0, -1]; distance 1.0.

</details>

**W9.2** Ranks of four true answers are 1, 2, 4, 5. Compute MRR and Hits@2.

<details><summary>Answer</summary>

MRR = (1 + 0.5 + 0.25 + 0.2)/4 = 0.4875; Hits@2 = 0.50.

</details>

**W9.3** A knowledge graph has 5 entities and 3 relation types. If every ordered `(head, relation, tail)` combination is considered possible (including self-links), how many possible triples are there? If 11 are known, how many candidate triples are not yet recorded?

<details><summary>Answer</summary>

`5 × 3 × 5 = 75` possible triples. `75 − 11 = 64` are not recorded. A completion model ranks plausible missing triples; an unrecorded triple is not automatically false.

</details>


## Week 10 — PEFT, compression and interpretability

**W10.1** LoRA with d = 1024, k = 4096, r = 8. Trainable parameters and their share of the full matrix?

<details><summary>Answer</summary>

8 x (1024+4096) = 40,960; full = 4,194,304; share = 0.98%.

</details>

**W10.2** Prompt tuning with 30 soft tokens and d_model = 768. Trainable parameters?

<details><summary>Answer</summary>

23,040.

</details>

**W10.3** A head writes [1,0,0], an MLP writes [0,2,0], the embedding is [0,0,1]. Final residual stream (ignoring LayerNorm)?

<details><summary>Answer</summary>

[1, 2, 1].

</details>

**W10.4** Why is a high probing accuracy not proof that the model uses a feature?

<details><summary>Answer</summary>

The feature may be linearly decodable without being used; only interventions (ablation, patching) test causal use.

</details>


## Week 11 — Multiplicative, hierarchical and temporal knowledge graphs

**W11.1** DistMult score for s = [1,2], r = [0,1], o = [3,1]?

<details><summary>Answer</summary>

2 (1x0x3 + 2x1x1).

</details>

**W11.2** A temporal KG stores `(Asha, worksFor, CompanyA, [2020, 2022])` and `(Asha, worksFor, CompanyB, [2023, 2026])`. What should a query for Asha's employer in 2024 return, and why is the time interval needed?

<details><summary>Answer</summary>

CompanyB. The relation changes over time; a static triple-only representation cannot distinguish the earlier employer from the later one. A temporal KG records the validity time.

</details>


## Week 12 — Responsible LLMs

**W12.1** icat with lms = 85 and ss = 45.

<details><summary>Answer</summary>

min(45, 55) = 45; icat = 85 x 45/50 = 76.5.

</details>

**W12.2** Source: 'The audit finished in June.' Output A: 'The audit finished in August.' Output B: 'The audit was led by a senior partner.' Classify each.

<details><summary>Answer</summary>

A contradicts the source: intrinsic hallucination. B adds information the source does not support: extrinsic.

</details>

**W12.3** Give one downside of aggressive toxicity filtering of training data.

<details><summary>Answer</summary>

It may remove benign text, including minority-group or dialect language, skewing coverage.

</details>


## Supplementary extensions — retrieval, KGQA and related concepts

These questions cover useful concepts from optional note 07 and extra KG/model context. They are not assigned to a numbered lecture week in the current public weekly outline.

**S1** RAG-Sequence: p(z) = 0.5, 0.3, 0.2 and p(y|x,z) = 0.2, 0.6, 0.1. Compute p(y|x).

<details><summary>Answer</summary>

0.5x0.2 + 0.3x0.6 + 0.2x0.1 = 0.30.

</details>

**S2** A 600-token document is split into 150-token chunks with 50-token overlap. How many chunks?

<details><summary>Answer</summary>

Stride 100; chunk starts 0,100,...,500 = 6 chunks (the last one shorter).

</details>

**S3** FiD encodes N = 5 passages of 400 tokens separately. Compare the encoder attention cost N*L^2 with one joint encoder over all tokens.

<details><summary>Answer</summary>

800,000 vs 4,000,000: five times smaller; the decoder still attends over all 2,000 encoded tokens.

</details>

**S4** For 10 questions the gold evidence appears in the top-3 retrieved passages for 7 of them. What is recall@3?

<details><summary>Answer</summary>

0.7.

</details>

**S5** Why might EmbedKGQA help when a KG has missing edges?

<details><summary>Answer</summary>

KG embeddings were trained for link prediction, so they can score candidate answers even when the path of explicit edges is incomplete.

</details>

**S6** Distinguish entity alignment from graph isomorphism.

<details><summary>Answer</summary>

Alignment matches entities across different KGs using names, attributes and neighbourhoods; isomorphism asks whether two graphs are identical up to relabelling of nodes.

</details>

**S7** 48 query heads share 12 key/value heads. By what factor does the KV cache shrink compared with full multi-head attention?

<details><summary>Answer</summary>

4x.

</details>



---

**Total: 51 original practice questions** (including supplementary extensions). Answers are independently written and use illustrative values.
