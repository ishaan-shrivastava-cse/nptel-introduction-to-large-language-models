# Quick revision sheet (formulas and distinctions)

Independently written memory aid. Use the linked notes for derivations and conventions; this is not a substitute for the lectures or official exam instructions.

## Weeks 1–3: NLP, language models and deep learning
- Chain rule `P(w1…wn) = Π P(wi | w1…wi-1)`; bigram MLE `count(v,w)/count(v)`; perplexity `PP = P(W)^(-1/N)` (lower is better; uniform over V gives V; zero probability gives infinite perplexity).
- Smoothing: add-one `(c+1)/(c(v)+V)`; interpolation `λP_high+(1−λ)P_low`; Good-Turing `c*=(c+1)N_(c+1)/N_c`; absolute discounting subtracts `d`; Kneser-Ney lower order uses continuation counts.
- `σ(x)=1/(1+e^-x)`, `σ'=σ(1−σ) ≤ 0.25`; `tanh'≤1` and saturates; ReLU derivative is 1 for positive inputs.
- Perceptron update on a mistake: `w += ηyx`. Backpropagation applies the chain rule. Conv output `floor((W−K+2P)/S)+1`; parameters `(K·K·C_in+1)·C_out`.

## Weeks 4–5: representations and sequence models
- Cosine similarity `a·b/(|a||b|)`. CBOW: context→centre; skip-gram: centre→context. fastText uses character n-grams; GloVe uses global co-occurrence.
- BPE merges frequent pairs; WordPiece uses a normalised pair score `freq(AB)/(freq(A)freq(B))` (Hugging Face guide verified in SOURCES.md).
- RNN gradients can vanish/explode; LSTM uses input/forget/output gates; GRU uses update/reset gates. Seq2Seq attention: `e_i=s·h_i`, `α=softmax(e)`, `c=Σα_i h_i`.
- Temperature `softmax(z/T)`: low T is sharper. Top-k fixes candidate count; top-p fixes cumulative probability mass. Greedy decoding is beam search with width 1.

## Weeks 6–8: Transformers, pre-training and alignment
- Attention `softmax(QKᵀ/√d_k)V`; `d_head=d_model/h`; Q/K/V/output projections use about `4d_model²` parameters (no biases). Self-attention without positional information is permutation-equivariant. LayerNorm normalises features per token.
- ELMo: bidirectional LSTM with layer mixing. BERT: masked-LM pre-training (15% selected; original 80/10/10 replacement rule) and NSP in the original setup. GPT: causal LM. BART: denoising encoder-decoder. T5: span corruption.
- Instruction tuning is supervised fine-tuning. RLHF commonly uses preference data, a reward model and policy optimisation with a KL constraint; it is not the same as instruction tuning.

## Weeks 9 and 11: knowledge graphs
- KG facts are `(head, relation, tail)` triples. Completion/link prediction ranks plausible missing triples; evaluation commonly uses Hits@k and MRR (filtered metrics remove other known true triples).
- Week 9: TransE uses translation `s+r≈o`; RotatE models relations as rotations in complex space.
- Week 11: DistMult score `Σ s_i r_i o_i` (symmetric); ComplEx uses complex embeddings and can model asymmetry; SimplE uses separate head/tail representations; RESCAL uses a full relation matrix.
- Hierarchies: hyperbolic spaces can represent tree-like growth efficiently. Temporal KGs add time to a fact, e.g. `(h,r,t,[start,end])`; the same relation may hold in one period but not another.

## Week 10: PEFT, compression and interpretability
- LoRA update `ΔW=BA`; trainable parameters for a `d×k` matrix at rank `r` are `r(d+k)`. Prompt tuning trains input soft tokens; prefix tuning injects trainable key/value prefixes across layers.
- PTQ happens after training; QAT simulates quantisation during training. Unstructured pruning zeros individual weights; structured pruning removes units/heads/channels. Distillation trains a student using a teacher.
- Residual stream is the running sum of layer contributions. QK decides where a head attends; OV determines what it writes. Probing shows information is decodable; interventions test causal use.

## Week 12: responsible LLMs
- Distinguish **bias** (systematic association/unequal outcomes), **toxicity** (harmful language) and **hallucination** (unsupported or unfaithful output).
- StereoSet `ICAT = LMS × min(SS, 100−SS)/50`; SS=50 is the ideal balance (formula checked in the original paper; see SOURCES.md).
- Intrinsic hallucination contradicts the supplied source; extrinsic hallucination adds claims unsupported by it. Mitigations reduce risk but do not guarantee correctness.

## Optional extension: retrieval-augmented QA
- RAG-Sequence marginalises over documents for the output; RAG-Token mixes evidence per token. FiD encodes passages separately and fuses them in the decoder; REALM learns a retriever during pre-training; Unlimiformer retrieves encoder states inside cross-attention. See note 07; these are not listed as separate weekly lecture lines in the current public outline.
