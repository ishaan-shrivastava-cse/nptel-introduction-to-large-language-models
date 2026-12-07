# Introduction to LLMs: One-Day Crash Course

> A practical one-day revision plan for learners who have limited time. It is a study-planning aid, not a textbook and not a prediction of any assessment content. Pair it with the Two-Page Final Revision sheet and check the official syllabus.

## 1. How to use this guide

- **Goal:** rebuild a working understanding of all twelve weeks in about ten hours of focused work, using *retrieval practice* (closed-book recall) rather than re-reading.
- **Rule of thumb:** in every block spend roughly one third of the time reading or reviewing, and two thirds recalling, calculating and correcting.
- **Fewer than ten hours?** Keep Blocks 0, 3, 5 and 10, and shorten the others to the "must not skip" items in Section 4.
- **Two or three days?** Use the spread in Section 3.
- **Keep an error log** (one page): what you answered, the correct idea, and the reason you slipped. Review it in Blocks 10 and 11.

## 2. One-day plan (about 9⅔ hours of study)

Start whenever suits you; only the order and durations matter. Add short breaks and a meal break on top.

| Block | Time | Focus | Output you should finish with |
|:------|:-----|:---------------------------------|:----------------------------------------|
| 0 | 30 min | Skim the Two-Page sheet. Closed-book self-check: write one sentence per week | list of weak topics, ranked |
| 1 | 55 min | **Weeks 1–3** language models, perplexity, neural basics | state the chain rule, bigram estimate, perplexity; Drills 1–2 |
| 2 | 70 min | **Weeks 4–5** embeddings, tokenization, RNN/LSTM, attention, decoding | contrast CBOW/Skip-gram, BPE/WordPiece; Drills 3, 5 |
| 3 | 70 min | **Week 6** Transformer | explain equivariance and causal masking aloud; Drills 4, 13 |
| 4 | 40 min | **Week 7** pretrained families | one-line objective for each family; Drill 11 |
| 5 | 55 min | **Week 8** prompting, instruction tuning, RLHF, PPO | write Bradley–Terry loss and KL objective from memory; Drills 9–10 |
| 6 | 45 min | **Week 9** knowledge graphs: completion, evaluation, TransE and RotatE | scoring, margin loss, Hits@$K$ and MRR; Drill 8 |
| 7 | 60 min | **Week 10** PEFT, quantisation, pruning, distillation, residual stream, interpretability | PEFT comparison table from memory; Drills 6–7 |
| 8 | 40 min | **Week 11** multiplicative KG models, hierarchies, temporal KGs | symmetry table (DistMult, ComplEx, SimplE, RESCAL); hyperbolic vs Euclidean |
| 9 | 35 min | **Week 12** responsible LLMs | bias sources, mitigations, icat; Drill 12 |
| 10 | 50 min | Mixed recall: error log, weakest topics, un-timed calculations | every error-log item re-explained correctly |
| 11 | 30 min | Final checklist (Section 7) and formula-from-memory drill | checklist ticked; early night |

Total: 580 minutes. Suggested breaks: 15 min after Block 2, 45 min meal after Block 4, 15 min after Block 7.

## 3. If you have two or three days

| Day | Blocks | Extra emphasis |
|:----|:----------------|:------------------------------------------|
| 1 | 0–4 (Weeks 1–7) | write the Transformer data flow with shapes on a blank page |
| 2 | 5–9 (Weeks 8–12) | build comparison tables (PEFT, KG models, alignment methods) |
| 3 | 10–11 | full mixed recall, calculations with a timer, light revision only in the evening |

## 4. Topic priorities and "must not skip" ideas

Priorities reflect how much each topic supports later topics and how calculation-heavy it is. Times are core study per topic; the rest of each block goes on recall and drills. Adjust everything to your own weak areas and the official syllabus. Optional supplementary material (RAG and similar retrieval methods) is outside this plan.

| Priority | Topic | Time | Must be able to do |
|:---------|:----------------|:------|:-----------------------------------------|
| High | Language models and perplexity (W1–3) | 40 min | apply chain rule; compute bigram probability and perplexity; explain smoothing and why zero probability gives infinite perplexity |
| High | Embeddings and tokenization (W4) | 40 min | cosine similarity; CBOW vs Skip-gram; BPE vs WordPiece; why subwords handle rare words |
| High | RNN, LSTM, attention, decoding (W5) | 45 min | gate roles; vanishing gradients; attention weights from scores; effect of temperature, top-$k$, top-$p$ |
| High | Transformer (W6) | 60 min | scaled dot-product attention; multi-head shapes; positional information; causal mask; residual + LayerNorm |
| High | Alignment: instruction tuning, RLHF (W8) | 45 min | what each stage trains; reward-model loss; role of the KL term; PPO clipping |
| Medium | Pretrained families (W7) | 30 min | encoder-only vs decoder-only vs encoder–decoder; objectives |
| Medium | KG foundations, evaluation, translation and rotation models (W9) | 35 min | score functions; margin loss; Hits@$K$, MRR; TransE limits |
| Medium | PEFT, quantisation, pruning, distillation (W10) | 40 min | LoRA parameter count; prompt vs prefix vs adapter; PTQ vs QAT; structured vs unstructured pruning |
| Medium | Multiplicative KG models, hierarchies, temporal KGs (W11) | 30 min | which models express symmetry or asymmetry; why hyperbolic space suits hierarchies; what a temporal fact adds |
| Lower | Residual stream and interpretability (W10) | 20 min | circuits, induction heads, QK vs OV |
| Lower | Responsible LLMs (W12) | 25 min | bias sources; mitigation ideas; icat |

**Ideas to cover before you stop:**

1. Why $\sigma'\le 0.25$ matters for deep sigmoid networks.
2. Softmax and temperature: $\mathrm{softmax}(z/T)$.
3. Attention: $\mathrm{softmax}(QK^\top/\sqrt{d_k})V$, and why the scaling exists.
4. **Self-attention is permutation-equivariant** (permute inputs → outputs permute identically), so word order must be injected by positional encodings.
5. Causal masking in decoder-only models.
6. Next-token pretraining vs masked-token pretraining vs denoising.
7. SFT vs RLHF: the reward model and the KL penalty.
8. LoRA: $W'=W+BA$, trainable count $r(d+k)$, mergeable.
9. Week 9: TransE (translation) vs RotatE (rotation); Hits@$K$ and MRR.
10. Week 11: DistMult vs ComplEx vs SimplE vs RESCAL: which relation patterns each can represent.
11. Sources of bias, and mitigation by data, prompt and training.

## 5. Active recall and practice strategy

- **Blank-page recall:** close the notes, write everything about a topic for 5 minutes, then check and mark gaps in a different colour.
- **Explain aloud:** two minutes per concept, as if teaching a friend. If you hesitate, add it to the error log.
- **Re-derive, don't memorise:** e.g. $d_{\mathrm{head}}=d_{\mathrm{model}}/h$ follows from splitting the width across heads; PPO's clipped form follows from picking the more pessimistic term.
- **Calculate by hand first,** then verify with a calculator. Always write formula → substitution → result.
- **Spaced repetition inside the day:** revisit each block's key points 10 minutes after finishing, at the end of the block, and again in Block 10.
- **Statement checking:** for multi-statement questions, evaluate each statement against its definition, assumptions and context; wording alone is not evidence.


## 6. Self-test drills

Try these closed-book (answers below).

1. Corpus: "I like tea", "I like coffee", "you like tea". Find $P(\text{tea}\mid\text{like})$ (bigram estimate).
2. A model gives a three-token sentence per-token probabilities $\tfrac12,\tfrac18,\tfrac14$. Find the perplexity.
3. Cosine similarity of $u=(3,0,4)$ and $v=(0,5,12)$.
4. $d_{\mathrm{model}}=1152$ and $h=16$ heads. Find $d_{\mathrm{head}}$.
5. Softmax of the scores $(0,1,1)$.
6. LoRA on a $512\times512$ weight matrix with $r=4$: trainable parameters, and the percentage of the full matrix.
7. A 3-billion-parameter model: weight memory at 16-bit and at 8-bit.
8. Four test queries have true-answer ranks $3,1,6,2$. Find Hits@3 and MRR.
9. PPO-clip with $\epsilon=0.1$, ratio $\rho=0.7$, advantage $A=-1.5$: find the clipped objective value.
10. Reward-model scores $r_w=0.5$, $r_l=1.0$. Find $P(y_w\succ y_l)$ under Bradley–Terry. Does the model currently prefer $y_w$?
11. An embedding table has 50,257 rows and 768 columns. How many parameters?
12. Bias-benchmark scores $\mathrm{lms}=75$ and $\mathrm{ss}=40$. Find $\mathrm{icat}=\mathrm{lms}\times\min(\mathrm{ss},100-\mathrm{ss})/50$.
13. *Concept:* swap tokens 1 and 3 in the input of a self-attention layer that has no positional information. What happens to the output?

**Answers**

1. $P(\text{tea}\mid\text{like})=2/3$.
2. Product $=1/64$, so $\mathrm{PP}=64^{1/3}=4$.
3. $48/(5\times13)=0.738$.
4. $d_{\mathrm{head}}=72$.
5. $(0.155,\ 0.422,\ 0.422)$.
6. $4(512+512)=4096$ parameters; $4096/262{,}144=1.5625\%$.
7. $6$ GB at 16-bit and $3$ GB at 8-bit (weights only).
8. Hits@3 $=3/4=0.75$; $\mathrm{MRR}=(\tfrac13+1+\tfrac16+\tfrac12)/4=0.5$.
9. $\rho A=-1.05$; clipped ratio $0.9$ gives $-1.35$; the minimum is $-1.35$.
10. $\sigma(-0.5)=0.378$; no, the model currently scores $y_l$ higher.
11. $38{,}597{,}376$ parameters.
12. $75\times40/50=60$.
13. Output rows for tokens 1 and 3 swap places; each row's values are unchanged (equivariance).

## 7. Final checklist

- [ ] I can state the chain rule, bigram estimate and perplexity, and explain the zero-probability case.
- [ ] I can compute cosine similarity and a softmax by hand.
- [ ] I can explain CBOW vs Skip-gram and BPE vs WordPiece.
- [ ] I can explain why LSTMs help with long dependencies and what each gate does.
- [ ] I can write scaled dot-product attention and explain every symbol and shape.
- [ ] I can explain why positional information is needed (equivariance) and how RoPE differs from sinusoidal encodings.
- [ ] I can describe encoder-only, decoder-only and encoder–decoder models with an example objective each.
- [ ] I can distinguish prompting, instruction tuning and RLHF, and write the reward-model and KL objectives.
- [ ] I can compute Hits@$K$ and MRR, and explain TransE and RotatE (Week 9).
- [ ] I know which KG models express symmetric and asymmetric relations (Week 11), why hyperbolic space suits hierarchies, and what temporal KGs add.
- [ ] I can compare prompt tuning, prefix tuning, adapters, LoRA and QLoRA, and compute the LoRA parameter count.
- [ ] I can contrast PTQ and QAT, structured and unstructured pruning, and word-level and sequence-level distillation.
- [ ] I can state the main sources of bias in LLMs and at least three mitigation ideas.
- [ ] My error log has been reviewed twice, and I have written five formulas from memory.
- [ ] I have prepared what I need for the day of the assessment and planned to sleep properly. No all-nighters.
