# Course coverage matrix

**Authority:** the current [official NPTEL course page](https://nptel.ac.in/courses/106102576), checked on 2026-12-05. It is the best available public source for the Jul–Oct 2026 run's week-by-week lecture topics. Week numbers refer to the course's lecture weeks, not assignment numbers.

**Coverage meaning:** “Topics present” means a topic has a heading or explanation in the linked note. It does not mean the depth matches the lectures; lecture videos/slides were not independently audited. The repository is a last-minute revision aid, not a complete replacement for course instruction.

| Week | Public NPTEL week topics | Note(s) | Coverage / limitation |
|---|---|---|---|
| 1 | Introduction and recent advances; introduction to NLP | [01](../notes/01-language-foundations.md) §§0–1 | NLP pipeline/applications present; introductory context is concise. |
| 2 | Statistical language models; advanced smoothing and evaluation | [01](../notes/01-language-foundations.md) §2 | Chain rule, n-grams, smoothing and evaluation present; Katz details are brief. |
| 3 | Introduction to deep learning; PyTorch | [01](../notes/01-language-foundations.md) §§3–6 | Perceptron, ANN, backprop, CNN and PyTorch overview present; PyTorch code was not executed. |
| 4 | Word2Vec and fastText; GloVe; tokenisation strategies | [02](../notes/02-word-vectors-and-tokenization.md) | Core embedding and tokenisation comparisons present. |
| 5 | CNN/RNN; LSTM/GRU; Seq2Seq; decoding; attention in Seq2Seq | [03](../notes/03-sequence-models-and-decoding.md) | Core architecture, decoding and attention concepts present; lecture-specific emphasis is unknown. |
| 6 | Transformer self-/multi-head attention; positional encoding; layer normalisation; PyTorch implementation | [04](../notes/04-transformer.md) | Concepts and shape bookkeeping present; code is a sketch and was not executed. |
| 7 | ELMo, BERT; encoder-decoder and decoder-only models; Hugging Face | [05](../notes/05-pretrained-model-families.md) | Model-family distinctions and Hugging Face overview present; code was not executed. |
| 8 | Instruction tuning; prompt-based learning; advanced prompting and prompt sensitivity; alignment I & II | [06](../notes/06-prompting-and-alignment.md) | Prompting and alignment concepts present; exact lecture examples are not verified. |
| 9 | Knowledge graph; knowledge-graph completion and evaluation; translation and rotation models | [08](../notes/08-knowledge-graphs.md) §§0–3 | KG representation, completion, scoring models and metrics present. RAG/REALM/FiD/Unlimiformer are **not enumerated as separate weekly lines** in the current public outline; see optional note [07](../notes/07-retrieval-augmented-qa.md) only as an extension. |
| 10 | PEFT; quantisation, pruning and distillation; residual-stream perspective; interpretability techniques | [09](../notes/09-peft-compression-interpretability.md) | Core methods and concepts present; some interpretability examples are general framing because the public outline names the topic broadly. |
| 11 | Knowledge-graph multiplicative models; modelling hierarchies; temporal knowledge graphs | [08](../notes/08-knowledge-graphs.md) §§3–5 | Multiplicative models, hierarchies and a short temporal-KG overview present; temporal models are introduced at survey level. |
| 12 | Responsible LLMs; conclusion / expert-panel discussion | [10](../notes/10-responsible-llms.md) | Bias, toxicity, ethical challenges and hallucination present. Popular-model descriptions are optional context and are not listed as a separate Week 12 line item. |

## Optional supplementary notes

- [07 — Retrieval-augmented QA](../notes/07-retrieval-augmented-qa.md): RAG, REALM, FiD, Unlimiformer and KGQA. Useful context, but not listed as a separate weekly topic in the current public week-by-week outline.
- Sections on entity alignment, graph isomorphism and GNN-vs-neural-KG-inference in note 08 are supplementary extensions, not separate line items in the current weekly list.
- Popular model family descriptions in note 10 are supplementary context and are time-sensitive.

## Important limitations

- The course page is the source of the week mapping; an earlier archived syllabus snapshot may not reflect the current 2026 weekly outline. Prefer the live official course page when the two differ.
- No exam question prediction is made. Do not infer marks, question counts or paper patterns from this matrix.
- Source verification status is in [SOURCES.md](../SOURCES.md). Claims marked `VERIFY` remain unchecked.
