# 07 - Retrieval-augmented QA (optional extension)

**Status:** supplementary concept reference, not a numbered week in the current public NPTEL week-by-week course outline. The public outline lists Week 9 as knowledge graphs, knowledge-graph completion/evaluation, and translation/rotation models; it does not enumerate RAG, REALM, FiD or Unlimiformer as separate weekly lecture lines. Keep this note as an optional extension if retrieval-augmented QA appears in your lecture material or you have extra revision time. See `../docs/course-coverage-matrix.md` and the [official course page](https://nptel.ac.in/courses/106102576).

Scope note: this note is written independently from the cited papers. It does not reproduce lecture slides. Source status for each paper is in `../SOURCES.md` (VERIFIED means the cited claim was checked against the paper's own text/abstract page on 2026-12-05).

## 1. Closed-book vs open-book QA
- **Closed-book**: the model answers from knowledge stored in its parameters. Knowledge is hard to inspect or update, and the model may produce fluent but wrong statements ("hallucinations"). [S68]
- **Open-book**: the system first **retrieves** evidence (text passages or knowledge-graph facts) and then **reads or generates** an answer conditioned on it.
- Why retrieve: knowledge can be revised by changing the index, answers can point to their evidence (provenance), and a smaller model can lean on an external memory. In the RAG paper, replacing the non-parametric memory was shown to update the knowledge the model uses. [S68]
- Two common source types are **unstructured** (documents, e.g. Wikipedia passages) and **structured** (knowledge graphs / knowledge bases).

## 2. A retrieval pipeline, step by step
1. **Prepare**: split documents into chunks. Toy: a 1,000-token document, chunk size 200, overlap 50 (stride 150) -> chunk starts at 0, 150, ..., 900 = **7 chunks** (the last one shorter).
2. **Index**: encode each chunk (sparse term vectors such as TF-IDF, or a dense encoder) and store the vectors.
3. **Retrieve**: encode the question; fetch the top-k chunks by similarity. Dense retrievers such as DPR use a bi-encoder (separate question and passage encoders) and a dot product, searched with maximum inner product search (MIPS) or approximate nearest neighbours. [S68] [S77]
4. **Read / generate**: give the question plus retrieved text to a reader (extractive) or generator (seq2seq or LLM).
5. **Answer** (optionally with citations to the retrieved chunks).

Toy retrieval: query q = [1, 2]; passage vectors d1 = [2,0], d2 = [0,3], d3 = [1,1], d4 = [-1,1]. Dot products: 2, 6, 3, 1. Top-2 = {d2, d3}. If only d3 contained the answer, recall@2 = 1 but precision@2 = 0.5.

Sparse vs dense: sparse retrieval matches exact terms (good for rare names), dense retrieval matches meaning (good for paraphrases); each can miss what the other finds, so hybrids are common.

## 3. Reading comprehension and early multi-hop solvers
- **Reading comprehension** (e.g. SQuAD-style): the answer is a span of a given passage; the model predicts a start and an end position. Pick the pair (i, j) with i <= j maximising the combined score. [S78]
- **Pointer networks**: instead of generating from a fixed vocabulary, the output is a **pointer** (attention distribution) over input positions, so the model can copy items from the input; useful for span selection and copying rare entities. [S75]
- **HotpotQA** is a multi-hop QA dataset: answering needs combining evidence from more than one document, and supporting facts are annotated. A typical multi-hop pipeline (illustrative; check the lectures for the specific early solvers covered) retrieves a first document, uses it to form a second query, then reads both. [S76]
- **Metrics (toy)**: Exact Match (EM) compares normalised strings; token-level F1 gives partial credit. Gold "eiffel tower", prediction "eiffel tower paris": EM = 0; precision = 2/3, recall = 1, F1 = **0.8**.

## 4. Key-value memory networks (simple KG paths)
A **key-value memory network** stores memories as (key, value) pairs; the key is used to **address** (match the question), the value is what is **read**. Read = softmax-weighted sum of values. [S74]
Toy: keys k1 = [1,0], k2 = [0,1]; values v1 = [5,1], v2 = [2,4]; query q = [2,1]. Scores 2 and 1 -> weights [0.731, 0.269] -> read vector = 0.731 v1 + 0.269 v2 = **[4.19, 1.81]**.
In KB-style QA a fact (subject, relation, object) can be stored with key = (subject, relation) and value = object, which suits **simple** (single-hop) questions; longer paths need several read steps. VERIFY the exact formulation against the paper (S74) and your lectures.

## 5. Retrieval-augmented language models (REALM, RAG, FiD, Unlimiformer)
| Model | Core idea (checked against the paper) |
|---|---|
| REALM | Pre-trains a language model **together with a learned latent knowledge retriever**, using masked language modelling as the learning signal and back-propagating through a retrieval step over millions of documents. A retrieval that improves the language model's prediction is rewarded. Evaluated on open-domain QA. [S69] |
| RAG | Combines a pre-trained **seq2seq generator** (parametric memory) with a **dense index of Wikipedia** (non-parametric memory) reached by a DPR retriever. Retrieved passages are a latent variable, marginalised over the top-K. Two forms: **RAG-Sequence** (same passage for the whole output) and **RAG-Token** (different passages per token). The retriever and generator are fine-tuned jointly, and the index can be swapped to update knowledge. [S68] |
| FiD (Fusion-in-Decoder) | Each retrieved passage is concatenated with the question and encoded **independently** by the encoder; the decoder then attends over the **concatenation of all encoded passages**, fusing evidence only in the decoder. Performance kept improving as more passages (up to about one hundred) were retrieved. [S70] |
| Unlimiformer | Wraps a pretrained encoder-decoder; builds a **kNN index over the hidden states of all input tokens** so each cross-attention head in each decoder layer retrieves its top-k keys instead of attending to every token. Needs no extra learned weights and can be used without further training; targets very long inputs. [S71] |

### Worked examples (toy)
- **RAG-Sequence**: p(z1|x) = 0.6, p(z2|x) = 0.4; p(y|x,z1) = 0.5, p(y|x,z2) = 0.1. p(y|x) = 0.6x0.5 + 0.4x0.1 = **0.34**.
- **RAG-Token** (two output tokens, same retrieval probabilities): token 1 given z1 / z2 = 0.8 / 0.2 -> 0.6x0.8 + 0.4x0.2 = 0.56; token 2 given z1 / z2 = 0.5 / 0.9 -> 0.6x0.5 + 0.4x0.9 = 0.66. Sequence probability = 0.56 x 0.66 = **0.3696**. (The mixture over passages is taken **per token**.)
- **FiD cost**: N = 10 passages of L = 200 tokens. Encoding each separately costs about N x L² = 400,000 attention-pair units; one joint encoder over all 2,000 tokens would be (N L)² = 4,000,000 (10x more). The decoder still attends to all 2,000 encoded tokens, which is where fusion happens.
- **Unlimiformer**: for a 100,000-token input and k = 512, each attention head attends to 512 retrieved keys instead of 100,000 (about 195x fewer).

## 6. Question answering over knowledge graphs (KGQA)
- **Simple KGQA**: map the question to one (entity, relation) lookup. **Multi-hop KGQA**: follow several relations, e.g. "country of the director of film F" = director(F) then country(.).
- KGs are incomplete, which hurts multi-hop reasoning (a missing edge breaks the path). **EmbedKGQA** is, to the authors' knowledge, the first method to use **KG embeddings** for multi-hop KGQA; it is particularly effective over sparse KGs, and it removes the need to restrict answers to a pre-specified neighbourhood. It scores candidate answer entities using pretrained entity embeddings together with an embedding of the question. [S72]
- **GrailQA** is a large KBQA dataset (64,331 questions) annotated with answers and logical forms (e.g. SPARQL and S-expressions) over Freebase; it supports evaluating three generalisation levels: **i.i.d., compositional, zero-shot**. The authors also propose a BERT-based model and show the importance of pretrained contextual embeddings for compositional and zero-shot generalisation. [S73]
- Link to note 08: KG completion (predicting missing triples) is the capability EmbedKGQA borrows to cope with missing edges.

## 7. How retrieval grounds LLM answers - and where it does not
- **Grounding**: the prompt contains evidence, so the answer can be checked against it and cited.
- **Freshness**: update the index instead of retraining the model. [S68]
- **Limits**: if retrieval misses the right passage the generator may still answer from parametric memory; irrelevant or contradictory passages can mislead; context length limits how much evidence fits (motivating FiD-style fusion and Unlimiformer-style retrieval inside attention). Retrieval **reduces but does not eliminate** hallucination. (See note 10.) The RAG paper reports more specific, diverse and factual generations than a parametric-only baseline on some tasks, not perfect factuality. [S68]

## Commonly confused
- Parametric memory (weights) vs non-parametric memory (index).
- RAG-Sequence (one passage per output) vs RAG-Token (mixture per token).
- FiD (fuse in the decoder, encode passages separately) vs concatenating everything into one long encoder input.
- REALM (retriever trained during pre-training with MLM) vs RAG (pretrained retriever and generator fine-tuned together).
- Unlimiformer (retrieval *inside cross-attention* over one long input) vs RAG (retrieval of *documents* from a corpus).
- Pointer network (points to input positions) vs generator over a fixed vocabulary.

## Self-check
1. Why does FiD encode passages separately? *Answer: cost grows roughly linearly with the number of passages for encoding, and the decoder still fuses all of them.*
2. p(z1|x) = 0.7, p(z2|x) = 0.3, p(y|x,z1) = 0.2, p(y|x,z2) = 0.6 under RAG-Sequence: p(y|x)? *Answer: 0.7x0.2 + 0.3x0.6 = 0.32.*
3. Gold "blue whale", prediction "the blue whale": which metric can still be 1.0 after normalisation? *Answer: both EM and F1 if articles are dropped in normalisation; otherwise F1 = 0.8.*
4. Give one reason a RAG system can still hallucinate. *Answer: wrong or missing retrieval, or the generator ignores the evidence.*
5. Which GrailQA generalisation level is hardest and why? *Answer: zero-shot, because test questions involve schema items unseen in training.*
