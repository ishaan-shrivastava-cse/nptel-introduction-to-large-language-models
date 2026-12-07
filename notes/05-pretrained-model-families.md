# 05 - Pretrained model families

**Official syllabus week covered:** Week 7 (pre-training strategies: ELMo and BERT as encoder-only; encoder-decoder and decoder-only models; introduction to HuggingFace). See `../docs/course-coverage-matrix.md`. The einsum primer is supplementary (it is not a listed syllabus item).

| Model | Architecture | Pre-training objective | Notes |
|---|---|---|---|
| ELMo | stacked bidirectional LSTMs over character-CNN inputs | forward + backward language modelling | **Contextual** vectors; downstream task learns softmax-normalised layer weights s_j and a scale gamma [S19] |
| BERT | encoder-only Transformer | masked language modelling (MLM) + next-sentence prediction (NSP) | bidirectional context; ~15% of tokens selected for masking (of which 80% [MASK], 10% random, 10% unchanged) [S20] |
| GPT / GPT-2 | decoder-only | next-token prediction with causal mask, maximise Π P(w_t given w_<t) | GPT-2: layer norm moved to sub-block inputs, 1024-token context, 50,257-token byte-level BPE vocabulary [S22] |
| BART | encoder-decoder | reconstruct original text from corrupted text | noising includes token masking/deletion, text infilling, sentence permutation, document rotation [S23] |
| T5 | encoder-decoder | span corruption: replaced spans become sentinel tokens, decoder predicts them | trained on the C4 corpus; casts tasks as text-to-text [S24] |

Intuition: encoder-only models read both sides (understanding/classification), decoder-only models generate left-to-right, encoder-decoder models map an input sequence to an output sequence.

Notes and caveats
- NSP is not universal: RoBERTa dropped it, reporting no loss in quality. [S21]
- Decoder-only models do not maximise a bidirectional likelihood; each token conditions only on earlier tokens.
- ELMo and BERT are both "contextual", but ELMo's context comes from LSTMs and BERT's from self-attention.

## Hugging Face basics (Week 7: "Introduction to HuggingFace")
The Hugging Face `transformers` library loads pretrained models and tokenizers from the Hugging Face Hub by name. Core ideas: [S94]
- `AutoTokenizer.from_pretrained(name)` turns text into `input_ids` (integer token ids) and an `attention_mask` (1 = real token, 0 = padding). Always use the tokenizer that matches the model.
- `AutoModel` returns hidden states (e.g. `last_hidden_state` of shape (batch, seq_len, hidden)); task heads such as `AutoModelForSequenceClassification` (classification) and `AutoModelForCausalLM` (text generation) add an output layer.
- `pipeline("task")` is a high-level wrapper (tokenise, run the model, post-process).
- `model.generate(...)` implements decoding for generative models (greedy, beam search, sampling with temperature/top-k/top-p; see note 03).
- Fine-tuning can be done with a standard PyTorch loop or the library's `Trainer`; trained models can be saved and shared on the Hub.

```python
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM

tok = AutoTokenizer.from_pretrained("bert-base-uncased")
enc = tok(["a short sentence", "another, slightly longer sentence"],
          padding=True, truncation=True, return_tensors="pt")
# enc["input_ids"], enc["attention_mask"]: both (batch, seq_len)
encoder = AutoModel.from_pretrained("bert-base-uncased")
hidden = encoder(**enc).last_hidden_state            # (batch, seq_len, hidden)

lm_tok = AutoTokenizer.from_pretrained("gpt2")
lm_tok.pad_token = lm_tok.eos_token                  # GPT-2 has no pad token by default
lm = AutoModelForCausalLM.from_pretrained("gpt2")
inputs = lm_tok("Language models are", return_tensors="pt")
out = lm.generate(**inputs, max_new_tokens=20, do_sample=True, top_p=0.9, temperature=0.8)
print(lm_tok.decode(out[0], skip_special_tokens=True))
```
*(Not executed in the authoring environment: no internet access or `transformers` install. Check argument names against the current documentation; model names are examples.)* Practical points: models/tokenizers are downloaded and cached on first use; BERT-style tokenisers add special tokens such as `[CLS]` and `[SEP]`; padding side and pad-token handling differ between model families.

## einsum primer (NumPy)
`np.einsum` sums over repeated indices not present in the output. [S63]
- `'ij,ji->'`: sum over i,j of A[i,j]*B[j,i] = trace(A @ B).
- `'ij,ij->'`: sum of the element-wise product (Frobenius inner product).

### Worked example
A = [[1,2],[0,3]], B = [[2,1],[4,0]]
- A @ B = [[10,1],[12,0]], trace = **10**; check term by term: 1x2 + 2x4 + 0x1 + 3x0 = 10.
- `'ij,ij->'` = 1x2 + 2x1 + 0x4 + 3x0 = **4**.
Same inputs, different index patterns, different answers.

## Commonly confused
- BERT (MLM, bidirectional) vs. GPT (causal LM).
- BART's text infilling vs. T5's sentinel-based span corruption (similar spirit, different formulation).
- Byte-level BPE vs. plain character BPE.

## Self-check
1. Which family suits open-ended text generation, and why? *Answer: decoder-only; trained to predict the next token autoregressively.*
2. A = [[1,0],[0,1]], B any 2x2: value of `'ij,ji->'`? *Answer: trace(B).*
