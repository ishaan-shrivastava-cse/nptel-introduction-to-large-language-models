# 02 - Word vectors and tokenisation

**Official syllabus week covered:** Week 4 (word representation: Word2Vec, fastText, GloVe; tokenisation strategies). Mapping per the official syllabus, see `../docs/course-coverage-matrix.md`.

## 1. Representations
- **One-hot**: a |V|-dimensional vector with a single 1. Any two different words are orthogonal, so cosine similarity = 0 for every pair; no similarity information.
- **Dense embeddings**: low-dimensional learned vectors where similar words end up close. [S03]

Cosine similarity: `cos(a,b) = a.b / (|a| |b|)` (range -1..1; ignores vector length).

### Worked example
a = [1, 4, 0, 2], b = [3, 1, 2, 0]
- a.b = 3 + 4 + 0 + 0 = 7
- |a|² = 1+16+0+4 = 21, |b|² = 9+1+4+0 = 14
- cos = 7 / (√21 x √14) = 7 / 17.146 = **0.408**
- Scaling a by 2 gives the same cosine (length-invariant).

## 2. word2vec, FastText, GloVe
- **CBOW**: context words -> predict the centre word. **Skip-gram**: centre word -> predict each context word. [S03]
- Training is **self-supervised**: labels come from the text itself, no human annotation.
- **Negative sampling** replaces the full |V|-way softmax with a few binary "real vs. sampled-noise" decisions, making training cheap. [S04]
- **FastText**: a word vector is built from character n-gram vectors (plus the whole word), so unseen words still get a vector. [S05]
- **GloVe**: fits vectors to global word co-occurrence statistics. [S06]

## 3. Tokenisation
Units can be words (huge vocabulary, out-of-vocabulary problem), characters (long sequences), or **subwords** (a middle path).

### Byte Pair Encoding (BPE) - worked toy run
Words with counts: tile 6, tiles 3, mile 4, smile 5, stile 2, tilt 3. Start from characters. Base vocabulary = {e, i, l, m, s, t} = **6 symbols**.
1. Most frequent adjacent pair: (i,l) = 23 -> new symbol `il`.
2. Next: (il,e) = 20 -> `ile`.
3. Next: (t,ile) = 11 -> `tile`.

After 3 merges vocabulary = 6 + 3 = **9** (each merge adds exactly one symbol, and the base characters are kept, assuming no symbols are removed). Real tokenisers break frequency ties by a fixed rule; this corpus was chosen to avoid ties. [S07]

Byte-level BPE starts from the 256 byte values, so no input is out-of-vocabulary. [S22]

### BPE vs. WordPiece (merge criterion)
- BPE picks the pair with the highest **raw frequency**.
- A WordPiece-style trainer, as described in the Hugging Face course, scores a pair by `freq(AB) / (freq(A) x freq(B))`, preferring pairs whose parts rarely occur apart. [S08]

Toy contrast:
| pair | freq(AB) | freq(A) | freq(B) | raw frequency | WordPiece score |
|---|---|---|---|---|---|
| X | 30 | 60 | 50 | 30 | 30/3000 = **0.01** |
| Y | 40 | 200 | 100 | 40 | 40/20000 = **0.002** |

BPE merges Y (40 > 30); the WordPiece-style score merges X (0.01 > 0.002).
VERIFY: the original WordPiece (Schuster & Nakajima, 2012) and Google's production implementation may differ in details from the description above; this note follows the Hugging Face course description. [S08] [S09]

Subword tokenisation does **not** guarantee that every word is a single token; rare words are split into several pieces (the exact split depends on the tokenizer).

## Commonly confused
- CBOW (context -> centre) vs. skip-gram (centre -> context).
- One-hot (orthogonal) vs. embedding (similarity-aware).
- Frequency (BPE) vs. normalised score (WordPiece-style).
- Cosine similarity vs. dot product (cosine removes length).

## Self-check
1. Base vocabulary of 40 symbols, 25 merges: vocabulary size? *Answer: 65 (under the assumption above).*
2. Two one-hot vectors for different words: cosine? *Answer: 0.*
3. a=[2,0,1], b=[1,1,0]: cosine? *Answer: 2/(√5 x √2) = 0.632.*
