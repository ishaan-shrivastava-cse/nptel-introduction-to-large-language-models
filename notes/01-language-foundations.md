# 01 - Language foundations: NLP pipeline, statistical language models, deep-learning basics

**Official syllabus weeks covered:** Week 1 (course introduction; NLP pipeline and applications), Week 2 (statistical language models; advanced smoothing and evaluation), Week 3 (perceptron, ANN, backpropagation, CNN; introduction to PyTorch). Source of week mapping: official course syllabus (see `../docs/course-coverage-matrix.md`).

## 0. Week 1 - NLP pipeline and applications
**A generic NLP pipeline** (the stage names below follow common textbook practice; the exact stage list used in the lectures is not verified, VERIFY): data collection -> cleaning -> pre-processing (sentence segmentation, tokenisation, normalisation such as lower-casing, optional stemming/lemmatisation, optional stop-word handling) -> representation / feature extraction -> modelling -> evaluation -> deployment and monitoring. Which pre-processing steps help is task-dependent: removing stop words can hurt tasks where function words carry signal. [S01] [S99]

Why pre-processing is non-trivial (toy): splitting "Dr. Rao's cat sleeps. It purrs." on every full stop wrongly breaks after "Dr."; a good sentence segmenter uses context, not just punctuation.

| Application family | Examples |
|---|---|
| Text classification | sentiment analysis, spam detection, topic labelling |
| Sequence labelling | named-entity recognition, part-of-speech tagging |
| Generation / transduction | machine translation, summarisation, dialogue, code generation |
| Retrieval and QA | search, question answering, retrieval-augmented systems (see note 07) |

## 1. Lexical semantics vocabulary (supporting background; confirm placement in the lectures)
| Term | Meaning | Fresh example |
|---|---|---|
| Hyponym / hypernym | specific term / general term (is-a) | *violin* is a hyponym of *instrument*; *instrument* is its hypernym |
| Meronym / holonym | part / whole (part-of) | *page* is a meronym of *book*; *book* is the holonym |
| Polysemy | one word, several **related** senses | *paper*: material, newspaper, scholarly article |
| Homonymy | one form, **unrelated** senses | *seal*: marine animal vs. wax stamp |
| Entailment | if sentence 1 is true, sentence 2 must be true | "The chef burned the soup" entails "The soup was burned"; "The chef tasted the soup" does **not** entail "The soup was good" |
| Pragmatics | how context shapes interpreted meaning | "Can you open the window?" is usually a request, not a question about ability |
| Semantic role labelling (SRL) | label each argument's role **relative to a predicate** | *Meera* (agent) **sent** a *parcel* (theme) to *Tom* (recipient) |

Distributional semantics: words that occur in similar contexts tend to have similar meanings; this idea underlies word embeddings (note 02). [S01]

Ambiguity example: "When Ravi thanked Arjun, he smiled." The pronoun could refer to either person; context may or may not resolve it (coreference ambiguity).

Caution: the polysemy/homonymy boundary is a linguistic judgement, not a sharp line. Do not treat it as a mechanical test.

## 2. Probabilistic language models
A language model assigns a probability to a word sequence. By the chain rule:

    P(w1..wn) = Π P(wi | w1..wi-1)

The Markov assumption keeps only the last n-1 words (bigram: 1 word; trigram: 2). Maximum-likelihood bigram estimate:

    P(wi | wi-1) = count(wi-1, wi) / count(wi-1)

Perplexity of a sequence W of N predicted tokens: `PP(W) = P(W)^(-1/N)`. Lower is better. [S01]

### Worked example (toy corpus, with sentence markers)
Corpus:  `<s> I drink tea </s>` / `<s> I drink milk </s>` / `<s> you drink tea </s>`

Counts needed: count(`<s>`)=3, count(I)=2, count(you)=1, count(drink)=3, count(tea)=2.

- P(I|`<s>`)=2/3, P(drink|I)=1, P(tea|drink)=2/3, P(`</s>`|tea)=1
- P(`<s>` I drink tea `</s>`) = 2/3 x 1 x 2/3 x 1 = **4/9 = 0.444**
- N = 4 predicted tokens (I, drink, tea, `</s>`) so PP = (4/9)^(-1/4) = **1.225**
- "you drink milk": P = 1/3 x 1 x 1/3 x 1 = 1/9, PP = (1/9)^(-1/4) = **1.732**
- A pair never seen, e.g. "tea drink": count = 0, so P = 0 and PP = 0^(-1/N), which diverges. By convention we say PP = **infinity** (not 0). Smoothing is what repairs this.

### Add-one (Laplace) smoothing
With V = 6 predictable word types {I, you, drink, tea, milk, `</s>`}:
P_add1(milk | you) = (0 + 1) / (count(you) + V) = 1 / (1 + 6) = **1/7 = 0.143**.
Other smoothing families: add-k, Good-Turing, absolute discounting, interpolation/backoff, Kneser-Ney. [S01] [S31]

Kneser-Ney idea: back-off probability uses **how many distinct contexts** a word follows, not its raw frequency. "Francisco" may be frequent, but almost always after "San", so as a fresh continuation it should score low. [S31]

### Perplexity and vocabulary size
Vocabulary size does not appear in the formula `P(W)^(-1/N)`; it matters only through the probabilities the model assigns. Sanity check: a model that assigns 1/V to every token has PP = V (for V = 20, PP = 20). Consequence: perplexities from models with different vocabularies/tokenisations are not directly comparable. [S01]

### Advanced smoothing (Week 2) - worked toy numbers
- **Linear interpolation**: `P(w|v) = λ2 P_bigram(w|v) + λ1 P_unigram(w)` with λ's summing to 1. Toy: P_bigram = 0.5, P_unigram = 0.02, λ2 = 0.7, λ1 = 0.3 -> 0.7x0.5 + 0.3x0.02 = **0.356**. **Back-off** instead uses the lower-order model only when the higher-order count is zero (Katz back-off adds discounting so probabilities still sum to 1). [S01]
- **Good-Turing**: re-estimate a count c as `c* = (c+1) N_(c+1) / N_c`, where N_c is the number of n-gram types seen exactly c times. Toy: N1 = 100, N2 = 30 -> c*(1) = 2x30/100 = **0.6**; probability mass reserved for unseen events = N1 / N (N = 1000 observed tokens -> **0.1**). [S01]
- **Absolute discounting**: subtract a fixed d from every seen count and give the freed mass to a lower-order model. Toy: d = 0.75, c(v,w) = 3, c(v) = 10 -> (3 - 0.75)/10 = **0.225**; if v has 4 distinct followers the freed mass is lambda(v) = 0.75x4/10 = **0.3**. [S31]
- **Kneser-Ney**: the lower-order term is a **continuation probability** `P_cont(w) = N1+(. w) / N1+(. .)`, the fraction of distinct bigram types that end in w. Interpolated form: `P_KN(w|v) = max(c(v,w)-d, 0)/c(v) + lambda(v) P_cont(w)`. Toy: "Francisco" completes only 1 distinct bigram type of 60 (1/60 = 0.017) while a word that follows 3 different words scores 3/60 = **0.05**: frequency alone is not the signal, number of contexts is. [S31]

### Evaluating language models (Week 2)
- **Intrinsic** evaluation: perplexity on held-out text (never on the training set). **Extrinsic**: measure a downstream task (translation quality, recognition error).
- Perplexity can be read as a weighted average branching factor: a model that is uniformly unsure among 4 equally likely words at every step has PP = 4.
- Keep a fixed vocabulary and a policy for unknown words (e.g. an `<UNK>` token) when comparing models. [S01]

## 3. Neural-network basics
- Unit: output = activation(w.x + b). Without non-linear activations, stacked layers collapse to one linear map.
- Sigmoid: `σ(x) = 1/(1+e^-x)`, `σ'(x) = σ(x)(1-σ(x))`, maximum 0.25 at x=0.
  - Toy numbers: σ(2)=0.881, so σ'(2)=0.881 x 0.119=**0.105**. Ten such layers multiply derivatives of at most 0.25 each, so the factor is at most 0.25^10 ≈ 9.5e-7 (vanishing gradient).
- tanh has maximum derivative 1 (at 0), larger than sigmoid's, but it also saturates: tanh'(2) ≈ 0.071. So "saturation causes vanishing gradients" applies to both; the 0.25 bound is specific to sigmoid.
- ReLU: `max(0,x)`; derivative 1 for x>0 and 0 for x<0; undefined at exactly 0 (implementations pick a convention). Units stuck at x<0 can "die".
- Output layer: sigmoid for binary probability; softmax for multi-class.
- Regularisation: L1 tends to push weights to exact zero (sparsity); L2 shrinks weights smoothly; dropout randomly zeroes units during training and is **off** at inference (implementations rescale so expected activations match). [S02] [S67]
- Backpropagation computes gradients (chain rule); gradient descent *uses* them to update parameters. They are different things. [S02]
- Learning rate too high: loss can oscillate or diverge. Too low: very slow progress.
- XOR is not linearly separable, so a single linear threshold unit cannot solve it; one hidden layer can. [S02]

## 4. Perceptron, ANN, backpropagation (Week 3) - worked examples
**Perceptron**: `y_hat = sign(w.x + b)`. On a mistake with true label y in {-1,+1} and learning rate eta: `w <- w + eta*y*x`, `b <- b + eta*y`. It converges on linearly separable data; it cannot learn XOR. [S01] [S02]
- Toy: w = [0.5, -0.2], b = 0.1, eta = 0.1, x = [-1, 3], y = +1. z = -0.5 - 0.6 + 0.1 = -1.0, so the prediction is -1: a mistake. Update: w = [0.4, 0.1], b = 0.2; new z = -0.4 + 0.3 + 0.2 = **0.1 > 0**: now correct.

**Feed-forward network (ANN)**: layers of affine map + non-linearity. Parameter count example: 4 inputs, 3 hidden units, 2 outputs -> (4x3+3) + (3x2+2) = 15 + 8 = **23** parameters.

**Backpropagation by the chain rule** (one sigmoid neuron, squared error `L = 0.5 (a - t)^2`): x = 2, w = 0.5, b = 0.1, target t = 1.
- z = wx + b = 1.1, a = sigma(1.1) = 0.7503, L = 0.0312
- dL/dz = (a - t) . a(1 - a) = -0.2497 x 0.1873 = **-0.0468**
- dL/dw = dL/dz . x = **-0.0936**; dL/db = **-0.0468**
- gradient-descent step, lr = 0.5: w_new = 0.5 - 0.5x(-0.0936) = **0.5468** (w increases, pushing a towards 1).

## 5. Convolutional neural networks (Week 3; also used in Week 5)
- A **convolution layer** slides a small kernel over the input; the same weights are reused at every position (**weight sharing**) and each output depends on a local window (**local connectivity**). Deep-learning libraries compute cross-correlation (no kernel flip) and call it convolution. [S95]
- Output size: `floor((W - K + 2P)/S) + 1`. Toy: W = 32, K = 5, P = 0, S = 1 -> **28**; a 2x2 pooling with stride 2 then gives (28 - 2)/2 + 1 = **14**; K = 3 with P = 1 keeps W = 32 ("same"). [S96]
- Parameters of a conv layer: `(K x K x C_in + 1) x C_out`. Toy: 3x3 kernels, 3 input channels, 16 filters -> (27+1)x16 = **448**.
- 1-D example (valid mode): x = [1, 2, 0, 3, 1], k = [1, -1] -> [**-1, 2, -3, 2**].
- **Pooling** summarises a neighbourhood (max or average), reducing size and adding small-shift tolerance.
- **CNNs for text**: filters of width k over embedding windows act as learned k-gram detectors, followed by max-over-time pooling. Toy: width 3, embedding size 50, 100 filters -> (3x50+1)x100 = **15,100** parameters. [S98]
- Convolution is translation-**equivariant** (shifting the input shifts the feature map); pooling gives approximate invariance.

## 6. Introduction to PyTorch (Week 3)
Concepts: tensors (shape, dtype, device); `requires_grad` and **autograd** (builds a graph, `loss.backward()` fills `.grad`); `nn.Module` (parameters + `forward`); loss functions; optimisers; `model.train()` vs `model.eval()` (dropout/batch-norm behaviour); `torch.no_grad()` for inference. Gradients **accumulate**, so call `optimizer.zero_grad()` each step. [S93]

```python
import torch, torch.nn as nn

class TinyClassifier(nn.Module):
    def __init__(self, d_in, d_hidden, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(d_hidden, n_classes))
    def forward(self, x):
        return self.net(x)                 # raw logits, no softmax here

model = TinyClassifier(4, 8, 3)
loss_fn = nn.CrossEntropyLoss()           # takes logits + integer class ids
opt = torch.optim.SGD(model.parameters(), lr=0.1)
x, y = torch.randn(16, 4), torch.randint(0, 3, (16,))
for step in range(100):
    model.train()
    opt.zero_grad()
    loss = loss_fn(model(x), y)
    loss.backward()
    opt.step()
model.eval()
with torch.no_grad():
    pred = model(x).argmax(dim=-1)
```
*(Written for these notes; not executed in the authoring environment because PyTorch was not installed there. Test it before relying on it.)* `CrossEntropyLoss` applies log-softmax internally, so do not add a softmax layer before it. [S93]

## Commonly confused
- Probability 0 vs. perplexity 0 (the latter would mean certainty; zero probability gives infinite perplexity).
- Polysemy (related senses) vs. homonymy (unrelated senses).
- Hyponym (narrower) vs. hypernym (broader); meronym (part) vs. holonym (whole).
- Gradient descent vs. backpropagation.
- Perplexity (lower is better) vs. probability (higher is better).
- Interpolation (always mixes orders) vs. back-off (falls back only on zero counts).
- Convolution equivariance vs. pooling invariance.

## Self-check (free response)
1. In the toy corpus above, compute P(`<s>` you drink tea `</s>`). *Answer: 1/3 x 1 x 2/3 x 1 = 2/9 = 0.222.*
2. Why can perplexity be infinite for an unsmoothed bigram model? *Answer: one unseen bigram makes the sentence probability 0, and 0^(-1/N) diverges.*
3. Name one reason tanh is still affected by vanishing gradients despite its larger maximum derivative. *Answer: it saturates for large |x|, where its derivative approaches 0.*
4. Interpolation with lambda2 = 0.6, P_bigram = 0.4, P_unigram = 0.05: probability? *Answer: 0.6x0.4 + 0.4x0.05 = 0.26.*
5. Input 28x28, kernel 3x3, stride 1, no padding: output size? *Answer: 26x26.*
6. Perceptron with w = [1, 1], b = -1.5, input [1, 1], label -1: update with eta = 1? *Answer: z = 0.5 > 0, predicted +1, wrong; w = [0, 0], b = -2.5.*
