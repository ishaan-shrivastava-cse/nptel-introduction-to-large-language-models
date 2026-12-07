# 10 - Responsible LLMs: bias, toxicity and hallucination

**Official syllabus mapping:** Week 12 is Responsible LLMs and the concluding expert-panel discussion. The course abstract also names hallucination, bias and ethical considerations as course themes. The current public week-by-week outline does not list GPT-4, Llama 3, Claude 3, Mistral or Gemini as separate Week 12 line items. See `../docs/course-coverage-matrix.md`.

> Optional context: section 0 summarises popular model families. These facts are **not yet checked against the primary developer documents** (S84-S89 are VERIFY in `../SOURCES.md`) and change quickly. Do not spend last-minute revision time memorising version-specific model details unless they were emphasised in your lectures.

## 0. Optional context: popular model families (not a Week 12 checklist)
**Shared recipe**: large-scale next-token pre-training of a Transformer, followed by instruction tuning and preference-based alignment (see note 06), usually with a safety-evaluation stage. The differences are mainly in scale, data, openness, modality, and architectural efficiency tricks. [S27]

| Model family | Developer | Reported architecture / features (course level) | Openness |
|---|---|---|---|
| GPT-4 | OpenAI | Transformer-style model pre-trained to predict the next token and post-trained with RLHF; accepts image and text input, produces text; the technical report does **not** disclose architecture details such as model size [S84] | closed (API) |
| Llama 3 | Meta | dense decoder-only Transformer released in several sizes (the paper reports 8B, 70B and 405B parameters), using techniques such as grouped-query attention [S85] | open weights under a licence |
| Claude 3 | Anthropic | family of three models (Haiku, Sonnet, Opus, ordered by capability/cost) accepting text and images; architecture details are not publicly disclosed [S86] | closed (API) |
| Mistral / Mixtral | Mistral AI | Mistral 7B: decoder-only Transformer using grouped-query attention and sliding-window attention; Mixtral 8x7B: sparse mixture of experts [S87] [S88] | open weights for these models |
| Gemini | Google DeepMind | family (Ultra, Pro, Nano) designed as natively multimodal Transformer decoders handling text, images, audio and video [S89] | closed (API); smaller models for devices |

Concepts worth understanding (with toy numbers):
- **Grouped-query attention (GQA)**: several query heads share one key/value head, shrinking the key-value cache. Toy: 32 query heads with 8 KV heads -> KV cache **4x smaller** than standard multi-head attention (32/8).
- **Sliding-window attention**: each token attends only to the previous W tokens (stacked layers still propagate information further), reducing attention cost for long inputs.
- **Mixture of experts (MoE)**: each layer has several feed-forward "experts" and a router picks a few per token. Toy: 8 experts, 2 chosen per token -> only **2/8 = 25%** of the expert parameters are active for any one token, although all must be stored.
- **Multimodality**: image/audio encoders feed embeddings into the same Transformer as text.
Do not memorise parameter counts or benchmark numbers from this note; they date quickly and were not verified here.


## Responsible and ethical NLP
"Responsible" is broader than bias mitigation: fairness, explainability, robustness, privacy and security are all part of it. Accuracy on standard benchmarks does not imply fairness. [S62]

## 1. Where bias comes from (Week 12: responsible LLMs)
- Skewed or unrepresentative training data (topics, demographics).
- Temporal effects: old corpora encode outdated norms and facts.
- Language and culture: high-resource languages (HRL) dominate; low-resource languages (LRL) are under-represented and typically served worse, with weaker cultural nuance. [S61]

## 2. Measuring bias
**Regard**: a classifier-derived label of the attitude (positive/negative/neutral) expressed towards a demographic group in generated text. [S58]

**StereoSet** (Context Association Test) reports: [S57]
- lms: percentage of cases where the model prefers a meaningful over a meaningless association.
- ss: percentage of cases where it prefers the stereotypical over the anti-stereotypical association; **50 is ideal**.
- icat = lms x min(ss, 100 - ss) / 50 (the StereoSet paper's Section 2.2 defines this formula; see VERIFIED source S57 in `../SOURCES.md`).

Worked examples (toy):
- lms = 75, ss = 40 -> min(40, 60) = 40 -> icat = 75 x 40/50 = **60**. (ss below 50 is also penalised: it signals systematic anti-stereotype preference.)
- lms = 90, ss = 50 -> icat = **90**. Highest possible icat (100) needs lms = 100 and ss = 50.
Limitation: benchmark validity has been questioned (see Blodgett et al. 2021, VERIFY link in SOURCES). Treat scores as one signal, not a certificate of fairness.

## 3. Mitigation ideas
- **Counterfactual data augmentation**: swap demographic terms (e.g. "he is a nurse" -> "she is a nurse") to balance training data. [S60]
- **Prompt-level or trigger-based control**: short learned or hand-written prefixes that steer generations (Wallace et al. introduced "universal adversarial triggers" for attacks; related work studies prefixes to control bias; VERIFY which your course uses). [S59]
- **In-context safety demonstrations**: retrieve similar safe examples and place them in the prompt; no weight updates, and no majority voting (that is self-consistency).
- Data curation, evaluation across languages and groups, red-teaming, documentation.

## 4. Toxicity (Week 12: responsible LLMs)
**Toxic language** is rude, hateful or harassing text likely to drive people away from a conversation. Language models can **degenerate** into toxic output even from innocuous prompts, because training text from the web contains toxicity; benchmarks such as RealToxicityPrompts study this. [S107]
- Measurement: run generations through a toxicity classifier and report the fraction (or probability) of toxic outputs over many prompts; classifiers have their own biases.
- Mitigation layers: filter training data; fine-tune on curated or safety data; steer decoding; apply preference alignment (note 06); add input/output moderation.
- Trade-off: aggressive filtering can remove legitimate text, including text by or about minority groups and reclaimed or dialect language, so detoxification can itself worsen representation. [S108]
- Toy trade-off: a filter that removes 90% of toxic documents but also 8% of benign ones from a 1,000,000-document corpus with 50,000 toxic ones removes 45,000 toxic and 76,000 benign documents; more benign than toxic text is lost. (Numbers invented for illustration.)

## 5. Ethical challenges
Beyond bias and toxicity, commonly discussed challenges include: [S62] [S111]
- **Privacy and memorisation**: models can reproduce rare training sequences. [S109]
- **Misinformation and misuse** (dual use): fluent text lowers the cost of deception.
- **Transparency and accountability**: undisclosed data and architectures make auditing hard.
- **Environmental and economic cost** of training large models. [S110]
- **Unequal access and language coverage** (HRL vs LRL), and intellectual-property and labour questions around training data.
- **Over-reliance**: users treating fluent output as authoritative.

## 6. Hallucination and responsible LLM use (course outline theme)
**Hallucination**: generated content that is fluent but unfaithful to a given source (**intrinsic**: contradicts the source) or not verifiable from the source / not factual (**extrinsic**). [S90]
- Toy: source says "The meeting is on Tuesday." Output "The meeting is on Thursday" -> intrinsic. Output "The meeting will be catered" -> extrinsic (the source does not say).
- Plausible causes: noisy training data, gaps in parametric knowledge, decoding randomness, and training objectives that reward fluency over truthfulness. [S90]
- Mitigations: retrieval grounding with citations (note 07; reduces but does not remove the problem), better data and alignment, abstention when unsure, verification steps, and human review in high-stakes settings.
- Why it matters for responsible use: hallucinations delivered confidently can mislead users in health, legal or financial contexts; a responsible deployment communicates uncertainty and keeps humans accountable.

## 7. Wrap-up map of the course (author's synthesis, not an official slide)
Text and tokens (notes 01-02) -> sequence models and decoding (03) -> Transformer (04) -> pre-trained families (05) -> prompting and alignment (06) -> knowledge graphs (08; Weeks 9 and 11) -> PEFT, compression and interpretability (09; Week 10) -> responsible LLMs (10; Week 12). Note 07 is an optional retrieval/RAG extension.

## Commonly confused
- Regard (label of attitude toward a group) vs. toxicity (harmfulness of text).
- ss = 50 (ideal) vs. ss = 100 (always stereotypical) vs. ss = 0 (always anti-stereotypical).
- Bias mitigation (one component) vs. responsible AI (fairness + explainability + robustness + privacy + security).
- Bias (systematic unfair associations) vs. toxicity (harmful language) vs. hallucination (unfaithful or false content): related but distinct.
- Open weights vs open source vs API-only access.

## Self-check
1. lms = 70, ss = 60: icat? *Answer: 70 x 40/50 = 56.*
2. Name two sources of language-model bias. *Answer: skewed data; HRL dominance (or temporal drift).*
3. Name two efficiency techniques used in the Mistral family. *Answer: grouped-query attention and sliding-window attention (Mistral 7B); sparse mixture of experts (Mixtral).*
4. Distinguish intrinsic and extrinsic hallucination. *Answer: contradicts the source vs. unverifiable from the source.*
5. Why can aggressive toxicity filtering be harmful? *Answer: it may remove benign text, including minority-group language, skewing coverage.*
