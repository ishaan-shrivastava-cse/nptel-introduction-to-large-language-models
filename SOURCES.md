# Sources and verification status

**Verification protocol.** A source counts as **VERIFIED** only if its actual text (abstract page, paper text or documentation) was opened and the specific claim listed in the 'Claim' column was found there. An HTTP success or a search hit alone is not verification. Dates are in ISO format. **VERIFY** = not yet checked: identifiers and URLs were recalled from memory and the cited claim is unconfirmed. **UNRESOLVED** = partly checked, see the note.

Totals in this revision: **10 VERIFIED** (S08, S30, S57, S68-S73, S112), **0 UNRESOLVED**, and **98 VERIFY**. There are 108 listed sources in total; most claims remain unchecked. Treat every VERIFY row as an unchecked citation. IDs S65, S83, S97, S101 are intentionally unused.

| ID | Source | Exact URL | Claim supported (as used in the notes) | Status | Verified on | Evidence / note |
|---|---|---|---|---|---|---|
| S01 | Jurafsky & Martin, Speech and Language Processing (3rd ed. draft) | https://web.stanford.edu/~jurafsky/slp3/ | n-gram LMs, perplexity, smoothing, embeddings, RNN/LSTM/attention/Transformer background | VERIFY |  |  |
| S02 | Goodfellow, Bengio & Courville, Deep Learning | https://www.deeplearningbook.org/ | backpropagation, activation saturation, L1/L2 regularisation, XOR motivation for hidden layers | VERIFY |  |  |
| S03 | Mikolov et al., Efficient Estimation of Word Representations in Vector Space (2013) | https://arxiv.org/abs/1301.3781 | CBOW and skip-gram | VERIFY |  |  |
| S04 | Mikolov et al., Distributed Representations of Words and Phrases... (2013) | https://arxiv.org/abs/1310.4546 | negative sampling | VERIFY |  |  |
| S05 | Bojanowski et al., Enriching Word Vectors with Subword Information (2017) | https://arxiv.org/abs/1607.04606 | FastText character n-gram vectors, OOV handling | VERIFY |  |  |
| S06 | Pennington et al., GloVe (2014) | https://nlp.stanford.edu/pubs/glove.pdf | global co-occurrence based embeddings | VERIFY |  |  |
| S07 | Sennrich et al., Neural Machine Translation of Rare Words with Subword Units (2016) | https://arxiv.org/abs/1508.07909 | BPE for subword vocabularies | VERIFY |  |  |
| S08 | Hugging Face LLM Course, tokenizer chapters (BPE, WordPiece) | https://huggingface.co/docs/course/en/chapter6/6 | WordPiece pair score freq(AB)/(freq(A)*freq(B)); BPE frequency rule | VERIFIED | 2026-12-05 | Opened the Hugging Face tokenizer chapter; it states the WordPiece pair score and contrasts it with BPE frequent-pair merging. |
| S09 | Wu et al., Google's Neural Machine Translation System (2016) | https://arxiv.org/abs/1609.08144 | wordpiece models in production NMT (implementation details) | VERIFY |  |  |
| S10 | Colah, Understanding LSTM Networks (educational); Hochreiter & Schmidhuber 1997 (original) | https://colah.github.io/posts/2015-08-Understanding-LSTMs/ | LSTM gates, cell state, h_t = o * tanh(c_t) | VERIFY |  |  |
| S11 | Cho et al., Learning Phrase Representations using RNN Encoder-Decoder (2014) | https://arxiv.org/abs/1406.1078 | GRU with update/reset gates | VERIFY |  |  |
| S12 | Pascanu et al., On the difficulty of training recurrent neural networks (2013) | https://arxiv.org/abs/1211.5063 | vanishing/exploding gradients and Jacobian norm conditions | VERIFY |  |  |
| S13 | Sutskever et al., Sequence to Sequence Learning with Neural Networks (2014) | https://arxiv.org/abs/1409.3215 | encoder-decoder with fixed-length vector | VERIFY |  |  |
| S14 | Bahdanau et al., Neural Machine Translation by Jointly Learning to Align and Translate (2015) | https://arxiv.org/abs/1409.0473 | attention removes the fixed-vector bottleneck | VERIFY |  |  |
| S15 | Holtzman et al., The Curious Case of Neural Text Degeneration (2020) | https://arxiv.org/abs/1904.09751 | nucleus (top-p) sampling vs top-k | VERIFY |  |  |
| S16 | Vaswani et al., Attention Is All You Need (2017) | https://arxiv.org/abs/1706.03762 | scaled dot-product attention, sqrt(d_k) scaling, multi-head, sinusoidal PE, masking, cross-attention | VERIFY |  |  |
| S17 | Ba et al., Layer Normalization (2016); Xiong et al., On Layer Normalization in the Transformer Architecture (2020) | https://arxiv.org/abs/1607.06450 ; https://arxiv.org/abs/2002.04745 | LayerNorm per sample; pre-LN vs post-LN | VERIFY |  |  |
| S18 | Su et al., RoFormer: Enhanced Transformer with Rotary Position Embedding (2021) | https://arxiv.org/abs/2104.09864 | RoPE rotates Q/K; relative-position dependence | VERIFY |  |  |
| S19 | Peters et al., Deep contextualized word representations (ELMo, 2018) | https://arxiv.org/abs/1802.05365 | biLSTM + char-CNN, layer-weighted combination (s_j, gamma) | VERIFY |  |  |
| S20 | Devlin et al., BERT (2019) | https://arxiv.org/abs/1810.04805 | MLM (15% masking, 80/10/10) and NSP | VERIFY |  |  |
| S21 | Liu et al., RoBERTa (2019) | https://arxiv.org/abs/1907.11692 | NSP removed without loss | VERIFY |  |  |
| S22 | Radford et al., Language Models are Unsupervised Multitask Learners (GPT-2, 2019) | https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf | pre-LN placement, 1024 context, 50,257 byte-level BPE vocabulary | VERIFY |  |  |
| S23 | Lewis et al., BART (2020) | https://arxiv.org/abs/1910.13461 | denoising encoder-decoder; noising functions | VERIFY |  |  |
| S24 | Raffel et al., Exploring the Limits of Transfer Learning with T5 (2020) | https://arxiv.org/abs/1910.10683 | span corruption with sentinels, C4, text-to-text | VERIFY |  |  |
| S25 | Wei et al., Chain-of-Thought Prompting (2022) | https://arxiv.org/abs/2201.11903 | CoT prompting | VERIFY |  |  |
| S26 | Yao et al., Tree of Thoughts (2023) | https://arxiv.org/abs/2305.10601 | branching deliberate search with backtracking at inference time | VERIFY |  |  |
| S27 | Ouyang et al., Training language models to follow instructions with human feedback (2022) | https://arxiv.org/abs/2203.02155 | SFT -> reward model -> PPO with KL penalty | VERIFY |  |  |
| S28 | Schulman et al., Proximal Policy Optimization Algorithms (2017) | https://arxiv.org/abs/1707.06347 | clipped surrogate objective | VERIFY |  |  |
| S29 | Stiennon et al., Learning to summarize from human feedback (2020) | https://arxiv.org/abs/2009.01325 | preference-pair reward model (Bradley-Terry style) | VERIFY |  |  |
| S30 | Chatterjee et al., POSIX: A Prompt Sensitivity Index For LLMs (EMNLP Findings 2024) | https://arxiv.org/abs/2410.02185; https://aclanthology.org/2024.findings-emnlp.852 | POSIX measures prompt sensitivity via change in response likelihood; scale/instruction tuning do not necessarily reduce it; few-shot exemplars do | VERIFIED (abstract/intro text; full paper not read) | 2026-12-05 | Checked: POSIX measures prompt sensitivity (change in response likelihood), scaling/instruction tuning do not necessarily reduce it, few-shot exemplars reduce it. Not a latency measure. |
| S31 | Chen & Goodman, An Empirical Study of Smoothing Techniques for Language Modeling (1996) | https://arxiv.org/abs/cmp-lg/9606011 | Kneser-Ney and other smoothing methods | VERIFY |  |  |
| S32 | Bordes et al., Translating Embeddings for Modeling Multi-relational Data (TransE, 2013) | https://papers.nips.cc/paper/2013/hash/1cecc7a77928ca8133fa24680a88d2f9-Abstract.html | translation model; raw vs filtered evaluation | VERIFY |  |  |
| S33 | Yang et al., Embedding Entities and Relations for Learning and Inference in KBs (DistMult, 2015) | https://arxiv.org/abs/1412.6575 | diagonal bilinear model | VERIFY |  |  |
| S34 | Trouillon et al., Complex Embeddings for Simple Link Prediction (ComplEx, 2016) | https://arxiv.org/abs/1606.06357 | Hermitian dot product, asymmetry | VERIFY |  |  |
| S35 | Kazemi & Poole, SimplE (2018) | https://arxiv.org/abs/1802.04868 | two embeddings per entity, inverse relations | VERIFY |  |  |
| S36 | Sun et al., RotatE (2019) | https://arxiv.org/abs/1902.10197 | relation as rotation; symmetry when phases are 0 or pi | VERIFY |  |  |
| S37 | Nickel et al., A Three-Way Model for Collective Learning on Multi-Relational Data (RESCAL, ICML 2011) | https://icml.cc/2011/papers/438_icmlpaper.pdf | full bilinear relation matrices | VERIFY |  |  |
| S38 | Dong et al., Knowledge Vault (KDD 2014) | https://research.google/pubs/knowledge-vault-a-web-scale-approach-to-probabilistic-knowledge-fusion/ | local closed-world assumption | VERIFY |  |  |
| S39 | Nickel & Kiela, Poincare Embeddings for Learning Hierarchical Representations (2017) | https://arxiv.org/abs/1705.08039 | Poincare ball distance, hierarchy embedding | VERIFY |  |  |
| S40 | Vendrov et al., Order-Embeddings of Images and Language (2016) | https://arxiv.org/abs/1511.06361 | partial-order (coordinate-wise) embeddings | VERIFY |  |  |
| S41 | Vilnis et al., Probabilistic Embedding of Knowledge Graphs with Box Lattice Measures (2018) | https://arxiv.org/abs/1805.06627 | box embeddings with finite volume | VERIFY |  |  |
| S42 | Ganea et al., Hyperbolic Entailment Cones (2018) | https://arxiv.org/abs/1804.01882 | entailment cones in hyperbolic space | VERIFY |  |  |
| S43 | Hu et al., LoRA (2021) | https://arxiv.org/abs/2106.09685 | W+BA, r(d+k) parameters, init, mergeable | VERIFY |  |  |
| S44 | Li & Liang, Prefix-Tuning (2021) | https://arxiv.org/abs/2101.00190 | trainable prefixes at every layer | VERIFY |  |  |
| S45 | Lester et al., The Power of Scale for Parameter-Efficient Prompt Tuning (2021) | https://arxiv.org/abs/2104.08691 | soft prompts at input | VERIFY |  |  |
| S46 | Houlsby et al., Parameter-Efficient Transfer Learning for NLP (2019) | https://arxiv.org/abs/1902.00751 | bottleneck adapters | VERIFY |  |  |
| S47 | Dettmers et al., QLoRA (2023) | https://arxiv.org/abs/2305.14314 | 4-bit NormalFloat, double quantisation, paged optimisers | VERIFY |  |  |
| S48 | Valipour et al., DyLoRA (2023) | https://arxiv.org/abs/2210.07558 | training LoRA over a range of ranks | VERIFY |  |  |
| S49 | Zhang et al., AdaLoRA (2023) | https://arxiv.org/abs/2303.10512 | importance-based rank budget allocation | VERIFY |  |  |
| S50 | Jacob et al., Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference (2018) | https://arxiv.org/abs/1712.05877 | quantisation-aware training; PTQ vs QAT | VERIFY |  |  |
| S51 | Han et al., Learning both Weights and Connections for Efficient Neural Networks (2015) | https://arxiv.org/abs/1506.02626 | magnitude (unstructured) pruning | VERIFY |  |  |
| S52 | Mishra et al., Accelerating Sparse Deep Neural Networks (2021) | https://arxiv.org/abs/2104.08378 | 2:4 structured sparsity hardware support | VERIFY |  |  |
| S53 | Hinton et al., Distilling the Knowledge in a Neural Network (2015) | https://arxiv.org/abs/1503.02531 | teacher-student distillation | VERIFY |  |  |
| S54 | Kim & Rush, Sequence-Level Knowledge Distillation (2016) | https://arxiv.org/abs/1606.07947 | sequence-level distillation | VERIFY |  |  |
| S55 | Elhage et al., A Mathematical Framework for Transformer Circuits (2021) | https://transformer-circuits.pub/2021/framework/index.html | residual stream, QK and OV circuits | VERIFY |  |  |
| S56 | Olsson et al., In-context Learning and Induction Heads (2022) | https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html | induction heads | VERIFY |  |  |
| S57 | Nadeem et al., StereoSet (ACL 2021) | https://arxiv.org/abs/2004.09456; https://aclanthology.org/2021.acl-long.416/ | LMS, SS, ICAT = LMS × min(SS, 100−SS)/50; ideal SS = 50 | VERIFIED | 2026-12-05 | Opened the ACL Anthology paper; Section 2.2 defines LMS, SS and ICAT and identifies SS = 50 as the ideal balance. |
| S58 | Sheng et al., The Woman Worked as a Babysitter (2019) | https://arxiv.org/abs/1909.01326 | regard as a measure of attitude toward a group | VERIFY |  |  |
| S59 | Wallace et al., Universal Adversarial Triggers for Attacking and Analyzing NLP (2019) | https://arxiv.org/abs/1908.07125 | adversarial trigger prefixes | VERIFY |  |  |
| S60 | Lu et al., Gender Bias in Neural Natural Language Processing (2018/2020) | https://arxiv.org/abs/1807.11714 | counterfactual data augmentation | VERIFY |  |  |
| S61 | Blodgett et al., Language (Technology) is Power (2020); Stereotyping Norwegian Salmon (ACL 2021) | https://arxiv.org/abs/2005.14050 ; https://aclanthology.org/2021.acl-long.81/ | bias measurement critiques and validity concerns | VERIFY |  |  |
| S62 | Weidinger et al., Ethical and social risks of harm from Language Models (2021) | https://arxiv.org/abs/2112.04359 | responsible-LLM risk taxonomy | VERIFY |  |  |
| S63 | NumPy documentation: numpy.einsum | https://numpy.org/doc/stable/reference/generated/numpy.einsum.html | einsum summation semantics | VERIFY |  |  |
| S64 | Paper on weighting prompt tokens in the instruction-tuning loss (listed on the ACL Anthology author page for Sumit Bhatia; exact title/URL not captured) | https://aclanthology.org/people/sumit-bhatia | response-only loss is a recipe choice; prompt-token weighting can change results | VERIFY (find exact title and link) |  |  |
| S66 | Jean et al., On Using Very Large Target Vocabulary for NMT (2015) | https://arxiv.org/abs/1412.2007 | sampled softmax over candidate subsets | VERIFY |  |  |
| S67 | Srivastava et al., Dropout (JMLR 2014) | https://jmlr.org/papers/v15/srivastava14a.html | dropout in training, disabled at test time | VERIFY |  |  |
| S68 | Lewis et al., Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (NeurIPS 2020) | https://arxiv.org/abs/2005.11401 | pre-trained seq2seq generator + dense Wikipedia index via DPR bi-encoder and MIPS; latent-document marginalisation top-K; RAG-Sequence vs RAG-Token; joint fine-tuning; replacing the index updates knowledge; more specific/diverse/factual generation than a parametric-only baseline on generation tasks; hallucination and provenance motivation | VERIFIED | 2026-12-05 | arXiv abstract page and full-text snippets read via search |
| S69 | Guu et al., REALM: Retrieval-Augmented Language Model Pre-Training (ICML 2020) | https://arxiv.org/abs/2002.08909 ; https://proceedings.mlr.press/v119/guu20a.html | latent knowledge retriever pre-trained with masked language modelling, backpropagating through retrieval over millions of documents; retrievals that improve LM prediction are rewarded; evaluated on open-domain QA | VERIFIED | 2026-12-05 | abstract and introduction text read |
| S70 | Izacard & Grave, Leveraging Passage Retrieval with Generative Models for Open Domain QA (EACL 2021) | https://arxiv.org/abs/2007.01282 ; https://aclanthology.org/2021.eacl-main.74.pdf | passages encoded independently with the question; decoder attends to the concatenation (fusion in the decoder); performance improves with more passages up to about one hundred | VERIFIED | 2026-12-05 | method section and abstract text read |
| S71 | Bertsch et al., Unlimiformer (NeurIPS 2023) | https://arxiv.org/abs/2305.01625 | kNN index over encoder hidden states; each cross-attention head in each decoder layer retrieves top-k keys; no added weights; usable without further training | VERIFIED | 2026-12-05 | abstract and intro text read |
| S72 | Saxena et al., Improving Multi-hop QA over Knowledge Graphs using KB Embeddings (ACL 2020) | https://aclanthology.org/2020.acl-main.412/ | first method to use KG embeddings for multi-hop KGQA; effective on sparse KGs; relaxes the pre-specified-neighbourhood answer constraint | VERIFIED (core claims); sub-claim 'scores candidates with pretrained entity embeddings and a question embedding' seen only in a secondary paper (arXiv 2110.15622 via ar5iv) | 2026-12-05 | abstract and intro text read; sub-claim from secondary source |
| S73 | Gu et al., Beyond I.I.D.: Three Levels of Generalization for QA on Knowledge Bases (WWW 2021) | https://arxiv.org/abs/2011.07743 | GrailQA: 64,331 questions with answers and logical forms; i.i.d., compositional and zero-shot evaluation; BERT-based model; role of pretrained contextual embeddings | VERIFIED | 2026-12-05 | abstract and concluding remarks read |
| S74 | Miller et al., Key-Value Memory Networks for Directly Reading Documents (2016) | https://arxiv.org/abs/1606.03126 | key addressing / value reading memory for QA | VERIFY |  |  |
| S75 | Vinyals et al., Pointer Networks (2015) | https://arxiv.org/abs/1506.03134 | output as attention over input positions | VERIFY |  |  |
| S76 | Yang et al., HotpotQA (EMNLP 2018) | https://arxiv.org/abs/1809.09600 | multi-hop QA dataset with supporting facts | VERIFY |  |  |
| S77 | Karpukhin et al., Dense Passage Retrieval for Open-Domain QA (2020) | https://arxiv.org/abs/2004.04906 | bi-encoder dense retriever with dot product | VERIFY (original not opened; the bi-encoder description was seen inside S68) |  |  |
| S78 | Rajpurkar et al., SQuAD (2016) | https://arxiv.org/abs/1606.05250 | span-extraction reading comprehension | VERIFY |  |  |
| S79 | Schlichtkrull et al., Modeling Relational Data with Graph Convolutional Networks (R-GCN, 2018) | https://arxiv.org/abs/1703.06103 | relation-specific message passing; encoder paired with a DistMult decoder for link prediction | VERIFY |  |  |
| S80 | Xu et al., How Powerful are Graph Neural Networks? (2019) | https://arxiv.org/abs/1810.00826 | message-passing GNN expressiveness bounded by 1-WL | VERIFY |  |  |
| S81 | Kipf & Welling, Semi-Supervised Classification with GCNs (2017) | https://arxiv.org/abs/1609.02907 | graph convolutional networks | VERIFY |  |  |
| S82 | Chen et al., Multilingual Knowledge Graph Embeddings for Cross-lingual Knowledge Alignment (MTransE, 2017) | https://arxiv.org/abs/1611.03954 | embedding-based cross-lingual entity alignment with seed pairs | VERIFY |  |  |
| S84 | OpenAI, GPT-4 Technical Report (2023) | https://arxiv.org/abs/2303.08774 | Transformer-style next-token pre-training, RLHF post-training, image+text input, undisclosed architecture details | VERIFY |  |  |
| S85 | Llama Team, The Llama 3 Herd of Models (2024) | https://arxiv.org/abs/2407.21783 | dense Transformer family (8B/70B/405B), GQA, open weights | VERIFY |  |  |
| S86 | Anthropic, Claude 3 family announcement / model card | https://www.anthropic.com/news/claude-3-family | Haiku/Sonnet/Opus tiers; text and image input | VERIFY (exact URL not opened) |  |  |
| S87 | Jiang et al., Mistral 7B (2023) | https://arxiv.org/abs/2310.06825 | grouped-query attention and sliding-window attention | VERIFY |  |  |
| S88 | Jiang et al., Mixtral of Experts (2024) | https://arxiv.org/abs/2401.04088 | sparse mixture of experts, top-2 routing | VERIFY |  |  |
| S89 | Gemini Team, Gemini: A Family of Highly Capable Multimodal Models (2023) | https://arxiv.org/abs/2312.11805 | Ultra/Pro/Nano family; natively multimodal | VERIFY |  |  |
| S90 | Ji et al., Survey of Hallucination in Natural Language Generation (2023) | https://arxiv.org/abs/2202.03629 | intrinsic vs extrinsic hallucination; causes and mitigations | VERIFY |  |  |
| S91 | Liu et al., Pre-train, Prompt, and Predict (2021) | https://arxiv.org/abs/2107.13586 | prompt templates, cloze/prefix prompts, answer mapping | VERIFY |  |  |
| S92 | Wang et al., Self-Consistency Improves Chain of Thought Reasoning (2022) | https://arxiv.org/abs/2203.11171 | sample multiple reasoning paths, majority answer | VERIFY |  |  |
| S93 | PyTorch documentation | https://pytorch.org/docs/stable/ | autograd, nn.Module, CrossEntropyLoss (logits in), LayerNorm, masked_fill | VERIFY |  |  |
| S94 | Hugging Face Transformers documentation | https://huggingface.co/docs/transformers | AutoTokenizer, AutoModel, pipeline, generate, Trainer | VERIFY |  |  |
| S95 | Zhang et al., Dive into Deep Learning, CNN chapters | https://d2l.ai/chapter_convolutional-neural-networks/ | cross-correlation in practice, weight sharing, pooling | VERIFY |  |  |
| S96 | Stanford CS231n, Convolutional Networks notes | https://cs231n.github.io/convolutional-networks/ | output-size formula and parameter counts | VERIFY |  |  |
| S98 | Kim, Convolutional Neural Networks for Sentence Classification (2014) | https://arxiv.org/abs/1408.5882 | text CNN with n-gram filters and max-over-time pooling | VERIFY |  |  |
| S99 | Vajjala et al., Practical Natural Language Processing (O'Reilly, 2020) | (book; no URL) | generic NLP pipeline stages | VERIFY (book not opened) |  |  |
| S100 | Bengio et al., A Neural Probabilistic Language Model (JMLR 2003) | https://www.jmlr.org/papers/v3/bengio03a.html | fixed-window feed-forward neural LM | VERIFY |  |  |
| S102 | van den Oord et al., WaveNet (2016) | https://arxiv.org/abs/1609.03499 | dilated causal convolutions | VERIFY |  |  |
| S103 | Belinkov, Probing Classifiers: Promises, Shortcomings, and Advances (2022) | https://arxiv.org/abs/2102.12452 | probing and its limits | VERIFY |  |  |
| S104 | nostalgebraist, interpreting GPT: the logit lens (2020) | https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens | logit lens technique | VERIFY (URL recalled) |  |  |
| S105 | Meng et al., Locating and Editing Factual Associations in GPT (2022) | https://arxiv.org/abs/2202.05262 | causal tracing / activation patching | VERIFY |  |  |
| S106 | Jain & Wallace, Attention is not Explanation (2019) | https://arxiv.org/abs/1902.10186 | attention weights not reliable explanations | VERIFY |  |  |
| S107 | Gehman et al., RealToxicityPrompts (2020) | https://arxiv.org/abs/2009.11462 | toxic degeneration from innocuous prompts | VERIFY |  |  |
| S108 | Welbl et al., Challenges in Detoxifying Language Models (2021) | https://arxiv.org/abs/2109.07445 | detoxification trade-offs, effects on marginalised-group text | VERIFY |  |  |
| S109 | Carlini et al., Extracting Training Data from Large Language Models (2021) | https://arxiv.org/abs/2012.07805 | memorisation and extraction | VERIFY |  |  |
| S110 | Strubell et al., Energy and Policy Considerations for Deep Learning in NLP (2019) | https://arxiv.org/abs/1906.02243 | training energy cost | VERIFY |  |  |
| S111 | Bender et al., On the Dangers of Stochastic Parrots (FAccT 2021) | https://dl.acm.org/doi/10.1145/3442188.3445922 | risks: environmental cost, data, bias | VERIFY |  |  |
| S112 | Dasgupta et al., HyTE: Hyperplane-based Temporally aware Knowledge Graph Embedding (EMNLP 2018) | https://aclanthology.org/D18-1225/ | Temporal KG facts can include validity intervals; HyTE associates timestamps with hyperplanes and projects KG representations into time-specific spaces | VERIFIED | 2026-12-05 | Opened the ACL Anthology abstract and paper text; it describes temporally scoped quadruples and timestamp-specific hyperplanes. |

## Link-check helper
`python3 docs/check_links.py` (run with internet access) prints the HTTP status of every URL in this file. A working link is necessary but **not** sufficient: open the source and read the claim before marking it VERIFIED.
