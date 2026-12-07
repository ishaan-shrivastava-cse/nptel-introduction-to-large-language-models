# 06 - Prompting and alignment

**Official syllabus week covered:** Week 8 (instruction tuning; prompt-based learning; advanced prompting techniques and prompt sensitivity; alignment with human feedback / RLHF). See `../docs/course-coverage-matrix.md`.

## 1. Prompting (no weight updates)
Zero-shot, few-shot and chain-of-thought (CoT) prompts change only the input; model weights stay fixed. CoT elicits intermediate reasoning steps in one chain. [S25] Tree-of-Thoughts (ToT) explores several candidate reasoning branches with evaluation and backtracking at **inference time**; it does not fine-tune the model. [S26]

## 1b. Prompt-based learning
Instead of adding a new task-specific classifier, **prompt-based learning** rewrites the task as text the pretrained model already handles. Two common forms: a **cloze prompt** (fill a blank in the middle, suited to masked LMs) and a **prefix prompt** (continue the text, suited to left-to-right LMs). A **template** wraps the input and a **verbalizer** maps label words to classes. [S91]
- Toy sentiment example: input "The soup was cold and bland." -> template "The soup was cold and bland. Overall it was [MASK]." -> the model scores candidate words; verbalizer: {"great" -> positive, "terrible" -> negative}. Whichever word gets higher probability decides the label.
- Few-shot prompting puts a few input-output demonstrations in the prompt; no weights change.
- Prompt wording can change results substantially, which motivates the prompt-sensitivity analysis in section 4.

**Self-consistency** (a common advanced-prompting extension of chain-of-thought; confirm it appears in the lectures): sample several reasoning chains and take the majority final answer. Toy: five samples end in 42, 42, 40, 42, 38 -> answer **42** (3 of 5). [S92]

## 2. Instruction tuning
Supervised fine-tuning (SFT) on (instruction, response) pairs updates the weights; no reward model is involved. Loss is **typically** computed on response tokens only, but this is a recipe choice: some work reports that also weighting prompt tokens can help (VERIFY details). [S27] [S64]

## 3. RLHF pipeline
1. SFT model.
2. Reward model trained on human preference pairs (preferred y_w vs. rejected y_l).
3. Policy optimisation (often PPO) against the reward with a KL penalty to a reference policy. [S27] [S29]

Bradley-Terry preference model: `P(y_w > y_l) = σ(r_w - r_l)`; training minimises `-log σ(r_w - r_l)`.
- Toy: r_w = 1.5, r_l = 0.5 -> P = σ(1.0) = **0.731**, loss = -log 0.731 = **0.313**. Equal rewards give P = 0.5.

KL-regularised objective: `max E[r(x,y)] - β KL(π || π_ref)`. The KL term keeps the policy near the reference and limits reward hacking (exploiting flaws in the reward model).
- Toy: reward 2.0, β = 0.1, KL estimate 3 -> penalised value 2.0 - 0.3 = **1.7**.

The reward need not be differentiable: policy-gradient methods use the log-derivative trick, and an **advantage** baseline reduces variance. [S28]

### PPO clipped objective
`L = min(ρ A, clip(ρ, 1-ε, 1+ε) A)` where ρ = π_new/π_old. With ε = 0.2:
| ρ | A | candidates ρA, clip·A | L |
|---|---|---|---|
| 1.5 | +2 | 3.0, 2.4 | **2.4** (capped: no extra credit above 1+ε) |
| 0.6 | -2 | -1.2, -1.6 | **-1.6** = A·max(ρ, 1-ε) |
| 1.5 | -2 | -3.0, -2.4 | **-3.0** (penalty kept) |
General forms: A>0 -> A·min(ρ, 1+ε); A<0 -> A·max(ρ, 1-ε). (Verified numerically over random inputs.) [S28]

## 4. Prompt sensitivity (POSIX)
POSIX is an index of how much a model's output likelihoods change under intent-preserving rewrites of a prompt (it captures relative change in response log-likelihood among other factors). It is about prompt sensitivity, **not latency**. The authors report that merely increasing parameter count or instruction tuning does not necessarily reduce sensitivity, whereas adding even one few-shot example usually reduces it markedly. [S30] (Checked against the paper's abstract and introduction on 2026-12-05; see `../SOURCES.md`.)

## Commonly confused
- Instruction tuning (supervised, no reward model) vs. RLHF (reward model + KL).
- CoT (one chain) vs. ToT (branching search); neither changes weights.
- Reward model loss sign: maximise log σ(r_w - r_l), i.e. minimise its negative.

## Self-check
1. r_w = 2, r_l = 0: preference probability? *Answer: σ(2) = 0.881.*
2. ρ = 0.7, A = -1, ε = 0.2: PPO-clip objective? *Answer: candidates -0.7 and -0.8; min = -0.8 = A·max(ρ, 0.8).*
