# 08 - Knowledge graphs: completion, scoring, hierarchies and time

**Official syllabus mapping:** Week 9 covers knowledge-graph representation, completion/evaluation, and translation/rotation models. Week 11 returns to knowledge graphs through multiplicative models, hierarchies, and temporal knowledge graphs. Sections 5-7 below (entity alignment, graph isomorphism, and GNN comparisons) are supplementary extensions, not listed as separate topics in the current public weekly outline. See `../docs/course-coverage-matrix.md`.

A knowledge graph (KG) stores facts as (subject, relation, object) triples. Because real KGs are incomplete, knowledge-graph completion (KGC) predicts plausible missing triples. Translation/rotation models are part of the Week 9 view; multiplicative models, hierarchy modelling, and temporal KGs extend the topic in Week 11.

## 0. Knowledge graph representation
- A KG is a set of **triples** (head, relation, tail) such as (Marie_Curie, field, Physics); entities are nodes, relations are typed directed edges. It can be seen as a labelled multigraph, or as a 3-way binary tensor X[h, r, t] = 1 when the fact is known. [S32]
- Typical storage forms: triple lists, RDF-style triples with URIs, or a property graph. An **ontology/schema** (types such as Person, Film; relation domains and ranges) constrains what triples make sense.
- Real KGs are **incomplete** and noisy, which motivates completion (sections 1–3) and time-aware modelling (section 5).
- Toy tensor view: 4 entities and 2 relations give 4x2x4 = 32 possible triples; a KG with 5 known triples fills 5 of those 32 cells (about 16%); real KGs are far sparser. (Factorisation example in section 3.)

## 1. Negatives and training signals (knowledge graph completion)
- **Local closed-world assumption (LCWA)**: for a known (s, r, o), treat (s, r, o') with unobserved o' as false. Convenient but **noisy**: an unseen triple may simply be missing. [S38]
- **Margin ranking (hinge) loss** with a higher-is-better score f: `L = max(0, m - f(pos) + f(neg))`. It is positive exactly when f(pos) < f(neg) + m.
  - Toy: m=1, f(pos)=3, f(neg)=2.5 -> L = 0.5 (margin violated). m=1, f(pos)=4, f(neg)=2 -> L = 0 (satisfied).
  - For distance-style models like TransE (lower is better) the roles of pos/neg flip; always state your convention. [S32]
- **Sampled softmax** approximates a full softmax over entities using a subset of candidates; the true object must be included in the candidate set. (VERIFY wording against a primary source.) [S66]

## 2. Evaluation metrics
For each test query rank the true entity among candidates. Toy ranks over 4 queries: [1, 3, 10, 2]
- Hits@1 = 1/4 = **0.25**; Hits@3 = 3/4 = **0.75**
- Reciprocal ranks: 1, 0.333, 0.1, 0.5 -> **MRR = 0.483**
**Filtered** evaluation removes other known-true triples from the candidate list before ranking, so the true answer's rank can only improve: filtered Hits@K and MRR are **at least** raw values, and mean rank is **at most** the raw mean rank. [S32]

## 3. Scoring models
| Model | Score f(s,r,o) | Key property |
|---|---|---|
| TransE | -‖s + r - o‖ (distance; smaller = better) | translation; cannot represent a non-trivial symmetric relation (needs 2r≈0, so r≈0 and s≈o) [S32] |
| DistMult | Σ_i s_i r_i o_i | diagonal relation matrix -> **always symmetric** [S33] |
| ComplEx | Re(Σ s_i r_i conj(o_i)) | conjugate breaks symmetry; real r reduces to DistMult [S34] |
| SimplE | average of (s,r,o) and (o,r⁻¹,s) | two embeddings per entity (head/tail) plus inverse relation [S35] |
| RotatE | -‖s ∘ r - o‖ with every r_i of modulus 1 | relation = rotation; compositions add angles; symmetric only when angles are 0 or π [S36] |
| RESCAL | sᵀ M_r o | full relation matrix; most expressive, most parameters [S37] |

### Worked examples (toy)
- TransE: s=[1,0], r=[1,2], o=[2,2]: s+r-o = [0,0], distance 0 (a perfect fit).
- DistMult: s=[2,1,3], r=[1,0,2], o=[0,4,1]: 2·1·0 + 1·0·4 + 3·2·1 = **6**. Swapping s and o gives the same 6: symmetric by construction.
- ComplEx (1-dimensional): s = 1+i, r = i, o = 2.
  - f(s,r,o) = Re((1+i)·i·2) = Re(2i - 2) = **-2**
  - f(o,r,s) = Re(2·i·conj(1+i)) = Re(2i(1-i)) = Re(2i + 2) = **+2**
  The two directions differ, so ComplEx can model asymmetric relations.
- Parameter count: |E| = 100,000 entities, |R| = 200 relations, d = 100. A dense |E|×|R|×|E| tensor has 2×10¹² entries; factorised embeddings use (|E|+|R|)·d = **10,020,000** numbers. (For DistMult-style models; matrix-based models like RESCAL use d² per relation.)

## 4. Hierarchies (Week 11: is-a relations)
Hierarchical relations are transitive and antisymmetric; Euclidean space crowds trees because the number of nodes grows exponentially with depth.
- **Hyperbolic / Poincaré ball**: volume grows exponentially with radius, so depth maps to radius; points must stay strictly inside the unit ball. Distance: `d(u,v) = arcosh(1 + 2‖u-v‖² / ((1-‖u‖²)(1-‖v‖²)))`. [S39]
  - Toy: u=(0.5,0), v=(0,0.5): d ≈ **1.681** (Euclidean 0.707). u=(0.9,0), v=(0,0.9): d ≈ **5.20** (Euclidean 1.27): distances blow up near the boundary, leaving room for many leaves.
  - Best suited to tree-like structure; it is not automatically better for general graphs.
- **Order embeddings**: x is-a y if x's coordinates dominate y's coordinate-wise; regions are unbounded cones (orthants) with no finite volume. [S40]
- **Box embeddings**: axis-aligned boxes have finite volume, which allows probabilistic interpretations and breadth of a category. [S41]
- Note: "cone" can also mean the hyperbolic entailment cones of Ganea et al. (VERIFY which one your course uses). [S42]

## 5. Temporal knowledge graphs (Week 11)
A static KG stores a fact as a triple `(head, relation, tail)`. A **temporal KG** adds when that fact is valid, often as a quadruple `(head, relation, tail, time)` or `(head, relation, tail, [start, end])`. This matters because a fact can be true in one period and false later. [S112]
- Example: `(Asha, worksFor, CompanyA, [2020, 2022])` and `(Asha, worksFor, CompanyB, [2023, 2026])`. A time-aware query for 2024 should return CompanyB, not CompanyA.
- A temporal KG model incorporates the timestamp or validity interval into entity/relation representations or scoring. **HyTE**, for example, associates timestamps with hyperplanes and projects KG representations into the corresponding time-specific space. [S112]
- Keep the task clear: static KGC predicts a missing entity/relation in a triple; temporal KGC also uses or predicts when the fact holds. The course outline names temporal KGs but does not specify a particular model, so treat HyTE as an illustrative research example, not a guaranteed lecture emphasis.

## 6. Supplementary: entity alignment (not listed as a separate weekly topic)
**Entity alignment** finds which entities in two KGs refer to the same real-world thing (e.g. a person in an English KG and in a Hindi KG). Typical signals: entity names/descriptions (text similarity) and **neighbourhood structure** (an entity's relations and neighbours). Embedding-based approaches learn vectors for both graphs and align entities that are close after mapping the two spaces together, supervised by a small set of known aligned pairs (seed alignment). [S82]
- Toy: KG-A entity "Rama" has neighbours {Ayodhya, Sita}; KG-B entity "Raam" has neighbours {Ayodhya, Seeta}; a name-spelling match plus one shared neighbour gives stronger evidence than either signal alone.
- Evaluation uses Hits@k and MRR over candidate counterparts, as in section 2 (e.g. Hits@1 = fraction of entities whose true counterpart is ranked first).

## 7. Supplementary: graph isomorphism and why it matters for graph neural networks
- Two graphs are **isomorphic** if a one-to-one relabelling of nodes maps edges of one exactly onto the other (same structure, different names). Alignment is different: alignment matches entities across *different but overlapping* KGs using attributes and structure; isomorphism asks for an exact structural identity and ignores names/attributes.
- Toy: the path graphs A-B-C and X-Y-Z are isomorphic (A->X, B->Y, C->Z); a triangle and a 3-node path are not (3 edges vs 2).
- No polynomial-time algorithm is known for general graph isomorphism, but efficient **heuristics** exist. The **1-dimensional Weisfeiler-Leman (1-WL)** colour-refinement test repeatedly recolours each node by the multiset of its neighbours' colours; different final colour histograms prove non-isomorphism, but equal histograms do not prove isomorphism. [S80]
- Relevance: standard message-passing GNNs cannot distinguish graphs that 1-WL cannot; this is a known limit of their expressive power. [S80]

## 8. Supplementary: graph neural networks vs neural KG inference
This distinction is not listed as a separate topic in the current public weekly outline. The table below is an optional technical comparison, not a claim about the lecture framing.
| | GNN (message passing) | Neural KG inference (embedding / scoring models) |
|---|---|---|
| Main idea | each node updates its vector from its neighbours' vectors over several layers (e.g. GCN; R-GCN adds relation-specific weights) [S79] [S81] | learn embeddings for entities and relations and score a triple with a function such as TransE, DistMult, ComplEx, RotatE (section 3) |
| Input | graph structure plus node features | the triples themselves, usually no node features |
| Output | node/graph representations, usable for classification, link prediction | a plausibility score per triple, ranked for completion |
| Inductive power | can use features of unseen nodes in many designs | classic models are **transductive** (new entities need new embeddings) |
| Typical limit | over-smoothing with many layers; 1-WL expressivity bound | cannot express every relation pattern (e.g. TransE and symmetry) |
They are complementary: R-GCN-style encoders can produce entity vectors that a DistMult-like decoder scores. [S79]

## 9. Three tasks to keep apart
Distinguish three tasks: **completion** (find missing triples inside one KG), **alignment** (match entities across KGs), **isomorphism** (exact structural identity test).

## Commonly confused
- DistMult (always symmetric) vs. ComplEx (conjugate, asymmetric-capable).
- TransE (distance, real vectors) vs. RotatE (rotations in complex space).
- Raw vs. filtered metrics (filtered is never worse for Hits/MRR).
- Hinge loss is positive when f(pos) < f(neg) + m, not when it is larger.
- Entity alignment (match entities across KGs) vs graph isomorphism (exact structural identity) vs link prediction (missing edges in one KG).
- GNN (neighbourhood message passing) vs KG embedding score function (triple plausibility).

## Self-check
1. Ranks [2, 2, 5]: Hits@2 and MRR? *Answer: 2/3 = 0.667; (0.5+0.5+0.2)/3 = 0.4.*
2. Why can't DistMult tell "parent_of" from "child_of"? *Answer: its score is symmetric in s and o.*
3. Are a 4-cycle and a path on 4 nodes isomorphic? *Answer: no (4 edges vs 3).*
4. Name one limitation of classic KG embedding models that GNN encoders can ease. *Answer: transductive embeddings cannot represent unseen entities from their features/neighbours; message passing can use neighbourhoods.*
