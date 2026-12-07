# ReasonSpace final-report outline

**Final-report outline; not a completed report.** Updated December 6, 2026. The visual experiment has no results yet. [Experiment plan](../experiment_plan.md) · [Proposal](../proposal/reasonspace_proposal.pdf)

Yes, a final report is required separately from the proposal. According to the supplied course handout: PDF in the supplied NeurIPS style; recommended **4–6 pages of main text plus references**; reproducible experiment code; actual team contributions. Include at least a model equation, algorithm box, or formal statement for the technical-quality criterion. The report should analyze completed experiments, including limitations, rather than remain a position/proposal paper. Deadline in the handout: December 14, 2:00 pm.

## Working title and one-sentence question

**ReasonSpace: Visual versus Position Supervision for Multi-Step Spatial Reasoning**

> With the same VLM, four intermediate slots, and matched training budget, how do full-frame embedding targets and compact position targets affect final accuracy and robustness to appearance and wall edits?

Use this narrow question consistently. Do not claim to discover the minimum world information necessary for reasoning: all conditions retain the initial image. A frame embedding is also not literally all image information.

## Page plan (approximately 5–5.5 main pages)

| Section | Approximate space | What to write |
| --- | --- | --- |
| Abstract | 0.2 page | Problem, A/B/C comparison, actual main effect and uncertainty, limitation. Write last. |
| 1. Introduction | 0.55 page | Why supervision content matters; concrete grid example; bounded contribution. |
| 2. Related Work | 0.5 page | WM-VLM adaptation, CODI background, close visual supervision and limits of accuracy evidence. |
| 3. Task and Method | 1.2 pages | Simulator, architecture, A/B/C equations, target construction and algorithm. |
| 4. Experimental Setup | 0.75 page | Frozen data/model/training settings, pilot, variants, metrics, cost. |
| 5. Results and Analysis | 1.4 pages | Main comparison, robustness, error cases, target/perception diagnostics. |
| 6. Discussion and Conclusion | 0.45 page | Answer the question at the strength evidence supports; limitations and future work. |
| Contributions and provenance | 0.2 page | Real member contributions, pre-existing work, reused code and external assistance. |
| References | Additional pages | Primary sources, correctly attributed and actually relevant. |

These are writing budgets, not a reason to shrink template fonts or margins. Keep detailed config dumps and extra plots in an appendix if permitted; the main report must stand alone.

## Abstract (write after results)

Use four moves: question → methods → measured findings → limits. Replace all values with actual results. A safe unfinished form is:

> We compare answer-only, intermediate visual-embedding, and intermediate position supervision on four-step visual grids. All conditions share the backbone, learned slots, training examples, and update budget. We evaluate clean accuracy and paired correctness under relevant, irrelevant, and appearance edits. [Insert measured C−B effect and interval; do not invent it.] [Insert robustness and cost tradeoff.] Our results characterize supervision choices on this controlled task and do not identify a unique internal reasoning mechanism.

Do not leave bracketed placeholders in the submission. If experiments are incomplete, state that explicitly rather than converting plans into findings.

## 1. Introduction

State the research question clearly: compare **which intermediate content to supervise**, rather than whether visual latent reasoning exists.

- Use one original/edited grid family to make the question concrete.
- Explain why visual embeddings may preserve useful scene context but also nuisance appearance, while position labels are compact and task-specific. These are hypotheses, not established outcomes.
- Jev may appear in one sentence as motivation for decisions without long generated explanations. Do not describe its closed internals or say it supplies our architecture.
- State the deliverables actually completed: implementation of the matched objectives, simulator families, robustness comparison, and findings. Avoid first-ever claims.

**Figure 1:** A single validated family: original grid, relevant wall edit, irrelevant wall edit, appearance edit, with shared actions and marked ground-truth routes. Caption must distinguish blocked moves and explain which endpoint changes. Do not put future-state labels into the model's inference input.

## 2. Related Work

- **WM-VLM:** principal visual-state reference. Explain that our B uses frozen frame-feature alignment on grids, not WM-VLM's entire world-model branch, training recipe, or benchmark reproduction.
- **CODI:** continuous-reasoning motivation; our four learned slots are not CODI self-distillation or recurrent hidden-state feedback.
- **CoVT / SLVR:** acknowledge existing visual/structured intermediate supervision. Our comparison is not novel simply because it uses pictures or position labels.
- **Ablate-to-Validate:** motivates separating improved accuracy from evidence of latent-content use. We do not perform the causal analysis needed for strong mechanism claims.

Explain the actual difference from the chosen reference, not a claim that nobody has studied intermediate states. Retain citations to any code or models actually reused.

## 3. Task and Method

### 3.1 Task

Specify 6 × 6 grids, static walls, one-based row/column, four actions, blocked-move semantics, four shared final candidates, and position labels among all 36 cells. Explain map-level split isolation and the four variants. Define simulator transitions `p_t = T(p_(t−1), a_t; walls)` and final label `y = p_4`.

### 3.2 Shared VLM and slots

Draw the actual implemented input order: `initial image → action1/slot1 → ... → action4/slot4 → choices → answer`. Specify the exact hidden-state block/index, frozen vision modules, LoRA targets, learned slot parameters, and heads. Earlier slots must not access later actions or choices. All three conditions have the same slots; A is an answer-only baseline with slots.

### 3.3 Objectives

Include the three equations, defining every term:

```text
L_A = L_answer
L_B = L_answer + lambda_B × (1/4) sum_t [1 − cos(W_B h_t, stopgrad(E(o_t)))]
L_C = L_answer + lambda_C × (1/4) sum_t CE(W_C h_t, p_t)
```

Describe exact frame features E and their pooling; give the position class encoding. State that intermediate frames and labels are training-only targets and both heads are discarded for answer inference. Position at t=4 equals the final answer, so the C objective partly adds a second answer readout. Explain this limitation; a first-three-slot ablation is optional, not a missing required result.

**Figure 2:** Shared architecture with the three training objectives. Mark training-only target branches with dashed arrows; inference reads only the initial image/actions/choices.

**Algorithm 1:** Generate and validate family; obtain training-only targets; initialize matched runs; optimize the selected objective; freeze; score held-out variants; bootstrap paired family metrics. An algorithm box and loss equations make the implementation concrete.

## 4. Experimental Setup

Populate a compact configuration table from actual logs, not planning defaults:

| Item | Actual value to fill |
| --- | --- |
| Backbone / processor revision | Pending |
| Train originals / dev families / test families | Pending |
| Original and held-out renderer / image resolution | Pending |
| Slot block and implementation index | Pending |
| Encoder output used by E / target-cache hash | Pending |
| LoRA rank / targets / optimizer / updates / precision | Pending |
| Lambda_B / lambda_C and dev selection | Pending |
| Shared training seed(s) | Pending |
| Trainable adapter/slot/head parameter counts | Pending |
| Device / peak memory / extraction and training time | Pending |

- Present one-step perception pilot and B-target sensitivity checks. A short training pilot establishes feasibility, not the main result.
- Explain what is matched: data, shared initialization, examples/order, updates, decoding; what differs: auxiliary targets, head size, and extraction work.
- Primary metric: original-and-relevant joint correctness; primary contrast C−B; 95% whole-family bootstrap interval, 10,000 resamples. Cluster by map when multiple queries share one map.
- Secondary: original accuracy, variant accuracy, original/appearance and original/irrelevant joint correctness, invalid rate, and actual cost. Treat single-seed uncertainty honestly.
- Explain why invariant predictions alone are insufficient: a constant wrong answer is invariant too.

## 5. Results and Analysis

### 5.1 Main method comparison

**Table 1: fill from predictions, not expectations.**

| Condition | Original accuracy | Relevant-edit accuracy | Original+relevant joint | C−B joint difference / CI |
| --- | --- | --- | --- | --- |
| A_answer | Pending | Pending | Pending | — |
| B_visual | Pending | Pending | Pending | Reference |
| C_position | Pending | Pending | Pending | Pending |

Lead with the observed comparison and interval. Do not choose a different primary metric because another happens to look better. Report completed family count and missing/error count.

### 5.2 Appearance and irrelevant-edit robustness

**Figure 3 or Table 2:** original/appearance accuracy, paired joint correctness and accuracy drop; original/irrelevant joint correctness. Preserve pairing across all three conditions. Include one-step reading performance under the held-out style so a rendering bottleneck is visible.

Compare both absolute performance and drop: a weak clean model can have a small drop. One appearance style supports only a narrow style-generalization conclusion.

### 5.3 Cost and error cases

- A compact cost table: head parameters, target extraction time, training time, peak memory, inference time. Shared update budgets are not equal wall-clock compute.
- Two or three reproducibly selected cases: a blocked move, a relevant wall edit, and an appearance failure. State a selection rule instead of showing only favorable examples.
- B's mean-pooled targets may underrepresent a small agent; report that diagnostic. C's good position readout is encouraged by its own loss and is not independent proof of a reasoning mechanism.

Optional if time remains: another shared training seed for B/C, then a first-three-slots auxiliary-loss check. Do not add D/video/robotics before the main comparison and report are complete.

## 6. Discussion and Conclusion

Possible evidence-dependent conclusions:

- C wins on appearance but not clean accuracy: compact task targets may offer a robustness tradeoff in this environment.
- B wins: visual features may preserve useful context or provide more effective training signals here.
- Both beat A: intermediate supervision helps, but the type comparison may remain unresolved.
- Neither wins or intervals are wide: report the achieved precision, perception/target diagnostics, optimization limits, and scope.

Use cautious language: target representations are not a guaranteed information hierarchy; changing supervision also changes loss geometry and head size; the initial image remains available. No causal necessity, minimal sufficient-state, universal world-model, real-video, or robotics claims follow from these experiments.

Future work: repeated styles, supervision density, longer trajectories, then matched synthetic video and simulation. These are plans, not demonstrated cross-modal transfer.

## Contributions and provenance (required before submission)

| Member | Actual completed work, commits/artifacts | Status |
| --- | --- | --- |
| Charles Gao | Fill after agreement/work | Unassigned |
| Tuo Zhang | Fill after agreement/work | Unassigned |
| Jiahao Zhang | Fill after agreement/work | Unassigned |

Distinguish the pre-existing text-filler plan and Jev API example from the new visual work. Attribute reused paper/code/model components. Review this Codex-assisted draft and document external assistance as required by the course's actual policy; do not invent a disclosure rule or claim every file was independently authored by the team.

## Final submission checks

- The report describes experiments that actually ran; all pending placeholders are resolved or explicitly reported as incomplete.
- Equations, algorithm, conditions, figures, and scripts use the same A/B/C names and input/target convention.
- All reported numbers regenerate from saved predictions; held-out test data did not tune the protocol.
- References resolve, figures are readable, PDF fits the recommended length, and source/style are preserved.
- Code, tested environment, configs, data-generation instructions, artifact locations and actual member contributions accompany the submission.
