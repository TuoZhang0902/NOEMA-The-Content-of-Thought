# ReasonSpace experiment plan

**Visual versus Position Supervision for Multi-Step Spatial Reasoning**

Updated December 6, 2026. **Planned experiment; implementation and neural results are pending.** [Overview](../README.md) · [Proposal](proposal/reasonspace_proposal.pdf) · [Report outline](final/outline.md)

## 1. Question, contribution, and scope

Does supervising intermediate slots with full-frame visual embeddings or compact agent-position labels better support four-step visual reasoning? Do differences survive appearance changes and relevant/irrelevant wall edits?

This is an implementation and controlled analysis of existing intermediate-supervision ideas. WM-VLM is the principal visual-state reference; the proposed frame-embedding objective is an adaptation, not its full architecture or a reproduction of its reported numbers. CODI motivates continuous representations but its teacher/student distillation is not implemented. Jev is historical motivation, not a trainable or inspectable backend here.

The planned course category is **Understanding and analysis**: implement answer-only and intermediate-supervised neural methods, compare strengths and weaknesses, and document an extension in supervision targets and robustness. Originality is not presumed from adding slots or changing modalities. Cite close visual-supervision work and explain the specific experiment performed. No claim of universal information sufficiency or identified internal reasoning mechanisms is intended.

The course deliverable has exactly A/B/C below. Video, robotic simulation, recurrent hidden-state feedback, causal patching, and a fourth position-plus-map condition remain outside the core.

## 2. Simulator and inputs

- Deterministic 6 × 6 grids; coordinates are one-based `(row, column)` with `(1, 1)` at the top left.
- State consists of static walls and one agent position. There is no orientation, key, door, or moving obstacle.
- Actions are `up`, `down`, `left`, and `right`. A wall or boundary blocks a move and leaves position unchanged.
- Each main example supplies four actions and asks for the final cell. A separate one-move pilot diagnoses image reading and elementary transitions; it is not pooled with the four-step primary result.
- Render cell boundaries and redundant shape cues so appearance tests do not silently change the meaning of agent/wall symbols. Fix image size, crop, and processor resolution after the pilot.
- Save the initial frame, the four true positions, and four intermediate frames. Only the initial frame is an inference image.

For each initial wall map/start/action sequence, generate:

| Variant | Required simulator check |
| --- | --- |
| Original | All transitions replay to the saved final cell. |
| Relevant wall edit | Relocate one wall, preserving wall count and a legal start; final cell differs from the original. |
| Irrelevant wall edit | Relocate one wall, preserving the entire original trajectory. |
| Appearance edit | Same original map, start, actions, trajectory, and labels; change only the rendering style. |

Appearance changes can alter background texture, line style, or colors while retaining recognizable semantic roles. They are a distribution shift, not a proof that perception difficulty is unchanged. Use one held-out style fixed before confirmation and a perception check in that style.

Present four distinct candidate cells in the same order across all variants. Include the original and relevant-edit endpoints plus two distractors; randomize order across families and audit answer-letter frequencies. Slots predict positions among all **36 cells**, not among the four final-answer candidates. Do not leak candidates or true positions into the slots' causal prefix.

## 3. Splits and family construction

Group an original family and all its wall/style variants in one split. Stronger isolation is by **base wall map**: all starts and queries on that map and its edits stay together. Reject duplicate maps across train/development/test and check variant maps against all splits. Use disjoint seeds and save hashes/manifests.

The initial planning sizes are 2,000 training originals, 100 development families, and 400 test families. These are provisional scheduling defaults, not a power guarantee. Select exact counts using pilot cost and precision before looking at test outputs. All A/B/C runs train on the **same original training images**; edited/style views are held-out robustness evaluations. All intermediate targets are generated from those same examples. Appearance styles used only for final evaluation are excluded from training and tuning.

No training or evaluation is valid until an independent hand-checked fixture and full simulator replay validate the labels and edits. Report generation rejection rates and the wall-edit eligibility denominator; conclusions apply to the generated eligible families, not every possible map.

## 4. Shared architecture and three objectives

Candidate backbone: `Qwen/Qwen2.5-VL-3B-Instruct`, with exact model and processor revisions frozen after pilot. All conditions start from the same pretrained checkpoint, LoRA and slot initialization, use the same examples/order/updates, and retain the same four learned slot inputs. A is therefore an **answer-only baseline with slots**, not a no-slot baseline.

Decoder input order:

```text
initial image + fixed task instructions
move 1, slot 1, move 2, slot 2, move 3, slot 3, move 4, slot 4
shared final-answer choices + answer cue
```

Use the slot residual after the middle decoder block, block `floor(D/2)` in one-based block numbering, where D is the actual checkpoint's decoder depth. Record the corresponding implementation hook/index. Causal attention must keep later moves, answer choices, and labels out of earlier slots. Learned slot inputs are not the same algorithm as Coconut/CODI recurrent hidden-state feedback.

Let `h_t` denote the selected slot state, `p_t` the true cell, `o_t` the simulator frame after action t, and `L_ans` final-answer cross-entropy.

| Condition | Loss |
| --- | --- |
| **A_answer** | `L_A = L_ans` |
| **B_visual** | `L_B = L_ans + lambda_B × mean_t[1 − cosine(W_B h_t, stopgrad(E(o_t)))]` |
| **C_position** | `L_C = L_ans + lambda_C × mean_t CE(W_C h_t, p_t)` |

For B, E is the frozen checkpoint's image encoder plus merger, mean-pooled over its spatial output tokens **before the language decoder**. Do not align to text-conditioned decoder states. Select and document the exact encoder output; precompute targets from training frames only. Train a linear projection into its fixed target width. Check target sensitivity to one-cell agent moves on otherwise identical maps: mean pooling can dilute small moving objects.

For C, use a linear 36-class head. Define the zero-based class as `6 × (row−1) + (column−1)`. Neither head is used to supply a true state to subsequent slots. Both are auxiliary supervision; the decoder performs the same inference computation in all three conditions. The fourth-step position equals the final answer, so C also includes a second readout of that answer; report this explicitly and, only if budget permits, add a first-three-slots diagnostic to isolate the contribution of nonfinal states.

Freeze the vision encoder and merger; LoRA adapts the language decoder, alongside learned slots and each active prediction head. Report head parameter counts: B and C have different target dimensionality, so equal architecture elsewhere does not imply equal total trainable parameters or target information.

Do not set identical numerical loss weights merely to call supervision matched. Average each loss over slots; tune each lambda on the same small development-only grid and with equal tuning effort, record loss/gradient scales, then freeze. Match training examples, optimizer family, update budget, precision, decoding, and shared adapter capacity. Report actual time, peak memory, and additional visual-target extraction cost separately. No GPU-hour or VRAM guarantee has been measured.

Start with one shared training seed for feasibility. Intervals across test families apply to those fitted models, not training-seed variation. Repeat the B/C comparison with another shared seed if time remains before adding new tasks.

## 5. Evaluation and hypotheses

Use final-answer candidate scores at the same answer cue for A/B/C. Confirm labels are single tokens in the exact context or score complete candidate sequences; do not silently compare token fragments. Audit unconstrained greedy outputs on a fixed subset. Record failures and invalid answers rather than dropping them.

**Primary outcome:** the fraction of families on which both original and relevant-edit answers are correct. Primary contrast is **C_position − B_visual**. Give a two-sided 95% bootstrap interval from 10,000 draws of whole test families; cluster by base map if it has multiple queries. It is valid to find either direction or an inconclusive difference. Do not select the contrast after observing test scores.

**Secondary outcomes:**

1. Accuracy per variant and each condition's difference from A.
2. Original-plus-appearance joint correctness and the original-to-style accuracy drop.
3. Original-plus-irrelevant-edit joint correctness.
4. Corrected and newly broken answers after edits, not just whether predictions changed.
5. Auxiliary position accuracy for C and visual alignment diagnostics for B, labelled as different objectives, not directly comparable scores.
6. Actual training/inference cost, invalid output rate, visual-target sensitivity, and perception-pilot performance.

Expectation to test: position supervision may discard nuisance appearance and generalize better; visual embeddings may preserve useful context and perform better on difficult maps. Neither is assumed. A visual-target sensitivity failure may explain a null B result, rather than proving rich representations are unnecessary. A gain in C does not demonstrate that the answer causally uses a slot, or that position is a universal sufficient state: the full initial image remains accessible.

Use descriptive paired intervals for secondary outcomes. If making multiple secondary significance claims, predefine the test family and adjust it (e.g., Holm); otherwise label exploratory analyses. One seed and one held-out style limit generalization.

## 6. Pilot and execution freeze

Pilot with 60 development one-step families and 60 four-step families, plus a short training profile in each condition. A one-step visual accuracy target of 85% is an engineering diagnostic, not a course requirement. Confirm usable four-step headroom, legal labels/edits, causal masking, gradients to slots/adapters, clean reload, and throughput on the actual device. Test E(o_t) sensitivity separately.

Permit one documented renderer/resolution revision on development data if reading the image is limiting. Do not search indefinitely for favorable C−B gains. Freeze checkpoint/processor versions, data manifests and sizes, renderer, target encoder output, selected block, slot IDs, LoRA settings, lambda values, optimization, seed, and decoding before confirmation.

If visual training cannot be stabilized by the second-day checkpoint, narrow the scope with the team and report the limitation. A pilot-only result is not a completed three-condition comparison. Video and robotics are never needed to rescue a weak pilot.

## 7. Reporting and provenance

The final report should be 4–6 pages plus references in the supplied NeurIPS course style; submit reproducible code as well. Include model/loss equations or an algorithm box, actual member contributions, baseline and extension descriptions, results with denominators, error analysis, limitations, and source attribution. A proposal is not a substitute for the final report.

This repository predates the revision: it contained a text-filler plan and a Jev API example. Distinguish earlier work from the new visual experiment. WM-VLM architecture and results are not claimed as reproduced. Document reused code, dataset generation, and external assistance accurately, including this Codex-assisted planning update as appropriate to course policy. Never fill result tables with invented values.

Keep source/configuration hashes, model and environment revisions, family IDs, simulator records, per-variant predictions, failures, and measured cost. Credentials and large weights/data stay outside Git. The report outline gives planned figures and empty result-table schemas.

## References

- [WM-VLM](https://arxiv.org/abs/2609.34826): visual-state reference.
- [CODI](https://arxiv.org/abs/2502.21074): continuous-reasoning background; not the implemented architecture.
- [CoVT](https://arxiv.org/abs/2511.19418) and [SLVR](https://arxiv.org/abs/2610.10563): visual intermediate and structured-supervision prior art.
- [Ablate-to-Validate](https://arxiv.org/abs/2605.21642): why accuracy does not identify latent content use.
- [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct): candidate backbone.

## 8. Execution and handoffs

Work is organized into three packages for the team to claim. The main dependency is data → training → evaluation/report; these are planning estimates, not measured runtime.

| Package | Deliverables | Planned elapsed time |
| --- | --- | --- |
| 1. Data and simulator | Validated initial/intermediate images, positions, four variants, and frozen splits. | 1.5–2 days |
| 2. Model and training | Shared A/B/C implementation, checkpoints, configurations, logs, and predictions. | 3–4 days, subject to measured GPU throughput |
| 3. Evaluation and report | Paired metrics, figures, error analysis, reproduction instructions, and final PDF. | About 2 days |

The full serial plan leaves little buffer before December 14, 2:00 pm. Establish GPU access and short-run feasibility early. If necessary, reduce dataset/update scale based on the development pilot, keeping all three conditions and reporting the limitation. Names are assigned by the team; actual contributions belong in the final report.

### Planned modules

| Module | Function | Required check |
| --- | --- | --- |
| `src/data/grid.py` | State transitions and trajectories. | Hand-computed wall/boundary/blocked-move cases. |
| `src/data/render.py` | Original and held-out appearance styles. | Pixels correspond to state; semantic cues remain legible. |
| `src/data/generate.py` | Families, wall edits, candidate cells, map-level splits. | Shared choices; legal edits; unchanged control routes; no split leakage. |
| `src/data/validate.py` | Replay labels and check saved images and manifests. | Wrong labels, image states, edits, and metadata are rejected. |
| `src/training/dataset.py` | Load saved examples and prepare model inputs and targets. | Only initial images and task inputs enter the decoder; labels remain supervision targets. |
| `src/models/vlm.py` | VLM loading, slots and causal positions, heads. | Earlier slots cannot see later moves/choices; trainable parameters match policy. |
| `src/training/visual_targets.py` | Frozen frame embedding extraction/cache. | Exact feature site recorded; one-cell sensitivity; no target frame passed to decoder. |
| `src/training/train.py` | A/B/C objectives and shared optimization. | Nonzero gradients; reproducible initialization; checkpoint round-trip. |
| `src/evaluation/evaluate.py` | Answer scores and complete prediction records. | Tokenization audit; failures retained; same scoring across conditions. |
| `src/evaluation/analyze.py` | Family metrics, paired bootstrap, tables/figures. | Hand-computed metric fixtures; duplicate/missing records detected. |

These Python modules are a plan, not existing runnable commands. Do not paste fabricated training commands into the README before implementation exists.
