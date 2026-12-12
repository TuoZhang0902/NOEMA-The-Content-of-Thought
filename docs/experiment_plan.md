# ReasonSpace: current experiment plan

Updated December 11, 2026. The core study uses **original maps only**. Critical-wall, irrelevant-wall, and appearance changes are deferred extensions, not prerequisites for the A/B/C comparison. Earlier paired runs are exploratory pilot evidence and remain documented as such.

## Research question and course category

With the same VLM, learned slots, original examples, and training budget, how do visual versus position supervision of intermediate representations affect final-answer accuracy?

The course category is **Understanding and analysis**. The handout asks for implementation and analysis of at least two deep-learning algorithms/methods in one task domain. A/B/C are three explicitly different training objectives, not three claims of different pretrained architectures. Compare their strengths and weaknesses with evidence. A is the answer-only baseline, B adapts visual-state supervision, and C is the task-state supervision extension.

WM-VLM is the main visual-state reference, CODI is background, and Jev is historical motivation. We do not reproduce a complete published world-model system or claim the first visual latent-reasoning method. Cite close work and state the specific contribution: a matched comparison of supervision targets on a controlled simulator task, supported by perception and optimization diagnostics. The rubric includes originality (25%); using a familiar dataset or loss does not automatically earn it.

## Fixed task and data

Use 6 by 6 grids with one agent and static walls. Execute four supplied moves and predict one of four candidate endpoints. A blocked move consumes an action and leaves the position unchanged. Coordinates are one-based (row, column); answer indices are zero-based. The simulator provides the correct answer, four positions, and four post-move images.

Generate or obtain data **before** training. Freeze images, manifests, seed, and their hashes. Train, development, and final confirmation maps must be disjoint. The current original-only scope does not require removing saved extension records; the loader selects originals explicitly. Limits apply after filtering.

The existing development package has 60 one-step and 60 four-step original families, plus saved optional variants. Core development evaluation selects only the original rows. The first-release training data provides 2,000 original maps; that is a planning dataset size, not a course minimum. Select a feasible final training/test budget using development throughput, then freeze it before final confirmation. Repeatedly tuned development results must not be described as a fresh final test.

## Shared architecture and A/B/C

Use `Qwen/Qwen2.5-VL-3B-Instruct`, freezing the vision encoder, merger, and original backbone weights while training decoder LoRA and four learned slot inputs. Keep the same model revision, shared initialization, original sample order, adapter configuration, updates, precision, and answer scoring across A/B/C.

```text
initial image + fixed rules
move 1, slot 1, move 2, slot 2, move 3, slot 3, move 4, slot 4
four choices + answer cue
```

A retains slots for a controlled comparison. Read slot states after decoder block floor(D/2), using one-based block numbering. Causal attention prevents earlier slots from seeing later moves and final choices. Ground-truth positions and target frames never enter the inference prompt.

| Condition | Objective |
| --- | --- |
| A_answer | Final-answer cross-entropy |
| B_visual | Answer loss plus mean cosine alignment to frozen pooled post-merger features of intermediate frames |
| C_position | Answer loss plus mean 36-class position cross-entropy over the four slot states |

For C, map (row, column) to `6 * (row - 1) + column - 1`. The fourth position is the endpoint itself, so report this extra-readout limitation. Auxiliary heads are unused for final-answer inference. A visual embedding is not literally the complete image, and accuracy cannot establish what information is causally used inside the model.

Tune B/C auxiliary weights with equal development effort; equal numbers do not ensure equal loss/gradient scales. Report different head sizes and target-extraction costs. The exploratory spatial-delta B objective is not the pooled B core method and must be reported separately if revisited.

## Execution order

1. Compare pretrained and fitted A on original-image starting-position, wall-identification, and one-step probes. Keep these no-slot diagnostic scores separate from formal four-slot scores.
2. Fit A on eight fixed original examples (`--variants original --limit 8`). Check training loss, post-epoch training accuracy, predicted-letter counts, and actual parameter updates. Do not diagnose generalization before checking fitting.
3. Resolve implementation or optimization failures, then freeze a feasible original-only setup for all three objectives. A does not need perfect test accuracy; the pipeline needs to be validated and limitations understood.
4. Run the matched original-only A/B/C comparison and a map-disjoint confirmation evaluation.
5. Write the report using measured results, error analysis, equations or an algorithm box, and actual contributions.

Training and formal scoring default to `--variants original`. Optional extensions require explicit opt-in, e.g. `--variants original,relevant` or `--variants all`, and are not part of the current acceptance criteria. No expansion to video or robotics is required.

## Core evaluation

**Primary outcome:** final-answer accuracy on held-out original four-step maps. The planned main contrast is C_position minus B_visual; A anchors whether either auxiliary objective improves on answer-only training. Report counts, denominators, and a paired 95% interval by resampling the same original map IDs across methods (10,000 bootstrap draws). One training seed limits conclusions about training variance.

Secondary evidence: per-method difference from A, invalid outputs, position/visual diagnostics as applicable, choice-only baseline, training curves, and measured runtime/memory. Auxiliary accuracy measures are different tasks and are not interchangeable scores. Include failure cases. No improvement is a valid observation; explain what was tested rather than assert that intermediate supervision can never help.

Earlier wall/style and paired-training results have already been observed. Preserve them as exploratory pilot evidence, disclose this scope revision, and do not relabel those development runs as a new confirmation experiment. The claim is now about supervision-target comparison on originals, not robustness or the minimum world-state information necessary for reasoning.

## Handout alignment and deliverables

| Handout requirement | Planned evidence |
| --- | --- |
| At least two methods for Understanding and analysis | Matched A/B/C objectives; A-only debugging is not the final comparison |
| Strengths/weaknesses backed by experiments | Final-answer results, optimization/perception diagnostics, error analysis |
| Technical content for the quality criterion | Model/loss equations and/or an algorithm box |
| Originality and related work | Clearly distinguish visual-supervision adaptation and position-target comparison from cited prior work; no first-ever claim |
| Reproducible code | Fixed data versions, one trainer, source/model/configuration hashes, commands and predictions |
| Final PDF and contributions | NeurIPS course style, recommended 4-6 main pages plus references, actual member contributions |

The handout specifies December 14, 2:00 pm as the final deadline. The proposal is a planning/feedback document, not the final report. There is no handout requirement for four map variants, three robustness extensions, a new backbone, video, or robotics. This is a defensible scoped analysis project; grading depends on the quality and completeness of the actual work and report.
