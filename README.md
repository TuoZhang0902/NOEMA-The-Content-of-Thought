# ReasonSpace

**Visual versus Position Supervision for Multi-Step Spatial Reasoning**

Columbia University · COMS W4776: Neural Networks and Deep Learning

Should an intermediate representation learn the visual appearance of a future scene, or only the agent position needed for the task? We will compare three training objectives on a deterministic visual grid task. The input is an initial grid image and four movement instructions; the output is the final cell.

## Agreed course experiment

All conditions use the same VLM, four interleaved learned slots, training examples, adapter initialization, and update budget. Only the auxiliary supervision changes.

| Condition | Training objective |
| --- | --- |
| **A — Answer only** | Final-answer cross-entropy. |
| **B — Visual intermediate supervision** | Answer loss plus alignment to frozen embeddings of the four intermediate simulator frames. |
| **C — Position intermediate supervision** | Answer loss plus classification of the agent's cell after each move. |

Only the initial image and movement instructions are available at inference, together with the shared answer choices. Ground-truth intermediate frames and positions are training targets, never extra inference inputs. The primary comparison is **C versus B**; A anchors whether either auxiliary objective helps.

We will measure final accuracy, joint correctness after a relevant wall edit, joint correctness after an irrelevant edit, and robustness to appearance changes that preserve the map and route. These results compare supervision choices; they do not establish which information is strictly necessary inside a model.

## Relationship to existing work

- **Jev** motivates interest in decisions without long generated explanations. Its API is not the implementation backend for this experiment, and its internal reasoning mechanism is not assumed.
- **[CODI](https://arxiv.org/abs/2502.21074)** provides background on continuous latent reasoning. This project does not implement CODI self-distillation.
- **[WM-VLM](https://arxiv.org/abs/2609.34826)** is the main visual-state reference. B is a simplified representation-alignment adaptation on grids, not an exact reproduction of WM-VLM's world-model architecture, training stages, or published results.
- Visual intermediate supervision has prior art. Our course contribution is the implementation and controlled comparison of supervision targets and their robustness, not a first-ever claim.

**Core scope: image-based reasoning.** Video and robotic simulation are future work. The optional fourth position-plus-map condition is not part of the agreed three-condition deliverable.

## Status and materials

**Updated December 6, 2026. Planning stage: the visual simulator, trainer, and evaluation pipeline are not implemented in this repository. No neural results are reported.** The existing Jev API example and empty text test are historical scaffolding, not this experiment.

- [Revised two-page proposal](docs/proposal/reasonspace_proposal.pdf)
- [Editable proposal and source ZIP](docs/proposal/README.md)
- [Detailed experiment plan](docs/experiment_plan.md)
- [Final-report outline and figure/table plan](docs/final_report_outline.md)
- [Draft experiment protocol](configs/visual_grid_protocol.json)
- [Archived text-filler proposal](docs/history/2026-11-09-text-filler-proposal/ARCHIVE.md)

The final report is a separate deliverable: recommended 4–6 pages plus references, with reproducible code and actual team contributions. The supplied handout gives a December 14, 2:00 pm deadline. The revised proposal is a planning document, not a final report or a claim that the original submission has been replaced on Gradescope.

## Implementation plan

The provisional checkpoint is [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct). Confirm image reading, gradient flow, memory, and throughput in a short pilot before freezing the configuration. Use LoRA on the language decoder while freezing the vision encoder and merger. Auxiliary prediction heads are removed for answer inference.

`src/` describes the planned modules; `configs/visual_grid_protocol.json` documents settings and unresolved pilot choices. It is not loaded by an existing trainer. `requirements-vision.txt` lists prospective dependencies, not a tested lockfile. No model downloads or training runs were performed for this documentation update.

**Team:** Charles Gao, Tuo Zhang, and Jiahao Zhang. Actual completed contributions must be recorded in the final report.
