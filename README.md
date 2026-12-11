# ReasonSpace

**Visual versus Position Supervision for Multi-Step Spatial Reasoning**

Columbia University · COMS W4776: Neural Networks and Deep Learning

Should an intermediate representation learn the visual appearance of a future scene, or only the agent position needed for the task? We compared three training objectives on a deterministic visual grid task. The input is an initial grid image and four movement instructions; the output is the final cell.

## Agreed course experiment

All conditions use the same VLM, four interleaved learned slots, training examples, adapter initialization, and update budget. Only the auxiliary supervision changes.

| Condition | Training objective |
| --- | --- |
| **A — Answer only** | Final-answer cross-entropy. |
| **B — Visual intermediate supervision** | Answer loss plus alignment to frozen embeddings of the four intermediate simulator frames. |
| **C — Position intermediate supervision** | Answer loss plus classification of the agent's cell after each move. |

Only the initial image and movement instructions are available at inference, together with the shared answer choices. Ground-truth intermediate frames and positions are training targets, never extra inference inputs. The primary comparison is **C versus B**; A anchors whether either auxiliary objective helps.

We measured final accuracy, joint correctness after a relevant wall edit, joint correctness after an irrelevant edit, and robustness to appearance changes that preserve the map and route. These results compare supervision choices; they do not establish which information is strictly necessary inside a model.

## Relationship to existing work

- **Jev** motivates interest in decisions without long generated explanations. Its API is not the implementation backend for this experiment, and its internal reasoning mechanism is not assumed.
- **[CODI](https://arxiv.org/abs/2502.21074)** provides background on continuous latent reasoning. This project does not implement CODI self-distillation.
- **[WM-VLM](https://arxiv.org/abs/2609.34826)** is the main visual-state reference. B is a simplified representation-alignment adaptation on grids, not an exact reproduction of WM-VLM's world-model architecture, training stages, or published results.
- Visual intermediate supervision has prior art. Our course contribution is the implementation and controlled comparison of supervision targets and their robustness, not a first-ever claim.

**Core scope: image-based reasoning.** Video and robotic simulation are future work. The optional fourth position-plus-map condition is not part of the agreed three-condition deliverable.

## Status and materials

**December 7 training results.** Both four-step training rounds and their evaluations are complete. On 64 new original/edited map pairs in round 2, A, B and C got both endpoints right on 2, 0 and 2 pairs, respectively. The report includes the original development scores and the archived checkpoints. [Two-round results](experiments/abc/grid-training-results/README.md) · [Pilot data and commands](docs/data_pilot.md)

- [Revised two-page proposal](docs/proposal/reasonspace_proposal.pdf)
- [Editable proposal and build instructions](docs/proposal/README.md)
- [Detailed experiment plan](docs/experiment_plan.md)
- [Final-report outline and figure/table plan](docs/final/outline.md)
- [Draft experiment protocol](configs/visual_grid_protocol.json)

The final report is a separate deliverable: recommended 4–6 pages plus references, with reproducible code and actual team contributions. The supplied handout gives a December 14, 2:00 pm deadline. The revised proposal is a planning document, not a final report or a claim that the original submission has been replaced on Gradescope.

## Training implementation

Both rounds used Qwen2.5-VL-3B-Instruct with a frozen vision encoder and merger, LoRA adapters on the language decoder, and four learned input slots. The shared evaluator scores the four answer choices at the final prompt position. [Model implementation](src/reasonspace/models/vlm.py)

Start with the [Task A training and evaluation guide](src/reasonspace/README.md) to reproduce the answer-only baseline. The [source guide](src/README.md) maps the simulator, model, training loop and evaluation code. The [experiment requirements](src/reasonspace/requirements.txt) specify the training stack.

**Team:** Charles Gao, Tuo Zhang, and Jiahao Zhang. Actual completed contributions must be recorded in the final report.

## Repository layout

```text
docs/
  proposal/             Current proposal PDF and editable sources
  final/                Final-report outline; report sources and figures when ready
  experiment_plan.md    Current experimental design
  data_pilot.md         Data generation, schema, and validation guide
src/
  data/                 Implemented simulator, renderer, generator, and validator
  reasonspace/          Model, training, evaluation, and second-round paired experiments
  README.md             Source guide and data commands
tests/                  Automated checks
configs/                Experiment protocol and future executable run configurations
data/                   Local datasets (existing tracked pilot retained)
experiments/            Compact experiment records, metrics, and analysis
outputs/                Local checkpoints, feature caches, and logs (Git-ignored)
requirements.txt        Data tools and original pilot dependency ranges
```

The proposal describes the plan; `docs/final/` is for the eventual report of actual results. Keep the current experimental design in `docs/experiment_plan.md`. Create report sources, figures, and run folders when they contain real work. Store large new datasets and model artifacts outside Git; document their version, checksum, and retrieval location with each run.
