# Final-report outline: original-only core study

Updated December 11, 2026. This is an outline, not a completed report. [Current experiment plan](../experiment_plan.md) defines scope. Keep the earlier paired and wall/style runs as disclosed exploratory pilots; they are not the primary outcome of the revised core comparison.

## Working question

With matched original-map data and training budget, how do visual versus position intermediate targets affect four-step endpoint accuracy?

## Suggested 4-6-page structure

1. **Abstract and introduction.** State the task, the supervision-target comparison, the bounded contribution, and actual findings. Write the abstract after the results.
2. **Related work.** WM-VLM as the main visual reference, CODI as background, and close visual/structured-supervision methods. Explain what is adapted and what differs; do not claim the first use of visual latent supervision.
3. **Task and method.** Grid rules, frozen data, Qwen/LoRA/slot architecture, answer scoring, A/B/C equations, and an algorithm box if helpful. Explain frozen components and trainable parameters. Discuss C's final-slot endpoint readout and B's pooled-feature sensitivity.
4. **Experimental setup.** Exact original-only splits, checkpoint/processor revisions, shared initialization, LoRA targets/rank, loss weights, update budget, precision, and diagnostics. Explicitly state `--variants original`. Keep development tuning separate from final confirmation.
5. **Results and analysis.** Original-map A/B/C accuracy with denominators, C-B paired uncertainty, differences from A, training curves, predicted-letter counts, perception/one-step diagnostics, failure cases, and cost. Report null or negative results honestly.
6. **Discussion, limitations, and contributions.** Answer the narrow question, discuss optimization/perception and one-seed limits, record actual team contributions and reused work. Put critical-wall, irrelevant-wall, appearance, video, and robotics extensions in future work unless separately completed.

## Tables and figures

- One task/architecture illustration.
- One original-only result table: condition, correct/total, accuracy, difference from A, runtime, and memory. Never fill placeholders with invented values.
- One plot of post-epoch training accuracy and answer loss for the final selected setup, with development selection disclosed.
- A compact diagnostic or error-case table. Keep no-slot probes distinct from formal task scores.
- If space permits, summarize historical exploratory failures separately and explain the scope revision. Do not pool them with the original-only confirmation results.

## Submission checks

Use the supplied NeurIPS style, export PDF, and submit reproducible code. Include at least model equations, an algorithm box, or a formal statement for the technical-quality criterion. The analysis category requires at least two implemented/analyzed deep-learning methods; A-only debugging is not sufficient as the final deliverable. The rubric includes quality 40%, clarity 30%, originality 25%, and significance 5%. Deadline from the handout: December 14, 2:00 pm.
