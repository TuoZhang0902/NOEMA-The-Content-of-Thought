# ReasonSpace revised course proposal

**Visual versus Position Supervision for Multi-Step Spatial Reasoning**

Revised December 11, 2026 to reflect the agreed A/B/C visual-grid study. This is a planning proposal, not a final report and not evidence that any version has been resubmitted to Gradescope. No experiment results are claimed.

## Files

- `reasonspace_proposal.pdf`: current two-page planning document, including references.
- `reasonspace_proposal.tex`: editable LaTeX source.
- `references.bib`: primary-source bibliography for the revised study.
- `neurips_2026.sty`: unchanged course style already present in this repository.

The editable files are kept directly in this directory. Create a source ZIP only when an external submission requires one.

## Scope

The current core compares A/B/C on original maps only. A learns final answers, B aligns slot states with pooled intermediate-frame features, and C classifies intermediate agent positions. A is diagnosed first, then all objectives use matched original data and budgets. Critical-wall, irrelevant-wall, and appearance changes are optional extensions. Earlier paired runs remain exploratory evidence. No accuracy improvement is assumed or claimed.

The supplied course handout's analysis category requires at least two implemented/analyzed deep-learning methods. A-only debugging does not complete that requirement. The report must explain the contribution relative to prior work and include evidence, equations or an algorithm, reproducible code, and actual member contributions. See the [current experiment plan](../experiment_plan.md) for the rubric mapping.

## Rebuild

With Tectonic installed, run from this directory:

```sh
tectonic --outdir /tmp/reasonspace-proposal-build reasonspace_proposal.tex
```

Create the output directory first if needed. Tectonic may download TeX resources on first use. Alternatively, with TeX Live:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=/tmp/reasonspace-proposal-build reasonspace_proposal.tex
```

Inspect the generated PDF before replacing the tracked PDF. Keep build artifacts outside the repository. No margin, font-size, or section-spacing override is used; only the course notice changes.

## Final report

The separate [final-report outline](../final/outline.md) gives the 4–6-page structure, equations/algorithm, result-table schemas, and required contribution/provenance section. Replace placeholders with measured results, not proposal expectations.
