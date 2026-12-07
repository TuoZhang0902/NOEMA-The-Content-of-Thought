# ReasonSpace revised course proposal

**Visual versus Position Supervision for Multi-Step Spatial Reasoning**

Revised December 6, 2026 to reflect the agreed A/B/C visual-grid study. This is a planning proposal, not a final report and not evidence that any version has been resubmitted to Gradescope. No experiment results are claimed.

## Files

- `reasonspace_proposal.pdf`: current two-page planning document, including references.
- `reasonspace_proposal.tex`: editable LaTeX source.
- `references.bib`: primary-source bibliography for the revised study.
- `neurips_2026.sty`: unchanged course style already present in this repository.

The editable files are kept directly in this directory. Create a source ZIP only when an external submission requires one.

## Scope

A/B/C share a VLM and four slots; losses are answer-only, visual frame-feature alignment, and position classification. WM-VLM is a visual reference, not a claimed full reproduction. CODI is background rather than the implemented architecture. D/map supervision, video, and robots are outside the core. The backbone revision, actual training settings, and dataset sizes await a development pilot.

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
