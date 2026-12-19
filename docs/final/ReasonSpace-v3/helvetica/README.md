# ReasonSpace: Does Knowing Where You Are Tell You When to Stop?

This is the editable v3-D2 Helvetica manuscript. Start with [ReasonSpace.tex](ReasonSpace.tex) or [the compiled paper](ReasonSpace-v3-D2-Helvetica.pdf). The ZIP next to this folder is a snapshot of the initial draft. Use the files in this folder for subsequent edits.

## Build the paper

Use pdfLaTeX with ReasonSpace.tex as the main file. The included vector figures are ready to use. No data files or Python installation are required to compile.

    pdflatex -halt-on-error -interaction=nonstopmode ReasonSpace.tex
    pdflatex -halt-on-error -interaction=nonstopmode ReasonSpace.tex

## Edit the figures

| Item | Editable file |
| --- | --- |
| Figure 1 | [D1.svg](figures/D1.svg) |
| Figure 2 | [transition.drawio](figures/transition.drawio) |
| Table 1 | [phase1.svg](figures/phase1.svg) |
| Figure 3 | [D3.svg](figures/D3.svg) |
| Figure 4 | [D4.svg](figures/D4.svg) |

Export an edited figure to its matching PDF in figures/ before recompiling. Keep its page dimensions and verify label positions. The figure labels use Helvetica and the Table 1 entries use Times.

The checks directory mentioned in Appendix D belongs to the separate experimental verification package. This editing copy omits individual predictions and verification records.
