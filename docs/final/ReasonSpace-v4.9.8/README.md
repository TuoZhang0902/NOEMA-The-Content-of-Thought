# ReasonSpace: Does Knowing Where You Are Tell You When to Stop?

[Read v4.9.8](ReasonSpace-v4.9.8.pdf) · [Edit the manuscript](ReasonSpace.tex) · [Browse the figures](figures/)

This folder contains the 13-page manuscript, LaTeX source, style file and vector artwork. Figures 1 and 2 also have editable Draw.io files. The PDF files in `figures/` are the assets used for typesetting, including the plot in Table 1.

## Build the paper

Run these commands from this directory. The supplied PDF was built with TeX Live 2024. Run three passes to resolve cross-references.

```sh
pdflatex -interaction=nonstopmode -halt-on-error -jobname=ReasonSpace-v4.9.8 ReasonSpace.tex
pdflatex -interaction=nonstopmode -halt-on-error -jobname=ReasonSpace-v4.9.8 ReasonSpace.tex
pdflatex -interaction=nonstopmode -halt-on-error -jobname=ReasonSpace-v4.9.8 ReasonSpace.tex
```

The separate verification package described in Appendix D is not bundled with this editing copy.
