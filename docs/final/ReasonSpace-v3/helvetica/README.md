# ReasonSpace v3 · Helvetica edition of the second isometric proof

This is a review draft. Build the paper from this directory with the included style and five vector PDFs. Python is optional for typesetting.

    pdflatex -interaction=nonstopmode -halt-on-error ReasonSpace.tex
    pdflatex -interaction=nonstopmode -halt-on-error ReasonSpace.tex

## Reproduce the figures

Use Python 3.10+, Matplotlib, NumPy, fontTools and PyMuPDF. Rendering uses macOS system Helvetica and Times collections in /System/Library/Fonts. Only temporary individual faces are extracted. The supplied PDFs embed the subsets needed for typesetting. Figures 1–4 use Helvetica. The graphical Table 1 uses 9 pt Times for entries and Helvetica for ticks. Figure 2 uses a lowered editable t instead of the Unicode subscript glyph. The script writes Figures 1, 3, 4 and Table 1 in PDF, SVG and PNG formats in figures/. To check the additional endpoint analysis and matched changes in Table 1, run the audit first.

    python3 -B audit.py

    python3 -B render.py

Figure 2 is also editable in figures/transition.drawio. To regenerate the original diagram, use the commands below from this directory. Skip the Python command to preserve manual edits. The export commands assume a local draw.io Desktop installation on macOS. The supplied PDF suffices for compiling the paper.

    python3 architecture.py
    /Applications/draw.io.app/Contents/MacOS/draw.io -x -f pdf --crop -e -b 10 -o figures/transition.pdf figures/transition.drawio
    /Applications/draw.io.app/Contents/MacOS/draw.io -x -f svg -e -b 10 -o figures/transition.svg figures/transition.drawio

Figures 1 and 2 show the saved free trajectories on validation map 00065. Isometric drawings illustrate the flat 6 by 6 grid. The actual model input is the original 2D map. Figure 2's red feedback connection is an inference path. The recurrent model receives the true prior cell during training.

D3 uses family 0000 and the 54 matched development families. The grid crops show rows 3–4 and columns 3–5. The lower two drawings share the same open image. The supplied cell is the start of the remaining route. The ring in the count plot denotes natural success and the disk denotes continuation success. The coordinate rule receives the true start or supplied position.

D4 uses checks/wall_ce.csv, a saved 2,500-update export of mean training loss on wall tokens. The solid curve averages successive disjoint blocks of 50 updates. Validation counts are verified against the saved trajectories before plotting.

## Check the saved evidence

Run these from checks/ with assertions enabled.

    python3 -B v3.py
    python3 -B check_evidence.py evidence
    python3 -B evidence/experiments/noema/verify.py
    python3 -B evidence/experiments/noema/debug/verify_debug.py

The verification subset comes from the archived paper results at 11ce6a1 and compact local exports. It includes labels, trajectories, model outputs, aggregate reports and the exported training curve. It does not contain weights or reproduce every original training run, probe or bootstrap interval. The scripts check the primary readout, endpoint counts, multiple-choice shortcut, validation and intervention results and the additional post hoc trajectory breakdown.

The earlier v3 designs are preserved separately. Their scripts and paper versions use the earlier captions. Build this edition from ReasonSpace.tex here.


## Evidence and review limits

Table 1 uses the three saved contrasts in checks/intervals.json, extracted from experiments/noema/phase1/supplement.json at the archived results revision. The audit reconstructs counts, gains, losses and differences from 1,600 paired records. It compares the interval file with the original supplement when REASONSPACE_SUPPLEMENT points to the archived supplement.json file. It does not regenerate bootstrap draws. The critical cell contrast alone was prespecified in this table. The slot swap in Section 4 is a separate prespecified test.

In the single-seed development split, audit.py compares both natural endpoints with both critical cells for R on the same 54 matched families. The three pairs with both critical cells correct are 0014, 0019 and 0030. Family 0049 is the fourth endpoint success. The saved blocked trajectory goes through (3,4) and fails to advance on the final left move. This descriptive check leaves the primary endpoint score unchanged.
