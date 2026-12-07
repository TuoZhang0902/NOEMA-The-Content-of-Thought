---
language:
- en
pretty_name: ReasonSpace development pilot
task_categories:
- visual-question-answering
tags:
- synthetic
- spatial-reasoning
---

# ReasonSpace development pilot

This synthetic development set contains 60 one-step and 60 four-step grid families for the COMS W4776 ReasonSpace project. Each family has an original view, a wall edit that changes the endpoint, an off-route wall edit, and a development-only palette change. There are 480 labeled views, 360 distinct wall layouts and 1,680 PNGs, counting initial and post-move frames.

## Using one example

Read a row of `inputs.jsonl`. Load its `image` path relative to this directory. Give the model the image, `actions` and ordered `choices`. Keep the name of the view and the file path in your dataloader's metadata. Join the corresponding `targets.jsonl` row using `family_id` and `variant` for scoring or auxiliary supervision. All coordinates are one-based (row, column) from the top left. The answer index is zero-based.

The dark bricks in the original palette are walls. The ring is the agent. Moves that hit walls or the boundary leave the agent in place. A family-level paired score counts a success only if the model answers both the original and the relevant wall edit correctly.

The seed is 4776. Metadata records letter frequencies, rejection counts, generation settings, and the hashes of both manifests and all distinct wall layouts. A total of 120 of 140 candidate families passed the required edit checks. Future training and test sets must reserve these development layouts. Both palettes here have been exposed during development.

[Project proposal and experiment design](https://github.com/TuoZhang0902/NOEMA-The-Content-of-Thought)
