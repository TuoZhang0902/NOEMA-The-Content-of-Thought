# Matched wall experiment
Question fixed before inference. Does stronger position supervision improve tracking as much when a wall prevents a move as when the same move succeeds?

For each of 800 fresh pairs, hold the start, actions, wall count and rendering fixed. Move one off-path wall onto the intended destination of move t. The control completes all four moves. The edit blocks only t. Balance t, direction and wall count. Exclude the 3,480 layouts from the pilot, train-v2, Experiment 2 and Experiment 3. For t < 4 both endpoints remain open on both maps.

Use C1 and C2 at epoch five, with auxiliary weights 0.1 and 0.5, respectively. Score the exact position from each model's own head at move t. The primary contrast is the C2 minus C1 change on blocked views minus the same change on matched controls for t = 1, 2, 3 pooled. Keep the fourth step separate because it is the final position and the edit closes the original endpoint. Compute paired percentile intervals from 10,000 resamples of whole pairs within each t. Negative values mean smaller gains on blocked moves.

Report final coordinate accuracy and the fraction of pairs with both endpoints correct as secondary outcomes. A blocked-view answer equal to the control endpoint is a descriptive error category. It does not identify an internal strategy. Use the original coordinate decoder with greedy row followed by column. No tuning or model selection on these maps. Treat this as an exploratory follow-up to a validation-set observation. Intervals reflect map sampling for fixed checkpoints only.
