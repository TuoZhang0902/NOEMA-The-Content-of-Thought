"""Phase 2 v0.2 reference interface, one map at a time. No backbone/cache."""
import torch
from torch.nn import functional as F


def feedback(table, index):
    if type(index) is not int or not 0 <= index < 36:
        raise ValueError("expected a hard class 0..35")
    if table.num_embeddings != 36:
        raise ValueError("expected 36 rows")
    return table(torch.tensor(index, device=table.weight.device))


def rollout(step, image, actions, table, *, teacher=None, patch=None):
    """step(image, prev_embedding_or_None, current_action) -> [36] logits."""
    if len(actions) != 4 or any(a not in ("up", "down", "left", "right") for a in actions):
        raise ValueError("expected four moves")
    if teacher is not None and (len(teacher) != 4 or patch is not None):
        raise ValueError("teacher mode requires four labels and no intervention")
    if patch is not None and patch[0] not in (1, 2, 3):
        raise ValueError("patch only before a successor")
    prev, pred, losses = None, [], []
    for k, action in enumerate(actions, 1):
        z = step(image, prev, action)
        if z.shape != (36,) or not torch.isfinite(z).all():
            raise ValueError("invalid logits")
        index = int(z.detach().argmax().item())
        pred.append(index)
        if teacher is not None:
            index = teacher[k - 1]
            if type(index) is not int or not 0 <= index < 36:
                raise ValueError("invalid teacher label")
            losses.append(F.cross_entropy(z, z.new_tensor(index, dtype=torch.long)))
        elif patch is not None and k == patch[0]:
            index = patch[1]
        if k < 4:
            prev = feedback(table, index)
    return pred, torch.stack(losses).mean() if losses else None
