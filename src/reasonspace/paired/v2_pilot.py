"""Matched A/B/C pilot with paired training maps and spatial-delta targets."""
import argparse
import gc
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from ..evaluation.evaluate import evaluate, load_dev_examples
from ..training.dataset import CONDITIONS, collate_inputs
from ..training.train import (
    DEFAULT_MODEL, DEFAULT_REVISION, build_model, dump_json, own_output,
    replace_file, restore_weights, trainable_parameters,
)
from .v2_data import SpatialTargets, make_splits, slot_errors


def extra_hashes(paths):
    found = set()
    for path in paths:
        data = json.loads(path.read_text())
        if isinstance(data, dict) and "families" in data:
            values = [h for fam in data["families"] for h in fam["map_sha256"].values()]
        elif isinstance(data, dict):
            values = [h for v in data.values() if isinstance(v, list) for h in v]
        else:
            values = data
        if not values or not all(isinstance(h, str) and len(h) == 64 and
                                 all(c in "0123456789abcdef" for c in h) for h in values):
            raise ValueError(f"Invalid layout digest list {path}")
        found.update(values)
    return found


def base_spec(project):
    previous = project / "outputs/runs/full/A_answer/run.json"
    if previous.is_file():
        return json.loads(previous.read_text())["spec"]
    # These fields are inherited unchanged from the archived round-one run.
    return {
        "base": {"model": DEFAULT_MODEL, "revision": DEFAULT_REVISION, "identity": DEFAULT_REVISION},
        "dtype": "bfloat16", "rank": 8, "alpha": 16, "weight_decay": 0.01,
    }


def v2_model(spec, device, width):
    model, processor = build_model(spec, device)
    if spec["condition"] == "B_visual":
        head = torch.nn.Linear(model.aux_head.in_features, 36 * width, device=device, dtype=torch.float32)
        torch.nn.init.zeros_(head.weight)
        torch.nn.init.zeros_(head.bias)
        model.aux_head = head
    return model, processor


def load_checkpoint(path, device):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    model, processor = v2_model(saved["spec"], device, saved["width"])
    restore_weights(model, saved["weights"])
    return model.eval(), processor, saved["spatial_rms"]


class Inputs:
    """Cache tokenization when the input shapes and reference batch agree."""
    def __init__(self, processor, root, rows, device, batch_size):
        self.proc, self.root, self.rows, self.device = processor, root, rows, device
        self.single = [collate_inputs(processor, root, [r]) for r in rows]
        first = self.single[0]
        self.cache = all(x.keys() == first.keys() and all(v.shape == first[k].shape for k,v in x.items())
                         for x in self.single)
        if self.cache:
            ids = list(range(min(batch_size, len(rows))))
            ref = collate_inputs(processor, root, [rows[i] for i in ids])
            merged = self.concat(ids)
            self.cache = all(torch.equal(v, merged[k]) for k, v in ref.items())
        if not self.cache:
            self.single.clear()

    def concat(self, ids):
        return {k:torch.cat([self.single[i][k] for i in ids], 0) for k in self.single[0]}

    def __call__(self, ids):
        if self.cache:
            packed = self.concat(ids)
        else:
            packed = collate_inputs(self.proc, self.root, [self.rows[i] for i in ids])
        return {k:v.to(self.device) for k,v in packed.items()}


def positions(rows, device):
    return torch.tensor([[6*(r-1)+c-1 for r,c in row["positions"]] for row in rows], device=device)


def forward(model, inputs, ids, width):
    result = model(inputs(ids), return_slot_states=model.aux_head is not None)
    aux = None
    if model.aux_head is not None:
        aux = model.aux_head(result["slot_states"].float())
        if model.condition == "B_visual":
            aux = aux.reshape(len(ids), 4, 36, width)
    return result["logits"], aux


def count(flags):
    flags = list(flags)
    return {"correct":sum(flags), "total":len(flags), "accuracy":sum(flags)/len(flags)}


def summarize(records):
    grouping = defaultdict(dict)
    for row in records:
        family = grouping[row["family_id"]]
        if row["variant"] in family:
            raise ValueError("Duplicate variant")
        family[row["variant"]] = row
    families = list(grouping.values())
    variants = set(families[0])
    if not {"original","relevant"}.issubset(variants) or any(set(f) != variants for f in families):
        raise ValueError("Incomplete families")
    if any(f["original"]["answer_index"] == f["relevant"]["answer_index"] for f in families):
        raise ValueError("Critical wall failed to change gold endpoint")
    return {
        "views":len(records), "families":len(families), "overall":count(r["correct"] for r in records),
        "by_variant":{v:count(f[v]["correct"] for f in families) for v in sorted(variants)},
        "primary_original_and_relevant":count(f["original"]["correct"] and f["relevant"]["correct"] for f in families),
        "changed_choices":{v:sum(f["original"]["prediction_index"] != f[v]["prediction_index"] for f in families)
                           for v in sorted(variants-{"original"})},
    }


@torch.inference_mode()
def score(model, inputs, rows, targets, args):
    model.eval()
    pos = positions(rows, inputs.device)
    records, hits, errors, repeats = [], [], [], []
    for first in range(0,len(rows),args.batch_size):
        ids = list(range(first,min(first+args.batch_size,len(rows))))
        logits, aux = forward(model,inputs,ids,args.width)
        if not torch.isfinite(logits).all() or (aux is not None and not torch.isfinite(aux).all()):
            raise ValueError("Nonfinite predictions")
        for i, vec in zip(ids,logits.cpu(),strict=True):
            row = rows[i]
            k = int(vec.argmax())
            records.append(dict(family_id=row["family_id"],variant=row["variant"],answer_index=row["answer_index"],
                                prediction_index=k,correct=k==row["answer_index"],choice_logits=vec.tolist()))
        if model.condition == "C_position":
            hits.append((aux.argmax(-1) == pos[ids]).cpu())
        if model.condition == "B_visual":
            truth, focus = targets[0][ids], targets[1][ids]
            errors.append(slot_errors(aux.cpu(),truth,focus))
            repeats.append(slot_errors(torch.zeros_like(truth),truth,focus))
    metrics = summarize(records)
    if hits:
        h = torch.cat(hits)
        metrics["positions"] = dict(correct=int(h.sum()),total=h.numel(),per_step=h.sum(0).tolist(),
                                    all_four=int(h.all(1).sum()))
    if errors:
        err, base = torch.cat(errors), torch.cat(repeats)
        moved = torch.tensor([[list(c) != list(row["start"]) for c in row["positions"]] for row in rows])
        def measure(e,b):
            total = float(b.sum())
            return dict(slots=e.numel(),mean_error=float(e.mean()),repeat_initial_error=float(b.mean()),
                        ratio=float(e.sum())/total if total else None)
        metrics["visual"] = dict(all=measure(err,base),views_beating_repeat=int((err.mean(1)<base.mean(1)).sum()))
        if moved.any():
            metrics["visual"]["moved_away"] = measure(err[moved],base[moved])
    return metrics, records


def save_rows(path, rows):
    replace_file(path,lambda p:p.write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in rows)))


def train_group(spec, args, out, root, splits, progress, device):
    condition = spec["condition"]
    model, proc = v2_model(spec,device,args.width)
    inputs = {k:Inputs(proc,root,rows,device,args.batch_size) for k,rows in splits.items()}
    targets, rms = {}, None
    if condition == "B_visual":
        encoder = SpatialTargets(model.visual,proc.image_processor,root,seed=args.seed,width=args.width)
        raw, mask = encoder.build(splits["train"])
        rms = float(slot_errors(torch.zeros_like(raw),raw,mask).mean().sqrt())
        if not math.isfinite(rms) or rms <= 0:
            raise ValueError(f"Invalid training visual RMS {rms}")
        targets["train"] = raw/rms,mask
        del raw
        z, mask = encoder.build(splits["hold"])
        targets["hold"] = z/rms,mask
        del encoder,z
    train = splits["train"]
    answers = torch.tensor([r["answer_index"] for r in train],device=device)
    pos = positions(train,device)
    params = trainable_parameters(model)
    optimizer = torch.optim.AdamW(params.values(),lr=args.lr,weight_decay=spec["weight_decay"])
    dest = out/condition
    dest.mkdir(exist_ok=True)
    g = dict(status="training",epochs=[],spatial_rms=rms)
    progress["groups"][condition] = g
    dump_json(out/"progress.json",progress)
    for epoch in range(1,args.epochs+1):
        model.train()
        order = list(range(len(train)))
        random.Random(args.seed+epoch).shuffle(order)
        sums = torch.zeros(3,device=device)
        started = time.perf_counter()
        for j in range(0,len(train),args.batch_size):
            ids = order[j:j+args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits, aux = forward(model,inputs["train"],ids,args.width)
            answer_loss = F.cross_entropy(logits,answers[ids])
            aux_loss = logits.new_zeros(())
            if condition == "B_visual":
                z, mask = targets["train"]
                aux_loss = slot_errors(aux,z[ids].to(device),mask[ids].to(device)).mean()
            if condition == "C_position":
                aux_loss = F.cross_entropy(aux.flatten(0,1),pos[ids].flatten())
            (answer_loss+args.aux_weight*aux_loss).backward()
            torch.nn.utils.clip_grad_norm_(params.values(),1.0,error_if_nonfinite=True)
            optimizer.step()
            sums += torch.stack((answer_loss.detach()*len(ids),aux_loss.detach()*len(ids),
                                 (logits.argmax(-1)==answers[ids]).sum()))
        ce,aux,acc = (sums/len(train)).tolist()
        row = dict(epoch=epoch,updates=epoch*math.ceil(len(train)/args.batch_size),answer_loss=ce,
                   aux_loss=aux,accuracy=acc,seconds=time.perf_counter()-started)
        g["epochs"].append(row)
        dump_json(out/"progress.json",progress)
        print(condition,json.dumps(row),flush=True)
    weights = {k:v.detach().cpu() for k,v in params.items()}
    checkpoint = dict(format="reasonspace-spatial-pilot-v2",spec=spec,width=args.width,
                      projection_seed=args.seed,spatial_rms=rms,weights=weights)
    replace_file(dest/"weights.pt",lambda p:torch.save(checkpoint,p))
    del weights,checkpoint,optimizer
    for split in ("train","hold"):
        metric, rows = score(model,inputs[split],splits[split],targets.get(split),args)
        save_rows(dest/f"{split}-predictions.jsonl",rows)
        g[split] = metric
    official = args.project/"data/pilot-dev-v0"
    examples = load_dev_examples(official,horizon=4)
    records, verified = evaluate(model,proc,official,examples,1,device)
    if verified["nonfinite_candidate_rows"]:
        raise ValueError("Nonfinite logits in official evaluation")
    save_rows(dest/"official-h4-predictions.jsonl",records)
    g["official_h4"] = summarize(records)
    assert g["official_h4"]["primary_original_and_relevant"] == verified["primary_original_and_relevant"]
    g["status"] = "complete"
    dump_json(dest/"metrics.json",g)
    dump_json(out/"progress.json",progress)
    print(condition,"verified",g["official_h4"]["primary_original_and_relevant"],flush=True)


def run(args):
    out = args.output.resolve()
    with own_output(out):
        path = out/"progress.json"
        conf = dict(seed=args.seed,n_train=args.n_train,n_hold=args.n_hold,epochs=args.epochs,
                    batch_size=args.batch_size,lr=args.lr,width=args.width,aux_weight=args.aux_weight,
                    project=str(args.project.resolve()),extra_paths=[str(p.resolve()) for p in args.exclude_metadata],
                    extra_hashes=sorted(extra_hashes(args.exclude_metadata)))
        conditions = CONDITIONS if args.condition == "all" else (args.condition,)
        if args.condition != "all":
            conf["condition"] = args.condition
        if path.exists():
            progress = json.loads(path.read_text())
            if not args.resume or conf != progress["config"]:
                raise FileExistsError("Use a distinct output directory or --resume with matching configuration")
            saved = json.loads((out/"split-rows.json").read_text())
            root, splits = out/saved["relative_root"],saved["splits"]
            if progress["status"] == "complete":
                return
        else:
            root,splits,info = make_splits(args.project,out,args.n_train,args.n_hold,args.seed,set(conf["extra_hashes"]))
            dump_json(out/"split-rows.json",dict(relative_root=str(root.relative_to(out)),splits=splits))
            progress = dict(config=conf,data=info,status="started",groups={},
                            protocol=("Matched A/B/C; B and C use equal numerical weights on different loss scales."
                                      if args.condition == "all" else f"Paired maps, {args.condition} only."))
            dump_json(path,progress)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cpu" and not args.allow_cpu:
            raise RuntimeError("No GPU available; --allow-cpu is for integration checks")
        base = base_spec(args.project)
        for condition in conditions:
            if progress["groups"].get(condition,{}).get("status") == "complete":
                continue
            spec = dict(base,condition=condition,seed=args.seed,learning_rate=args.lr,
                        gradient_checkpointing=False,batch_size=args.batch_size,grad_accum=1,
                        n_examples=len(splits["train"]),aux_weight=0 if condition=="A_answer" else args.aux_weight)
            for obsolete in ("manifest_sha256","training_png_sha256"):
                spec.pop(obsolete,None)
            progress["status"],progress["active"] = "running",condition
            progress.pop("error",None)
            dump_json(path,progress)
            try:
                train_group(spec,args,out,root,splits,progress,device)
            except Exception as exc:
                progress["status"],progress["error"] = "failed",repr(exc)
                dump_json(path,progress)
                raise
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        progress["status"],progress["active"] = "complete",None
        dump_json(path,progress)


def main(*, default_condition="A_answer", default_project=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=default_project or Path("."),
                        help="Directory containing data/ (default: %(default)s)")
    parser.add_argument("--condition", choices=("all", *CONDITIONS), default=default_condition,
                        help="Train one condition or all three in the historical order (default: %(default)s).")
    parser.add_argument("--output","--out",required=True,type=Path)
    parser.add_argument("--n-train",type=int,default=128)
    parser.add_argument("--n-hold",type=int,default=64)
    parser.add_argument("--seed",type=int,default=120789)
    parser.add_argument("--width",type=int,default=32)
    parser.add_argument("--epochs",type=int,default=4)
    parser.add_argument("--batch-size",type=int,default=4)
    parser.add_argument("--lr",type=float,default=2e-4)
    parser.add_argument("--aux-weight",type=float,default=1.)
    parser.add_argument("--exclude-metadata","--prior-hashes",action="append",type=Path,default=[])
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--allow-cpu",action="store_true")
    args = parser.parse_args()
    if min(args.n_train,args.n_hold,args.epochs,args.batch_size,args.width)<1 or args.lr<=0 or args.aux_weight<=0:
        parser.error("Counts and optimization settings must be positive")
    run(args)


if __name__ == "__main__":
    main()
