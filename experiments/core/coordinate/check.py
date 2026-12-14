import sys, tempfile, json, torch
from pathlib import Path
from src import train, dataset, evaluate
from src.model import load_image_processor
sys.path.insert(0,'tests')
from tiny_training_fixture import create_fixture

torch.set_num_threads(3)
data = Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    create_fixture(root/'model')
    import shutil
    for split in ['train','val']:
        (root/f'{split}.jsonl').write_text(''.join((data/f'{split}.jsonl').open().readlines()[:4]))
        for line in (root/f"{split}.jsonl").read_text().splitlines():
            row = json.loads(line)
            for name in [row["image"], *row["frames"]]:
                (root/name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(data/name, root/name)
    for group in ('A_answer','B_visual','C_position'):
        args = train.parse_args(f'--model {root}/model --data-dir {root} --condition {group} --output-dir {root}/{group} --epochs 1 --batch-size 2 --grad-accum 1 --validate-each-epoch --gradient-checkpointing --lr-schedule cosine --lr 0.0001 --min-lr 0.00001 --max-steps 1'.split())
        train.train(args)
        args.resume = True
        args.max_steps = None
        train.train(args)
        model,proc = train.load_for_inference(root/group/'best.pt','cpu')
        rows = dataset.load_training_rows(root,group)
        import copy
        alt = copy.deepcopy(rows)
        for r in alt:
            r['input']['choices'].reverse()
            r['target']['positions'][-1] = [6,6]
        x = dataset.collate_inputs(proc,root,rows)
        y = dataset.collate_inputs(proc,root,alt)
        assert all(torch.equal(x[k],y[k]) for k in x)
        a,_ = evaluate.coordinate_scores(model,proc,root,rows,2,'cpu',False)
        b,_ = evaluate.coordinate_scores(model,proc,root,alt,2,'cpu',False)
        assert [r['prediction_index'] for r in a]==[r['prediction_index'] for r in b]
        print(group,'resume, best, greedy and isolation OK')
    if len(sys.argv)>2:
        p = load_image_processor(Path(sys.argv[2]))
        p.coordinate_mode=True
        print('Production token IDs',dataset.prepare_processor(p))
        print(dataset.render_prompt(p,rows[0]['input']))
    from compare import summarize
    # The same loader must still score historical 4-way checkpoints.
    spec = json.loads((root/'A_answer/run.json').read_text())['spec']
    del spec['answer_format']
    mcq, proc = train.build_model(spec, torch.device('cpu'))
    assert 'Answer with one letter.' in dataset.render_prompt(proc,rows[0]['input'])
    assert mcq(dataset.collate_inputs(proc,root,rows))['logits'].shape==(4,4)
    fake={}
    for key in ['mcq_A','mcq_B','mcq_C','digits_A','digits_B','digits_C']:
        fake[key]=[dict(family_id=f'fresh-{i:03}',variant=v,gold_cell=int(v=='relevant'),
                        pred_cell=int(v=='relevant' and key=='digits_C'))
                   for i in range(120) for v in dataset.VARIANTS]
    assert summarize(fake)['interaction_C-A']['pp']==100
    print('MCQ and paired scoring OK')
