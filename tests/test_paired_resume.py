"""Real small-model checks for epoch resume and immutable paired inputs."""
from importlib.util import find_spec
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

INSTALLED=all(find_spec(x) for x in ('torch','transformers','peft','tokenizers'))


@unittest.skipUnless(INSTALLED,'Install training dependencies')
class PairedResumeTests(unittest.TestCase):
    def test_epoch_resume_matches_uninterrupted_training_and_detects_mutation(self):
        import sys
        import torch
        from tiny_training_fixture import create_fixture
        from src.data.generate import generate_pilot
        from src.reasonspace.paired import v2_pilot as v2
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);create_fixture(root/'model')
            project=root/'project';dev=project/'data/pilot-dev-v0'
            metadata=generate_pilot(dev,one_step=0,four_step=2)
            (project/'data/train-v1').mkdir()
            excluded=[h for f in metadata['families'] for h in f['map_sha256'].values()]
            (project/'data/train-v1/split_layouts.json').write_text(json.dumps(dict(training_originals_in_manifest_order=[],development_layouts=excluded,unrendered_training_family_edits=[])))
            def run(out,*options):
                argv=['paired','--project',str(project),'--output',str(out),'--condition','A_answer','--model',str(root/'model'),'--n-train','2','--n-hold','2','--epochs','2','--batch-size','2','--width','2','--allow-cpu','--gradient-checkpointing',*options]
                with patch.object(sys,'argv',argv):v2.main()
            continuous=root/'continuous';resumed=root/'resumed'
            run(continuous)
            writer=v2.replace_file
            interrupted=False
            def interrupt_after_checkpoint(path,fn):
                nonlocal interrupted
                writer(path,fn)
                if path.name=='training-state.pt' and not interrupted:
                    interrupted=True
                    raise RuntimeError('Simulated interruption after first durable epoch')
            with patch.object(v2,'replace_file',side_effect=interrupt_after_checkpoint):
                with self.assertRaisesRegex(RuntimeError,'Simulated interruption'):run(resumed)
            saved=torch.load(resumed/'A_answer/training-state.pt',weights_only=True)
            self.assertEqual(saved['completed_epochs'],1)
            run(resumed,'--resume')
            a=torch.load(continuous/'A_answer/weights.pt',weights_only=True)['weights']
            b=torch.load(resumed/'A_answer/weights.pt',weights_only=True)['weights']
            for name in a:self.assertTrue(torch.equal(a[name],b[name]),name)
            hist=json.loads((resumed/'progress.json').read_text())['groups']['A_answer']['epochs']
            self.assertEqual([x['epoch'] for x in hist],[1,2])
            self.assertTrue(all('train_pairs_correct' in x for x in hist))
            # Validation runs even when the prior run is already complete.
            inp=json.loads((resumed/'data/train.jsonl').read_text().splitlines()[0])['image']
            p=resumed/'data'/inp;p.write_bytes(p.read_bytes()+b'changed')
            with patch.object(v2,'v2_model',side_effect=AssertionError('Must reject before loading a model')):
                with self.assertRaisesRegex(ValueError,'changed'):run(resumed,'--resume')
            p.write_bytes(p.read_bytes()[:-7])
            # The redundant snapshot must not silently replace canonical rows.
            snap=resumed/'split-rows.json';d=json.loads(snap.read_text());d['splits']['train'][0]['answer_index']=(d['splits']['train'][0]['answer_index']+1)%4;snap.write_text(json.dumps(d))
            with self.assertRaisesRegex(ValueError,'changed'):run(resumed,'--resume')

