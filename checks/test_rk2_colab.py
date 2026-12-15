"""Exercise the exact notebook runner and device selection without starting a model."""
import ast
import base64
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
import zlib

from script.rk2 import ROOT


class Colab(unittest.TestCase):
    def setUp(self):
        nb = json.loads((ROOT/'notebooks/RK2_T4.ipynb').read_text())
        self.code = next(''.join(c['source']) for c in nb['cells'] if 'def run(script,' in ''.join(c['source']))
        payload = re.search(r"b64decode\('([^']+)'",self.code).group(1)
        self.sources = json.loads(zlib.decompress(base64.b64decode(payload)))

    def test_cuda_map_in_bundle(self):
        for name in ('script/rk2.py','script/rk2_train.py'):
            self.assertEqual(self.sources[name], (ROOT/name).read_text())
        tree = ast.parse(self.sources['script/rk2.py'])
        device_map, = [node.value for node in ast.walk(tree)
                       if isinstance(node,ast.keyword) and node.arg=='device_map']
        expr = compile(ast.Expression(device_map), '<device_map>', 'eval')
        for device,expected in [('cuda',0),('mps','mps')]:
            context = dict(args=SimpleNamespace(device=device),gpu=device=='cuda',
                           torch=SimpleNamespace(cuda=SimpleNamespace(current_device=lambda:0)))
            self.assertEqual(eval(expr,context),{'':expected})

    def test_runner_streams_and_preserves_stderr(self):
        runner, = [n for n in ast.parse(self.code).body if isinstance(n,ast.FunctionDef) and n.name=='run']
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work/'script').mkdir()
            (work/'script/probe.py').write_text(
                'import sys\nprint("stdout marker")\n'
                'if sys.argv[1]=="fail": raise ValueError("stderr marker")\n')
            namespace = dict(work=work,sys=sys,subprocess=subprocess)
            exec(compile(ast.Module([runner],type_ignores=[]), '<notebook>', 'exec'),namespace)
            output = StringIO()
            with redirect_stdout(output):
                namespace['run']('probe','ok')
                with self.assertRaisesRegex(RuntimeError,'ValueError: stderr marker'):
                    namespace['run']('probe','fail')
            self.assertIn('stdout marker',(work/'probe_ok.log').read_text())
            for message in ['stdout marker','Traceback','ValueError: stderr marker']:
                self.assertIn(message,output.getvalue())
                self.assertIn(message,(work/'probe_fail.log').read_text())

    def test_grad_scaler_state(self):
        from script.rk2_train import set_fp16_scale
        import torch
        # No device allocation, model or optimizer. Verify PyTorch's actual state API.
        scaler = torch.amp.GradScaler('cpu', init_scale=65536.0)
        original = scaler.state_dict()
        with redirect_stdout(StringIO()):
            set_fp16_scale(scaler)
        self.assertEqual(scaler.state_dict(), dict(original, scale=16.0))
        self.assertEqual(scaler.get_scale(),16.0)
        with self.assertRaisesRegex(ValueError,'active FP16'):
            set_fp16_scale(None)

    def test_skipped_optimizer_step_is_a_failure(self):
        from script.rk2_train import record_update
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            out = Path(tmp)
            updates = []
            acc = SimpleNamespace(scaler=SimpleNamespace(get_scale=lambda:16.),
                                  optimizer_step_was_skipped=False)
            record_update(acc,updates,out)
            acc.optimizer_step_was_skipped = True
            acc.scaler.get_scale = lambda:8.
            with self.assertRaisesRegex(ValueError,'step 2 skipped'):
                record_update(acc,updates,out)
            self.assertEqual(json.loads((out/'fp16_steps.json').read_text()),[
                {'step':1,'scale_after':16.,'skipped':False},
                {'step':2,'scale_after':8.,'skipped':True}])
            self.assertFalse((out/'metrics.json').exists())
