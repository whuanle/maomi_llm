"""Offline independent references from fixed original weights and pinned upstream sources.
Never reads Maomi predictions. Existing source, model and fixture files are read-only.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

REPO = Path(__file__).resolve().parents[2]
OLD = REPO / 'artifacts/jevos-inference-migration/20261209-model-expansion-01a25920'
MODELS = Path('G:/models/maomi-bench')
ap = argparse.ArgumentParser()
ap.add_argument('--output', type=Path, required=True)
args = ap.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
torch.set_num_threads(4)

def save(name, rows):
    (args.output / name).write_text(json.dumps(rows, ensure_ascii=False, indent=1), 'utf8')

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result

@torch.inference_mode()
def verdict():
    # Import the fixed upstream renderer and actual chunk/aggregation methods through their package.
    import types
    root = OLD / 'upstream/Manavarya09--verdict'
    pkg = types.ModuleType('verdict'); pkg.__path__ = []; sys.modules['verdict'] = pkg
    engines = types.ModuleType('verdict.engines'); engines.__path__ = []; sys.modules['verdict.engines'] = engines
    for name, file in [('verdict.types', 'src--verdict--types.py'), ('verdict.engines.base', 'src--verdict--engines--base.py'),
                       ('verdict.engines.device', 'src--verdict--engines--device.py'), ('verdict.jev', 'src--verdict--jev.py'),
                       ('verdict.engines.embed', 'src--verdict--engines--embed.py')]:
        path = root / file
        if not path.exists(): path = args.output.parent / 'upstream-extra' / file.removeprefix('src--verdict--engines--')
        module(name, path)
    from verdict.jev import render_state
    from verdict.engines.embed import EmbedEngine
    folder = MODELS / 'verdict-small'
    model = AutoModel.from_pretrained(folder, local_files_only=True, attn_implementation='eager').float().eval()
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    states = [None, True, 2, 1.5, ' {"ok": true, "meta": {"n": null}, "tags": [1, false]} ',
              {'account': {'paid': True, 'balance': 1.5}, 'tags': ['中', None, False], 'items': [{'a': 1}, [2, 3]], 'empty': []},
              ['hello', {'x': [True, None]}, None], 'hello ' * 504, 'hello ' * 505, 'billing refund. ' * 500,
              '中文退款配送。' * 400, "hello , world ! I 'm here . They 're ready ? " * 100]
    for target in [504, 505]:
        state = next('中' * n for n in range(target - 8, target + 9) if len(tok('中' * n, add_special_tokens=False)['input_ids']) == target)
        states.append(state)
    old_tokens = json.loads((OLD / 'verdict-small-tokenizer-reference.json').read_text('utf8'))
    save('verdict-decode-reference.json', {'tokenizerSha256': digest(folder / 'tokenizer.json'),
         'tokenizerConfigSha256': digest(folder / 'tokenizer_config.json'),
         'cases': [{'ids': row['ids'], 'text': tok.decode(row['ids'], skip_special_tokens=False)} for row in old_tokens['cases']]})
    class Encoder:
        max_seq_length = 512
        tokenizer = tok
        def encode(self, texts, **kwargs):
            vectors = []
            for text in texts:
                data = tok(text, truncation=True, max_length=512, return_tensors='pt')
                out = model(**data).last_hidden_state.mean(1)
                out = torch.nn.functional.normalize(torch.nn.functional.normalize(out, dim=1), dim=1)
                vectors.append(out[0].numpy())
            return np.stack(vectors)
    engine = EmbedEngine.__new__(EmbedEngine)
    engine.model = Encoder(); engine.q_prefix = 'query: '; engine.batch_size = 1
    rows = []
    for i, state in enumerate(states):
        text = render_state(state)
        chunks = engine._chunks(text)
        aggregate = engine._embed_inputs_uncached([text])[0]
        opts = engine.model.encode(['passage: Classify. Payments and refunds', 'passage: Classify. Errors and outages'])
        z = opts @ aggregate * 20
        p = np.exp(z.astype(np.float64) - float(z.max())); p /= p.sum()
        rows.append({'id': f'verdict-extension-{i}', 'state': state, 'rendered': text,
                     'chunks': chunks, 'ids': [tok('query: ' + c, truncation=True, max_length=512)['input_ids'] for c in chunks],
                     'aggregate': aggregate.tolist(), 'logits': z.tolist(), 'probabilities': p.tolist()})
        save('verdict-extension.json', {'sourceSha256': digest(folder / 'model.safetensors'), 'cases': rows})
        print('VERDICT', i, 'chunks', len(chunks), flush=True)

@torch.inference_mode()
def watt():
    sys.path.insert(0, str(OLD / 'reference_vendor'))
    from watt_flash.model import WattModel
    from watt_flash.layout import Layout, collate
    from watt_flash.calibrate import probabilities
    folder = MODELS / 'watt-flash-0.1'
    tok = AutoTokenizer.from_pretrained(folder / 'tokenizer', local_files_only=True)
    tok.model_max_length = 1 << 30
    layout = Layout(tok, max_len=8192)
    model = WattModel.load(str(folder), 'cpu').float().eval()
    rows = []
    question = {'type': 'choice', 'instructions': 'Classify.', 'criteria': {'billing': 'Payments and refunds', 'technical': 'Errors and outages'}}
    for target, multi in [(512, False), (513, False), (1024, True), (8192, False)]:
        qs = {'route': question}
        if multi:
            qs['check'] = {'type': 'noul', 'instructions': 'Is a refund requested?'}
            qs['sentiment'] = {'type': 'score', 'instructions': 'Rate sentiment.', 'criteria': ['negative', 'neutral', 'positive']}
        empty = layout.pack_request('', qs)
        # Each Chinese character is one token for this frozen tokenizer; verify rather than assume.
        n = target - len(empty)
        state = '中' * n
        packed = layout.pack_request(state, qs)
        assert len(packed) == target, (target, len(packed))
        batch = collate([packed], layout.pad)
        started = time.perf_counter()
        logits = model(batch).float().numpy()
        answers = []
        for index, (qid, q) in enumerate(qs.items()):
            z = logits[index, :len(packed.markers[index])]
            answers.append({'id': qid, 'logits': z.tolist(), 'probabilities': probabilities(z, packed.qtypes[index], model.cfg.temperature).tolist()})
        rows.append({'id': f'watt-{target}', 'request': {'state': state, 'questions': qs}, 'ids': packed.input_ids,
                     'positions': packed.position_ids, 'segments': packed.segment_ids, 'markers': packed.markers,
                     'answers': answers, 'oracleSeconds': time.perf_counter() - started})
        save('watt-extension.json', {'sourceSha256': digest(folder / 'model.safetensors'), 'cases': rows})
        print('WATT', target, 'seconds', rows[-1]['oracleSeconds'], flush=True)
    # Layout admits per-question <=8192, while Maomi also enforces total <=8192 explicitly.
    save('source-hashes.json', [{'path': str(p.relative_to(REPO)), 'sha256': digest(p)} for p in sorted((OLD / 'upstream').rglob('*.py'))])

verdict()
watt()
