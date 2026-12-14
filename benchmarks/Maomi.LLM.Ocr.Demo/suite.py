"""Build the portable input folder or run one clean benchmark suite. Python 3.8+."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

LINES = ('v3-en', 'v3-zh', 'v4', 'v5')
CONFIGS = [(family, mode, count, 4) for family in LINES
           for mode, count in [('scalar', 1), ('auto', 1), ('auto', 2)]] + [('oxr', 'auto', 1, 1)]
RECHECK = [('v4', 'auto', 2, 4), ('v4', 'auto', 1, 4)]


def prepare(bundle, models, v4):
    root = Path(__file__).resolve().parents[2]
    fixtures = root / 'tests/fixtures/real-models/ocr'
    (bundle / 'fixtures/pixels').mkdir(parents=True, exist_ok=True)
    shutil.copyfile(fixtures / 'manifest.json', bundle / 'fixtures/manifest.json')
    for picture in (fixtures / 'pixels').glob('*.rgb24'):
        if picture.name.startswith(('page-', 'line-')):
            shutil.copyfile(picture, bundle / 'fixtures/pixels' / picture.name)
    for family, folder in [('v3-en', 'pp-ocrv3-rec-en'), ('v3-zh', 'pp-ocrv3-rec-zh'),
                           ('v5', 'pp-ocrv5-mobile-rec-onnx')]:
        shutil.copyfile(models / folder / 'model-f32.gguf', bundle / (family + '.gguf'))
    shutil.copyfile(v4, bundle / 'v4.gguf')
    (bundle / 'oxr').mkdir(exist_ok=True)
    companions = root / 'src/Maomi.LLM.Runtime.Ocr.Oxr/Resources/companions.json'
    for name in ['model.safetensors', 'LICENSE'] + [item['name'] for item in json.loads(companions.read_bytes())]:
        shutil.copyfile(models / 'oxr-1.0' / name, bundle / 'oxr' / name)
    shutil.copyfile(__file__, bundle / 'suite.py')


def run(bundle, out, dotnet, configs):
    out.mkdir(parents=True, exist_ok=False)
    files = sorted((bundle / 'app').glob('Maomi*.dll')) + sorted((bundle / 'app').glob('*.json'))
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (out / 'build.json').write_text(json.dumps(hashes, indent=2), encoding='utf8')
    for family, mode, workers, rounds in configs:
        key = f'{family}-{mode}-{workers}'
        print('Running', key, flush=True)
        model = 'oxr/model.safetensors' if family == 'oxr' else family + '.gguf'
        subprocess.run([dotnet, bundle / 'app/Maomi.LLM.Ocr.Demo.dll', family, bundle / model,
                        bundle / 'fixtures', mode, str(workers), str(rounds), out / (key + '.json')], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare', type=Path, metavar='MODEL_ROOT')
    action.add_argument('--run', type=Path, metavar='NEW_OUTPUT_DIR')
    action.add_argument('--recheck-v4', type=Path, metavar='NEW_OUTPUT_DIR')
    parser.add_argument('--v4', type=Path, default=Path('artifacts/models/gguf/rec-f32.gguf'))
    parser.add_argument('--dotnet', default='dotnet')
    args = parser.parse_args()
    if args.prepare:
        prepare(args.bundle, args.prepare, args.v4)
    elif args.run:
        run(args.bundle, args.run, args.dotnet, CONFIGS)
    else:
        run(args.bundle, args.recheck_v4, args.dotnet, RECHECK)
