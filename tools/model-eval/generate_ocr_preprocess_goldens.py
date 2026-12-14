"""Independent pinned OpenCV byte oracle. No Runtime imports or font generation.

Run with the explicitly chosen frozen offline Python environment; dependencies are
never imported from a hidden venv. Output must be a new directory.
"""
import argparse
import hashlib
import json
from pathlib import Path, PureWindowsPath

import cv2
import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.assets.resolve()
    original = (root / 'ocr/asset-manifest.json').read_bytes()
    require(sha(original) == '36176c9ce1383497583117063b2ee3f326deba8658a477f49c06d75241a388df', 'Frozen raw manifest SHA mismatch')
    require(cv2.__version__ == '5.1.0', 'Pinned OpenCV 5.1.0 required')
    require(np.__version__ == '2.5.4', 'Pinned NumPy 2.5.4 required')
    manifest = json.loads(original)
    # Validate every input before creating output, including under python -O.
    records = []
    for entry in manifest['assets']:
        name = PureWindowsPath(entry['path']).name
        require(name and '/' not in name and '\\' not in name and ':' not in name, 'Unsafe raw filename')
        data = (root / 'ocr/assets' / name).read_bytes()
        require(sha(data) == entry['sha256'], 'Frozen pixel SHA mismatch: ' + name)
        w, h, stride = entry['width'], entry['height'], entry['stride_bytes']
        channels = {'Gray8': 1, 'RGB24': 3}[entry['pixel_format']]
        require(0 < w <= 4096 and 0 < h <= 4096 and stride >= w * channels, 'Raw geometry')
        require(len(data) >= (h - 1) * stride + w * channels, 'Raw effective extent')
        records.append((entry, name, data))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'pixels').mkdir()
    (args.output / 'resized').mkdir()
    result = {'schema': 'maomi.ocr-preprocess.v1', 'opencv': cv2.__version__, 'numpy': np.__version__,
              'source_manifest_sha256': sha(original), 'provenance': manifest['provenance'], 'raw_assets': [], 'cases': []}
    for entry, name, data in records:
        # Copy only independently SHA-verified raw pixels; the original absolute paths are not retained.
        (args.output / 'pixels' / name).write_bytes(data)
        raw_entry = dict(entry)
        raw_entry.update(path='pixels/' + name, bytes=len(data))
        result['raw_assets'].append(raw_entry)
        if not entry['key'].startswith('line-'):
            continue
        e = dict(entry)
        e.pop('path')
        e['path'] = 'pixels/' + name
        e['bytes'] = len(data)
        e['resize_width'] = (e['width'] * 48 + e['height'] - 1) // e['height']
        e['resize_height'] = 48
        add_case(result, args.output, e, data)
    # Independent small channel-coded, non-square, boundary and coefficient/round-tie witnesses.
    for i, (w, h, rw, rh) in enumerate([(1, 1, 7, 5), (2, 2, 3, 3), (7, 3, 11, 8), (19, 13, 8, 7), (4, 7, 9, 2), (17, 11, 32, 19), (6, 4, 3, 2), (97, 61, 77, 48), (4096, 3, 319, 48), (3, 4096, 1, 48)]):
        for fmt, channels in [('Gray8', 1), ('RGB24', 3)]:
            stride = w * channels + 3
            raw = np.full((h, stride), 0xED, np.uint8)
            for y in range(h):
                for x in range(w):
                    for c in range(channels):
                        raw[y, x * channels + c] = (x * 37 + y * 71 + c * 53 + (x * y % 5)) % 256
            data = raw.tobytes()[:(h - 1) * stride + w * channels]
            name = f'synthetic-{i}.{fmt.lower()}'
            (args.output / 'pixels' / name).write_bytes(data)
            e = dict(key=f'synthetic-{i}', pixel_format=fmt, width=w, height=h, stride_bytes=stride,
                     path='pixels/' + name, bytes=len(data), sha256=sha(data), resize_width=rw, resize_height=rh)
            add_case(result, args.output, e, data)
    (args.output / 'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'cases': len(result['cases']), 'manifest_sha256': sha((args.output / 'manifest.json').read_bytes())}))


def add_case(result, output, entry, data):
    channels = 1 if entry['pixel_format'] == 'Gray8' else 3
    a = np.ndarray((entry['height'], entry['width'], channels), np.uint8, buffer=data, strides=(entry['stride_bytes'], channels, 1))
    bgr = np.repeat(a, 3, axis=2) if channels == 1 else a[:, :, ::-1].copy()
    resized = cv2.resize(bgr, (entry['resize_width'], entry['resize_height']), interpolation=cv2.INTER_LINEAR)
    payload = resized.tobytes()
    name = f"{entry['key']}.{entry['pixel_format'].lower()}.bgr8"
    (output / 'resized' / name).write_bytes(payload)
    entry.update(resized_path='resized/' + name, resized_bytes=len(payload), resized_sha256=sha(payload))
    result['cases'].append(entry)


if __name__ == '__main__':
    main()
