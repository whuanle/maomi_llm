"""Check OpenCV output bytes and OpenCV + NumPy tensors outside timed sections."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from vision_report import read_csv, write_csv


def compare(root, count, size):
    files = json.loads((root / 'manifest.json').read_text(encoding='utf8'))['files']
    expected = {row['sha256']: row for row in read_csv(root / 'opt-verification.csv')}
    photos = [row for row in files if row['group'] == 'photo'][:count]
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    rows = []
    for photo in photos:
        data = Path(photo['path']).read_bytes()
        identity = hashlib.sha256(data).hexdigest()
        if identity != photo['sha256']:
            raise ValueError(photo['path'])
        ref = expected[identity]
        bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)
        rgba_hash = hashlib.sha256(rgba).hexdigest()
        height, width = bgr.shape[:2]
        scale = size / max(width, height)
        w, h = max(1, round(width * scale)), max(1, round(height * scale))
        x, y = (size - w) // 2, (size - h) // 2
        resized = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_LINEAR)
        padded = cv2.copyMakeBorder(resized, y, size - h - y, x, size - w - x,
                                    cv2.BORDER_CONSTANT, value=(114, 114, 114))
        tensor = np.empty((3, size, size), dtype=np.float32)
        np.divide(padded[:, :, ::-1].transpose(2, 0, 1), np.float32(255.), out=tensor)
        tensor_hash = hashlib.sha256(tensor).hexdigest()
        rows.append(dict(sha256=identity, rgba_sha256=rgba_hash, nchw_sha256=tensor_hash,
                         same_rgba=rgba_hash == ref['rgba_sha256'], same_yolo=tensor_hash == ref['yolo_sha256']))
    write_csv(root / 'opencv-parity.csv', rows)
    print(cv2.__version__, np.__version__, len(rows), 'files, identical RGBA:',
          sum(r['same_rgba'] for r in rows), 'identical YOLO input:', sum(r['same_yolo'] for r in rows))


def verify_vips(root, count):
    sys.path.insert(0, str(root / 'ext'))
    import pyvips
    pyvips.cache_set_max(0)
    files = json.loads((root / 'manifest.json').read_text(encoding='utf8'))['files']
    expected = {r['sha256']: r['rgba_sha256'] for r in read_csv(root / 'opt-verification.csv')}
    rows = []
    for item in [f for f in files if f['group'] == 'photo'][:count]:
        data = Path(item['path']).read_bytes()
        identity = hashlib.sha256(data).hexdigest()
        if identity != item['sha256']:
            raise ValueError(item['path'])
        image = pyvips.Image.new_from_buffer(data, '', access='sequential').autorot()
        pixels = image.colourspace('srgb').addalpha().write_to_memory()
        digest = hashlib.sha256(pixels).hexdigest()
        rows.append(dict(sha256=identity, rgba_sha256=digest, same_rgba=digest == expected[identity]))
    write_csv(root / 'vips-parity.csv', rows)
    print('libvips', len(rows), 'files, identical RGBA:', sum(r['same_rgba'] for r in rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--count', type=int, default=1024)
    parser.add_argument('--vips', action='store_true', help='Check the optional pyvips reference instead')
    args = parser.parse_args()
    if args.vips:
        verify_vips(args.root, args.count)
    else:
        compare(args.root, args.count, 640)
