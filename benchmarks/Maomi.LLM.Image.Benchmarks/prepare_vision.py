"""Prepare a reproducible mixed raster corpus without distributing third-party pictures."""
import hashlib
import json
from pathlib import Path
import random
import sys

from PIL import Image, ImageOps, JpegImagePlugin, __version__

SEED = 20261223
SIZES = [(32, 32), (224, 224), (320, 320), (640, 640), (1280, 720), (1920, 1080),
         (2560, 1440), (3840, 2160), (5121, 3073), (4095, 49), (53, 4093), (513, 327)]
URL = 'https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz'


def convert(photo, output, index, size):
    with Image.open(photo) as original:
        frame = ImageOps.fit(original.convert('RGB'), size, Image.Resampling.BICUBIC)
    # Every output uses a different photograph, including controls at the same size.
    kind = index % 16
    settings = {}
    suffix = 'jpg'
    if kind < 9:
        settings = dict(quality=[45, 78, 95][kind // 3], subsampling=kind % 3, progressive=kind in (1, 5))
        if kind == 7:
            frame = frame.convert('L')
        if kind == 8:
            orientation = Image.Exif()
            orientation[274] = index // 16 % 8 + 1
            settings['exif'] = orientation
    elif kind < 12:
        suffix = 'png'
        settings = dict(compress_level=[0, 3, 9][kind - 9])
        if kind == 9:
            frame = frame.convert('L')
    elif kind < 14:
        suffix = 'webp'
        settings = dict(quality=85, method=1, lossless=kind == 13)
    else:
        suffix = 'bmp' if kind == 14 else 'gif'
    if kind in (11, 12):
        frame.putalpha(Image.linear_gradient('L').resize(size))
    target = output / f'{index:04d}-{size[0]}x{size[1]}.{suffix}'
    frame.save(target, **settings)
    settings.pop('exif', None)
    return target, settings


def prepare(source, destination):
    source = source.resolve()
    destination = destination.resolve()
    derived = destination / 'mixed'
    derived.mkdir(parents=True, exist_ok=True)
    credits = dict(line.split(' ', 1) for line in (source / 'LICENSE.txt').read_text(encoding='utf8').splitlines()
                   if '.jpg ' in line)
    originals = sorted(source.rglob('*.jpg'), key=lambda p: p.relative_to(source).as_posix())
    rng = random.Random(SEED)
    rng.shuffle(originals)
    records = []
    for i, photo in enumerate(originals):
        original = photo.relative_to(source).as_posix()
        path, settings = photo, {}
        group = 'tune' if i < 128 else 'photo'
        records.append((original, path, group, settings))
        if 128 <= i < 128 + len(SIZES) * 16:
            j = i - 128
            path, settings = convert(photo, derived, j, SIZES[j // 16])
            records.append((original, path, 'mixed', settings))
    rng.shuffle(records)
    seen = set()
    manifest = []
    for original, path, group, settings in records:
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        with Image.open(path) as frame:
            entry = dict(path=path.as_posix(), source=original, credit=credits[original],
                         license='CC-BY-2.0', label=original.split('/')[0], group=group,
                         format=frame.format, width=frame.width, height=frame.height, mode=frame.mode,
                         orientation=frame.getexif().get(274, 1), bytes=len(data), sha256=digest,
                         progressive=bool(frame.info.get('progressive')),
                         sampling=JpegImagePlugin.get_sampling(frame) if frame.format == 'JPEG' else None,
                         settings=settings)
            manifest.append(entry)
    assert len(manifest) >= 3500
    metadata = dict(seed=SEED, source=URL, pillow=__version__, files=manifest)
    (destination / 'manifest.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf8')
    print('Unique files:', len(manifest), 'bytes:', sum(item['bytes'] for item in manifest))


if __name__ == '__main__':
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
