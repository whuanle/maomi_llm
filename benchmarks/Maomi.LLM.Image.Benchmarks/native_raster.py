"""OpenCV or libvips reference worker. Its parent sets affinity and thread budgets."""
import csv
import hashlib
import itertools
from pathlib import Path
import sys
import threading
import time

import psutil


def benchmark(root, listing, stage, workers, size, output):
    if stage == 'vips':
        sys.path.insert(0, str(root / 'ext'))
        import pyvips
        pyvips.cache_set_max(0)
        version = '.'.join(str(pyvips.version(i)) for i in range(3))

        def run(encoded):
            image = pyvips.Image.new_from_buffer(encoded, '', access='sequential').autorot()
            rgba = image.colourspace('srgb').addalpha()
            return int(rgba.write_to_memory()[0][0])
    else:
        import cv2
        import numpy as np
        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)
        version = cv2.__version__
        buffers = threading.local()

        def run(encoded):
            image = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
            if stage == 'opencv':
                return int(cv2.cvtColor(image, cv2.COLOR_BGR2RGBA)[0, 0, 0])
            height, width = image.shape[:2]
            scale = size / max(width, height)
            w, h = max(1, round(width * scale)), max(1, round(height * scale))
            x, y = (size - w) // 2, (size - h) // 2
            if w != width or h != height:
                image = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
            if stage == 'opencv-reuse':
                if not hasattr(buffers, 'tensor'):
                    buffers.tensor = np.empty((3, size, size), dtype=np.float32)
                tensor = buffers.tensor
                tensor[:, :y, :].fill(114 / 255.)
                tensor[:, y+h:, :].fill(114 / 255.)
                tensor[:, y:y+h, :x].fill(114 / 255.)
                tensor[:, y:y+h, x+w:].fill(114 / 255.)
                np.divide(image[:, :, ::-1].transpose(2, 0, 1), np.float32(255.),
                          out=tensor[:, y:y+h, x:x+w])
                return int(tensor[0, size // 2, size // 2].view(np.int32))
            bordered = cv2.copyMakeBorder(image, y, size - h - y, x, size - w - x,
                                          cv2.BORDER_CONSTANT, value=(114, 114, 114))
            tensor = cv2.dnn.blobFromImage(bordered, 1 / 255., swapRB=True)
            return int(tensor[0, 0, size // 2, size // 2].view(np.int32))

    if stage.startswith('cv-'):
        def run(image):
            h, w = image.shape[:2]
            if stage == 'cv-crop':
                return int(image[:h // 2, :w // 2, :].copy()[0, 0, 0])
            if stage == 'cv-convert':
                return int(cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)[0, 0, 0])
            if stage == 'cv-gray':
                return int(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)[0, 0])
            if stage == 'cv-to-nchw':
                blob = cv2.dnn.blobFromImage(image, 1 / 255.)
                return int(blob[0, 0].flat[w * h // 2].view(np.int32))
            if stage == 'cv-letterbox':
                scale = size / max(w, h)
                w, h = max(1, round(w * scale)), max(1, round(h * scale))
                x, y = (size - w) // 2, (size - h) // 2
                resized = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
                bordered = cv2.copyMakeBorder(resized, y, size - h - y, x, size - w - x,
                                              cv2.BORDER_CONSTANT, value=(114, 114, 114))
                return int(bordered[size // 2, size // 2, 0])
            method = {'cv-nearest': cv2.INTER_NEAREST_EXACT, 'cv-bilinear': cv2.INTER_LINEAR,
                      'cv-area': cv2.INTER_AREA}[stage]
            if not hasattr(buffers, 'resized'):
                buffers.resized = np.empty((size, size, 3), dtype=np.uint8)
            cv2.resize(image, (size, size), dst=buffers.resized, interpolation=method)
            return int(buffers.resized[0, 0, 0])

    def load(path):
        samples = []
        for fields in csv.reader(path.read_text(encoding='utf8').splitlines(), delimiter='\t'):
            digest, filename, _ = fields
            data = Path(filename).read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(filename)
            if stage.startswith('cv-'):
                bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                conversion = cv2.COLOR_BGR2RGBA if stage == 'cv-convert' else cv2.COLOR_BGR2RGB
                data = cv2.cvtColor(bgr, conversion)
            samples.append((digest, data))
        return samples

    pictures = load(listing)
    warm = load(Path(str(listing) + '.warm'))
    t0 = time.perf_counter()
    run(warm[0][1])
    first_ms = 1000 * (time.perf_counter() - t0)
    for i in range(max(24, workers)):
        run(warm[i % len(warm)][1])
    measurements = [None] * len(pictures)
    counter = itertools.count()
    gate = threading.Barrier(workers + 1)
    start = threading.Event()

    def worker(index):
        gate.wait()
        start.wait()
        while True:
            i = next(counter)
            if i >= len(pictures):
                return
            digest, data = pictures[i]
            begin = time.perf_counter()
            check = run(data)
            finish = time.perf_counter()
            measurements[i] = (digest, index, 1000 * (begin - origin), 1000 * (finish - begin), check)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(workers)]
    for thread in threads:
        thread.start()
    gate.wait()
    cpu = time.process_time()
    origin = time.perf_counter()
    start.set()
    for thread in threads:
        thread.join()
    elapsed = time.perf_counter() - origin
    cpu = time.process_time() - cpu
    memory = psutil.Process().memory_info()
    if any(row is None for row in measurements):
        raise RuntimeError(f'{stage} worker failed')
    with output.open('w', encoding='utf8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['sha256', 'worker', 'start_ms', 'latency_ms', 'checksum'])
        writer.writerows(measurements)
    print('elapsed_ms,cpu_ms,bytes,peak_bytes,gen0,gen1,gen2,first_ms,warmup_ms,avx2,avx512,runtime')
    print(f'{elapsed*1000},{cpu*1000},,{getattr(memory, "peak_wset", memory.rss)},,,,'
          f'{first_ms},{(origin-t0)*1000},,,{version}')


if __name__ == '__main__':
    benchmark(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]),
              int(sys.argv[5]), Path(sys.argv[6]))
