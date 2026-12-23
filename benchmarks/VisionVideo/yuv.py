"""Experimental 3:1 reduction directly from 4:2:0 planes into letterboxed CHW.

The reference uses the same decoded picture through PyAV swscale and RGB center
sampling. Native AVFrame decoding, remapping to synthetic NV12 and error analysis
are excluded from the timings. The prototype runs only in this benchmark.
"""
import argparse
import csv
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter_ns

import av
import numpy as np


def plane_view(plane):
    return np.ndarray((plane.height, plane.width), np.uint8, buffer=plane, strides=(plane.line_size, 1))


def convert(y, u, v, matrix, full_range, destination):
    # The bilinear center of output i is exactly source 3*i+1 for this ratio.
    # Chroma is replicated over a 2x2 block here, a potential source of disagreement.
    luma = y[1::3, 1::3].astype(np.float32)
    chroma_rows = (np.arange(360) * 3 + 1) // 2
    chroma_columns = (np.arange(640) * 3 + 1) // 2
    idx = np.ix_(chroma_rows, chroma_columns)
    cb, cr = u[idx].astype(np.float32) - 128, v[idx].astype(np.float32) - 128
    if not full_range:
        luma = (luma - 16) * (255 / 219)
        cb *= 255 / 224
        cr *= 255 / 224
    kr, kb = (0.299, 0.114) if matrix == "601" else (0.2126, 0.0722)
    kg = 1 - kr - kb
    destination[:, :140].fill(114 / 255)
    destination[:, 500:].fill(114 / 255)
    red, green, blue = destination[:, 140:500]
    np.add(luma, 2 * (1 - kr) * cr, out=red)
    np.subtract(luma, 2 * kb * (1 - kb) / kg * cb + 2 * kr * (1 - kr) / kg * cr, out=green)
    np.add(luma, 2 * (1 - kb) * cb, out=blue)
    content = destination[:, 140:500]
    np.rint(content, out=content)
    np.clip(content, 0, 255, out=content)
    content /= 255


def reference(frame, destination, **options):
    rgb = frame.to_ndarray(format="rgb24", **options)
    destination[:, :140].fill(114 / 255)
    destination[:, 500:].fill(114 / 255)
    np.divide(rgb[1::3, 1::3].transpose(2, 0, 1), np.float32(255), out=destination[:, 140:500])


def test(path, frames, check_color=False):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        buffers = [np.empty((3, 640, 640), np.float32) for _ in range(3)]
        for number, frame in enumerate(container.decode(stream)):
            if frame.width != 1920 or frame.height != 1080 or frame.format.name not in ("yuv420p", "yuvj420p"):
                raise ValueError("Expected 1920x1080 YUV420P or YUVJ420P")
            if frame.colorspace not in (1, 5, 6) or frame.color_range not in (1, 2):
                raise ValueError("The prototype needs explicit BT.601/709 and full/limited range")
            matrix = "709" if frame.colorspace == 1 else "601"
            full = frame.color_range == 2
            y, u, v = map(plane_view, frame.planes)
            options = {}
            if check_color:
                options = dict(src_colorspace="ITU" + matrix, src_color_range=frame.color_range, threads=1)
                nv12 = frame.reformat(format="nv12", dst_colorspace="ITU" + matrix,
                                       dst_color_range=frame.color_range, **options)
                y_nv12 = plane_view(nv12.planes[0])
                uv = nv12.planes[1]
                interleaved = np.ndarray((*u.shape, 2), np.uint8, buffer=uv,
                                         strides=(uv.line_size, 2, 1))
            else:
                y_nv12 = y
                interleaved = np.stack([u, v], axis=-1)
            jobs = (lambda: reference(frame, buffers[0], **options),
                    lambda: convert(y, u, v, matrix, full, buffers[1]),
                    lambda: convert(y_nv12, interleaved[:, :, 0], interleaved[:, :, 1], matrix, full, buffers[2]))
            times = [0] * 3
            for index in range(3):
                which = (index + number) % 3
                start = perf_counter_ns()
                jobs[which]()
                times[which] = (perf_counter_ns() - start) / 1e6
            if not np.array_equal(buffers[1], buffers[2]):
                raise RuntimeError("Interleaved and planar chroma mismatch")
            delta = np.abs(buffers[0][:, 140:500] - buffers[1][:, 140:500])
            yield dict(source=path.name, frame=number + 1, matrix=matrix, full_range=full,
                       rgb_ms=times[0], yuv420p_ms=times[1], nv12_ms=times[2],
                       max_abs=float(delta.max()), mean_abs=float(delta.mean()),
                       over_one_byte_ratio=float(np.mean(delta > (1.0001 / 255))))
            if number + 1 == frames:
                break


def color_cases(source, frames):
    """Make real tagged AVC variants of a full-range 601 clip and inspect both plane layouts."""
    with tempfile.TemporaryDirectory() as folder:
        for matrix, tag in (("601", "smpte170m"), ("709", "bt709")):
            for scale_range, tag_range in (("full", "pc"), ("limited", "tv")):
                path = Path(folder) / f"{source.stem}-{matrix}-{scale_range}.mp4"
                filters = ("scale=in_color_matrix=bt601:in_range=full:"
                           f"out_color_matrix=bt{matrix}:out_range={scale_range},format=yuv420p")
                subprocess.run([
                    "ffmpeg", "-v", "error", "-threads", "1", "-filter_threads", "1", "-i", str(source),
                    "-vf", filters, "-an", "-frames:v", str(frames), "-c:v", "libx264",
                    "-threads", "1", "-preset", "ultrafast", "-crf", "18", "-colorspace", tag,
                    "-color_range", tag_range, str(path)], check=True)
                for row in test(path, frames, check_color=True):
                    if row["matrix"] != matrix or row["full_range"] != (tag_range == "pc"):
                        raise ValueError("Decoded color tags differ from the requested variant")
                    yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("clips", type=Path, nargs="+")
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--color-check", action="store_true",
                        help="Encode four matrix/range variants from a full-range BT.601 input")
    args = parser.parse_args()
    evaluate = color_cases if args.color_check else test
    rows = [row for path in args.clips for row in evaluate(path, args.frames)]
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for metric in ("rgb_ms", "yuv420p_ms", "nv12_ms", "mean_abs", "max_abs", "over_one_byte_ratio"):
        values = [r[metric] for r in rows]
        print(metric, "median", np.median(values), "max", max(values))
