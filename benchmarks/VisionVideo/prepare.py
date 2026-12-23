"""Create local MOTChallenge clips, ground-truth excerpts and a deterministic replay order."""
import argparse
import configparser
import hashlib
import json
import random
import subprocess
import urllib.request
from pathlib import Path
from zipfile import ZipFile

SOURCES = {
    "MOT17": "4253cf596550847a74f58859fee6a1263a03c5bd946ec9545c0119e8e5e5e800",
    "MOT15": "4197530e8bff30fc9fb55565280b8235ab3cc9d16a2eca3ba95e7d5dcae3a5b4",
}
SEED = 20261223
# Exclude MOT15 duplicates such as Venice, ADL-Rundle and ETH-Pedcross2.
EXTRA = {"KITTI-13", "KITTI-17", "KITTI-16", "KITTI-19", "PETS09-S2L1",
         "PETS09-S2L2", "TUD-Stadtmitte", "TUD-Crossing", "ETH-Sunnyday", "ETH-Bahnhof"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode(archive, seq, clip, num_frames, fps, filters, hevc, crf, gop, bframes):
    codec = "libx265" if hevc else "libx264"
    config = ["-x265-params", "pools=2:frame-threads=1:log-level=error"] if hevc else []
    command = ["ffmpeg", "-v", "error", "-threads", "2", "-filter_threads", "2",
               "-f", "image2pipe", "-framerate", str(fps), "-c:v", "mjpeg", "-i", "pipe:0",
               "-an", "-vf", filters, "-fps_mode", "passthrough", "-pix_fmt", "yuv420p",
               "-threads", "3", "-c:v", codec, "-preset", "veryfast", "-crf", str(crf),
               "-g", str(gop), "-bf", str(bframes), *config, "-y", str(clip)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for i in range(1, num_frames + 1):
            process.stdin.write(archive.read(f"{seq}/img1/{i:06}.jpg"))
        process.stdin.close()
        if process.wait():
            raise RuntimeError(f"ffmpeg failed for {clip}")


def prepare(root):
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    clips = root / "clips"
    clips.mkdir(exist_ok=True)
    rows = []
    for dataset, expected in SOURCES.items():
        path = raw / f"{dataset}.zip"
        url = f"https://paddledet.bj.bcebos.com/data/mot/{dataset}.zip"
        if not path.exists():
            urllib.request.urlretrieve(url, path)
        if digest(path) != expected:
            raise ValueError(f"Invalid SHA-256 for {path}")
        with ZipFile(path) as archive:
            for ini in sorted(archive.namelist()):
                if not ini.endswith("/seqinfo.ini") or "/half/" in ini:
                    continue
                seq = ini.rsplit("/", 1)[0]
                name = seq.split("/")[-1]
                if dataset == "MOT15" and name not in EXTRA:
                    continue
                metadata = configparser.ConfigParser()
                metadata.read_string(archive.read(ini).decode())
                info = metadata["Sequence"]
                fps = int(info["frameRate"])
                count = min(int(info["seqLength"]), fps * 6)
                width, height = int(info["imWidth"]), int(info["imHeight"])
                gt_path = f"{seq}/gt/gt.txt"
                gt = None
                if gt_path in archive.NameToInfo:
                    gt = clips / f"{name}.gt.txt"
                    lines = archive.read(gt_path).decode().splitlines()
                    gt.write_text("".join(line + "\n" for line in lines
                                          if line and int(line.split(",")[0]) <= count), encoding="utf8")
                index = len(rows)
                hevc = index % 4 == 3
                crf = [18, 26, 34, 22][index % 4]
                gop = [15, 60, 120][index % 3]
                bframes = 0 if index % 3 == 0 else 3
                renditions = [(name, "scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1", hevc, bframes)]
                if name in {"MOT17-02-SDP", "MOT17-03-SDP", "MOT17-04-SDP", "MOT17-11-SDP"}:
                    for new_height in (720, 1080, 1440, 2160):
                        renditions.append((f"{name}-{new_height}p", f"scale=-2:{new_height},setsar=1", False, 0))
                for key, filters, use_hevc, bf in renditions:
                    output = clips / (key + (".mkv" if use_hevc else ".mp4"))
                    temp = output.with_suffix(".tmp" + output.suffix)
                    if not output.exists():
                        encode(archive, seq, temp, count, fps, filters, use_hevc, crf, gop, bf)
                        temp.replace(output)
                    stream = json.loads(subprocess.check_output([
                        "ffprobe", "-v", "error", "-threads", "2", "-count_frames",
                        "-select_streams", "v:0", "-show_entries",
                        "stream=codec_name,width,height,nb_read_frames,avg_frame_rate,has_b_frames,bit_rate",
                        "-of", "json", str(output)]))["streams"][0]
                    if int(stream["nb_read_frames"]) != count:
                        raise ValueError(f"Incomplete encode for {output}")
                    row = dict(file=output.name, sha256=digest(output), stream=stream, source=url,
                               dataset=dataset, archive_sha256=expected, sequence=seq,
                               source_size=[width, height], fps=fps, frames=count,
                               first_frame_sha256=hashlib.sha256(archive.read(f"{seq}/img1/000001.jpg")).hexdigest(),
                               original_size=key == name, encoder_filter=filters, crf=crf, gop=gop,
                               bframes=bf, bits_per_second=round(output.stat().st_size * 8 * fps / count),
                               labels=gt.name if gt else None, labels_sha256=digest(gt) if gt else None,
                               license=f"https://motchallenge.net/data/{dataset}/",
                               terms="Research benchmark only. Sequence-specific terms apply. No media redistribution.",
                               split="tuning" if name in {"MOT17-02-SDP", "ETH-Sunnyday"} else "evaluation")
                    rows.append(row)
                    (root / "manifest.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
                    print(output.name, count, flush=True)
    eval_files = [r["file"] for r in rows if r["split"] == "evaluation" and r["original_size"]]
    orders = [random.Random(SEED + i).sample(eval_files, len(eval_files)) for i in range(3)]
    (root / "order.json").write_text(json.dumps(dict(seed=SEED, rounds=orders), indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("artifacts/video"))
    parser.add_argument("--cpus", help="Comma-separated logical CPUs for generation")
    args = parser.parse_args()
    if args.cpus:
        import psutil
        psutil.Process().cpu_affinity([int(i) for i in args.cpus.split(",")])
    prepare(args.root)
