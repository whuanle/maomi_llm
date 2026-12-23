"""Loopback RTSP/TCP server for no-B-frame H.264 clips from prepare.py."""
import argparse
import asyncio
import base64
import csv
import random
import re
import struct
import subprocess
import time
from pathlib import Path


def payloads(nal):
    if len(nal) <= 1400:
        yield nal
        return
    for offset in range(1, len(nal), 1398):
        flags = 128 if offset == 1 else 0
        if offset + 1398 >= len(nal):
            flags |= 64
        yield bytes([(nal[0] & 0xe0) | 28, (nal[0] & 31) | flags]) + nal[offset:offset + 1398]


class Replay:
    def __init__(self, path):
        data = path.read_bytes() if path.suffix == ".h264" else subprocess.check_output([
            "ffmpeg", "-v", "error", "-threads", "1", "-i", str(path), "-an",
            "-c:v", "copy", "-bsf:v", "h264_mp4toannexb,h264_metadata=aud=insert",
            "-f", "h264", "pipe:1"])
        self.frames = []
        parameters = {}
        for nal in re.split(b"\x00\x00\x00?\x01", data):
            if not nal:
                continue
            kind = nal[0] & 31
            if kind in (7, 8):
                parameters[kind] = nal
            if kind == 9:
                self.frames.append([])
            if self.frames:
                self.frames[-1].extend(payloads(nal))
        if not self.frames or not all(self.frames):
            raise ValueError("H.264 stream requires non-empty access units")
        self.sprop = ",".join(base64.b64encode(parameters[i]).decode() for i in (7, 8))
        self.profile = parameters[7][1:4].hex()
        self.path = path.name

    def sdp(self, fps):
        return ("\r\n".join([
            "v=0", "o=- 0 0 IN IP4 127.0.0.1", "s=Maomi MOT replay",
            "c=IN IP4 127.0.0.1", "t=0 0", "a=control:*", "a=range:npt=0-",
            "m=video 0 RTP/AVP 96", "a=rtpmap:96 H264/90000",
            f"a=fmtp:96 packetization-mode=1;profile-level-id={self.profile};sprop-parameter-sets={self.sprop}",
            "a=control:trackID=0", f"a=framerate:{fps}", ""])).encode()


async def serve(args, log):
    clips = [Replay(path) for path in args.files]
    connections = {}

    async def play(writer, channel, clip, epoch):
        sequence = 1
        rng = random.Random(channel * 10000 + epoch)
        # Change only the initial phase of each camera. Subsequent PTS and
        # inter-frame intervals retain the same nominal frame rate.
        start = time.perf_counter() + channel * args.stagger_ms / 1000
        frame = 0
        while True:
            deadline = start + frame / args.fps + rng.random() * args.jitter_ms / 1000
            if args.pause_every and frame and frame % args.pause_every == 0:
                deadline += args.pause_ms / 1000
            await asyncio.sleep(max(0, deadline - time.perf_counter()))
            packets = clip.frames[frame % len(clip.frames)]
            timestamp = round(frame * 90000 / args.fps) & 0xffffffff
            frame_data = bytearray()
            for index, payload in enumerate(packets):
                marker = 128 if index == len(packets) - 1 else 0
                header = struct.pack("!BBHBBHII", 36, 0, 12 + len(payload), 128, 96 | marker,
                                     sequence & 65535, timestamp, 0x5a17c0de)
                frame_data.extend(header)
                frame_data.extend(payload)
                sequence += 1
            sent = time.perf_counter_ns()
            writer.write(frame_data)
            await writer.drain()
            log.writerow((channel, epoch, frame + 1, timestamp, sent, clip.path))
            frame += 1
            if args.disconnect and frame >= args.disconnect:
                return

    async def connection(reader, writer):
        try:
            while True:
                data = (await reader.readuntil(b"\r\n\r\n")).decode("ascii").splitlines()
                method, url, _ = data[0].split()
                channel = int(url.split("/")[3])
                clip = clips[channel % len(clips)]
                headers = dict(line.split(":", 1) for line in data[1:] if line)
                response = ["RTSP/1.0 200 OK", "CSeq:" + headers["CSeq"]]
                body = b""
                if method == "OPTIONS":
                    response.append("Public: OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN")
                elif method == "DESCRIBE":
                    body = clip.sdp(args.fps)
                    response += ["Content-Type: application/sdp", "Content-Base: " + url + "/",
                                 f"Content-Length: {len(body)}"]
                elif method == "SETUP":
                    response += ["Session: 12345678", "Transport: RTP/AVP/TCP;unicast;interleaved=0-1"]
                elif method == "PLAY":
                    response += ["Session: 12345678", "Range: npt=0-",
                                 "RTP-Info: url=trackID=0;seq=1;rtptime=0"]
                writer.write(("\r\n".join(response) + "\r\n\r\n").encode() + body)
                await writer.drain()
                if method == "PLAY":
                    epoch = connections.get(channel, 0)
                    connections[channel] = epoch + 1
                    await play(writer, channel, clip, epoch)
                    return
                if method == "TEARDOWN":
                    return
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    server = await asyncio.start_server(connection, "127.0.0.1", args.port)
    print(f"rtsp://127.0.0.1:{server.sockets[0].getsockname()[1]}/0", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--port", type=int, default=18854)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--disconnect", type=int, default=0, help="Close every N frames")
    parser.add_argument("--stagger-ms", type=float, default=0, help="Additional start delay per channel")
    parser.add_argument("--jitter-ms", type=int, default=0)
    parser.add_argument("--pause-every", type=int, default=0, help="Frames between pauses")
    parser.add_argument("--pause-ms", type=int, default=0)
    parser.add_argument("--log", type=Path, default=Path("artifacts/video/sent.csv"))
    parser.add_argument("--cpus", help="Comma-separated logical CPUs")
    options = parser.parse_args()
    if options.cpus:
        import psutil
        psutil.Process().cpu_affinity([int(i) for i in options.cpus.split(",")])
    with options.log.open("w", newline="", buffering=1) as stream:
        writer = csv.writer(stream)
        writer.writerow(("channel", "epoch", "frame", "rtp_timestamp", "sent_monotonic_ns", "source"))
        asyncio.run(serve(options, writer))
