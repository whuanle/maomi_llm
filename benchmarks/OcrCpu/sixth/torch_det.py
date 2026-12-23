"""Native CPU PyTorch replay of the pinned FP32 text detector, 640 x 640.

Only model loading uses the ONNX reader. The frozen TorchScript module accepts
contiguous NCHW input, performs the layout conversion and emits a full DB map.
"""
import argparse
import hashlib
import importlib.util
import os
from pathlib import Path

MODEL_SHA256 = "193bab7a04fca699a6c82e6abb5b81bdb28177f0abd4062552b04908dafb19f8"
INPUT = (1, 3, 640, 640)
OUTPUT = (1, 1, 640, 640)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", choices=["torch"], default="torch")
    for name in ("manifest", "model", "out", "dictionary"):
        p.add_argument("--" + name, type=Path, required=name != "dictionary")
    p.add_argument("--cpus", help="comma-separated logical CPU indices")
    p.add_argument("--split", choices=["test", "tune"], default="test")
    p.add_argument("--round", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--batch", type=int, choices=[1], default=1)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dump", action="store_true", help="save complete probability maps")
    mode.add_argument("--reuse", action="store_true", help="timing only, discard outputs")
    args = p.parse_args()
    if min(args.workers, args.threads) < 1:
        p.error("workers and threads must be positive")
    return args


def detector(torch, path):
    """Build a frozen, serializable CPU module for one NCHW FP32 detector input."""
    import onnx
    from torch.nn import functional as F

    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise ValueError("Expected the frozen det.onnx (SHA256 " + MODEL_SHA256 + ")")
    graph = onnx.load_model_from_string(data).graph
    nodes = graph.node
    attrs = [{a.name: onnx.helper.get_attribute_value(a) for a in n.attribute} for n in nodes]
    buffers = {v.name: f"w{i}" for i, v in enumerate(graph.initializer)}
    conv = {}
    for i, node in enumerate(nodes):
        if node.op_type not in ("Conv", "ConvTranspose"):
            continue
        a = attrs[i]
        # The two 2x2 stem layers use explicit right/bottom padding below.
        padding = a.get("pads", [0, 0, 0, 0])
        assert padding[:2] == padding[2:]
        conv[i] = dict(stride=tuple(a["strides"]), padding=tuple(padding[:2]),
                       dilation=tuple(a["dilations"]), groups=a["group"])

    class Detector(torch.nn.Module):
        def __init__(self):
            super().__init__()
            for t in graph.initializer:
                value = torch.from_numpy(onnx.numpy_helper.to_array(t).copy())
                if value.ndim == 4:
                    value = value.contiguous(memory_format=torch.channels_last)
                self.register_buffer(buffers[t.name], value)

        def weight(self, i, arg=1):
            return getattr(self, buffers[nodes[i].input[arg]])

        def convolution(self, x, i):
            bias = self.weight(i, 2) if len(nodes[i].input) == 3 else None
            return F.conv2d(x, self.weight(i), bias, **conv[i])

        def stem(self, x):
            x = F.relu(self.convolution(x.contiguous(memory_format=torch.channels_last), 0))
            # SAME_UPPER for even kernels: one extra row and column. Both
            # branches read ReLU output, so zero is also a valid max-pool pad.
            padded = F.pad(x, (0, 1, 0, 1))
            y = F.relu(self.convolution(padded, 2))
            y = F.relu(self.convolution(F.pad(y, (0, 1, 0, 1)), 4))
            z = F.max_pool2d(padded, 2, stride=1)
            y = F.relu(self.convolution(torch.cat((z, y), dim=1), 8))
            return F.relu(self.convolution(y, 10))

        def gate(self, x, i):
            y = self.convolution(x.mean((2, 3), keepdim=True), i + 2)
            y = self.convolution(F.relu(y), i + 4)
            # Backbone gates use ~1/6; the eight pyramid gates use 0.2.
            a = attrs[i + 5]
            return x * torch.clamp(y * a["alpha"] + a["beta"], 0., 1.)

        def mlp(self, x, i):
            # Native exact GELU for the five-node Div/Erf/Add/Mul/Mul sequence.
            y = F.gelu(self.convolution(x, i), approximate="none")
            return self.convolution(y, i + 6)

        def pair(self, x, i):
            x = self.gate(self.convolution(x, i), i)
            x = x + self.mlp(x, i + 7)
            x = self.convolution(x, i + 15)
            return x + self.mlp(x, i + 16)

        def downsample(self, x, i):
            return self.mlp(self.convolution(x, i), i + 1)

        def lateral(self, x, i):
            x = self.convolution(x, i)
            return x + self.gate(x, i)

        def up(self, x, scale):
            # ONNX asymmetric nearest with floor, integral spatial scales.
            return F.interpolate(x, scale_factor=float(scale), mode="nearest")

        def deconvolution(self, x, i):
            # Each transposed convolution is followed by a [1,C,1,1] bias.
            bias = self.weight(i + 1).reshape(-1)
            return F.conv_transpose2d(x, self.weight(i), bias, **conv[i])

        def forward(self, x):
            c2 = self.pair(self.stem(x), 12)
            c3 = self.pair(self.downsample(c2, 36), 44)
            c4 = self.pair(self.pair(self.downsample(c3, 68), 76), 100)
            c5 = self.pair(self.downsample(c4, 124), 132)
            p5 = self.lateral(c5, 156)
            p4 = self.lateral(c4, 164) + self.up(p5, 2)
            p3 = self.lateral(c3, 172) + self.up(p4, 2)
            p2 = self.lateral(c2, 180) + self.up(p3, 2)
            maps = []
            for feature, i, scale in ((p5, 194, 8), (p4, 203, 4), (p3, 212, 2), (p2, 221, 1)):
                y = self.lateral(self.convolution(feature, i), i + 1)
                maps.append(self.up(y, scale) if scale > 1 else y)
            y = F.relu(self.convolution(torch.cat(maps, dim=1), 234))
            y = F.relu(self.deconvolution(y, 236))
            return torch.sigmoid(self.deconvolution(y, 239)).contiguous()

    with torch.no_grad():
        traced = torch.jit.trace(Detector().eval(), torch.zeros(INPUT), check_trace=False)
        return torch.jit.freeze(traced, optimize_numerics=False)


def load_engine(a, shape):
    if shape != INPUT:
        raise ValueError(f"Expected only {INPUT} NCHW tensors")
    os.environ.update(ONEDNN_DEFAULT_FPMATH_MODE="STRICT", DNNL_DEFAULT_FPMATH_MODE="STRICT")
    import torch
    import onnx
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    module = detector(torch, a.model)

    @torch.inference_mode()
    def infer(x):
        y = module(torch.from_numpy(x))
        if tuple(y.shape) != OUTPUT or y.dtype != torch.float32:
            raise ValueError(f"Unexpected detector output {y.shape} {y.dtype}")
        return y.numpy()

    details = dict(version=torch.__version__, onnx=onnx.__version__, shared=True,
                   intra_op=torch.get_num_threads(), inter_op=torch.get_num_interop_threads(),
                   memory_format="channels_last", input_format="NCHW", output_reused=False,
                   mkldnn=torch.backends.mkldnn.enabled, precision=torch.get_float32_matmul_precision(),
                   implementation="torch.jit.trace + freeze", device="cpu")
    return [infer] * a.workers, details


def main():
    # Supply only CLI parsing and engine construction to a private instance of
    # the standard harness. Its timing, warmup and probability dumps stay intact.
    path = Path(__file__).resolve().parents[1] / "reference" / "run.py"
    spec = importlib.util.spec_from_file_location("torch_detector_harness", path)
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    harness.parse_args = parse_args
    harness.load_engine = load_engine
    harness.main()


if __name__ == "__main__":
    main()
