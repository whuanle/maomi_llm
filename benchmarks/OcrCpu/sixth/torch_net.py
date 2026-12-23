"""Native PyTorch CPU replay of the frozen FP32 text recognizer, batch one.

The pinned ONNX file supplies the weights and graph attributes at load time.
Only a frozen TorchScript module executes in the benchmark. Inputs are the
same contiguous NCHW tensors as reference/run.py, including conversion cost.
"""
import argparse
import hashlib
import importlib.util
import os
from pathlib import Path

MODEL_SHA256 = "e0fc7a260267ff8c1ed9cd7f77410d3fcafee6bc10c132bfb8ba00451e6c06ec"
INPUT = (1, 3, 48, 320)
OUTPUT = (1, 40, 6625)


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
    mode.add_argument("--dump", action="store_true", help="save complete probability tensors")
    mode.add_argument("--reuse", action="store_true", help="timing only, discard outputs")
    args = p.parse_args()
    if min(args.workers, args.threads) < 1:
        p.error("workers and threads must be positive")
    return args


def recognizer(torch, path):
    import onnx
    from torch.nn import functional as F

    # Node indices below describe this specific opset-12 graph. Never silently
    # apply them to a different export, even if its external shape agrees.
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise ValueError("Expected the frozen rec-static.onnx (SHA256 " + MODEL_SHA256 + ")")
    graph = onnx.load_model_from_string(data).graph
    nodes = graph.node
    attrs = [{a.name: onnx.helper.get_attribute_value(a) for a in n.attribute} for n in nodes]
    buffers = {v.name: f"w{i}" for i, v in enumerate(graph.initializer)}
    conv = {}
    for i, node in enumerate(nodes):
        if node.op_type != "Conv":
            continue
        a = attrs[i]
        assert a["pads"][:2] == a["pads"][2:]
        conv[i] = dict(stride=tuple(a["strides"]), padding=tuple(a["pads"][:2]),
                       dilation=tuple(a["dilations"]), groups=a["group"])

    def scalar(i, arg):
        name = nodes[i].input[arg]
        return float(onnx.numpy_helper.to_array(next(t for t in graph.initializer if t.name == name)).item())

    # The first four layer norms and final layer norm have different epsilons.
    eps = {i: scalar(i + 4, 1) for i in (246, 276, 292, 322, 338)}

    class Recognizer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            for t in graph.initializer:
                if t.data_type != onnx.TensorProto.FLOAT:
                    continue  # Reshapes and Q/K/V slicing are static below.
                value = torch.from_numpy(onnx.numpy_helper.to_array(t).copy())
                if value.ndim == 4:
                    value = value.contiguous(memory_format=torch.channels_last)
                self.register_buffer(buffers[t.name], value)

        def weight(self, node, arg=1):
            return getattr(self, buffers[nodes[node].input[arg]])

        def convolution(self, x, i):
            return F.conv2d(x, self.weight(i), self.weight(i, 2), **conv[i])

        def backbone(self, x):
            x = self.convolution(x.contiguous(memory_format=torch.channels_last), 0)
            # Each backbone convolution has a scalar shift, hard swish and
            # learned affine transform. Only the freshly computed tensor is mutated.
            for i in (*range(1, 169, 8), 175, 183, 197, 205, 213, 221, 229):
                x = self.convolution(x, i)
                x = F.hardswish(x.add_(self.weight(i + 1)), inplace=True)
                x.mul_(self.weight(i + 6, 0)).add_(self.weight(i + 7))
                if i in (161, 183):
                    gate = self.convolution(x.mean((2, 3), keepdim=True), i + 9)
                    gate = self.convolution(F.relu(gate), i + 11)
                    # The ONNX HardSigmoid slope is slightly different from 1/6.
                    a = attrs[i + 12]
                    x = x * torch.clamp(gate * a["alpha"] + a["beta"], 0., 1.)
            return F.avg_pool2d(x, (3, 2), stride=(3, 2), count_include_pad=False)

        def norm(self, x, i):
            return F.layer_norm(x, (120,), self.weight(i + 7), self.weight(i + 8), eps[i])

        def project(self, x, i):
            # All nine Gemms have alpha = beta = 1 and both transpose flags off.
            return torch.addmm(self.weight(i, 2), x, self.weight(i))

        def block(self, x, i):
            y = self.norm(x, i).reshape(40, 120)
            qkv = self.project(y, i + 10).reshape(1, 40, 3, 8, 15)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
            attn = (q * self.weight(i + 16)) @ k.transpose(-1, -2)
            y = (attn.softmax(-1) @ v).transpose(1, 2).reshape(40, 120)
            x = x + self.project(y, i + 27).reshape(1, 40, 120)
            y = self.norm(x, i + 30).reshape(40, 120)
            y = F.silu(self.project(y, i + 40))
            return x + self.project(y, i + 43).reshape(1, 40, 120)

        def forward(self, x):
            skip = self.backbone(x)
            y = F.silu(self.convolution(skip, 238))
            y = F.silu(self.convolution(y, 241)).reshape(1, 120, 40).transpose(1, 2)
            y = self.norm(self.block(self.block(y, 246), 292), 338)
            y = F.silu(self.convolution(y.reshape(1, 1, 40, 120).permute(0, 3, 1, 2), 349))
            y = F.silu(self.convolution(torch.cat((skip, y), dim=1), 353))
            y = F.silu(self.convolution(y, 356)).squeeze(2).transpose(1, 2)
            return self.project(y.reshape(40, 120), 362).reshape(OUTPUT).softmax(-1)

    with torch.no_grad():
        # Trace on a dummy tensor during load, never on a timed sample.
        traced = torch.jit.trace(Recognizer().eval(), torch.zeros(INPUT), check_trace=False)
        return torch.jit.freeze(traced, optimize_numerics=False)


def load_engine(a, shape):
    if shape != INPUT:
        raise ValueError(f"Expected only {INPUT} NCHW tensors")
    # reference/run.py configures affinity, MKL and OpenMP before importing torch.
    os.environ.update(ONEDNN_DEFAULT_FPMATH_MODE="STRICT", DNNL_DEFAULT_FPMATH_MODE="STRICT")
    import torch
    import onnx
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    module = recognizer(torch, a.model)

    @torch.inference_mode()
    def infer(x):
        y = module(torch.from_numpy(x))
        if tuple(y.shape) != OUTPUT or y.dtype != torch.float32:
            raise ValueError(f"Unexpected recognizer output {y.shape} {y.dtype}")
        return y.numpy()

    # Independent calls share immutable constants. Torch owns each output even in
    # timing-only mode, where the harness drops it after validating the dtype.
    details = dict(version=torch.__version__, onnx=onnx.__version__, shared=True,
                   intra_op=torch.get_num_threads(), inter_op=torch.get_num_interop_threads(),
                   memory_format="channels_last", input_format="NCHW", output_reused=False,
                   mkldnn=torch.backends.mkldnn.enabled, precision=torch.get_float32_matmul_precision(),
                   implementation="torch.jit.trace + freeze", device="cpu")
    return [infer] * a.workers, details


def main():
    # Load a private instance of the reference harness. Supply only CLI parsing
    # and engine construction, sharing its manifest checks, barriers, timer, CPU
    # accounting, CTC decode and output format without changing any other engine.
    path = Path(__file__).resolve().parents[1] / "reference" / "run.py"
    spec = importlib.util.spec_from_file_location("torch_reference_harness", path)
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    harness.parse_args = parse_args
    harness.load_engine = load_engine
    harness.main()


if __name__ == "__main__":
    main()
