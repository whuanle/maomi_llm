"""Generate timing-only source copies into an isolated MSBuild directory."""

import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

parser = argparse.ArgumentParser()
parser.add_argument("simd", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--onnx", action="store_true")
args = parser.parse_args()
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=False)
simd = args.simd.resolve()
maomi = Path("src/Maomi.LLM.Runtime.Ocr.PaddleCtc")
engine = simd / "external/SimdOnnx/src/Sdcb.SimdOnnx"
project = ET.Element("Project")


def instrument(name, files):
    # The pinned external SimdPaddleOCR project only supplies net10.0 and netstandard2.0.
    framework = "net10.0" if name == "Sdcb.SimdPaddleOCR" else "$(MaomiAppFramework)"
    group = ET.SubElement(
        project,
        "ItemGroup",
        Condition=f"'$(MSBuildProjectName)' == '{name}' And '$(TargetFramework)' == '{framework}'",
    )
    for file, changes in files.items():
        text = file.read_text(encoding="utf-8-sig")
        for before, after in changes:
            if text.count(before) != 1:
                raise ValueError(f"Check pinned source {file}: {before}")
            text = text.replace(before, after)
        dest = out / file.name
        dest.write_text(text, encoding="utf-8")
        ET.SubElement(group, "Compile", Remove=str(file.resolve()))
        ET.SubElement(group, "Compile", Include=str(dest))
    ET.SubElement(group, "Compile", Include=str(out / "NodeCost.cs"))


# Single request lane only. Collect per-node ticks, with names assigned during
# the untimed first request. Hold I/O until process exit.
(out / "NodeCost.cs").write_text(
    """
using System.Diagnostics;

internal static class NodeCost
{
    internal static readonly string?[] Labels = new string?[1024];
    private static readonly long[] Costs = new long[1024];
    private static int runs;
    internal static void Begin()
    {
        if (++runs == 1) AppDomain.CurrentDomain.ProcessExit += (_, _) =>
        {
            var path = Environment.GetEnvironmentVariable("OCR_NODE_TSV")!;
            if (typeof(NodeCost).Assembly.GetName().Name == "Maomi.LLM.Runtime") path += ".clear";
            if (typeof(NodeCost).Assembly.GetName().Name == "Maomi.LLM.Ocr.CpuComparison") path += ".resize";
            using var output = new StreamWriter(path);
            for (int i = 0; i < Costs.Length; i++)
                if (Labels[i] != null)
                    output.WriteLine($"{i}\\t{Labels[i]}\\t{Costs[i]}\\t{runs - 5}\\t{Stopwatch.Frequency}");
        };
    }
    internal readonly struct Scope(int index) : IDisposable
    {
        private readonly long start = Start();
        public void Dispose() => End(index, start);
    }
    internal static bool First => runs == 1;
    internal static long Start() => Stopwatch.GetTimestamp();
    internal static void End(int id, long start)
    {
        if (runs > 5) Costs[id] += Stopwatch.GetTimestamp() - start;
    }
}
""",
    encoding="utf-8",
)
instrument(
    "Maomi.LLM.Runtime",
    {
        Path("src/Maomi.LLM.Runtime/Inference/InferenceScratch.cs"): [
            (
                "_rentLength = bytes;",
                """
            _rentLength = bytes;
            NodeCost.Begin();
            if (NodeCost.First) {
                NodeCost.Labels[0] = $"RentClear\\tClear\\t{bytes}\\t-";
                NodeCost.Labels[1] = $"ReturnClear\\tClear\\t{bytes}\\t-";
            }""",
            ),
            (
                "_bytes.AsSpan(0,_rentLength).Clear();",
                "long start = NodeCost.Start(); _bytes.AsSpan(0,_rentLength).Clear(); NodeCost.End(1, start);",
            ),
        ]
    },
)
instrument(
    "Maomi.LLM.Runtime.Ocr.PaddleCtc",
    {
        maomi / "PaddleCtcImageSnapshot.cs": [
            (
                "byte[] pixels = image.CopyPackedPixels(maxPixelBytes, cancellationToken);",
                """
        NodeCost.Begin();
        if (NodeCost.First) NodeCost.Labels[1021] = "Snapshot\\tCopyPixels\\t-\\t-";
        long start = NodeCost.Start();
        byte[] pixels = image.CopyPackedPixels(maxPixelBytes, cancellationToken);
        NodeCost.End(1021, start);""",
            ),
        ],
        maomi / "PaddleCtcProgram.cs": [
            (
                "ImagePreprocessor.Recognition(in image,",
                """
                    if (NodeCost.First) NodeCost.Labels[1022] = "Preprocess\\tResize\\t-\\t-";
                    long start = NodeCost.Start();
                    ImagePreprocessor.Recognition(in image,""",
            ),
            (
                "operation.Observer?.Input(",
                "NodeCost.End(1022, start); operation.Observer?.Input(",
            ),
        ],
        maomi / "FixedGraphExecutor.cs": [
            (
                "var node = g.Nodes[i];",
                """var node = g.Nodes[i];
            int index = i;
            if (NodeCost.First)
            {
                string kind = node.Op.ToString();
                if (node.Op == FixedOp.Conv) {
                    var k = g.Values[node.Inputs[1]].Shape;
                    kind = (node.Groups == 1 ? "Conv" : "DW") + k[2] + "x" + k[3];
                }
                NodeCost.Labels[i] = $"{kind}\\t{node.Name}\\t{string.Join("x",g.Values[node.Inputs[0]].Shape)}\\t{string.Join("x",g.Values[node.Output].Shape)}";
            }
            var begin = NodeCost.Start();""",
            ),
            (
                "node.Alpha, node.Beta, ct);\n                continue;",
                "node.Alpha, node.Beta, ct);\n                NodeCost.End(index, begin); continue;",
            ),
            (
                "if (trace is null) continue;",
                "NodeCost.End(index, begin); if (trace is null) continue;",
            ),
        ],
        maomi / "CtcProjection.cs": [
            (
                "_projection.Top1(",
                """if (NodeCost.First) NodeCost.Labels[1023] = "CTC\\tTop1\\t-\\t-";
        long start = NodeCost.Start();
        _projection.Top1(""",
            ),
            (
                "return CtcDecoder.Collapse",
                "NodeCost.End(1023, start); return CtcDecoder.Collapse",
            ),
        ],
    },
)
instrument(
    "Sdcb.SimdPaddleOCR",
    {
        engine / "Engine/Session.cs": [
            (
                "try { Exec(n); }",
                """if (NodeCost.First)
            {
                string kind = n.Op.ToString(), extra = "";
                if (n.P is ConvP c) {
                    kind = (c.Group == 1 ? "Conv" : "DW") + c.Kernel[0] + "x" + c.Kernel[1];
                    extra = $"/{c.Act}/add{c.AddValue}/post{c.PostAdd}";
                }
                string Shape(int id) => id < 0 ? "-" : string.Join("x", values[id].Shape);
                NodeCost.Labels[i] = $"{kind}\\t{n.Name}{extra}\\t{Shape(n.In.FirstOrDefault(-1))}\\t{Shape(n.Out.FirstOrDefault(-1))}";
            }
            long begin = NodeCost.Start();
            try { Exec(n); NodeCost.End(i, begin); }""",
            ),
        ],
        simd / "src/Sdcb.SimdPaddleOCR/PaddleOcrRecognizer.cs": [
            (
                "int resizedWidth = PPOCRPreprocess.Rec(source, sourceWidth, sourceHeight, sourceStride,",
                """
            NodeCost.Begin();
            if (NodeCost.First) NodeCost.Labels[1022] = "Preprocess\\tResize\\t-\\t-";
            long resizeStart = NodeCost.Start();
            int resizedWidth = PPOCRPreprocess.Rec(source, sourceWidth, sourceHeight, sourceStride,""",
            ),
            (
                "targetWidth, inputSpan, session.InputIsNhwc, format);",
                "targetWidth, inputSpan, session.InputIsNhwc, format); NodeCost.End(1022, resizeStart);",
            ),
            (
                "if (ops.Projection.IsFused &&",
                """if (NodeCost.First) NodeCost.Labels[1023] = "CTC\\tArgMax\\t-\\t-";
            long begin = NodeCost.Start();
            if (ops.Projection.IsFused &&""",
            ),
            (
                "session.IntraOpThreads))\n            {\n                if (matMulStarted",
                "session.IntraOpThreads))\n            {\n                NodeCost.End(1023, begin);\n                if (matMulStarted",
            ),
        ],
    },
)
if args.onnx:
    onnx = Path("src/Maomi.LLM.Runtime.Onnx")
    instrument("Maomi.LLM.Runtime.Onnx", {
        onnx / "CompiledGraph.cs": [
            ("var n = code[i];", r'''var n = code[i];
            int index = i;
            if (NodeCost.First) {
                string kind = n.Op.ToString();
                if (n.Op == Op.Conv)
                    kind = (n.Groups == 1 ? "Conv" : "DW") + n.Kernel[0] + "x" + n.Kernel[1];
                NodeCost.Labels[i] = $"{kind}\t{graph.Tensors[n.Output].Name}\t{string.Join("x", n.Inputs[0].Shape)}\t{string.Join("x", n.Shape)}";
            }
            using var measure = new NodeCost.Scope(index);'''),
        ],
        onnx / "Top1Projection.cs": [
            ("Execute(cpu, arena, ct, p.Start);", r'''NodeCost.Begin();
        Execute(cpu, arena, ct, p.Start);
        if (NodeCost.First) NodeCost.Labels[1023] = "CTC\tTop1\t-\t-";
        using var projectionTime = new NodeCost.Scope(1023);'''),
        ],
    })
    instrument("Maomi.LLM.Ocr.CpuComparison", {
        Path(__file__).parent / "Program.cs": [
            ("b.Prepare(p, prepare);", r'''NodeCost.Begin();
                if (NodeCost.First) NodeCost.Labels[1022] = "Preprocess\tResize\t-\t-";
                using (new NodeCost.Scope(1022)) b.Prepare(p, prepare);'''),
        ],
    })
ET.ElementTree(project).write(out / "profile.targets", encoding="utf-8")
