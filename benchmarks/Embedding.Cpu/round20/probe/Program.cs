using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Models;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
var cpu = CpuKernelDispatch.Prepare(new() { AllowFp32Accumulation = true, Fma = FmaMode.Required });
if (!cpu.UsesFp32Fma) throw new PlatformNotSupportedException();
Console.WriteLine("width,keys,queries,pair,tag,us,sha256");
var rng = new Random(1226);
float[] Data(int n) => Enumerable.Range(0, n).Select(_ => 2 * rng.NextSingle() - 1).ToArray();

foreach (var shape in new[] { new JevHeads(14, 2, 64, false), new JevHeads(16, 8, 128, true) })
for (int n = 4; n < 12; n++)
foreach (int rows in shape.Causal ? new[] { n, 1 } : new[] { n })
{
    int width = shape.Width;
    float[] q = Data(rows * shape.Count * width), k = Data(n * shape.KvCount * width), v = Data(k.Length);
    float[] output = new float[q.Length], packed = new float[k.Length], scores = new float[n];
    void Call(bool current)
    {
        bool usePacked = current && JevEmbedModel.TryPackKeys(cpu, q, packed, v, n, width, default);
        JevHeadWork.Attention(cpu, shape, q, packed, v, output, scores, rows, n,
            0, shape.Count, usePacked, default);
    }
    for (int i = -1; i < 6; i++)
    foreach (bool current in new[] { i % 2 != 0, i % 2 == 0 })
    {
        // Restore the original K before each in-place pack, outside the timer.
        long ticks = 0;
        int iterations = Math.Max(6, 240 / rows);
        for (int it = 0; it < iterations; it++)
        {
            k.CopyTo(packed, 0);
            long start = Stopwatch.GetTimestamp();
            Call(current);
            ticks += Stopwatch.GetTimestamp() - start;
        }
        if (i < 0) continue;
        string digest = Convert.ToHexStringLower(SHA256.HashData(MemoryMarshal.AsBytes(output.AsSpan())));
        double us = ticks * 1e6 / Stopwatch.Frequency / iterations;
        Console.WriteLine($"{width},{n},{rows},{i},{(current ? "new" : "base")},{us:F6},{digest}");
    }
}
