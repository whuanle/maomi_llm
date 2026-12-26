using System.Globalization;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using System.Text;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
if (args.Length != 2) throw new ArgumentException("Pass the model root and the round-zero input directory.");
const string key = "06b4e01fb57f1cbbc4a88978eb07381e0c382efa0d41588e5c8134ac95e3f51f";
#if NET10_0_OR_GREATER
bool supported = AvxVnni.IsSupported && Avx2.IsSupported && Fma.IsSupported;
#else
bool supported = false;
#endif
static string Digest(float[] v) => Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(v.AsSpan()))).ToLowerInvariant();
foreach (string name in new[] { "jevembed-kalm-mini", "jevembed-qwen3-0.6b" })
{
    var doc = File.ReadLines(Path.Combine(args[1], name + "-doc-0.tsv"))
        .Single(s => s.StartsWith(key + "\t", StringComparison.Ordinal));
    var text = Encoding.UTF8.GetString(Convert.FromBase64String(doc[(key.Length + 1)..]));
    string label = $"{Environment.Version.Major} {name}";
    (string Short, float[] Long)? Encode(bool int8)
    {
        var adapters = int8 ? new ModelAdapterRegistry(JevEmbedRuntime.Qwen2Int8Adapter, JevEmbedRuntime.Qwen3Int8Adapter)
            : new ModelAdapterRegistry(JevEmbedRuntime.Qwen2Adapter, JevEmbedRuntime.Qwen3Adapter);
        var loader = new ModelLoader(new() { MaxControlledBytes = 4L << 30, MaxCpuConcurrency = 4,
            CpuKernels = new() { AllowFp32Accumulation = true } }, adapters: adapters);
        using var scheduler = loader.CpuScheduler;
        try
        {
            using var model = loader.Load(Path.Combine(args[0], name, "model.safetensors"));
            string? profile = model.Descriptor.ValidatedProfile?.ProfileName;
            if (profile == null || profile.EndsWith(".ffn-int8-128.v1", StringComparison.Ordinal) != int8)
                throw new InvalidDataException("Wrong profile.");
            using var session = model.CreateJevEmbedSession();
            var shortResult = session.Run("退货流程");
            var result = session.Run(text);
            if (shortResult.TokenCount >= 128 || result.TokenCount != 262 || result.Truncated)
                throw new InvalidDataException("Unexpected token count.");
            return (Digest(shortResult.Vector.ToArray()), result.Vector.ToArray());
        }
        catch (EngineException e) when (int8 && !supported && e.Code == EngineError.UnsupportedInstructionSet)
        {
            return null;
        }
        finally
        {
            if (loader.Budget.ActiveSessions != 0 || loader.Budget.ReservedBytes != 0 || scheduler.ActiveCompute != 0)
                throw new InvalidOperationException("Resource leak.");
        }
    }
    var candidate = Encode(true);
    if (candidate.HasValue != supported) throw new InvalidDataException("CPU policy mismatch.");
    var f = Encode(false)!.Value;
    if (candidate is not { } q)
    {
        Console.WriteLine($"REJECT {label} UnsupportedInstructionSet {Digest(f.Long)}");
        continue;
    }
    static double Dot(float[] a, float[] b) => a.Zip(b, (x, y) => (double)x * y).Sum();
    double cosine = Dot(f.Long, q.Long) / Math.Sqrt(Dot(f.Long, f.Long) * Dot(q.Long, q.Long));
    if (f.Short != q.Short || f.Long.Length != q.Long.Length || !(cosine >= .995) || Digest(f.Long) == Digest(q.Long))
        throw new InvalidDataException("Unexpected document or query output.");
    Console.WriteLine($"PASS {label} {cosine:R} {Digest(f.Long)} {Digest(q.Long)}");
}
