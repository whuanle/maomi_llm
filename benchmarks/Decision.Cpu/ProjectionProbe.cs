#:property IsAotCompatible=false
#:property PublishAot=false

using System.Buffers.Binary;
using System.Diagnostics;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.Loader;
using System.Runtime.Intrinsics.X86;

if (args.Length != 2 || !AvxVnni.IsSupported)
    throw new ArgumentException("Pass the baseline and candidate Web output directories on AVX-VNNI.");
Console.WriteLine("model,width,rows,stage,pass,baselineUs,candidateUs");
foreach (string suffix in new[] { ".Q4", "", ".V5" })
{
    var baseline = new Kernels(args[0], suffix);
    var candidate = new Kernels(args[1], suffix);
    string model = suffix switch { ".Q4" => "v4q4", "" => "v4q8", _ => "v5q8" };
    bool q4 = suffix == ".Q4";
    foreach (int width in new[] { 1536, 2048, 4608 })
    {
        int groups = width / 32;
        int sourceBytes = q4 ? 16 * width / 256 * 144 : 16 * groups * 34;
        var input = new byte[sourceBytes * 32];
        var random = new Random(12345);
        random.NextBytes(input);
        // Replace each Half in the GGUF blocks with a bounded finite value.
        for (int i = 0; i < input.Length; i += q4 ? 144 : 34)
        {
            BinaryPrimitives.WriteHalfLittleEndian(input.AsSpan(i), (Half)(random.NextDouble() * .02 - .01));
            if (q4) BinaryPrimitives.WriteHalfLittleEndian(input.AsSpan(i + 2), (Half).01);
        }
        var panel = new byte[groups * (q4 ? 640 : 576)];
        var other = new byte[panel.Length];
        void Pack(Kernels k, int index, byte[] output)
        {
            var source = input.AsSpan((index % 32) * sourceBytes, sourceBytes);
            if (q4)
            {
                k.Pack(source[..(sourceBytes / 2)], output, width, default);
                k.Pack(source[(sourceBytes / 2)..], output.AsSpan(output.Length / 2), width, default);
            }
            else k.Pack(source, output, width, default);
        }
        for (int i = 0; i < 32; i++)
        {
            Pack(baseline, i, panel);
            Pack(candidate, i, other);
            if (!panel.AsSpan().SequenceEqual(other)) throw new Exception("Panel mismatch");
        }
        void Measure(string stage, int rows, int count, Action<Kernels, int> action)
        {
            double Run(Kernels k)
            {
                long start = Stopwatch.GetTimestamp();
                for (int i = 0; i < count; i++) action(k, i);
                return Stopwatch.GetElapsedTime(start).TotalMicroseconds / count;
            }
            for (int pass = 0; pass < 7; pass++)
            {
                double a = Run(pass % 2 == 0 ? baseline : candidate);
                double b = Run(pass % 2 == 0 ? candidate : baseline);
                if (pass % 2 != 0) (a, b) = (b, a);
                Console.WriteLine(FormattableString.Invariant($"{model},{width},{rows},{stage},{pass},{a:F6},{b:F6}"));
            }
        }
        Measure("pack", 0, 1024, (k, i) => Pack(k, i, panel));
        foreach (int rows in new[] { 1, 2, 3, 32, 128, 512 })
        {
            var source = new float[width * rows];
            for (int i = 0; i < source.Length; i++) source[i] = random.NextSingle() - .5f;
            var activations = new byte[groups * rows * 40];
            baseline.Encode(source, activations, default);
            var actual = new float[rows * 16];
            var expected = new float[rows * 16];
            baseline.Multiply(panel, activations, expected, groups, rows, 16, default);
            candidate.Multiply(panel, activations, actual, groups, rows, 16, default);
            if (!MemoryMarshal.AsBytes<float>(expected).SequenceEqual(MemoryMarshal.AsBytes<float>(actual)))
                throw new Exception("Projection mismatch");
            if (rows is 32 or 128)
                Measure("multiply", rows, 4096 / rows, (k, _) =>
                    k.Multiply(panel, activations, actual, groups, rows, 16, default));
        }
    }
}

sealed class Kernels
{
    public delegate void PackPanel(ReadOnlySpan<byte> source, Span<byte> output, int width, CancellationToken ct);
    public delegate void EncodeInput(ReadOnlySpan<float> source, Span<byte> output, CancellationToken ct);
    public delegate void Project(ReadOnlySpan<byte> panel, ReadOnlySpan<byte> source, Span<float> output,
        int groups, int rows, int stride, CancellationToken ct);
    public readonly PackPanel Pack;
    public readonly EncodeInput Encode;
    public readonly Project Multiply;
    public Kernels(string directory, string suffix)
    {
        var context = new AssemblyLoadContext(directory + suffix);
        Assembly Load(string name) => context.LoadFromAssemblyPath(Path.GetFullPath(Path.Combine(directory, name + ".dll")));
        Load("Maomi.LLM.Runtime");
        var assembly = Load("Maomi.LLM.Runtime.Jev.JevOS" + suffix);
        MethodInfo Find(string type, string method) => assembly
            .GetType($"Maomi.LLM.Runtime.Models.Jev.JevOS{suffix}.{type}", true)!
            .GetMethod(method, BindingFlags.NonPublic | BindingFlags.Static)!;
        Pack = Find(suffix == ".Q4" ? "JevOsQ4Packing" : "JevOsPackedWeights", "Pack").CreateDelegate<PackPanel>();
        Encode = Find("JevOsActivations", "Pack").CreateDelegate<EncodeInput>();
        Multiply = Find("JevOsInt8Projection", "Multiply").CreateDelegate<Project>();
    }
}
