#:property PublishAot=false
#:property IsAotCompatible=false
#:property PublishTrimmed=false
#:property EnableTrimAnalyzer=false
#:project ../src/Maomi.LLM.Runtime/Maomi.LLM.Runtime.csproj
using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.Loader;
using Maomi.LLM.Runtime.Execution;

if (args.Length != 2) throw new ArgumentException("Expected two trusted release directories.");
CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
if (OperatingSystem.IsWindows() && Environment.GetEnvironmentVariable("TRANSLATION_CPU_MASK") is string mask)
    Process.GetCurrentProcess().ProcessorAffinity = nint.Parse(mask);
var cpu = CpuKernelDispatch.Prepare();
var random = new Random(10439);
var versions = args.Select(Load).ToArray();
Console.WriteLine("rows,round,version,ms");
foreach (int rows in new[] { 37, 64, 103, 256 })
{
    float[] x = Data(rows * 6144, -.5f), g = Data(rows * 16, -1), beta = Data(rows * 16, 0);
    var y = new float[rows * 2048];
    var state = new float[16 * 128 * 128];
    var tile = new float[8 * 64 * 128 + 3 * 64 * 64 + 3 * 64];
    var expected = new float[y.Length];
    var reference = new float[state.Length];
    versions[0](cpu, x, g, beta, expected, reference, tile, rows, 0, 16, default);
    for (int round = -2; round < 12; round++)
    for (int k = 0; k < 2; k++)
    {
        int which = (round + k) & 1;
        Array.Clear(state);
        Array.Fill(tile, float.NaN);
        Array.Fill(y, float.NaN);
        long start = Stopwatch.GetTimestamp();
        versions[which](cpu, x, g, beta, y, state, tile, rows, 0, 16, default);
        double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        if (!MemoryMarshal.AsBytes(y.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(expected.AsSpan())) ||
            !MemoryMarshal.AsBytes(state.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(reference.AsSpan())))
            throw new InvalidDataException("State or output changed.");
        if (round >= 0) Console.WriteLine($"{rows},{round + 1},{(which == 0 ? "A" : "B")},{ms:F6}");
    }
}

float[] Data(int count, float offset)
{
    var values = new float[count];
    for (int i = 0; i < count; i++) values[i] = (random.NextSingle() + offset) * .125f;
    return values;
}

static Chunk Load(string dir)
{
    var context = new AssemblyLoadContext(null);
    var assembly = context.LoadFromAssemblyPath(Path.GetFullPath(Path.Combine(dir, "Maomi.LLM.Runtime.Translation.IndexTranslate.dll")));
    var model = assembly.GetType("Maomi.LLM.Runtime.Models.Translation.IndexTranslate.IndexTranslateModel", true)!;
    return model.GetMethod("ChunkHeads", BindingFlags.Static | BindingFlags.NonPublic)!.CreateDelegate<Chunk>();
}

delegate void Chunk(CpuKernelDispatch cpu, ReadOnlySpan<float> mixed, ReadOnlySpan<float> decay,
    ReadOnlySpan<float> beta, Span<float> output, Span<float> states, Span<float> scratch,
    int rows, int firstHead, int endHead, CancellationToken ct);
