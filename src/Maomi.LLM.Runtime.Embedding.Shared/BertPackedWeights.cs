using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Runtime.Models.Embedding;

// Only Q/K/V, attention output and the two FFN matrices can be packed.
// Admit the entire layout up front. Build lazily under the live operation's
// tensor and constants leases. Never retain read-only mapping spans.
internal sealed class BertPackedWeights(int layers)
{
    private readonly AlignedPanels?[] _slots = new AlignedPanels[5 + 16 * layers];
    private readonly object _gate = new();
    private float[]? _decode;

    // Includes the largest 16-row conversion panel, array and table headers.
    internal static ulong Reservation(int layers, int width) =>
        checked(256UL * 1024 + (ulong)layers * 12 * (ulong)width * (ulong)width * sizeof(float));

    internal ReadOnlySpan<float> Get(int slot, ReadOnlySpan<byte> bytes, WeightEncoding encoding,
        int width, int columns, CpuKernelDispatch cpu, CancellationToken ct, BertPackedProjection? projection)
    {
        if (Volatile.Read(ref _slots[slot]) is { } ready) return ready.Values.Span;
        while (!Monitor.TryEnter(_gate, 2)) ct.ThrowIfCancellationRequested();
        try
        {
            ct.ThrowIfCancellationRequested();
            if (_slots[slot] is { } existing) return existing.Values.Span;
            var panels = new AlignedPanels(checked(width * columns));
            var packed = panels.Values.Span;
            if (encoding == WeightEncoding.F32)
                BertPanelPacker.Pack(projection?.Packer, MemoryMarshal.Cast<byte, float>(bytes), packed, width, ct);
            else
            {
                // A single panel suffices even for the FFN down projection.
                var decoded = (_decode ??= new float[16 * 2048]).AsSpan(0, 16 * width);
                int chunk = bytes.Length / columns * 16;
                for (int c = 0; c < columns; c += 16)
                {
                    ct.ThrowIfCancellationRequested();
                    var panel = bytes.Slice(c / 16 * chunk, chunk);
                    if (encoding == WeightEncoding.F16)
                        BertWorkspace.ExpandHalf(MemoryMarshal.Cast<byte, ushort>(panel), decoded, true);
                    else if (encoding == WeightEncoding.Q8_0)
                        CpuWeightTiles.DecodeQ8(cpu, panel, decoded, ct);
                    else throw new ArgumentException("Unsupported packed BERT precision.");
                    PackedProjection.Pack(decoded, packed.Slice(c * width, 16 * width), width, ct);
                }
            }
            ct.ThrowIfCancellationRequested();
            Volatile.Write(ref _slots[slot], panels);
            return packed;
        }
        finally { Monitor.Exit(_gate); }
    }

    internal void Clear()
    {
        Array.Clear(_slots);
        _decode = null;
    }
}

// ParallelProjection partitions at multiples of 16 output channels. Its
// synchronous join keeps all panel references within their constants lease.
internal sealed class BertPackedProjection(CpuScheduler scheduler, CpuKernelDispatch cpu, int threads,
    Func<IThreadPoolWorkItem, bool>? queue)
    : ParallelProjection(scheduler, threads, queue, shortJoin: true)
{
    private readonly CpuScheduler _scheduler = scheduler;
    private readonly int _threads = threads;
    private BertPanelPacker? _packer;
    internal BertPanelPacker Packer => _packer ??= new(_scheduler, _threads);

    internal bool TryProject(ReadOnlySpan<float> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, int width, CancellationToken ct) =>
        TryRun(MemoryMarshal.AsBytes(weights), input, output, rows, width * sizeof(float), ct,
            minimumMacs: 1024 * 1024);

    protected override void ProjectColumns(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, int stride, int count, CancellationToken ct) =>
        PackedProjection.Project(MemoryMarshal.Cast<byte, float>(weights), input, output, rows,
            input.Length / rows, stride, ct, cpu);
}
