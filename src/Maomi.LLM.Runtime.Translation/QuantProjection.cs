using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Formats.Gguf;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Runtime.Models.Translation;

// A request owns one dispatcher per encoding. The slot table is immutable
// and helpers never depend on a mutable "current tensor type".
internal sealed class QuantizedMatrices
{
    private readonly IReadOnlyList<GgufTensorInfo> _tensors;
    private readonly QuantProjection _main;
    private readonly QuantProjection? _protected;
    private readonly QuantizedGate? _gate;

    internal QuantizedMatrices(CpuScheduler scheduler, int threads, CpuKernelDispatch cpu,
        TranslationEncoding encoding, IReadOnlyList<GgufTensorInfo> tensors)
    {
        _tensors = tensors;
        uint type = encoding == TranslationEncoding.Q8_0 ? 8u : 12u;
        _main = new(scheduler, threads, cpu, type);
        if (threads > 1) _gate = new(scheduler, threads, _main, type);
        if (encoding == TranslationEncoding.Q4_K_M) _protected = new(scheduler, threads, cpu, 14);
    }

    internal bool TryFeedForward(InferenceContext context, int gate, int up, ReadOnlySpan<float> input,
        Span<float> output, Span<float> temporary, int rows, bool reciprocal, CancellationToken ct) =>
        _gate != null && this[gate] == _main && this[up] == _main &&
        _gate.TryProject(context, gate, up, input, output, temporary, rows, reciprocal, ct);

    internal QuantProjection this[int slot] => _tensors[slot].Type == 14 ? _protected! : _main;
}

// Single-token generation reads the compressed
// blocks directly. Prefill expands only four output columns per worker.
internal sealed class QuantProjection(CpuScheduler scheduler, int threads, CpuKernelDispatch cpu, uint type)
    : ParallelProjection(scheduler, threads)
{
    internal void Embed(InferenceContext context, int slot, int id, Span<float> output, CancellationToken ct)
    {
        int bytes = TranslationQuant.RowBytes(type, output.Length);
        context.WithTensorBytes(slot, (long)id * bytes, bytes, static (w, s) =>
            s.Owner.Decode(w, s.Output, s.Token), new State(this, default, output, 1, ct));
    }

    private void Decode(ReadOnlySpan<byte> weights, Span<float> output, CancellationToken ct) =>
        TranslationQuant.Decode(cpu, type, weights, output, ct);

    internal void Project(InferenceContext context, int slot, ReadOnlySpan<float> input,
        Span<float> output, int rows, CancellationToken ct)
    {
        int bytes = checked(TranslationQuant.RowBytes(type, input.Length / rows) * (output.Length / rows));
        context.WithTensorBytes(slot, 0, bytes, static (w, s) =>
            s.Owner.Run(w, s.Input, s.Output, s.Rows, s.Token), new State(this, input, output, rows, ct));
    }

    internal readonly ref struct State(QuantProjection owner, ReadOnlySpan<float> input,
        Span<float> output, int rows, CancellationToken token)
    {
        internal readonly QuantProjection Owner = owner;
        internal readonly ReadOnlySpan<float> Input = input;
        internal readonly Span<float> Output = output;
        internal readonly int Rows = rows;
        internal readonly CancellationToken Token = token;
    }

    internal void Run(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input, Span<float> output,
        int rows, CancellationToken ct)
    {
        if (rows is < 1 or > 513 || input.Length % rows != 0 ||
            input.Length / rows is not (1536 or 2048 or 6144) || output.Length % rows != 0 ||
            output.Length / rows < 4 || input.Overlaps(output) || weights.Overlaps(MemoryMarshal.AsBytes(output)))
            throw new ArgumentException("Invalid quantized projection.");
        int rowBytes = TranslationQuant.RowBytes(type, input.Length / rows);
        int columns = output.Length / rows;
        if (weights.Length != (long)rowBytes * columns) throw new ArgumentException("Invalid weight length.");
        if (TryRun(weights, input, output, rows, rowBytes, ct, minimumMacs: 2048 * 512)) return;
        ProjectColumns(weights, input, output, rows, columns, columns, ct);
    }

    protected override void ProjectColumns(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, int stride, int count, CancellationToken ct)
        => ProjectRange(weights, input, output, rows, stride, count, ct);

    internal void ProjectRange(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, int stride, int count, CancellationToken ct)
    {
        // A 6144-wide panel would write and reread 96 KiB for just two or three queries.
        if (type == 8 && rows is 2 or 3 && input.Length == rows * 6144 && (count & 1) == 0 && cpu.Mode == CpuKernelMode.Avx2 &&
            cpu.UsesFma && Avx2.IsSupported && Fma.IsSupported)
        {
            TranslationQ8.ProjectBatch(weights, input, output, rows, stride, count, ct);
            return;
        }
        if (rows == 1 && (type is 12 or 14) && (count & 1) == 0 &&
            cpu.Mode == CpuKernelMode.Avx2 && cpu.UsesFma && Avx2.IsSupported && Fma.IsSupported)
        {
            if (type == 14) TranslationQ6.Project(weights, input, output[..count], ct);
            else TranslationQ4.Project(weights, input, output[..count], ct);
            return;
        }
        if (rows == 1 && (type == 12 || (count & 1) == 0) && TranslationQuant.TrySingle(cpu, type, weights, input, output, count, ct)) return;
        // Each four-column panel reuses the input. Cap the active rows
        // near 1.125–1.406 MiB, keeping triples intact and avoiding tiny tails.
        int width = input.Length / rows;
        int tile = width switch { 6144 => 60, 2048 => 144, _ => 192 };
        if (input.Length > 448 * 1024)
        {
            while (rows > tile + tile / 2)
            {
                Panel(weights, input[..(tile * width)], output, tile, stride, count, ct);
                input = input[(tile * width)..];
                output = output[(tile * stride)..];
                rows -= tile;
            }
        }
        Panel(weights, input, output, rows, stride, count, ct);
    }

    private unsafe void Panel(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input, Span<float> output,
        int rows, int stride, int count, CancellationToken ct)
    {
        int width = input.Length / rows, bytes = weights.Length / count;
        // Align each output column for the repeated AVX2 loads in the prefill kernel.
        bool vector = cpu.Mode == CpuKernelMode.Avx2 && cpu.UsesFma && Avx2.IsSupported && Fma.IsSupported;
        Span<float> scratch = stackalloc float[4 * width + (vector ? 7 : 0)];
        int skip = vector ? (int)(unchecked(0u - (nuint)Unsafe.AsPointer(ref scratch[0])) & 31) / sizeof(float) : 0;
        Span<float> panel = scratch.Slice(skip, 4 * width);
        for (int col = 0; col < count; col += 4)
        {
            // Hunyuan has 120818 vocabulary columns. In the serial path the
            // overlapping last two stores are local to this single worker.
            col = Math.Min(col, count - 4);
            var source = weights.Slice(col * bytes, 4 * bytes);
            if (vector && type == 12) TranslationQ4.Decode(source, panel, ct);
            else if (vector && type == 14) TranslationQ6.Decode(source, panel, ct);
            else Decode(source, panel, ct);
            var target = output[col..];
            if (JevPanel.TryProject(cpu, panel, input, target, rows, stride, ct)) continue;
            if (MappedLinear.TryFloat32(cpu, MemoryMarshal.AsBytes(panel), input, target, rows, stride, ct)) continue;
            cpu.Gemm(new ReadOnlyMatrixView(panel, 4, width, width), new ReadOnlyMatrixView(input, rows, width, width),
                new MatrixView(target, rows, 4, stride), ct);
        }
    }
}

// Gate and up share one input and one column partition. The caller retains both
// mappings and the existing up workspace until the last helper has returned.
internal sealed class QuantizedGate(CpuScheduler scheduler, int threads, QuantProjection projection, uint type)
    : ParallelProjection(scheduler, threads)
{
    private const int Columns = 6144;
    private int _active;
    private nint _up, _temporary;
    private bool _reciprocal;

    internal bool TryProject(InferenceContext context, int gate, int up, ReadOnlySpan<float> input,
        Span<float> output, Span<float> temporary, int rows, bool reciprocal, CancellationToken ct)
    {
        if (rows is < 1 or > 513 || input.Length % rows != 0 || input.Length / rows is not (1536 or 2048))
            throw new ArgumentException("Invalid quantized gate input.");
        if (AvailableWorkers < 2) return false;
        int bytes = checked(TranslationQuant.RowBytes(type, input.Length / rows) * Columns);
        bool used = false;
        context.WithTensorBytes(gate, 0, bytes, static (weights, s) =>
        {
            s.Gate = weights;
            // PLaMo stores the two halves consecutively in one tensor.
            s.Context.WithTensorBytes(s.Up, s.Offset, weights.Length, static (other, state) =>
                state.Used = state.Owner.TryRunPair(state.Gate, other, state.Input, state.Output, state.Temporary,
                    state.Rows, state.Reciprocal, state.Token), s);
        }, new Borrow(this, context, up, gate == up ? bytes : 0, input, output, temporary, rows, reciprocal, ct, ref used));
        return used;
    }

    internal ref struct Borrow(QuantizedGate owner, InferenceContext context, int up, int offset, ReadOnlySpan<float> input,
        Span<float> output, Span<float> temporary, int rows, bool reciprocal, CancellationToken token, ref bool used)
    {
        internal readonly QuantizedGate Owner = owner;
        internal readonly InferenceContext Context = context;
        internal readonly int Up = up, Offset = offset, Rows = rows;
        internal readonly ReadOnlySpan<float> Input = input;
        internal readonly Span<float> Output = output, Temporary = temporary;
        internal readonly bool Reciprocal = reciprocal;
        internal readonly CancellationToken Token = token;
        internal readonly ref bool Used = ref used;
        internal ReadOnlySpan<byte> Gate;
    }

    internal unsafe bool TryRunPair(ReadOnlySpan<byte> gate, ReadOnlySpan<byte> up, ReadOnlySpan<float> input,
        Span<float> output, Span<float> temporary, int rows, bool reciprocal, CancellationToken ct)
    {
        if (rows is < 1 or > 513 || input.Length % rows != 0 || input.Length / rows is not (1536 or 2048) ||
            output.Length != rows * Columns || temporary.Length != output.Length || gate.Length != up.Length ||
            gate.Length != TranslationQuant.RowBytes(type, input.Length / rows) * Columns ||
            temporary.Overlaps(output) || input.Overlaps(temporary) || input.Overlaps(output) ||
            gate.Overlaps(MemoryMarshal.AsBytes(output)) || up.Overlaps(MemoryMarshal.AsBytes(output)) ||
            up.Overlaps(MemoryMarshal.AsBytes(temporary)) || gate.Overlaps(MemoryMarshal.AsBytes(temporary)))
            throw new ArgumentException("Invalid quantized gate layout.");
        if (Interlocked.Exchange(ref _active, 1) != 0) throw new InvalidOperationException("Concurrent gate dispatch.");
        fixed (byte* w = up)
        fixed (float* scratch = temporary)
        {
            _up = (nint)w;
            _temporary = (nint)scratch;
            _reciprocal = reciprocal;
            try { return TryRun(gate, input, output, rows, gate.Length / Columns, ct); }
            finally
            {
                _up = _temporary = 0;
                Volatile.Write(ref _active, 0);
            }
        }
    }

    protected override unsafe void ProjectColumns(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, int stride, int count, CancellationToken ct)
    {
        int start = rows * stride - output.Length;
        if (stride != Columns || count < 4 || start < 0 || start > stride - count || (count & 3) != 0)
            throw new ArgumentException("Invalid gate shard.");
        var other = new ReadOnlySpan<byte>((byte*)_up + start * (weights.Length / count), weights.Length);
        var tmp = new Span<float>((float*)_temporary + start, output.Length);
        projection.ProjectRange(weights, input, output, rows, stride, count, ct);
        projection.ProjectRange(other, input, tmp, rows, stride, count, ct);
        for (int r = 0; r < rows; r++)
        {
            if ((r & 15) == 0) ct.ThrowIfCancellationRequested();
            var gate = output.Slice(r * stride, count);
            var up = tmp.Slice(r * stride, count);
            for (int i = 0; i < count; i++)
            {
                float x = gate[i], divisor = 1f + MathF.Exp(-x);
                gate[i] = (_reciprocal ? x * (1f / divisor) : x / divisor) * up[i];
            }
        }
    }
}
