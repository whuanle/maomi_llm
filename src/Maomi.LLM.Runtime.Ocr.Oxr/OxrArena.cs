using System.Runtime.InteropServices;

namespace Maomi.LLM.Runtime.Models.Ocr.Oxr;

// Every model activation and widened weight tile belongs to the admitted Core workspace.
internal ref struct OxrArena(Span<byte> bytes)
{
    private readonly Span<byte> _bytes = bytes;
    private int _offset;
    internal int Mark => _offset;
    internal void Reset(int mark)
    {
        if ((uint)mark > (uint)_offset) throw new ArgumentOutOfRangeException(nameof(mark));
        _offset = mark;
    }
    internal Span<float> Floats(int count) => MemoryMarshal.Cast<byte, float>(Take(count));
    internal Span<int> Ints(int count) => MemoryMarshal.Cast<byte, int>(Take(count));
    private Span<byte> Take(int count)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(count);
        int size = checked(count * 4), start = checked((_offset + 63) & ~63);
        if (start > _bytes.Length || size > _bytes.Length - start)
            throw new EngineException(EngineError.BudgetExceeded, "OXR activation workspace exhausted.", "oxr.workspace");
        _offset = checked(start + size);
        return _bytes.Slice(start, size);
    }
}
