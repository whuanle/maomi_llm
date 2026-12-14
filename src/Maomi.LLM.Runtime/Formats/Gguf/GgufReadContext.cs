using System.Buffers.Binary;
using System.Text;

namespace Maomi.LLM.Runtime.Formats.Gguf;

internal sealed class GgufReadContext(Stream stream, GgufReadLimits limits, CancellationToken cancellationToken)
{
    private static readonly UTF8Encoding StrictUtf8 = new(false, true);
    internal GgufReadLimits Limits { get; } = limits;
    internal ulong Position { get; private set; }
    internal ulong Length { get; set; }
    internal string ObjectName { get; set; } = "header";
    internal ulong AccountedBytes { get; private set; }
    internal ulong ArrayElements { get; private set; }

    internal void CheckCancellation() => cancellationToken.ThrowIfCancellationRequested();

    internal EngineException Error(EngineError code, string message, ulong? offset = null) =>
        new(code, message, ObjectName, offset ?? Position);

    // Monotonic allocation ledger: never credit buffers that become garbage during parsing.
    internal void Charge(ulong bytes)
    {
        if (bytes > (ulong)Limits.MaxMetadataBytes - AccountedBytes)
            throw Error(EngineError.LimitExceeded, "Metadata/directory allocation budget exceeded.");
        AccountedBytes += bytes;
    }

    internal void CountArrayElements(ulong count, ulong offset)
    {
        if (count > (ulong)Limits.MaxArrayElements - ArrayElements)
            throw Error(EngineError.LimitExceeded, "Cumulative array elements exceed policy.", offset);
        ArrayElements += count;
    }

    internal void Read(Span<byte> destination)
    {
        CheckCancellation();
        if ((ulong)destination.Length > Length - Position)
            throw Error(EngineError.TruncatedFile, "Unexpected end of GGUF file.");
        while (!destination.IsEmpty)
        {
            CheckCancellation();
            int read = stream.Read(destination);
            if (read == 0)
                throw Error(EngineError.TruncatedFile, "Unexpected end of GGUF file.");
            Position = checked(Position + (ulong)read);
            destination = destination[read..];
        }
    }

    internal byte U8() { Span<byte> b = stackalloc byte[1]; Read(b); return b[0]; }
    internal ushort U16() { Span<byte> b = stackalloc byte[2]; Read(b); return BinaryPrimitives.ReadUInt16LittleEndian(b); }
    internal uint U32() { Span<byte> b = stackalloc byte[4]; Read(b); return BinaryPrimitives.ReadUInt32LittleEndian(b); }
    internal ulong U64() { Span<byte> b = stackalloc byte[8]; Read(b); return BinaryPrimitives.ReadUInt64LittleEndian(b); }

    internal string String(ulong formatMaxBytes = ulong.MaxValue)
    {
        ulong offset = Position;
        ulong length = U64();
        if (length > formatMaxBytes)
            throw Error(EngineError.InvalidFormat, "String length exceeds this field's GGUF format bound.", offset);
        if (length > (ulong)Limits.MaxStringBytes)
            throw Error(EngineError.LimitExceeded, "String byte length exceeds policy.", offset);
        // Account buffer, decoded string, overhead and conservative decoder allowance BEFORE allocating.
        Charge(checked(64 + 6 * length));
        if (length > Length - Position)
            throw Error(EngineError.TruncatedFile, "String payload is truncated.");
        // Tensor names and most keys fit on the stack. Retain the conservative ledger above
        // and never read ahead into padding or weight payload just to fill an I/O buffer.
        Span<byte> buffer = length <= 256 ? stackalloc byte[(int)length] : new byte[checked((int)length)];
        Read(buffer);
        CheckCancellation();
        try { return StrictUtf8.GetString(buffer); }
        catch (DecoderFallbackException exception)
        {
            throw new EngineException(EngineError.InvalidFormat, "Invalid UTF-8 string.", ObjectName, offset, exception);
        }
    }
}
