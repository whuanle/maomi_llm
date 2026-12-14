using System.Text;
using Maomi.LLM.Runtime.Formats.Gguf;

namespace Maomi.LLM.Runtime.Tests.Formats;

// Independent test byte writer. Raw wire types and field ordering; no production exporter/helper.
internal static class GgufTestBytes
{
    internal sealed record Metadata(string Name, uint Type, Action<BinaryWriter> Write);
    internal sealed record Tensor(string Name, ulong[] Dimensions, uint Type, ulong Offset);

    internal static void String(BinaryWriter writer, string text)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(text); writer.Write((ulong)bytes.Length); writer.Write(bytes);
    }

    internal static byte[] Build(Metadata[] metadata, Tensor[]? tensors = null, uint alignment = 32, int payloadBytes = 0)
    {
        tensors ??= [];
        using MemoryStream stream = new();
        using BinaryWriter writer = new(stream, Encoding.UTF8, leaveOpen: true);
        writer.Write("GGUF"u8); writer.Write(3U); writer.Write((ulong)tensors.Length); writer.Write((ulong)metadata.Length);
        foreach (Metadata entry in metadata) { String(writer, entry.Name); writer.Write(entry.Type); entry.Write(writer); }
        foreach (Tensor tensor in tensors)
        {
            String(writer, tensor.Name); writer.Write((uint)tensor.Dimensions.Length);
            foreach (ulong dimension in tensor.Dimensions) writer.Write(dimension);
            writer.Write(tensor.Type); writer.Write(tensor.Offset);
        }
        while (stream.Position % alignment != 0) writer.Write((byte)0);
        writer.Write(new byte[payloadBytes]);
        return stream.ToArray();
    }

    internal static GgufDocument Parse(byte[] bytes, GgufReadLimits? limits = null)
    {
        using MemoryStream stream = new(bytes, writable: false); return GgufReader.Read(stream, limits);
    }

    internal static EngineException Fails(byte[] bytes, EngineError code, string? objectName = null, GgufReadLimits? limits = null)
    {
        EngineException error = AssertEx.ThrowsWithCode<EngineException, EngineError>(() => Parse(bytes, limits), static e => e.Code, code);
        AssertEx.True(error.Offset.HasValue && error.Offset <= (ulong)bytes.Length);
        AssertEx.True(!string.IsNullOrEmpty(error.ObjectName));
        if (objectName is not null) AssertEx.Equal(objectName, error.ObjectName);
        return error;
    }
}
