using Maomi.LLM.Runtime.Models.Jev;
using System.Buffers.Binary;

namespace Maomi.LLM.Runtime.Tests.Formats;

// Test-only, independent wire writer. Production exporter belongs to a later task.
internal sealed class JevTestBytes
{
    internal List<GgufTestBytes.Metadata> Metadata { get; } =
    [
        Text("general.architecture", "maomijev"), Text("general.name", "synthetic JEV"),
        Text("maomi.profile", "jev.int8-recurrent.v1"), Text("maomi.reference_revision", "test-revision"),
        Number("maomi.schema_version", 1), Number("maomi.jev.model_gen", 73), Number("maomi.jev.shift1", 3),
        Number("maomi.jev.shift2", 4), Number("maomi.jev.emb_shift", 5),
        Number("maomi.jev.thresh_deny", 201), Number("maomi.jev.max_uncertainty", 17),
    ];
    internal List<GgufTestBytes.Tensor> Tensors { get; } =
    [
        new("jev.emb", [16, 1024], 24, 0), new("jev.w1", [64, 64], 24, 0),
        new("jev.b1", [64], 26, 0), new("jev.w2", [64, 4], 24, 0),
        new("jev.b2", [4], 26, 0), new("jev.sigmoid_lut", [256], 26, 0),
    ];
    internal static GgufTestBytes.Metadata Text(string key, string value) => new(key, 8, w => GgufTestBytes.String(w, value));
    internal static GgufTestBytes.Metadata Number(string key, uint value) => new(key, 4, w => w.Write(value));
    internal void Set(GgufTestBytes.Metadata value)
    {
        Metadata.RemoveAll(m => m.Name == value.Name);
        Metadata.Add(value);
    }

    internal (byte[] Bytes, int DataOffset, int LutOffset) Build(int? badLutIndex = null, int badLutValue = 0)
    {
        ulong offset = 0;
        List<GgufTestBytes.Tensor> directory = [];
        foreach (GgufTestBytes.Tensor tensor in Tensors)
        {
            offset = (offset + 31) / 32 * 32;
            directory.Add(tensor with { Offset = offset });
            ulong elements = 1;
            foreach (ulong dimension in tensor.Dimensions) elements *= dimension;
            // Independent layout constants, never call the production trait table.
            offset += tensor.Type switch { 0 or 26 => elements * 4, 1 => elements * 2,
                2 => elements / 32 * 18, 8 => elements / 32 * 34, _ => elements };
        }
        byte[] bytes = GgufTestBytes.Build(Metadata.ToArray(), directory.ToArray(), payloadBytes: checked((int)offset));
        int dataOffset = bytes.Length - checked((int)offset);
        GgufTestBytes.Tensor? lut = directory.FirstOrDefault(t => t.Name == "jev.sigmoid_lut");
        int lutOffset = lut is null ? -1 : checked(dataOffset + (int)lut.Offset);
        if (lut is { Type: 26 } && lut.Dimensions.SequenceEqual(new ulong[] { 256 }))
            for (int i = 0; i < 256; i++) BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(lutOffset + i * 4, 4),
                badLutIndex == i ? badLutValue : 255 - i);
        return (bytes, dataOffset, lutOffset);
    }
}
