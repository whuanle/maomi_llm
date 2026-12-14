using System.Buffers.Binary;
using System.Text;
using Maomi.LLM.Runtime.Formats.Safetensors;
using Maomi.LLM.Runtime.Formats.Gguf;

namespace Maomi.LLM.Runtime.Tests.Formats;

internal static class SafetensorsTests
{
    internal static IReadOnlyList<TestCase> All { get; } =
    [
        new("native-layout-scalar-empty-and-dtypes", Layout),
        new("strict-json-directory-and-payload-validation", Invalid),
        new("bounded-header-count-rank-and-overflow", Limits),
        new("short-reads-no-weight-read-and-cancellation", Streams),
        new("loader-identifies-format-and-releases-budget", Loader),
    ];

    internal static byte[] Wire(string json, int payload = 0)
    {
        byte[] header = Encoding.UTF8.GetBytes(json);
        int padded = (header.Length + 7) / 8 * 8;
        byte[] bytes = new byte[8 + padded + payload];
        BinaryPrimitives.WriteUInt64LittleEndian(bytes, (ulong)padded);
        header.CopyTo(bytes, 8);
        bytes.AsSpan(8 + header.Length, padded - header.Length).Fill(32);
        return bytes;
    }
    private static GgufDocument Read(byte[] bytes, SafetensorsReadLimits? limits = null)
    { using MemoryStream stream = new(bytes); return SafetensorsReader.Read(stream, limits); }
    private static void Reject(string json, int payload = 0, EngineError code = EngineError.InvalidFormat) =>
        AssertEx.ThrowsWithCode<EngineException, EngineError>(() => Read(Wire(json, payload)), e => e.Code, code);

    private static void Layout(TestContext _)
    {
        var doc = Read(Wire("{\"matrix\":{\"dtype\":\"F32\",\"shape\":[2,3],\"data_offsets\":[0,24]},\"scalar\":{\"dtype\":\"I64\",\"shape\":[],\"data_offsets\":[24,32]},\"empty\":{\"dtype\":\"F16\",\"shape\":[0,8],\"data_offsets\":[32,32]},\"__metadata__\":{\"format\":\"pt\"}}", 32));
        AssertEx.Equal(ModelFileFormat.Safetensors, doc.FileFormat);
        AssertEx.Equal(32UL, doc.WeightBytes);
        AssertEx.True(doc.Tensors[0].Dimensions.SequenceEqual(new ulong[] { 3, 2 }));
        AssertEx.Equal("F32", doc.Tensors[0].SourceDtype);
        AssertEx.Equal(0, doc.Tensors[1].Dimensions.Count);
        AssertEx.Equal(1UL, doc.Tensors[1].ElementCount);
        AssertEx.Equal(0UL, doc.Tensors[2].ByteLength);
        AssertEx.Equal("pt", (string)doc.Metadata["format"].Value);
        foreach (var (dtype, size) in new[] { ("BOOL",1), ("I8",1), ("U8",1), ("I16",2), ("U16",2), ("F16",2), ("BF16",2), ("F32",4), ("F64",8), ("I32",4), ("U32",4), ("I64",8), ("U64",8), ("F8_E4M3",1), ("F8_E5M2",1), ("F8_E8M0",1) })
            AssertEx.Equal((ulong)size, Read(Wire($"{{\"x\":{{\"dtype\":\"{dtype}\",\"shape\":[1],\"data_offsets\":[0,{size}]}}}}", size)).WeightBytes);
        AssertEx.Equal(0UL, Read(Wire("{}")).WeightBytes);
    }

    private static void Invalid(TestContext _)
    {
        foreach (string json in new[] {
            "[]", " { }", "{}{}", "{\"x\":{},\"x\":{}}", "{\"__metadata__\":{\"a\":\"b\",\"a\":\"c\"}}",
            "{\"__metadata__\":{\"a\":1}}", "{\"x\":{\"dtype\":\"F32\",\"dtype\":\"F16\",\"shape\":[0],\"data_offsets\":[0,0]}}",
            "{\"x\":{\"dtype\":\"F32\",\"shape\":[-1],\"data_offsets\":[0,0]}}",
            "{\"x\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,0]}}",
            "{\"x\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,0]}}" }) Reject(json);
        Reject("{\"x\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}}", 8);
        Reject("{\"x\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\"y\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}", 4);
        Reject("{\"x\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}", 5);
        Reject("{\"x\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}", 3, EngineError.TruncatedFile);
        Reject("{\"x\":{\"dtype\":\"FUTURE\",\"shape\":[0],\"data_offsets\":[0,0]}}", code: EngineError.UnsupportedTensorType);
        byte[] utf8 = Wire("{\"x\":\"ok\"}"); utf8[10] = 255;
        AssertEx.ThrowsWithCode<EngineException, EngineError>(() => Read(utf8), e => e.Code, EngineError.InvalidFormat);
        byte[] prefix = new byte[8]; BinaryPrimitives.WriteUInt64LittleEndian(prefix, 16);
        AssertEx.ThrowsWithCode<EngineException, EngineError>(() => Read(prefix), e => e.Code, EngineError.TruncatedFile);
    }

    private static void Limits(TestContext _)
    {
        AssertEx.ThrowsWithCode<EngineException, EngineError>(() => Read(Wire("{}"), new() { MaxHeaderBytes = 1 }), e => e.Code, EngineError.LimitExceeded);
        AssertEx.ThrowsWithCode<EngineException, EngineError>(() => Read(Wire("{\"x\":{\"dtype\":\"I8\",\"shape\":[0],\"data_offsets\":[0,0]}}"), new() { MaxTensorCount = 0 }), e => e.Code, EngineError.LimitExceeded);
        Reject("{\"x\":{\"dtype\":\"F32\",\"shape\":[18446744073709551615,2],\"data_offsets\":[0,0]}}");
        // A zero dimension means zero elements even when preceding dimensions would overflow.
        AssertEx.Equal(0UL, Read(Wire("{\"x\":{\"dtype\":\"F32\",\"shape\":[18446744073709551615,2,0],\"data_offsets\":[0,0]}}")).WeightBytes);
    }

    private static void Streams(TestContext _)
    {
        byte[] bytes = Wire("{\"x\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}", 4);
        using GgufStreamTests.ProbeStream stream = new(bytes) { MaxReadBytes = 1 };
        var doc = SafetensorsReader.Read(stream);
        AssertEx.Equal((long)doc.DataOffset, stream.Position);
        AssertEx.True(stream.CanRead);
        using CancellationTokenSource cts = new();
        using GgufStreamTests.ProbeStream cancelled = new(bytes) { MaxReadBytes = 1, AfterRead = cts.Cancel };
        AssertEx.Throws<OperationCanceledException>(() => SafetensorsReader.Read(cancelled, cancellationToken: cts.Token));
        using GgufStreamTests.ProbeStream io = new(bytes) { ThrowIo = true };
        AssertEx.ThrowsWithCode<EngineException, EngineError>(() => SafetensorsReader.Read(io), e => e.Code, EngineError.IoError);
    }

    private static void Loader(TestContext context)
    {
        using var temp = context.CreateTemporaryDirectory();
        string path = Path.Combine(temp.DirectoryPath, "model.safetensors");
        File.WriteAllBytes(path, Wire("{\"x\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}", 4));
        ModelLoader loader = new();
        foreach (string entry in new[] { path, temp.DirectoryPath })
        {
            var d = loader.Inspect(entry);
            AssertEx.Equal(ModelFileFormat.Safetensors, d.FileFormat);
            AssertEx.Equal(FormatStatus.Valid, d.Capability.Format);
            AssertEx.True(d.FileVersion is null);
            AssertEx.Equal(SupportStatus.Unsupported, d.Capability.Architecture);
            AssertEx.ThrowsWithCode<EngineException, EngineError>(() => loader.Load(entry), e => e.Code, EngineError.UnsupportedArchitecture);
            AssertEx.Equal(0L, loader.Budget.ReservedBytes);
        }
    }
}
