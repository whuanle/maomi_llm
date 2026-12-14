using Maomi.LLM.Runtime.Formats.Gguf;
using static Maomi.LLM.Runtime.Tests.Formats.GgufTestBytes;

namespace Maomi.LLM.Runtime.Tests.Formats;

internal static class GgufStreamTests
{
    internal static IReadOnlyList<TestCase> All { get; } =
    [
        new("stream-and-limit-arguments", Arguments),
        new("cancellation-before-and-during-reads", Cancellation),
        new("short-reads-and-caller-ownership", ShortReads),
        new("io-errors-and-premature-eof", IoErrors),
        new("sparse-stream-data-start-overflow", Sparse),
    ];

    private static void Arguments(TestContext context)
    {
        AssertEx.Throws<ArgumentNullException>(() => GgufReader.Read(null!));
        using ProbeStream unreadable = new(Build([])) { Readable = false };
        AssertEx.Throws<ArgumentException>(() => GgufReader.Read(unreadable));
        using ProbeStream unseekable = new(Build([])) { Seekable = false };
        AssertEx.Throws<ArgumentException>(() => GgufReader.Read(unseekable));
        GgufReadLimits[] invalid =
        [
            new() { MaxStringBytes = -1 }, new() { MaxMetadataBytes = -1 }, new() { MaxMetadataBytes = 1023 },
            new() { MaxMetadataCount = -1 }, new() { MaxTensorCount = -1 }, new() { MaxArrayElements = -1 },
            new() { MaxArrayDepth = 0 }, new() { MaxArrayDepth = 65 }, new() { MaxAlignment = 0 }, new() { MaxAlignment = 33 },
            new() { MaxStringBytes = int.MaxValue }, new() { MaxArrayElements = int.MaxValue },
            new() { MaxMetadataCount = int.MaxValue }, new() { MaxTensorCount = int.MaxValue },
        ];
        foreach (GgufReadLimits limits in invalid)
        {
            using ProbeStream stream = new(Build([]));
            AssertEx.Throws<ArgumentOutOfRangeException>(() => GgufReader.Read(stream, limits));
            AssertEx.Equal(0, stream.ReadCalls);
        }
        AssertEx.Equal(0, Parse(Build([]), new() { MaxMetadataCount = 0, MaxTensorCount = 0, MaxArrayElements = 0, MaxStringBytes = 0 }).Tensors.Count);
    }

    private static void Cancellation(TestContext context)
    {
        using CancellationTokenSource source = new(); source.Cancel();
        using ProbeStream stream = new(Build([]));
        AssertEx.Throws<OperationCanceledException>(() => GgufReader.Read(stream, cancellationToken: source.Token));
        AssertEx.Equal(0, stream.ReadCalls);
        using CancellationTokenSource during = new();
        byte[] bytes = Build([new("array", 9, w => { w.Write(0U); w.Write(100UL); w.Write(new byte[100]); })]);
        using ProbeStream partial = new(bytes) { MaxReadBytes = 1, AfterRead = () => { if (!during.IsCancellationRequested) during.Cancel(); } };
        OperationCanceledException error = AssertEx.Throws<OperationCanceledException>(() => GgufReader.Read(partial, cancellationToken: during.Token));
        AssertEx.Equal(during.Token, error.CancellationToken);
        AssertEx.Equal(1, partial.ReadCalls);
        using CancellationTokenSource lastRead = new();
        int reads = 0;
        using ProbeStream final = new(Build([])) { AfterRead = () => { if (++reads == 4) lastRead.Cancel(); } };
        AssertEx.Throws<OperationCanceledException>(() => GgufReader.Read(final, cancellationToken: lastRead.Token));
        AssertEx.Equal(4, final.ReadCalls);
    }

    private static void ShortReads(TestContext context)
    {
        byte[] bytes = Build([new("string", 8, w => String(w, "多次读取"))], [new("x", [4], 24, 0)], payloadBytes: 4);
        using ProbeStream stream = new(bytes) { MaxReadBytes = 1 };
        stream.Position = 5;
        GgufDocument document = GgufReader.Read(stream);
        AssertEx.Equal(4UL, document.WeightBytes);
        AssertEx.True(stream.ReadCalls > 30 && stream.CanRead);
        // Weight payload is never read, even when it is large.
        AssertEx.True(stream.Position < (long)document.DataOffset);
    }

    private static void IoErrors(TestContext context)
    {
        using ProbeStream io = new(Build([])) { ThrowIo = true };
        EngineException error = AssertEx.ThrowsWithCode<EngineException, EngineError>(() => GgufReader.Read(io), static e => e.Code, EngineError.IoError);
        AssertEx.True(error.InnerException is IOException); AssertEx.Equal("header", error.ObjectName); AssertEx.Equal(0UL, error.Offset);
        using ProbeStream shortFile = new(Build([])[..10]) { ReportedLength = 100 };
        AssertEx.ThrowsWithCode<EngineException, EngineError>(() => GgufReader.Read(shortFile), static e => e.Code, EngineError.TruncatedFile);
    }

    private static void Sparse(TestContext context)
    {
        // Stream lengths are signed Int64; dataStart rounding can cross Int64.MaxValue but
        // cannot overflow UInt64. A sparse stream supplies just the compact directory.
        byte[] bytes = Build([], [new("x", [4], 24, (ulong)long.MaxValue - 31)]);
        using ProbeStream stream = new(bytes) { ReportedLength = long.MaxValue };
        AssertEx.ThrowsWithCode<EngineException, EngineError>(() => GgufReader.Read(stream), static e => e.Code, EngineError.TruncatedFile);
    }

    internal sealed class ProbeStream(byte[] bytes) : Stream
    {
        private readonly MemoryStream _stream = new(bytes, writable: false);
        internal bool Readable { get; init; } = true;
        internal bool Seekable { get; init; } = true;
        internal bool ThrowIo { get; init; }
        internal long? ReportedLength { get; init; }
        internal int MaxReadBytes { get; init; } = int.MaxValue;
        internal Action? AfterRead { get; init; }
        internal int ReadCalls { get; private set; }
        public override bool CanRead => Readable && _stream.CanRead;
        public override bool CanSeek => Seekable;
        public override bool CanWrite => false;
        public override long Length => ReportedLength ?? _stream.Length;
        public override long Position { get => _stream.Position; set => _stream.Position = value; }
        public override int Read(Span<byte> buffer)
        {
            ReadCalls++;
            if (ThrowIo) throw new IOException("Injected read error.");
            int count = _stream.Read(buffer[..Math.Min(buffer.Length, MaxReadBytes)]);
            AfterRead?.Invoke(); return count;
        }
        public override int Read(byte[] buffer, int offset, int count) => Read(buffer.AsSpan(offset, count));
        public override long Seek(long offset, SeekOrigin origin) => _stream.Seek(offset, origin);
        public override void Flush() => throw new NotSupportedException();
        public override void SetLength(long value) => throw new NotSupportedException();
        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
        protected override void Dispose(bool disposing) { if (disposing) _stream.Dispose(); base.Dispose(disposing); }
    }
}
