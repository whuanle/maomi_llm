using System.Security.Cryptography;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Tests;

internal static class ModelIntegrityTests
{
    internal static IReadOnlyList<TestCase> All { get; } =
    [
        new("integrity-read-ahead-policy-and-contention", ReadAheadPolicy),
        new("integrity-large-file-pin-tail-and-rewind", LargeFile),
        new("integrity-large-file-cancel-io-retry-short-reads-and-truncation", InterruptedReads),
    ];

    private const int FileBytes = 32 * 1024 * 1024 + 37;

    private static ModelIntegrityResult Verify(FileStream stream, string expected, CancellationToken token = default)
        => ModelIntegrity.Verify(stream, expected, token, allowReadAhead: true);

    private static void ReadAheadPolicy(TestContext context)
    {
        using var directory = context.CreateTemporaryDirectory();
        string path = Path.Combine(directory.DirectoryPath, "model.bin");
        string expected = WriteModel(path);
        bool supported = (OperatingSystem.IsWindows() || OperatingSystem.IsLinux()) && Environment.ProcessorCount > 1;
        int serial = ModelIntegrity.ModelBufferBytes;
        int enabled = supported ? serial / 2 : serial;
        var options = new EngineOptions { MaxCpuConcurrency = 2, ExpectedModelSha256 = expected };
        var parallel = options with { EnableModelReadAhead = true };

        void Check(EngineOptions settings, int expectedRequest, Action? during = null)
        {
            var loader = new ModelLoader(settings);
            using var cpu = loader.CpuScheduler;
            using var file = new ProbeFileStream(path);
            if (during is not null) file.OnSecondRead(during);
            loader.VerifyModelIntegrity(file);
            AssertEx.Equal(expectedRequest, file.MaxRequest);
            AssertEx.Equal(0L, file.Position);
        }

        Check(options, serial);
        Check(parallel with { MaxCpuConcurrency = 1 }, serial);
        // A second verification while the first is active must neither wait nor launch another helper.
        Check(parallel, enabled, () => Task.Run(() => Check(parallel, serial))
            .WaitAsync(TimeSpan.FromSeconds(15)).GetAwaiter().GetResult());
        Check(parallel, enabled);

        using (var resize = File.OpenWrite(path)) resize.SetLength(32 * 1024 * 1024 - 1);
        string changed;
        using (var shorter = File.OpenRead(path)) changed = Convert.ToHexStringLower(SHA256.HashData(shorter));
        Check(parallel with { ExpectedModelSha256 = changed }, serial);
    }

    private static void LargeFile(TestContext context)
    {
        using var directory = context.CreateTemporaryDirectory();
        string path = Path.Combine(directory.DirectoryPath, "model.bin");
        string expected = WriteModel(path);
        using var stream = File.OpenRead(path);
        string wrong = expected[..^1] + (expected[^1] == '0' ? '1' : '0');
        EngineException mismatch = AssertEx.Throws<EngineException>(() => Verify(stream, wrong));
        AssertEx.Equal(EngineError.InvalidModelSchema, mismatch.Code);
        AssertEx.Equal("integrity.sha256", mismatch.ObjectName);

        stream.Position = 17;
        ModelIntegrityResult result = Verify(stream, expected.ToUpperInvariant());
        AssertEx.Equal(expected, result.Sha256);
        AssertEx.Equal((long)FileBytes, result.Bytes);
        AssertEx.Equal(0L, stream.Position);
    }

    private static void InterruptedReads(TestContext context)
    {
        using var directory = context.CreateTemporaryDirectory();
        string path = Path.Combine(directory.DirectoryPath, "model.bin");
        string expected = WriteModel(path);
        using var stream = new ProbeFileStream(path);
        using var stop = new CancellationTokenSource();
        stream.OnSecondRead(stop.Cancel);
        OperationCanceledException canceled = AssertEx.Throws<OperationCanceledException>(
            () => Verify(stream, expected, stop.Token));
        AssertEx.Equal(stop.Token, canceled.CancellationToken);

        var failure = new IOException("Injected model read failure.");
        stream.OnSecondRead(() => throw failure);
        AssertEx.Equal(failure, AssertEx.Throws<IOException>(() => Verify(stream, expected)));

        // Retry on the same handle. Every full read is shorter than the requested buffer.
        ModelIntegrityResult retry = Verify(stream, expected);
        if ((OperatingSystem.IsWindows() || OperatingSystem.IsLinux()) && Environment.ProcessorCount > 1)
            AssertEx.Equal(ModelIntegrity.ModelBufferBytes / 2, stream.MaxRequest);
        AssertEx.Equal(expected, retry.Sha256);
        AssertEx.Equal((long)FileBytes, retry.Bytes);
        AssertEx.Equal(0L, stream.Position);

        // Interrupt the caller just as the final read returns. Depending on
        // worker scheduling, either the join or the next wait sees the interrupt.
        if ((OperatingSystem.IsWindows() || OperatingSystem.IsLinux()) && Environment.ProcessorCount > 1)
        {
            stream.InterruptAtEnd = true;
            var interrupted = Task.Factory.StartNew(() =>
                AssertEx.Throws<ThreadInterruptedException>(() =>
                {
                    Verify(stream, expected);
                    Thread.Sleep(1);
                }), CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
            interrupted.WaitAsync(TimeSpan.FromSeconds(15)).GetAwaiter().GetResult();
            stream.InterruptAtEnd = false;
            AssertEx.Equal(expected, Verify(stream, expected).Sha256);
        }

        stream.OnSecondRead(() => stream.SetLength(FileBytes - 1));
        EngineException changed = AssertEx.Throws<EngineException>(() => Verify(stream, expected));
        AssertEx.Equal(EngineError.InvalidModelSchema, changed.Code);
        AssertEx.Equal("integrity", changed.ObjectName);
    }

    private static string WriteModel(string path)
    {
        using var stream = File.Create(path);
        byte[] block = new byte[64 * 1024];
        new Random(179).NextBytes(block);
        for (int offset = 0; offset < FileBytes; offset += block.Length)
        {
            // Distinguish blocks so a skipped, duplicated or reordered buffer changes the digest.
            BitConverter.TryWriteBytes(block, offset);
            stream.Write(block, 0, Math.Min(block.Length, FileBytes - offset));
        }
        stream.Position = 0;
        return Convert.ToHexStringLower(SHA256.HashData(stream));
    }

    private sealed class ProbeFileStream(string path) : FileStream(path, FileMode.Open, FileAccess.ReadWrite, FileShare.ReadWrite)
    {
        private const int MaxReadBytes = 61 * 1024 + 3;
        internal bool InterruptAtEnd { get; set; }
        internal int MaxRequest { get; private set; }
        private int _reads;
        private Action? _callback;

        internal void OnSecondRead(Action callback)
        {
            _reads = 0;
            _callback = callback;
        }

        public override int Read(Span<byte> buffer)
        {
            MaxRequest = Math.Max(MaxRequest, buffer.Length);
            int read = base.Read(buffer[..Math.Min(buffer.Length, MaxReadBytes)]);
            if (read == 0 && InterruptAtEnd) Thread.CurrentThread.Interrupt();
            if (++_reads == 2) _callback?.Invoke();
            return read;
        }
    }
}
