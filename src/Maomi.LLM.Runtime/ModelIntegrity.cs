using System.Buffers;
using System.Runtime.ExceptionServices;
using System.Security.Cryptography;

namespace Maomi.LLM.Runtime;

public sealed record ModelIntegrityResult(string Sha256, long Bytes);

/// <summary>Full-file integrity against a caller-trusted expected digest; this is not signature verification.</summary>
public static class ModelIntegrity
{
    public const int BufferBytes = 64 * 1024;
    internal const int ModelBufferBytes = 256 * 1024;
    internal static void ValidateDigest(string expected)
    {
        ArgumentNullException.ThrowIfNull(expected);
        if (expected.Length != 64 || expected.Any(c => !Uri.IsHexDigit(c))) throw new ArgumentException("Expected SHA256 must contain 64 hex digits.", nameof(expected));
    }
    internal static ModelIntegrityResult Verify(FileStream stream, string expected, CancellationToken token,
        int bufferBytes = ModelBufferBytes, bool allowReadAhead = false)
    {
        ValidateDigest(expected); token.ThrowIfCancellationRequested();
        ArgumentOutOfRangeException.ThrowIfLessThan(bufferBytes, 1);
        if (!stream.CanRead || !stream.CanSeek) throw new EngineException(EngineError.IoError, "Integrity verification requires a readable seekable file.", "integrity");
        long length = stream.Length; DateTime stamp = File.GetLastWriteTimeUtc(stream.Name);
        stream.Position = 0;
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        byte[] buffer = ArrayPool<byte>.Shared.Rent(bufferBytes);
        try
        {
            long count = AppendFile(stream, length, hash, buffer, bufferBytes, token, allowReadAhead);
            token.ThrowIfCancellationRequested();
            if (count != length || stream.Length != length || File.GetLastWriteTimeUtc(stream.Name) != stamp)
                throw new EngineException(EngineError.InvalidModelSchema, "Model file changed during integrity verification.", "integrity");
            string actual = Convert.ToHexStringLower(hash.GetHashAndReset());
            if (!actual.Equals(expected, StringComparison.OrdinalIgnoreCase))
                throw new EngineException(EngineError.InvalidModelSchema, "Full-file SHA256 mismatch.", "integrity.sha256");
            stream.Position = 0; return new(actual, count);
        }
        finally { ArrayPool<byte>.Shared.Return(buffer); }
    }

    // Limit speculative work across simultaneous model loads. A busy verifier
    // never makes another caller wait for the extra thread.
    private static int s_readAheadActive;

    private static long AppendFile(FileStream stream, long length, IncrementalHash hash, byte[] buffer,
        int bufferBytes, CancellationToken token, bool allowReadAhead)
    {
        if (allowReadAhead && (OperatingSystem.IsWindows() || OperatingSystem.IsLinux()) && Environment.ProcessorCount > 1 &&
            length >= 32L * 1024 * 1024 && bufferBytes == ModelBufferBytes &&
            Interlocked.CompareExchange(ref s_readAheadActive, 1, 0) == 0)
        {
            try { return AppendWithReadAhead(stream, hash, buffer, token); }
            finally { Volatile.Write(ref s_readAheadActive, 0); }
        }

        long count = 0;
        while (true)
        {
            token.ThrowIfCancellationRequested();
            int read = stream.Read(buffer.AsSpan(0, bufferBytes));
            if (read == 0) return count;
            hash.AppendData(buffer.AsSpan(0, read));
            count = checked(count + read);
        }
    }

    private static long AppendWithReadAhead(FileStream stream, IncrementalHash hash, byte[] buffer,
        CancellationToken token)
    {
        // The caller alone reads the file. One worker feeds the same SHA-256
        // instance in order. A slot stays occupied until AppendData returns.
        const int chunk = ModelBufferBytes / 2;
        int[] sizes = new int[2];
        using var free = new Semaphore(2, 3);
        using var ready = new Semaphore(0, 3);
        bool abort = false;
        ExceptionDispatchInfo? failure = null;
        var worker = new Thread(() =>
        {
            try
            {
                for (int slot = 0; ; slot ^= 1)
                {
                    ready.WaitOne();
                    if (Volatile.Read(ref abort) || sizes[slot] == 0) return;
                    hash.AppendData(buffer.AsSpan(slot * chunk, sizes[slot]));
                    free.Release();
                }
            }
            catch (Exception ex)
            {
                Volatile.Write(ref failure, ExceptionDispatchInfo.Capture(ex));
                free.Release();
            }
        }) { IsBackground = true, Name = "Maomi model SHA-256" };

        long count = 0;
        bool eof = false;
        worker.UnsafeStart();
        try
        {
            for (int slot = 0; ; slot ^= 1)
            {
                free.WaitOne();
                Volatile.Read(ref failure)?.Throw();
                token.ThrowIfCancellationRequested();
                int read = stream.Read(buffer.AsSpan(slot * chunk, chunk));
                count = checked(count + read);
                sizes[slot] = read;
                ready.Release();
                if (read == 0) { eof = true; break; }
            }
        }
        finally
        {
            if (!eof)
            {
                Volatile.Write(ref abort, true);
                ready.Release();
            }
            // Do not return the pooled buffer while a hash append is in flight,
            // even if the calling thread is interrupted during the join.
            ExceptionDispatchInfo? interrupted = null;
            while (true)
            {
                try { worker.Join(); break; }
                catch (ThreadInterruptedException ex) { interrupted ??= ExceptionDispatchInfo.Capture(ex); }
            }
            interrupted?.Throw();
        }
        failure?.Throw();
        return count;
    }

    internal static ModelIntegrityResult? Copy(FileStream stream, Span<byte> destination,
        string? expected, CancellationToken token)
    {
        ArgumentNullException.ThrowIfNull(stream);
        if (expected is not null) ValidateDigest(expected);
        token.ThrowIfCancellationRequested();
        if (!stream.CanRead || !stream.CanSeek)
            throw new EngineException(EngineError.IoError, "Integrity copy requires a readable seekable file.", "integrity");
        long length = stream.Length;
        if (destination.Length != length)
            throw new EngineException(EngineError.InvalidModelSchema, "Model image length changed before copying.", "integrity");
        DateTime stamp = File.GetLastWriteTimeUtc(stream.Name);
        stream.Position = 0;
        using var hash = expected is null ? null : IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        int offset = 0;
        while (offset < destination.Length)
        {
            token.ThrowIfCancellationRequested();
            int read = stream.Read(destination.Slice(offset, Math.Min(ModelBufferBytes, destination.Length - offset)));
            if (read == 0) throw new EngineException(EngineError.TruncatedFile, "Model image is truncated.", "integrity");
            hash?.AppendData(destination.Slice(offset, read));
            offset += read;
        }
        token.ThrowIfCancellationRequested();
        if (destination.Length != stream.Length || File.GetLastWriteTimeUtc(stream.Name) != stamp)
            throw new EngineException(EngineError.InvalidModelSchema, "Model file changed while copying.", "integrity");
        if (hash is null) return null;
        string actual = Convert.ToHexStringLower(hash.GetHashAndReset());
        if (!actual.Equals(expected, StringComparison.OrdinalIgnoreCase))
            throw new EngineException(EngineError.InvalidModelSchema, "Full-file SHA256 mismatch.", "integrity.sha256");
        return new(actual, length);
    }
}
