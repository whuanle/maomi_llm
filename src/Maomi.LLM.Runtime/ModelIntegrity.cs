using System.Buffers;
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
        int bufferBytes = ModelBufferBytes)
    {
        ValidateDigest(expected); token.ThrowIfCancellationRequested();
        ArgumentOutOfRangeException.ThrowIfLessThan(bufferBytes, 1);
        if (!stream.CanRead || !stream.CanSeek) throw new EngineException(EngineError.IoError, "Integrity verification requires a readable seekable file.", "integrity");
        long length = stream.Length; DateTime stamp = File.GetLastWriteTimeUtc(stream.Name);
        stream.Position = 0;
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        byte[] buffer = ArrayPool<byte>.Shared.Rent(bufferBytes); long count = 0;
        try
        {
            while (true)
            {
                token.ThrowIfCancellationRequested(); int read = stream.Read(buffer.AsSpan(0, bufferBytes));
                if (read == 0) break;
                hash.AppendData(buffer.AsSpan(0, read)); count = checked(count + read);
            }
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
