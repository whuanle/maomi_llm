using System.Security.Cryptography;

namespace Maomi.LLM.Runtime;

public sealed record ModelIntegrityResult(string Sha256, long Bytes);

/// <summary>Full-file integrity against a caller-trusted expected digest; this is not signature verification.</summary>
public static class ModelIntegrity
{
    public const int BufferBytes = 64 * 1024;
    internal static void ValidateDigest(string expected)
    {
        ArgumentNullException.ThrowIfNull(expected);
        if (expected.Length != 64 || expected.Any(c => !Uri.IsHexDigit(c))) throw new ArgumentException("Expected SHA256 must contain 64 hex digits.", nameof(expected));
    }
    internal static ModelIntegrityResult Verify(FileStream stream, string expected, CancellationToken token)
    {
        ValidateDigest(expected); token.ThrowIfCancellationRequested();
        if (!stream.CanRead || !stream.CanSeek) throw new EngineException(EngineError.IoError, "Integrity verification requires a readable seekable file.", "integrity");
        long length = stream.Length; DateTime stamp = File.GetLastWriteTimeUtc(stream.Name);
        stream.Position = 0;
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        byte[] buffer = new byte[BufferBytes]; long count = 0;
        while (true)
        {
            token.ThrowIfCancellationRequested(); int read = stream.Read(buffer);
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
}
