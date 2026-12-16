using System.Security.Cryptography;

namespace Maomi.LLM.Runtime.Extensibility;

/// <summary>Adapter-owned identity of a local file, independent of untrusted tensor metadata.</summary>
public sealed record ModelCompanion(string Name, int Bytes, string Sha256)
{
    public bool Matches(ReadOnlySpan<byte> data) => data.Length == Bytes &&
        Convert.ToHexString(SHA256.HashData(data)).Equals(Sha256, StringComparison.OrdinalIgnoreCase);
}
