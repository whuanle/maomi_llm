using System.IO.MemoryMappedFiles;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Maomi.LLM.Runtime.Memory;

namespace Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

// One matrix per gate, up and down projection, in layer order. The original F32
// checkpoint remains required for attention, short inputs and Qwen3's last block.
internal sealed class JevInt8File : IDisposable
{
    private readonly FileStream _stream;
    private readonly MemoryMappedViewAccessor _view;
    private readonly int _length;

    private static string Digest(JevEmbedSpec spec) => spec.IsQwen3
        ? "2ec4fa37b5da3d46b71f0b2a85e113fc86ee1c2d9941cd1e93dab34acecd6b94"
        : "536b4c35c7684c97858b8cbb9aa40ecc7d919a5ae774285d0435fc02ae521f64";

    private static void Verify(JevEmbedSpec spec, IncrementalHash hash)
    {
        if (Convert.ToHexStringLower(hash.GetHashAndReset()) != Digest(spec))
            throw new EngineException(EngineError.InvalidModelSchema, "Unexpected JevEmbed INT8 weight digest.", "int8.sha256");
    }

    internal JevInt8File(JevEmbedSpec spec, string path, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        _length = checked(spec.Int8MatrixBytes * spec.Int8MatrixCount);
        _stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1, FileOptions.SequentialScan);
        try
        {
            if (_stream.Length != _length)
                throw new EngineException(EngineError.InvalidModelSchema, "Unexpected JevEmbed INT8 weight size.", "int8.length");
            // Verify through the same read-only handle without faulting the whole
            // mapping into a short-query worker's working set.
            using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            Span<byte> buffer = stackalloc byte[64 * 1024];
            for (int left = _length; left > 0;)
            {
                ct.ThrowIfCancellationRequested();
                var block = buffer[..Math.Min(buffer.Length, left)];
                _stream.ReadExactly(block);
                hash.AppendData(block);
                left -= block.Length;
            }
            Verify(spec, hash);
            ct.ThrowIfCancellationRequested();
            using var file = MemoryMappedFile.CreateFromFile(_stream, null, 0, MemoryMappedFileAccess.Read,
                HandleInheritability.None, leaveOpen: true);
            _view = file.CreateViewAccessor(0, _length, MemoryMappedFileAccess.Read);
        }
        catch { _stream.Dispose(); throw; }
    }

    internal readonly ref struct ReadScope
    {
        private readonly MemoryMappedViewAccessor? _view;
        internal readonly ReadOnlySpan<byte> Bytes;

        internal unsafe ReadScope(JevInt8File? file)
        {
            if (file is null) return;
            _view = file._view;
            byte* start = null;
            _view.SafeMemoryMappedViewHandle.AcquirePointer(ref start);
            Bytes = new ReadOnlySpan<byte>(start + _view.PointerOffset, file._length);
        }

        public void Dispose() => _view?.SafeMemoryMappedViewHandle.ReleasePointer();
    }

    internal static void Export(ModelLease<JevEmbedProfile, JevEmbedConstants> lease, string path, CancellationToken ct)
    {
        var spec = lease.Profile.Spec;
        string temp = Path.Combine(Path.GetDirectoryName(path)!, Path.GetRandomFileName());
        bool created = false;
        try
        {
            using (var output = new FileStream(temp, FileMode.CreateNew, FileAccess.Write, FileShare.None))
            {
                created = true;
                using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
                // The export lease reserves a full session. Reuse just one matrix
                // from that allowance, leaving the on-demand cache untouched.
                var packed = GC.AllocateUninitializedArray<byte>(spec.Int8MatrixBytes);
                for (int i = 0; i < spec.Int8MatrixCount; i++)
                {
                    ct.ThrowIfCancellationRequested();
                    PackMatrix(lease, i, packed, ct);
                    hash.AppendData(packed);
                    output.Write(packed);
                }
                Verify(spec, hash);
                output.Flush(flushToDisk: true);
            }
            ct.ThrowIfCancellationRequested();
            File.Move(temp, path, overwrite: false);
            created = false;
        }
        finally { if (created) File.Delete(temp); }
    }

    internal static void PackMatrix(ModelLease<JevEmbedProfile, JevEmbedConstants> lease, int index,
        byte[] packed, CancellationToken ct)
    {
        var spec = lease.Profile.Spec;
        int width = index % 3 == 2 ? spec.Intermediate : spec.Hidden;
        int bytes = checked(spec.Hidden * spec.Intermediate * sizeof(float));
        lease.WithTensorBytes(spec.Int8Slot(index), 0, bytes,
            static (source, p) => JevInt8Projection.Pack(MemoryMarshal.Cast<byte, float>(source), p.packed, p.width, p.ct),
            (packed, width, ct));
    }

    public void Dispose()
    {
        try { _view.Dispose(); }
        finally { _stream.Dispose(); }
    }
}
