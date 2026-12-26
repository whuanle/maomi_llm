using Maomi.LLM.Runtime.Formats.Gguf;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Extensibility;

internal sealed class AdapterScope
{
    internal bool Active = true;

    internal void Check()
    {
        if (!Active)
            throw new EngineException(EngineError.Disposed, "Adapter callback scope ended.", "adapter");
    }
}

/// <summary>Append-only diagnostics whose lifetime and growth are limited by the validation callback.</summary>
public sealed class ModelDiagnostics
{
    private readonly List<CapabilityIssue> _issues;
    private readonly AdapterScope _scope;
    private readonly int _initial, _maximum;
    internal ModelDiagnostics(List<CapabilityIssue> issues, AdapterScope scope, int maximum)
    {
        _issues = issues;
        _scope = scope;
        _initial = issues.Count;
        _maximum = maximum;
    }
    public int Count
    {
        get
        {
            _scope.Check();
            return _issues.Count;
        }
    }

    /// <summary>Appends one issue while validation is active; checks the bound before allocating its record or growing the collection.</summary>
    /// <exception cref="EngineException">Disposed after the callback; LimitExceeded once this adapter's diagnostic allowance is exhausted.</exception>
    public void Add(EngineError code, string objectName, ulong? offset, string message)
    {
        _scope.Check();
        ArgumentNullException.ThrowIfNull(objectName);
        ArgumentNullException.ThrowIfNull(message);
        if (_issues.Count - _initial >= _maximum)
            throw new EngineException(EngineError.LimitExceeded, "Adapter diagnostic limit exceeded.", "adapter.issues");
        _issues.Add(new(code, objectName, offset, message));
    }
}
/// <summary>Synchronous validation access. Tensor bytes are bounded by this document, never arbitrary file intervals.</summary>
public readonly ref struct ModelValidationContext
{
    private readonly Stream _stream;
    private readonly GgufDocument _document;
    private readonly AdapterScope _scope;
    private readonly ModelDiagnostics _diagnostics;
    private readonly ModelSourceFiles? _sourceFiles;
    private readonly CpuKernelDispatch? _kernels;
    private readonly ModelIntegrityResult? _integrity;
    private readonly bool _allowReadAhead;
    /// <summary>Prepared CPU policy, available before reserving packed constants.</summary>
    public CpuKernelDispatch Kernels
    {
        get { _scope.Check(); return _kernels ?? CpuKernelDispatch.Prepare(); }
    }
    internal ModelValidationContext(GgufDocument document, Stream stream, ModelDiagnostics diagnostics, AdapterScope scope,
        ModelSourceFiles? sourceFiles = null, CpuKernelDispatch? kernels = null, ModelIntegrityResult? integrity = null,
        bool allowReadAhead = false)
    {
        _document = document;
        _stream = stream;
        _diagnostics = diagnostics;
        _scope = scope;
        _sourceFiles = sourceFiles;
        _kernels = kernels;
        _integrity = integrity;
        _allowReadAhead = allowReadAhead;
    }
    public GgufDocument Document
    {
        get
        {
            _scope.Check();
            return _document;
        }
    }

    public ModelDiagnostics Diagnostics
    {
        get
        {
            _scope.Check();
            return _diagnostics;
        }
    }

    /// <summary>Reads a local basename from the model directory, charged cumulatively to this adapter's
    /// validation allowance. Available only for native safetensors; no remote assets are fetched.</summary>
    public ReadOnlyMemory<byte> ReadCompanionFile(string name, int maximumBytes, CancellationToken cancellationToken = default)
    {
        _scope.Check();
        if (_sourceFiles is null) throw new EngineException(EngineError.UnsupportedProfile, "Companion files are unavailable for this source.", name);
        return _sourceFiles.Read(name, maximumBytes, cancellationToken);
    }

    /// <summary>Checks a pinned local companion without keeping its contents in the model descriptor.</summary>
    public void VerifyCompanion(ModelCompanion companion, CancellationToken cancellationToken = default)
    {
        _scope.Check();
        if (_sourceFiles is null) throw new EngineException(EngineError.UnsupportedProfile, "Companion files are unavailable for this source.", companion.Name);
        _sourceFiles.Verify(companion, cancellationToken);
    }

    /// <summary>Verifies complete local file bytes under this callback's admitted validation allowance.</summary>
    public ModelIntegrityResult VerifyFileSha256(string expected, CancellationToken cancellationToken = default)
    {
        _scope.Check();
        ModelIntegrity.ValidateDigest(expected);
        cancellationToken.ThrowIfCancellationRequested();
        if (_integrity is { } integrity)
        {
            if (integrity.Sha256.Equals(expected, StringComparison.OrdinalIgnoreCase)) return integrity;
            throw new EngineException(EngineError.InvalidModelSchema, "Full-file SHA256 mismatch.", "integrity.sha256");
        }
        if (_stream is not FileStream file) throw new EngineException(EngineError.UnsupportedProfile, "Full integrity verification requires a local file handle.", "integrity");
        return ModelIntegrity.Verify(file, expected, cancellationToken, allowReadAhead: _allowReadAhead);
    }

    /// <summary>Reads only a range of a tensor belonging to this document; loops over short reads and observes cancellation.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The tensor is foreign or the relative range exceeds its complete byte length.</exception>
    /// <exception cref="EngineException">Disposed outside validation, or a precise tensor-relative I/O/truncation failure with file offset.</exception>
    public void ReadTensorBytes(GgufTensorInfo tensor, long offset, Span<byte> destination, CancellationToken cancellationToken = default)
    {
        _scope.Check();
        ArgumentNullException.ThrowIfNull(tensor);
        ArgumentOutOfRangeException.ThrowIfNegative(offset);
        if (!ValidatedModelProfile.ContainsReference(_document.Tensors, tensor) ||
            tensor.ByteLength is not ulong length || (ulong)offset > length ||
            (ulong)destination.Length > length - (ulong)offset)
            throw new ArgumentOutOfRangeException(nameof(tensor));
        ulong absolute = checked(_document.DataOffset + tensor.RelativeOffset + (ulong)offset);
        int read = 0;
        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            _stream.Seek(checked((long)absolute), SeekOrigin.Begin);
            while (read < destination.Length)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int count = _stream.Read(destination[read..]);
                if (count == 0)
                    throw new EngineException(EngineError.TruncatedFile, "Tensor data is truncated.", tensor.Name, checked(absolute + (ulong)read));
                read += count;
            }
            cancellationToken.ThrowIfCancellationRequested();
        }
        catch (IOException error)
        {
            throw new EngineException(EngineError.IoError, "I/O failure reading tensor.", tensor.Name, checked(absolute + (ulong)read), error);
        }
        catch (UnauthorizedAccessException error)
        {
            throw new EngineException(EngineError.IoError, "Access denied reading tensor.", tensor.Name, checked(absolute + (ulong)read), error);
        }
    }
}
