using Maomi.LLM.Runtime.Formats.Gguf;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Formats.Safetensors;

namespace Maomi.LLM.Runtime;

public sealed class ModelLoader
{
    private const int FileBufferBytes = 4 * 1024;
    private readonly EngineOptions _options;
    private readonly ModelAdapterRegistry _adapters;
    private readonly Func<FileStream, WeightMapping> _createMapping;
    private readonly Func<ValidatedModelProfile, WeightMapping, CancellationToken, LoadedModelConstants>? _buildConstants;

    public ModelLoader(EngineOptions? options = null, MemoryBudget? sharedBudget = null, ModelAdapterRegistry? adapters = null)
        : this(options, sharedBudget, static stream => new WeightMapping(stream), null, adapters) { }

    internal ModelLoader(EngineOptions? options, MemoryBudget? sharedBudget, Func<FileStream, WeightMapping> createMapping,
        Func<ValidatedModelProfile, WeightMapping, CancellationToken, LoadedModelConstants>? buildConstants = null, ModelAdapterRegistry? adapters = null)
    {
        _options = options ?? new(); _adapters = adapters ?? ModelAdapterRegistry.Empty;
        _options.Validate();
        Kernels = CpuKernelDispatch.Prepare(_options.CpuKernels);
        if (sharedBudget is not null && (sharedBudget.CapacityBytes != _options.MaxControlledBytes ||
            sharedBudget.SessionCapacity != _options.MaxSessions || sharedBudget.CpuScheduler.MaxConcurrency != _options.MaxCpuConcurrency ||
            sharedBudget.CpuScheduler.MaxQueuedOperations != _options.MaxQueuedCompute))
            throw new ArgumentException("Shared budget capacities must match EngineOptions.", nameof(sharedBudget));
        Budget = sharedBudget ?? new(_options.MaxControlledBytes, _options.MaxSessions, _options.MaxCpuConcurrency, _options.MaxQueuedCompute);
        _createMapping = createMapping;
        _buildConstants = buildConstants;
        // Reader, capability objects, bounded format diagnostics and generic owner state.
        try { ParseReservationBytes = checked(_options.GgufReadLimits.MaxMetadataBytes +
            (long)_options.GgufReadLimits.MaxTensorCount * 2048 + 163840);
            SafetensorsParseReservationBytes = _options.SafetensorsReadLimits.ReservationBytes; }
        catch (OverflowException error) { throw new ArgumentOutOfRangeException(nameof(options), error.Message); }
    }

    /// <summary>Apply this loader's optional SHA-256 policy to an extension format on its own read handle.</summary>
    public void VerifyModelIntegrity(FileStream stream, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(stream);
        cancellationToken.ThrowIfCancellationRequested();
        if (_options.ExpectedModelSha256 is { } expected) ModelIntegrity.Verify(stream, expected, cancellationToken, allowReadAhead: AllowReadAhead);
    }

    internal void CopyModelImage(FileStream stream, Span<byte> destination, CancellationToken cancellationToken = default) =>
        ModelIntegrity.Copy(stream, destination, _options.ExpectedModelSha256, cancellationToken);

    private bool AllowReadAhead => _options.EnableModelReadAhead && _options.MaxCpuConcurrency > 1;
    public MemoryBudget Budget { get; }
    public CpuKernelDispatch Kernels { get; }
    public CpuScheduler CpuScheduler => Budget.CpuScheduler;
    public long ParseReservationBytes { get; }
    public long SafetensorsParseReservationBytes { get; }

    /// <summary>Reads a directory and required small constants through one file handle. No mappings,
    /// sessions or weight copies are created. Parsing is reserved conservatively; the returned snapshot is caller-owned.</summary>
    public ModelDescriptor Inspect(string path, CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        cancellationToken.ThrowIfCancellationRequested();
        try
        {
            using MemoryReservation temporary = Budget.Reserve(ParseReservationBytes);
            // Keep read-ahead bounded while letting sequential metadata parsing avoid one system call per field.
            using FileStream stream = new(ResolveModelPath(path), FileMode.Open, FileAccess.Read, FileShare.Read,
                bufferSize: FileBufferBytes, options: FileOptions.SequentialScan);
            return InspectCore(stream, temporary, cancellationToken);
        }
        catch (EngineException error) { return Failure(error); }
        catch (IOException) { return IoFailure(path); }
        catch (UnauthorizedAccessException) { return IoFailure(path); }
    }

    /// <summary>Validates and maps through the same immutable read handle. No full weight copy is created.</summary>
    /// <remarks>Core byte-accounting overflow reports BudgetExceeded. An adapter callback's OverflowException propagates unchanged;
    /// load rollback still releases any mapping, stream and reservation already constructed.</remarks>
    public LoadedModel Load(string path, CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        cancellationToken.ThrowIfCancellationRequested();
        MemoryReservation? reservation = null;
        FileStream? stream = null;
        WeightMapping? mapping = null;
        LoadedModelConstants? constants = null;
        try
        {
            // Admission precedes opening the stream or allocating parser/report objects.
            reservation = Budget.Reserve(ParseReservationBytes);
            stream = new(ResolveModelPath(path), FileMode.Open, FileAccess.Read, FileShare.Read,
                bufferSize: FileBufferBytes, options: FileOptions.SequentialScan);
            ModelIntegrityResult? integrity = _options.ExpectedModelSha256 is { } expected
                ? ModelIntegrity.Verify(stream, expected, cancellationToken, allowReadAhead: AllowReadAhead) : null;
            ModelDescriptor descriptor = InspectCore(stream, reservation, cancellationToken, integrity);
            if (descriptor.Capability.Format != FormatStatus.Valid ||
                descriptor.Capability.Architecture != SupportStatus.Supported ||
                descriptor.Capability.Compute != SupportStatus.Supported || descriptor.ValidatedProfile is null)
            {
                CapabilityIssue? issue = descriptor.Capability.Issues.FirstOrDefault();
                throw issue is null ? new EngineException(EngineError.InvalidModelSchema, "Model is not loadable.", "model") :
                    new EngineException(issue.Code, issue.Message, issue.ObjectName, issue.Offset);
            }
            long residentBytes;
            try { residentBytes = checked((long)descriptor.EstimatedModelBytes!.Value + LoadedModel.ControlledOverheadBytes); }
            catch (OverflowException error)
            {
                throw new EngineException(EngineError.BudgetExceeded,
                    "Model resident accounting exceeds the supported byte range.", path, innerException: error);
            }
            // Convert the same reservation atomically. Never double-count parser and resident tokens.
            reservation.Resize(residentBytes);
            cancellationToken.ThrowIfCancellationRequested();
            mapping = _createMapping(stream);
            cancellationToken.ThrowIfCancellationRequested();
            if (_buildConstants is not null) constants = _buildConstants(descriptor.ValidatedProfile, mapping, cancellationToken);
            else {
                AdapterScope scope = new();
                try
                {
                    string? directory = descriptor.Document!.FileFormat == ModelFileFormat.Safetensors
                        ? Path.GetDirectoryName(stream.Name) : null;
                    constants = descriptor.Adapter!.BuildConstantsCore(descriptor.ValidatedProfile,
                        new(mapping, descriptor.Document, descriptor.ValidatedProfile, scope, directory, CpuScheduler), cancellationToken);
                }
                finally { scope.Active=false; }
            }
            if (constants is null) throw new EngineException(EngineError.UnsupportedProfile,"Adapter returned no constants owner.","maomi.profile");
            cancellationToken.ThrowIfCancellationRequested();
            LoadedModel model = new(descriptor, mapping, reservation, Budget, Kernels, constants);
            constants = null; mapping = null; stream = null; reservation = null; // Transfer after complete construction.
            return model;
        }
        catch (IOException error) { throw new EngineException(EngineError.IoError, "I/O failure loading or mapping model.", path, innerException: error); }
        catch (UnauthorizedAccessException error) { throw new EngineException(EngineError.IoError, "Access denied loading or mapping model.", path, innerException: error); }
        finally
        {
            try { constants?.Dispose(); }
            finally { try { mapping?.Dispose(); }
                finally { try { stream?.Dispose(); } finally { reservation?.Dispose(); } } }
        }
    }

    private static ModelDescriptor Failure(EngineException error) => new(null, null,
        new(FormatStatus.Partial, SupportStatus.NotEvaluated, SupportStatus.NotEvaluated,
            [new(error.Code, error.ObjectName ?? "file", error.Offset, error.Message)], []), null);

    private static ModelDescriptor IoFailure(string path) => new(null, null,
        new(FormatStatus.Partial, SupportStatus.NotEvaluated, SupportStatus.NotEvaluated,
            [new(EngineError.IoError, path, null, "I/O failure opening or inspecting model file.")], []), null);

    // Shared path exercised with bounded test streams; caller retains stream ownership.
    internal ModelDescriptor Inspect(Stream stream, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        try
        {
            using MemoryReservation temporary = Budget.Reserve(ParseReservationBytes);
            return InspectCore(stream, temporary, cancellationToken);
        }
        catch (EngineException error) { return Failure(error); }
    }

    private ModelDescriptor InspectCore(Stream stream, MemoryReservation reservation, CancellationToken cancellationToken,
        ModelIntegrityResult? integrity = null)
    {
        GgufDocument? document = null;
        ulong? fileBytes = null;
        List<CapabilityIssue> issues = [];
        SupportStatus architecture = SupportStatus.NotEvaluated;
        SupportStatus compute = SupportStatus.NotEvaluated;
        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            // Model inspection/mapping requires a readable random-access file. Character devices
            // (for example Windows NUL) can open successfully but cannot provide Length/Seek.
            // Check the actual shared handle before accessing either; event streams have no such requirement.
            if (!stream.CanRead || !stream.CanSeek)
                throw new EngineException(EngineError.IoError, "Model input must be readable and seekable.", "file");
            fileBytes = checked((ulong)stream.Length);
            bool safetensors = IsSafetensors(stream, cancellationToken);
            if (safetensors) reservation.Resize(SafetensorsParseReservationBytes);
            document = safetensors ? SafetensorsReader.Read(stream, _options.SafetensorsReadLimits, cancellationToken) :
                GgufReader.Read(stream, _options.GgufReadLimits, cancellationToken);
            issues.AddRange(document.Issues.Select(i => new CapabilityIssue(i.Code, i.ObjectName, i.Offset, i.Message)));
            FormatStatus format = document.HasCompleteTensorRanges ? FormatStatus.Valid : FormatStatus.Partial;
            ValidatedModelProfile? profile = null;
            ModelAdapter? adapter = null;
            string? sourceDirectory = safetensors && stream is FileStream file ? Path.GetDirectoryName(file.Name) : null;
            if (safetensors)
            {
                string? modelType = ModelSourceFiles.ReadModelType(sourceDirectory, _options.SafetensorsReadLimits.MaxConfigBytes, cancellationToken, _options.SafetensorsConfigFile);
                var metadata = document.Metadata.ToDictionary(p => p.Key, p => p.Value, StringComparer.Ordinal);
                // Source metadata cannot claim a GGUF architecture/profile. Dispatch uses the explicit registry.
                metadata.Remove("general.architecture"); metadata.Remove("maomi.profile"); metadata.Remove("maomi.schema_version");
                if (modelType is not null)
                {
                    metadata["hf.model_type"] = new(GgufValueType.String, modelType);
                    _adapters.TryGetSafetensors(modelType, out adapter);
                }
                metadata["general.architecture"] = new(GgufValueType.String, adapter?.Architecture ?? modelType ?? "unknown");
                document = new(metadata, document.Tensors.ToArray(), document.Issues.ToArray(), document.DataOffset,
                    document.KnownWeightBytes, 1, checked(document.AccountedMetadataBytes + (ulong)_options.SafetensorsReadLimits.MaxConfigBytes * 16), ModelFileFormat.Safetensors);
            }
            if (!document.Metadata.TryGetValue("general.architecture", out GgufValue? value))
                issues.Add(new(EngineError.InvalidModelSchema, "general.architecture", null, "Required architecture metadata is missing."));
            else if (value.Type != GgufValueType.String)
                issues.Add(new(EngineError.InvalidModelSchema, "general.architecture", null, "Architecture metadata must be STRING."));
            else if (safetensors ? adapter is null : !_adapters.TryGet((string)value.Value, out adapter))
            {
                architecture = SupportStatus.Unsupported;
                issues.Add(new(EngineError.UnsupportedArchitecture, "general.architecture", null, "No adapter is registered for this architecture."));
            }
            else
            {
                architecture = SupportStatus.Supported;
                // Recognition is already proven. Until validation completes, a failed constant read
                // must retain this fact while preventing an execution-compatible result.
                compute = SupportStatus.Unsupported;
                long validationBytes;
                try { validationBytes = checked((safetensors ? SafetensorsParseReservationBytes : ParseReservationBytes) + adapter!.ValidationAllowanceBytes); }
                catch (OverflowException error)
                {
                    throw new EngineException(EngineError.BudgetExceeded,
                        "Validation accounting exceeds the supported byte range.", "adapter.validation", innerException: error);
                }
                reservation.Resize(validationBytes);
                AdapterScope scope = new();
                try { profile = adapter.ValidateCore(new(document,stream,new(issues,scope,adapter.MaximumIssues),scope,
                    safetensors ? new ModelSourceFiles(sourceDirectory, adapter.ValidationAllowanceBytes) : null, Kernels, integrity, AllowReadAhead),cancellationToken); }
                finally { scope.Active=false; }
                profile?.Verify(document,safetensors ? _options.SafetensorsReadLimits.MaxTensorCount : _options.GgufReadLimits.MaxTensorCount);
                compute = profile is null ? SupportStatus.Unsupported : SupportStatus.Supported;
            }

            bool quantized = !safetensors && document.Tensors.Any(t => IsQuantized(t.Type));
            if (quantized && !HasSupportedQuantization(document))
            {
                // Only version 2 is verified against independent official block decoder fixtures.
                issues.Add(new(EngineError.UnsupportedQuantizationVersion, "general.quantization_version", null,
                    "Quantization execution requires the verified UInt32 version 2; missing and unknown versions are unsupported."));
                if (architecture == SupportStatus.Supported) compute = SupportStatus.Unsupported;
                profile = null;
            }
            cancellationToken.ThrowIfCancellationRequested();
            return new(document, fileBytes, new(format, architecture, compute, issues,
                TensorCapabilities(document, architecture, compute)), profile, adapter);
        }
        catch (EngineException error)
        {
            issues.Add(new(error.Code, error.ObjectName ?? "file", error.Offset, error.Message));
            FormatStatus format = error.Code is EngineError.InvalidFormat or EngineError.TruncatedFile ? FormatStatus.Invalid :
                document is { FileFormat: ModelFileFormat.Safetensors, HasCompleteTensorRanges: true } ? FormatStatus.Valid : FormatStatus.Partial;
            return new(document, fileBytes, new(format, architecture, compute, issues,
                TensorCapabilities(document, architecture, compute)), null);
        }
        catch (IOException) { return IoFailure("file"); }
        catch (UnauthorizedAccessException) { return IoFailure("file"); }
    }

    private static string ResolveModelPath(string path)
    {
        if (path.EndsWith(".safetensors.index.json", StringComparison.OrdinalIgnoreCase))
            throw new EngineException(EngineError.UnsupportedSplitModel, "Sharded safetensors are not supported.", path);
        if (!Directory.Exists(path)) return path;
        string model = Path.Combine(path, "model.safetensors");
        if (File.Exists(model)) return model;
        if (File.Exists(Path.Combine(path, "model.safetensors.index.json")))
            throw new EngineException(EngineError.UnsupportedSplitModel, "Sharded safetensors are not supported.", path);
        throw new EngineException(EngineError.IoError, "Directory must contain model.safetensors.", path);
    }

    private static bool IsSafetensors(Stream stream, CancellationToken ct)
    {
        // Detect content rather than suffix. Keep legacy diagnostics for short/unknown containers.
        stream.Seek(0, SeekOrigin.Begin);
        Span<byte> prefix = stackalloc byte[9];
        int read = 0;
        while (read < prefix.Length)
        {
            ct.ThrowIfCancellationRequested();
            int count = stream.Read(prefix[read..]);
            if (count == 0) break;
            read += count;
        }
        ct.ThrowIfCancellationRequested();
        stream.Seek(0, SeekOrigin.Begin);
        return read == 9 && prefix[8] == (byte)'{' && !prefix[..4].SequenceEqual("GGUF"u8) && !prefix[..4].SequenceEqual("FUGG"u8);
    }

    private static bool IsQuantized(uint type) => type is 2 or 6 or 8 or 11 or 12 or 13 or 14;

    private static bool HasSupportedQuantization(GgufDocument document) =>
        document.Metadata.TryGetValue("general.quantization_version", out GgufValue? value) &&
        value.Type == GgufValueType.UInt32 && value.Value is uint version &&
        version == Maomi.LLM.Runtime.Kernels.Scalar.QuantizedKernels.SupportedQuantizationVersion;

    private static TensorCapability[] TensorCapabilities(GgufDocument? document,
        SupportStatus architecture, SupportStatus compute) => document is null ? [] :
        document.Tensors.Select(t => new TensorCapability(t,
            t.ByteLength.HasValue ? SupportStatus.Supported : SupportStatus.Unsupported,
            compute == SupportStatus.Supported || (t.Type is 2 or 8 && HasSupportedQuantization(document)) ? SupportStatus.Supported :
                architecture == SupportStatus.Supported || IsQuantized(t.Type) || !t.ByteLength.HasValue ?
                    SupportStatus.Unsupported : SupportStatus.NotEvaluated)).ToArray();
}


