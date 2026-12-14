using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Extensibility;

namespace Maomi.LLM.Runtime.Models.Jev;

/// <summary>A single host-owned event stream, with an independent zero-initialized recurrent state.</summary>
public sealed class JevSession : ModelSession
{
    private readonly ModelLease<JevValidatedModelProfile,JevConstants> _lease;
    private readonly JevModel _math;
    private readonly sbyte[] _state = new sbyte[32];
    private readonly IJevSessionCheckpoint? _checkpoint;

    private JevSession(LoadedModel model, ModelLease<JevValidatedModelProfile,JevConstants> lease, IJevSessionCheckpoint? checkpoint) : base(lease)
    {
        checkpoint?.Visit(JevSessionCheckpoint.Constructing);
        _lease = lease; _math = new(model, lease); _checkpoint = checkpoint;
    }

    internal static JevSession Create(LoadedModel model, IJevSessionCheckpoint? checkpoint = null)
    {
        // Reserve the workspace and slot before allocating the session, state, gate or math context.
        ModelLease<JevValidatedModelProfile,JevConstants> lease = model.AcquireSessionLease(JevRuntime.Instance);
        try { return new(model, lease, checkpoint); }
        catch { lease.Dispose(); throw; }
    }

    /// <summary>Runs one event. Cancellation before the final commit check preserves state; cancellation after commit cannot undo success.</summary>
    public JevResult Run(ReadOnlySpan<sbyte> structuredFeatures, ReadOnlySpan<byte> filenameUtf8, CancellationToken cancellationToken = default)
    {
        EnterOperation();
        try
        {
            ValidateFeatures(structuredFeatures);
            return Commit(_math.Run(structuredFeatures, filenameUtf8, null, _state, cancellationToken), cancellationToken);
        }
        finally { ExitOperation(); }
    }

    /// <summary>UTF-8 convenience overload that encodes only a bounded prefix of the filename.</summary>
    public JevResult Run(ReadOnlySpan<sbyte> structuredFeatures, string filename, CancellationToken cancellationToken = default)
    {
        EnterOperation();
        try
        {
            ValidateFeatures(structuredFeatures);
            ArgumentNullException.ThrowIfNull(filename);
            return Commit(_math.Run(structuredFeatures, default, filename, _state, cancellationToken), cancellationToken);
        }
        finally { ExitOperation(); }
    }

    private JevResult Commit(JevResult result, CancellationToken ct)
    {
        _checkpoint?.Visit(JevSessionCheckpoint.BeforeCommit);
        // Logical commit point: a racing cancellation after this check belongs to the completed event.
        ct.ThrowIfCancellationRequested();
        result.CopyState(_state);
        _checkpoint?.Visit(JevSessionCheckpoint.AfterCommit);
        return result;
    }

    public void Reset()
    {
        EnterOperation();
        try { _state.AsSpan().Clear(); }
        finally { ExitOperation(); }
    }

    /// <summary>Copies the 32 state bytes into the start of destination.</summary>
    public void CopyState(Span<sbyte> destination)
    {
        EnterOperation();
        try
        {
            if (destination.Length < 32) throw new ArgumentException("Expected destination capacity of at least 32.", nameof(destination));
            _state.CopyTo(destination);
        }
        finally { ExitOperation(); }
    }

    private static void ValidateFeatures(ReadOnlySpan<sbyte> features)
    {
        if (features.Length != 16) throw new ArgumentException("Expected structured features[16].", nameof(features));
    }

}

// Test-only injection seam. The public factory always supplies null; there are no public user callbacks.
internal enum JevSessionCheckpoint { Constructing, BeforeCommit, AfterCommit }
internal interface IJevSessionCheckpoint { void Visit(JevSessionCheckpoint checkpoint); }
