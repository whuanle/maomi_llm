namespace Maomi.LLM.Runtime.Models.Vision.Yolo;

public sealed class YoloModel : IDisposable
{
    private readonly object _gate = new();
    private readonly YoloMeta _metadata;
    private IYoloInferenceModel? _inference;
    private int _sessions;
    private bool _closed;

    internal YoloModel(IYoloInferenceModel inference, YoloMeta metadata)
    {
        ArgumentNullException.ThrowIfNull(inference);
        ArgumentNullException.ThrowIfNull(metadata);
        YoloWindowsScheduling.ApplyIfRequested();
        _inference = inference;
        _metadata = metadata;
    }

    public YoloSession CreateSession() => CreateSession(null, null, null);

    internal YoloSession CreateSession(IYoloDetectionPhaseObserver phaseObserver)
    {
        ArgumentNullException.ThrowIfNull(phaseObserver);
        return CreateSession(null, null, phaseObserver);
    }

    internal YoloSession CreateSession(IYoloPreprocessCheckpoint? preprocessCheckpoint,
        IYoloPostprocessCheckpoint? postprocessCheckpoint) =>
        CreateSession(preprocessCheckpoint, postprocessCheckpoint, null);

    private YoloSession CreateSession(
        IYoloPreprocessCheckpoint? preprocessCheckpoint,
        IYoloPostprocessCheckpoint? postprocessCheckpoint,
        IYoloDetectionPhaseObserver? phaseObserver)
    {
        lock (_gate)
        {
            if (_closed)
                throw new ObjectDisposedException(nameof(YoloModel));
            IYoloInferenceModel inference = _inference ??
                throw new ObjectDisposedException(nameof(YoloModel));
            IYoloInferenceSession? session = null;
            try
            {
                session = inference.CreateSession();
                ValidateBufferLength("input", session.Input.Length, inference.InputShape);
                ValidateBufferLength("output", session.Output.Length, inference.OutputShape);
                var yolo = new YoloSession(this, session, inference.OutputShape,
                    _metadata.Names,
                    preprocessCheckpoint, postprocessCheckpoint, phaseObserver);
                session = null;
                _sessions++;
                return yolo;
            }
            catch
            {
                session?.Dispose();
                throw;
            }
        }
    }

    private static void ValidateBufferLength(string name, int length, int[] shape)
    {
        try
        {
            int expected = checked(shape.Aggregate(1, (left, right) => checked(left * right)));
            if (length != expected)
                throw new InvalidOperationException(
                    $"The YOLO inference session {name} buffer has length {length}; expected {expected}.");
        }
        catch (OverflowException error)
        {
            throw new InvalidOperationException(
                $"The YOLO inference session {name} shape is too large.", error);
        }
    }

    internal long ReservedBytes
    {
        get
        {
            lock (_gate) return _inference?.ReservedBytes ?? 0;
        }
    }

    internal int[] InputShape
    {
        get
        {
            lock (_gate)
            {
                if (_closed)
                    throw new ObjectDisposedException(nameof(YoloModel));
                IYoloInferenceModel inference = _inference ??
                    throw new ObjectDisposedException(nameof(YoloModel));
                return inference.InputShape;
            }
        }
    }

    internal int[] OutputShape
    {
        get
        {
            lock (_gate)
            {
                if (_closed)
                    throw new ObjectDisposedException(nameof(YoloModel));
                IYoloInferenceModel inference = _inference ??
                    throw new ObjectDisposedException(nameof(YoloModel));
                return inference.OutputShape;
            }
        }
    }

    internal int ActiveSessions
    {
        get
        {
            lock (_gate) return _sessions;
        }
    }

    internal int ActiveBudgetSessions
    {
        get
        {
            lock (_gate) return _inference?.ActiveBudgetSessions ?? 0;
        }
    }

    internal bool HasInferenceForTest
    {
        get
        {
            lock (_gate) return _inference is not null;
        }
    }

    internal void ReleaseSession()
    {
        IYoloInferenceModel? inference = null;
        lock (_gate)
        {
            if (_sessions <= 0)
                throw new InvalidOperationException("YOLO session count is inconsistent.");
            _sessions--;
            if (_closed && _sessions == 0)
            {
                inference = _inference;
                _inference = null;
            }
        }
        inference?.Dispose();
    }

    public void Dispose()
    {
        IYoloInferenceModel? inference = null;
        lock (_gate)
        {
            if (_closed) return;
            _closed = true;
            if (_sessions == 0)
            {
                inference = _inference;
                _inference = null;
            }
        }
        inference?.Dispose();
    }
}
