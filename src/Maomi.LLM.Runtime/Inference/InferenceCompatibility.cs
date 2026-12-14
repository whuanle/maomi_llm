namespace Maomi.LLM.Runtime.Inference;

/// <summary>Reconstructs bounded compatibility exceptions; retains no original exception or stack.</summary>
public static class InferenceCompatibility
{
    public static Exception CreateException(InferenceFailure? failure) => failure?.Kind switch
    {
        InferenceErrorKind.ArgumentNull => new ArgumentNullException(failure.ParameterName, failure.Message),
        InferenceErrorKind.ArgumentOutOfRange => new ArgumentOutOfRangeException(failure.ParameterName, failure.Message),
        InferenceErrorKind.Argument => new ArgumentException(failure.Message, failure.ParameterName),
        InferenceErrorKind.ObjectDisposed => new ObjectDisposedException(failure.ObjectName, failure.Message),
        _ => new EngineException(failure?.Code ?? EngineError.InvalidModelSchema, failure?.Message ?? "Inference operation failed.", failure?.ObjectName ?? "inference")
    };
}
