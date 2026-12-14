namespace Maomi.LLM.Runtime;

// Explicit values are stable for diagnostics and capability reports.
public enum EngineError
{
    InvalidFormat = 1,
    TruncatedFile = 2,
    LimitExceeded = 3,
    UnsupportedVersion = 4,
    UnsupportedEndian = 5,
    UnsupportedSplitModel = 6,
    UnsupportedTensorType = 7,
    UnsupportedQuantizationVersion = 8,
    UnsupportedArchitecture = 9,
    UnsupportedProfile = 10,
    InvalidModelSchema = 11,
    BudgetExceeded = 12,
    InputLimitExceeded = 13,
    SessionBusy = 14,
    ModelClosing = 15,
    Disposed = 16,
    Cancelled = 17,
    IoError = 18,
    UnsupportedInstructionSet = 19,
    StaleSessionRevision = 20,
    ContextRequired = 21,
}

public sealed class EngineException : Exception
{
    public EngineException(EngineError code, string message, string? objectName = null,
        ulong? offset = null, Exception? innerException = null) : base(message, innerException)
    {
        Code = code;
        ObjectName = objectName;
        Offset = offset;
    }

    public EngineError Code { get; }
    public string? ObjectName { get; }
    public ulong? Offset { get; }
}
