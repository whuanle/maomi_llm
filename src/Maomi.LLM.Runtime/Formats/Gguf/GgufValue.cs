using System.Collections.ObjectModel;

namespace Maomi.LLM.Runtime.Formats.Gguf;

public enum GgufValueType : uint
{
    UInt8 = 0, Int8 = 1, UInt16 = 2, Int16 = 3, UInt32 = 4, Int32 = 5,
    Float32 = 6, Bool = 7, String = 8, Array = 9, UInt64 = 10, Int64 = 11, Float64 = 12,
}

// Value contains only an immutable scalar, string, or ReadOnlyCollection<GgufValue>.
public sealed class GgufValue
{
    /// <summary>Creates an immutable string value for a trusted source adapter's vocabulary.</summary>
    public static GgufValue FromString(string value)
    { ArgumentNullException.ThrowIfNull(value); return new(GgufValueType.String, value); }
    internal GgufValue(GgufValueType type, object value, GgufValueType? elementType = null)
    {
        Type = type;
        Value = value;
        ElementType = elementType;
    }

    public GgufValueType Type { get; }
    public object Value { get; }
    public GgufValueType? ElementType { get; }
    public IReadOnlyList<GgufValue> Items => Value is ReadOnlyCollection<GgufValue> items
        ? items : throw new InvalidOperationException("Value is not an array.");
}
