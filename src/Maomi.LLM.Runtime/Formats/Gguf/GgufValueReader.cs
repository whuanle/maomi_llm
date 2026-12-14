namespace Maomi.LLM.Runtime.Formats.Gguf;

internal static class GgufValueReader
{
    internal static GgufValueType ReadType(GgufReadContext context)
    {
        ulong offset = context.Position;
        uint type = context.U32();
        if (type > 12)
            throw context.Error(EngineError.InvalidFormat, "Unknown metadata value type; payload length cannot be inferred.", offset);
        return (GgufValueType)type;
    }

    internal static GgufValue Read(GgufReadContext context, GgufValueType type, int depth = 0)
    {
        context.CheckCancellation();
        context.Charge(96); // Value object plus worst-case scalar box / array wrapper.
        object value;
        switch (type)
        {
            case GgufValueType.UInt8: value = context.U8(); break;
            case GgufValueType.Int8: value = unchecked((sbyte)context.U8()); break;
            case GgufValueType.UInt16: value = context.U16(); break;
            case GgufValueType.Int16: value = unchecked((short)context.U16()); break;
            case GgufValueType.UInt32: value = context.U32(); break;
            case GgufValueType.Int32: value = unchecked((int)context.U32()); break;
            case GgufValueType.Float32: value = BitConverter.UInt32BitsToSingle(context.U32()); break;
            case GgufValueType.Bool:
                ulong offset = context.Position;
                byte boolean = context.U8();
                if (boolean > 1) throw context.Error(EngineError.InvalidFormat, "Bool must be 0 or 1.", offset);
                value = boolean != 0;
                break;
            case GgufValueType.String: value = context.String(); break;
            case GgufValueType.UInt64: value = context.U64(); break;
            case GgufValueType.Int64: value = unchecked((long)context.U64()); break;
            case GgufValueType.Float64: value = BitConverter.UInt64BitsToDouble(context.U64()); break;
            case GgufValueType.Array:
                if (depth >= context.Limits.MaxArrayDepth)
                    throw context.Error(EngineError.LimitExceeded, "Array nesting exceeds policy.");
                GgufValueType elementType = ReadType(context);
                ulong countOffset = context.Position;
                ulong count = context.U64();
                if (count > (ulong)context.Limits.MaxArrayElements)
                    throw context.Error(EngineError.LimitExceeded, "Array element count exceeds policy.", countOffset);
                context.CountArrayElements(count, countOffset);
                // References AND all child objects are reserved before allocating the reference array.
                // Children charge their 96 bytes as they are decoded; reserving checks the peak up front.
                ulong arrayCost = checked(32 + 8 * count);
                ulong childCost = checked(96 * count);
                if (checked(context.AccountedBytes + arrayCost + childCost) > (ulong)context.Limits.MaxMetadataBytes)
                    throw context.Error(EngineError.LimitExceeded, "Array values exceed allocation budget.", countOffset);
                context.Charge(arrayCost);
                GgufValue[] items = new GgufValue[checked((int)count)];
                for (int i = 0; i < items.Length; i++) items[i] = Read(context, elementType, depth + 1);
                return new(type, System.Array.AsReadOnly(items), elementType);
            default: throw context.Error(EngineError.InvalidFormat, "Unknown metadata value type.");
        }
        return new(type, value);
    }
}
