using System.Buffers.Binary;
using System.Diagnostics.CodeAnalysis;
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Maomi.LLM.Image;
using Maomi.LLM.Runtime.Models.Vision.Video;

internal static class VideoImageViewTests
{
    [UnconditionalSuppressMessage("Trimming", "IL2026",
        Justification = "The test intentionally inspects assembly dependency metadata.")]
    public static void Run()
    {
        YoloVideoFrameInfo info = VideoOwnershipTests.Frame(stride: 8);
        const int pixelLength = 14;
        var owner = new CountingMemoryOwner(pixelLength);
        for (int index = 0; index < owner.Memory.Length; index++)
            owner.Memory.Span[index] = (byte)(index + 1);
        YoloVideoFrame frame = YoloVideoFrame.CreateOwned(info, owner, pixelLength);

        ImageView view = frame.GetImageView();
        Check(view.Format == ImagePixelFormat.Rgb24,
            "Borrowed view uses RGB24.");
        Check(view.Width == info.Geometry.DecodedWidth,
            "Borrowed width matches decoded geometry.");
        Check(view.Height == info.Geometry.DecodedHeight,
            "Borrowed height matches decoded geometry.");
        Check(view.StrideBytes == info.Geometry.StrideBytes,
            "Borrowed stride matches source geometry.");
        Check(view.Pixels.SequenceEqual(frame.Pixels.Span),
            "Borrowed pixels preserve exact bytes.");

        ref byte frameByte = ref MemoryMarshal.GetReference(frame.Pixels.Span);
        ref byte viewByte = ref MemoryMarshal.GetReference(view.Pixels);
        Check(Unsafe.AreSame(ref frameByte, ref viewByte),
            "Borrowed view aliases the owned frame buffer.");

        string[] videoReferences = typeof(YoloVideoSession).Assembly.GetReferencedAssemblies()
            .Select(reference => reference.Name)
            .OfType<string>()
            .ToArray();
        Check(videoReferences.Contains("Maomi.LLM.Image", StringComparer.Ordinal),
            "YoloVideoSession references the managed image core.");
        Check(!videoReferences.Any(reference =>
                reference.Contains("Skia", StringComparison.OrdinalIgnoreCase)),
            "YoloVideoSession has no Skia dependency.");
        AssertNoForbiddenImageReferences(typeof(YoloVideoSession));

        frame.Dispose();
        Expect<ObjectDisposedException>(() => frame.GetImageView());
        Check(owner.Disposals == 1,
            "Disposing the frame releases the borrowed owner once.");
        Console.WriteLine("PASS YOLO video ImageView borrowing.");
    }

    [UnconditionalSuppressMessage("Trimming", "IL2026",
        Justification = "The boundary test intentionally resolves IL metadata tokens.")]
    private static void AssertNoForbiddenImageReferences(Type sessionType)
    {
        int inspectedMethods = 0;
        foreach (MethodBase method in GetAuditedMethods(sessionType))
        {
            byte[]? il = method.GetMethodBody()?.GetILAsByteArray();
            if (il is null || il.Length == 0)
                continue;

            inspectedMethods++;
            InspectMethodTokens(method, il);
        }

        Check(inspectedMethods > 0,
            "YoloVideoSession exposes nontrivial methods for the IL boundary audit.");
    }

    [UnconditionalSuppressMessage("Trimming", "IL2070",
        Justification = "The boundary test intentionally reflects the runtime session type.")]
    [UnconditionalSuppressMessage("Trimming", "IL2075",
        Justification = "The boundary test intentionally reflects compiler state machines.")]
    private static IEnumerable<MethodBase> GetAuditedMethods(Type sessionType)
    {
        const BindingFlags flags = BindingFlags.Instance | BindingFlags.Static |
            BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;
        MethodInfo[] sessionMethods = sessionType.GetMethods(flags);
        foreach (MethodInfo method in sessionMethods)
            yield return method;
        foreach (ConstructorInfo constructor in sessionType.GetConstructors(flags))
            yield return constructor;

        var inspectedStateMachines = new HashSet<Type>();
        foreach (MethodInfo method in sessionMethods)
        {
            StateMachineAttribute? attribute =
                method.GetCustomAttribute<StateMachineAttribute>();
            if (attribute is null || !inspectedStateMachines.Add(attribute.StateMachineType))
                continue;

            foreach (MethodInfo stateMethod in
                attribute.StateMachineType.GetMethods(flags))
                yield return stateMethod;
            foreach (ConstructorInfo constructor in
                attribute.StateMachineType.GetConstructors(flags))
                yield return constructor;
        }
    }

    [UnconditionalSuppressMessage("Trimming", "IL2026",
        Justification = "The boundary test intentionally resolves IL metadata tokens.")]
    private static void InspectMethodTokens(MethodBase method, byte[] il)
    {
        int offset = 0;
        while (offset < il.Length)
        {
            int operationOffset = offset;
            OpCode operation = ReadOperation(il, ref offset);
            if (operation.OperandType is OperandType.InlineMethod or
                OperandType.InlineField or OperandType.InlineType or OperandType.InlineTok)
            {
                EnsureOperand(il, offset, sizeof(int), method, operationOffset);
                int token = BinaryPrimitives.ReadInt32LittleEndian(il.AsSpan(offset));
                AssertAllowedReference(method, ResolveMember(method, token));
            }

            offset += OperandSize(operation, il, offset, method, operationOffset);
        }
    }

    [UnconditionalSuppressMessage("Trimming", "IL2026",
        Justification = "The boundary test intentionally resolves IL metadata tokens.")]
    [UnconditionalSuppressMessage("Trimming", "IL2067",
        Justification = "The reflected method supplies the generic token-resolution context.")]
    private static MemberInfo ResolveMember(MethodBase method, int token)
    {
        Type[]? typeArguments = method.DeclaringType?.IsGenericType == true
            ? method.DeclaringType.GetGenericArguments()
            : null;
        Type[]? methodArguments = method.IsGenericMethod
            ? method.GetGenericArguments()
            : null;
        try
        {
            return method.Module.ResolveMember(token, typeArguments, methodArguments) ??
                throw new InvalidOperationException(
                    $"Metadata token 0x{token:x8} in " +
                    $"{method.DeclaringType?.FullName}.{method.Name} resolved to null.");
        }
        catch (Exception error)
        {
            throw new InvalidOperationException(
                $"Could not resolve metadata token 0x{token:x8} in " +
                $"{method.DeclaringType?.FullName}.{method.Name}.",
                error);
        }
    }

    private static void AssertAllowedReference(MethodBase source, MemberInfo reference)
    {
        Type? declaringType = reference is Type type ? type : reference.DeclaringType;
        if (declaringType is null)
            return;

        string typeName = declaringType.Name;
        int genericMarker = typeName.IndexOf('`');
        if (genericMarker >= 0)
            typeName = typeName[..genericMarker];
        bool forbiddenName = typeName is
            "ImageBuffer" or
            "ImageDecoder" or
            "ImageConverter" or
            "ImageProcessor" or
            "ImageResizer" or
            "ImageTensorBuffer";
        string fullName = declaringType.FullName ?? typeName;
        bool containsSkia = fullName.Contains("Skia", StringComparison.OrdinalIgnoreCase);
        Check(!forbiddenName && !containsSkia,
            $"{FormatMethod(source)} references {fullName} across the video image boundary.");
    }

    private static OpCode ReadOperation(byte[] il, ref int offset)
    {
        EnsureOperand(il, offset, 1, null, offset);
        ushort value = il[offset++];
        if (value == 0xfe)
        {
            EnsureOperand(il, offset, 1, null, offset - 1);
            value = (ushort)((value << 8) | il[offset++]);
        }

        if (!OperationCodes.TryGetValue(value, out OpCode operation))
            throw new InvalidOperationException(
                $"Unknown IL opcode 0x{value:x4} at offset {offset - 1}.");
        return operation;
    }

    private static int OperandSize(
        OpCode operation,
        byte[] il,
        int operandOffset,
        MethodBase method,
        int operationOffset)
    {
        int size = operation.OperandType switch
        {
            OperandType.InlineNone => 0,
            OperandType.ShortInlineBrTarget or OperandType.ShortInlineI or
                OperandType.ShortInlineVar => 1,
            OperandType.InlineVar => 2,
            OperandType.InlineBrTarget or OperandType.InlineField or
                OperandType.InlineI or OperandType.InlineMethod or
                OperandType.InlineSig or OperandType.InlineString or
                OperandType.InlineTok or OperandType.InlineType or
                OperandType.ShortInlineR => 4,
            OperandType.InlineI8 or OperandType.InlineR => 8,
            OperandType.InlineSwitch => InlineSwitchSize(il, operandOffset),
            _ => throw new InvalidOperationException(
                $"Unsupported IL operand type {operation.OperandType} at offset " +
                $"{operationOffset} in {FormatMethod(method)}."),
        };
        EnsureOperand(il, operandOffset, size, method, operationOffset);
        return size;
    }

    private static int InlineSwitchSize(byte[] il, int operandOffset)
    {
        if (operandOffset > il.Length - sizeof(int))
            throw new InvalidOperationException("Truncated IL switch operand.");
        int count = BinaryPrimitives.ReadInt32LittleEndian(il.AsSpan(operandOffset));
        if (count < 0 || count > (il.Length - operandOffset - sizeof(int)) / sizeof(int))
            throw new InvalidOperationException("Invalid IL switch operand.");
        return sizeof(int) + checked(count * sizeof(int));
    }

    private static void EnsureOperand(
        byte[] il,
        int offset,
        int size,
        MethodBase? method,
        int operationOffset)
    {
        if (offset >= 0 && size >= 0 && offset <= il.Length - size)
            return;
        string methodName = method is null ? "IL stream" : FormatMethod(method);
        throw new InvalidOperationException(
            $"Truncated IL operand at offset {operationOffset} in {methodName}.");
    }

    private static string FormatMethod(MethodBase method) =>
        $"{method.DeclaringType?.FullName ?? "<unknown>"}.{method.Name}";

    private static readonly IReadOnlyDictionary<ushort, OpCode> OperationCodes =
        typeof(OpCodes)
            .GetFields(BindingFlags.Public | BindingFlags.Static)
            .Where(field => field.FieldType == typeof(OpCode))
            .Select(field => (OpCode)(field.GetValue(null) ??
                throw new InvalidOperationException($"OpCode field {field.Name} is null.")))
            .ToDictionary(operation => unchecked((ushort)operation.Value));

    private static void Expect<TException>(Action action)
        where TException : Exception
    {
        try
        {
            action();
        }
        catch (Exception error)
        {
            if (error is not TException)
                throw new InvalidOperationException(
                    $"Expected {typeof(TException).Name}, got {error.GetType().Name}.",
                    error);
            return;
        }

        throw new InvalidOperationException($"Expected {typeof(TException).Name}.");
    }

    private static void Check(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException("Test assertion failed: " + message);
    }
}
