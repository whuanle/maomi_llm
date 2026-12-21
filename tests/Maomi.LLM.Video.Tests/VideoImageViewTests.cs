using System.Buffers.Binary;
using System.Diagnostics.CodeAnalysis;
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Maomi.LLM.Image;
using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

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

        Assembly videoAssembly = typeof(YoloVideoSession).Assembly;
        string[] videoReferences = videoAssembly.GetReferencedAssemblies()
            .Select(reference => reference.Name)
            .OfType<string>()
            .ToArray();
        Check(videoReferences.Contains("Maomi.LLM.Image", StringComparer.Ordinal),
            "YoloVideoSession references the managed image core.");
        Check(!videoReferences.Any(reference =>
                reference.Contains("Skia", StringComparison.OrdinalIgnoreCase)),
            "YoloVideoSession has no Skia dependency.");
        AssertNoForbiddenImageReferences(videoAssembly);
        AssertDirectZeroCopyBridge();

        frame.Dispose();
        Expect<ObjectDisposedException>(() => frame.GetImageView());
        Check(owner.Disposals == 1,
            "Disposing the frame releases the borrowed owner once.");
        Console.WriteLine("PASS YOLO video ImageView borrowing.");
    }

    [UnconditionalSuppressMessage("Trimming", "IL2026",
        Justification = "The boundary test intentionally resolves IL metadata tokens.")]
    [UnconditionalSuppressMessage("Trimming", "IL2070",
        Justification = "The boundary test intentionally reflects every declared member.")]
    [UnconditionalSuppressMessage("Trimming", "IL2075",
        Justification = "The boundary test intentionally reflects enumerated assembly types.")]
    private static void AssertNoForbiddenImageReferences(Assembly videoAssembly)
    {
        const BindingFlags flags = BindingFlags.Instance | BindingFlags.Static |
            BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;
        int inspectedMembers = 0;
        int inspectedMethods = 0;
        foreach (Type type in videoAssembly.GetTypes())
        {
            AssertAllowedType(FormatMember(type), type, new HashSet<Type>());
            if (type.BaseType is Type baseType)
                AssertAllowedType(FormatMember(type), baseType, new HashSet<Type>());
            foreach (Type interfaceType in type.GetInterfaces())
                AssertAllowedType(FormatMember(type), interfaceType, new HashSet<Type>());

            foreach (MemberInfo member in type.GetMembers(flags))
            {
                inspectedMembers++;
                AssertAllowedMemberSignature(FormatMember(member), member);
                if (member is not MethodBase method)
                    continue;

                MethodBody? body = method.GetMethodBody();
                if (body is null)
                    continue;
                AssertAllowedMethodBodyTypes(method, body);
                byte[]? il = body.GetILAsByteArray();
                if (il is null || il.Length == 0)
                    continue;

                inspectedMethods++;
                InspectMethodTokens(method, il);
            }
        }

        Check(inspectedMembers > 0,
            "The video assembly exposes declared members for the boundary audit.");
        Check(inspectedMethods > 0,
            "The video assembly exposes nontrivial methods for the IL boundary audit.");
    }

    private static void AssertAllowedMethodBodyTypes(MethodBase method, MethodBody body)
    {
        foreach (LocalVariableInfo local in body.LocalVariables)
        {
            AssertAllowedType(
                FormatMethod(method),
                local.LocalType,
                new HashSet<Type>());
        }

        foreach (ExceptionHandlingClause clause in body.ExceptionHandlingClauses)
        {
            if (clause.Flags == ExceptionHandlingClauseOptions.Clause &&
                clause.CatchType is Type catchType)
                AssertAllowedType(FormatMethod(method), catchType, new HashSet<Type>());
        }
    }

    [UnconditionalSuppressMessage("Trimming", "IL2026",
        Justification = "The boundary test intentionally resolves IL metadata tokens.")]
    private static void InspectMethodTokens(MethodBase method, byte[] il)
    {
        foreach (IlInstruction instruction in ReadInstructions(method, il))
        {
            Check(instruction.Operation != OpCodes.Calli,
                $"The video assembly uses an opaque calli signature in {FormatMethod(method)}.");
            if (instruction.Operation.OperandType is OperandType.InlineMethod or
                OperandType.InlineField or OperandType.InlineType or OperandType.InlineTok)
            {
                AssertAllowedReference(
                    method,
                    ResolveMember(method, instruction.MetadataToken!.Value));
            }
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
        AssertAllowedMemberSignature(FormatMethod(source), reference);
    }

    private static void AssertAllowedMemberSignature(string context, MemberInfo member)
    {
        var inspectedTypes = new HashSet<Type>();
        if (member.DeclaringType is Type declaringType)
            AssertAllowedType(context, declaringType, inspectedTypes);

        switch (member)
        {
            case Type type:
                AssertAllowedType(context, type, inspectedTypes);
                break;
            case FieldInfo field:
                AssertAllowedType(context, field.FieldType, inspectedTypes);
                AssertAllowedTypes(
                    context,
                    field.GetRequiredCustomModifiers(),
                    inspectedTypes);
                AssertAllowedTypes(
                    context,
                    field.GetOptionalCustomModifiers(),
                    inspectedTypes);
                break;
            case PropertyInfo property:
                AssertAllowedType(context, property.PropertyType, inspectedTypes);
                AssertAllowedParameters(context, property.GetIndexParameters(), inspectedTypes);
                AssertAllowedTypes(
                    context,
                    property.GetRequiredCustomModifiers(),
                    inspectedTypes);
                AssertAllowedTypes(
                    context,
                    property.GetOptionalCustomModifiers(),
                    inspectedTypes);
                break;
            case EventInfo eventInfo when eventInfo.EventHandlerType is Type eventType:
                AssertAllowedType(context, eventType, inspectedTypes);
                break;
            case MethodInfo method:
                AssertAllowedType(context, method.ReturnType, inspectedTypes);
                AssertAllowedTypes(
                    context,
                    method.ReturnParameter.GetRequiredCustomModifiers(),
                    inspectedTypes);
                AssertAllowedTypes(
                    context,
                    method.ReturnParameter.GetOptionalCustomModifiers(),
                    inspectedTypes);
                AssertAllowedParameters(context, method.GetParameters(), inspectedTypes);
                if (method.IsGenericMethod)
                {
                    AssertAllowedTypes(context, method.GetGenericArguments(), inspectedTypes);
                    if (!method.IsGenericMethodDefinition)
                    {
                        AssertAllowedTypes(
                            context,
                            method.GetGenericMethodDefinition().GetGenericArguments(),
                            inspectedTypes);
                    }
                }
                break;
            case ConstructorInfo constructor:
                AssertAllowedParameters(context, constructor.GetParameters(), inspectedTypes);
                break;
        }
    }

    private static void AssertAllowedParameters(
        string context,
        IEnumerable<ParameterInfo> parameters,
        HashSet<Type> inspectedTypes)
    {
        foreach (ParameterInfo parameter in parameters)
        {
            AssertAllowedType(context, parameter.ParameterType, inspectedTypes);
            AssertAllowedTypes(
                context,
                parameter.GetRequiredCustomModifiers(),
                inspectedTypes);
            AssertAllowedTypes(
                context,
                parameter.GetOptionalCustomModifiers(),
                inspectedTypes);
        }
    }

    private static void AssertAllowedTypes(
        string context,
        IEnumerable<Type> types,
        HashSet<Type> inspectedTypes)
    {
        foreach (Type type in types)
            AssertAllowedType(context, type, inspectedTypes);
    }

    [UnconditionalSuppressMessage("Trimming", "IL2070",
        Justification = "The boundary test intentionally inspects every interface in a signature type.")]
    private static void AssertAllowedType(
        string context,
        Type type,
        HashSet<Type> inspectedTypes)
    {
        if (!inspectedTypes.Add(type))
            return;

        string typeName = type.Name;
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
        string fullName = type.FullName ?? typeName;
        bool containsSkia = fullName.Contains("Skia", StringComparison.OrdinalIgnoreCase) ||
            (type.Assembly.GetName().Name?.Contains(
                "Skia",
                StringComparison.OrdinalIgnoreCase) ?? false);
        Check(!forbiddenName && !containsSkia,
            $"{context} references {fullName} across the video image boundary.");

        if (type.HasElementType && type.GetElementType() is Type elementType)
            AssertAllowedType(context, elementType, inspectedTypes);
        if (type.DeclaringType is Type declaringType)
            AssertAllowedType(context, declaringType, inspectedTypes);
        if (type.BaseType is Type baseType)
            AssertAllowedType(context, baseType, inspectedTypes);
        foreach (Type interfaceType in type.GetInterfaces())
            AssertAllowedType(context, interfaceType, inspectedTypes);
        if (type.IsGenericParameter)
            AssertAllowedTypes(
                context,
                type.GetGenericParameterConstraints(),
                inspectedTypes);
        if (type.IsGenericType)
        {
            AssertAllowedType(context, type.GetGenericTypeDefinition(), inspectedTypes);
            AssertAllowedTypes(context, type.GetGenericArguments(), inspectedTypes);
        }
        if (type.IsFunctionPointer)
        {
            AssertAllowedType(context, type.GetFunctionPointerReturnType(), inspectedTypes);
            AssertAllowedTypes(
                context,
                type.GetFunctionPointerParameterTypes(),
                inspectedTypes);
        }
    }

    [UnconditionalSuppressMessage("Trimming", "IL2026",
        Justification = "The hot-path guard intentionally inspects ProcessOne IL.")]
    [UnconditionalSuppressMessage("Trimming", "IL2070",
        Justification = "The hot-path guard intentionally resolves private ProcessOne metadata.")]
    private static void AssertDirectZeroCopyBridge()
    {
        const BindingFlags flags = BindingFlags.Instance | BindingFlags.Static |
            BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;
        MethodInfo processOne = typeof(YoloVideoSession)
            .GetMethods(flags)
            .Single(method => method.Name == "ProcessOne");
        MethodInfo getImageViewMethod = typeof(YoloVideoFrame).GetMethod(
            nameof(YoloVideoFrame.GetImageView),
            BindingFlags.Instance | BindingFlags.Public,
            binder: null,
            types: Type.EmptyTypes,
            modifiers: null) ??
            throw new InvalidOperationException("Could not resolve GetImageView.");
        ConstructorInfo yoloImageConstructor = typeof(YoloImage).GetConstructor(
            BindingFlags.Instance | BindingFlags.Public,
            binder: null,
            types:
            [
                typeof(ReadOnlySpan<byte>),
                typeof(int),
                typeof(int),
                typeof(int),
            ],
            modifiers: null) ??
            throw new InvalidOperationException("Could not resolve the YoloImage constructor.");
        MethodInfo detectMethod = typeof(YoloSession).GetMethod(
            nameof(YoloSession.Detect),
            BindingFlags.Instance | BindingFlags.Public,
            binder: null,
            types:
            [
                typeof(YoloImage).MakeByRefType(),
                typeof(YoloOptions),
                typeof(CancellationToken),
            ],
            modifiers: null) ??
            throw new InvalidOperationException("Could not resolve YoloSession.Detect.");
        var trace = new List<IlTraceEntry>();
        TraceMethodCalls(
            processOne,
            typeof(YoloVideoSession).Assembly,
            trace,
            new HashSet<int> { processOne.MetadataToken });

        int getImageView = SingleTraceCall(
            trace,
            target => IsSameMember(target, getImageViewMethod),
            nameof(YoloVideoFrame.GetImageView));
        int yoloImage = SingleTraceCall(
            trace,
            target => IsSameMember(target, yoloImageConstructor),
            nameof(YoloImage));
        int detect = SingleTraceCall(
            trace,
            target => IsSameMember(target, detectMethod),
            nameof(YoloSession.Detect));

        Check(getImageView < yoloImage && yoloImage < detect,
            "ProcessOne calls GetImageView, constructs YoloImage, then calls Detect.");

        for (int index = 0; index < detect; index++)
        {
            IlTraceEntry entry = trace[index];
            Check(entry.Operation != OpCodes.Cpblk &&
                entry.Operation != OpCodes.Cpobj &&
                entry.Operation != OpCodes.Calli,
                $"The ProcessOne hot path contains {entry.Operation.Name} at " +
                $"{FormatTraceEntry(entry)}.");
            if (entry.Target is MethodBase method)
            {
                Check(!IsMemoryCopyMethod(method),
                    $"The ProcessOne hot path copies memory through " +
                    $"{FormatMember(method)} at {FormatTraceEntry(entry)}.");
            }
        }
    }

    [UnconditionalSuppressMessage("Trimming", "IL2026",
        Justification = "The hot-path guard intentionally inspects traced method IL.")]
    private static void TraceMethodCalls(
        MethodBase method,
        Assembly tracedAssembly,
        List<IlTraceEntry> trace,
        HashSet<int> activeMethods)
    {
        byte[]? il = method.GetMethodBody()?.GetILAsByteArray();
        if (il is null || il.Length == 0)
            return;

        foreach (IlInstruction instruction in ReadInstructions(method, il))
        {
            if (instruction.Operation == OpCodes.Cpblk ||
                instruction.Operation == OpCodes.Cpobj ||
                instruction.Operation == OpCodes.Calli)
            {
                trace.Add(new IlTraceEntry(
                    method,
                    instruction.Offset,
                    instruction.Operation,
                    null));
                continue;
            }

            if (!IsMethodCall(instruction.Operation))
                continue;
            MemberInfo target = ResolveMember(
                method,
                instruction.MetadataToken!.Value);
            trace.Add(new IlTraceEntry(
                method,
                instruction.Offset,
                instruction.Operation,
                target));

            if (target is not MethodBase targetMethod ||
                targetMethod.Module.Assembly != tracedAssembly)
            {
                continue;
            }
            Check(activeMethods.Add(targetMethod.MetadataToken),
                $"The ProcessOne trace is recursive through {FormatMethod(targetMethod)}.");

            try
            {
                TraceMethodCalls(targetMethod, tracedAssembly, trace, activeMethods);
            }
            finally
            {
                activeMethods.Remove(targetMethod.MetadataToken);
            }
        }
    }

    private static int SingleTraceCall(
        IReadOnlyList<IlTraceEntry> trace,
        Func<MemberInfo, bool> predicate,
        string label)
    {
        int match = -1;
        int count = 0;
        for (int index = 0; index < trace.Count; index++)
        {
            if (trace[index].Target is not MemberInfo target || !predicate(target))
                continue;
            count++;
            match = index;
        }

        Check(count == 1,
            $"ProcessOne contains exactly one {label} call in its flattened IL trace; found {count}.");
        return match;
    }

    private static bool IsMethodCall(OpCode operation) =>
        operation == OpCodes.Call ||
        operation == OpCodes.Callvirt ||
        operation == OpCodes.Newobj ||
        operation == OpCodes.Jmp;

    private static bool IsMemoryCopyMethod(MethodBase method)
    {
        string methodName = method.Name;
        if (methodName.EndsWith("ToArray", StringComparison.OrdinalIgnoreCase) ||
            methodName.EndsWith("ToList", StringComparison.OrdinalIgnoreCase) ||
            methodName.Contains("Copy", StringComparison.OrdinalIgnoreCase) ||
            methodName == "Clone")
            return true;
        return methodName.Contains("memmove", StringComparison.OrdinalIgnoreCase) ||
            methodName.Contains("memcpy", StringComparison.OrdinalIgnoreCase);
    }

    private static bool IsSameMember(MemberInfo actual, MemberInfo expected) =>
        actual.Module == expected.Module && actual.MetadataToken == expected.MetadataToken;

    private static string FormatTraceEntry(IlTraceEntry entry) =>
        $"{FormatMethod(entry.Source)}+0x{entry.Offset:x4}";

    private static IEnumerable<IlInstruction> ReadInstructions(MethodBase method, byte[] il)
    {
        int offset = 0;
        while (offset < il.Length)
        {
            int operationOffset = offset;
            OpCode operation = ReadOperation(il, ref offset);
            int? metadataToken = null;
            if (operation.OperandType is OperandType.InlineMethod or
                OperandType.InlineField or OperandType.InlineType or OperandType.InlineTok)
            {
                EnsureOperand(il, offset, sizeof(int), method, operationOffset);
                metadataToken = BinaryPrimitives.ReadInt32LittleEndian(il.AsSpan(offset));
            }

            offset += OperandSize(operation, il, offset, method, operationOffset);
            yield return new IlInstruction(operationOffset, operation, metadataToken);
        }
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

    private static string FormatMember(MemberInfo member) => member switch
    {
        MethodBase method => FormatMethod(method),
        Type type => type.FullName ?? type.Name,
        _ => $"{member.DeclaringType?.FullName ?? "<unknown>"}.{member.Name}",
    };

    private readonly record struct IlInstruction(
        int Offset,
        OpCode Operation,
        int? MetadataToken);

    private readonly record struct IlTraceEntry(
        MethodBase Source,
        int Offset,
        OpCode Operation,
        MemberInfo? Target);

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
