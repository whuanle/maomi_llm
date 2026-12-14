#if NET8_0
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Embedding.MiniLM;

// .NET 8 cannot pass stack-only state as a generic argument.
internal static class Net8Callbacks
{
    internal delegate void MiniLmBatchProgramOperationStateConstants(BertConstants constants, MiniLmBatchProgram.Operation.State state);
    internal static void WithConstants(this InferenceContext owner,
        MiniLmBatchProgramOperationStateConstants callback, MiniLmBatchProgram.Operation.State state)
    {
        using var hold = owner.HoldConstants(out BertConstants constants);
        callback(constants, state);
    }

    internal delegate void MiniLmEmbeddingProgramRunStateConstants(BertConstants constants, MiniLmEmbeddingProgram.RunState state);
    internal static void WithConstants(this InferenceContext owner,
        MiniLmEmbeddingProgramRunStateConstants callback, MiniLmEmbeddingProgram.RunState state)
    {
        using var hold = owner.HoldConstants(out BertConstants constants);
        callback(constants, state);
    }

    internal delegate void BertModelTensorStateTensor(ReadOnlySpan<byte> bytes, BertModel.TensorState state);
    internal static void WithTensorBytes(this InferenceContext owner, int slot, long offset, int count,
        BertModelTensorStateTensor callback, BertModel.TensorState state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void MiniLmBatchProgramOperationStateWorkspace(Span<byte> bytes, MiniLmBatchProgram.Operation.State state);
    internal static void WithWorkspace(this InferenceContext context, int offset, int count,
        MiniLmBatchProgramOperationStateWorkspace callback, MiniLmBatchProgram.Operation.State state)
    {
        callback(context.BorrowWorkspace(offset, count), state);
    }

    internal delegate void MiniLmEmbeddingProgramConstantStateWorkspace(Span<byte> bytes, MiniLmEmbeddingProgram.ConstantState state);
    internal static void WithWorkspace(this InferenceContext context, int offset, int count,
        MiniLmEmbeddingProgramConstantStateWorkspace callback, MiniLmEmbeddingProgram.ConstantState state)
    {
        callback(context.BorrowWorkspace(offset, count), state);
    }
}
#endif
