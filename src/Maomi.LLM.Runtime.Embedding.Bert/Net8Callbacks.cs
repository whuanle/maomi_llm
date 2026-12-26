#if NET8_0
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Embedding.Bert;

// .NET 8 cannot pass stack-only state as a generic argument.
internal static class Net8Callbacks
{
    internal delegate void BertBatchProgramOperationStateConstants(BertEmbeddingConstants constants, BertBatchProgram.Operation.State state);
    internal static void WithConstants(this InferenceContext owner,
        BertBatchProgramOperationStateConstants callback, BertBatchProgram.Operation.State state)
    {
        using var hold = owner.HoldConstants(out BertEmbeddingConstants constants);
        callback(constants, state);
    }

    internal delegate void BertBatchProgramOperationStateWorkspace(Span<byte> bytes, BertBatchProgram.Operation.State state);
    internal static void WithWorkspace(this InferenceContext context, int offset, int count,
        BertBatchProgramOperationStateWorkspace callback, BertBatchProgram.Operation.State state)
    {
        callback(context.BorrowWorkspace(offset, count), state);
    }

    internal delegate void BertEmbeddingProgramRunStateConstants(BertEmbeddingConstants constants, BertEmbeddingProgram.RunState state);
    internal static void WithConstants(this InferenceContext owner,
        BertEmbeddingProgramRunStateConstants callback, BertEmbeddingProgram.RunState state)
    {
        using var hold = owner.HoldConstants(out BertEmbeddingConstants constants);
        callback(constants, state);
    }

    internal delegate void BertModelTensorStateTensor(ReadOnlySpan<byte> bytes, BertModel.TensorState state);
    internal static void WithTensorBytes(this InferenceContext owner, int slot, long offset, int count,
        BertModelTensorStateTensor callback, BertModel.TensorState state)
    {
        using var read = owner.BorrowTensor(slot, offset, count);
        callback(read.Bytes, state);
    }

    internal delegate void BertEmbeddingProgramConstantStateWorkspace(Span<byte> bytes, BertEmbeddingProgram.ConstantState state);
    internal static void WithWorkspace(this InferenceContext context, int offset, int count,
        BertEmbeddingProgramConstantStateWorkspace callback, BertEmbeddingProgram.ConstantState state)
    {
        callback(context.BorrowWorkspace(offset, count), state);
    }
}
#endif
