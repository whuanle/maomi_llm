using System.Buffers.Binary;
using Maomi.LLM.Runtime.Inference;

namespace Inference.PublicConsumer;

internal sealed record ProbeInput(int Seed, int Steps, ManualResetEventSlim? Entered = null, ManualResetEventSlim? Release = null);
internal sealed record ProbeOutput(int FirstToken, int ComputedTokens, float WeightSum, InferenceTaskId TaskId);

internal sealed class ProbeProgram : InferenceProgram<ProbeInput, ProbeOutput>
{
    public override int WorkspaceBytes => 64;
    public override long OperationStateBytes => 512;
    public override long GetInputBytes(ProbeInput input) => 128;
    public override InferenceOperation<ProbeOutput> CreateOperation(ProbeInput input) => new Operation(input);

    private sealed class Operation(ProbeInput input) : InferenceOperation<ProbeOutput>
    {
        private int _step;
        private float _sum;
        public override InferenceStep<ProbeOutput> ExecuteStep(InferenceContext context, CancellationToken cancellationToken)
        {
            if (_step == 1 && input.Entered is not null)
            {
                input.Entered.Set();
                // Deliberately uninterruptible test checkpoint: cancel must not free this step's storage.
                if (!input.Release!.Wait(TimeSpan.FromSeconds(15))) throw new TimeoutException("Public consumer checkpoint.");
            }
            cancellationToken.ThrowIfCancellationRequested();
            context.WithConstants<ProbeConstants, Operation>(static (constants, operation) => operation._sum = constants.Sum, this);
            context.WithTensorBytes(0, 0, 4, static (bytes, operation) =>
            {
                if (BinaryPrimitives.ReadSingleLittleEndian(bytes) != 1) throw new InvalidDataException("Weight view changed.");
            }, this);
            int token = input.Seed + _step, position = context.Cache.ValidTokenCount;
            Span<byte> bytes = stackalloc byte[8];
            BinaryPrimitives.WriteSingleLittleEndian(bytes, token);
            BinaryPrimitives.WriteSingleLittleEndian(bytes[4..], token + .5f);
            for (int layer = 0; layer < 2; layer++)
            {
                context.Cache.WriteKeys(layer, position, bytes);
                context.Cache.WriteValues(layer, position, bytes);
            }
            Span<int> id = stackalloc int[1]; id[0] = token;
            context.Cache.WriteTokenIds(position, id); context.Cache.AdvanceTo(position + 1);
            context.WithWorkspace(0, 4, static (scratch, value) => BinaryPrimitives.WriteInt32LittleEndian(scratch, value), token);
            context.Cache.ReadTokenIds(0, id); context.Cache.ReadKeys(0, 0, bytes);
            if (BinaryPrimitives.ReadSingleLittleEndian(bytes) != id[0]) throw new InvalidDataException("KV and token IDs diverged.");
            _step++;
            return _step < input.Steps ? InferenceStep<ProbeOutput>.Yield($"{token}") :
                InferenceStep<ProbeOutput>.Complete(new(id[0], context.Cache.ValidTokenCount, _sum, context.TaskId), $"{token}");
        }
    }
}
