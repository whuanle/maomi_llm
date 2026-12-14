using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.CoreSoak;

internal sealed class SoakSession : ModelSession
{
    private readonly ModelLease<SoakProfile, SoakConstants> _lease;
    private readonly WorkspaceArena _workspace;
    private readonly CpuKernelDispatch _kernels;
    internal SoakSession(ModelLease<SoakProfile, SoakConstants> lease, CpuKernelDispatch kernels) : base(lease)
    {
        _lease = lease; _kernels = kernels;
        _workspace = lease.CreateWorkspace(1024);
    }
    internal void Run()
    {
        EnterOperation();
        try
        {
            _lease.WithConstants(static (constants, self) =>
                self._lease.WithTensorBytes(0, 0, 16, static (bytes, state) =>
                {
                    // The mapped bytes are consumed synchronously and never retained.
                    int checksum = 0; foreach (byte value in bytes) checksum += value;
                    state.Session.WithWorkspaceBytes(state.Session._workspace, 0, 64, static (workspace, math) =>
                    {
                        Span<float> scratch = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(workspace);
                        float[] left = [1, -2, 3, -4], right = [0.5f, 2, -1, 0.25f];
                        double expected = 0; for (int i = 0; i < left.Length; i++) expected += (double)left[i] * right[i];
                        scratch[0] = math.Session._kernels.Dot(left, right);
                        scratch[1] = math.Checksum * math.Scale;
                        SoakProtocol.Require(Math.Abs(scratch[0] - expected) <= 0.00001, "Scalar-reference dot mismatch.");
                        SoakProtocol.Require(scratch[1] == math.Checksum * 0.5f, "Constants/tensor/workspace mismatch.");
                    }, (state.Session, Checksum: checksum, state.Scale));
                }, (Session: self, Scale: constants.Scale)), this);
        }
        finally { ExitOperation(); }
    }
}
