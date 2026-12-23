"""Compare fair sharing across live requests and tile granularities."""
from trials import *

def policy(root,grain):
    f=root/onnx/'ImageOperations.cs'
    change(f,'    // A worker borrows', '''    // Only adapters that opt in count running images. A waiting or idle
    // session owns no share. This hint never replaces scheduler admission.
    internal Func<int, int, int>? ImageWorkerLimit { get; set; }
    private int _activeImages;

    internal void RunImage(CpuKernelDispatch cpu, float[] arena, CancellationToken ct, int? stop, ImageWork? work)
    {
        if (ImageWorkerLimit == null)
        {
            Execute(cpu, arena, ct, stop, work);
            return;
        }

        Interlocked.Increment(ref _activeImages);
        try { Execute(cpu, arena, ct, stop, work); }
        finally { Interlocked.Decrement(ref _activeImages); }
    }

    // A worker borrows''')
    change(f,'internal sealed class ImageWork(CpuScheduler scheduler) : Models.SpareCpuWork(scheduler, 4)\n    {',
           '''internal sealed class ImageWork(CpuScheduler scheduler) : Models.SpareCpuWork(scheduler, 4)
    {
        private readonly int _capacity = scheduler.MaxConcurrency;''')
    change(f,'            int workers = AvailableWorkers;', '''            var policy = plan.ImageWorkerLimit;
            int limit = policy?.Invoke(_capacity, Volatile.Read(ref plan._activeImages)) ?? 4;
            if (limit < 2) return false;
            int workers = Math.Min(limit, AvailableWorkers);''')
    if grain!=5:
        change(f,'                _step = Math.Max(1, count / (workers * 5));',
            f'''                int chunks = policy != null && workers == 2 ? {grain} : 5;
                _step = Math.Max(1, count / (workers * chunks));''')
    f=root/onnx/'OnnxModel.cs'
    change(f,'session._plan!.Execute(session._loader.Kernels, session._scratch, ct, last, workers);',
        'session._plan!.RunImage(session._loader.Kernels, session._scratch, ct, last, workers);')
    change(f,'session._plan!.Execute(session._loader.Kernels, session._scratch, ct, work: workers);',
        'session._plan!.RunImage(session._loader.Kernels, session._scratch, ct, null, workers);')
    f=root/tiny/'TinyDetectorFp32.cs'
    change(f,'        ReadOnlySpan<float> Weight', '''        // Limit competition between images without pinning threads. Recheck
        // at every layer so a single remaining image can reclaim all four lanes.
        plan.ImageWorkerLimit = static (capacity, active) => Math.Clamp(capacity / active, 1, 4);
        ReadOnlySpan<float> Weight''')

if __name__=='__main__':
    for k in sys.argv[1:]:
        if k=='test':
            matrix('share',[(k,w,4) for w in (2,1,4) for k in ['base','even','large']],['rctw'],2)
        else:
            root=restore(k)
            policy(root,2 if k=='large' else 5)
            build(k,root)
