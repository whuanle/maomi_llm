using System.Runtime.InteropServices;

internal sealed unsafe class TorchRequest : Request
{
    // Networks owns one model per graph. The reference host disposes requests
    // and models in reverse order only after Parallel.For has joined.
    internal sealed class Model : IDisposable
    {
        private nint _handle;
        internal nint Handle => _handle != 0 ? _handle : throw new ObjectDisposedException(nameof(Model));

        internal Model(string path, int threads) =>
            Check(ocr_load(Path.GetFullPath(path), threads, out _handle));

        public void Dispose()
        {
            var handle = Interlocked.Exchange(ref _handle, 0);
            if (handle != 0) ocr_release(handle);
        }
    }

    private readonly Model _model;
    private readonly long[] _inputShape, _outputShape;

    internal TorchRequest(Model model, long[] input, long[] output) : base(input, output)
    {
        _model = model;
        _inputShape = input;
        _outputShape = output;
    }

    protected override void InferOnce()
    {
        fixed (float* input = Input, output = Output)
        fixed (long* x = _inputShape, y = _outputShape)
            Check(ocr_forward(_model.Handle, input, x, _inputShape.Length, output, y,
                              _outputShape.Length, Output.Length));
    }

    public override void Dispose() { }

    private static void Check(nint error)
    {
        if (error != 0) throw new InvalidOperationException(Marshal.PtrToStringUTF8(error));
    }

    private const string Library = "ocr_torch.dll";
    private const DllImportSearchPath Search = DllImportSearchPath.AssemblyDirectory |
        DllImportSearchPath.UseDllDirectoryForDependencies | DllImportSearchPath.System32;

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    [DefaultDllImportSearchPaths(Search)]
    private static extern nint ocr_load([MarshalAs(UnmanagedType.LPUTF8Str)] string path, int threads,
                                        out nint model);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    [DefaultDllImportSearchPaths(Search)]
    private static extern nint ocr_forward(nint model, float* input, long* inputShape, int inputRank,
                                          float* output, long* outputShape, int outputRank, int outputCount);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    [DefaultDllImportSearchPaths(Search)]
    private static extern void ocr_release(nint model);
}
