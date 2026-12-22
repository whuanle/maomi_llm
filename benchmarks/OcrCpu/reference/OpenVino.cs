using System.Runtime.InteropServices;

// OpenVINO 2026.5.1 C API. The host binds pinned FP32 arrays for one request per worker.
internal static unsafe class OpenVino
{
    private const string Lib = "openvino_c";
    [StructLayout(LayoutKind.Sequential)]
    private readonly record struct Shape(long Rank, nint Dimensions);
    [StructLayout(LayoutKind.Sequential)]
    private readonly record struct PartialShape(long Min, long Max, nint Dimensions);

    [DllImport(Lib)] private static extern int ov_core_create(out nint core);
    [DllImport(Lib)] private static extern int ov_core_read_model(nint core,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string path, nint bin, out nint model);
    [DllImport(Lib)] private static extern int ov_model_reshape_single_input(nint model, PartialShape shape);
    [DllImport(Lib)] private static extern int ov_core_compile_model_props(nint core, nint model,
        string device, nuint count, nint[] properties, out nint compiled);
    [DllImport(Lib)] private static extern int ov_compiled_model_create_infer_request(nint compiled, out nint request);
    [DllImport(Lib)] private static extern int ov_infer_request_set_input_tensor(nint request, nint tensor);
    [DllImport(Lib)] private static extern int ov_infer_request_set_output_tensor(nint request, nint tensor);
    [DllImport(Lib)] private static extern int ov_tensor_create_from_host_ptr(int type, Shape shape, float* ptr, out nint tensor);
    [DllImport(Lib)] private static extern int ov_infer_request_infer(nint request);
    [DllImport(Lib)] private static extern nint ov_get_last_err_msg();
    [DllImport(Lib)] private static extern void ov_core_free(nint core);
    [DllImport(Lib)] private static extern void ov_model_free(nint model);
    [DllImport(Lib)] private static extern void ov_compiled_model_free(nint compiled);
    [DllImport(Lib)] private static extern void ov_infer_request_free(nint request);
    [DllImport(Lib)] private static extern void ov_tensor_free(nint tensor);

    private static void Check(int status)
    {
        if (status != 0)
            throw new InvalidOperationException($"OpenVINO {status}: {Marshal.PtrToStringUTF8(ov_get_last_err_msg())}");
    }

    internal sealed class Model : IDisposable
    {
        internal nint Compiled;

        internal Model(string path, long[] input, int workers, int threads)
        {
            nint core = 0, graph = 0;
            string[] config =
            [
                "INFERENCE_PRECISION_HINT", "f32", "INFERENCE_NUM_THREADS", (workers * threads).ToString(),
                "NUM_STREAMS", workers.ToString(), "ENABLE_CPU_PINNING", "NO",
                "PERFORMANCE_HINT", workers == 1 ? "LATENCY" : "THROUGHPUT"
            ];
            var props = Array.ConvertAll(config, Marshal.StringToCoTaskMemUTF8);
            try
            {
                Check(ov_core_create(out core));
                Check(ov_core_read_model(core, path, 0, out graph));
                // ov_dimension_t is an inclusive pair of int64_t bounds. Static dimensions have equal bounds.
                long* dims = stackalloc long[2 * input.Length];
                for (int i = 0; i < input.Length; i++) dims[2*i] = dims[2*i+1] = input[i];
                Check(ov_model_reshape_single_input(graph, new(input.Length, input.Length, (nint)dims)));
                Check(ov_core_compile_model_props(core, graph, "CPU", (nuint)props.Length / 2, props, out Compiled));
            }
            finally
            {
                if (graph != 0) ov_model_free(graph);
                if (core != 0) ov_core_free(core);
                foreach (var p in props) Marshal.FreeCoTaskMem(p);
            }
        }

        public void Dispose() => ov_compiled_model_free(Compiled);
    }

    internal sealed class Infer : Request
    {
        private nint _request;

        internal Infer(Model model, long[] input, long[] output) : base(input, output)
        {
            Check(ov_compiled_model_create_infer_request(model.Compiled, out _request));
            try
            {
                Bind(input, Input, true);
                Bind(output, Output, false);
            }
            catch { Dispose(); throw; }
        }

        private void Bind(long[] dimensions, float[] array, bool input)
        {
            const int F32 = 4;
            fixed (long* dims = dimensions)
            fixed (float* data = array)
            {
                Check(ov_tensor_create_from_host_ptr(F32, new(dimensions.Length, (nint)dims), data, out nint tensor));
                try
                {
                    Check(input ? ov_infer_request_set_input_tensor(_request, tensor)
                                : ov_infer_request_set_output_tensor(_request, tensor));
                }
                finally { ov_tensor_free(tensor); }
            }
        }

        protected override void InferOnce() => Check(ov_infer_request_infer(_request));

        public override void Dispose()
        {
            ov_infer_request_free(_request);
            GC.KeepAlive(this);
        }
    }
}

