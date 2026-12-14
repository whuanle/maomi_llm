using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Embedding.Benchmarks;

internal sealed record Options(string ModelRoot, string Manifest, string Json, CpuKernelMode Mode,
    int Sessions, int Threads, int Warmup, int Iterations, bool ValidateOnly)
{
    internal static Options Parse(string[] args)
    {
        Dictionary<string, string> values = new(StringComparer.Ordinal);
        string[] allowed = ["--model-root", "--manifest", "--json", "--mode", "--sessions", "--threads", "--warmup", "--iterations", "--validate-only"];
        for (int i = 0; i < args.Length; i += 2)
        {
            string flag = args[i];
            if (!allowed.Contains(flag)) throw new ArgumentException($"Unknown option {flag}");
            if (i + 1 == args.Length || args[i + 1].StartsWith("--", StringComparison.Ordinal) || string.IsNullOrWhiteSpace(args[i + 1]))
                throw new ArgumentException($"Missing value for {flag}");
            if (!values.TryAdd(flag, args[i + 1])) throw new ArgumentException($"Duplicate option {flag}");
        }
        string Required(string key) => values.TryGetValue(key, out string? value) ? value : throw new ArgumentException($"Missing {key}");
        int Number(string key, int fallback, int min, int max)
        {
            if (!values.TryGetValue(key, out string? text)) return fallback;
            if (!int.TryParse(text, out int value) || value < min || value > max) throw new ArgumentException($"Invalid {key}: expected {min}..{max}");
            return value;
        }
        CpuKernelMode mode = values.GetValueOrDefault("--mode", "auto") switch
        {
            "auto" => CpuKernelMode.Auto, "scalar" => CpuKernelMode.Scalar, "avx2" => CpuKernelMode.Avx2,
            _ => throw new ArgumentException("Invalid --mode")
        };
        bool validateOnly = values.GetValueOrDefault("--validate-only", "false") switch
        {
            "true" => true, "false" => false, _ => throw new ArgumentException("Invalid --validate-only")
        };
        return new(Path.GetFullPath(Required("--model-root")), Path.GetFullPath(Required("--manifest")),
            Path.GetFullPath(Required("--json")), mode, Number("--sessions", 1, 1, 8), Number("--threads", 1, 1, 8),
            Number("--warmup", 2, 1, 100), Number("--iterations", 10, 1, 10000), validateOnly);
    }
}
