using System.Globalization;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.JevEmbed.Benchmarks;

internal sealed record Options(string ModelRoot, string Json, CpuKernelMode Mode, string Profile,
    int Sessions, int Threads, int Warmup, int Iterations, bool ValidateOnly)
{
    internal static Options Parse(string[] args)
    {
        string[] allowed = ["--model-root", "--json", "--mode", "--profile", "--sessions", "--threads", "--warmup", "--iterations", "--validate-only"];
        Dictionary<string, string> values = new(StringComparer.Ordinal);
        for (int i = 0; i < args.Length; i += 2)
        {
            string key = args[i];
            if (!allowed.Contains(key)) throw new ArgumentException($"Unknown option {key}");
            if (i + 1 >= args.Length || args[i + 1].StartsWith("--", StringComparison.Ordinal) || string.IsNullOrWhiteSpace(args[i + 1]))
                throw new ArgumentException($"Missing value for {key}");
            if (!values.TryAdd(key, args[i + 1])) throw new ArgumentException($"Duplicate option {key}");
        }
        string Required(string key) => values.TryGetValue(key, out string? value) ? value : throw new ArgumentException($"Missing {key}");
        int Number(string key, int fallback, int max)
        {
            if (!values.TryGetValue(key, out string? value)) return fallback;
            if (!int.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out int n) || n < 1 || n > max)
                throw new ArgumentException($"Invalid {key}: expected 1..{max}");
            return n;
        }
        CpuKernelMode mode = values.GetValueOrDefault("--mode", "auto") switch
        {
            "auto" => CpuKernelMode.Auto, "scalar" => CpuKernelMode.Scalar, "avx2" => CpuKernelMode.Avx2,
            _ => throw new ArgumentException("Invalid --mode: expected auto|scalar|avx2")
        };
        string profile = values.GetValueOrDefault("--profile", "both");
        if (profile is not ("both" or "qwen2" or "qwen3")) throw new ArgumentException("Invalid --profile: expected both|qwen2|qwen3");
        bool validate = values.GetValueOrDefault("--validate-only", "false") switch
        {
            "true" => true, "false" => false, _ => throw new ArgumentException("Invalid --validate-only: expected true|false")
        };
        return new(Path.GetFullPath(Required("--model-root")), Path.GetFullPath(Required("--json")), mode, profile,
            Number("--sessions", 1, 8), Number("--threads", 1, 8), Number("--warmup", 2, 100), Number("--iterations", 5, 10000), validate);
    }
}
