namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;

// Length selects a candidate only. The loader verifies SHA-256 on the stream it actually reads.
internal sealed record V6Profile(string Size, string Format, string Digest, string? Config = null, bool Detector = false)
{
    internal static V6Profile? Find(string path) => new FileInfo(path).Length switch
    {
        21159378 => new("small", "onnx", "5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634"),
        21204736 => new("small", "safetensors", "f65a332afe5aa663f0b9d5706f4ae8457b5b4058a842d5c1eb22df505c27d642", "8693fd8485e8543e13d0f6dde3891a3f4af9a47fc4e3a391fbed71f8015c899e"),
        11022496 => new("small", "gguf", "770fa910a574cb7c4b3924c8b2a8ddce9bc9913d562f9e8eab33397cc7961e98"),
        21487968 => new("small", "gguf", "ee5734d387d2159e6487f66ced565a8482f33504a26844c4156159f4a5f3b14b"),
        76554979 => new("medium", "onnx", "9c09abf0957f7968c7586464b7397b84ad2387a0497a351af40e9acc71b673ba"),
        76741720 => new("medium", "safetensors", "5f43c16f2a684b1d2284662178bdb604febd3d6bfdb5ca73828d08d0f7c0c3e9", "aa5f351b4a7df95cc4953f013d53a6d44205f1bb0aee0ec7eb243d1d8fae1c27"),
        38756416 => new("medium", "gguf", "8aeac742d9a7325f3f487f5c05cb69389e4642f333857e4e95b95891a263f2e7"),
        76876096 => new("medium", "gguf", "53eb0763d858db750540839a575c6e7beb6fa9a44e6ced04f09a2be94cb74f93"),
        1780590 => new("tiny", "onnx", "193bab7a04fca699a6c82e6abb5b81bdb28177f0abd4062552b04908dafb19f8", Detector: true),
        9880512 => new("small", "onnx", "d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e", Detector: true),
        _ => null
    };

    internal ModelLoader CreateLoader() => new(new()
    {
        MaxControlledBytes = 512L << 20,
        MaxSessions = 1,
        MaxCpuConcurrency = Detector ? Math.Min(4, Environment.ProcessorCount) : 1,
        ExpectedModelSha256 = Digest,
        CpuKernels = new() { AllowFp32Accumulation = true }
    });

    internal static Stream Resource(string name) =>
        typeof(V6Profile).Assembly.GetManifestResourceStream(name) ?? throw new InvalidDataException(name);
}
