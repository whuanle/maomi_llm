using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
#if PLAMO
using Api = Maomi.LLM.Runtime.Models.Translation.Plamo.PlamoTranslationRuntime;
#elif HUNYUAN
using Api = Maomi.LLM.Runtime.Models.Translation.Hunyuan.HunyuanTranslationRuntime;
#elif INDEX
using Api = Maomi.LLM.Runtime.Models.Translation.IndexTranslate.IndexTranslateRuntime;
#endif

if (!BitConverter.IsLittleEndian)
    throw new PlatformNotSupportedException("The publisher manifest stores little-endian Int32 hashes.");

var loader = new ModelLoader(new() { MaxCpuConcurrency = 1, MaxControlledBytes = 8L << 30 },
    adapters: new ModelAdapterRegistry(Api.Adapter));
using var scheduler = loader.CpuScheduler;
using var model = loader.Load(args[0]);
using var lease = model.AcquireSessionLease(Api.Instance);
lease.WithConstants(static (constants, path) =>
{
    foreach (var line in File.ReadLines(path))
    {
        using var document = JsonDocument.Parse(line);
        var row = document.RootElement;
        var text = row.GetProperty("text").GetString()!;
        var source = row.GetProperty("source").GetString()!;
        var target = row.GetProperty("target").GetString()!;
#if PLAMO
        var prepared = constants.Tokenizer.Prepare(text,
            source == "zh" ? "zh-hans" : source, target == "zh" ? "zh-hans" : target);
        var prompt = prepared.InputIds;
        int raw = prepared.SourceIds.Length;
#elif HUNYUAN
        var prepared = constants.Tokenizer.EncodeInput(text, source, target);
        var prompt = prepared.PromptIds;
        int raw = prepared.SourceIds.Length;
#elif INDEX
        var prepared = constants.Tokenizer.Prepare(text, source, target);
        var prompt = prepared.PromptIds;
        int raw = prepared.RawSourceIds.Length;
#endif
        var hash = SHA256.HashData(MemoryMarshal.AsBytes(prompt.AsSpan()));
        Console.WriteLine(JsonSerializer.Serialize(new
        {
            id = row.GetProperty("id").GetString(), raw, input = prompt.Length,
            inputIdsSha256 = Convert.ToHexStringLower(hash)
        }));
    }
}, args[1]);
