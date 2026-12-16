using Maomi.LLM.Models;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;
using Maomi.LLM.Runtime.Models.Translation.Hunyuan;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;
using Maomi.LLM.Runtime.Models.Translation.Plamo;
using Maomi.LLM.Runtime.Models.Translation.M2M100;

string root = Environment.GetEnvironmentVariable("MAOMI_MODEL_ROOT") ?? throw new InvalidOperationException("Set MAOMI_MODEL_ROOT.");
string Weight(string id)
{
    var model = ModelCatalog.Get(id);
    if (model.Kind != ModelKind.Ready || model.Entry != "model.safetensors")
        throw new InvalidOperationException($"Unexpected model catalog entry for {id}");
    return Path.Combine(root, id, model.Entry);
}

string[] texts = ["Hello, world!", "The server uses TCP port 8080.", "Café prices rose by 3% in 2025."];
foreach (string id in new[] { "jevembed-kalm-mini", "jevembed-qwen3-0.6b" })
{
    var dir = Path.Combine(root, id);
    using var original = JevEmbedRuntime.Load(Weight(id));
    using var reference = JevEmbedRuntime.Load(Path.Combine(dir, "maomi", "jevembed-f32.gguf"));
    foreach (string text in texts.Append("中文向量检索，混合语言 Test 123"))
    {
        var a = original.Embed(text);
        var b = reference.Embed(text);
        double max = a.Zip(b, (x,y) => Math.Abs(x-y)).Max();
        double dot = a.Zip(b, (x,y) => (double)x*y).Sum();
        Console.WriteLine($"{id} {a.Count} max={max:G4} dot={dot:G9}");
        if (a.Count != b.Count || a.Count != (id == "jevembed-kalm-mini" ? 896 : 1024) || !(max < 1e-4 && dot > 0.99999)) throw new Exception(id);
    }
}
Compare("hy-mt3-1.8b", "maomi-hunyuan-bf16", p => HunyuanTranslationRuntime.Load(p),
    (m,t) => { var r = m.Session.Run(new(t)); return (r.Text, r.GeneratedTokenIds); });
Compare("index-translate-2b", "maomi-indextranslate-bf16/reference-v2-standalone-config", p => IndexTranslateRuntime.Load(p),
    (m,t) => { var r = m.Session.Run(new(t)); return (r.Text, r.GeneratedTokenIds); });
Compare("plamo-3-translate-0.8b", "maomi-plamo-bf16/reference-v2-contextual-decoder", p => PlamoTranslationRuntime.Load(p),
    (m,t) => { var r = m.Session.Run(new(t)); return (r.Text, r.GeneratedTokenIds); });
Compare("small100", "maomi-m2m100-f32", p => M2M100TranslationRuntime.Load(p),
    (m,t) => { var r = m.Session.Run(new(t)); return (r.Text, r.GeneratedTokenIds); });

void Compare<T>(string id, string export, Func<string,T> load,
    Func<T,string,(string Text, IReadOnlyList<int> Ids)> run) where T : IDisposable
{
    string dir = Path.Combine(root, id);
    using var original = load(Weight(id));
    using var reference = load(Path.Combine(dir, export, "model.safetensors"));
    foreach (string text in texts)
    {
        var a = run(original,text);
        var b = run(reference,text);
        Console.WriteLine($"{id} {a.Text} ({a.Ids.Count} IDs) equal={a.Ids.SequenceEqual(b.Ids)}");
        if (a.Text != b.Text || !a.Ids.SequenceEqual(b.Ids) || a.Ids.Count == 0) throw new Exception(id + " " + b.Text);
    }
}
