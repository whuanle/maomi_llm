"""Maintainer-only generation of frozen native tensor schemas from verified source receipts."""
import hashlib
import json
from pathlib import Path
import struct

ROOT = Path(__file__).parents[2]
FAMILIES = [("MultilingualMiniLM", "multilingualminilm", "paraphrase-multilingual-MiniLM-L12-v2",128),
            ("MpNet", "mpnet", "all-mpnet-base-v2",384),
            ("MultilingualE5", "multilinguale5", "multilingual-e5-small",512),
            ("Nomic", "nomic", "nomic-embed-text-v1.5",512),
            ("Granite", "granite", "granite-embedding-small-english-r2",512)]

if __name__ == "__main__":
    lock=json.loads(Path(__file__).with_name("models.lock.json").read_text("utf8"))
    definitions=[]
    for name,family,mid,limit in FAMILIES:
        source=next(m for m in lock["models"] if m["id"]==mid)
        p=Path("G:/models/maomi-bench")/mid
        with (p/"model.safetensors").open("rb") as f:
            header=json.loads(f.read(struct.unpack("<Q",f.read(8))[0]))
        config=json.loads((p/"config.json").read_text("utf8"))
        hashes={r["path"]:r["sha256"] for r in source["files"]}
        schema=";".join(k+":"+v["dtype"]+":"+",".join(map(str,v["shape"])) for k,v in header.items() if k!="__metadata__")
        epsilon=config.get("layer_norm_eps",1e-12)
        definitions.append(f'''        "{family}" => new("{mid}", "{family}", "{source['repo']}", "{source['revision']}", "{config['model_type']}", {config['hidden_size']}, {config['intermediate_size']}, {config['num_attention_heads']}, {limit}, {epsilon}f,
            "{hashes['config.json']}", "{hashes['tokenizer.json']}", "{hashes['model.safetensors']}",
            "{schema}"),''')
        project=ROOT/"src"/("Maomi.LLM.Runtime.Embedding."+name)
        project.mkdir(exist_ok=True)
        (project/(project.name+".csproj")).write_text(f'''<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup><TargetFrameworks>$(MaomiTargetFrameworks)</TargetFrameworks><PackageId>{project.name}</PackageId><IsPackable>true</IsPackable><PackageReadmeFile>README.md</PackageReadmeFile><Description>Native CPU {name} embedding compatibility with Core sessions and tasks.</Description></PropertyGroup>
  <ItemGroup><ProjectReference Include="../Maomi.LLM.Runtime.Embedding.Encoders/Maomi.LLM.Runtime.Embedding.Encoders.csproj"/><None Include="README.md" Pack="true" PackagePath="/"/><None Include="THIRD-PARTY-NOTICES.md" Pack="true" PackagePath="/"/></ItemGroup>
</Project>
''',encoding="utf8")
        (project/(name+"EmbeddingRuntime.cs")).write_text(f'''using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Embedding.Encoders;

namespace Maomi.LLM.Runtime.Models.Embedding.{name};

public static class {name}EmbeddingRuntime
{{
    private static readonly EncoderAdapter Instance=new("{family}");
    public static ModelAdapter Adapter=>Instance;
    public static EncoderDefinition Definition=>Instance.Definition;
    public static InferenceSession<string,EmbeddingResult> Create{name}EmbeddingSession(this InferenceRuntime runtime,LoadedModel model,
        EncoderOptions? options=null,InferenceSessionOptions? sessionOptions=null)
    {{
        ArgumentNullException.ThrowIfNull(runtime);
        if(sessionOptions?.KvCacheLayout is not null)throw new ArgumentException("Encoder has no cross-request KV.",nameof(sessionOptions));
        return runtime.CreateSession(model,Adapter,new {name}EmbeddingProgram(model,options),sessionOptions);
    }}
    public static EncoderSession Create{name}EmbeddingSession(this LoadedModel model,EncoderOptions? options=null)
        =>EncoderSession.Create(model,Adapter,new {name}EmbeddingProgram(model,options));
}}

public sealed class {name}EmbeddingProgram : EncoderProgram
{{
    public {name}EmbeddingProgram(LoadedModel model,EncoderOptions? options=null,IEncoderObserver? observer=null)
        :base(model,"{family}",options,observer) {{ }}
}}
''',encoding="utf8")
        (project/"README.md").write_text(f'''# {project.name}

Native safetensors C# CPU support for [{source['repo']}](https://huggingface.co/{source['repo']}/tree/{source['revision']}).
Frozen config, tokenizer and tensor schema; Core owns model/session/task admission, cancellation and scratch cleanup. No external inference backend or persistent KV.

Register `{name}EmbeddingRuntime.Adapter` with `ModelAdapterRegistry`; load the model directory with `ModelLoader`.
Use `runtime.Create{name}EmbeddingSession(model)` and `session.Submit(text).Completion`, or the synchronous `model.Create{name}EmbeddingSession()` facade.
Result vectors are caller-owned snapshots, normalized to unit length. `EncoderOptions.Role` renders source retrieval prefixes for E5/Nomic; Raw adds no prefix.

Qualified token bound: {limit} including wrappers; truncation is reported or rejected with `RejectTruncation`. Input limit is 65536 UTF8 bytes. Source context can be larger than this bound.
See `docs/benchmarks/popular-community-embeddings-2026-12-09.md` in the source workspace for actual qualification and limits.
''',encoding="utf8")
        (project/"THIRD-PARTY-NOTICES.md").write_text(f"# Model source\n\n{source['repo']} at {source['revision']}; source license: {source['license']}.\nWeights are downloaded separately and are not distributed in this package. Consult the pinned upstream model card and license.\n",encoding="utf8")
    out=ROOT/"src/Maomi.LLM.Runtime.Embedding.Encoders/EncoderCatalog.cs"
    out.write_text('''// Frozen schemas generated from hash-verified source receipts; runtime never reads this schema from model files.
namespace Maomi.LLM.Runtime.Models.Embedding.Encoders;
internal static class EncoderCatalog
{
    internal static EncoderDefinition Get(string family)=>family switch
    {
'''+"\n".join(definitions)+'''
        _=>throw new ArgumentException("Unknown registered encoder family.",nameof(family))
    };
}
''',encoding="utf8")
