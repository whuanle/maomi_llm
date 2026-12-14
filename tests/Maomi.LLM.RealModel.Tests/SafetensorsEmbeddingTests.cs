using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;
using Maomi.LLM.Runtime.Models.Embedding.MiniLM;
using Maomi.LLM.Runtime.Formats.Safetensors;

namespace Maomi.LLM.RealModel.Tests;

internal static class SafetensorsEmbeddingTests
{
    private static void Require(bool condition, string message)
    { if (!condition) throw new InvalidDataException(message); }

    internal static void Run(RealAssetContext context)
    {
        string native = context.Model("embedding/model.safetensors");
        RealAssetContext.VerifyFile(native, 90868376, "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db");
        string gguf = context.Model("gguf/minilm-l6-v2-f32.gguf");
        RealAssetContext.VerifyFile(gguf, 91317984, "a479633e1b70d61f6cecc720542e0e7aeaa4c7dae021c526a7be855223d6b62f");
        var reference = RealAssetContext.ReadJson(context.Asset("embedding/reference.json"), EmbeddingJsonContext.Default.EmbeddingReference);
        var manifest = RealAssetContext.ReadJson(context.Asset("embedding/reference-binary/manifest.json"), AssetJsonContext.Default.ArrayEntryArray);
        var arrays = manifest.ToDictionary(x => x.Name, StringComparer.Ordinal);
        foreach (var mode in new[] { CpuKernelMode.Scalar, CpuKernelMode.Auto })
        {
            EngineOptions options = new() { MaxControlledBytes = 512 * 1024 * 1024, CpuKernels = new() { Mode = mode, Fma = FmaMode.Disabled } };
            ModelLoader loader = new(options, adapters: new(MiniLmEmbeddingRuntime.Adapter));
            var inspected = loader.Inspect(native);
            Require(inspected.FileFormat == ModelFileFormat.Safetensors && inspected.FileVersion is null &&
                inspected.Capability.Compute == SupportStatus.Supported, $"Native inspect failed: {string.Join(';', inspected.Capability.Issues)}");
            Require(loader.Budget.ReservedBytes == 0, "Inspect leaked reservation.");
            using (var directoryModel = loader.Load(Path.GetDirectoryName(native)!))
                Require(directoryModel.Descriptor.Profile == "maomi.minilm-l6-v2.safetensors.f32.v1", "Directory source profile mismatch.");
            using (var nativeModel = loader.Load(native))
            using (var ggufModel = loader.Load(gguf))
            using (var nativeSession = nativeModel.CreateMiniLmEmbeddingSession())
            using (var ggufSession = ggufModel.CreateMiniLmEmbeddingSession())
            {
                double maximum = 0;
                Require(reference.Records.Length == 31, "Expected 31 independent records.");
                foreach (var record in reference.Records)
                {
                    var a = nativeSession.Run(record.Text);
                    var b = ggufSession.Run(record.Text);
                    Require(a.TokenCount == b.TokenCount && a.Truncated == b.Truncated && a.Vector.SequenceEqual(b.Vector), $"Container parity failed: {mode}/{record.Key}");
                    var array = arrays[record.Key + ".vector"];
                    int size = ReferenceArrays.ValidateShape(array.Path, array.Dtype, array.Shape, array.Bytes);
                    float[] expected = ReferenceArrays.ReadF32(context.Asset(array.Path), size, array.Sha256);
                    Require(expected.Length == a.Vector.Count, "Vector size mismatch.");
                    for (int i = 0; i < expected.Length; i++)
                    {
                        double error = Math.Abs((double)a.Vector[i] - expected[i]);
                        Require(double.IsFinite(error) && error <= 1e-4, $"Independent vector mismatch: {record.Key}/{i}={error:R}");
                        maximum = Math.Max(maximum, error);
                    }
                }
                context.Output.WriteLine($"PASS native-safetensors mode={mode} records=31 dimensions=384 GGUF_vectors=identical independent_max_abs={maximum:R} model_reserved={nativeModel.ControlledBytes}");
            }
            Require(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0, "Native model/session budget leaked.");
        }
        NegativeSources(context, native);
        MiniLmInferenceTests.Run(context, native);
    }

    private static void NegativeSources(RealAssetContext context, string native)
    {
        string temp = Path.Combine(Path.GetTempPath(), "maomi-native-safetensors-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(temp);
        try
        {
            string path = Path.Combine(temp,"model.safetensors");
            using (FileStream source = File.OpenRead(native))
            {
                var doc = SafetensorsReader.Read(source);
                byte[] header = new byte[checked((int)doc.DataOffset)]; source.Position = 0; source.ReadExactly(header);
                using FileStream target = File.Create(path); target.Write(header); target.SetLength(source.Length);
            }
            foreach (string name in new[]{"config.json","tokenizer.json","vocab.txt"})
                File.Copy(Path.Combine(Path.GetDirectoryName(native)!,name),Path.Combine(temp,name));
            ModelLoader loader = new(new(){MaxControlledBytes=256*1024*1024},adapters:new(MiniLmEmbeddingRuntime.Adapter));
            void Reject(EngineError code)
            {
                try { using var unexpected=loader.Load(path);throw new InvalidDataException("Invalid native model admitted."); }
                catch(EngineException error){Require(error.Code==code,$"Native negative expected {code}, got {error.Code}");}
                Require(loader.Budget.ReservedBytes==0&&loader.Budget.ActiveSessions==0,"Native rejection leaked budget.");
            }
            // A sparse source with the original directory has invalid position IDs; it must fail before mapping.
            Reject(EngineError.InvalidModelSchema);
            File.WriteAllText(Path.Combine(temp,"config.json"),"{\"model_type\":\"bert\",\"hidden_size\":768}");
            Reject(EngineError.UnsupportedProfile);
            File.Copy(Path.Combine(Path.GetDirectoryName(native)!,"config.json"),Path.Combine(temp,"config.json"),true);
            File.WriteAllText(Path.Combine(temp,"tokenizer.json"),"{}");
            Reject(EngineError.UnsupportedProfile);
            File.Copy(Path.Combine(Path.GetDirectoryName(native)!,"tokenizer.json"),Path.Combine(temp,"tokenizer.json"),true);
            File.WriteAllText(Path.Combine(temp,"vocab.txt"),"[PAD]\n");
            Reject(EngineError.InvalidModelSchema);
            File.Delete(Path.Combine(temp,"tokenizer.json"));
            Reject(EngineError.IoError);
            ModelLoader empty = new(new(){MaxControlledBytes=256*1024*1024});
            Require(empty.Inspect(native).Capability.Architecture==SupportStatus.Unsupported,"Core implicitly registered MiniLM.");
            context.Output.WriteLine("PASS native-safetensors negative: position IDs, other BERT config, tokenizer/vocabulary mismatch, missing asset, empty registry; final ledger=0");
        }
        finally { Directory.Delete(temp,true); }
    }
}
