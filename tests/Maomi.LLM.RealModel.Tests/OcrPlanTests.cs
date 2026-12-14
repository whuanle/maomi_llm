using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Formats.Gguf;
using Maomi.LLM.Runtime.Memory;

namespace Maomi.LLM.RealModel.Tests;

internal static class OcrPlanTests
{
    private static void Require(bool condition, string message) { if (!condition) throw new InvalidDataException(message); }
    internal static void Run(RealAssetContext context)
    {
        foreach (var item in new[] {
            ("rec-f32.gguf",11073792L,"746e754d7e22c53661708a8e620f1c44d6da8d4fc963dd8281271db0b12300e7"),
            ("det320-f32-v2.gguf",4924128L,"322b0c2258183b46d3ce9425c082e0a87206a69c20ee10f635800961db6716a3"),
            ("det640-f32-v2.gguf",4924288L,"25ff5824f2645e3a4f44338a9b3cfbb6a93ec064651f58ae87390e3089ab3a49") })
        {
            string path = context.Model("gguf/" + item.Item1); RealAssetContext.VerifyFile(path,item.Item2,item.Item3);
            using var stream = RealAssetContext.OpenRead(path); var doc = GgufReader.Read(stream); List<CapabilityIssue> issues = [];
            var profile = ModuleComposition.ValidateOcr(doc,stream,issues,default);
            Require(profile is not null && issues.Count == 0, $"{item.Item1}: {string.Join(';',issues.Select(i=>i.Message))}");
            Require(profile!.ConstantBytes == 2*1024*1024UL + (profile.Profile == FixedGraphPlanProfile.Rec ? FixedGraphPlanProfile.DictionaryAllowanceBytes + 256UL + 4UL * 121 * 6625 : 0) && profile.Tensors.Count == (item.Item1.StartsWith("rec",StringComparison.Ordinal) ? 196 : 202),"OCR accounting/bindings.");
            Require(profile.Tensors is not GgufTensorInfo[],"Mutable binding array escaped.");
            var rawLoader=new ModelLoader(adapters:new(RawOcrAdapter.Instance));
            using(var rawModel=rawLoader.Load(path)) using(var rawLease=rawModel.AcquireSessionLease(RawOcrAdapter.Instance)) rawLease.WithConstants((constants,_) => {
            var graph = constants.Graph;
            Require((constants.Projection is not null) == (profile.Profile == FixedGraphPlanProfile.Rec), "Unexpected CTC head registration.");
            Require(graph.Nodes.Length == (profile.Profile == FixedGraphPlanProfile.Rec ? 365 : 297),"Frozen node count.");
            Require(graph.Plan.PeakWorkspaceBytes == profile.WorkspaceCapacity,"Workspace mismatch.");
            foreach (var a in graph.Plan.Buffers) foreach (var b in graph.Plan.Buffers)
                if (!ReferenceEquals(a,b) && a.Lifetime.FirstOperation <= b.Lifetime.LastOperation && b.Lifetime.FirstOperation <= a.Lifetime.LastOperation)
                    Require(a.Lifetime.ByteLength == 0 || b.Lifetime.ByteLength == 0 || a.Offset + a.Lifetime.ByteLength <= b.Offset || b.Offset + b.Lifetime.ByteLength <= a.Offset,"Inclusive lifetime overlap.");
            var final = graph.Plan.Buffers.Single(b=>b.Lifetime.Name == graph.Values[graph.FinalValue].Name);
            Require(final.Lifetime.LastOperation == graph.Nodes.Length-1,"Final output lifetime.");
            },0);
            int nodeCount=profile.Profile==FixedGraphPlanProfile.Rec?365:297;
            RejectMutations(doc,stream);
            ModelLoader loader = ModuleComposition.CreateLoader(); var descriptor = loader.Inspect(path);
            if (profile.Profile == FixedGraphPlanProfile.Rec)
            {
                Require(descriptor.Capability.Compute == SupportStatus.Supported,"Recognition must be admitted after F gates.");
                using var loaded = loader.Load(path);
            }
            else
            {
                Require(descriptor.Capability.Compute == SupportStatus.Unsupported && descriptor.Capability.Issues.All(i=>i.Code == EngineError.UnsupportedProfile),"Detector staging falsely marked supported.");
                try { using var unused = loader.Load(path); throw new InvalidDataException("Staged image load succeeded."); } catch (EngineException e) { Require(e.Code == EngineError.UnsupportedProfile,"Wrong staged error."); }
            }
            Require(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0,"Staged model leaked admission.");
            RejectActualFile(path,doc);
            context.Output.WriteLine($"PASS ocr-plans profile={profile.Profile} nodes={nodeCount} physical_tensors={profile.Tensors.Count} constant_allowance={profile.ConstantBytes} arena_payload={profile.WorkspaceCapacity} arena_physical={profile.WorkspaceCapacity+63} session_allowance={profile.SessionWorkspaceBytes} weight_corruption_rejected=true public_image_compute={descriptor.Capability.Compute}");
        }
        foreach (string kind in new[] { "det320", "det640" })
        {
            string path = context.Model($"gguf/{kind}-f32.gguf"); var loader = ModuleComposition.CreateLoader(); var d = loader.Inspect(path);
            Require(d.Capability.Format != FormatStatus.Valid && d.Capability.Issues.Any(i=>i.Message.Contains("positive",StringComparison.OrdinalIgnoreCase)),"Historical zero physical tensor must remain invalid.");
            Require(loader.Budget.ReservedBytes == 0,"Historical invalid inspection leaked.");
            context.Output.WriteLine($"PASS ocr-plans historical={kind}.f32.v1 remains invalid: positive physical extents required");
        }
    }
    private static void RejectActualFile(string source, GgufDocument doc)
    {
        string plan=(string)doc.Metadata["maomi.execution_plan"].Value;
        byte[] original=Encoding.UTF8.GetBytes(plan), changed=original.ToArray();
        int op=changed.AsSpan().IndexOf("\"Conv\""u8); Require(op>=0,"No Conv in frozen plan."); changed[op+1]=(byte)'X';
        byte[] fixture=File.ReadAllBytes(source); int location=fixture.AsSpan().IndexOf(original); Require(location>=0,"Embedded plan not found."); changed.CopyTo(fixture.AsSpan(location));
        string directory=Path.Combine(Path.GetTempPath(),"maomi-ocr-negative-"+Guid.NewGuid().ToString("N")); Directory.CreateDirectory(directory);
        string path=Path.Combine(directory,"changed-plan.gguf"); int mappings=0;
        try
        {
            foreach(bool updateSelfHash in new[]{false,true})
            {
                if(updateSelfHash) { byte[] hash=Encoding.UTF8.GetBytes((string)doc.Metadata["maomi.execution_plan_sha256"].Value); int at=fixture.AsSpan().IndexOf(hash); Require(at>=0,"Plan self hash not found."); Encoding.UTF8.GetBytes(Convert.ToHexStringLower(SHA256.HashData(changed))).CopyTo(fixture.AsSpan(at)); }
                File.WriteAllBytes(path,fixture);
                var loader=ModuleComposition.CreateLoader(null,null,s=>{mappings++;return new WeightMapping(s);});
                try { using var unused=loader.Load(path); throw new InvalidDataException("Changed actual plan admitted."); } catch(EngineException error) { Require(error.Code==EngineError.InvalidModelSchema,"Wrong actual plan rejection."); }
                Require(mappings==0&&loader.Budget.ReservedBytes==0&&loader.Budget.ActiveSessions==0,"Invalid actual graph reached mapping/admission.");
            }
            var weight = doc.Tensors.MaxBy(tensor => tensor.ByteLength)!;
            byte[] corrupt = File.ReadAllBytes(source);
            corrupt[checked((int)(doc.DataOffset + weight.RelativeOffset + weight.ByteLength!.Value - 1))] ^= 1;
            File.WriteAllBytes(path, corrupt);
            var weightLoader = ModuleComposition.CreateLoader(null, null, stream => { mappings++; return new WeightMapping(stream); });
            try { using var unused = weightLoader.Load(path); throw new InvalidDataException("Corrupt neural weight admitted."); }
            catch (EngineException error) { Require(error.Code == EngineError.InvalidModelSchema, "Wrong weight rejection."); }
            Require(mappings == 0 && weightLoader.Budget.ReservedBytes == 0, "Corrupt weight reached mapping or leaked budget.");
        }
        finally { Directory.Delete(directory,true); }
    }
    private static void RejectMutations(GgufDocument original, Stream stream)
    {
        string plan = (string)original.Metadata["maomi.execution_plan"].Value;
        string integers = (string)original.Metadata["maomi.integer_constants"].Value;
        using var parsed = JsonDocument.Parse(plan);
        string firstOutput = parsed.RootElement.GetProperty("nodes")[0].GetProperty("outputs")[0].GetString()!;
        var changes = new (string Key,string Text,bool SelfHash)[] {
            ("maomi.execution_plan",plan.Replace("\"Conv\"","\"Noop\"",StringComparison.Ordinal),false),
            ("maomi.execution_plan",plan.Replace("\"Conv\"","\"Noop\"",StringComparison.Ordinal),true),
            ("maomi.execution_plan",plan.Replace("\"dilations\": [","\"unknown_attr\": [",StringComparison.Ordinal),true),
            ("maomi.execution_plan",plan.Replace("\"x\"","\"not_yet_produced\"",StringComparison.Ordinal),true),
            ("maomi.execution_plan",plan.Replace("\"" + firstOutput + "\"","\"x\"",StringComparison.Ordinal),true),
            ("maomi.source_sha256",new string('0',64),false),
            ("maomi.integer_constants",integers == "{}" ? "{\"extra\":{}}" : integers.Replace("\"values\":[3]","\"values\":[9223372036854775808]",StringComparison.Ordinal),false),
            ("maomi.tensor_map",((string)original.Metadata["maomi.tensor_map"].Value).Replace("float32","float16",StringComparison.Ordinal),false),
            ("maomi.execution_plan",plan + " ",true),
            ("maomi.profile","unregistered.profile",false)
        };
        foreach (var change in changes)
        {
            var metadata = original.Metadata.ToDictionary(p=>p.Key,p=>p.Value,StringComparer.Ordinal); metadata[change.Key] = new(GgufValueType.String,change.Text);
            if (change.SelfHash) metadata["maomi.execution_plan_sha256"] = new(GgufValueType.String,Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(change.Text))));
            var doc = new GgufDocument(metadata,original.Tensors.ToArray(),[],original.DataOffset,original.KnownWeightBytes,original.Alignment,original.AccountedMetadataBytes);
            List<CapabilityIssue> issues = []; Require(ModuleComposition.ValidateOcr(doc,stream,issues,default) is null && issues.Count != 0,$"Mutation admitted: {change.Key}");
        }
        if (original.Metadata.ContainsKey("maomi.empty_constants"))
        {
            foreach (string replacement in new[] { "{}", "{\"p2o.helper.constant.141\":{\"dtype\":\"int64\",\"logical_shape\":[0]}}", "{\"p2o.helper.constant.141\":{\"dtype\":\"float32\",\"logical_shape\":[1]}}" })
            {
                var metadata = original.Metadata.ToDictionary(p=>p.Key,p=>p.Value,StringComparer.Ordinal); metadata["maomi.empty_constants"] = new(GgufValueType.String,replacement);
                var doc = new GgufDocument(metadata,original.Tensors.ToArray(),[],original.DataOffset,original.KnownWeightBytes,original.Alignment,original.AccountedMetadataBytes); List<CapabilityIssue> issues=[];
                Require(ModuleComposition.ValidateOcr(doc,stream,issues,default) is null,"Invalid typed empty accepted.");
            }
        }
    }
}
