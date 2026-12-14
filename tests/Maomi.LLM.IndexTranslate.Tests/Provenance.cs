using System.Reflection.Metadata;
using System.Security.Cryptography;
using System.Text.Json.Nodes;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

static partial class Suite
{
    private static void Provenance(string output)
    {
        var records=new JsonArray();
        foreach(var assembly in new[]{typeof(Suite).Assembly,typeof(IndexTranslateCodec).Assembly,typeof(ModelLoader).Assembly})
        {
            string image=assembly.Location,pdb=Path.ChangeExtension(image,"pdb");
            using var stream=File.OpenRead(pdb);using var provider=MetadataReaderProvider.FromPortablePdbStream(stream);
            var reader=provider.GetMetadataReader();var docs=new JsonArray();
            foreach(var handle in reader.Documents)
            {
                var doc=reader.GetDocument(handle);string path=reader.GetString(doc.Name);byte[] expected=reader.GetBlobBytes(doc.Hash);
                Check.True(File.Exists(path),"PDB source exists "+path);
                byte[] bytes=File.ReadAllBytes(path);byte[] actual=expected.Length==32?SHA256.HashData(bytes):SHA1.HashData(bytes);
                Check.Sequence(expected,actual,"compiled source checksum "+path);
                docs.Add(new JsonObject{["path"]=path,["pdbChecksum"]=Convert.ToHexStringLower(expected),["sha256"]=Convert.ToHexStringLower(SHA256.HashData(bytes)),["bytes"]=bytes.Length});
            }
            using var dll=File.OpenRead(image);using var debug=File.OpenRead(pdb);
            records.Add(new JsonObject{["assembly"]=image,["assemblySha256"]=Convert.ToHexStringLower(SHA256.HashData(dll)),["pdbSha256"]=Convert.ToHexStringLower(SHA256.HashData(debug)),["documents"]=docs});
        }
        using var config=typeof(IndexTranslateCodec).Assembly.GetManifestResourceStream("Maomi.LLM.Runtime.Translation.IndexTranslate.closed-config.json")!;
        Check.Equal(IndexTranslateProfile.ConfigDigest,Convert.ToHexStringLower(SHA256.HashData(config)),"actual compiled authoritative config resource identity");
        File.WriteAllText(Path.Combine(output,"compiled-source-provenance.json"),records.ToJsonString());
        string core=typeof(object).Assembly.Location;
        using var coreImage=File.OpenRead(core);
        File.WriteAllText(Path.Combine(output,"toolchain.json"),new JsonObject
        {
            ["runtimeVersion"]=Environment.Version.ToString(),["framework"]=System.Runtime.InteropServices.RuntimeInformation.FrameworkDescription,
            ["os"]=System.Runtime.InteropServices.RuntimeInformation.OSDescription,["architecture"]=System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture.ToString(),
            ["coreLib"]=core,["coreLibSha256"]=Convert.ToHexStringLower(SHA256.HashData(coreImage)),
            ["kernelMode"]=Maomi.LLM.Runtime.Execution.CpuKernelDispatch.Prepare().Mode.ToString(),
            ["usesFma"]=Maomi.LLM.Runtime.Execution.CpuKernelDispatch.Prepare().UsesFma
        }.ToJsonString());
        Console.WriteLine("PASS actual assembly/PDB source checksums and immutable embedded expected configuration pin");
    }
}
