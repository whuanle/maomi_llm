using System.Reflection.Metadata;
using System.Security.Cryptography;
using System.Text.Json;

static partial class Suite
{
    internal static void AuditBuild(string root,string[] assemblies)
    {
        string target=Path.Combine(root,"compiled-sources");Directory.CreateDirectory(target);
        var candidates=new Dictionary<string,string>(StringComparer.OrdinalIgnoreCase);
        foreach(string file in Directory.EnumerateFiles(root,"*.cs",SearchOption.AllDirectories))
        {string digest=Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(file)));candidates.TryAdd(digest,file);}
        var records=new List<object>();
        foreach(string assembly in assemblies.Distinct())
        {
            string pdb=Path.ChangeExtension(assembly,"pdb");using var input=File.OpenRead(pdb);using var provider=MetadataReaderProvider.FromPortablePdbStream(input);var reader=provider.GetMetadataReader();var docs=new List<object>();
            foreach(var handle in reader.Documents)
            {
                var doc=reader.GetDocument(handle);string path=reader.GetString(doc.Name);byte[] expected=reader.GetBlobBytes(doc.Hash);Check.Equal(32,expected.Length,"SHA256 compiler document");string digest=Convert.ToHexStringLower(expected);
                string? actual=null;
                if(File.Exists(path) && SHA256.HashData(File.ReadAllBytes(path)).SequenceEqual(expected))actual=path;
                else if(candidates.TryGetValue(digest,out string? archived))actual=archived;
                Check.True(actual is not null,"actual compiler document missing matching current/preimage/derived generated source "+path+" hash="+digest);
                byte[] bytes=File.ReadAllBytes(actual!);Check.Sequence(expected,SHA256.HashData(bytes),"actual PDB document checksum "+path);
                string archive=Path.Combine(target,digest+".cs");if(!File.Exists(archive))File.WriteAllBytes(archive,bytes);
                docs.Add(new{document=path,checksum=digest,bytes=bytes.Length,verifiedPreimage=actual,archive});
            }
            records.Add(new{assembly,assemblySha256=Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(assembly))),pdb,pdbSha256=Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(pdb))),documents=docs});
        }
        File.WriteAllText(Path.Combine(root,"compiled-source-audit.json"),JsonSerializer.Serialize(records));Console.WriteLine("PASS actual PE/PDB and archived compiler document checksums assemblies="+records.Count);
    }
}
