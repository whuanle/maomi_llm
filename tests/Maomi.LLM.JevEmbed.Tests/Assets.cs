using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;

namespace Maomi.LLM.JevEmbed.Tests;

internal static class Assets
{
    internal static string Child(string root,string relative)
    {
        if(Path.IsPathRooted(relative)) throw new InvalidDataException("Rooted asset path.");
        string prefix=Path.GetFullPath(root).TrimEnd(Path.DirectorySeparatorChar,Path.AltDirectorySeparatorChar)+Path.DirectorySeparatorChar;
        string candidate=Path.GetFullPath(Path.Combine(prefix,relative));
        if(!candidate.StartsWith(prefix,StringComparison.OrdinalIgnoreCase)) throw new InvalidDataException("Asset path escapes its root.");
        return candidate;
    }
    internal static byte[] Read(string path,int maximum,string? hash=null)
    {
        using var stream=File.OpenRead(path);
        if(stream.Length<0 || stream.Length>maximum) throw new InvalidDataException("Asset exceeds bound: "+path);
        byte[] bytes=new byte[checked((int)stream.Length)]; stream.ReadExactly(bytes); if(stream.ReadByte()!=-1) throw new InvalidDataException("Asset grew during read.");
        if(hash is not null && Hash(bytes)!=hash) throw new InvalidDataException("Asset hash mismatch: "+path); return bytes;
    }
    internal static JsonDocument Json(string path,string? hash=null) => JsonDocument.Parse(Read(path,16*1024*1024,hash),new JsonDocumentOptions { MaxDepth=48 });
    internal static string Hash(ReadOnlySpan<byte> bytes)=>Convert.ToHexStringLower(SHA256.HashData(bytes));
    internal static string HashFile(string path) { using var stream=File.OpenRead(path); return Convert.ToHexStringLower(SHA256.HashData(stream)); }
    internal static float[] Floats(string root,JsonElement descriptor,int[] shape)
    {
        Program.Require(descriptor.GetProperty("dtype").GetString()=="float32-le","Reference dtype mismatch.");
        Program.Require(descriptor.GetProperty("shape").EnumerateArray().Select(x=>x.GetInt32()).SequenceEqual(shape),"Reference shape mismatch.");
        int elements=1; foreach(int axis in shape) elements=checked(elements*axis); int count=checked(elements*4);
        Program.Require(descriptor.GetProperty("bytes").GetInt32()==count,"Reference byte count mismatch.");
        byte[] bytes=Read(Child(root,descriptor.GetProperty("path").GetString()!),count,descriptor.GetProperty("sha256").GetString());
        Program.Require(bytes.Length==count,"Reference truncated."); return MemoryMarshal.Cast<byte,float>(bytes).ToArray();
    }
    internal static Metric Compare(ReadOnlySpan<float> actual,ReadOnlySpan<float> expected,string name)
    {
        Program.Require(actual.Length==expected.Length,"Comparison shape mismatch.");
        double max=0,squares=0,dot=0,aa=0,bb=0;
        for(int i=0;i<actual.Length;i++) { Program.Require(float.IsFinite(actual[i])&&float.IsFinite(expected[i]),"Nonfinite comparison."); double delta=(double)actual[i]-expected[i]; max=Math.Max(max,Math.Abs(delta)); squares+=delta*delta; dot+=(double)actual[i]*expected[i]; aa+=(double)actual[i]*actual[i]; bb+=(double)expected[i]*expected[i]; }
        return new() { Name=name,MaxAbs=max,Rms=Math.Sqrt(squares/Math.Max(1,actual.Length)),Cosine=aa==0||bb==0?(aa==bb?1:0):dot/Math.Sqrt(aa*bb),Norm=Math.Sqrt(aa) };
    }
}
