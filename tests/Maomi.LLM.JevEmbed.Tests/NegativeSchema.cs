using System.Buffers.Binary;
using System.Text;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Formats.Gguf;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

namespace Maomi.LLM.JevEmbed.Tests;

internal static class NegativeSchema
{
    internal static void Run(string original,JevEmbedSpec spec,ModelLoader loader,bool learnedOnly=false)
    {
        var descriptor=loader.Inspect(original); var document=descriptor.Document!;
        string directory=Path.Combine(Path.GetTempPath(),"maomi-jevembed-negative-"+Guid.NewGuid().ToString("N")); Directory.CreateDirectory(directory);
        string scratch=Path.Combine(directory,"corrupted.gguf");
        try
        {
            using(var source=File.OpenRead(original))
            using(var target=new FileStream(scratch,FileMode.CreateNew,FileAccess.ReadWrite,FileShare.None))
            {
                Program.Require(document.DataOffset<=1024*1024,"Unexpected header size.");
                byte[] header=new byte[(int)document.DataOffset]; source.ReadExactly(header); target.Write(header); target.SetLength(source.Length);
                // Learned bytes are never mapped/used by these rejection tests. Copy only small constants.
                byte[] copy=new byte[65536];
                foreach(var tensor in document.Tensors.Where(t=>t.Name is "maomi.tokenizer" or "rope.cos" or "rope.sin"))
                {
                    long offset=checked((long)(document.DataOffset+tensor.RelativeOffset)); source.Position=offset; target.Position=offset;
                    long remaining=checked((long)tensor.ByteLength!.Value);
                    while(remaining>0) { int n=(int)Math.Min(copy.Length,remaining); source.ReadExactly(copy.AsSpan(0,n)); target.Write(copy,0,n); remaining-=n; }
                }
            }
            if (learnedOnly)
            {
                // The header and constants still match, but all learned tensors are zero.
                Rejected(loader, scratch, EngineError.InvalidModelSchema);
                return;
            }
            byte[] profile=Encoding.UTF8.GetBytes(spec.Profile); long profileOffset=FindInHeader(scratch,(int)document.DataOffset,profile);
            byte originalByte=ReadByte(scratch,profileOffset); WriteByte(scratch,profileOffset,(byte)'x');
            Rejected(loader,scratch,EngineError.UnsupportedProfile); WriteByte(scratch,profileOffset,originalByte);
            byte[] hiddenConfig=Encoding.UTF8.GetBytes("\"hidden_size\":"+spec.Hidden);
            long configOffset=FindBytes(scratch,(int)document.DataOffset,hiddenConfig)+hiddenConfig.Length-1;
            byte configByte=ReadByte(scratch,configOffset); WriteByte(scratch,configOffset,(byte)'7');
            Rejected(loader,scratch,EngineError.InvalidModelSchema); WriteByte(scratch,configOffset,configByte);
            var first=document.Tensors[0];
            long typeOffset=checked((long)first.DirectoryOffset+8+Encoding.UTF8.GetByteCount(first.Name)+4+first.Dimensions.Count*8);
            byte[] type=new byte[4]; using(var stream=File.OpenRead(scratch)) { stream.Position=typeOffset; stream.ReadExactly(type); }
            using(var stream=File.Open(scratch,FileMode.Open,FileAccess.Write)) { stream.Position=typeOffset; Span<byte> changed=stackalloc byte[4]; BinaryPrimitives.WriteUInt32LittleEndian(changed,1); stream.Write(changed); }
            Rejected(loader,scratch,EngineError.InvalidModelSchema);
            using(var stream=File.Open(scratch,FileMode.Open,FileAccess.Write)) { stream.Position=typeOffset; stream.Write(type); }
            var embedding=document.Tensors.Single(t=>t.Name=="embed_tokens.weight");
            long dimensionOffset=checked((long)embedding.DirectoryOffset+8+Encoding.UTF8.GetByteCount(embedding.Name)+4);
            byte[] dimensions=new byte[16]; using(var stream=File.OpenRead(scratch)) { stream.Position=dimensionOffset; stream.ReadExactly(dimensions); }
            using(var stream=File.Open(scratch,FileMode.Open,FileAccess.Write)) { stream.Position=dimensionOffset; stream.Write(dimensions.AsSpan(8,8)); stream.Write(dimensions.AsSpan(0,8)); }
            Rejected(loader,scratch,EngineError.InvalidModelSchema);
            using(var stream=File.Open(scratch,FileMode.Open,FileAccess.Write)) { stream.Position=dimensionOffset; stream.Write(dimensions); }
            foreach(string name in new[] { "maomi.tokenizer","rope.cos","rope.sin" })
            {
                var tensor=document.Tensors.Single(t=>t.Name==name); long offset=checked((long)(document.DataOffset+tensor.RelativeOffset)); byte before=ReadByte(scratch,offset); WriteByte(scratch,offset,(byte)(before^1));
                Rejected(loader,scratch,EngineError.InvalidModelSchema); WriteByte(scratch,offset,before);
            }
        }
        finally { if(File.Exists(scratch)) File.Delete(scratch); Directory.Delete(directory); }
        Program.Require(loader.Budget.ReservedBytes==0&&loader.Budget.ActiveSessions==0,"Negative schema test leaked resources.");
    }
    private static void Rejected(ModelLoader loader,string path,EngineError code)
    {
        var descriptor=loader.Inspect(path); Program.Require(descriptor.Capability.Compute!=SupportStatus.Supported&&descriptor.Capability.Issues.Any(x=>x.Code==code),"Corrupt profile/constant accepted or wrong diagnostic: "+string.Join(';',descriptor.Capability.Issues.Select(x=>x.Code+":"+x.ObjectName)));
        Program.Engine(code,()=>loader.Load(path).Dispose()); Program.Require(loader.Budget.ReservedBytes==0&&loader.Budget.ActiveSessions==0,"Rejected load leaked resources.");
    }
    private static long FindInHeader(string path,int bytes,byte[] needle)
    {
        byte[] header=new byte[bytes]; using(var stream=File.OpenRead(path)) stream.ReadExactly(header);
        // general.name and maomi.profile both contain this text; choose the occurrence after maomi.profile key.
        int key=header.AsSpan().IndexOf("maomi.profile"u8); Program.Require(key>=0,"Profile key missing."); int value=header.AsSpan(key+13).IndexOf(needle); Program.Require(value>=0,"Profile text missing."); return key+13+value;
    }
    private static long FindBytes(string path,int bytes,byte[] needle)
    {
        byte[] header=new byte[bytes]; using(var stream=File.OpenRead(path)) stream.ReadExactly(header);
        int index=header.AsSpan().IndexOf(needle); Program.Require(index>=0,"Frozen config field missing."); return index;
    }
    private static byte ReadByte(string path,long offset) { using var stream=File.OpenRead(path); stream.Position=offset; int value=stream.ReadByte(); if(value<0) throw new EndOfStreamException(); return (byte)value; }
    private static void WriteByte(string path,long offset,byte value) { using var stream=File.Open(path,FileMode.Open,FileAccess.Write); stream.Position=offset; stream.WriteByte(value); }
}
