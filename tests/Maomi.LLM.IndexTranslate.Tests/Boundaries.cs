using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

static partial class Suite
{
    private static void CodecBounds(IndexTranslateTokenizer tok)
    {
        foreach(int count in new[]{1,160})Check.Equal(count,tok.Prepare("Hello",maximumNewTokens:count).MaximumNewTokens,"max new boundary");
        foreach(int count in new[]{-1,0,161,int.MaxValue})Check.Throws<ArgumentOutOfRangeException>(()=>tok.Prepare("Hello",maximumNewTokens:count),"max new rejected");
        foreach(string bad in new[]{"\ud800","\udfff","a\ud800b","\udfff\ud800"})
        {
            Check.Throws<ArgumentException>(()=>tok.Encode(bad),"invalid source scalar");
            Check.Throws<ArgumentException>(()=>tok.Prepare(bad),"invalid prompt scalar");
            Check.Throws<ArgumentException>(()=>tok.Prepare("Hello",bad,"zh"),"invalid source language scalar");
            Check.Throws<ArgumentException>(()=>tok.Prepare("Hello","en",bad),"invalid target language scalar");
        }
        foreach(string bad in new[]{"eſ","İD"," zh","zh ","unknown","Chinese",""})Check.Throws<Exception>(()=>tok.Prepare("Hello","en",bad),"unsupported target "+bad);
        foreach(string bad in new[]{"English"," en","en ","eſ","İD"})Check.Throws<Exception>(()=>tok.Prepare("Hello",bad),"unsupported source "+bad);
        foreach(string? optional in new string?[]{null,"","auto","AUTO"})Check.Sequence(tok.Prepare("Hello",null).PromptIds,tok.Prepare("Hello",optional).PromptIds,"optional source");
        Check.Throws<ArgumentException>(()=>tok.Prepare("\x1c\x1d\x1e\x1f \r\n\t"),"blank");
        Check.ThrowsEngine(EngineError.InputLimitExceeded,()=>tok.Prepare(new string('\x1c',65532)+"Hello"),"raw65537 before strip");
        Check.Throws<ArgumentOutOfRangeException>(()=>tok.Decode([-1]),"negative ID");
        Check.Throws<ArgumentOutOfRangeException>(()=>tok.Decode([248320]),"upper invalid ID");
        using var canceled=new CancellationTokenSource();canceled.Cancel();
        Check.Throws<OperationCanceledException>(()=>tok.Decode([],ct:canceled.Token),"empty decode cancellation");
        Check.Throws<OperationCanceledException>(()=>tok.Encode("",canceled.Token),"empty encode cancellation");
        Check.Throws<OperationCanceledException>(()=>tok.Normalize("",canceled.Token),"empty normalize cancellation");
        Check.Throws<OperationCanceledException>(()=>tok.Prepare("",ct:canceled.Token),"empty prepare cancellation");
        Check.Throws<OperationCanceledException>(()=>tok.Cleanup("",canceled.Token),"empty cleanup cancellation");
        string witness=string.Concat(Enumerable.Repeat(char.ConvertFromUtf32(0x1d1c0),16384));
        Check.Equal(65536,Encoding.UTF8.GetByteCount(witness),"NFC raw witness");
        Check.Equal(196608,Encoding.UTF8.GetByteCount(tok.Normalize(witness)),"exact maximum NFC bytes;262144 guard unreachable under raw policy");
        // The lower-level guard itself is exercised directly, without pretending this source
        // can pass the stricter 65536-byte public raw policy.
        IndexTranslateTokenizer.CheckUnicodeAndBytes(new string('a',262144),262144,default);
        Check.ThrowsEngine(EngineError.InputLimitExceeded,()=>IndexTranslateTokenizer.CheckUnicodeAndBytes(new string('a',262145),262144,default),"normalized guard helper only");
        Check.Equal(247587,tok.MergeCount,"unique BPE merges");
    }
    private static void Differentials(IndexTranslateTokenizer tok,string root)
    {
        string pin=Environment.GetEnvironmentVariable("MAOMI_INDEX_TOKENIZER_ORACLE_SHA")??throw new Exception("Oracle external SHA required");
        Identity(Path.Combine(root,"result.json"),pin);
        using var result=Read(root,"result.json");
        VerifyFile(Path.Combine(root,"fixtures.json"),result.RootElement.GetProperty("files").GetProperty("fixtures.json"));
        VerifyFile(Path.Combine(root,"prospective.json"),result.RootElement.GetProperty("files").GetProperty("prospective.json"));
        using var fixtures=Read(root,"fixtures.json");
        foreach(var f in fixtures.RootElement.GetProperty("encodes").EnumerateArray())Check.Sequence(Ids(f,"ids"),tok.Encode(Text(f,"text")),"new independent contextual source differential");
        foreach(var f in fixtures.RootElement.GetProperty("nfcCases").EnumerateArray())Check.Equal(Text(f,"normalized"),tok.Normalize(Text(f,"text")),"source NFC sequence differential");
        using var digest=IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        Span<byte> count=stackalloc byte[4];
        for(int scalar=0;scalar<0x110000;scalar++)
        {
            if(scalar is >=0xd800 and <=0xdfff)continue;
            byte[] bytes=Encoding.UTF8.GetBytes(tok.Normalize(char.ConvertFromUtf32(scalar)));
            BinaryPrimitives.WriteInt32LittleEndian(count,bytes.Length);digest.AppendData(count);digest.AppendData(bytes);
        }
        Check.Equal(Text(fixtures.RootElement,"nfcSingletonDigest"),Convert.ToHexStringLower(digest.GetHashAndReset()),"all1112064 native scalar NFC source differential");
        foreach(string n in new[]{"512","513"})
        {
            var f=fixtures.RootElement.GetProperty("boundary").GetProperty(n);
            if(n=="512")
            {
                var prepared=tok.Prepare(Text(f,"source"));Check.Sequence(Ids(f,"promptIds"),prepared.PromptIds,"exact512 complete source prompt");
                Check.Equal(512,prepared.InputCount,"exact512");Check.Equal(671,prepared.InputCount+prepared.MaximumNewTokens-1,"future max forwarded count");
            }
            else Check.ThrowsEngine(EngineError.InputLimitExceeded,()=>tok.Prepare(Text(f,"source")),"exact513 source-qualified full prompt rejected");
        }
        var raw=fixtures.RootElement.GetProperty("raw65536");
        var accepted=tok.Prepare(Text(raw,"source"));Check.Sequence(Ids(raw,"promptIds"),accepted.PromptIds,"raw65536 source-qualified trimmed prompt");
        Check.Equal(65536,Encoding.UTF8.GetByteCount(Text(raw,"source")),"raw exact source bytes");
        Console.WriteLine("PASS independently qualified NFC1112064 scalars,12060 sequences,2000 new contextual encodes,full512/513 and raw65536 boundaries");
    }
}
