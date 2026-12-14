using System.Text;
using System.Text.Json;
using Maomi.LLM.Runtime.Models.Translation.Plamo;

static partial class Suite
{
    private static void DifferentialTests(PlamoTokenizer tokenizer, JsonElement differential)
    {
        int encoded = 0, decoded = 0;
        foreach (var row in differential.GetProperty("encoding").EnumerateArray())
        {
            string text = Text(row,"text");
            Check.Sequence(Ids(row,"ahoIds"),tokenizer.EncodeAho(text),"extra source scalar DP "+encoded);
            Check.Sequence(Ids(row,"effectiveIds"),tokenizer.Encode(text),"extra source effective HF "+encoded++);
        }
        foreach (var row in differential.GetProperty("decoding").EnumerateArray())
            Check.Equal(Text(row,"output"), tokenizer.Decode(Ids(row,"ids"),row.GetProperty("skip").GetBoolean(),row.GetProperty("spaces").GetBoolean()),"extra contextual source decode "+decoded++);
        Check.Equal(377,encoded,"source differential vector count");
        Check.Equal(3836,decoded,"source contextual calls");
        Console.WriteLine($"PASS {encoded} additional authenticated source encode vectors and {decoded} contextual decode calls");
    }

    private static void TokenizerTests(PlamoTokenizer tokenizer, JsonElement golden, JsonElement mixed, JsonElement predictions)
    {
        int fixtures = 0;
        foreach (var row in golden.GetProperty("fixtures").EnumerateArray())
        {
            string text = Text(row,"text"), label = "fixture " + fixtures++;
            Check.Equal(text, tokenizer.Normalize(text), label+" identity");
            Check.Equal(Text(row,"internalBoundaryText"), tokenizer.InternalBoundaryText(text), label+" boundaries");
            Check.Sequence(Ids(row,"ahoIds"), tokenizer.EncodeAho(text), label+" raw DP");
            Check.Sequence(Ids(row,"effectiveIds"), tokenizer.Encode(text), label+" effective HF");
        }
        Check.Equal(396, fixtures, "frozen DP fixtures");
        Check.Equal(5,golden.GetProperty("fixtures").EnumerateArray().Count(x=>x.GetProperty("ties").GetArrayLength()>0),"five frozen actual-vocabulary DP tie inputs");
        foreach (var row in golden.GetProperty("promptCases").EnumerateArray()) Prompt(row);
        Check.Equal(Text(golden,"omittedSourcePrompt"), tokenizer.Prepare("Hello", null,"ja").Prompt, "omitted source");
        int records = 0;
        foreach (var row in predictions.GetProperty("translations").EnumerateArray().Concat(predictions.GetProperty("multilingualParityOnly").EnumerateArray()).Append(predictions.GetProperty("forcedEosLimitOne")))
        {
            Prompt(row); Check.Equal(Text(row,"output"), tokenizer.Decode(Ids(row,"generatedTokenIds")), "complete source output "+records++);
        }
        Check.Equal(61, records, "all source output records");
        int cases = 0;
        foreach (var row in mixed.GetProperty("cases").EnumerateArray())
        {
            int[] ids = Ids(row,"ids"); bool skip = row.GetProperty("skipSpecialTokens").GetBoolean();
            Check.Equal(Text(row,"defaultOutput"), tokenizer.Decode(ids,skip), "mixed default "+cases);
            Check.Equal(Text(row,"explicitSpacesTrueOutput"), tokenizer.Decode(ids,skip,true), "mixed true "+cases);
            Check.Equal(Text(row,"explicitSpacesFalseOutput"), tokenizer.Decode(ids,skip,false), "mixed false "+cases++);
        }
        Check.Equal(1028, cases, "all corrected contextual fixtures");
        foreach (var row in golden.GetProperty("byteDecode").EnumerateArray()) Check.Equal(Text(row,"text"), tokenizer.Decode(Ids(row,"ids"),false), "byte group");
        foreach (var row in golden.GetProperty("controlDecode").EnumerateArray())
        {
            int id = row.GetProperty("id").GetInt32();
            Check.Equal(Text(row,"token"), tokenizer.Token(id), "token spelling");
            Check.Equal(Text(row,"keep"), tokenizer.Decode([id],false), "control keep");
            Check.Equal(Text(row,"skip"), tokenizer.Decode([id]), "control skip");
        }
        Check.Sequence(golden.GetProperty("pythonWhitespaceScalars").EnumerateArray().Select(x=>x.GetInt32()), Enumerable.Range(0,0x110000).Where(PlamoTokenizer.IsPythonWhitespace), "frozen Python whitespace inventory");
        foreach (int scalar in golden.GetProperty("pythonWhitespaceScalars").EnumerateArray().Select(x=>x.GetInt32())) Check.Throws<ArgumentException>(()=>tokenizer.Prepare(char.ConvertFromUtf32(scalar)), "Python blank");
        Check.Equal(53, tokenizer.Languages.Count, "language inventory");
        foreach (string language in tokenizer.Languages.Keys) { Check.Equal(language,tokenizer.Prepare("Hi",language,language).TargetLanguage,"all published codes"); }
        Check.Equal("ja-easy",tokenizer.Prepare("Hi","ja(easy)","ja(easy)").TargetLanguage,"Easy Japanese alias");
        Check.Equal("ja-easy",tokenizer.Prepare("Hi",null,"ja-easy").TargetLanguage,"Easy Japanese variant");
        foreach (string invalid in new[] { "auto", "EN", "", "zz" }) { Check.Throws<ArgumentException>(()=>tokenizer.Prepare("Hi",invalid),"bad source"); Check.Throws<ArgumentException>(()=>tokenizer.Prepare("Hi","en",invalid),"bad target"); }
        foreach (string invalid in new[] { "\ud800", "a\udfff", "\ud800a" }) { Check.Throws<EncoderFallbackException>(()=>tokenizer.Encode(invalid),"strict UTF16 encode"); Check.Throws<EncoderFallbackException>(()=>tokenizer.Prepare(invalid),"strict UTF16 prepare"); }
        foreach (int invalid in new[] { -1,107520 }) Check.Throws<ArgumentOutOfRangeException>(()=>tokenizer.Decode([invalid]),"invalid ID");
        Check.Throws<ArgumentException>(()=>tokenizer.Prepare(""),"empty");
        Check.Throws<ArgumentException>(()=>tokenizer.Prepare("x<|plamo:bad"),"reserved substring");
        Check.Throws<ArgumentOutOfRangeException>(()=>tokenizer.Prepare("hi",maxNewTokens:0),"limit zero");
        Check.Throws<ArgumentOutOfRangeException>(()=>tokenizer.Prepare("hi",maxNewTokens:161),"limit over");
        Check.Equal(1,tokenizer.Prepare("hi",maxNewTokens:1).MaxNewTokens,"limit one inclusive EOS");
        Check.Equal(160,tokenizer.Prepare("hi").MaxNewTokens,"limit 160");
        string rawExact = "a" + new string('\uee00',21845); // 65536 UTF8 bytes, boundaries disappear after DP.
        Check.Equal(65536,Encoding.UTF8.GetByteCount(rawExact),"raw exact");
        Check.Sequence(tokenizer.Prepare("a").SourceIds,tokenizer.Prepare(rawExact).SourceIds,"raw exactly accepted");
        Check.Throws<ArgumentException>(()=>tokenizer.Prepare(rawExact+"x"),"raw 65537");
        Check.Throws<ArgumentException>(()=>tokenizer.Encode(new string('a',262145)),"defensive normalized bound");
        string source = string.Concat(Enumerable.Repeat("a\uee00",489));
        int baseCount = tokenizer.Prepare("a").InputIds.Length - 1;
        source = string.Concat(Enumerable.Repeat("a\uee00",512-baseCount));
        Check.Equal(512,tokenizer.Prepare(source).InputIds.Length,"full prompt exactly512");
        Check.Throws<ArgumentException>(()=>tokenizer.Prepare(source+"a"),"full prompt513");
        Check.Sequence(tokenizer.Encode("a").Concat(tokenizer.Encode("b")),tokenizer.Encode("a\uee00b"),"literal boundary prevents merge");
        using var canceled = new CancellationTokenSource(); canceled.Cancel();
        Check.Throws<OperationCanceledException>(()=>tokenizer.Encode("Hi",canceled.Token),"encode cancellation");
        Check.Throws<OperationCanceledException>(()=>tokenizer.Prepare("Hi",ct:canceled.Token),"prepare cancellation");
        Console.WriteLine($"PASS {fixtures} DP/HF fixtures, {records} full prompts/source IDs/decoded outputs, {cases} mixed contextual fixtures, bytes/controls/languages/Unicode/bounds");

        void Prompt(JsonElement row)
        {
            var prepared = tokenizer.Prepare(Text(row,"source"),row.GetProperty("sourceLanguage").GetString(),Text(row,"targetLanguage"));
            Check.Equal(Text(row,"prompt"),prepared.Prompt,"full PFML");
            Check.Sequence(Ids(row,"sourceIds"),prepared.SourceIds,"raw source IDs");
            Check.Sequence(Ids(row,"promptIds"),prepared.InputIds,"full prompt IDs");
            Check.Equal(1,prepared.InputIds[0],"one BOS from full prompt");
        }
    }
}
