using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;

namespace Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

internal sealed record IndexTranslateEncodedInput(string Prompt,string StrippedSource,string NormalizedSource,int[] RawSourceIds,int[] SourceIds,int[] PromptIds,int MaximumNewTokens,int[] TemplateIds)
{
    internal int SourceTokenCount=>SourceIds.Length;
    internal int InputCount=>PromptIds.Length;
}

internal sealed partial class IndexTranslateTokenizer
{
    private readonly Dictionary<string,string> _languages=new(32,StringComparer.Ordinal);
    private readonly Dictionary<int,string> _languageLower=new();
    private readonly HashSet<int> _pythonWhitespace=new();
    // The authenticated complete template is owned here. The bounded single-user specialization
    // below is source-qualified by whole prompt IDs; generalized Jinja execution is excluded.
    private string _template=string.Empty;
    private void InitializePrompt(Dictionary<string,byte[]> auxiliary,JsonElement caseMaps,CancellationToken ct)
    {
        using var languages=JsonDocument.Parse(auxiliary["maomi.languages_json"]);
        foreach(var language in languages.RootElement.EnumerateObject())
        {ct.ThrowIfCancellationRequested();_languages.Add(language.Name,language.Value.GetString()!);}
        foreach(var map in caseMaps.GetProperty("languageLowerToAscii").EnumerateObject())
        {ct.ThrowIfCancellationRequested();_languageLower.Add(int.Parse(map.Name,CultureInfo.InvariantCulture),map.Value.GetString()!);}
        foreach(int scalar in MemoryMarshal.Cast<byte,int>(auxiliary["maomi.python_whitespace_i32"])) _pythonWhitespace.Add(scalar);
        _template=Encoding.UTF8.GetString(auxiliary["maomi.prompt_template_utf8"]);
        ct.ThrowIfCancellationRequested();
    }
    private string Language(string? code,bool optional,CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        if(code is null){if(optional)return string.Empty;throw new ArgumentException("A supported target language is required.",nameof(code));}
        CheckUnicodeAndBytes(code,65536,ct);
        if(optional && code.Length==0)return string.Empty;
        var lower=new StringBuilder(code.Length);
        foreach(var scalar in code.EnumerateRunes())
        {
            ct.ThrowIfCancellationRequested();
            if(!_languageLower.TryGetValue(scalar.Value,out string? ascii))throw new EngineException(EngineError.UnsupportedProfile,"Unsupported language code.","language");
            lower.Append(ascii);
        }
        string normalized=lower.ToString();
        if(optional && normalized=="auto")return string.Empty;
        if(!_languages.TryGetValue(normalized,out string? name))throw new EngineException(EngineError.UnsupportedProfile,"Unsupported language code.","language");
        return name;
    }
    internal string PythonStrip(string text,CancellationToken ct=default)
    {
        ct.ThrowIfCancellationRequested();int start=0,end=text.Length;
        while(start<end){ct.ThrowIfCancellationRequested();var r=Rune.GetRuneAt(text,start);if(!_pythonWhitespace.Contains(r.Value))break;start+=r.Utf16SequenceLength;}
        while(end>start){ct.ThrowIfCancellationRequested();int at=end-1;if(char.IsLowSurrogate(text[at]))at--;var r=Rune.GetRuneAt(text,at);if(!_pythonWhitespace.Contains(r.Value))break;end=at;}
        ct.ThrowIfCancellationRequested();return text[start..end];
    }
    internal IndexTranslateEncodedInput Prepare(string source,string? sourceLanguage="en",string targetLanguage="zh",int maximumNewTokens=160,CancellationToken ct=default)
    {
        ct.ThrowIfCancellationRequested();
        if(maximumNewTokens is <1 or >160)throw new ArgumentOutOfRangeException(nameof(maximumNewTokens));
        // Check the untrimmed UTF8 bytes first, including invalid surrogates in outer whitespace.
        CheckUnicodeAndBytes(source,IndexTranslateProfile.MaximumRawBytes,ct);
        string from=Language(sourceLanguage,true,ct),to=Language(targetLanguage,false,ct);
        string stripped=PythonStrip(source,ct);
        if(stripped.Length==0)throw new ArgumentException("Blank source.",nameof(source));
        string normalized=Normalize(source,ct);
        int[] raw=EncodeCore(source,ct),ids=EncodeCore(stripped,ct);
        string prefix="<|im_start|>user\n请将以下"+from+"文本翻译为"+to+"，直接输出翻译结果，不要进行任何解释。\n\n";
        string prompt=prefix+stripped+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        CheckUnicodeAndBytes(prompt,IndexTranslateProfile.MaximumNormalizedBytes,ct);
        int[] promptIds=EncodeCore(prompt,ct);
        if(promptIds.Length>512)throw new EngineException(EngineError.InputLimitExceeded,"The complete formatted prompt exceeds 512 tokens.","prompt");
        ct.ThrowIfCancellationRequested();return new(prompt,stripped,normalized,raw,ids,promptIds,maximumNewTokens,EncodeCore(prefix,ct));
    }
    internal string Cleanup(string decoded,CancellationToken ct=default)
    {
        CheckUnicodeAndBytes(decoded,int.MaxValue,ct);
        int at=decoded.IndexOf("</think>",StringComparison.Ordinal);
        string value=PythonStrip(at>=0?decoded[(at+8)..]:decoded,ct);
        if(value.StartsWith("<think>",StringComparison.Ordinal))value=value[7..];
        return PythonStrip(value,ct);
    }
}
