using System.Collections;

namespace Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

/// <summary>Owned immutable IDs; no mutable array, collection SyncRoot or model memory is exposed.</summary>
public sealed class IndexTranslateTokenIds : IReadOnlyList<int>
{
    private readonly int[] _ids;
    internal IndexTranslateTokenIds(int[] ownedIds)=>_ids=ownedIds;
    public int Count=>_ids.Length;
    public int this[int index]=>_ids[index];
    public IEnumerator<int> GetEnumerator(){for(int i=0;i<_ids.Length;i++)yield return _ids[i];}
    IEnumerator IEnumerable.GetEnumerator()=>GetEnumerator();
    public int[] ToArray()=>(int[])_ids.Clone();
}

/// <summary>A single independent translation request prepared without running a neural network.</summary>
public sealed class IndexTranslatePreparedInput
{
    internal IndexTranslatePreparedInput(IndexTranslateEncodedInput input)
    {
        Prompt=input.Prompt;StrippedSource=input.StrippedSource;NormalizedSource=input.NormalizedSource;
        RawSourceIds=new(input.RawSourceIds);SourceIds=new(input.SourceIds);PromptIds=new(input.PromptIds);MaximumNewTokens=input.MaximumNewTokens;
    }
    public string Prompt{get;}
    public string StrippedSource{get;}
    public string NormalizedSource{get;}
    public IndexTranslateTokenIds RawSourceIds{get;}
    public IndexTranslateTokenIds SourceIds{get;}
    public IndexTranslateTokenIds PromptIds{get;}
    public int SourceTokenCount=>SourceIds.Count;
    public int InputTokenCount=>PromptIds.Count;
    public int MaximumNewTokens{get;}
    public int MaximumWholeTokens=>InputTokenCount+MaximumNewTokens;
    public int MaximumForwardedTokens=>MaximumWholeTokens-1;
}

/// <summary>Public source-stage codec for a model loaded with IndexTranslateRuntime.Adapter.
/// Codec snapshots survive model disposal. This API does not generate translations.</summary>
public static class IndexTranslateCodec
{
    public static IndexTranslatePreparedInput Prepare(LoadedModel model,string text,string? sourceLanguage="en",string targetLanguage="zh",int maximumNewTokens=160,CancellationToken cancellationToken=default)
    {
        ArgumentNullException.ThrowIfNull(model);cancellationToken.ThrowIfCancellationRequested();using var lease=model.AcquireSessionLease(IndexTranslateRuntime.Instance);
        IndexTranslatePreparedInput? result=null;
        lease.WithConstants((constants,_)=>result=new(constants.Tokenizer.Prepare(text,sourceLanguage,targetLanguage,maximumNewTokens,cancellationToken)),0);
        return result!;
    }
    public static IndexTranslateTokenIds Encode(LoadedModel model,string text,CancellationToken cancellationToken=default)
    {
        ArgumentNullException.ThrowIfNull(model);cancellationToken.ThrowIfCancellationRequested();using var lease=model.AcquireSessionLease(IndexTranslateRuntime.Instance);
        IndexTranslateTokenIds? result=null;lease.WithConstants((constants,_)=>result=new(constants.Tokenizer.Encode(text,cancellationToken)),0);return result!;
    }
    public static string Decode(LoadedModel model,IReadOnlyList<int> ids,bool skipSpecialTokens=true,CancellationToken cancellationToken=default)
    {
        ArgumentNullException.ThrowIfNull(model);ArgumentNullException.ThrowIfNull(ids);cancellationToken.ThrowIfCancellationRequested();
        int[] snapshot=new int[ids.Count];for(int i=0;i<snapshot.Length;i++){cancellationToken.ThrowIfCancellationRequested();snapshot[i]=ids[i];}
        using var lease=model.AcquireSessionLease(IndexTranslateRuntime.Instance);string? result=null;
        lease.WithConstants((constants,_)=>result=constants.Tokenizer.Decode(snapshot,skipSpecialTokens,cancellationToken),0);return result!;
    }
    public static string CleanOutput(LoadedModel model,string decoded,CancellationToken cancellationToken=default)
    {
        ArgumentNullException.ThrowIfNull(model);cancellationToken.ThrowIfCancellationRequested();using var lease=model.AcquireSessionLease(IndexTranslateRuntime.Instance);string? result=null;
        lease.WithConstants((constants,_)=>result=constants.Tokenizer.Cleanup(decoded,cancellationToken),0);return result!;
    }
}
