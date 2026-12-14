namespace Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

internal sealed partial class IndexTranslateTokenizer
{
    private readonly record struct Candidate(int Left,int Right,int LeftVersion,int RightVersion,int Output);
    private void AppendBpe(string word,List<int> result,CancellationToken ct)
    {
        int length=word.Length;if(length==0)return;
        int[] ids=new int[length],next=new int[length],previous=new int[length],version=new int[length];
        for(int i=0;i<length;i++){ct.ThrowIfCancellationRequested();ids[i]=_byteIds[_characterBytes[word[i]]];previous[i]=i-1;next[i]=i+1;}
        next[length-1]=-1;
        var queue=new PriorityQueue<Candidate,(int Rank,int Left)>();
        void Enqueue(int left)
        {
            if(left<0||next[left]<0)return;int right=next[left];
            if(_merges.TryGetValue(Pair(ids[left],ids[right]),out var merge))queue.Enqueue(new(left,right,version[left],version[right],merge.Output),(merge.Rank,left));
        }
        for(int i=0;i<length-1;i++)Enqueue(i);
        while(queue.TryDequeue(out var c,out _))
        {
            ct.ThrowIfCancellationRequested();int left=c.Left,right=c.Right;
            if(next[left]!=right||version[left]!=c.LeftVersion||version[right]!=c.RightVersion)continue;
            ids[left]=c.Output;version[left]++;version[right]++;next[left]=next[right];if(next[left]>=0)previous[next[left]]=left;
            Enqueue(previous[left]);Enqueue(left);
        }
        for(int i=0;i>=0;i=next[i]){ct.ThrowIfCancellationRequested();result.Add(ids[i]);}
    }
}
