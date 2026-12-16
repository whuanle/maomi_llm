using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.Bge;
using Maomi.LLM.Runtime.Models.Embedding.E5;
using Maomi.LLM.Runtime.Models.Embedding.Granite;
using Maomi.LLM.Runtime.Models.Embedding.Gte;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;
using Maomi.LLM.Runtime.Models.Embedding.MiniLM;
using Maomi.LLM.Runtime.Models.Embedding.MpNet;
using Maomi.LLM.Runtime.Models.Embedding.MultilingualE5;
using Maomi.LLM.Runtime.Models.Embedding.MultilingualMiniLM;
using Maomi.LLM.Runtime.Models.Embedding.Nomic;

internal sealed class Retrieval(EmbeddingModel model, string id)
{
    internal static EmbeddingModel Open(string id, string path) => id switch
    {
        "bge-small-en-v1.5" or "bge-small-zh-v1.5" => BgeEmbeddingRuntime.Load(path),
        "e5-small-v2" => E5EmbeddingRuntime.Load(path),
        "granite-embedding-small-english-r2" => GraniteEmbeddingRuntime.Load(path),
        "gte-small" => GteEmbeddingRuntime.Load(path),
        "jevembed-kalm-mini" or "jevembed-qwen3-0.6b" => JevEmbedRuntime.Load(path),
        "minilm-l6-v2" => MiniLmEmbeddingRuntime.Load(path),
        "all-mpnet-base-v2" => MpNetEmbeddingRuntime.Load(path),
        "multilingual-e5-small" => MultilingualE5EmbeddingRuntime.Load(path),
        "nomic-embed-text-v1.5" => NomicEmbeddingRuntime.Load(path),
        _ when id.StartsWith("paraphrase-multilingual-") => MultilingualMiniLMEmbeddingRuntime.Load(path),
        _ => throw new NotSupportedException(id)
    };

    private static readonly (string en, string doc, string zh, string passage)[] Pairs = [
        ("How can I reset my password?", "Use the forgotten credentials link at sign-in.", "忘了密码怎么找回？","在登录页面选择重置口令，按邮件提示操作。"),
        ("I lost my phone and cannot get the code.", "Use a recovery key to bypass two-factor authentication.","手机丢了，收不到验证码。","使用备用恢复码完成双重认证。"),
        ("Why did my card get charged twice?", "Duplicate payments will be refunded automatically.", "银行卡怎么扣了两次款？","重复支付的款项会自动退回。"),
        ("Where is my tax receipt?", "Download the invoice in the billing history.", "哪里能开报销凭证？","在账单历史中下载电子发票。"),
        ("How can I stop future charges?", "Disable automatic renewal under subscription settings.", "不想下个月再扣钱了。","在订阅设置中关闭自动续费。"),
        ("Can I get my money back after a return?", "A refund is issued once the warehouse receives the parcel.", "货退了钱什么时候回来？","仓库签收退件后将安排退款。"),
        ("The parcel has not arrived.", "Track delivery using the carrier link in your order.", "快递一直没到怎么办？","打开订单详情里的物流链接查询包裹进度。"),
        ("I moved before the order was sent.", "Edit the shipping address before dispatch.", "刚搬家，订单还没发货。","出库前可以修改收件地址。"),
        ("How do I change my login email?", "Update the account email in personal settings.", "登录邮箱需要更换。","进入个人设置修改账户绑定的电子信箱。"),
        ("My colleague needs access.", "Invite additional team members in the admin console.", "同事也想用这个系统。","管理员可以在后台邀请其他团队成员。"),
        ("The upload failed for a large video.", "Attachments must be smaller than 25 MB.", "视频太大传不上去。","单个附件的体积不能超过 25 MB。"),
        ("Can I take a copy of all my files?", "Export your data as an archive in privacy settings.", "能一次性把所有文件带走吗？","在隐私设置里导出个人数据压缩包。")];

    private IReadOnlyList<float> Embed(string input, bool query) => model.Embed((id switch
    {
        "e5-small-v2" or "multilingual-e5-small" => query ? "query: " : "passage: ",
        "nomic-embed-text-v1.5" => query ? "search_query: " : "search_document: ",
        "bge-small-en-v1.5" when query => "Represent this sentence for searching relevant passages: ",
        "bge-small-zh-v1.5" when query => "为这个句子生成表示以用于检索相关文章：",
        _ => ""
    }) + input);

    internal IReadOnlyList<float> Query() => Embed(Pairs[0].en,true);
    internal object Check(IReadOnlyList<float> first)
    {
        int[] Run(bool zh)
        {
            var docs = Pairs.Select(p => Embed(zh ? p.passage : p.doc,false)).ToArray();
            return Pairs.Select((p,i) =>
            {
                var q = Embed(zh ? p.zh : p.en,true);
                var scores = docs.Select(d => Cosine(q,d)).ToArray();
                // Count ties for first as misses to avoid rewarding collapsed encoders.
                return scores[i] > scores.Where((_,j) => j != i).Max() ? i : -1;
            }).ToArray();
        }
        return new { dimensions = first.Count, en = Run(false), zh = Run(true) };
    }
    private static double Cosine(IReadOnlyList<float> a,IReadOnlyList<float> b)
    {
        double dot=0,left=0,right=0;
        for(int i=0;i<a.Count;i++) { double x=a[i],y=b[i]; dot+=x*y; left+=x*x; right+=y*y; }
        return dot/Math.Sqrt(left*right);
    }
}
