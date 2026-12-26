using Maomi.LLM.Runtime.Models.Translation.M2M100;

namespace Maomi.LLM.Runtime.Models;

internal sealed partial class DecoderBatch
{
    private const int HiddenSize = M2M100Profile.HiddenSize;
    private const int MaximumNewTokens = M2M100Profile.MaximumNewTokens;
    private const int AttentionHeads = M2M100Profile.AttentionHeads;
    private const int HeadWidth = M2M100Profile.HeadWidth;
}
