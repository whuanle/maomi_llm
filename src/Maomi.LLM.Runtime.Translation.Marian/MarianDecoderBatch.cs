using Maomi.LLM.Runtime.Models.Translation.Marian;

namespace Maomi.LLM.Runtime.Models;

internal sealed partial class DecoderBatch
{
    private const int HiddenSize = MarianVocabularyBatch.HiddenSize;
    private const int MaximumNewTokens = 160;
    private const int AttentionHeads = 8;
    private const int HeadWidth = HiddenSize / AttentionHeads;
}
