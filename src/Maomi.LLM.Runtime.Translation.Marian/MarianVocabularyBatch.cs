namespace Maomi.LLM.Runtime.Models.Translation.Marian;

// The final column is padding. Affine checks it for finiteness before selection.
internal sealed class MarianVocabularyBatch() : VocabularyBatch(HiddenSize, Columns, Columns - 1)
{
    internal const int HiddenSize = 512;
    internal const int Columns = 65001;
    internal static readonly ulong Reservation = StorageBytes(HiddenSize, Columns);
    internal const int RequestBytes = 2560;
}
