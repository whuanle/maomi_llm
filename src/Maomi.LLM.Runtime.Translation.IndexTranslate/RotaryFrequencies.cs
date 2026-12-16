namespace Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

// Frozen FP32 frequencies from the reference rotary implementation, before sin/cos.
internal static class RotaryFrequencies
{
    internal static ReadOnlySpan<float> Default =>
    [
        1f, 0.604296386f, 0.365174145f, 0.220673397f, 0.133352146f, 0.0805842131f,
        0.0486967526f, 0.0294272732f, 0.0177827943f, 0.0107460786f, 0.00649381662f, 0.0039241896f,
        0.00237137382f, 0.00143301266f, 0.000865964335f, 0.000523299095f, 0.000316227786f, 0.0001910953f,
        0.000115478193f, 6.97830546e-05f, 4.21696532e-05f, 2.54829665e-05f, 1.53992642e-05f, 9.3057206e-06f,
        5.62341347e-06f, 3.39820826e-06f, 2.0535249e-06f, 1.24093776e-06f, 7.49894241e-07f, 4.53158378e-07f,
        2.73841977e-07f, 1.65481708e-07f,
    ];
}
