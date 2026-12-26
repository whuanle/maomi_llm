using System.Text.Json.Serialization;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

namespace Maomi.LLM.Web;

public sealed record ApiError(string Message);

[JsonSourceGenerationOptions(System.Text.Json.JsonSerializerDefaults.Web)]
[JsonSerializable(typeof(ModelStatus[]))]
[JsonSerializable(typeof(ApiError))]
[JsonSerializable(typeof(EmbedRequest))]
[JsonSerializable(typeof(Embedding))]
[JsonSerializable(typeof(TranslateRequest))]
[JsonSerializable(typeof(TextResult))]
[JsonSerializable(typeof(ClassificationRequest))]
[JsonSerializable(typeof(Classification))]
[JsonSerializable(typeof(DecisionRequest))]
[JsonSerializable(typeof(Decision))]
[JsonSerializable(typeof(DecisionCapacity))]
[JsonSerializable(typeof(EmbeddingCapacity))]
// The OpenAPI generator resolves the binary upload request body through this context.
[JsonSerializable(typeof(Stream))]
[JsonSerializable(typeof(ImageRequest))]
[JsonSerializable(typeof(DocumentResult))]
[JsonSerializable(typeof(Line))]
[JsonSerializable(typeof(YoloDetectRequest))]
[JsonSerializable(typeof(YoloDetectionResponse))]
[JsonSerializable(typeof(PpOcrV6Box[]))]
[JsonSerializable(typeof(YoloVideoSourceConfigurationFile))]
[JsonSerializable(typeof(YoloVideoSourceConfiguration))]
[JsonSerializable(typeof(YoloVideoSourceConfiguration[]))]
[JsonSerializable(typeof(YoloVideoJobState))]
[JsonSerializable(typeof(YoloVideoWebError))]
[JsonSerializable(typeof(YoloVideoWebStatistics))]
[JsonSerializable(typeof(YoloVideoStreamJob))]
[JsonSerializable(typeof(YoloVideoStreamJob[]))]
[JsonSerializable(typeof(YoloVideoStreamStartRequest))]
[JsonSerializable(typeof(YoloVideoStreamListResponse))]
[JsonSerializable(typeof(YoloVideoSseFrameData))]
[JsonSerializable(typeof(YoloVideoSseStateData))]
[JsonSerializable(typeof(YoloVideoSseCompleteData))]
[JsonSerializable(typeof(YoloVideoSseErrorData))]
[JsonSerializable(typeof(YoloVideoNdjsonFrame))]
[JsonSerializable(typeof(YoloVideoNdjsonComplete))]
[JsonSerializable(typeof(YoloVideoNdjsonError))]
[JsonSerializable(typeof(Maomi.LLM.Runtime.Models.Vision.Yolo.YoloBox[]))]
internal partial class WebJson : JsonSerializerContext;
