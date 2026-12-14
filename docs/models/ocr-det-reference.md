# PP-OCRv4 Detection 冻结实现契约（P5，尚未实现）

当前闭合图与后续 detector 实现归 `Maomi.LLM.Runtime.Ocr.PpOcrV4`，公共 Ocr 只保留契约。拆包后两个原始尺寸的概率/mask 门仍通过，但公开 detector/DB/page 未激活；见 PP4 系列资格（本地资料）。下文冻结输入、source/oracle SHA 和门槛不变。

本文限定真实 PP-OCRv4 DB 检测器的固定 C# 执行与几何契约；不是已支持或自然文档精度声明。共用来源与图像边界详见 [Recognition合同](ocr-rec-reference.md) 和 离线研究合同（本地资料）。生产仅C# BCL；原ONNX与ORT均为离线参考。

## 固定资产与版本

[SWHL/RapidOCR](https://huggingface.co/SWHL/RapidOCR/tree/1cfba2e90fc938db55889873735088de210cc173/PP-OCRv4)，revision=`1cfba2e90fc938db55889873735088de210cc173`，模型卡Apache-2.0，来源PaddleOCR。独立RapidOCR1.3.25 wheel模型SHA相同。分发保留模型卡、RapidOCR/PaddleOCR Apache通知及其来源记录 sources.jsonl（本地资料）；没有扩大声明训练语料的权利。RapidOCR许可commit=`c4aa417d73cbf3f64fba9f03ab04f2416757624b`；PaddleOCR许可commit=`5cf92330404ea5860077b488557bdce2268e980e`。

| 文件/标识 | 字节 | SHA-256 |
| --- | ---: | --- |
| `artifacts/models/ocr/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx` | 4,745,517 | `d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9` |
| `artifacts/model-research/ocr/det320-static.onnx` | 4,735,477 | `c4cae5448ebc968c16f7f372283b5fc28c32b1b4fdea1571e19943c613859d50` |
| `artifacts/model-research/ocr/det640-static.onnx` | 4,735,559 | `d4a91e8989784267ac633d38a90dc4262334cbbe1111b6338897629e03c2eff1` |
| `artifacts/models/gguf/det320-f32.gguf` | 4,924,000 | `2fdd3a1272b98c4032e61a59f315bd81c04888e0874f81b00a3862e30f982b5c` |
| `artifacts/models/gguf/det640-f32.gguf` | 4,924,160 | `c7d6b88718477de911c3cc83cc403627811778809219d3a6dabab65e90df3fd4` |
| `ocr/det320-static-plan.json` | 209,711 | `f523b36a1e54d1150f7444fb221188def50cfc20849b7baa762340af82f304b3` |
| `ocr/det640-static-plan.json` | 209,875 | `8f700c9b68cab834889b3b3a228d444925fb69b80bddf01e36fdca2727f30c5f` |

两个plan路径相对 `artifacts/model-research/`。architecture=`maomippocrv4`，profile分别=`maomi.ppocrv4.det320.f32.v1` / `maomi.ppocrv4.det640.f32.v1`。实际无maomi.schema_version，确切profile+plan hash冻结v1；禁止改变profile仍重用旧版本。`maomi.source_sha256` 对静态ONNX；`maomi.execution_plan_sha256` 对完整原plan UTF8字节；metadata中JSON必须实算SHA且命中白名单，再按唯一节点 schema 绑定。常量203个F32数组逐bit回读一致；整数仍为精确JSON整数，schema与维度不能通过float读取。

每个plan297节点：Conv62、Add87、Clip24、Mul58、Div24、GlobalAveragePool10、Relu12、HardSigmoid10、Resize6、Concat1、ConvTranspose2、Sigmoid1。NCHW，Conv权重OIHW，depthwise由group给定；ConvTranspose权重IOHW、kernel2/stride2/pads0；Resize nearest/asymmetric/floor，不能擅改half_pixel或bilinear。output=`[1,1,S,S]` sigmoid概率。校验拒绝未知属性、重复输出、动态尺寸、非白名单op/domain或更改拓扑；不引入通用ONNX reader/interpreter。

### Package E 表示修正（旧资产保持原样）

实际严格 Runtime reader 发现上述两个旧 v1 GGUF 均含 `t137` physical F32 extent `[0]`，因此 Format=Invalid。逻辑空 ROI 有效不代表 GGUF 零物理维有效；旧文件和历史342项清单保持不变，reader不放宽。

新增 `det320-f32-v2.gguf`（4,924,128B，SHA `322b0c2258183b46d3ce9425c082e0a87206a69c20ee10f635800961db6716a3`）及 `det640-f32-v2.gguf`（4,924,288B，SHA `25ff5824f2645e3a4f44338a9b3cfbb6a93ec064651f58ae87390e3089ab3a49`），metadata profile为对应`.f32.v2`，UInt32 `maomi.schema_version=2`。仅 `p2o.helper.constant.141` 迁移为 exact typed-empty metadata/F32 logical `[0]`，不写物理 tensor。剩余202个非空F32、短名、布局和原始plan UTF8完全不变；plan内部v1标识保留计算契约，外部v2版本化常量表示。

稳定导出、独立逐bit读回、新清单和依赖路线见 [离线入口](../../tools/model-export/OCR-DET-V2-OFFLINE.md)。GlobalAveragePool 的空间归约按F32逐次加法顺序执行；独立中间层诊断证明改为double会超出原概率门槛。Package E仅验证原生闭图张量执行；公共图像API、DB几何和页面识别仍未启用，状态见 验证报告（本地资料）。

## 输入/预处理与坐标

推荐先实施S320；S640作为另一个精确静态profile，不能用运行参数把320plan扩成640。公共Gray8/RGB24的显式width/height/stride、padding跳过、非法尺寸/溢出/长度拒绝规则与 [rec](ocr-rec-reference.md) 相同：拟冻结单边≤4096、有效跨度≤16MiB；调用同步持有输入，边界RGB，模型BGR。无旋转/alpha/EXIF。

方图直接OpenCV INTER_LINEAR缩放到S×S。一般页先保持原尺寸，右/下补白RGB255成正方形，再缩放；实现可数学等价采样虚拟padding，不必分配4096²RGB中间图。记squareSide=max(width,height)、scale=S/squareSide；逆变换坐标先除scale，再裁到原图边界。左/上不补边，不移动原点。非正方形场景必须有几何单测，但真实质量参考只有640×640方图，不能声称已验证一般页精度。

BGR各通道按 `(pixel/255-[.485,.456,.406])/[.229,.224,.225]` 归一，F32 NCHW。不要采用新版RapidOCR检测器的.5/.5归一。原始resize byte须匹配冻结数组；float预处理abs≤1e-6。

## DB后处理与结果

严格对齐固定 `source/rapidocr-1.3.25/rapidocr_onnxruntime/ch_ppocr_det/utils.py` 中DBPostProcess行为（以实际源码路径检索定位类，不能使用最新版）：threshold=.3、box_thresh=.5、max_candidates=1000、min_size=3、score_mode=fast、unclip_ratio=1.5、无dilation。

用8连通、RETR_LIST、CHAIN_APPROX_SIMPLE提取轮廓；取最小面积四边形，短边<3拒绝；对四边形内概率取均值，<.5拒绝；按 `distance=area*1.5/perimeter` round-join向外offset，再取min-area矩形，短边<5拒绝；按固定实现舍入/缩放/边界裁切，最终四点排序和过滤也对齐。几何实现须包含轮廓追踪、凸包、旋转卡尺或独立min-area搜索、polygon rasterization和round-join offset；轴对齐connected-component包围框不能充当此算法的parity。

拟实现 `LoadedModel.CreateOcrDetSession()` 与 `OcrDetSession.Run(in ImageView,CancellationToken)`；返回只读四点quadrilateral、score、对应原始width/height。像素几何中间结果只在已预留arena内；候选最多1000，超出按固定轮廓顺序取前1000，不能以无界List积累。图片尺寸资源上限与候选上限均在分配前检查。输出是caller-owned快照；Dispose/cancel/parallel Run沿用ModelSession语义。

## 独立参考与阈值

reference.json（本地资料）、reference.npz（本地资料）、raw manifest（本地资料） 冻结map、threshold mask、原始/static boxes与IoU；随机原/static概率max差：320约2.09e-7、640约2.38e-7；实际页约4.52e-5，boxes完全一致。simplification-verification.json（本地资料） 是静态化独立证据。

F32 C#所有概率abs≤1e-4；冻结样本threshold>.3 mask逐像素一致；同序boxes坐标完全一致，另记录匹配IoU，不能只比较width方向argmax。独立质量是两页、每页4行共8框、26/32px、第二页彩色文本；两个S均在IoU≥.5下precision=recall=1。彩色RGB24 reference不证明Gray8彩色页质量；六行rec CER3/56也不能推导端到端页面文字正确率。

acceptance-preregistered.json（本地资料） 数据集SHA=`36176c9ce1383497583117063b2ee3f326deba8658a477f49c06d75241a388df`。未来Q8 DBmap cosine≥.995、Q4≥.98、box recall下降≤.05；同时遵守rec新增CER门槛；未达标回退F32。量化门槛尚未实测，8框样本的一框丢失已是.125，不能用小样本平均掩盖不达标。

```powershell
Get-FileHash artifacts/models/gguf/det320-f32.gguf -Algorithm SHA256
Get-FileHash artifacts/models/gguf/det640-f32.gguf -Algorithm SHA256
& artifacts/model-research/venv/Scripts/python.exe artifacts/model-research/verify_exports.py
# P5注册suite后才执行；当前尚未实现：
dotnet run --project tests/Maomi.LLM.RealModel.Tests -c Release -- --suite ocr-det --assets artifacts/model-research --models artifacts/models
```

S640在这8框没有已证明的质量优势。liveness arena、CPU时延、实际OS RSS和长跑由实现与P7测量；不把Python工作集或推算数冒充512MiB通过。任务拆分见 计划（本地资料）。
