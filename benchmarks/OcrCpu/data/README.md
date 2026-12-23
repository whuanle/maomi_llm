# OCR 输入与精度复算

[输入清单](inventory.csv)固定样本、划分、原始和实测尺寸、哈希及任务分组。原图、转录和实体字段只写入本地 `artifacts/ocr-cpu/data`。复算时始终按清单读取，禁止按图片目录遍历。下表中的数字依次为预热、调优和验收样本数。

| 清单 | 数量 | 用途 |
|---|---:|---|
| pages.jsonl | 5 / 10 / 100 | 整页和同像素检测。20 张中文表单、20 张扫描票据、20 张收据照片、20 张生成的稀疏界面和 20 张生成的超宽文本。包括一张空白页 |
| lines.jsonl | 10 / 95 / 1000 | 450 个 XFUND 字段、410 个 SROIE 文本框、100 个 CORD 字段和 40 个生成裁剪。均为 RGB PNG |
| detection.jsonl | 3 / 5 / 100 | 独立扫描票据，5,589 个人工标注框。保留原始 JPEG，与主集的原图哈希不重叠 |
| mobile.jsonl | 3 / 2 / 20 | Real5 歪斜、曲面、屏摄、光照、扫描各 4 张。只测性能，无对齐的行框 |
| edges.jsonl | 1 / 0 / 13 | 单像素、极端长宽比、EXIF 1/3/6/8、空文件、截断、宽高和解码字节超限。5 项预期拒绝，另列失败原因 |

主集共 142,781,004 像素，54 张 JPEG、32 张 PNG、14 张 WebP。为覆盖默认解码上限内的负载，固化样本时对超过 400 万像素或任一边超过 4096 的图做等比 Lanczos 缩放，长边至多 2400，结果至多约 419 万像素，再以 JPEG 质量 95 编码。主集 23 张和 Real5 的 16 张使用了这项处理。所有引擎读取相同的固化文件。历史结果只代表这份输入，不能推断超限原图表现。

## 生成与校验

在仓库根目录运行，使用独立环境与 Python 3.12.4。首次构建需要 curl 和网络。复现时使用 Windows 微软雅黑字体 `msyh.ttc`，SHA-256 为 `d79c55e68b1131eea0cc1c47be4f572d964f28c682e143db2ad09c1e4cb07a3f`。Pillow 使用 FreeType 2.13.2 与 libwebp 1.4.0。更换字体或编解码库可能改变字节，`verify.py` 会拒绝不同的清单。

```powershell
python -m pip install Pillow==10.4.0 pyarrow==24.0.0
python benchmarks/OcrCpu/data/build.py --download
python benchmarks/OcrCpu/data/supplements.py --download
python benchmarks/OcrCpu/data/verify.py
python benchmarks/OcrCpu/data/test_score.py
```

每个原始输入经 SHA-256 验证。XFUND 和 CORD 各取发布顺序前 23 份，SROIE 取前 23 张不同原图，后续 108 张去重后用作独立检测集。Real5 使用[锁定的文件和哈希](real5.json)。每页各字段按原始顺序保留，坐标随输入尺寸缩放并截到图内，忽略空转录与零面积框。行裁剪排除高小于 8 像素和宽小于高的框。XFUND 使用语义字段，可能含多行。CORD 取 valid_line 内所有词的轴对齐外接矩形，词间插入单个空格。所有裁剪继承原页划分，按源打乱后抽取，按输出 PNG 哈希去重。固定种子 122207 只定义初始清单及行抽样，各轮请求顺序由外层测试驱动统一生成。

按 `ceil(48 × 原宽 / 原高)` 分桶，右端点包含在桶内。宽度 1–96、97–192、193–320、321–640、641 以上各有 127、338、239、222、74 行。`width320` 为假设映射到 320 宽画布时的有效宽度，页记录中为所有标注框的和。实际推理的框数和宽度以结果文件为准。固定 320 宽画布会压缩超宽文字，极长行的 CER 可能很高。

## 精度和一致性

以下命令中的变量指向一次完整测试的逐样本 `rows.jsonl`。HTTP 检测和完整识别也接受 `requests.jsonl`，会核对上传图片哈希。一个文件只放一轮，一个 ID 一条记录。调优加 `--split tune`，生产报告用默认的 test。输出包含汇总 `accuracy.json` 和逐样本计数 `accuracy.jsonl`。

```powershell
$d = "artifacts/ocr-cpu/data"
$s = "benchmarks/OcrCpu/data/score.py"
python $s line $newLines --reference $oldLines --out "$d/check-lines"
python $s page $newPages --reference $oldPages --out "$d/check-pages"
python $s det $newDet --manifest "$d/detection.jsonl" --out "$d/check-detection"
python $s page artifacts/ocr-cpu/http/baseline-r0/requests.jsonl --out "$d/http-baseline"
```

- 逐行按 Unicode 码点做 Levenshtein，保留大小写、空格、标点。CER 是总编辑数除以总标注字符数，整行匹配按原串完全相等。等代价编辑先选替换，再选删除和插入。缺失预测和失败计为空串或零框，同时标记失败，脚本返回 2。重复或额外 ID 拒绝评分。
- 检测使用像素半开矩形，IoU ≥ 0.5 的候选按 IoU 降序贪心一对一匹配，同分按标注下标和预测下标排序。跨页累加 TP、FP、FN 计算 Precision、Recall 和 F1。倒序率按匹配框序列相对上游标注顺序的逆序对占比计算。上游字段顺序未必等于人类阅读顺序。
- 整页与检测的 primary 只统计 SROIE。XFUND 是语义字段框，CORD 未覆盖所有可见文字，这两组指标仅作诊断。整页 CER 以标注框为单位，未匹配视为删除，额外检测计入 FP。它不体现拼接整页后的编辑距离。SROIE 日期和总金额以真实实体值在单个识别框内完整出现且不与其他数字连写为命中。其余数字、两位小数、日期及长编号按每行正则匹配的多重集交集统计，不能代表业务实体抽取准确率。
- `--reference` 对所有源按 ID 配对，对比框数、坐标、顺序、文字、检测分数和置信度。分数差为匹配框上的最大绝对差。即使均值相同也应检查逐样本文件。模型与旧版本输出一致不能替代标注评分。

## 数据来源

- [XFUND](https://github.com/doc-analysis/XFUND) 中文验证集，Microsoft 的 LayoutXLM 项目，CC BY-NC-SA 4.0。仅用于本地非商业研究，涉及部署或商业评测须单独核对许可。
- [ICDAR 2019 SROIE](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE)，Huang 等人的[扫描收据任务](https://arxiv.org/abs/2103.10213)，采用 jsdnrs 的修订测试集，CC BY 4.0。
- [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2)，NAVER CLOVA，CC BY 4.0。[原始任务](https://openreview.net/pdf?id=SJl3z659UH)是印尼收据的结构化解析，拍摄设备未逐张确认。
- [Real5-OmniDocBench](https://huggingface.co/datasets/PaddlePaddle/Real5-OmniDocBench)，PaddlePaddle，数据卡为 Apache-2.0。[论文](https://arxiv.org/abs/2603.04205)描述了实物采集条件。手持拍摄场景只按其官方分类报告。
- 界面和宽行是自制、带精确标签的渲染对照，未采集用户上传文件。公开报告使用统计值和哈希，避免发布含个人信息的图片、预测原文或实体标注。
