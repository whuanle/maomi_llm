"""Validate the HTTP and follow-up runs and format the local report after all series finish."""
from charts import table,m,select,ds
from bench import sets,ROOT,read
from report import OUT,save

def results():
    repeated=table('http-repeated')
    extra=table('extra')
    standard=table('median')
    assert len(repeated)==24 and len(extra)==30
    rows=[]
    for j,d in enumerate(sets):
        runs=ROOT/d/'runs'
        def get(e,r):
            return {x['id']:x for x in read(runs/f'http-{e}-{r}'/'rows.jsonl')}
        local=get('maomi',0)
        vl=get('llama',0)
        assert set(local)==set(vl)
        for e in ['maomi','ov','torch','compact']:
            a=select(repeated,dataset=d,engine=e)
            assert len(a)==3
            for r in range(3):
                b=get(e,r)
                ref=vl if e=='compact' else local
                assert set(b)==set(ref)
                for i,x in b.items():
                    assert x['error'] is None and x['input_sha256']==ref[i]['input_sha256'] and not x['truncated']
                    assert x['text']==ref[i]['text'],(d,e,r,i)
                    if e=='compact':
                        assert x['cached_tokens']==0 and x['prompt_tokens']==vl[i]['prompt_tokens']
            rows.append(dict(dataset=d,engine=e,**{k:m(a,k) for k in
                ['n','rate','p50','p95','p99','cpu_ms','peak_mib','cer','exact','prompt_tokens','generated_tokens','prompt_ms','generated_ms']}))
    save('http-median',rows)
    lines=['#### 检测、识别和解码的优化顺序','',
        '对照纯检测网络时，四流 OpenVINO 在 RCTW-17 上领先，Total-Text 上两者的三轮取值范围重叠。再用相同的预解码像素测试缩放、网络和检测框提取，便能看到网络之外的开销。下表均为每秒处理张数。','',
        '| 数据 | 纯网络 Maomi | 纯网络 OpenVINO 双流 | 含前后处理 Maomi | 含前后处理 OpenVINO | 含前后处理 PyTorch |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for j,d in enumerate(sets):
        numbers=[m(standard,'rate',dataset=d,task='det',engine='maomi'),m(extra,'rate',dataset=d,task='det',engine='ov-2x2')]
        numbers.extend(m(extra,'rate',dataset=d,task='pixels',engine=e) for e in ('maomi','ov','torch'))
        lines.append('| '+ds[j]+' | '+' | '.join(f'{x:.2f}' for x in numbers)+' |')
    lines+=['','独立单核插桩显示，检测器第 234 个节点的 3×3 卷积每图约 4.3 至 4.7 毫秒，输入 64 通道、输出 16 通道，占检测网络约 14% 至 15%。这是优先检查的单个算子。识别第 197 个节点的 480 通道点卷积约 1 毫秒。插桩样本每套各 40 张图片、160 个裁剪，不能仅凭 Maomi 的分层耗时归因其他引擎的实现。','',
        '整图测试还比较了每个工作线程复用 16 MiB RGB 缓冲区的效果。三轮均复核所有框、文字和分数，结果与默认配置相同。内存为进程峰值工作集的三轮中位数，包含加载期和解码分配。','',
        '| 数据 | 默认张/秒 | 复用张/秒 | 默认峰值 MiB | 复用峰值 MiB |',
        '| --- | ---: | ---: | ---: | ---: |']
    for j,d in enumerate(sets):
        a=select(standard,dataset=d,task='page',engine='maomi')
        b=select(extra,dataset=d,task='page')
        lines.append(f"| {ds[j]} | {m(a,'rate'):.2f} | {m(b,'rate'):.2f} | {m(a,'peak_mib'):.0f} | {m(b,'peak_mib'):.0f} |")
    lines+=['','#### 同一批裁剪交给 llama.cpp 会怎样','',
        '本机 llama.cpp b11239 加载 PP-OCRv4 GGUF 返回未知架构 `maomippocrv4`。因此另用 PaddleOCR-VL 1.8（语言模型 Q4_K_M、视觉投影 Q8_0）做跨模型比较。每套按样本 ID 哈希选 40 个裁剪，四方接收同一份 PNG 和本机 HTTP JSON 请求，每次只发一张。前面三套实现各用单线程识别，llama.cpp 使用四个 CPU 线程、一个槽位，不使用 GPU 或提示缓存。各服务可用的 CPU 都限制在相同的四个核上。下表是三轮中位数，包含网络往返、图片解码和返回文字，不含请求体预编码。','',
        '| 数据 | 服务 | 裁剪/秒 | 客户端 P95 毫秒 | 字符错误率 | 完全匹配 |',
        '| --- | --- | ---: | ---: | ---: | ---: |']
    for x in rows:
        e={'maomi':'Maomi','ov':'OpenVINO','torch':'PyTorch','compact':'llama.cpp + PaddleOCR-VL'}[x['engine']]
        lines.append(f"| {ds[sets.index(x['dataset'])]} | {e} | {x['rate']:.2f} | {x['p95']:.1f} | {x['cer']:.2f}% | {x['exact']:.1f}% |")
    limits=[]
    for j,d in enumerate(sets):
        rates=[float(x['rate']) for x in select(repeated,dataset=d,engine='compact')]
        limits.append(f'{ds[j]} 的三轮范围为 {min(rates):.3f} 至 {max(rates):.3f} 个/秒')
    lines+=['','llama.cpp 的实测速度在不同轮次有波动。'+'。'.join(limits)+'。每套只有 40 个样本，Total-Text 的轮间波动较大，未确定原因。', '',
        'llama.cpp 的时间主要花在生成第一个字之前。两套数据的默认参数单轮吞吐分别为 0.390 和 0.552 个/秒，分别消耗 8,803 和 7,050 个提示令牌，实际生成 176 和 131 个令牌。传入 `--image-min-tokens 16 --image-max-tokens 64` 后，三轮逐图提示令牌数和文字仍与默认轮一致。没有观察到这两个参数稳定减少工作量的证据。这里记录的是这台机器上两种 OCR 方案的速度和精度，无法用这个倍率判断 llama.cpp 执行同一个神经网络的快慢。','',
        '80 个裁剪里，只有 Maomi 识别完全正确的有 5 个，只有视觉模型正确的有 18 个。离线试算中，若 Maomi 的平均置信度低于 0.8 就采用视觉模型的已有输出，80 个中会改用 28 个，修正 14 个并引入 2 个错误。两组字符错误率分别降至 14.53% 和 7.62%。这一阈值来自同一批小样本的探索，尚未独立验证，也没有测量组合服务的延迟。','',
        '#### 本轮测量数据','']
    groups=[
        [('三轮中位数','median'),('每轮性能','rounds'),('分阶段耗时','stages'),('框数分组','density'),('行宽分组','width')],
        [('检测评分','detection'),('识别评分','quality'),('输出核对','verification'),('逐概率检查','probabilities')],
        [('线程调优','tuning'),('解码复用和检测','extra'),('单核分层耗时','profile')],
        [('默认 HTTP 对照','http'),('四方 HTTP 分轮','http-repeated'),('四方 HTTP 中位数','http-median'),('置信度试算','routing')]]
    for group in groups:
        lines+=[' · '.join(f'[{title}](results/{name}.csv)' for title,name in group),'']
    p=OUT.parent/'article.md'
    base=p.read_text(encoding='utf8').split(lines[0])[0]
    p.write_text(base.rstrip()+'\n\n'+'\n'.join(lines),encoding='utf8')

if __name__=='__main__':results()
