"""Validate raw OCR runs before producing offline HTML and Markdown from the same data."""
import argparse
import base64
from datetime import datetime, timezone, timedelta
import hashlib
import html
import json
import math
from pathlib import Path
import struct
import zlib

from suite import CONFIGS, LINES, RECHECK

NAMES = {'v3-en': 'V3 英文', 'v3-zh': 'V3 中文', 'v4': 'V4', 'v5': 'V5 Mobile', 'oxr': 'OXR 1.0'}
FIXTURES = Path(__file__).resolve().parents[2] / 'tests/fixtures/real-models/ocr'
MIB = 1024 ** 2


def check(ok, message):
    if not ok:
        raise ValueError(message)


def collect(folder, recheck=None):
    data = {'build': json.loads((folder / 'build.json').read_bytes()), 'runs': {}}
    for family, mode, workers, _ in CONFIGS:
        key = f'{family}-{mode}-{workers}'
        data['runs'][key] = json.loads((folder / (key + '.json')).read_bytes())
    if recheck:
        check(data['build'] == json.loads((recheck / 'build.json').read_bytes()), 'Recheck build mismatch')
        data['recheck'] = {}
        for family, mode, workers, _ in RECHECK:
            key = f'{family}-{mode}-{workers}'
            data['recheck'][key] = json.loads((recheck / (key + '.json')).read_bytes())
    return data


def validate(hosts):
    assets = json.loads((FIXTURES / 'manifest.json').read_bytes())['raw_assets']
    refs = {a['key']: a for a in assets if a['pixel_format'] == 'RGB24'}
    models, predictions = {}, {}
    for host, data in hosts.items():
        check('Maomi.LLM.Ocr.Demo.dll' in data['build'] and data['build'] == hosts['本地']['build'], 'Build mismatch')
        environment = set()
        configs = [('runs', config) for config in CONFIGS]
        if 'recheck' in data:
            configs.extend(('recheck', config) for config in RECHECK)
        for group, (family, mode, workers, rounds) in configs:
            key = f'{family}-{mode}-{workers}'
            r = data[group][key]
            where = f'{host}/{key}'
            environment.add(tuple(r[k] for k in ('Cpu', 'LogicalProcessors', 'OS', 'Framework', 'Arch')))
            check((r['Family'], r['Mode'], r['Workers'], r['Rounds']) == (family, mode, workers, rounds), where)
            check(r['Dispatch'] in (('Scalar',) if mode == 'scalar' else ('Scalar', 'Avx2')), where + ' dispatch')
            pin = (r['ModelSha256'], r['ModelBytes'], r['Profile'])
            check(models.setdefault(family, pin) == pin, where + ' model')
            check(all(r[k] == 0 for k in ('FinalBytes', 'FinalSessions', 'FinalCompute')), where + ' reservations')
            page = family == 'oxr'
            keys = ['page-0', 'page-1'] if page else [f'line-{i}' for i in range(6)]
            check([x['Key'] for x in r['Inputs']] == keys, where + ' inputs')
            for x in r['Inputs']:
                ref = refs[x['Key']]
                truth = '\n'.join(l['text'] for l in ref['truth']['lines']) if page else ref['truth']['text']
                check((x['Sha256'], x['Truth'], x['Width'], x['Height']) ==
                      (ref['sha256'], truth, ref['width'], ref['height']), where + ' fixture mismatch')
            check([x['Key'] for x in r['Samples']] == keys * rounds, where + ' samples')
            check([x['Key'] for x in r['Startup']] == ([] if page else ['line-0'] + ['line-1'] * workers), where + ' warmup')
            check(all(s['Lane'] == i % workers for i, s in enumerate(r['Samples'])), where + ' lane')
            check(0 < sum(x['Ms'] for x in r['Samples']) <= r['WallMs'] * workers, where + ' clock')
            for s in r['Startup'] + r['Samples']:
                p = s['Output']
                check(math.isfinite(s['Ms']) and s['Ms'] > 0, where + ' time')
                if page:
                    check(p['Termination'] == 'EndOfSequence' and 0 < p['FirstLogitsMs'] <= s['Ms'], where + ' generation')
                output = (p['Text'], p['Tokens'])
                check(predictions.setdefault((family, s['Key']), output) == output, where + ' output drift ' + s['Key'])
        check(len(environment) == 1, host + ' inconsistent environment')
    return refs


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[j-1] + 1, prev[j] + 1, prev[j-1] + (x != y)))
    return row[-1]


def quantile(r, p):
    values = sorted(s['Ms'] for s in r['Samples'])
    return values[math.ceil(len(values) * p) - 1]


def rate(r):
    return len(r['Samples']) * 1000 / r['WallMs']


def preview(ref):
    pixels = (FIXTURES / ref['path']).read_bytes()
    check(hashlib.sha256(pixels).hexdigest() == ref['sha256'], ref['path'])
    width, height, stride = ref['width'], ref['height'], ref['stride_bytes']
    def chunk(kind, b):
        return struct.pack('>I', len(b)) + kind + b + struct.pack('>I', zlib.crc32(kind + b))
    raw = b''.join(b'\0' + pixels[i*stride:i*stride+width*3] for i in range(height))
    png = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0))
           + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b''))
    return base64.b64encode(png).decode('ascii')


class Document:
    def __init__(self, title, stem):
        self.title = title
        self.stem = stem
        self.md = [f'# {title}', f'[离线图表]({stem}.html) · [原始记录]({stem}.json)']
        self.body = []
        self.nav = []

    def section(self, title):
        index = f'{len(self.nav)+1:02}'
        self.nav.append(f'<a href="#s{index}">{title}</a>')
        self.body.append(f'<h2 id="s{index}"><b>{index}</b>{title}</h2>')
        self.md.append('## ' + title)

    def text(self, text):
        self.body.append(f'<p>{html.escape(text)}</p>')
        self.md.append(text)

    def table(self, header, rows):
        rows = [[str(x) for x in row] for row in rows]
        def line(cells):
            return '| ' + ' | '.join(x.replace('|', r'\|') for x in cells) + ' |'
        self.md.append('\n'.join([line(header), line(['---']*len(header))] + [line(row) for row in rows]))
        def tr(row, tag):
            return '<tr>' + ''.join(f'<{tag}>{html.escape(x)}</{tag}>' for x in row) + '</tr>'
        self.body.append('<div class="scroll"><table><thead>' + tr(header, 'th') + '</thead><tbody>' +
                         ''.join(tr(row, 'td') for row in rows) + '</tbody></table></div>')

    def chart(self, hosts):
        bars = []
        for host, data in hosts.items():
            for family in LINES:
                bars.append((f'{host} · {NAMES[family]}', [rate(data['runs'][family + '-' + k]) for k in ('scalar-1', 'auto-1', 'auto-2')]))
        scale = max(max(v) for _, v in bars)
        labels = ['标量 × 1', '自动 × 1', '自动 × 2']
        self.body.append('<figure><figcaption>每秒识别行数 · 越高越好</figcaption><div class="legend">' +
                         ''.join(f'<span class="c{i}">{s}</span>' for i, s in enumerate(labels)) + '</div>')
        for label, values in bars:
            strips = ''.join(f'<div><i class="c{i}" style="width:{value/scale*100:.3f}%"></i>{value:.3f}</div>'
                             for i, value in enumerate(values))
            self.body.append(f'<div class="bar"><strong>{label}</strong><div>{strips}</div></div>')
        self.body.append('</figure>')

    def gallery(self, refs, keys):
        self.body.append('<div class="gallery">' + ''.join(
            f'<div><img alt="{k}" src="data:image/png;base64,{preview(refs[k])}"><small>{k} · {refs[k]["width"]} × {refs[k]["height"]}</small></div>'
            for k in keys) + '</div>')

    def save(self, out, hosts):
        out.mkdir(exist_ok=True, parents=True)
        css = Path(__file__).with_name('report.css').read_text(encoding='utf8')
        content = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{self.title}</title><style>{css}</style></head>
<body><header><div><small>MAOMI &nbsp; / &nbsp; RUNTIME &nbsp; / &nbsp; CPU</small><h1>{self.title}</h1>
<a href="{self.stem}.md">Markdown ↗</a>　<a href="{self.stem}.json">原始记录 ↗</a></div></header>
<nav>{''.join(self.nav)}</nav><main>{''.join(self.body)}</main></body></html>'''
        for ext, value in [('html', content), ('md', '\n\n'.join(self.md) + '\n'),
                           ('json', json.dumps(hosts, ensure_ascii=False, indent=2, allow_nan=False) + '\n')]:
            (out / (self.stem + '.' + ext)).write_text(value, encoding='utf8')


def comparison(doc, hosts):
    doc.section('行识别吞吐')
    doc.text('每种配置用同一组六张行图连续跑四轮。下表按 24 次请求的总墙钟时间计算吞吐。自动模式的倍数以标量单会话为基线，双会话的倍数以自动单会话为基线。')
    rows = []
    for host, data in hosts.items():
        for family in LINES:
            scalar, auto, dual = [rate(data['runs'][family + '-' + k]) for k in ('scalar-1', 'auto-1', 'auto-2')]
            rows.append([host, NAMES[family], f'{scalar:.3f}', f'{auto:.3f}', f'{dual:.3f}', f'{auto/scalar:.2f}×', f'{dual/auto:.2f}×'])
    doc.chart(hosts)
    doc.table(['环境', '模型', '标量 1 行/s', '自动 1 行/s', '自动 2 行/s', '自动 / 标量', '双 / 单'], rows)
    for host, data in hosts.items():
        runs = data['runs']
        speed = [rate(runs[f+'-auto-1']) / rate(runs[f+'-scalar-1']) for f in LINES]
        scaling = [rate(runs[f+'-auto-2']) / rate(runs[f+'-auto-1']) for f in LINES]
        doc.text(f'{host}的四个模型中，自动单会话吞吐是标量的 {min(speed):.2f}–{max(speed):.2f} 倍，双会话吞吐是自动单会话的 {min(scaling):.2f}–{max(scaling):.2f} 倍。双会话同时增加了 worker 数和 CPU 并发额度。')
    if '服务器' in hosts:
        rows = []
        for family in LINES:
            a, b = [h['runs'][family + '-auto-1'] for h in hosts.values()]
            scalar_key = family + '-scalar-1'
            scalar_ratio = rate(hosts['服务器']['runs'][scalar_key])/rate(hosts['本地']['runs'][scalar_key])
            rows.append([NAMES[family], f'{quantile(a,.5):.1f}', f'{quantile(b,.5):.1f}',
                         f'{scalar_ratio:.2f}×', f'{rate(b)/rate(a):.2f}×', f'{rate(hosts["服务器"]["runs"][family+"-auto-2"])/rate(hosts["本地"]["runs"][family+"-auto-2"]):.2f}×'])
        doc.table(['模型', '本地自动 1 P50 ms', '服务器自动 1 P50 ms', '服务器 / 本地（标量）', '吞吐比（自动 1）', '吞吐比（自动 2）'], rows)
        doc.text('跨机倍数大于 1 表示服务器吞吐更高。处理器、系统、功耗策略与后台负载可能不同，无法把差异单独归因于 CPU 型号。')


def latency(doc, hosts):
    doc.section('行识别延迟')
    doc.text('单位为毫秒。加载仅计 ModelLoader.Load。建会话含 Runtime 初始化。首行是进程内第一张 line-0，随后各会话再跑一次 line-1，两者均排除在分位数和吞吐外。P50、P95 按升序取第 12、23 个观测值。')
    rows = []
    for host, data in hosts.items():
        for r in data['runs'].values():
            if r['Family'] == 'oxr':
                continue
            times = [s['Ms'] for s in r['Samples']]
            rows.append([host, NAMES[r['Family']], f"{r['Dispatch']} × {r['Workers']}"] + [f'{t:.1f}' for t in
                         [r['LoadMs'], r['OpenMs'], r['Startup'][0]['Ms'], sum(times)/len(times), quantile(r,.5), quantile(r,.95), max(times)]])
    doc.table(['环境', '模型', '路径 × 会话', '加载', '建会话', '首行', '均值', 'P50', 'P95', '最大'], rows)
    doc.text('每个配置单独启动进程，未清系统页缓存。加载与首行包含各自触发的 JIT 和缺页开销。双会话中每个会话串行提交，分别处理偶数、奇数编号图片。实际吞吐受两个会话完成时间影响。')
    if 'recheck' in hosts['本地']:
        doc.section('V4 倒序复测')
        doc.text('本地 V4 自动单会话在原测中途出现明显波动。下表把每六次请求的平均延迟列出来，单位为毫秒。追加复测沿用原程序集和样本，交换两个进程的启动顺序，单列 48 次请求，未替换主表。')
        rows = []
        batches = [('本地原测', hosts['本地']['runs'], (1, 2)), ('本地复测', hosts['本地']['recheck'], (2, 1))]
        if '服务器' in hosts:
            batches.append(('服务器原测', hosts['服务器']['runs'], (1, 2)))
        for label, runs, order in batches:
            for workers in order:
                r = runs[f'v4-auto-{workers}']
                times = [s['Ms'] for s in r['Samples']]
                rows.append([label, workers] + [f'{sum(times[i:i+6])/6:.1f}' for i in range(0,24,6)] +
                            [f'{rate(r):.3f}', f"{r['CpuMs']/24000:.3f}"])
        doc.table(['批次', '会话', '第 1 轮', '第 2 轮', '第 3 轮', '第 4 轮', '行/s', 'CPU 秒/行'], rows)
        def ratio(group):
            group_runs = hosts['本地'][group]
            return rate(group_runs['v4-auto-2']) / rate(group_runs['v4-auto-1'])
        doc.text(f"原测双会话与单会话吞吐比为 {ratio('runs'):.2f}×，倒序复测为 {ratio('recheck'):.2f}×。CPU 秒/行来自进程累计 CPU 时间。没有记录线程落核和瞬时频率，无法确定波动原因，不能把原测倍数当作稳定扩展能力。")


def quality(doc, runs, refs):
    doc.section('行识别原文')
    doc.text('逐字相同才算整行命中。CER 为编辑距离之和除以真值 Unicode 码点总数，空格、大小写、标点均保留。每张图只计一次。三张含中文的图片超出英文模型适用范围，因此另列三张纯英文与数字图片的结果。')
    lines = runs['v5-auto-1']['Inputs']
    raw = [[s['Output']['Text'] for s in runs[f+'-auto-1']['Samples'][:6]] for f in LINES]
    rows = []
    for family, texts in zip(LINES, raw):
        metrics = [NAMES[family]]
        for subset in (False, True):
            pairs = [(x['Truth'], text) for x, text in zip(lines, texts) if not subset or x['Truth'].isascii()]
            edits = sum(distance(a,b) for a,b in pairs)
            chars = sum(len(a) for a,b in pairs)
            metrics.extend([f'{sum(a==b for a,b in pairs)}/{len(pairs)}', f'{edits}/{chars} · {edits/chars:.1%}'])
        rows.append(metrics)
    doc.table(['模型', '全部命中', '全部 CER', '英文命中', '英文 CER'], rows)
    doc.gallery(refs, [x['Key'] for x in lines])
    doc.table(['样本', '真值'] + [NAMES[f] for f in LINES],
              [[x['Key'], x['Truth']] + [json.dumps(texts[i], ensure_ascii=False) for texts in raw] for i,x in enumerate(lines)])
    doc.text('引号用于显示前导空格。以下按图片列出差异，␠ 表示一个空格。')
    mismatches = []
    for family, texts in zip(LINES, raw):
        for x, text in zip(lines, texts):
            if text == x['Truth']:
                continue
            scope = '超出英文范围' if family == 'v3-en' and not x['Truth'].isascii() else '适用'
            mismatches.append([NAMES[family], x['Key'], scope, x['Truth'].replace(' ', '␠'),
                               text.replace(' ', '␠'), distance(x['Truth'], text)])
    if mismatches:
        doc.table(['模型', '图片', '语言范围', '真值', '识别结果', '编辑距离'], mismatches)


def pages(doc, hosts, refs):
    doc.section('OXR 整页')
    doc.text('两张 640 × 640 页面依次提交给同一个 WholePage 会话，首张含首次推理开销，第二张在重置后运行。每页只测一次，图像预算 200704–262144 像素，最多 128 个新 token。单列首个 logits 回调时间，余时含后续生成和重置。')
    rows = []
    for host, data in hosts.items():
        r = data['runs']['oxr-auto-1']
        doc.text(f"{host}加载 {r['LoadMs']/1000:.3f} 秒，建会话 {r['OpenMs']:.1f} 毫秒。两页共 {r['WallMs']/1000:.2f} 秒。")
        for s in r['Samples']:
            p = s['Output']
            first = p['FirstLogitsMs']
            rows.append([host, s['Key'], f"{s['Ms']/1000:.2f}", f'{first/1000:.2f}', f"{first/s['Ms']:.1%}",
                         f"{(s['Ms']-first)/1000:.2f}", p['Tokens'], p['Termination']])
    doc.table(['环境', '页面', '整页 s', '首个 logits s', '占比', '余时 s', 'token 含 EOS', '终止'], rows)
    if '服务器' in hosts:
        local, server = [hosts[h]['runs']['oxr-auto-1'] for h in ('本地', '服务器')]
        ratios = [s['Ms']/l['Ms'] for s,l in zip(server['Samples'], local['Samples'])]
        doc.text(f'按相同页面比较，服务器用时分别为本地的 {ratios[0]:.1%} 和 {ratios[1]:.1%}。')
    fractions = [s['Output']['FirstLogitsMs']/s['Ms'] for data in hosts.values()
                 for s in data['runs']['oxr-auto-1']['Samples']]
    doc.text(f'从请求开始到首个 logits 占总时间的 {min(fractions):.1%}–{max(fractions):.1%}。这段时间合并了图像预处理、视觉编码和提示词预填充等工作。要定位具体算子，需要在 OXR 包内继续分段测量。')
    r = hosts['本地']['runs']['oxr-auto-1']
    doc.gallery(refs, [x['Key'] for x in r['Inputs']])
    rows = []
    for x, s in zip(r['Inputs'], r['Samples']):
        a, b = x['Truth'], s['Output']['Text']
        normalized = '\n'.join(line for line in b.splitlines() if line)
        rows.append([x['Key'], json.dumps(a, ensure_ascii=False), json.dumps(b, ensure_ascii=False),
                     distance(a,b), distance(a,normalized), len(a)])
    doc.table(['页面', '真值（JSON）', '输出原文（JSON）', '编辑距离', '去空行后距离', '真值长度'], rows)
    doc.text('真值用单个换行符连接四行。去空行仅删除空字符串行，保留行内空格。两页不估算稳态分位数，也不与单行模型按张数比较。')


def resources(doc, hosts):
    doc.section('CPU 与内存')
    doc.text('CPU 时间除以本组实测墙钟时间，约等于该进程平均使用的逻辑核数。内存单位为 MiB。受控峰值是 Core 的预算记账，工作集峰值由操作系统报告，两者口径不同。托管分配为计时区间内全进程累计分配量除以请求数，包含已回收对象。')
    rows = []
    for host, data in hosts.items():
        for r in data['runs'].values():
            rows.append([host, NAMES[r['Family']], f"{r['Dispatch']} × {r['Workers']}", f"{r['WallMs']/1000:.2f}",
                         f"{r['CpuMs']/r['WallMs']:.2f}", f"{r['LoadedBytes']/MIB:.1f}", f"{r['BudgetPeakBytes']/MIB:.1f}",
                         f"{r['PeakWorkingSetBytes']/MIB:.1f}", f"{r['AllocatedBytes']/MIB/len(r['Samples']):.3f}"])
    doc.table(['环境', '模型', '路径 × 会话', '墙钟 s', '平均核数', '加载后预算', '受控峰值', '工作集峰值', '托管分配/张'], rows)


def environment(doc, hosts):
    doc.section('测试条件')
    rows = []
    for host, data in hosts.items():
        r = data['runs']['v3-en-scalar-1']
        local = datetime.fromisoformat(r['Started'].split('.')[0] + '+00:00').astimezone(timezone(timedelta(hours=8)))
        rows.append([host, local.strftime('%Y-%m-%d %H:%M'), r['Cpu'], r['LogicalProcessors'], r['OS'], r['Arch'], r['Framework']])
    doc.table(['环境', '开始时间 UTC+8', '处理器', '可用逻辑核', '系统', '架构', '运行时'], rows)
    doc.text('Release · .NET JIT · 每个配置一个新进程。输入是自制的横排合成图，先读入 RGB24 再计时。请求计时包含复制有效像素、提交、调度、预处理、模型执行和解码，排除读文件、进程启动、结果写盘和网络传输。每进程受控预算上限 8 GiB。')
    doc.text('标量为同一版本的 CPU 调度基线。自动模式仅在匹配条件时使用包内优化，例如 PaddleCtc 的无填充、步长 1 的 1×1 卷积。OXR 单独使用自动模式。这里没有测改造前版本、第三方引擎、V4 检测框、版面分析或相机实拍质量。固定顺序单次批测，未隔离整机，样本不足以推断生产容量。')
    doc.text('每组检查模型、图片、请求完整性和回收状态。所有配置关闭后受控字节、活动会话、运行中计算计数均为零。同一模型同一图片的文本和输出长度在全部记录中一致。原始 JSON 包含逐次毫秒值、输入真值、图片和程序集 SHA-256。')
    runs = hosts['本地']['runs']
    doc.table(['模型', '文件 MiB', '模型 SHA-256'], [[NAMES[f], f"{runs[f+'-auto-1']['ModelBytes']/MIB:.2f}",
                                              runs[f+'-auto-1']['ModelSha256']] for f in NAMES])
    doc.section('复现路径')
    doc.text('Demo 在宿主注册四个模型系列。Paddle 三个系列共享固定图执行器和 CTC 解码。OXR 独立完成视觉编码与生成。两条路径都由 Runtime 管理权重、会话和 CPU 调度。')
    doc.body.append('''<figure class="paths"><strong>Maomi.LLM.Ocr.Demo</strong>
<div><div>PP-OCR V3 · V4 · V5<br>↓<br>Ocr.PaddleCtc<br>卷积与行解码</div>
<div>OXR 1.0<br>↓<br>Ocr.Oxr<br>视觉编码与生成</div></div>
<strong>Maomi.LLM.Runtime.Ocr · 像素与结果</strong><strong>Maomi.LLM.Runtime · 权重、预算、调度、KV</strong></figure>''')
    doc.md.append('[包依赖图](../../models/ocr-family-modules.md) · [构建、输入准备与运行步骤](../../../benchmarks/Maomi.LLM.Ocr.Demo/README.md)')
    doc.text('从仓库根目录执行以下命令，可用现有记录重建报告。重新计时的步骤见 benchmarks/Maomi.LLM.Ocr.Demo/README.md。')
    command = f'python -B benchmarks/Maomi.LLM.Ocr.Demo/report.py artifacts/replay --replay docs/benchmarks/ocr-20261212/{doc.stem}.json'
    doc.md.append(f'```sh\n{command}\n```')
    doc.body.append(f'<pre>{command}</pre>')


def render(hosts, out):
    refs = validate(hosts)
    pair = '服务器' in hosts
    doc = Document('Maomi OCR · ' + ('本地与服务器基准' if pair else '本地基准'), 'comparison' if pair else 'local')
    doc.text('每台机器运行 13 个配置，记录 288 次预热后行识别和 2 次整页生成。两种任务分别评价。')
    for host, data in hosts.items():
        runs = data['runs']
        v5 = runs['v5-auto-1']
        exact = sum(x['Truth'] == s['Output']['Text'] for x,s in zip(v5['Inputs'], v5['Samples']))
        pages_ms = [x['Ms'] for x in runs['oxr-auto-1']['Samples']]
        doc.text(f"{host}的 V5 Mobile 命中 {exact}/6 行，自动单会话 P50 为 {quantile(v5,.5):.1f} ms，双会话吞吐 {rate(runs['v5-auto-2']):.3f} 行/秒。OXR 两页分别耗时 {pages_ms[0]/1000:.2f} 和 {pages_ms[1]/1000:.2f} 秒。")
    if pair:
        runs = hosts['服务器']['runs']
        best = max(LINES, key=lambda family: rate(runs[family+'-auto-2']))
        winner = runs[best+'-auto-2']
        matches = sum(x['Truth'] == s['Output']['Text'] for x,s in zip(winner['Inputs'], winner['Samples']))
        doc.text(f"在服务器上，{NAMES[best]} 双会话最快，达到 {rate(winner):.3f} 行/秒，但这组中英混合样本只命中 {matches}/6 行。速度和逐字匹配需要一起看。")
    comparison(doc, hosts)
    latency(doc, hosts)
    quality(doc, hosts['本地']['runs'], refs)
    pages(doc, hosts, refs)
    resources(doc, hosts)
    environment(doc, hosts)
    doc.save(out, hosts)
    print(f'PASS {len(hosts)} host(s), {len(CONFIGS)} configurations each, {out / doc.stem}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--local', type=Path)
    source.add_argument('--replay', type=Path)
    parser.add_argument('--server', type=Path)
    parser.add_argument('--recheck-v4', type=Path, help='Local reverse-order run')
    args = parser.parse_args()
    hosts = json.loads(args.replay.read_bytes()) if args.replay else {'本地': collect(args.local, args.recheck_v4)}
    if args.server:
        hosts['服务器'] = collect(args.server)
    render(hosts, args.out)
