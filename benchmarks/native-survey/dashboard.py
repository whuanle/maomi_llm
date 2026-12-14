"""Offline HTML table for the published CSVs. Only trusted local benchmark outputs."""
import csv
import json
import sys
from pathlib import Path


def load(folder, name):
    with (folder / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build(folder):
    rows = []
    for row in load(folder, "text.csv"):
        name = row["profile"]
        kind = ("翻译" if int(row["generated"]) else "决策" if name.startswith(("verdict", "watt", "jevos"))
                else "事件" if name == "jev-event" else "嵌入")
        rows.append(dict(row, name=name, kind=kind))
    for row in load(folder, "ocr.csv"):
        rows.append(dict(row, name="PP-OCR" + row["model"], kind="行识别",
                         format="Simd 参考" if row["engine"] == "simd" else "gguf",
                         allocated_1=row["alloc_bytes_1"]))
    payload = json.dumps(rows, ensure_ascii=False).replace("<", "\\u003c")
    (folder / "index.html").write_text(PAGE.replace("DATA_ROWS", payload), encoding="utf-8")


PAGE = '''<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Maomi · CPU 性能评测</title>
<style>
body{font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;margin:auto;max-width:1160px;color:#173249;background:#f6f8fb;padding:3vw}
small,p{color:#496477}h1{margin:6px 0;letter-spacing:-.04em}a{color:#076858}
section{background:white;border:1px solid #d8e2ed;border-radius:14px;padding:18px;margin-top:16px}
nav{display:flex;gap:14px;align-items:center;flex-wrap:wrap}select,input{padding:8px;border:1px solid #aac1d4;border-radius:6px;font:inherit;color:inherit;max-width:100%}
table{border-collapse:collapse;min-width:940px;width:100%;font-variant-numeric:tabular-nums;font-size:14px}
th,td{text-align:right;border-bottom:1px solid #e1e9ef;padding:8px 6px;white-space:nowrap}
th{position:sticky;top:0;background:#ecf2f6}td:first-child,th:first-child{text-align:left;white-space:normal;max-width:220px;overflow-wrap:anywhere}
td:nth-child(3){position:relative;min-width:150px;text-align:left}
i{background:#a2e1d4;display:inline-block;height:10px;border-radius:3px;margin-right:6px}
tr.ref i{background:#ebaf5c}tr.ref{color:#844510}tr:hover{background:#f3f9fc}
button{font:inherit;font-weight:600;background:none;border:0;cursor:pointer;color:#173249}strong{color:#006652}
</style>
<body><small>MAOMI · 2026-12-13 · i5-13600KF · Windows x64 · .NET 10</small>
<h1>四个核心能多处理多少请求？</h1>
<p>35 个配置做单路与四路对照，另测 OXR 整页生成。绿色为本次 GGUF 和 Safetensors，橙色为同机 SimdPaddleOCR 历史样本。横条表示四路吞吐除以单路吞吐，4 倍为理想线性扩展。各任务的输入与计算量不同，请在同一模型内比较延迟。</p>
<section><nav><label>任务 <select id="group"><option>全部</option><option>行识别</option><option>嵌入</option><option>翻译</option><option>决策</option><option>事件</option></select></label>
<input id="query" type="search" placeholder="搜索名称或格式" aria-label="搜索名称或格式"><small id="count"></small></nav>
<p>点击列名排序。延迟与分配为单路读数，单位为 ms 和 KiB/请求。速率单位为请求/秒。单请求加速比较一个请求使用 1 个和 4 个 CPU 许可。未测项以横线表示。</p>
<div style="overflow:auto;max-height:74vh"><table><thead><tr id="header"></tr></thead><tbody></tbody></table></div></section>
<section><strong>怎样看待差距</strong>
<p>v5 Mobile 和 v6 Tiny 每款均有 176 行与参考输出相同。表中采用 FP32 累加，四路使用专用线程。单核 P95 仍高于参考，v6 的托管分配也偏高。默认精度结果另见报告。</p>
<p>非 OCR 仅使用固定短输入。大模型单路只有 8 个热请求，P95 此时等于样本最大值。超过 4 倍的短测结果可能受频率、调度和系统负载影响。OXR 两页分别用时 104.2 s、98.5 s，未纳入行识别比较。</p>
<a href="../native-survey-2026-12-13.md">完整评测</a> · <a href="ocr.csv">OCR 明细</a> · <a href="text.csv">其他模型</a> · <a href="quality.csv">识别质量</a> · <a href="oxr.json">OXR 记录</a></section>
<script>
const data=DATA_ROWS;
const keys=['name','format','speedup','p50_1','p95_1','rate_1','rate_4','allocated_1','one_request_speedup'];
const titles=['模型','格式','四路提升','P50','P95','单路速率','四路速率','分配','单请求加速'];
const $=s=>document.querySelector(s);
let by='speedup',dir=-1;
function render(){
 const q=$('#query').value.toLowerCase(), group=$('#group').value;
 const rows=data.filter(r=>(group==='全部'||r.kind===group)&&(r.name+' '+r.format).toLowerCase().includes(q));
 rows.sort((a,b)=>dir*(keys.indexOf(by)<2?a[by].localeCompare(b[by]):Number(a[by]||0)-Number(b[by]||0)));
 $('#count').textContent=rows.length+' 条记录';
 $('tbody').replaceChildren();
 for(const r of rows){
  const tr=$('tbody').insertRow(); if(r.engine==='simd') tr.className='ref';
  keys.forEach((k,i)=>{
   const c=tr.insertCell(),raw=r[k];if(!raw){c.textContent='—';return;}
   if(i<2){c.textContent=raw;return;}
   const n=k==='allocated_1'?raw/1024:Number(raw);
   if(k==='speedup'){const bar=document.createElement('i');bar.style.width=(n*22)+'px';c.append(bar);}
   c.append(n.toFixed(n<0.1?4:2)+(k.includes('speedup')?'×':''));
  });
 }
 document.querySelectorAll('th button').forEach((b,i)=>b.textContent=titles[i]+(keys[i]===by?(dir>0?' ↑':' ↓'):''));
}
keys.forEach(k=>{const h=document.createElement('th'), b=document.createElement('button');
 b.onclick=()=>{dir=by===k?-dir:-1;by=k;render()};h.append(b);$('#header').append(h)});
$('#query').oninput=render;$('#group').onchange=render;render();
</script></body></html>
'''


if __name__ == "__main__":
    build(Path(sys.argv[1]))
