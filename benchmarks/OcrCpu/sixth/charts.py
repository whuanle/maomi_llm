"""Generate paired, zero-baseline bar charts for the report and the Chinese site."""
from report import OUT,ENGINES,sets
from pathlib import Path
from statistics import median
from html import escape
import xml.etree.ElementTree as ET
import csv

def table(name):
    with (OUT/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
def select(data,**where):
    return [x for x in data if all(x[k]==str(v) for k,v in where.items())]
def m(data,key,**where):
    return median(float(x[key]) for x in select(data,**where))
palette=['#08786c','#4163b0','#bc521b']
labels=['Maomi','OpenVINO','PyTorch']
ds=['RCTW-17','Total-Text']
class Chart:
    def __init__(self,title,subtitle,h):
        self.svg=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 {h}" role="img" aria-label="{escape(title)}">',
            '<style>text{font-family:"Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}</style>']
        self.box(0,0,1080,h,'#f5f8fb',16)
        self.text(34,46,title,26,700)
        self.text(34,79,subtitle,17,400,'#47556a')
    def text(self,x,y,s,size=18,weight=500,color='#19314b',anchor='start'):
        self.svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(s)}</text>')
    def box(self,x,y,w,h,color,r=4):
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{h}" rx="{r}" fill="{color}"/>')
    def write(self,name):
        data='\n'.join(self.svg+['</svg>'])
        ET.fromstring(data)
        (OUT/(name+'.svg')).write_bytes((data+'\n').encode())

def speed():
    data=table('median')
    c=Chart('四核 CPU 吞吐量  ·  文件、裁剪与纯网络','三轮中位数，越高越好。每一行两组数据共用刻度，图中标出每秒处理数量。',930)
    for i,(task,title,unit) in enumerate([('page','整图 OCR','张'),('crop','标注裁剪识别','个'),('det','检测网络','张'),('rec','识别网络全概率','个')]):
        maximum=max(float(x['rate']) for x in select(data,task=task))
        for j,d in enumerate(sets):
            x=24+524*j
            y=105+201*i
            c.box(x,y,506,185,'#ffffff',10)
            c.text(x+19,y+32,f'{ds[j]}   /   {title}（{unit}/秒）',18,650)
            for k,e in enumerate(ENGINES):
                v=m(data,'rate',dataset=d,engine=e,task=task)
                yy=y+70+k*42
                c.text(x+19,yy,labels[k],17)
                c.box(x+124,yy-16,278*v/maximum,19,palette[k])
                c.text(x+485,yy,f'{v:.2f}',18,650,palette[k],'end')
    c.write('speed')

def breakdown():
    data=table('stages')
    c=Chart('单张图片的时间花在哪里','每段取三轮单图均值的中位数，单位为毫秒。四路并行时，单图耗时与整体吞吐的倒数不同。',610)
    colors=['#71849f','#3861a7','#0c8170']
    for k,v in enumerate(['文件读取和解码','检测及后处理','裁剪和识别']):
        c.box(38+k*218,104,15,15,colors[k],3)
        c.text(64+k*218,118,v,16)
    for j,d in enumerate(sets):
        y=139+229*j
        c.box(23,y,1034,209,'white',10)
        c.text(42,y+33,ds[j],21,700)
        for k,e in enumerate(ENGINES):
            part=select(data,dataset=d,engine=e,task='page')
            vals=[median(sum(float(x[z]) for z in cols) for x in part) for cols in [('readMs','decodeMs'),('detMs',),('recMs','cropMs')]]
            yy=y+63+52*k
            c.text(42,yy+13,labels[k],18,600)
            left=156
            for v,col in zip(vals,colors):
                c.box(left,yy-9,v*4.17,30,col,0)
                left+=v*4.17
            c.text(1038,yy+13,' + '.join(f'{v:.1f}' for v in vals),17,600,'#294562','end')
    c.write('stages')

def density():
    data=table('density')
    c=Chart('每张图的文字框越多，识别速度越重要','按 Maomi 检测框数分组，同组对齐图片。纵轴是组内平均耗时的三轮中位数，越低越好。',524)
    for i,label in enumerate(labels):
        c.box(38+170*i,104,15,15,palette[i])
        c.text(62+170*i,118,label,16)
    for j,d in enumerate(sets):
        x=24+524*j
        c.box(x,141,506,362,'white',10)
        c.text(x+17,174,ds[j]+'  ·  毫秒/张',19,700)
        for n in [0,100,200,300,400]:
            y=427-.55*n
            c.box(x+61,y,426,1,'#cddae2',0)
            c.text(x+49,y+5,str(n),15,400,'#50657c','end')
        for i,(lo,lbl) in enumerate(zip([0,3,7,13],['0–2','3–6','7–12','≥13'])):
            a=select(data,dataset=d,task='page',min_boxes=lo)
            xx=x+114+106*i
            for k,e in enumerate(ENGINES):
                v=m(a,'mean_ms',engine=e)
                c.box(xx-37+26*k,427-.55*v,22,.55*v,palette[k],2)
            c.text(xx,456,lbl+' 框',16,600,'#19314b','middle')
            c.text(xx,483,a[0]['images']+' 张',15,400,'#50657c','middle')
    c.write('density')
if __name__=='__main__':speed();breakdown();density()
