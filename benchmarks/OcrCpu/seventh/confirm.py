"""Extra paired RCTW rounds at the 20% decision boundary."""
from bench import A,B,R,ROOT,DATA,CORES,DOT,M,execute,order,read
from run import D
from results import save,stat

def main():
    records=[]
    for r in range(3,8):
        manifest=order(DATA/'rctw/pages.jsonl',r)
        for key in (['ov','f7final'] if r%2 else ['f7final','ov']):
            dst=ROOT/'confirm'/f'{key}-{r}'
            if key=='ov':
                files=[R/'host/Host.dll',D/'rec-static.onnx']
                options=[1,'ov']
            else:
                files=[A/key/'Runner.dll',M/'v4.gguf']
                options=[True,'v4']
            execute(dst,['dotnet',files[0],'page',manifest,'test',dst,files[1],M/'det.onnx',4,*options],
                dict(DOT,OCR_REUSE_RGB=str(int(key!='ov'))),CORES)
            rows=read(dst/'rows.jsonl')
            assert [x['id'] for x in rows]==[x['id'] for x in read(manifest) if x['split']=='test']
            ref={x['id']:x['boxes'] for x in read(ROOT/'pages/rctw'/f'{key}-0/rows.jsonl')}
            assert all(ref[x['id']]==x['boxes'] for x in rows)
            records.append(stat('rctw','confirm',key,r,dst,120))
    save('confirm',records)

if __name__=='__main__':main()
