from bench import *
psutil.Process().cpu_affinity([13,14,15])
def historical(name):
    for root,ext,dest in [(Path('results'),'.csv',raw),(base,'.bin',exp)]:
        if not (dest/(name+ext)).exists():shutil.copyfile(root/(name+ext),dest/(name+ext))
    return name
def qa():
    for m in models+run.gg:
        for mode in ['help','qa-en','qa-zh','length']:
            old=f'fast-{m}-{mode}-w4c8-r0'
            if not (base/(old+'.bin')).exists():continue
            name=api(m,mode,'new')
            print(check(name,historical(old)))
def bulk():
    for m in models[:2]:
        for r in range(3):
            name=api(m,'bulk','new',r)
            print(check(name,historical(name.replace('new-','fast-',1))))
if __name__=='__main__':
    for group in sys.argv[1:]:
        if group=='qa':qa()
        if group=='bulk':bulk()
