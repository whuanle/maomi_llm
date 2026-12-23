"""Recalculate the fifth round from the accepted runs and original data."""
import sys
from fifth import O,F,H,ACCEPT,FINAL
from fifth_http import S
from fourth_report import trials,inference,web,write,memory_windows,read

groups=("f5-index","f5-panels","f5-check","f5-layout","f5-swish","f5-address")

if __name__=="__main__":
    for stage in sys.argv[1:] or ("trials","inference","web"):
        if stage=="trials":trials(groups,O)
        elif stage=="final":
            inference(ACCEPT,FINAL,"fourth","f5addr","fourth-net","addr-proof",False)
            web(H/ACCEPT,ACCEPT,FINAL,"fourth",False)
        elif stage=="inference":inference(F,O,"fourth","fifth","fourth-net","five-proof",False)
        elif stage=="web":web(S,F,O,"fourth",False)
        # Optional single-process endurance series is never part of the medians.
        elif stage in ("long","endurance"):
            e,out=("fifth",O) if stage=="long" else ("f5addr",FINAL)
            d=H/f"five-long/{e}-c8-r0-x24"
            s=read(d/"summary.json")
            assert s["success"]==s["total"]==2400 and s["lines"]==70872
            write("memory.csv",memory_windows(d,e,s),out)
        else:raise ValueError(stage)
