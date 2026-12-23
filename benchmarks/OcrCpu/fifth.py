"""Round five. Always run performance series sequentially on a quiet host."""
import sys
from fourth import A,B,M,H,proof,rounds
from fourth_widths import verify

F="five-accept"
O=B/"fifth"
O.mkdir(exist_ok=True)
networks=("fourth-net","fifth-net")
FINAL=O/"final"
FINAL.mkdir(exist_ok=True)
ACCEPT="addr-accept"
def final():
    pair=("fourth-net","f5addr-net")
    proof(pair[1],"addr-proof")
    verify(pair,"addr",FINAL)
    for task in ("rec-net","crop","single","page"):
        rounds(task,folder=ACCEPT,versions=("fourth","f5addr"),networks=pair,rgb=False)

if __name__=="__main__":
    for stage in sys.argv[1:]:
        if stage=="final":final()
        elif stage=="proof":
            proof("fifth-net","five-proof")
            verify(networks,"five",O)
        elif stage in ("rec-net","crop","page","single"):
            rounds(stage,folder=F,versions=("fourth","fifth"),networks=networks,rgb=False)
        else:raise ValueError(stage)
