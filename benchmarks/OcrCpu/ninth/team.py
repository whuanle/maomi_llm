"""Experimental worker reuse across layers. Private prototype only."""
from packing import *
def team(root,mode):
    policy(root,5)
    f=root/onnx/'ImageOperations.cs'
    change(f,'        try { Execute(cpu, arena, ct, stop, work); }','''        try
        {
            if (work == null) Execute(cpu, arena, ct, stop, null);
            else work.RunTeam(this, cpu, arena, ct, stop);
        }''')
    change(f,'        protected override void Drain()', (B/'ninth/Team.cs.txt').read_text(encoding='utf-8-sig')+'\n        private void Process()')
    change(f,'            int workers = Math.Min(limit, AvailableWorkers);','            int workers = _image == null ? Math.Min(limit, AvailableWorkers) : _degree;')
    change(f,'            Enter();\n            try\n            {\n                _plan = plan;', '''            if (_image == null) Enter();
            try
            {
                _plan = plan;''')
    change(f,'                _ct = default;\n                Exit();','                _ct = default;\n                if (_image == null) Exit();')
    change(f,'                RunWorkers(Math.Min(count, workers));','''                if (_image == null) RunWorkers(Math.Min(count, workers));
                else RunLayer();''')
    if mode=='step-team':descent(f)
    if mode=='hybrid':
        change(f,'if (work == null) Execute(cpu, arena, ct, stop, null);','if (work == null || Volatile.Read(ref _activeImages) > 1) Execute(cpu, arena, ct, stop, work);')
if __name__=='__main__':
    for k in sys.argv[1:]:
        if k=='test':
            matrix('teamtest',[(k,w,4) for w in (1,2) for k in ['even','team','step-team','hybrid']],['rctw'],2)
        else:
            root=restore(k)
            team(root,k)
            build(k,root)
