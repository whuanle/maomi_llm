"""Recompute the tables from the compressed logs in a new directory, with no model loading."""
from pathlib import Path
import tempfile,shutil,subprocess,sys
root=Path(__file__).resolve().parent
files=['summary.csv','rounds.csv','lengths.csv','streams.csv','requests.csv','RESULTS.md']
with tempfile.TemporaryDirectory() as temp:
    bench=Path(temp)
    work=bench/'round3'
    work.mkdir()
    (bench/'round2').mkdir()
    (bench/'results').mkdir()
    for x in ['metrics.py','stats.py','quality.py','run.py','prepare.py','round2/report2.py','round2/summarize.py',
              'round2/summary.csv','results/summary.csv','results/retrieval.csv']:
        shutil.copyfile(root.parent/x,bench/x)
    for x in ['summary.py','report3.py','audit.py','requests.zip','requests.sha256','vectors.zip',
              'matched.csv','matched-errors.csv','retrieval.csv','numeric.csv']:
        shutil.copyfile(root/x,work/x)
    for cmd in (['summary.py','unpack'],['report3.py'],['audit.py']):
        subprocess.run([sys.executable,work/cmd[0],*cmd[1:]],cwd=bench,check=True)
    for name in files:
        assert (work/name).read_bytes()==(root/name).read_bytes(),name
        print('PASS',name)
