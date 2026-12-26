"""Archive or verify raw timing logs. Never write over different working results."""
from run import *
import re,sys
pattern=re.compile(r'^[a-zA-Z0-9_.-]+-r[0-9]+[-a-z0-9]*\.(csv|time|json)$')
archive=out/'requests.zip'
def bundle():
    with zipfile.ZipFile(archive,'w') as z:
        for f in sorted(out.iterdir()):
            if pattern.fullmatch(f.name):
                z.writestr(zipfile.ZipInfo(f.name),f.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    (out/'requests.sha256').write_text(digest(archive)+'\n')
def check(extract=False):
    assert digest(archive)==(out/'requests.sha256').read_text().strip()
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            assert pattern.fullmatch(name),name
            data=z.read(name)
            dest=out/name
            if dest.exists():
                if data!=dest.read_bytes():raise ValueError(f'Conflicting result {name}')
            elif extract:dest.write_bytes(data)
        print(len(z.namelist()),digest(archive))
if __name__=='__main__':
    if 'pack' in sys.argv:bundle()
    check('unpack' in sys.argv)
