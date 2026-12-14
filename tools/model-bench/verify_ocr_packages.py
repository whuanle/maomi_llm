"""Check local OCR contract/family NuGet boundaries without executing model code."""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile


def verify(folder):
    report = []
    expected = {'Maomi.Runtime.Ocr': ['Maomi.Runtime'],
                'Maomi.Runtime.Ocr.PpOcrV4': ['Maomi.Runtime', 'Maomi.Runtime.Ocr']}
    for package_id, dependencies in expected.items():
        path = folder / f'{package_id}.0.1.0-alpha.1.nupkg'
        with ZipFile(path) as archive:
            spec = ET.fromstring(archive.read(f'{package_id}.nuspec'))
            actual = sorted((item.attrib['id'], item.attrib['version']) for item in spec.iter() if item.tag.rsplit('}', 1)[-1] == 'dependency')
            if actual != [(name, '0.1.0-alpha.1') for name in dependencies]:
                raise ValueError(f'Unexpected dependencies for {package_id}: {actual}')
            entries = archive.namelist()
            dlls = [name for name in entries if name.endswith('.dll')]
            if dlls != [f'lib/net10.0/{package_id}.dll']:
                raise ValueError(f'Unexpected bundled implementations: {dlls}')
            notices = [name for name in entries if name.startswith('notices/')]
            if package_id.endswith('.PpOcrV4'):
                if 'buildTransitive/Maomi.Runtime.Ocr.PpOcrV4.targets' not in entries:
                    raise ValueError('PP4 transitive notice-copy target is missing')
                if sorted(notices) != ['notices/OpenCV-Apache-2.0.txt', 'notices/OpenCV-resize-NOTICE.txt']:
                    raise ValueError('PP4 OpenCV notices are missing')
                for notice in notices:
                    source = Path('src/Maomi.Runtime.Ocr.PpOcrV4/Models/Ocr/Notices') / Path(notice).name
                    if archive.read(notice) != source.read_bytes():
                        raise ValueError('Notice bytes changed during packing')
            elif notices:
                raise ValueError('Model implementation notices leaked into shared contracts')
            report.append(dict(id=package_id, bytes=path.stat().st_size,
                               sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                               dependencies=[name for name, _ in actual], notices=notices))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--packages', type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.packages)
    (args.packages / 'ocr-package-manifest.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
