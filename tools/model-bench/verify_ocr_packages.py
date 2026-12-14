"""Check local OCR contract/family NuGet boundaries without executing model code."""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
PROPS = ET.parse(ROOT / 'Directory.Build.props')
VERSION = PROPS.findtext('.//MaomiPackageVersion')
FRAMEWORKS = PROPS.findtext('.//MaomiTargetFrameworks').split(';')


def verify(folder):
    report = []
    expected = {'Maomi.LLM.Runtime.Ocr': ['Maomi.LLM.Runtime'],
                'Maomi.LLM.Runtime.Ocr.PaddleCtc': ['Maomi.LLM.Runtime', 'Maomi.LLM.Runtime.Ocr'],
                'Maomi.LLM.Runtime.Ocr.PpOcrV4': ['Maomi.LLM.Runtime', 'Maomi.LLM.Runtime.Ocr', 'Maomi.LLM.Runtime.Ocr.PaddleCtc']}
    for package_id, dependencies in expected.items():
        path = folder / f'{package_id}.{VERSION}.nupkg'
        with ZipFile(path) as archive:
            spec = ET.fromstring(archive.read(f'{package_id}.nuspec'))
            groups = spec.findall('.//{*}dependencies/{*}group')
            if sorted(g.attrib['targetFramework'] for g in groups) != sorted(FRAMEWORKS):
                raise ValueError(f'Unexpected framework groups for {package_id}')
            for group in groups:
                actual = sorted((item.attrib['id'], item.attrib['version']) for item in group.findall('{*}dependency'))
                if actual != [(name, f'[{VERSION}]') for name in dependencies]:
                    raise ValueError(f'Unexpected dependencies for {package_id}: {actual}')
            entries = archive.namelist()
            dlls = [name for name in entries if name.endswith('.dll')]
            if sorted(dlls) != sorted(f'lib/{tfm}/{package_id}.dll' for tfm in FRAMEWORKS):
                raise ValueError(f'Unexpected bundled implementations: {dlls}')
            notices = [name for name in entries if name.startswith('notices/')]
            if package_id.endswith(('.PaddleCtc', '.PpOcrV4')):
                if package_id.endswith('.PaddleCtc') and f'buildTransitive/{package_id}.targets' not in entries:
                    raise ValueError('PaddleCtc transitive notice-copy target is missing')
                if sorted(notices) != ['notices/OpenCV-Apache-2.0.txt', 'notices/OpenCV-resize-NOTICE.txt']:
                    raise ValueError(f'{package_id} OpenCV notices are missing')
                for notice in notices:
                    subdir = 'Notices' if package_id.endswith('.PaddleCtc') else 'Models/Ocr/Notices'
                    source = ROOT / 'src' / package_id / subdir / Path(notice).name
                    if archive.read(notice) != source.read_bytes():
                        raise ValueError('Notice bytes changed during packing')
            elif notices:
                raise ValueError('Model implementation notices leaked into shared contracts')
            report.append(dict(id=package_id, bytes=path.stat().st_size,
                               sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                               dependencies=dependencies, notices=notices))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--packages', type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.packages)
    (args.packages / 'ocr-package-manifest.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
