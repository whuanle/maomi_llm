"""Local-package integration checks, including optimized-Python corruption gates."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = ROOT / 'artifacts/ocr-ppocrv4-family/packages'
TOOL = ROOT / 'tools/model-bench/verify_ocr_packages.py'


@unittest.skipUnless((PACKAGES/'Maomi.Runtime.Ocr.PpOcrV4.0.1.0-alpha.1.nupkg').is_file(), 'Pack OCR family first')
class OcrPackageBoundaries(unittest.TestCase):
    def invoke(self, folder, optimized):
        return subprocess.run([sys.executable, *(['-O'] if optimized else []), str(TOOL), '--packages', str(folder)],
                              cwd=ROOT, capture_output=True, timeout=30)

    def test_real_packages_pass_both_modes(self):
        for optimized in (False, True):
            result = self.invoke(PACKAGES, optimized)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_corrupt_notice_target_or_dependency_is_rejected_both_modes(self):
        for mutation in ('notice', 'target', 'dependency'):
            for optimized in (False, True):
                with self.subTest(mutation=mutation, optimized=optimized), tempfile.TemporaryDirectory() as temporary:
                    folder = Path(temporary)
                    for source in PACKAGES.glob('Maomi.Runtime.Ocr*.nupkg'):
                        shutil.copyfile(source, folder/source.name)
                    package = folder / ('Maomi.Runtime.Ocr.0.1.0-alpha.1.nupkg' if mutation == 'dependency' else 'Maomi.Runtime.Ocr.PpOcrV4.0.1.0-alpha.1.nupkg')
                    with ZipFile(package) as archive:
                        entries = {entry.filename: archive.read(entry) for entry in archive.infolist()}
                    if mutation == 'notice':
                        entries['notices/OpenCV-resize-NOTICE.txt'] = b'corrupt notice'
                    elif mutation == 'target':
                        del entries['buildTransitive/Maomi.Runtime.Ocr.PpOcrV4.targets']
                    else:
                        name = 'Maomi.Runtime.Ocr.nuspec'
                        entries[name] = entries[name].replace(b'id="Maomi.Runtime"', b'id="Maomi.Runtime.Ocr.PpOcrV4"')
                    with ZipFile(package, 'w') as archive:
                        for name, content in entries.items():
                            archive.writestr(name, content)
                    result = self.invoke(folder, optimized)
                    self.assertNotEqual(result.returncode, 0, 'Corruption was accepted')


if __name__ == '__main__':
    unittest.main()
