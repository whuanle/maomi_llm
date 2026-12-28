"""Optional post-render checks against a local docs dev server. Needs beautifulsoup4."""
from run import *
from bs4 import BeautifulSoup
from urllib.parse import urlsplit,unquote
from functools import lru_cache
from urllib.request import build_opener,ProxyHandler
import xml.etree.ElementTree as ET
import re
base=sys.argv[1] if len(sys.argv)>1 else 'http://127.0.0.1:18594'
http=build_opener(ProxyHandler({}))
@lru_cache(None)
def fetch(path):
    assert path.startswith('/') and not path.startswith('//')
    with http.open(base+path,timeout=100) as r:
        assert r.status==200
        return r.read()
site=Path(os.getenv('MAOMI_DOCS','F:/workspace/maomi-docs/docs'))
for lang in ['zh','en']:
    module=f'/{lang}/maomi_runtime/'
    for page in ['10-embedding-eval','01-download','05-search','appendix/01-model-performance','appendix/04-benchmarks']:
        path=module+page
        html=BeautifulSoup(fetch(path),'html.parser')
        print(path,html.title.text,flush=True)
        assert html.find('h1') and len(html.find_all('h1'))==1
        if page=='10-embedding-eval':
            assert '3,600' in html.get_text() or '1,000' in html.get_text()
            images={el['src'] for el in html.find_all('img',src=True) if 'embedding-cpu-' in el['src']}
            assert len(images)==7,images
            if '--r2' in sys.argv:
                more={el['src'] for el in html.find_all('img',src=True) if 'embedding-r2-' in el['src']}
                assert len(more)==7,more
                images.update(more)
            if '--r3' in sys.argv:
                more={el['src'] for el in html.find_all('img',src=True) if 'embedding-r3-' in el['src']}
                assert len(more)==7,more
                images.update(more)
            for url in images:
                f=site/lang/'maomi_runtime/images'/url.split('/')[-1]
                blob=fetch(url)
                assert f.read_bytes()==blob,url
                ET.fromstring(blob)
            for el in html.select('a[href]'):
                url=el['href']
                if '/api/docs/' in url and 'embedding-' in url and url.startswith('/'):fetch(url)
                if url.startswith('#') and len(url)>1:
                    assert html.find(id=unquote(url[1:])),url
        if page=='appendix/04-benchmarks':
            files={el['href'] for el in html.select('a[href]') if 'embedding-cpu-' in el['href']}
            assert len(files)==6,files
            if '--r2' in sys.argv:
                added={el['href'] for el in html.select('a[href]') if 'embedding-r2-' in el['href']}
                assert len(added)==6,added
                for url in added:
                    name=url.split('/')[-1].removeprefix('embedding-r2-')
                    assert fetch(url)==(Path('round2')/name).read_bytes(),url
            if '--r3' in sys.argv:
                added={el['href'] for el in html.select('a[href]') if 'embedding-r3-' in el['href']}
                assert len(added)==7,added
                for url in added:
                    name=url.split('/')[-1].removeprefix('embedding-r3-')
                    assert fetch(url)==(Path('round3')/name).read_bytes(),url
            for url in files:
                name=url.split('/')[-1].removeprefix('embedding-cpu-')
                assert fetch(url)==(out/name).read_bytes(),url
    print('PASS',lang,flush=True)
