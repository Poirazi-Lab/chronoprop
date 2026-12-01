"""Download the per-run results behind the paper's figures into ``paper/data/``.

    python paper/fetch_data.py                  # every figure (about 51 MB)
    python paper/fetch_data.py --fig 3 4        # only what Figs. 3 and 4 need
    python paper/fetch_data.py --from DIR       # use archives already downloaded to DIR

One archive per figure, from the paper's Zenodo record, checked against its SHA-256
before it is unpacked. Each holds the final runs of that figure (one ``results.pkl``
per run: configuration, learning curves, the FI fit, run time; Fig. 6 adds the defect
evaluations) and the few derived files its scripts read. Machine names and file paths
were removed; nothing else was changed.
"""
import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from _paths import DATA

# The Zenodo record that holds the archives (10.5281/zenodo.24461579).
ZENODO_RECORD = '24461579'
URL = 'https://zenodo.org/records/{record}/files/{name}?download=1'

ARCHIVES = {
    'fig2': ('chronoprop_paper_fig2.zip',
             '3783ffd3b6cb6b73226c425002493809fb82f9809294ac574637ceee8d3f621e'),
    'fig3': ('chronoprop_paper_fig3.zip',
             'c3d9cbcc4d923ed63805420b2b969cf31d1ec9fc164eb6a9ef47aba441ac3ba9'),
    'fig4': ('chronoprop_paper_fig4.zip',
             '8294d44f88dfb4038d7fc00fe57e1e774efbf7ec5984935093bf6aa847bbebdc'),
    'fig4_s7': ('chronoprop_paper_fig4_s7.zip',
                '949798469d92f4ba14d295f3e21af3f98cb77034ff0e95f88dc7fb3996eda23d'),
    'fig5': ('chronoprop_paper_fig5.zip',
             '9cc52cc6fe813b98eeee6e35e8ea8fa61b976c8a675a12f157559eb127bcfdfc'),
    'fig6': ('chronoprop_paper_fig6.zip',
             '32c44c40935fc4e6df622902ba8e24092cfb2938bb78a14a0d579f211f7d23f0'),
}
KEYS = {'2': ['fig2'], '3': ['fig3'], '4': ['fig4', 'fig3'], 's7': ['fig4_s7'],
        '7': ['fig4_s7'], '5': ['fig5'], '6': ['fig6']}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def get(fig, source):
    name, digest = ARCHIVES[fig]
    if (DATA / fig / 'sim_data').is_dir():
        print(f'{fig}: already in {DATA / fig}')
        return
    DATA.mkdir(parents=True, exist_ok=True)
    if source is not None:
        archive = Path(source) / name
    else:
        if ZENODO_RECORD is None:
            sys.exit('The Zenodo record is not public yet: pass --from DIR with the archives.')
        archive = DATA / name
        url = URL.format(record=ZENODO_RECORD, name=name)
        print(f'{fig}: downloading {url}')
        with urllib.request.urlopen(url) as r, open(archive, 'wb') as f:
            shutil.copyfileobj(r, f)
    if sha256(archive) != digest:
        sys.exit(f'{archive}: SHA-256 does not match the published archive')
    with zipfile.ZipFile(archive) as zf:
        for m in zf.namelist():
            p = Path(m)
            if p.is_absolute() or '..' in p.parts or p.parts[0] != fig:
                sys.exit(f'{archive}: unexpected entry {m}')
        zf.extractall(DATA)
    n = sum(1 for _ in (DATA / fig).rglob('results.pkl'))
    print(f'{fig}: {n} runs -> {DATA / fig}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--fig', nargs='+', choices=sorted(KEYS), help='figure keys (default: all)')
    ap.add_argument('--from', dest='source', default=None,
                    help='folder holding the archives, instead of downloading them')
    args = ap.parse_args()
    figs = list(ARCHIVES) if not args.fig else list(dict.fromkeys(
        f for k in args.fig for f in KEYS[k]))
    for fig in figs:
        get(fig, args.source)


if __name__ == '__main__':
    main()
