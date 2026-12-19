"""Retrieve published inputs or validate existing local copies."""
from pathlib import Path
from urllib.request import urlopen
from io import BytesIO
import numpy as np
from openpyxl import load_workbook
from astropy.io.votable import parse
from astropy.table import Table

rv_url = 'https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-026-10751-w/MediaObjects/41586_2026_10751_MOESM3_ESM.xlsx'
sid = '2885863400350524160'
gaia_url = f'https://gea.esac.esa.int/data-server/data?ID={sid}&RELEASE=Gaia%20DR4&RETRIEVAL_TYPE=EPOCH_ASTROMETRY&FORMAT=votable'
rv = Path('rv.dat')
epoch = Path('B_epoch.xml')
if not rv.exists():
    with urlopen(rv_url,timeout=180) as response:
        ws = load_workbook(BytesIO(response.read()),read_only=True,data_only=True)['RV_data']
        a = np.asarray(list(ws.values)[1:],float)[:,:3]
    assert a.shape == (23,3) and np.isfinite(a).all() and (a[:,2]>0).all()
    np.savetxt(rv,a)
a = np.loadtxt(rv)
assert a.shape == (23,3) and np.isfinite(a).all() and (a[:,2]>0).all()
if epoch.exists():
    raw = epoch.read_bytes()
else:
    with urlopen(gaia_url,timeout=180) as response:
        raw = response.read()
assert any(p.name=='source_id' and str(p.value)==sid for p in parse(BytesIO(raw)).get_first_table().params)
t = Table.read(BytesIO(raw),format='votable')
counts = [np.count_nonzero(r['used_by_agis_al'].filled(False)) for r in t]
assert (len(t),np.count_nonzero(counts),sum(counts)) == (18,16,143)
if not epoch.exists():
    epoch.write_bytes(raw)
print('Validated 23 RVs and 143 accepted CCD observations in 16 transits.')
