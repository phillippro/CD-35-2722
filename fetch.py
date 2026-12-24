"""Retrieve published inputs or validate existing local copies."""

import argparse
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from astropy.io.votable import parse
from astropy.table import Table

RV_URL = "https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-026-10751-w/MediaObjects/41586_2026_10751_MOESM3_ESM.xlsx"
SOURCE_ID = "2885863400350524160"
GAIA_URL = f"https://gea.esac.esa.int/data-server/data?ID={SOURCE_ID}&RELEASE=Gaia%20DR4&RETRIEVAL_TYPE=EPOCH_ASTROMETRY&FORMAT=votable"


def fetch_rv(path=Path("rv.dat")):
    if path.exists():
        data = np.loadtxt(path)
    else:
        from openpyxl import load_workbook

        with urlopen(RV_URL, timeout=180) as response:
            book = load_workbook(
                BytesIO(response.read()), read_only=True, data_only=True
            )
            data = np.asarray(list(book["RV_data"].values)[1:], float)[:, :3]
            book.close()
    if (
        data.shape != (23, 3)
        or not np.isfinite(data).all()
        or not (data[:, 2] > 0).all()
    ):
        raise ValueError(
            "Expected 23 finite RV measurements with positive uncertainties"
        )
    if not path.exists():
        np.savetxt(path, data)


def fetch_gaia(path=Path("B_epoch.xml")):
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(GAIA_URL, timeout=180) as response:
            raw = response.read()
    params = parse(BytesIO(raw)).get_first_table().params
    if not any(p.name == "source_id" and str(p.value) == SOURCE_ID for p in params):
        raise ValueError("Wrong Gaia source for CD-35 2722 B")
    t = Table.read(BytesIO(raw), format="votable")
    counts = [np.count_nonzero(r["used_by_agis_al"].filled(False)) for r in t]
    if (len(t), np.count_nonzero(counts), sum(counts)) != (18, 16, 143):
        raise ValueError("Unexpected Gaia transit or CCD count")
    if not path.exists():
        path.write_bytes(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gaia-only",
        action="store_true",
        help="Skip the RV archive and cached RV data",
    )
    args = parser.parse_args()
    if not args.gaia_only:
        fetch_rv()
    fetch_gaia()
    prefix = "" if args.gaia_only else "23 RVs and "
    print(f"Validated {prefix}143 accepted CCD observations in 16 transits.")
