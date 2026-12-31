# SPDX-License-Identifier: MIT
"""What a study's non-host reads were.

Reads that do not align to the host are reported by cause rather than by the
reference record that matched: an organism said to be present, a laboratory
construct, a vaccine antigen, a culture contaminant, a reagent or water
organism, the sequencing control, or reads that are not sequence from the
sample at all. Where the cause is an organism, its kingdom comes beside the
cause rather than above it, since the same bacterium is reagent background in
one sample and an infection in another.

The calls come from the catalog (``GET /api/gse/<GSE>/nonhost``) rather than
from rules carried here, so there is one classifier to keep in step rather than
two. A sample is the unit: these are facts about samples, not per-cell counts.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    import pandas as pd


_KINGDOMS = {
    "bacteria": "bacteria",
    "bacterial": "bacteria",
    "bacterium": "bacteria",
    "fungi": "fungi",
    "fungal": "fungi",
    "fungus": "fungi",
    "yeast": "fungi",
    "viruses": "viruses",
    "virus": "viruses",
    "viral": "viruses",
}


class SingletNonHostError(RuntimeError):
    """Raised when the non-host endpoint cannot be reached."""


def nonhost(
    accession: str, *, kingdom: Optional[str] = None, cause: Optional[str] = None
) -> "pd.DataFrame":
    """What the non-host reads of a study or sample were, one row per sample and cause.

    Parameters
    ----------
    accession : str
        A study (``"GSE138867"``) or one of its samples (``"GSM4120733"``); a
        sample is looked up through its study and filtered to that sample.
    kingdom : str, optional
        Keep only rows whose organism is this kingdom (``"bacteria"``,
        ``"fungi"``, ``"viruses"``). Rows whose cause is not an organism carry
        no kingdom and are dropped by this filter.
    cause : str, optional
        Keep only rows at or under this cause, by identifier or label
        (``"construct"`` keeps every vector, ``"culture.mycoplasma"`` keeps
        mycoplasma alone). Matching is on the cause's own path, so a group
        keeps everything under it.

    Returns
    -------
    pandas.DataFrame
        Columns ``gsm_id``, ``gse_id``, ``cause`` (the identifier), ``label``,
        ``group`` (the top of its path), ``kingdom``, ``record`` (the reference
        record the reads matched). Empty, with those columns, when the study
        has nothing confirmed.

    Raises
    ------
    SingletNonHostError
        If the endpoint cannot be reached or answers with an error.
    ValueError
        If *accession* is not a GEO study or sample accession.

    Notes
    -----
    Read and UMI counts per record are not here: they are in the study facts
    the website reads, ``https://data.singlet.bio/s1/f/<GSE>.json``. A record
    match the curators have not settled is left out rather than reported, and a
    cause nothing has been screened against yet is absent rather than zero.

    Examples
    --------
    >>> import singlet
    >>> singlet.nonhost("GSE138867")                      # doctest: +SKIP
    >>> singlet.nonhost("GSE138867", cause="construct")   # doctest: +SKIP
    >>> singlet.nonhost("GSE138867", kingdom="bacteria")  # doctest: +SKIP
    """
    import pandas as pd

    from singlet.find import _api_base, _request_headers

    acc = str(accession or "").strip().upper()
    if not acc.startswith(("GSE", "GSM")):
        raise ValueError(f"nonhost() needs a GEO study or sample accession, got {accession!r}")
    gse, one_sample = (acc, None) if acc.startswith("GSE") else (_study_of(acc), acc)

    url = f"{_api_base()}/gse/{urllib.parse.quote(gse)}/nonhost"
    req = urllib.request.Request(url, headers=_request_headers())
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.load(resp)
    except urllib.error.HTTPError as e:
        raise SingletNonHostError(f"{url} answered {e.code}") from e
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise SingletNonHostError(f"could not read {url}: {e}") from e

    rows = []
    for sample in payload.get("samples") or []:
        gsm = str(sample.get("gsm_id") or "")
        if one_sample and gsm != one_sample:
            continue
        for item in sample.get("items") or []:
            path = [str(p) for p in (item.get("path") or [])]
            rows.append(
                {
                    "gsm_id": gsm,
                    "gse_id": gse,
                    "cause": str(item.get("id") or ""),
                    "label": str(item.get("label") or ""),
                    "group": path[0] if path else "",
                    "kingdom": (
                        str(item["kingdom"]).split(".")[-1] if item.get("kingdom") else None
                    ),
                    "record": item.get("record"),
                    "_path": path,
                }
            )

    df = pd.DataFrame(
        rows, columns=["gsm_id", "gse_id", "cause", "label", "group", "kingdom", "record", "_path"]
    )
    if cause:
        want = str(cause).strip().lower()
        labels = {
            str(v.get("id", "")).lower(): str(v.get("label", "")).lower()
            for v in payload.get("vocabulary") or []
        }
        ids = {i for i, name in labels.items() if want in (i, name)} or {want}
        df = df[df["_path"].apply(lambda p: any(str(x).lower() in ids for x in p))]
    if kingdom:
        df = df[
            df["kingdom"]
            == _KINGDOMS.get(str(kingdom).strip().lower(), str(kingdom).strip().lower())
        ]
    return df.drop(columns=["_path"]).reset_index(drop=True)


def _study_of(gsm: str) -> str:
    """The study a sample belongs to, from the offline snapshot or the live API."""
    from singlet._catalog import info

    rec = info(gsm)
    gse = (rec or {}).get("gse_id")
    if not gse:
        raise SingletNonHostError(f"the study of {gsm} is not known here; pass its GSE instead")
    return str(gse)
