"""Load monthly communities after chloroplast/mitochondria exclusion."""
from __future__ import annotations

from load_communities import load_all, prepare
from taxonomy import load_taxonomy
from bootstrap_tables import organelle_hits, filter_Xm


def load_filtered_sites():
    sites = load_all("F4")
    out = {}
    for site, (Xm, env) in sites.items():
        tax = load_taxonomy(site)
        drop_ids = set(organelle_hits(tax)["feature_id"].astype(str))
        Xm_f = filter_Xm(Xm, drop_ids)
        X, st, months, years, dates, yms = prepare(Xm_f, env)
        out[site] = {
            "Xm": Xm_f,
            "env": env,
            "X": X,
            "st": st,
            "months": months,
            "years": years,
            "dates": dates,
        }
    return out
