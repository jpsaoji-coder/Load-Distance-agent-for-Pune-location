"""Load-distance engine (no Streamlit code here, so it can be tested on its own).

Load-distance score of a facility j = sum over orders i of  load_i x distance_ij
Transport cost                      = load-distance score x cost per unit-km
"""
import numpy as np
import pandas as pd

R_EARTH = 6371.0088  # km


def haversine(lat1, lng1, lat2, lng2):
    """Great-circle distance in km (works on numpy arrays)."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlmb = np.radians(np.asarray(lng2, dtype=float) - np.asarray(lng1, dtype=float))
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(a))


def distance_matrix(o_lat, o_lng, f_lat, f_lng, factor=1.0):
    """orders x facilities distance matrix in km. factor > 1 approximates road distance."""
    o_lat, o_lng = np.asarray(o_lat, float), np.asarray(o_lng, float)
    f_lat, f_lng = np.asarray(f_lat, float), np.asarray(f_lng, float)
    return haversine(o_lat[:, None], o_lng[:, None], f_lat[None, :], f_lng[None, :]) * factor


def evaluate_order(lat, lng, qty, facs, rate, factor):
    """Load-distance comparison of one order against every facility."""
    d = distance_matrix([lat], [lng], facs["Lat"], facs["Lng"], factor)[0]
    ld = d * qty
    return pd.DataFrame({
        "Facility": facs["Name"].values,
        "Distance (km)": d,
        "Load (units)": float(qty),
        "Load x distance": ld,
        "Transport cost (₹)": ld * rate,
    })


def total_cost(orders, f_lat, f_lng, rate, factor):
    """Total cost when every order is served by its cheapest (nearest) facility."""
    if len(orders) == 0:
        return 0.0
    d = distance_matrix(orders["lat"], orders["lng"], f_lat, f_lng, factor)
    return float((d.min(axis=1) * orders["qty"].astype(float).values).sum() * rate)


def assignment_table(orders, facs, rate, factor):
    """Per-facility load, load-distance and cost for the current order book."""
    d = distance_matrix(orders["lat"], orders["lng"], facs["Lat"], facs["Lng"], factor)
    nearest = d.argmin(axis=1)
    qty = orders["qty"].astype(float).values
    rows = []
    for j, name in enumerate(facs["Name"]):
        m = nearest == j
        ld = float((d[m, j] * qty[m]).sum())
        rows.append({"Facility": name, "Orders": int(m.sum()), "Load (units)": float(qty[m].sum()),
                     "Load x distance": ld, "Transport cost (₹)": ld * rate})
    return pd.DataFrame(rows)


def kmeans(lat, lng, w, k, iters=30):
    """Weighted k-means on coordinates (farthest-point start, deterministic)."""
    lat, lng, w = (np.asarray(x, float) for x in (lat, lng, w))
    first = int(np.argmax(w))
    c = [(lat[first], lng[first])]
    while len(c) < k:
        d = np.min([haversine(lat, lng, a, b) for a, b in c], axis=0)
        i = int(np.argmax(d))
        c.append((lat[i], lng[i]))
    c = np.array(c)
    for _ in range(iters):
        d = np.stack([haversine(lat, lng, a, b) for a, b in c], axis=1)
        lab = d.argmin(axis=1)
        for j in range(len(c)):
            m = lab == j
            if w[m].sum() > 0:
                c[j] = (np.average(lat[m], weights=w[m]), np.average(lng[m], weights=w[m]))
    return [tuple(x) for x in c]


def _refine(c, lat, lng, w, f_lat, f_lng, iters=40):
    """Weiszfeld refinement: move the site to the load-weighted median of the orders it would serve."""
    a, b = c
    d_f = np.min([haversine(lat, lng, x, y) for x, y in zip(f_lat, f_lng)], axis=0)
    for _ in range(iters):
        d_c = haversine(lat, lng, a, b)
        m = d_c < d_f
        if not m.any():
            break
        wt = w[m] / np.maximum(d_c[m], 1e-3)
        a, b = np.sum(wt * lat[m]) / wt.sum(), np.sum(wt * lng[m]) / wt.sum()
    return (a, b)


def suggest_site(orders, facs, rate, factor, min_saving=0.03):
    """Propose one extra storage site that cuts total transport cost the most.

    Candidates: centre of gravity of all orders + weighted k-means centres (k = 2..4),
    each refined with Weiszfeld iterations. Returns None if there are no orders.
    """
    if len(orders) == 0:
        return None
    lat, lng = orders["lat"].astype(float).values, orders["lng"].astype(float).values
    w = orders["qty"].astype(float).values
    f_lat, f_lng = facs["Lat"].astype(float).values, facs["Lng"].astype(float).values
    base = total_cost(orders, f_lat, f_lng, rate, factor)
    cands = [(np.average(lat, weights=w), np.average(lng, weights=w))]
    for k in (2, 3, 4):
        if len(orders) >= k:
            cands += kmeans(lat, lng, w, k)
    cands += [_refine(c, lat, lng, w, f_lat, f_lng) for c in list(cands)]
    best, best_cost = None, base
    for a, b in cands:
        t = total_cost(orders, np.append(f_lat, a), np.append(f_lng, b), rate, factor)
        if t < best_cost:
            best, best_cost = (a, b), t
    if best is None:
        return {"recommended": False, "base": base, "new": base, "saving_pct": 0.0}
    d_new = haversine(lat, lng, *best)
    d_old = np.min([haversine(lat, lng, x, y) for x, y in zip(f_lat, f_lng)], axis=0)
    share = float(w[d_new < d_old].sum() / w.sum())
    saving = (base - best_cost) / base if base > 0 else 0.0
    return {"recommended": saving >= min_saving, "lat": float(best[0]), "lng": float(best[1]),
            "base": base, "new": best_cost, "saving_pct": saving * 100, "share_pct": share * 100}
