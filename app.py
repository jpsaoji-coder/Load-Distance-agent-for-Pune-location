import io
import json
import math
import re
import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from geopy.geocoders import Nominatim

import engine

st.set_page_config(page_title="Load-Distance Storage Agent (Pune)", page_icon="📦", layout="wide")

COORD = re.compile(r"^\s*(-?\d{1,2}\.\d+)\s*,\s*(-?\d{1,3}\.\d+)\s*$")
ORDER_COLS = ["address", "lat", "lng", "qty"]
DEFAULT_FAC = pd.DataFrame(
    [
        ["Hadapsar Warehouse", "Hadapsar Industrial Estate, Pune", 18.5089, 73.9259],
        ["Chakan Hub", "Chakan MIDC, Pune", 18.7603, 73.8630],
        ["Bhosari Depot", "Bhosari MIDC, Pune", 18.6419, 73.8465],
        ["Warje Store", "Warje, Pune", 18.4829, 73.8012],
        ["Hinjewadi Yard", "Hinjewadi Phase 1, Pune", 18.5912, 73.7389],
    ],
    columns=["Name", "Address", "Lat", "Lng"],
)
SAMPLE = [
    ("Wagholi", 18.5679, 73.9778, 30), ("Wagholi", 18.5679, 73.9778, 25), ("Wagholi", 18.5679, 73.9778, 35),
    ("Lohegaon", 18.5937, 73.9167, 20), ("Lohegaon", 18.5937, 73.9167, 28), ("Kharadi", 18.5515, 73.9400, 22),
    ("Kharadi", 18.5515, 73.9400, 18), ("Loni Kalbhor", 18.4760, 74.0237, 15), ("Loni Kalbhor", 18.4760, 74.0237, 24),
    ("Uruli Kanchan", 18.4690, 74.1470, 12), ("Hadapsar", 18.5089, 73.9259, 16), ("Shivajinagar", 18.5308, 73.8475, 14),
    ("Kothrud", 18.5074, 73.8077, 10), ("Pimpri", 18.6279, 73.7997, 18), ("Hinjewadi", 18.5912, 73.7389, 21),
    ("Chakan", 18.7603, 73.8630, 9), ("Baner", 18.5590, 73.7868, 13), ("Katraj", 18.4575, 73.8677, 11),
]

# ---------------------------------------------------------------- state
ss = st.session_state
ss.setdefault("fac_df", DEFAULT_FAC.copy())
ss.setdefault("fac_ver", 0)
ss.setdefault("orders", pd.DataFrame(columns=ORDER_COLS))
ss.setdefault("last", None)


# ---------------------------------------------------------------- geocoding
@st.cache_resource
def get_geocoder():
    return Nominatim(user_agent="mba-load-distance-agent/1.0")


@st.cache_data(show_spinner=False, ttl=86400)
def _lookup(query):
    loc = get_geocoder().geocode(query, timeout=10)  # errors are raised, so they are not cached
    return None if loc is None else (loc.latitude, loc.longitude, loc.address)


@st.cache_data(show_spinner=False, ttl=86400)
def _google_lookup(query, key):
    import requests
    r = requests.get("https://maps.googleapis.com/maps/api/geocode/json",
                     params={"address": query, "key": key}, timeout=10).json()
    if r.get("status") == "OK":
        x = r["results"][0]
        return x["geometry"]["location"]["lat"], x["geometry"]["location"]["lng"], x["formatted_address"]
    if r.get("status") == "ZERO_RESULTS":
        return None
    raise RuntimeError(r.get("status", "geocoding error"))  # errors are raised, so they are not cached


@st.cache_data(show_spinner=False, ttl=86400)
def _reverse(lat, lng):
    loc = get_geocoder().reverse((lat, lng), timeout=10)
    return loc.address if loc else None


def geocode(text, hint):
    """Return (lat, lng, label) or None. Accepts an address or 'lat, lng'."""
    if text is None or pd.isna(text) or not str(text).strip():
        return None
    text = str(text).strip()
    m = COORD.match(text)
    if m:
        return float(m[1]), float(m[2]), text
    q = f"{text}, {hint}" if hint and hint.lower() not in text.lower() else text
    if GKEY:  # Google Geocoding API when a key is available, otherwise (or on failure) OpenStreetMap
        try:
            res = _google_lookup(q, GKEY)
            if res:
                return res
        except Exception:
            pass
    try:
        return _lookup(q)
    except Exception:
        return None


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Model settings")
    rate = st.number_input("Transport cost per unit-km (₹)", min_value=0.0, value=2.0, step=0.5)
    factor = st.slider("Road factor", 1.0, 1.8, 1.3, 0.05,
                       help="Distances are straight-line (haversine) multiplied by this factor. "
                            "1.0 = pure straight line, about 1.3 approximates city roads.")
    hint = st.text_input("Search region hint", "Pune, India",
                         help="Added to addresses that do not already contain it, so searches stay local.")
    min_saving = st.slider("Suggest a new storage if it saves at least (%)", 1, 20, 3) / 100
    _secret = ""
    try:
        _secret = st.secrets.get("GOOGLE_MAPS_API_KEY", "")
    except Exception:
        pass
    GKEY = st.text_input("Google Maps API key (optional)", value=_secret, type="password",
                         help="Paste a key with the Maps JavaScript API (and ideally Geocoding API) enabled to get a "
                              "real Google Map and Google address lookup. Without a key the app shows an "
                              "OpenStreetMap map instead.").strip()
    st.caption("Address lookup uses OpenStreetMap Nominatim (free, about 1 request per second). "
               "You can always type coordinates as `18.5679, 73.9778` instead.")

st.title("📦 Load-distance storage agent: Pune")
st.write("Enter your storage locations, place orders, and the agent picks the cheapest facility by "
         "**load × distance × cost**. From your order history it then suggests where the next storage should go.")

tab1, tab2, tab3 = st.tabs(["1. Storage locations", "2. Place an order", "3. Network insight"])


# ---------------------------------------------------------------- helpers
def clean_facs(df):
    d = df.copy()
    d["Lat"] = pd.to_numeric(d["Lat"], errors="coerce")
    d["Lng"] = pd.to_numeric(d["Lng"], errors="coerce")
    d = d.dropna(subset=["Lat", "Lng"]).reset_index(drop=True)
    d["Name"] = [n if isinstance(n, str) and n.strip() else f"Storage {i + 1}" for i, n in enumerate(d["Name"])]
    return d


KIND_COLORS = {
    "Storage facility": "#0f6b5c",
    "Order": "#3d63a8",
    "Suggested new storage": "#d97a00",
    "Best facility (latest order)": "#8e44ad",
}


def build_map_chart(facs, orders=None, sug=None, link=None):
    """Tile-free map drawn with Altair (Vega): works even when map tiles are blocked."""
    pts = [{"label": r.Name, "lat": float(r.Lat), "lon": float(r.Lng), "kind": "Storage facility", "size": 420}
           for r in facs.itertuples()]
    lines = []
    if orders is not None and len(orders):
        d = engine.distance_matrix(orders["lat"], orders["lng"], facs["Lat"], facs["Lng"], 1.0)
        nearest = d.argmin(axis=1)
        for r, j in zip(orders.itertuples(), nearest):
            pts.append({"label": f"{r.address} ({float(r.qty):g} units)", "lat": float(r.lat), "lon": float(r.lng),
                        "kind": "Order", "size": 40 + float(r.qty) * 4})
            lines.append({"lat": float(r.lat), "lon": float(r.lng), "lat2": float(facs["Lat"][j]),
                          "lon2": float(facs["Lng"][j]), "hot": False})
    if link is not None:
        for p in pts:
            if p["kind"] == "Storage facility" and abs(p["lat"] - link["fl"]) < 1e-9 and abs(p["lon"] - link["fg"]) < 1e-9:
                p["kind"] = "Best facility (latest order)"
        lines = [dict(l, hot=True) for l in lines]
    if sug is not None:
        pts.append({"label": "Suggested new storage", "lat": float(sug["lat"]), "lon": float(sug["lng"]),
                    "kind": "Suggested new storage", "size": 520})
    P = pd.DataFrame(pts)
    pad_y = max((P.lat.max() - P.lat.min()) * 0.12, 0.02)
    pad_x = max((P.lon.max() - P.lon.min()) * 0.12, 0.02)
    x = alt.X("lon:Q", title="Longitude", scale=alt.Scale(domain=[float(P.lon.min() - pad_x), float(P.lon.max() + pad_x)], zero=False))
    y = alt.Y("lat:Q", title="Latitude", scale=alt.Scale(domain=[float(P.lat.min() - pad_y), float(P.lat.max() + pad_y)], zero=False))
    col = alt.Color("kind:N", title=None, scale=alt.Scale(domain=list(KIND_COLORS), range=list(KIND_COLORS.values())))
    layers = []
    if lines:
        layers.append(alt.Chart(pd.DataFrame(lines)).mark_rule(strokeWidth=1.2).encode(
            x=x, y=y, x2="lon2:Q", y2="lat2:Q",
            opacity=alt.condition("datum.hot", alt.value(0.9), alt.value(0.22)),
            color=alt.value("#8e44ad")))
    layers.append(alt.Chart(P).mark_circle(opacity=0.85).encode(
        x=x, y=y, color=col, size=alt.Size("size:Q", scale=None, legend=None),
        tooltip=["label", "kind", alt.Tooltip("lat:Q", format=".4f"), alt.Tooltip("lon:Q", format=".4f")]))
    L = P[P["kind"] != "Order"]
    layers.append(alt.Chart(L).mark_text(dy=-14, fontSize=12, fontWeight="bold").encode(
        x=x, y=y, text="label:N", color=alt.Color("kind:N", legend=None, scale=alt.Scale(
            domain=list(KIND_COLORS), range=list(KIND_COLORS.values())))))
    return alt.layer(*layers).properties(height=430).interactive()


GOOGLE_HTML = """<style>html,body,#map{height:100%;margin:0}</style><div id="map"></div>
<script>
const D=__DATA__;
function esc(s){return String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]))}
window.gm_authFailure=function(){document.getElementById("map").innerHTML="<p style='padding:16px;font-family:sans-serif'>Google rejected the API key. Check that the Maps JavaScript API is enabled, billing is on, and the key is allowed for this website.</p>"};
function initMap(){
 const map=new google.maps.Map(document.getElementById("map"),{center:{lat:D.facs[0].lat,lng:D.facs[0].lng},zoom:11,streetViewControl:false});
 const b=new google.maps.LatLngBounds();
 D.lines.forEach(l=>{new google.maps.Polyline({map:map,path:[{lat:l.a[0],lng:l.a[1]},{lat:l.b[0],lng:l.b[1]}],strokeColor:l.hot?"#8e44ad":"#3d63a8",strokeOpacity:l.hot?0.95:0.35,strokeWeight:l.hot?4:1.5})});
 D.orders.forEach(o=>{const p={lat:o.lat,lng:o.lng};b.extend(p);
  const m=new google.maps.Marker({map:map,position:p,title:o.n,icon:{path:google.maps.SymbolPath.CIRCLE,scale:5+Math.sqrt(o.q)*0.9,fillColor:"#3d63a8",fillOpacity:0.75,strokeColor:"#fff",strokeWeight:1}});
  const w=new google.maps.InfoWindow({content:"<b>"+esc(o.n)+"</b>"});m.addListener("click",()=>w.open(map,m))});
 function pin(x,color,tag){const p={lat:x.lat,lng:x.lng};b.extend(p);
  const m=new google.maps.Marker({map:map,position:p,title:x.n,zIndex:999,icon:{path:"M0 0C-3 -14 -12 -17 -12 -26A12 12 0 1 1 12 -26C12 -17 3 -14 0 0Z",fillColor:color,fillOpacity:1,strokeColor:"#fff",strokeWeight:1.5,scale:1,labelOrigin:new google.maps.Point(0,-26)},label:{text:tag,color:"#fff",fontWeight:"700",fontSize:"12px"}});
  const w=new google.maps.InfoWindow({content:"<b>"+esc(x.n)+"</b>",disableAutoPan:true});w.open(map,m);m.addListener("click",()=>w.open(map,m))}
 D.facs.forEach((f,i)=>pin(f,f.hot?"#8e44ad":"#0f6b5c",String(i+1)));
 if(D.sug)pin(D.sug,"#d97a00","\u2605");
 map.fitBounds(b,60);
 google.maps.event.addListenerOnce(map,"idle",()=>{if(map.getZoom()>14)map.setZoom(14)});
}
</script>
<script async src="https://maps.googleapis.com/maps/api/js?key=__KEY__&callback=initMap"></script>"""

LEAFLET_HTML = """<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>html,body,#map{height:100%;margin:0}</style><div id="map"></div>
<script>
const D=__DATA__;
function esc(s){return String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]))}
const map=L.map("map");
L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png",{maxZoom:19,attribution:"&copy; OpenStreetMap contributors"}).addTo(map);
const pts=[];
D.lines.forEach(l=>L.polyline([l.a,l.b],{color:l.hot?"#8e44ad":"#3d63a8",weight:l.hot?4:1.5,opacity:l.hot?0.95:0.35}).addTo(map));
D.orders.forEach(o=>{pts.push([o.lat,o.lng]);L.circleMarker([o.lat,o.lng],{radius:4+Math.sqrt(o.q)*0.7,color:"#fff",weight:1,fillColor:"#3d63a8",fillOpacity:0.75}).bindTooltip(esc(o.n)).addTo(map)});
function pin(x,color,tag){pts.push([x.lat,x.lng]);
 L.marker([x.lat,x.lng],{icon:L.divIcon({className:"",html:'<div style="background:'+color+';color:#fff;border:2px solid #fff;border-radius:50%;width:26px;height:26px;line-height:22px;text-align:center;font:700 12px sans-serif;box-shadow:0 1px 4px rgba(0,0,0,.4)">'+tag+'</div>',iconSize:[26,26],iconAnchor:[13,13]})}).bindTooltip(esc(x.n),{permanent:true,direction:"top",offset:[0,-14]}).addTo(map)}
D.facs.forEach((f,i)=>pin(f,f.hot?"#8e44ad":"#0f6b5c",String(i+1)));
if(D.sug)pin(D.sug,"#d97a00","\u2605");
map.fitBounds(pts,{padding:[40,40],maxZoom:14});
</script>"""


def map_payload(facs, orders=None, sug=None, link=None):
    facs = facs.reset_index(drop=True)
    F = []
    for r in facs.itertuples():
        hot = bool(link) and abs(float(r.Lat) - link["fl"]) < 1e-9 and abs(float(r.Lng) - link["fg"]) < 1e-9
        F.append({"n": str(r.Name), "lat": float(r.Lat), "lng": float(r.Lng), "hot": hot})
    O, lines = [], []
    if orders is not None and len(orders):
        d = engine.distance_matrix(orders["lat"], orders["lng"], facs["Lat"], facs["Lng"], 1.0)
        for r, j in zip(orders.itertuples(), d.argmin(axis=1)):
            O.append({"n": f"{r.address} ({float(r.qty):g} units)", "lat": float(r.lat), "lng": float(r.lng),
                      "q": float(r.qty)})
            lines.append({"a": [float(r.lat), float(r.lng)], "b": [float(facs["Lat"][j]), float(facs["Lng"][j])],
                          "hot": bool(link)})
    S = {"n": "Suggested new storage", "lat": float(sug["lat"]), "lng": float(sug["lng"])} if sug else None
    return {"facs": F, "orders": O, "lines": lines, "sug": S}


def map_html(data, key=""):
    payload = json.dumps(data).replace("</", "<\\/")
    page = GOOGLE_HTML.replace("__KEY__", key) if key else LEAFLET_HTML
    return page.replace("__DATA__", payload)


def show_map(facs, orders=None, sug=None, link=None):
    components.html(map_html(map_payload(facs, orders, sug, link), GKEY), height=500)
    st.caption(("Google Map. " if GKEY else "OpenStreetMap (add a Google Maps API key in the sidebar for Google Maps). ")
               + "Numbered pins are storage facilities (purple = best for the latest order), blue dots are orders "
                 "(bigger = larger load), the orange star is the suggested new storage.")
    with st.expander("Schematic view (no map tiles needed)"):
        try:
            st.altair_chart(build_map_chart(facs, orders, sug, link), use_container_width=True)
        except TypeError:
            st.altair_chart(build_map_chart(facs, orders, sug, link))
    with st.expander("Show coordinates"):
        st.dataframe(facs[["Name", "Lat", "Lng"]], hide_index=True)
        if sug is not None:
            st.write(f"Suggested new storage: {sug['lat']:.5f}, {sug['lng']:.5f}")


def highlight_best(df):
    best = df["Transport cost (₹)"].idxmin()
    return [["background-color: rgba(15,107,92,0.25); font-weight: 600" if i == best else "" for _ in df.columns]
            for i in df.index]


# ---------------------------------------------------------------- tab 1
with tab1:
    st.subheader("Your storage facilities")
    st.write("Edit the table, add rows with the **+** at the bottom, or delete rows. "
             "Give a name and an address, then press the button to look up the coordinates. "
             "You can also type Lat and Lng directly.")
    edited = st.data_editor(
        ss.fac_df, num_rows="dynamic", key=f"fac_ed_{ss.fac_ver}",
        column_config={
            "Name": st.column_config.TextColumn("Name", required=True),
            "Address": st.column_config.TextColumn("Address or area"),
            "Lat": st.column_config.NumberColumn("Lat", format="%.5f"),
            "Lng": st.column_config.NumberColumn("Lng", format="%.5f"),
        },
    )
    if st.button("Find coordinates from addresses", type="primary"):
        df, failed = edited.copy(), []
        bar = st.progress(0.0, text="Looking up addresses...")
        for n, (i, row) in enumerate(df.iterrows()):
            if isinstance(row["Address"], str) and row["Address"].strip():
                res = geocode(row["Address"], hint)
                if res:
                    df.loc[i, ["Lat", "Lng"]] = [res[0], res[1]]
                else:
                    failed.append(row["Address"])
                time.sleep(1.1)  # Nominatim fair-use limit
            bar.progress((n + 1) / len(df), text="Looking up addresses...")
        ss.fac_df, ss.fac_ver = df.reset_index(drop=True), ss.fac_ver + 1
        ss["fac_failed"] = failed
        st.rerun()
    if ss.get("fac_failed"):
        st.warning("Could not find: " + "; ".join(ss.fac_failed) +
                   ". Make the address more specific or type the coordinates yourself.")
        ss["fac_failed"] = []
    facs = clean_facs(edited)
    if len(facs) < 2:
        st.error("Add at least 2 storage facilities with coordinates to continue.")
    else:
        st.success(f"{len(facs)} storage facilities ready.")
        show_map(facs)

ready = len(facs) >= 2

# ---------------------------------------------------------------- tab 2
with tab2:
    if not ready:
        st.info("Set up at least 2 storage facilities in tab 1 first.")
    else:
        st.subheader("Customer order")
        with st.form("order", clear_on_submit=False):
            c1, c2 = st.columns([3, 1])
            addr = c1.text_input("Customer location", placeholder="e.g. Wagholi, Pune, or 18.5679, 73.9778")
            qty = c2.number_input("Order quantity (units)", min_value=1.0, value=20.0, step=1.0)
            submitted = st.form_submit_button("Find best storage", type="primary")
        if submitted:
            res = geocode(addr, hint)
            if not res:
                st.error("Location not found, or the lookup service is unreachable. "
                         "Try a more specific address, or type coordinates like `18.5679, 73.9778`.")
            else:
                lat, lng, label = res
                ss.orders = pd.concat(
                    [ss.orders, pd.DataFrame([{"address": addr.strip(), "lat": lat, "lng": lng, "qty": qty}])],
                    ignore_index=True)
                ss.last = {"addr": addr.strip(), "label": label, "lat": lat, "lng": lng, "qty": qty}
        if ss.last:
            L = ss.last
            cmp_df = engine.evaluate_order(L["lat"], L["lng"], L["qty"], facs, rate, factor)
            b = cmp_df.loc[cmp_df["Transport cost (₹)"].idxmin()]
            worst = cmp_df["Transport cost (₹)"].max()
            st.success(f"Best facility: **{b['Facility']}** ({b['Distance (km)']:.1f} km, "
                       f"cost ₹{b['Transport cost (₹)']:,.0f}). Saves ₹{worst - b['Transport cost (₹)']:,.0f} "
                       f"versus the most expensive option.")
            st.caption(f"Matched location: {L['label']} ({L['lat']:.4f}, {L['lng']:.4f})")
            st.dataframe(cmp_df.style.apply(highlight_best, axis=None).format(
                {"Distance (km)": "{:.1f}", "Load (units)": "{:.0f}", "Load x distance": "{:,.0f}",
                 "Transport cost (₹)": "₹{:,.0f}"}), hide_index=True)
            st.bar_chart(cmp_df.set_index("Facility")["Transport cost (₹)"])
            bf = facs[facs["Name"] == b["Facility"]].iloc[0]
            link = {"fl": bf["Lat"], "fg": bf["Lng"]}
            show_map(facs, pd.DataFrame([{"address": L["addr"], "lat": L["lat"], "lng": L["lng"], "qty": L["qty"]}]),
                     link=link)

        st.divider()
        st.subheader("Order history")
        cA, cB, cC = st.columns(3)
        if cA.button("Load 18 sample Pune orders"):
            add = pd.DataFrame(SAMPLE, columns=["address", "lat", "lng", "qty"])
            ss.orders = pd.concat([ss.orders, add], ignore_index=True)
            st.rerun()
        if cB.button("Clear all orders"):
            ss.orders, ss.last = pd.DataFrame(columns=ORDER_COLS), None
            st.rerun()
        cC.download_button("Download orders (CSV)", ss.orders.to_csv(index=False), "orders.csv", "text/csv")
        up = st.file_uploader("Upload past orders (CSV with columns: address, qty, and optionally lat, lng)", type="csv")
        if up is not None and st.button("Add uploaded orders"):
            u = pd.read_csv(up)
            u.columns = [c.strip().lower() for c in u.columns]
            if not {"address", "qty"} <= set(u.columns):
                st.error("The CSV needs at least the columns `address` and `qty`.")
            else:
                for c in ("lat", "lng"):
                    if c not in u:
                        u[c] = np.nan
                bar, skipped = st.progress(0.0, text="Processing orders..."), 0
                for n, (i, r) in enumerate(u.iterrows()):
                    if pd.isna(r["lat"]) or pd.isna(r["lng"]):
                        g = geocode(r["address"], hint)
                        time.sleep(1.1)
                        if g:
                            u.loc[i, ["lat", "lng"]] = [g[0], g[1]]
                    bar.progress((n + 1) / len(u))
                good = u.dropna(subset=["lat", "lng", "qty"])[ORDER_COLS]
                skipped = len(u) - len(good)
                ss.orders = pd.concat([ss.orders, good], ignore_index=True)
                st.success(f"Added {len(good)} orders" + (f", skipped {skipped} (location not found)." if skipped else "."))
        st.dataframe(ss.orders, hide_index=True)

# ---------------------------------------------------------------- tab 3
with tab3:
    orders = ss.orders
    if not ready:
        st.info("Set up at least 2 storage facilities in tab 1 first.")
    elif len(orders) == 0:
        st.info("Place some orders (or load the sample orders) in tab 2 to see the network insight.")
    else:
        orders = orders.astype({"lat": float, "lng": float, "qty": float})
        base = engine.total_cost(orders, facs["Lat"], facs["Lng"], rate, factor)
        tot_q = orders["qty"].sum()
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Orders", len(orders))
        k2.metric("Total load (units)", f"{tot_q:,.0f}")
        k3.metric("Total transport cost", f"₹{base:,.0f}")
        k4.metric("Cost per unit", f"₹{base / tot_q:,.1f}")

        st.subheader("How the current network performs")
        at = engine.assignment_table(orders, facs, rate, factor)
        st.dataframe(at.style.format({"Load (units)": "{:,.0f}", "Load x distance": "{:,.0f}",
                                      "Transport cost (₹)": "₹{:,.0f}"}), hide_index=True)

        st.subheader("Most frequent customer locations")
        freq = (orders.assign(key=orders["address"].str.strip().str.lower())
                .groupby("key").agg(Location=("address", "first"), Orders=("qty", "size"),
                                    Total_units=("qty", "sum")).sort_values(["Orders", "Total_units"], ascending=False)
                .head(10).reset_index(drop=True))
        st.dataframe(freq, hide_index=True)

        st.subheader("Where should the next storage go?")
        if len(orders) < 6:
            st.info(f"The agent needs at least 6 orders to suggest a new location ({len(orders)} so far).")
            show_map(facs, orders)
        else:
            sug = engine.suggest_site(orders, facs, rate, factor, min_saving)
            if sug["recommended"]:
                addr_txt = None
                try:
                    addr_txt = _reverse(round(sug["lat"], 5), round(sug["lng"], 5))
                except Exception:
                    pass
                st.success(f"Suggested new storage near **{sug['lat']:.4f}, {sug['lng']:.4f}**"
                           + (f" ({addr_txt})" if addr_txt else ""))
                m1, m2, m3 = st.columns(3)
                m1.metric("Transport cost now", f"₹{sug['base']:,.0f}")
                m2.metric("With the new storage", f"₹{sug['new']:,.0f}", f"-{sug['saving_pct']:.1f}%", delta_color="inverse")
                m3.metric("Share of load it would serve", f"{sug['share_pct']:.0f}%")
                st.caption("Found with weighted k-means and centre-of-gravity candidates, refined by "
                           "Weiszfeld iterations. Treat it as a search area: check rent, space and road access.")
                if st.button("Add this site to my storage list"):
                    new = pd.DataFrame([{"Name": "Proposed site", "Address": addr_txt or "", "Lat": sug["lat"], "Lng": sug["lng"]}])
                    ss.fac_df = pd.concat([facs[["Name", "Address", "Lat", "Lng"]], new], ignore_index=True)
                    ss.fac_ver += 1
                    st.rerun()
                show_map(facs, orders, sug=sug)
            else:
                st.info(f"Your existing facilities already cover demand well. The best extra site would save only "
                        f"{sug['saving_pct']:.1f}%, below your {min_saving * 100:.0f}% threshold.")
                show_map(facs, orders)
