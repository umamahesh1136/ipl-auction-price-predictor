import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]      # project folder
sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="IPL Player Price Scoreboard", page_icon="🏏", layout="centered")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bungee&family=VT323&display=swap');
#MainMenu, footer {visibility:hidden;}
.stApp {background:#14306b; color:#fff4d6;}
.stApp h1 {font-family:Bungee,Impact,sans-serif; color:#ffc533; text-shadow:4px 4px 0 #d9382c; margin-bottom:0;}
.tagline {font-family:VT323,monospace; font-size:1.4rem; color:#fff4d6; margin:0 0 1.2rem 0; letter-spacing:.05em;}
.stApp label p {font-family:VT323,monospace; font-size:1.3rem; color:#fff4d6;}
[data-testid="stForm"] {border:4px solid #ffc533; border-radius:0; box-shadow:8px 8px 0 #000;}
[data-testid="stFormSubmitButton"] button {background:#d9382c; color:#fff; border:3px solid #fff4d6;
  border-radius:0; box-shadow:4px 4px 0 #000; font-family:Bungee,Impact,sans-serif; letter-spacing:.08em; width:100%;}
[data-testid="stFormSubmitButton"] button:hover {background:#ffc533; color:#14306b; border-color:#000;}
.sec {font-family:Bungee,Impact,sans-serif; color:#ffc533; letter-spacing:.06em; font-size:1rem; margin:.2rem 0 .6rem 0;}
.board {position:relative; background:#000; border:6px ridge #888; text-align:center; padding:1rem; margin-top:1.5rem;
  font-family:VT323,monospace; color:#ffc533; font-size:1.5rem;}
.board b {display:block; font-size:4.5rem; font-weight:400; text-shadow:0 0 12px #ff9d00;}
.board .sub {font-size:1.1rem; color:#fff4d6; opacity:.8;}
.board .stamp {position:absolute; right:.8rem; top:.7rem; transform:rotate(10deg); color:#d9382c; border:3px solid #d9382c;
  padding:0 .5rem; font-family:Bungee,Impact,sans-serif; font-size:1.1rem;}
.meter {margin:2rem .2rem .2rem .2rem;}
.track {position:relative; display:flex; height:18px; border:3px solid #fff4d6;}
.track i:nth-child(1){width:10%; background:#2a9d8f;} .track i:nth-child(2){width:25%; background:#ffc533;}
.track i:nth-child(3){width:65%; background:#d9382c;}
.mark {position:absolute; top:-24px; transform:translateX(-50%); font-size:1.2rem; color:#fff4d6;}
.scale {display:flex; justify-content:space-between; font-family:VT323,monospace; font-size:1.1rem; margin-top:.2rem;}
.tier {text-align:center; margin:.5rem 0 1rem 0;}
.tier b {background:#fff4d6; color:#14306b; font-family:Bungee,Impact,sans-serif; padding:.2rem .8rem; letter-spacing:.06em;}
.fine {border:2px dashed #fff4d6; padding:.7rem 1rem; font-size:.85rem; line-height:1.5;}
.fine b {color:#ffc533; font-family:Bungee,Impact,sans-serif;}
.foot {margin-top:2rem; text-align:center; font-family:VT323,monospace; font-size:1.1rem; letter-spacing:.12em; color:#ffc533;}
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ model + settings
@st.cache_resource
def load_model():
    try:
        return joblib.load(ROOT / "models" / "model.pkl")
    except Exception:
        # The saved file was made with other library versions (common on the cloud).
        # Train a fresh model here instead, with the libraries installed on this machine.
        from src.train import build_bundle
        return build_bundle()
def load_metrics():
    f = ROOT / "models" / "metrics.json"
    return json.loads(f.read_text()) if f.exists() else {}

LABELS = {"role": "Role", "country": "Country", "team": "Team preference", "age": "Age",
          "experience_yrs": "Experience (years)", "matches": "Matches played", "runs": "Runs scored",
          "strike_rate": "Strike rate", "average": "Batting average", "wickets": "Wickets taken",
          "economy": "Economy rate"}
LEFT = ["role", "country", "team", "age", "experience_yrs", "matches"]
RIGHT = ["runs", "strike_rate", "average", "wickets", "economy"]
CHOICE_DEFAULT = {"role": "Batter", "country": "India", "team": "CSK"}
# widget type, min, max, (step)
SPEC = {"age": ("slider", 18, 45), "experience_yrs": ("slider", 1, 24), "matches": ("box", 15, 473, 1),
        "runs": ("box", 0, 18000, 100), "strike_rate": ("slider", 95.0, 155.0), "average": ("slider", 20.0, 55.0),
        "wickets": ("box", 0, 900, 1), "economy": ("slider", 0.0, 9.5)}

def draw_field(name, field):
    label = LABELS.get(name, name.replace("_", " ").title())
    if field["kind"] == "choice":
        options = field["options"]
        wanted = CHOICE_DEFAULT.get(name)
        return st.selectbox(label, options, index=options.index(wanted) if wanted in options else 0)
    default = field["default"]
    if name not in SPEC:
        return st.number_input(label, value=default)
    kind, lo, hi, *step = SPEC[name]
    cast = int if isinstance(default, int) else float
    lo, hi, default = cast(lo), cast(hi), cast(min(max(default, lo), hi))
    if kind == "slider":
        return st.slider(label, lo, hi, default)
    return st.number_input(label, lo, hi, default, step=cast(step[0]))

# ------------------------------------------------------------------ page
st.title("Price scoreboard")
st.markdown('<div class="tagline">★ IPL AUCTION ESTIMATOR ★ FILL THE CARD, HEAR THE HAMMER ★</div>', unsafe_allow_html=True)

if not (ROOT / "models" / "model.pkl").exists():
    st.error("Model file not found. Run  python src/train.py  once, then refresh this page.")
    st.stop()
bundle = load_model()
metrics = load_metrics()
schema = bundle["schema"]

with st.form("player"):
    values = {}
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown('<div class="sec">PLAYER CARD</div>', unsafe_allow_html=True)
        for name in [c for c in LEFT if c in schema]:
            values[name] = draw_field(name, schema[name])
    with right:
        st.markdown('<div class="sec">STAT SHEET</div>', unsafe_allow_html=True)
        for name in [c for c in RIGHT if c in schema]:
            values[name] = draw_field(name, schema[name])
        st.caption("Wicketkeepers: wickets and economy are set to 0 automatically.")
    for name in schema:                                   # any extra column the model needs
        if name not in values:
            values[name] = draw_field(name, schema[name])
    submitted = st.form_submit_button("PREDICT PRICE")

if submitted:
    if values.get("experience_yrs", 0) > values.get("age", 99) - 15:
        st.error(f"Check the card: {values['experience_yrs']} years of experience does not fit an age of {values['age']}.")
        st.stop()
    if values.get("role") == "Wicketkeeper":
        values["wickets"], values["economy"] = 0, 0.0

    player = pd.DataFrame([values])
    price = float(bundle["pipeline"].predict(player)[0])
    pct = min(max(price / 20, 0), 1) * 100
    tier = "BARGAIN BUY" if price < 2 else ("MID-TABLE PICK" if price < 7 else "MARQUEE SIGNING")
    mae = metrics.get("mae", 3.0)

    st.markdown(
        f'<div class="board"><div class="stamp">SOLD!</div>Estimated price<b>₹{price:.2f} Cr</b>'
        f'<div class="sub">typical error of this model: ± {mae:.1f} Cr</div></div>'
        f'<div class="meter"><div class="track"><i></i><i></i><i></i><div class="mark" style="left:{pct:.1f}%">▼</div></div>'
        f'<div class="scale"><span>₹0</span><span>5</span><span>10</span><span>15</span><span>20 Cr</span></div></div>'
        f'<div class="tier"><b>{tier}</b></div>', unsafe_allow_html=True)

    if metrics:
        st.markdown(
            f'<div class="fine"><b>FINE PRINT</b><br>On {metrics["n_test"]:,} unseen players this model scored '
            f'R² = {metrics["test_r2"]:.3f} (MAE {metrics["mae"]:.2f} Cr), the same as always quoting the average price '
            f'(MAE {metrics["dummy_mae"]:.2f} Cr). Player stats barely move the price in this dataset, so treat the '
            f'number as a ballpark, not a valuation.</div>', unsafe_allow_html=True)
    else:
        st.caption("Experimental estimate. Test R² is about 0.001, so do not rely on it.")

    with st.expander("See the player card sent to the model"):
        st.dataframe(player, hide_index=True)

st.markdown('<div class="foot">★ INNOMATICS RESEARCH LABS ★ ML PROJECT ★</div>', unsafe_allow_html=True)
