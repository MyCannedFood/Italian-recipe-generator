import base64
import html
import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
# Import ini WAJIB di atas `features`: recommender.py memanggil load_data() saat di-import,
# dan unpickle bundle butuh kelas-kelas ini.
from recommender import ItalianRecipeRecommender  # noqa: F401  (kelas M3)
from models import GroupTimeImputer  # noqa: F401  (langkah pipeline M4)

import config as cfg
from config import STAPLES, clean_ingredients_v2, ingredient_keys
from features import recommend_from_pantry, compute_m4_features

st.set_page_config(page_title="Italian Recipe Recommender", page_icon="🍝", layout="wide")

# ------------------------------------------------------------------------ style
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Inter:wght@400;500;600&display=swap');

    :root {
      --tomato:#B8372B; --tomato-d:#8E281F; --basil:#3E6B48; --cream:#FBF6EE; --paper:#FFFFFF;
      --ink:#2B2118; --muted:#7A6B5D; --line:#EADFCF; --gold:#C9962B;
    }
    html, body, [class*="css"], .stApp {font-family:'Inter',sans-serif; color:var(--ink);}
    .stApp {background:var(--cream);}
    .block-container {padding-top:1.2rem; max-width:1100px;}
    h1,h2,h3,.serif {font-family:'Fraunces',serif !important; letter-spacing:-0.01em;}
    header[data-testid="stHeader"] {background:transparent;}
    #MainMenu, footer {visibility:hidden;}

    /* hero */
    .hero {position:relative; overflow:hidden; border-radius:22px; padding:2.1rem 2.2rem 2rem;
           background:linear-gradient(135deg,#B8372B 0%,#8E281F 100%); color:#fff; margin-bottom:1.4rem;
           box-shadow:0 10px 30px rgba(142,40,31,.25);}
    .hero:before {content:""; position:absolute; right:-60px; top:-60px; width:260px; height:260px; border-radius:50%;
                  background:radial-gradient(circle, rgba(255,255,255,.16) 0, rgba(255,255,255,0) 70%);}
    .eyebrow {font-size:.72rem; letter-spacing:.12em; text-transform:uppercase; color:var(--tomato); font-weight:600; margin-top:.4rem;}
    .hsec {font-family:'Fraunces',serif; font-size:1.3rem; font-weight:700; margin:.05rem 0 .6rem;}
    .hsec small {font-family:'Inter',sans-serif; font-size:.82rem; color:var(--muted); font-weight:400; margin-left:.4rem;}
    .detail {background:var(--paper); border:1px solid var(--line); border-radius:16px; padding:1.1rem 1.3rem; margin-top:.4rem;}
    .hero h1 {color:#fff; font-size:2.5rem; margin:0 0 .35rem; padding:0;}
    .hero p {margin:0; font-size:1.02rem; opacity:.92; max-width:640px;}
    .hero .flag {display:flex; height:5px; width:96px; border-radius:99px; overflow:hidden; margin-bottom:1rem;}
    .hero .flag i {flex:1;} .hero .flag i:nth-child(1){background:#5FA06C;} .hero .flag i:nth-child(2){background:#fff;} .hero .flag i:nth-child(3){background:#E85D4F;}

    /* tabs */
    .stTabs [data-baseweb="tab-list"] {gap:.4rem; border-bottom:1px solid var(--line);}
    .stTabs [data-baseweb="tab"] {height:46px; padding:0 1.1rem; border-radius:10px 10px 0 0; font-weight:500; color:var(--muted);}
    .stTabs [aria-selected="true"] {color:var(--tomato) !important; background:rgba(184,55,43,.07);}
    .stTabs [data-baseweb="tab-highlight"] {background:var(--tomato) !important;}

    /* inputs */
    .stTextArea textarea {border-radius:14px !important; border:1.5px solid var(--line) !important; background:var(--paper) !important;
                          font-size:1rem; padding:.9rem 1rem;}
    .stTextArea textarea:focus {border-color:var(--tomato) !important; box-shadow:0 0 0 3px rgba(184,55,43,.12) !important;}
    .stButton > button {border-radius:12px; border:1.5px solid var(--line); background:var(--paper); color:var(--ink);
                        font-weight:500; padding:.55rem 1rem; transition:all .15s;}
    .stButton > button:hover {border-color:var(--tomato); color:var(--tomato); transform:translateY(-1px);}
    .stButton > button[kind="primary"] {background:var(--tomato); border-color:var(--tomato); color:#fff; font-weight:600;
                                       box-shadow:0 4px 14px rgba(184,55,43,.3);}
    .stButton > button[kind="primary"]:hover {background:var(--tomato-d); color:#fff;}

    /* sidebar */
    section[data-testid="stSidebar"] {background:#F3EADB; border-right:1px solid var(--line);}

    /* recipe card */
    .rcard {background:var(--paper); border:1px solid var(--line); border-radius:18px; padding:1.25rem 1.4rem 1.1rem;
            margin-top:1rem; box-shadow:0 2px 10px rgba(80,50,20,.05); position:relative;}
    .rcard.top {border-color:var(--gold); box-shadow:0 6px 22px rgba(201,150,43,.18);}
    .rhead {display:flex; gap:.9rem; align-items:flex-start;}
    .rhead > div:nth-child(3) {flex:1 1 auto; min-width:0;}
    .rank {position:absolute; top:.85rem; left:.85rem; z-index:2; width:32px; height:32px; border:2px solid #fff; border-radius:50%; background:var(--tomato); color:#fff;
           display:flex; align-items:center; justify-content:center; font-family:'Fraunces',serif; font-weight:700; font-size:1rem;}
    .rcard.top .rank {background:var(--gold);}
    .rtitle {font-family:'Fraunces',serif; font-size:1.1rem; font-weight:700; line-height:1.25; margin:0;}
    .rmeta {margin-top:.4rem; display:flex; flex-wrap:wrap; gap:.4rem;}
    .pill {display:inline-flex; align-items:center; gap:.3rem; padding:2px 10px; border-radius:999px; font-size:.78rem;
           background:#F5EDE0; color:var(--muted);}
    .pill.up {background:rgba(62,107,72,.14); color:var(--basil);} .pill.down {background:rgba(184,55,43,.12); color:var(--tomato);}
    .score {margin-left:auto; text-align:right; flex:0 0 auto;}
    .score b {font-family:'Fraunces',serif; font-size:1.45rem; color:var(--tomato); display:block; line-height:1;}
    .score span {font-size:.72rem; color:var(--muted); text-transform:uppercase; letter-spacing:.06em;}
    .cov {margin:1rem 0 .2rem;}
    .cov .lbl {display:flex; justify-content:space-between; font-size:.82rem; color:var(--muted); margin-bottom:.3rem;}
    .bar {height:8px; background:#F1E8DA; border-radius:99px; overflow:hidden;}
    .bar > div {height:100%; background:linear-gradient(90deg,#5FA06C,var(--basil)); border-radius:99px;}
    .sect {font-size:.78rem; font-weight:600; color:var(--muted); text-transform:uppercase; letter-spacing:.07em; margin:.9rem 0 .3rem;}
    .chip {display:inline-block; padding:3px 11px; margin:2px 5px 2px 0; border-radius:999px; font-size:.84rem; border:1px solid;}
    .chip-have {background:rgba(62,107,72,.1); border-color:rgba(62,107,72,.4); color:#2C5236;}
    .chip-miss {background:rgba(184,55,43,.08); border-color:rgba(184,55,43,.35); color:#8E281F;}
    .done {color:var(--basil); font-weight:500; font-size:.92rem;}

    /* expander */
    div[data-testid="stExpander"] {border:1px solid var(--line) !important; border-radius:14px !important; background:var(--paper); margin-top:.5rem;}

    /* steps (empty state) */
    .steps {display:grid; grid-template-columns:repeat(3,1fr); gap:1rem; margin-top:1.2rem;}
    .step {background:var(--paper); border:1px solid var(--line); border-radius:16px; padding:1.1rem 1.2rem;}
    .step .n {font-family:'Fraunces',serif; color:var(--tomato); font-size:1.6rem; font-weight:700;}
    .step h4 {margin:.1rem 0 .3rem; font-size:1rem;} .step p {margin:0; font-size:.88rem; color:var(--muted);}

    /* foto makanan */
    .rthumb {flex:0 0 auto; width:84px !important; height:84px !important; border-radius:14px; object-fit:cover !important; display:block; background:#F1E8DA;
             box-shadow:0 2px 8px rgba(80,50,20,.15);}
    .rthumb.ph {display:flex !important; align-items:center; justify-content:center; font-size:2.4rem;
                background:linear-gradient(135deg,#F7E9D3,#EBD3B0);}
    @media (max-width:760px){ .rthumb{width:72px !important; height:72px !important;} }

    /* stat tiles */
    .tiles {display:grid; grid-template-columns:repeat(3,1fr); gap:1rem; margin:.4rem 0 1.2rem;}
    .tile {background:var(--paper); border:1px solid var(--line); border-radius:16px; padding:1rem 1.2rem;}
    .tile small {color:var(--muted); font-size:.78rem; text-transform:uppercase; letter-spacing:.06em;}
    .tile b {display:block; font-family:'Fraunces',serif; font-size:1.9rem; margin-top:.15rem;}
    .tile.hl {background:linear-gradient(135deg,#3E6B48,#2C5236); border:none;} .tile.hl small,.tile.hl b {color:#fff;}

    /* model bars */
    .mrow {display:grid; grid-template-columns:260px 1fr 60px; align-items:center; gap:.8rem; margin:.45rem 0; font-size:.88rem;}
    .mrow .bar {height:12px;} .mrow.best .bar > div {background:linear-gradient(90deg,#E85D4F,var(--tomato));}
    .mrow:not(.best) .bar > div {background:#C9B9A3;}
    .mrow .val {text-align:right; font-variant-numeric:tabular-nums; font-weight:600;}

    @media (max-width:760px){
      .steps,.tiles{grid-template-columns:1fr;} .mrow{grid-template-columns:1fr 50px;} .mrow .bar{grid-column:1 / -1; order:3;}
      .hero h1{font-size:1.8rem;} .rhead{flex-wrap:wrap;} .score{margin-left:0;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- data & model
@st.cache_resource(show_spinner="Memuat model…")
def load_bundle():
    path = Path(__file__).parent / "model_bundle.joblib"
    if not path.exists():
        st.error("model_bundle.joblib tidak ditemukan. Jalankan `python save_model.py` terlebih dahulu.")
        st.stop()
    return joblib.load(path)


bundle = load_bundle()
m3, m4 = bundle["m3"], bundle["m4"]
threshold, model_name = bundle["threshold"], bundle["model_name"]
recipes = bundle["recipes"]
recipe_ingredients = bundle["recipe_ingredients"]
vocab = bundle["vocab"]
N_CANDIDATES = bundle["N_CANDIDATES"]

EXAMPLES = {
    "Pasta klasik": "spaghetti, tomatoes, garlic, basil, parmesan, olive oil",
    "Pizza": "pizza dough, mozzarella, tomato sauce, basil, olive oil",
    "Salad ringan": "tomato, cucumber, red onion, feta, olive oil, oregano",
    "Risotto": "arborio rice, mushroom, onion, parmesan, butter, white wine",
}


def parse_list(raw) -> list[str]:
    try:
        value = json.loads(raw) if isinstance(raw, str) else list(raw)
        return [str(x) for x in value]
    except Exception:
        return []


def esc(x) -> str:
    return html.escape(str(x))


IMG_DIR = Path(__file__).parent / "images"
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")
GROUP_EMOJI = {"pasta-gnocchi": "🍝", "pizza-calzone": "🍕", "lasagna": "🥘", "dessert-biscotti": "🍰", "sup": "🍲",
               "salad": "🥗", "roti-bruschetta": "🥖", "frittata": "🍳", "saus-pesto": "🌿", "polenta": "🌽"}


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")


@st.cache_data(show_spinner=False)
def image_data_uri(title: str, group: str):
    """Cari foto: images/recipes/<judul>.jpg -> images/groups/<kelompok>.jpg -> None."""
    for folder, name in (("recipes", slugify(title)), ("groups", slugify(group))):
        for ext in IMG_EXT:
            path = IMG_DIR / folder / f"{name}{ext}"
            if path.exists():
                mime = "jpeg" if ext in (".jpg", ".jpeg") else ext[1:]
                return f"data:image/{mime};base64," + base64.b64encode(path.read_bytes()).decode()
    return None


def thumb_html(title: str, group: str) -> str:
    uri = image_data_uri(title, group)
    if uri:
        return f'<img class="rthumb" src="{uri}" alt="{esc(title)}">'
    return f'<div class="rthumb ph">{GROUP_EMOJI.get(slugify(group), "🍽")}</div>'


def chips(items, css):
    return "".join(f'<span class="chip {css}">{esc(i)}</span>' for i in items)


def recipe_card(pos, row, rec, owned, missing, use_m4) -> str:
    total = max(len(owned) + len(missing), 1)
    pct = round(100 * len(owned) / total)
    pills = [
        f'<span class="pill">{esc(rec["dish_group"])}</span>',
        f'<span class="pill">{esc(rec["difficulty"])}</span>',
        f'<span class="pill">Siap {int(rec["est_prep_time_min"])} · Masak {int(rec["est_cook_time_min"])} mnt</span>',
    ]
    if use_m4:
        move = int(row["m3_rank"]) - pos
        if move > 0:
            pills.append(f'<span class="pill up">▲ naik {move} dari #{int(row["m3_rank"])} (M3)</span>')
        elif move < 0:
            pills.append(f'<span class="pill down">▼ turun {-move} dari #{int(row["m3_rank"])} (M3)</span>')
        else:
            pills.append(f'<span class="pill">Sama dengan M3</span>')
    miss_html = chips(missing, "chip-miss") if missing else '<span class="done">Semua bahan sudah lengkap, siap dimasak</span>'
    return f"""
    <div class="rcard {'top' if pos == 1 else ''}">
      <div class="rhead">
        <div class="rank">{pos}</div>
        {thumb_html(row['Resep'], rec['dish_group'])}
        <div><p class="rtitle">{esc(row['Resep'])}</p><div class="rmeta">{''.join(pills)}</div></div>
        <div class="score"><b>{row['Skor']:.3f}</b><span>{'skor M4' if use_m4 else 'skor M3'}</span></div>
      </div>
      <div class="cov">
        <div class="lbl"><span>Bahan yang Anda punya</span><span><b>{len(owned)}</b> dari {total} ({pct}%)</span></div>
        <div class="bar"><div style="width:{pct}%"></div></div>
      </div>
      <div class="sect">Sudah ada</div>{chips(owned, 'chip-have') or '—'}
      <div class="sect">Perlu dibeli · {len(missing)} item</div>{miss_html}
    </div>
    """


# --------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### Pengaturan")
    use_m4 = st.toggle("Re-ranking M4 (ML)", value=True,
                       help="Matikan untuk melihat hasil retrieval M3 saja (tanpa machine learning).")
    k = st.slider("Jumlah rekomendasi", 1, 10, 5)
    show_debug = st.toggle("Mode debug", value=False)

    st.markdown("### Info model")
    st.markdown(
        f"**M3 · retrieval**  \nTF-IDF (bahan + kata) + cosine, α = 1,0, ambil {N_CANDIDATES} kandidat\n\n"
        f"**M4 · re-ranking**  \n{model_name} · {len(bundle['features'])} fitur\n\n"
        f"**Katalog**  \n{len(recipes):,} resep · {len(vocab):,} istilah bahan"
    )

# ------------------------------------------------------------------------ hero
st.markdown(
    """
    <div class="hero">
      <div class="flag"><i></i><i></i><i></i></div>
      <h1>Masak apa hari ini?</h1>
      <p>Tulis bahan yang ada di dapur Anda, dan kami carikan resep Italia yang paling cocok — lengkap dengan daftar bahan yang masih perlu dibeli.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_rec, tab_browse, tab_perf, tab_about = st.tabs(["Rekomendasi", "Jelajahi", "Performa model", "Tentang"])

# ---------------------------------------------------------------- tab: rekomendasi
GROUP_TYPE = {
    "Hidangan utama": "main", "Pasta & gnocchi": "main", "Pizza & calzone": "main", "Lasagna": "main", "Frittata": "main",
    "Antipasti": "starter", "Salad": "starter", "Sup": "starter", "Roti & bruschetta": "starter",
    "Side dish": "side", "Polenta": "side", "Saus & pesto": "side",
    "Dessert & biscotti": "dessert", "Italia umum": "other",
}
TYPE_LABELS = {
    "main": "Hidangan utama", "starter": "Pembuka & sup", "side": "Pendamping & saus",
    "dessert": "Dessert", "other": "Lainnya",
}
POPULAR = [i for i, _ in sorted(bundle["ingredient_frequency"].items(), key=lambda x: -x[1])[:300]]
POPULAR_SET = set(POPULAR)

with tab_rec:
    if "picked" not in st.session_state:
        st.session_state.picked = []
    if "typed" not in st.session_state:
        st.session_state.typed = ""

    def set_example(text):
        items = clean_ingredients_v2([x.strip() for x in text.split(",") if x.strip()])
        st.session_state.picked = [i for i in items if i in POPULAR_SET]
        st.session_state.typed = ", ".join(i for i in items if i not in POPULAR_SET)

    # -- Langkah 1: bahan
    st.markdown('<div class="eyebrow">Langkah 1</div><div class="hsec">Bahan apa yang Anda punya?</div>', unsafe_allow_html=True)
    cols = st.columns(len(EXAMPLES))
    for col, (label, text) in zip(cols, EXAMPLES.items()):
        col.button(label, on_click=set_example, args=(text,), width="stretch")

    st.multiselect("Pilih bahan", options=POPULAR, key="picked", label_visibility="collapsed",
                   placeholder="Ketik atau pilih bahan, misalnya garlic, tomato, mozzarella…",
                   help="300 bahan paling sering dipakai di katalog. Bahan lain bisa diketik di bawah.")
    st.text_area("Bahan lain", key="typed", height=68, label_visibility="collapsed",
                 placeholder="Bahan lain (opsional), pisahkan dengan koma. Contoh: 2 chicken breasts, fresh mozzarella")

    # -- Langkah 2: jenis hidangan
    st.markdown('<div class="eyebrow">Langkah 2</div><div class="hsec">Mau masak jenis apa?<small>kosongkan untuk semua jenis</small></div>',
                unsafe_allow_html=True)
    types = st.pills("Jenis hidangan", options=list(TYPE_LABELS), format_func=TYPE_LABELS.get,
                     selection_mode="multi", key="types", label_visibility="collapsed")

    with st.expander("Filter lanjutan"):
        f1, f2 = st.columns(2)
        max_time = f1.slider("Maksimal total waktu (menit)", 15, 300, 300, step=15)
        difficulty = f2.multiselect("Tingkat kesulitan", ["Easy", "Medium", "Hard"], placeholder="Semua")
        assume_staples = st.toggle("Anggap bumbu dasar sudah ada (garam, lada hitam, air)", value=True,
                                   help="Bumbu dasar tidak ikut mencari resep, hanya dianggap tersedia saat menghitung bahan yang perlu dibeli.")
        st.button("Hapus semua bahan", on_click=set_example, args=("",))

    pantry_raw = list(st.session_state.picked) + [x.strip() for x in st.session_state.typed.replace("\n", ",").split(",") if x.strip()]
    raw_items = pantry_raw
    st.divider()

    if not pantry_raw:
        st.markdown(
            """
            <div class="steps">
              <div class="step"><div class="n">1</div><h4>Pilih bahan Anda</h4><p>Pilih dari daftar atau ketik sendiri. Tidak perlu takaran. Coba tombol contoh di atas.</p></div>
              <div class="step"><div class="n">2</div><h4>Kami cari kandidat</h4><p>M3 mencocokkan bahan Anda dengan 1.565 resep Italia dan mengambil 50 yang paling mirip.</p></div>
              <div class="step"><div class="n">3</div><h4>Diurutkan ulang oleh ML</h4><p>M4 memilih resep yang paling pas, dengan paling sedikit bahan tambahan.</p></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        cleaned = clean_ingredients_v2(pantry_raw)
        known = [c for c in cleaned if any(key in cfg.key_index for key in ingredient_keys(c))]
        unknown = [c for c in cleaned if c not in known]
        basic = sorted(STAPLES) if assume_staples else []

        if not known:
            st.warning("Tidak ada bahan yang dikenali dalam katalog. Coba nama bahan umum dalam bahasa Inggris, "
                       "misalnya `tomato`, `garlic`, `mozzarella`.")
        else:
            st.markdown("**Bahan dikenali sistem:** " + chips(known, "chip-have"), unsafe_allow_html=True)
            if unknown:
                st.caption("Tidak ada di katalog dan diabaikan: " + ", ".join(f"`{u}`" for u in unknown))
            if len(known) < 3:
                st.caption("Hasil lebih akurat jika Anda memasukkan 3 bahan atau lebih.")

            # filter diterapkan SEBELUM kandidat dipilih, supaya top-k selalu terisi dari jenis yang diminta
            mask = np.ones(len(recipes), dtype=bool)
            if types:
                mask &= recipes["dish_group"].map(GROUP_TYPE).isin(types).to_numpy()
            mask &= (recipes["est_prep_time_min"] + recipes["est_cook_time_min"] <= max_time).to_numpy()
            if difficulty:
                mask &= recipes["difficulty"].isin(difficulty).to_numpy()
            if mask.sum() < len(recipes):
                st.caption(f"{int(mask.sum()):,} dari {len(recipes):,} resep lolos filter.")

            results = None
            with st.spinner("Mencari resep terbaik…"):
                try:
                    results = recommend_from_pantry(
                        pantry=pantry_raw, k=k, use_m4=use_m4,
                        model=m4 if use_m4 else None,
                        threshold=threshold if use_m4 else None,
                        allowed=mask,
                    )
                except Exception as exc:
                    st.error(f"Terjadi kesalahan: {exc}")
                    if show_debug:
                        import traceback
                        st.code(traceback.format_exc())

            if results is not None and results.empty:
                st.warning("Tidak ada resep yang cocok dengan bahan dan filter ini. Coba tambah bahan, "
                           "kosongkan jenis hidangan, atau longgarkan filter waktu.")
            elif results is not None:
                have_keys = {key for item in cleaned + basic for key in ingredient_keys(item)}
                mode_label = "diurutkan ulang oleh M4" if use_m4 else "hasil retrieval M3"
                st.markdown(f"### {len(results)} resep untuk Anda <span style='font-size:.9rem;color:#7A6B5D;font-weight:400'>· {mode_label}</span>",
                            unsafe_allow_html=True)

                best_cov = max(
                    len([i for i in recipe_ingredients[int(r)] if ingredient_keys(i) & have_keys]) / max(len(recipe_ingredients[int(r)]), 1)
                    for r in results["idx"]
                )
                if best_cov < 0.4:
                    st.info("Kecocokan bahan masih rendah. Coba tambah bahan, kosongkan filter jenis hidangan, atau longgarkan filter waktu.")

                grid = st.columns(2)
                for pos, (_, row) in enumerate(results.iterrows(), start=1):
                    idx = int(row["idx"])
                    rec = recipes.loc[idx]
                    items = recipe_ingredients[idx]
                    owned = [i for i in items if ingredient_keys(i) & have_keys]
                    missing = [i for i in items if not (ingredient_keys(i) & have_keys)]

                    with grid[(pos - 1) % 2]:
                        st.markdown(recipe_card(pos, row, rec, owned, missing, use_m4), unsafe_allow_html=True)
                        with st.expander("Bahan lengkap & cara memasak"):
                            st.write(rec["description"])
                            st.markdown("**Bahan**")
                            for line in parse_list(rec["ingredients"]):
                                st.markdown(f"- {line}")
                            st.markdown("**Langkah**")
                            for n, step in enumerate(parse_list(rec["directions"]), start=1):
                                st.markdown(f"{n}. {step}")

    if show_debug and pantry_raw:
        st.divider()
        st.subheader("Debug")
        cleaned = clean_ingredients_v2(pantry_raw)
        st.write("**Input mentah:**", pantry_raw)
        st.write("**Setelah dibersihkan:**", cleaned)
        st.write("**Keys soft-match:**", [sorted(ingredient_keys(i)) for i in cleaned])
        cands = pd.DataFrame(m3.recommend(cleaned, k=10), columns=["Index", "Skor M3", "Coverage"])
        cands["Resep"] = cands["Index"].map(lambda i: recipes.loc[i, "recipe_title"])
        st.write("**Top-10 kandidat M3 (tanpa filter):**")
        st.dataframe(cands[["Resep", "Skor M3", "Coverage"]], width="stretch")
        if use_m4:
            feats = compute_m4_features(pantry_raw)
            st.write("**Fitur M4 (kandidat teratas):**")
            st.dataframe(feats.head(1)[bundle["features"]].T, width="stretch")

# ---------------------------------------------------------------- tab: jelajahi
@st.cache_data(show_spinner=False)
def build_indexes():
    inverted = {}
    for i, items in enumerate(recipe_ingredients):
        for item in set(items):
            inverted.setdefault(item, []).append(i)
    freq = pd.DataFrame({"Bahan": list(inverted), "Jumlah resep": [len(v) for v in inverted.values()]})
    catalog = pd.DataFrame({
        "Resep": recipes["recipe_title"].to_numpy(),
        "Kelompok": recipes["dish_group"].to_numpy(),
        "Kesulitan": recipes["difficulty"].to_numpy(),
        "Total (mnt)": (recipes["est_prep_time_min"] + recipes["est_cook_time_min"]).astype(int).to_numpy(),
        "Jumlah bahan": [len(x) for x in recipe_ingredients],
    })
    return inverted, freq.sort_values(["Jumlah resep", "Bahan"], ascending=[False, True]).reset_index(drop=True), catalog


inverted, freq_df, catalog = build_indexes()


def add_to_pantry(item):
    if item in POPULAR_SET:
        if item not in st.session_state.picked:
            st.session_state.picked = list(st.session_state.picked) + [item]
    else:
        current = [x.strip() for x in st.session_state.typed.split(",") if x.strip()]
        if item not in current:
            st.session_state.typed = ", ".join(current + [item])


def show_recipe_detail(idx):
    rec = recipes.loc[idx]
    st.markdown(
        f'<div class="detail"><div class="eyebrow">{esc(rec["dish_group"])}</div>'
        f'<div class="hsec" style="margin-bottom:.3rem">{esc(rec["recipe_title"])}</div>'
        f'<span class="pill">{esc(rec["difficulty"])}</span> '
        f'<span class="pill">Siap {int(rec["est_prep_time_min"])} · Masak {int(rec["est_cook_time_min"])} mnt</span> '
        f'<span class="pill">{len(recipe_ingredients[idx])} bahan</span></div>',
        unsafe_allow_html=True,
    )
    st.write(rec["description"])
    l, r = st.columns(2)
    with l:
        st.markdown("**Bahan**")
        for line in parse_list(rec["ingredients"]):
            st.markdown(f"- {line}")
    with r:
        st.markdown("**Langkah**")
        for n, step in enumerate(parse_list(rec["directions"]), start=1):
            st.markdown(f"{n}. {step}")


with tab_browse:
    st.markdown('<div class="eyebrow">Arsip katalog</div><div class="hsec">Jelajahi bahan dan resep</div>', unsafe_allow_html=True)
    st.caption(f"Seluruh {len(freq_df):,} istilah bahan dan {len(catalog):,} resep di katalog. Cocok untuk eksplorasi sendiri sebelum mencari rekomendasi.")
    view = st.segmented_control("Tampilan", ["Daftar bahan", "Semua resep"], default="Daftar bahan", label_visibility="collapsed")

    if view == "Semua resep":
        c1, c2, c3 = st.columns([2.2, 2, 1.4])
        q = c1.text_input("Cari judul resep", placeholder="Cari judul resep, mis. lasagna", label_visibility="collapsed", key="q_recipe")
        groups = c2.multiselect("Kelompok", sorted(catalog["Kelompok"].unique()), placeholder="Semua kelompok", label_visibility="collapsed")
        diffs = c3.multiselect("Kesulitan", ["Easy", "Medium", "Hard"], placeholder="Semua tingkat", label_visibility="collapsed")
        view_df = catalog
        if q:
            view_df = view_df[view_df["Resep"].str.contains(q.strip(), case=False, regex=False)]
        if groups:
            view_df = view_df[view_df["Kelompok"].isin(groups)]
        if diffs:
            view_df = view_df[view_df["Kesulitan"].isin(diffs)]
        st.caption(f"{len(view_df):,} dari {len(catalog):,} resep · klik satu baris untuk melihat detailnya")
        ev = st.dataframe(view_df, hide_index=True, height=380, width="stretch", on_select="rerun",
                          selection_mode="single-row", key="tbl_recipes")
        if ev.selection.rows:
            show_recipe_detail(int(view_df.index[ev.selection.rows[0]]))
    else:
        c1, c2 = st.columns([3, 1.4])
        q = c1.text_input("Cari bahan", placeholder="Cari bahan, mis. mozzarella", label_visibility="collapsed", key="q_ing")
        order = c2.selectbox("Urutkan", ["Paling sering dipakai", "A sampai Z"], label_visibility="collapsed")
        ing_df = freq_df
        if q:
            ing_df = ing_df[ing_df["Bahan"].str.contains(q.strip().lower(), regex=False)]
        if order == "A sampai Z":
            ing_df = ing_df.sort_values("Bahan")
        st.caption(f"{len(ing_df):,} dari {len(freq_df):,} bahan · klik satu baris untuk melihat resep yang memakainya")
        left, right = st.columns([0.9, 1.6])
        with left:
            ev = st.dataframe(
                ing_df, hide_index=True, height=460, width="stretch", on_select="rerun",
                selection_mode="single-row", key="tbl_ing",
                column_config={"Jumlah resep": st.column_config.ProgressColumn(
                    "Jumlah resep", min_value=0, max_value=int(freq_df["Jumlah resep"].max()), format="%d")},
            )
        with right:
            if ev.selection.rows:
                item = ing_df.iloc[ev.selection.rows[0]]["Bahan"]
                ids = inverted[item]
                st.markdown(f'<div class="hsec">{esc(item)}<small>dipakai di {len(ids):,} resep</small></div>', unsafe_allow_html=True)
                st.button("Tambahkan ke bahan saya", on_click=add_to_pantry, args=(item,), key="add_pantry",
                          help="Menambahkan bahan ini ke tab Rekomendasi")
                st.dataframe(catalog.loc[ids].sort_values("Jumlah bahan"), hide_index=True, height=350, width="stretch")
            else:
                st.info("Pilih satu bahan di tabel kiri untuk melihat resep yang memakainya.")

# ---------------------------------------------------------------- tab: performa
with tab_perf:
    st.markdown("### Seberapa baik modelnya?")
    st.caption("Data test 313 query, skenario realistis (nama bahan umum + noise). Sumber: Laporan IS411 / notebook.")

    st.markdown(
        """
        <div class="tiles">
          <div class="tile"><small>HitRate@5 · M3 saja</small><b>0,8115</b></div>
          <div class="tile hl"><small>HitRate@5 · M3 + M4</small><b>0,8562</b></div>
          <div class="tile"><small>Peningkatan</small><b>+4,5 poin</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### HitRate@5 per sistem")
    st.caption("Proporsi query yang resep targetnya muncul di 5 hasil teratas.")
    systems = [
        ("M3 + re-ranking Logistic Regression", 0.8562), ("M3 + re-ranking Random Forest", 0.8211),
        ("M3 (retrieval saja)", 0.8115), ("M3 + re-ranking XGBoost", 0.8115),
        ("M3 + re-ranking HistGradientBoosting", 0.7923), ("M0 Overlap", 0.7284),
        ("M2 TF-IDF + Cosine", 0.7188), ("M1 KNN-Jaccard", 0.6997),
    ]
    best = max(v for _, v in systems)
    rows = "".join(
        f'<div class="mrow {"best" if v == best else ""}"><span>{esc(n)}</span>'
        f'<div class="bar"><div style="width:{v*100:.1f}%"></div></div><span class="val">{v:.4f}</span></div>'
        for n, v in systems
    )
    st.markdown(rows, unsafe_allow_html=True)
    st.markdown(
        "Re-ranking Logistic Regression **signifikan** memperbaiki M3 (McNemar p = 0,004; CI 95% selisih [0,016; 0,077]). "
        "Selisih Random Forest, XGBoost, dan HistGradientBoosting tidak diuji signifikansinya."
    )

    st.markdown("#### Metrik lengkap")
    full = pd.DataFrame(
        {
            "Model": ["M0 Overlap", "M1 KNN-Jaccard", "M2 TF-IDF + Cosine", "M3 (terpilih)",
                      "M3 + Logistic Regression", "M3 + Random Forest", "M3 + XGBoost", "M3 + HistGradientBoosting"],
            "HitRate@5": [0.7284, 0.6997, 0.7188, 0.8115, 0.8562, 0.8211, 0.8115, 0.7923],
            "MRR@10": [0.5914, 0.5711, 0.6044, 0.6870, 0.7602, 0.7226, 0.7118, 0.6977],
            "NDCG@10": [0.6371, 0.6288, 0.6448, 0.7269, 0.7893, 0.7545, 0.7478, 0.7315],
        }
    ).set_index("Model")
    st.dataframe(full.style.format("{:.4f}").highlight_max(axis=0, color="#DDEBDD"), width="stretch")

    st.markdown("#### Mengapa Logistic Regression yang dipilih?")
    cv = pd.DataFrame(
        {"HitRate@5 CV standar": [0.7537, 0.7710, 0.7971, 0.7846],
         "HitRate@5 CV tertahan": [0.7414, 0.6828, 0.6190, 0.6009],
         "PR-AUC CV tertahan": [0.5895, 0.4723, 0.4456, 0.3548]},
        index=["Logistic Regression", "Random Forest", "HistGradientBoosting", "XGBoost"],
    )
    st.dataframe(cv.style.format("{:.4f}").highlight_max(axis=0, color="#DDEBDD"), width="stretch")
    st.caption("Model berbasis pohon bagus di CV standar tetapi turun jauh di skenario tertahan (menghafal pola query "
               "latihan). Logistic Regression paling stabil.")

    st.markdown("#### Hyperparameter tuning")
    st.markdown(
        "- Grid Search dan Bayesian Optimization (Optuna TPE) dijalankan untuk Logistic Regression, Random Forest, "
        "HistGradientBoosting, dan XGBoost.\n"
        "- ExtraTrees dan XGBRanker (LTR) dibandingkan dengan parameter bawaan; keduanya tidak kompetitif sehingga tidak di-tuning.\n"
        "- Tuning **tidak** menaikkan HitRate@5 test Logistic Regression (selisih 0,000), jadi model aplikasi ini tetap Logistic Regression."
    )

# ------------------------------------------------------------------ tab: tentang
with tab_about:
    st.markdown("### Cara kerja")
    st.markdown(
        """
        1. **Pembersihan bahan** – `1 cup grated Parmigiano Reggiano` dinormalisasi menjadi `parmesan`.
        2. **Retrieval (M3)** – TF-IDF + cosine similarity mengambil 50 resep paling mirip dengan isi dapur.
        3. **Re-ranking (M4)** – Logistic Regression memberi skor peluang tiap kandidat memakai fitur seperti
           `score_gap`, `cos_ingredient`, `n_missing`, dan `query_used`, lalu kandidat diurutkan ulang.
        4. **Hasil** – resep teratas, lengkap dengan bahan yang sudah ada dan yang perlu dibeli.
        """
    )
    st.markdown("### Keterbatasan")
    st.markdown(
        "- Label evaluasi berasal dari query simulasi (resep asal), bukan pilihan pengguna nyata.\n"
        "- Dataset tidak memiliki rating, riwayat klik, atau harga bahan.\n"
        "- Nama bahan sebaiknya dalam bahasa Inggris dan umum."
    )
    st.markdown("### Tim")
    st.markdown("Yoga Wyas Pramudita · Eldo Sanders · Muhammad Sagara Waluya · Reyner Devlin Saputra  \n"
                "IS411 Data Modelling · Universitas Multimedia Nusantara")
