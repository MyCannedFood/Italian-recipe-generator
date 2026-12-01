import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from config import (
    N_CANDIDATES, ML_FEATURES, ML_NUMERIC, ML_CATEGORICAL,
    load_data, clean_ingredients_v2, ingredient_keys,
    recipe_ingredients, vocab, vocab_set, ingredient_index, key_index,
    ingredient_keys_matrix, recipe_ingredients_matrix, recipe_lengths,
    idf, ingredient_frequency, recipes,
)
from recommender import get_m3_best, ItalianRecipeRecommender

# Ensure data is loaded
load_data()


# Pre-computed recipe metadata for features
recipe_item_keys = [[ingredient_keys(item) for item in items] for items in recipe_ingredients]
recipe_key_sets = [set().union(*keys) for keys in recipe_item_keys]
recipe_idf = [np.array([idf[item] for item in items]) for items in recipe_ingredients]
recipe_tabular = recipes[["dish_group", "difficulty", "n_steps", "est_prep_time_min", "est_cook_time_min"]].reset_index(drop=True)

# M3 model 
_m3_model: ItalianRecipeRecommender = None


def get_m3_model() -> ItalianRecipeRecommender:
    global _m3_model
    if _m3_model is None:
        _m3_model = get_m3_best()
    return _m3_model


_m2_model: ItalianRecipeRecommender = None
_binarizer = None
_recipe_binary = None


def _get_m2_model() -> ItalianRecipeRecommender:
    """M2 (ingredient-only cosine) dibuat sekali saja, bukan di setiap request."""
    global _m2_model
    if _m2_model is None:
        _m2_model = ItalianRecipeRecommender(mode="ingredient", use_idf=True, drop_staples=False, alpha=1.0)
        _m2_model.fit(recipe_ingredients)
    return _m2_model


def _get_binary_recipes():
    global _binarizer, _recipe_binary
    if _binarizer is None:
        from sklearn.preprocessing import MultiLabelBinarizer
        _binarizer = MultiLabelBinarizer(classes=vocab)
        _recipe_binary = _binarizer.fit_transform(recipe_ingredients).astype(bool)
    return _binarizer, _recipe_binary


def _masked_scores(m3, query, allowed):
    """Skor M3; resep yang tidak lolos filter (allowed=False) diberi -inf."""
    scores = m3.score([query])[0]
    if allowed is not None:
        scores = np.where(np.asarray(allowed, dtype=bool), scores, -np.inf)
    return scores


def compute_m4_features(pantry: list[str], allowed=None) -> pd.DataFrame:
    """Fitur M4 untuk top-N kandidat M3. `allowed` (bool array per resep) = filter sebelum kandidat dipilih."""
    load_data()
    query = clean_ingredients_v2(pantry)
    m3 = get_m3_model()

    # Get M3 scores and top-N candidates
    m3_scores = _masked_scores(m3, query, allowed)
    candidates = np.argsort(-m3_scores)[:N_CANDIDATES]
    candidates = candidates[np.isfinite(m3_scores[candidates])]
    if len(candidates) == 0:
        return pd.DataFrame()

    # Query keys for coverage computation
    query_keys = {k for item in query for k in ingredient_keys(item)}
    query_key_list = [ingredient_keys(item) for item in query]
    query_key_union = set().union(*query_key_list) if query_key_list else set()

    # Cosine similarities
    cos_both = (m3.vectorizer_.transform([query]) @ m3.item_matrix_.T).toarray()[0]
    
    # M2 (ingredient-only) cosine
    cos_ingredient = _get_m2_model().score([query])[0]

    # Exact overlap (binary)
    binarizer, recipe_binary = _get_binary_recipes()
    query_binary = binarizer.transform([[x for x in query if x in vocab_set]]).astype(bool)
    exact_overlap = (query_binary @ recipe_binary.T)[0]

    top_score = m3_scores[candidates[0]]
    rows = []

    for rank, r in enumerate(candidates, start=1):
        owned = np.array([bool(keys & query_key_union) for keys in recipe_item_keys[r]])
        size = len(owned)
        n_owned = owned.sum()
        n_missing = size - n_owned

        # IDF stats
        idf_vals = recipe_idf[r]
        idf_owned_mean = idf_vals[owned].mean() if n_owned > 0 else 0.0
        idf_owned_max = idf_vals[owned].max() if n_owned > 0 else 0.0
        idf_missing_mean = idf_vals[~owned].mean() if n_missing > 0 else 0.0

        # Query used: proportion of query ingredients that appear in recipe
        query_used = np.mean([bool(qk & recipe_key_sets[r]) for qk in query_key_list]) if query_key_list else 0.0

        # Jaccard
        jaccard = exact_overlap[r] / (len(query) + size - exact_overlap[r]) if (len(query) + size - exact_overlap[r]) > 0 else 0.0

        rows.append({
            "query_id": 0,  # single query
            "target": -1,   # unknown for user query
            "recipe": r,
            "label": 0,     # not used for inference
            "m3_rank": rank,
            "m3_score": float(m3_scores[r]),
            "score_gap": float(top_score - m3_scores[r]),
            "cos_both": float(cos_both[r]),
            "cos_ingredient": float(cos_ingredient[r]),
            "exact_overlap": float(exact_overlap[r]),
            "jaccard": float(jaccard),
            "coverage": float(n_owned / size) if size > 0 else 0.0,
            "n_missing": int(n_missing),
            "query_used": float(query_used),
            "idf_owned_mean": float(idf_owned_mean),
            "idf_owned_max": float(idf_owned_max),
            "idf_missing_mean": float(idf_missing_mean),
            "recipe_size": int(size),
        })

    frame = pd.DataFrame(rows)
    # Join tabular recipe features
    frame = frame.join(recipe_tabular, on="recipe")
    return frame


def recommend_from_pantry(pantry: list[str], k: int = 5, use_m4: bool = True, model=None,
                          threshold: float = None, allowed=None) -> pd.DataFrame:
    """Rekomendasi top-k. `allowed` = bool array per resep (filter jenis hidangan/waktu/kesulitan)."""
    load_data()
    query = clean_ingredients_v2(pantry)
    m3 = get_m3_model()
    columns = ["idx", "m3_rank", "Resep", "Skor", "Bahan dimiliki", "Perlu dibeli"]

    if use_m4 and model is not None:
        feat_df = compute_m4_features(pantry, allowed=allowed)
        feat_df = feat_df[feat_df["m3_score"] > 0].copy() if len(feat_df) else feat_df
        if feat_df.empty:
            return pd.DataFrame(columns=columns)

        feat_df["m4_proba"] = model.predict_proba(feat_df[ML_FEATURES])[:, 1]
        feat_df = feat_df.sort_values("m4_proba", ascending=False).head(k)
        score_col = "m4_proba"
    else:
        scores = _masked_scores(m3, query, allowed)
        top = [i for i in np.argsort(-scores)[:k] if np.isfinite(scores[i]) and scores[i] > 0]
        if not top:
            return pd.DataFrame(columns=columns)
        coverage = m3.coverage([query])[0]
        feat_df = pd.DataFrame({
            "recipe": top, "score": [float(scores[i]) for i in top], "coverage": [float(coverage[i]) for i in top],
            "m3_rank": range(1, len(top) + 1),
        })
        score_col = "score"

    have = {key for item in query for key in ingredient_keys(item)}
    results = []
    for _, row in feat_df.iterrows():
        idx = int(row["recipe"])
        missing = [item for item in recipe_ingredients[idx] if not (ingredient_keys(item) & have)]
        results.append({
            "idx": idx,
            "m3_rank": int(row["m3_rank"]),
            "Resep": recipes.loc[idx, "recipe_title"],
            "Skor": round(float(row[score_col]), 3),
            "Bahan dimiliki": f"{row['coverage']:.0%}",
            "Perlu dibeli": ", ".join(missing),
        })

    return pd.DataFrame(results, columns=columns)
