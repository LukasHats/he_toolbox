"""Search for the best prompt words, for KEEP and for CONCH: which wordings per class fit the annotations best?

    python approaches/01_text_prompt_zero_shot/search_prompts.py                          # both models, same sample of tiles
    python approaches/01_text_prompt_zero_shot/search_prompts.py --models keep --sample 0   # KEEP on all annotated tiles

benchmark_prompts.py compares vocabularies written by hand. Here every class has a pool of wordings, and the search adds
or removes one wording at a time as long as the result improves (several random starts). There are three goals:

    tumour + healthy              the score of benchmark_prompts.py
    tumour + healthy + necrosis   tumour and healthy count double, necrosis counts once
    all classes                   the same, and stroma (called stroma) counts once

If several word sets reach (almost) the same goal, the one with the best tumour + healthy score is taken.

The search uses the annotations, so its result on the same slides is too good. Therefore it is repeated once per patient
without that patient, and only the left-out patient is scored ("new patient" rows). Compare those rows.

Output: outputs/01_text_prompt_zero_shot/prompt_benchmark/ (search.csv, search.png, search_per_slide.csv, found_vocabularies.json)
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "common")]
from benchmark_prompts import MEASURES, annotated_tiles, measure, plot_benchmark, summarise  # noqa: E402
from results import MAP_MPP, ROI_ORDER, load_config  # noqa: E402
from run_slides import APPROACH  # noqa: E402
from vocabularies import VOCABULARIES, predict, text_embeddings  # noqa: E402
from whole_slide import tiles_folder  # noqa: E402

CLASSES = ["tumor", "healthy_epithelial", "healthy_alveolar", "stroma", "necrosis", "lymphatic_stroma"]
OPTIONAL = {"lymphatic_stroma"}  # the search may leave this class out
MAX_WORDINGS, MIN_GAIN, STARTS, TIE = 6, 0.001, 40, 0.005
MORE_WORDINGS = {  # added to the wordings that the hand-written vocabularies use for the class
    "tumor": ["solid sheets of tumor cells", "malignant glands", "poorly differentiated carcinoma", "keratinizing squamous cell carcinoma",
              "tumor cells infiltrating desmoplastic stroma", "acinar adenocarcinoma"],
    "healthy_epithelial": ["bronchial epithelium", "normal respiratory epithelium", "ciliated epithelium on a basement membrane", "bronchial mucosa", "normal bronchiole",
                           "bronchial glands", "normal squamous epithelium", "basal cell hyperplasia", "bland epithelium with small regular nuclei", "reactive epithelium"],
    "healthy_alveolar": ["normal lung parenchyma", "thin alveolar septa with air spaces", "alveoli", "alveoli filled with macrophages", "healthy lung tissue", "emphysema"],
    "stroma": ["fibrosis", "loose connective tissue", "fibroblasts", "hyalinized collagen", "blood vessel wall", "inflamed stroma", "granulation tissue", "tumor stroma"],
    "necrosis": ["necrotic tissue", "dead cells without nuclei", "karyorrhectic debris", "eosinophilic necrotic tissue with nuclear dust", "fibrin and necrotic debris"],
    "lymphatic_stroma": ["lymphocytes", "lymphocytes and plasma cells", "lymph node tissue"],
}
GOALS = {
    "tumour + healthy": {"tumour → tumour": 1 / 2, "healthy epithelium → healthy": 1 / 4, "healthy alveolar → healthy": 1 / 4},
    "tumour + healthy + necrosis": {"tumour → tumour": 2 / 5, "healthy epithelium → healthy": 1 / 5, "healthy alveolar → healthy": 1 / 5, "necrosis → necrosis": 1 / 5},
    "all classes": {"tumour → tumour": 1 / 3, "healthy epithelium → healthy": 1 / 6, "healthy alveolar → healthy": 1 / 6, "necrosis → necrosis": 1 / 6, "stroma → stroma": 1 / 6},
}
HAND_WRITTEN = ["annotated classes, many wordings", "annotated classes, 2 wordings"]


def pools():
    pool = {c: list(MORE_WORDINGS[c]) for c in CLASSES}
    for vocabulary in VOCABULARIES.values():
        for c in CLASSES:
            pool[c] += [w for w in vocabulary.get(c, []) if w not in pool[c]]
    return pool


def tile_gain(slides, goal):
    """What each tile adds to the goal if it gets class c, tiles x classes. The best total is 1."""
    gains = [np.zeros((len(s["area"]), len(CLASSES)), np.float32) for s in slides]
    for column, weight in GOALS[goal].items():
        roi, right, _ = MEASURES[column]
        areas = [s["area"][:, ROI_ORDER.index(roi)] for s in slides]
        used = [i for i, a in enumerate(areas) if a.sum() * MAP_MPP ** 2 / 1e6 >= 0.01]
        for i in used:
            gains[i] += weight / len(used) * (areas[i] / areas[i].sum())[:, None] * np.isin(CLASSES, right)
    return np.concatenate(gains)


def search(slides, text, goal, seed=0):
    """Best vocabulary for these slides: {class: [wordings]}."""
    pool, rng, results = pools(), np.random.default_rng(seed), []
    gain, main_gain = tile_gain(slides, goal), tile_gain(slides, "tumour + healthy")
    keep = gain.any(1)
    gain, main_gain, features = gain[keep], main_gain[keep], np.concatenate([s["features"] for s in slides]).astype(np.float32)[keep]
    vectors = [np.stack([text[w] for w in pool[c]]).astype(np.float32) for c in CLASSES]
    similar, gram = [features @ v.T for v in vectors], [v @ v.T for v in vectors]

    def score(c, chosen):  # cosine between every tile and the mean text of the class
        return similar[c] @ chosen.astype(np.float32) / np.sqrt(chosen @ gram[c] @ chosen) if chosen.any() else np.full(len(gain), -9, np.float32)

    for start in range(STARTS):
        if start < len(HAND_WRITTEN):
            chosen = [np.isin(pool[c], VOCABULARIES[HAND_WRITTEN[start]].get(c, [])) for c in CLASSES]
        else:
            chosen = [np.isin(np.arange(len(pool[c])), rng.choice(len(pool[c]), rng.integers(1, 4), replace=False)) for c in CLASSES]
        columns = np.stack([score(c, chosen[c]) for c in range(len(CLASSES))], axis=1)
        total = np.take_along_axis(gain, columns.argmax(1)[:, None], 1).sum()
        while True:
            step = (total + MIN_GAIN, None)
            for c in range(len(CLASSES)):
                others = columns.copy()
                others[:, c] = -99
                winner = others.argmax(1)[:, None]
                other_score, other_gain = np.take_along_axis(others, winner, 1)[:, 0], np.take_along_axis(gain, winner, 1)[:, 0]
                for w in range(len(chosen[c])):
                    new = chosen[c].copy()
                    new[w] = ~new[w]
                    if new.sum() > MAX_WORDINGS or (not new.any() and CLASSES[c] not in OPTIONAL):
                        continue
                    column = score(c, new)
                    value = np.where(column > other_score, gain[:, c], other_gain).sum()
                    if value > step[0]:
                        step = (value, (c, new, column))
            if step[1] is None:
                break
            total, (c, chosen[c], columns[:, c]) = step
        main_score = np.take_along_axis(main_gain, columns.argmax(1)[:, None], 1).sum()
        results.append((total, main_score, {CLASSES[c]: [w for w, use in zip(pool[CLASSES[c]], chosen[c]) if use] for c in range(len(CLASSES)) if chosen[c].any()}))
    top = max(r[0] for r in results)
    return max((r for r in results if r[0] >= top - TIE), key=lambda r: r[1])[2]


def score(name, vocabulary, slides, text):
    return [{"vocabulary": name, "scoring": "average", "slide": s["slide"], "patient": s["patient"], **measure(predict(vocabulary, s["features"], text), s)} for s in slides]


def without_patient(job):
    model, slides, text, goal, patient = job
    vocabulary = search([s for s in slides if s["patient"] != patient], text, goal)
    return score(f"{model} · search, {goal}: new patient", vocabulary, [s for s in slides if s["patient"] == patient], text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["keep", "conch"])
    parser.add_argument("--sample", type=int, default=100, help="random tiles per class and slide, 0 = all")
    args = parser.parse_args()
    _, output_root, entries = load_config()
    out = output_root / APPROACH / "prompt_benchmark"
    entries = [e for e in entries if e.get("rois_geojson") and (tiles_folder(output_root, e) / "zs_keep_epithelium_tiles.csv").exists()]
    rows, found = [], {}
    for model in args.models:
        name = model.upper()
        text = text_embeddings(output_root / APPROACH / "text_embeddings", model, more=[w for ws in MORE_WORDINGS.values() for w in ws])
        slides = [annotated_tiles(e, tiles_folder(output_root, e), out / "cache", model, args.sample) for e in entries]
        by_hand = summarise(pd.DataFrame([r for v in VOCABULARIES if not v.startswith("found") for r in score(v, VOCABULARIES[v], slides, text)]))["score"].droplevel(1)
        print(f"{name}: {len(slides)} slides, best words by hand:\n{by_hand.sort_values(ascending=False).head(4).round(3).to_string()}\n", flush=True)
        for v in dict.fromkeys([by_hand.idxmax(), *HAND_WRITTEN]):
            rows += score(f"{name} · by hand: {v}", VOCABULARIES[v], slides, text)
        with ProcessPoolExecutor(5) as pool:
            final = {goal: pool.submit(search, slides, text, goal) for goal in GOALS}
            for result in pool.map(without_patient, [(name, slides, text, goal, p) for goal in GOALS for p in sorted({s["patient"] for s in slides})]):
                rows += result
            for goal, job in final.items():
                found[f"{model}: {goal}"] = job.result()
                rows += score(f"{name} · search, {goal}: same slides", job.result(), slides, text)
    per_slide = pd.DataFrame(rows)
    per_slide.to_csv(out / "search_per_slide.csv", index=False)
    table = summarise(per_slide)
    table.to_csv(out / "search.csv")
    (out / "found_vocabularies.json").write_text(json.dumps(found, indent=1, ensure_ascii=False))
    plot_benchmark(out / "search.png", table, per_slide[per_slide["vocabulary"] == table.index[0][0]][list(MEASURES)].notna().sum(), "Words found by search and words written by hand")
    pd.set_option("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 80)
    print(f"{table.droplevel(1).round(3).to_string()}\n\n{json.dumps(found, indent=1, ensure_ascii=False)}\nwritten to {out}")


if __name__ == "__main__":
    main()
