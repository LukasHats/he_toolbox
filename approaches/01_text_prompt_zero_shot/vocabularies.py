"""The KEEP prompt vocabularies we compare, and how a tile gets its class from one of them.

A vocabulary is {class: [wordings]}. Class names are the shared ones of common/results.py; "healthy" is used when a
vocabulary does not tell epithelium from alveoli. Every wording is put into the sentence templates and averaged.
A class with several wordings is scored either by their average ("average") or by its best wording ("best wording").
"""

import hashlib

import numpy as np

TEMPLATES = ["an H&E image of {}.", "a histopathology image of {}.", "{}."]  # same as in the notebook

VOCABULARIES = {
    # basic words
    "malignant / benign": {"tumor": ["malignant"], "healthy": ["benign"]},
    "tumor / normal": {"tumor": ["tumor"], "healthy": ["normal"]},
    "cancer / healthy": {"tumor": ["cancer"], "healthy": ["healthy"]},
    "malignant / benign / necrosis": {"tumor": ["malignant"], "healthy": ["benign"], "necrosis": ["necrosis"]},
    "tumor / normal / necrosis": {"tumor": ["tumor"], "healthy": ["normal"], "necrosis": ["necrosis"]},
    "malignant / benign / stroma / necrosis": {"tumor": ["malignant"], "healthy": ["benign"], "stroma": ["stroma"], "necrosis": ["necrosis"]},
    "malignant / benign / necrotic tissue": {"tumor": ["malignant tissue"], "healthy": ["benign tissue"], "necrosis": ["necrotic tissue"]},
    # epithelium
    "malignant / benign epithelium": {"tumor": ["malignant epithelium"], "healthy": ["benign epithelium"]},
    "malignant / benign epithelium / necrosis": {"tumor": ["malignant epithelium"], "healthy": ["benign epithelium"], "necrosis": ["necrosis"]},
    "malignant / benign epithelium / stroma / necrosis": {"tumor": ["malignant epithelium"], "healthy": ["benign epithelium"], "stroma": ["stroma"], "necrosis": ["necrosis"]},
    "malignant / benign epithelium / alveoli / necrosis": {
        "tumor": ["malignant epithelium"], "healthy_epithelial": ["benign epithelium"], "healthy_alveolar": ["normal alveolar lung tissue"], "necrosis": ["necrosis"]},
    "malignant / benign epithelium / alveoli / stroma / necrosis": {
        "tumor": ["malignant epithelium"], "healthy_epithelial": ["benign epithelium"], "healthy_alveolar": ["normal alveolar lung tissue"],
        "stroma": ["stroma"], "necrosis": ["necrosis"]},
    # the names of our annotations as words
    "annotation names": {"tumor": ["carcinoma"], "healthy_epithelial": ["healthy epithelium"], "healthy_alveolar": ["healthy alveolar tissue"], "stroma": ["stroma"], "necrosis": ["necrosis"]},
    "annotation names, 'normal'": {"tumor": ["carcinoma"], "healthy_epithelial": ["normal epithelium"], "healthy_alveolar": ["normal alveolar tissue"], "stroma": ["stroma"], "necrosis": ["necrosis"]},
    "annotation names, lung words": {
        "tumor": ["lung cancer"], "healthy_epithelial": ["normal bronchial epithelium"], "healthy_alveolar": ["normal lung alveoli"], "stroma": ["fibrous stroma"], "necrosis": ["tumor necrosis"]},
    # the annotated classes with several wordings each
    "annotated classes, 2 wordings": {
        "tumor": ["malignant epithelial cells", "carcinoma cells with enlarged pleomorphic nuclei"],
        "healthy_epithelial": ["benign epithelial cells", "normal bronchial epithelial cells"],
        "healthy_alveolar": ["normal pneumocytes lining alveoli", "normal alveolar lung tissue"], "stroma": ["stroma"], "necrosis": ["necrosis"]},
    "annotated classes + blood + immune": {
        "tumor": ["malignant epithelial cells", "carcinoma cells with enlarged pleomorphic nuclei"],
        "healthy_epithelial": ["benign epithelial cells", "normal bronchial epithelial cells"],
        "healthy_alveolar": ["normal pneumocytes lining alveoli", "normal alveolar lung tissue"], "stroma": ["stroma"], "necrosis": ["necrosis"],
        "lymphatic_stroma": ["immune cells"], "blood": ["blood"]},
    "annotated classes, many wordings": {
        "tumor": ["malignant epithelial cells", "carcinoma cells with enlarged pleomorphic nuclei", "invasive carcinoma", "lung adenocarcinoma", "lung squamous cell carcinoma", "nests of tumor cells"],
        "healthy_epithelial": ["benign epithelial cells", "normal bronchial epithelium", "pseudostratified ciliated columnar epithelium with goblet cells", "seromucinous bronchial glands", "squamous metaplasia"],
        "healthy_alveolar": ["normal pneumocytes lining alveoli", "normal alveolar lung tissue", "normal lung parenchyma with thin alveolar walls"],
        "stroma": ["stroma", "fibrous connective tissue", "collagen fibers with spindle-shaped fibroblasts", "smooth muscle"],
        "necrosis": ["necrosis", "necrotic debris", "coagulative necrosis with ghost cells"]},
    # the three sets of the notebook
    "notebook: epithelium": {
        "tumor": ["malignant epithelial cells", "carcinoma cells with enlarged pleomorphic nuclei"],
        "healthy": ["benign epithelial cells", "normal pneumocytes lining alveoli", "normal bronchial epithelial cells"],
        "stroma": ["stroma"], "lymphatic_stroma": ["immune cells"], "necrosis": ["necrosis"], "blood": ["blood"]},
    "notebook: generic": {
        "tumor": ["tumor", "cancer"], "healthy": ["healthy tissue", "normal tissue"], "healthy_epithelial": ["epithelium"], "stroma": ["stroma"],
        "lymphatic_stroma": ["immune cells"], "necrosis": ["necrosis"], "blood": ["blood"]},
    "notebook: lung_specific": {
        "tumor": ["lung adenocarcinoma", "lung squamous cell carcinoma", "non-small cell lung carcinoma"],
        "healthy_alveolar": ["normal alveolar lung tissue", "normal lung parenchyma with thin alveolar walls"],
        "healthy_epithelial": ["normal bronchial epithelium", "benign ciliated respiratory epithelium"],
        "stroma": ["fibrous stroma", "desmoplastic tumor stroma"], "lymphatic_stroma": ["dense lymphocytic infiltrate", "lymphoid aggregate"],
        "necrosis": ["tumor necrosis", "necrotic debris"], "blood": ["hemorrhage", "red blood cells"], "mucus": ["extracellular mucus"],
        "adipose_tissue": ["adipose tissue"], "cartilage": ["bronchial cartilage"]},
}
_many, _two = VOCABULARIES["annotated classes, many wordings"], VOCABULARIES["annotated classes, 2 wordings"]
VOCABULARIES["many wordings, plain stroma + necrosis"] = {**_many, "stroma": ["stroma"], "necrosis": ["necrosis"]}
VOCABULARIES["2 tumour wordings, many healthy, plain rest"] = {**_two, "healthy_epithelial": _many["healthy_epithelial"], "healthy_alveolar": _many["healthy_alveolar"]}
# best words for tumour + healthy + necrosis on all 42 annotated slides (search_prompts.py, 2026-12-22)
VOCABULARIES["found by search, KEEP"] = {
    "tumor": ["tumor", "malignant epithelial cells"],
    "healthy_epithelial": ["bronchial glands", "benign epithelium", "normal epithelium", "benign epithelial cells"],
    "healthy_alveolar": ["alveoli filled with macrophages"],
    "stroma": ["loose connective tissue"],
    "necrosis": ["eosinophilic necrotic tissue with nuclear dust", "necrosis"],
}
VOCABULARIES["found by search, CONCH"] = {
    "tumor": ["keratinizing squamous cell carcinoma", "acinar adenocarcinoma"],
    "healthy_epithelial": ["ciliated epithelium on a basement membrane", "basal cell hyperplasia", "healthy epithelium", "normal epithelium", "seromucinous bronchial glands"],
    "healthy_alveolar": ["normal alveolar tissue"],
    "stroma": ["fibrosis"],
    "necrosis": ["fibrin and necrotic debris", "necrosis", "tumor necrosis", "necrotic debris", "coagulative necrosis with ghost cells"],
}
SCORING = ["average", "best wording"]
DEFAULT_MODEL, DEFAULT = "conch", ("found by search, CONCH", "average")  # used by whole_slide.py


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def text_embeddings(folder, model="keep", more=()):
    """wording -> vector (average over the templates), saved in `folder` because loading the text model takes a while."""
    wordings = sorted({w for v in VOCABULARIES.values() for ws in v.values() for w in ws} | set(more))
    cache = folder / f"text_{model}_{hashlib.sha1(repr((wordings, TEMPLATES)).encode()).hexdigest()[:8]}.npz"
    if not cache.exists():
        import lazyslide as zs
        folder.mkdir(parents=True, exist_ok=True)
        vectors = np.asarray(zs.tl.text_embedding([t.format(w) for w in wordings for t in TEMPLATES], model=model))
        np.savez(cache, vectors=unit(vectors).reshape(len(wordings), len(TEMPLATES), -1).sum(1))
    return dict(zip(wordings, np.load(cache)["vectors"]))


def predict(vocabulary, features, text, scoring="average"):
    """Class name per tile: the class whose text is most similar to the tile. features: one unit vector per tile."""
    names = np.array(list(vocabulary))
    if scoring == "average":
        scores = features @ np.stack([unit(np.sum([text[w] for w in vocabulary[n]], axis=0)) for n in names]).T
    else:
        scores = np.stack([(features @ unit(np.stack([text[w] for w in vocabulary[n]])).T).max(1) for n in names], axis=1)
    return names[scores.argmax(1)]
