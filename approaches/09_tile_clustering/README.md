# Approach 9: Clustering of tile embeddings

Groups the 112 µm tiles of all slides by how similar they look to a pathology model, without labels or words. Shows which tissue types the model separates by itself.

## Method

- **Tiles and embeddings:** the ones saved by approach 1 (KEEP or CONCH). Nothing new has to be computed, so it runs on the CPU in under a minute (without the maps).
- **Clusters:** PCA (50) and k-means on 700 random tiles per slide, then every tile goes to the closest cluster.
- **Names:** a cluster gets the name of the annotated class it collects best, or `none` if it collects no class at least 1.5 times better than chance. Only this step uses the annotations.
- **Score:** as in the prompt benchmark of approach 1 (share of the annotated area, mean over slides). Clusters are named without the patient that is scored.

## Run

```bash
python approaches/09_tile_clustering/cluster_tiles.py                 # KEEP, 20 clusters
python approaches/09_tile_clustering/cluster_tiles.py --model conch
python approaches/09_tile_clustering/cluster_tiles.py --score-only    # tables and cluster examples only
```

Output in `outputs/09_tile_clustering/<model>/`: `clusters.jpg` (example tiles per cluster, look at this first), `clusters.csv`, `scores.csv`, `cluster_maps/<slide>.jpg`, `results/report.html` with the QuPath files.

## Results: 42 slides (2026-12-23)

20 clusters, mean of 6 random starts (range). Last rows: text prompts of approach 1 on patients that were not used to choose the words.

| | Tumour | Healthy epithelium | Alveolar | Necrosis | Stroma | Stroma not called tumour |
|---|---|---|---|---|---|---|
| KEEP clusters | 82% (77–86) | 81% (79–82) | 99% (98–99) | 55% (54–55) | 54% (44–64) | 81% (76–84) |
| CONCH clusters | 80% (76–84) | 66% (64–70) | 91% (90–92) | 59% (51–65) | 62% (52–67) | 85% (83–87) |
| CONCH words in use | 92% | 91% | 98% | 73% | 14% | 70% |

- **The model does separate the tissue types by itself.** Bronchial epithelium, alveolar tissue, stroma, necrosis and cartilage each get their own clusters, across many patients.
- **Not better than words for tumour vs healthy epithelium** (about 10 points worse), so it does not replace anything.
- **Better for stroma:** the words fail on stroma, not the embeddings. A small classifier on the same embeddings (#10) should therefore improve it.
- **Glass and scan type matter:** about 16% of the tiles are in clusters of mostly glass and tissue edges, and pale scans partly form their own clusters.
- **Not annotated yet but clearly separate:** cartilage.
- **More clusters do not help:** with 50 or 100, many clusters contain too few annotated tiles to get a name.
