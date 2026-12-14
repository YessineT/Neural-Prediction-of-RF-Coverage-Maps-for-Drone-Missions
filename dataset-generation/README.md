# Dataset generation

These scripts build the AIRWISE coverage map dataset published on Hugging Face:
[`TYessine/airwise-rf-coverage-maps`](https://huggingface.co/datasets/TYessine/airwise-rf-coverage-maps).

- **Size:** 1,620 scenes, 19,440 maps (3 ground stations × 4 drone altitudes per scene).
- **Scenes:** 128 × 128 m, 1 m cells.
- **Ray tracing:** Sionna RT at 2.4 GHz, drone at 15 / 30 / 45 / 60 m.
- **Paths traced:** line of sight, specular and diffuse reflections, diffraction, max depth 8, 1e8 rays per map.

## How the dataset was made

The scenes were made in **3 batches**, one per team member. Each batch used the same generator and the **same seed (2026)**, but **different town numbers**. Every town gets its own random seed `(2026, family, town number)`, so no two scenes are the same.

| Batch | In-distribution towns (blocks, grid, downtown) | OOD towns (canyon, courtyard, hilly) | Scenes |
|---|---|---|---|
| Yessine | 0–149 | 0–29 | 540 |
| Mahdi | 150–299 | 30–59 | 540 |
| Sami | 300–449 | 60–89 | 540 |

Inside each batch, the in-distribution towns are split 80 / 10 / 10 into train / val / test. All OOD towns go to the `ood` split. Running the generator once over 450 towns would split the scenes differently, so the 3 batches must be made separately to get the same dataset.

## Commands

Run from this folder:

```bash
# 1. Scenes (3 batches)
python generate_city_scenes.py                                                       # Yessine: towns 0-149 / 0-29  -> scenes_city/
python make_more_towns.py                                                            # Mahdi: towns 150-299 / 30-59 -> scenes_city_mahdi/
python make_more_towns.py --out scenes_city_sami --id-start 300 --ood-start 60       # Sami: towns 300-449 / 60-89  -> scenes_city_sami/

# 2. Checks: scenes and the stations that make_dataset.py will use, then no overlap between batches
python check_city_scenes.py --scenes scenes_city       --full --stations dataset --dataset dataset
python check_city_scenes.py --scenes scenes_city_mahdi --full --stations dataset --dataset dataset_mahdi
python check_city_scenes.py --scenes scenes_city_sami  --full --stations dataset --dataset dataset_sami
python check_all_overlap.py --mine scenes_city_sami

# 3. Ray tracing (about 0.3 s per map on an RTX 4070 Laptop)
python make_dataset.py --scenes scenes_city       --out dataset
python make_dataset.py --scenes scenes_city_mahdi --out dataset_mahdi
python make_dataset.py --scenes scenes_city_sami  --out dataset_sami

# 4. Merge into the published dataset (same order as on Hugging Face)
python merge_datasets.py --datasets dataset dataset_mahdi dataset_sami --out dataset_all
```

## Files

| File | What it does |
|---|---|
| `common.py` | Shared settings (ray tracing defaults) and helpers. |
| `generate_city_scenes.py` | Builds the city scenes: Sionna scene, height map, ground stations. |
| `make_more_towns.py` | Same generator, for another range of town numbers (Mahdi's and Sami's batches). |
| `check_city_scenes.py` | Checks the scenes: geometry, Sionna loading, ray traced physics. |
| `check_overlap.py`, `check_all_overlap.py` | Checks that no scene appears in two batches. |
| `make_dataset.py` | Ray traces the coverage maps and writes `train/val/test/ood.npz`. |
| `merge_datasets.py` | Merges the batches into one dataset and checks they use the same settings. |
| `scene_images.py` | Example figures of scenes and maps. |
| `explore_scenes.ipynb` | Looks at the scenes. |
| `make_visibility_maps.py`, `view_visibility_maps.ipynb` | Visibility maps: where a station is received above a threshold. |
| `geometry_maps.py`, `make_geometry_maps.py` | Geometry input maps (`dataset/geometry/`), used by `training/rmtransformer_loss_and_size_study.ipynb`. |
| `bounce_maps.py`, `make_bounce_maps.py` | Multi-bounce reflection maps (`dataset/bounce/`), used by the same notebook. |

The final models use another set of reflection and diffraction maps, the method of M. Ben Mefteh. They're computed inside the training code (`training/kara/airwise_pipeline.py`, section 4).
