# Neural Prediction of RF Coverage Maps for Drone Missions (AIRWISE)

Neural networks that predict ray-traced 2.4 GHz coverage maps (path gain in dB) for a drone flying over a city. The inputs are the city's height map and the ground station position. A prediction takes milliseconds, against about 0.3 s for one ray-traced map.

- **Dataset:** [`TYessine/airwise-rf-coverage-maps`](https://huggingface.co/datasets/TYessine/airwise-rf-coverage-maps) on Hugging Face.
  - 1,620 scenes, 19,440 maps, drone at 15 / 30 / 45 / 60 m.
  - Includes an out-of-distribution (OOD) test set with other city types.
- **Models compared:** U-Net, PMNet and RMTransformer, with the same inputs, loss and training.

## Repository layout

```
dataset-generation/      scenes, ray tracing, merging of the 3 batches, visibility maps  (see its README)
training/                the final model comparison (one notebook per study)
    kara/                package to run the larger models on the Kara cluster          (see its README)
experiments/
    unet_mahdi/          U-Net experiments of Mahdi Ben Mefteh (Colab notebooks: inputs and losses)
    pmnet_sami/          PMNet experiments of Sami (clone of the PMNet repository + his training scripts and runs)
requirements.txt         packages for dataset generation
```

## Training notebooks (`training/`)

| Notebook | What it studies |
|---|---|
| `rmtransformer.ipynb` | First RMTransformer training. |
| `rmtransformer_bs16_e20.ipynb` | RMTransformer, batch 16, 20 epochs. |
| `rmtransformer_loss_and_size_study.ipynb` | Training losses, treatment of no-signal cells, model sizes. |
| `architecture_comparison.ipynb` | U-Net vs PMNet vs RMTransformer, small / medium / large, 3 seeds. |
| `architecture_comparison_8M.ipynb` | The three architectures at about 8 M parameters. |
| `architecture_comparison_60ep.ipynb` | The same models trained for 60 epochs. |

The notebooks download the dataset from Hugging Face. The extra input maps go to `dataset/`, and trained runs to `training/runs/`; neither is in git.

## Results so far (large models, about 8 M parameters, seed 0, 30 epochs)

MAE in dB, over the cells where the drone can fly:

| Model | Parameters | Test MAE | OOD MAE |
|---|---|---|---|
| RMTransformer | 8.24 M | 2.725 | 2.936 |
| PMNet | 7.70 M | 2.778 | 2.974 |
| U-Net | 7.71 M | 2.780 | 3.025 |

The xlarge and xxlarge models (about 10 M and 15 M parameters) and a 60-epoch RMTransformer are trained on Kara: see `training/kara/`.
