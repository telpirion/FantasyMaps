# Multiscale grid pilot

Can a second round of fine-tuning on shifted, variable-scale crops improve the
square spacing estimated from RT-DETR cell centers? This experiment starts with
[model-v1.0.0](https://github.com/telpirion/FantasyMaps/releases/tag/model-v1.0.0)
and keeps the decoder fixed. It runs independently of the trainer CLI and HTTP server.

## Results

On the 20 held maps, the released checkpoint scored **17/20** and the
fine-tuned checkpoint scored **19/20**. Both models used the same center
decoder. [results.csv](results.csv) gives the reference pitches (dx, dy),
predicted pitches and hit flags, keyed by the image blob.

| Map | Reference (px) | Released (px) | Fine-tuned (px) |
| --- | ---: | ---: | ---: |
| Wild Rapids | 140 | 70.38 | 139.56 |
| Desert Dinosaur Market | 70 | 65.57 | 69.97 |
| Gridlock Vault, part 3 | 150 | 161.34 | 161.68 |

Those were the only misses for the release. The small sample and potential
overlap with earlier training limit the conclusions we can draw.

### Additional checks

On a separate collection of 85 gridded maps, the same run improved from
49/85 to 56/85 (9 corrections, 2 regressions). A contrast-based baseline
scored 59/85 with 15 abstentions. Both RT-DETR checkpoints proposed a
spacing for all 17 gridless controls. An application still needs a way to
reject false grids.

These are aggregate observations from a development set used in earlier
[grid experiments](https://github.com/csells/uvtt/tree/52cc896631083be323548b643d01a4e960e9955e/benchmark/train).
The references came from filenames, accompanying metadata and post titles.
The maps are outside this repository and are omitted here. Only the 20-map
comparison above is reproducible from this checkout and the release.

## Data

[maps.csv](maps.csv) labels 107 distinct image blobs from this repository.
42 are in the current images directory and 65 are in earlier commits. The
training split contains 87 maps. The other 20 are excluded from fine-tuning.
The original checkpoint may already have seen some of these images. Similar
scenes or artists may occur across splits.

Columns and rows come from the published dimensions, ordered to agree with
the raster aspect ratio. For example, the portrait image named
`ancient_forest_edge_darkest_maps.80x25.jpg` has 25 columns and 80 rows.
These are weak labels. We assume a regular grid covering the whole raster,
starting at its edge. Borders, partial cells and mislabeled sizes can break
that assumption. A filename is for reference only. The first column identifies
the exact image bytes, even when the original path has changed.

## Reproduce from the repository root

Use a full Git clone with history. A shallow checkout needs `git fetch --unshallow`.
Use a fresh environment and an empty work directory. The release download is
the only step after installation that needs network access in a full clone.

```sh
python -m pip install torch torchvision transformers scipy numpy pillow safetensors timm
work=offline_trainer/work/grid-pilot
pilot=offline_trainer/grid_pilot
mkdir -p "$work"
gh release download model-v1.0.0 --repo telpirion/FantasyMaps \
  --pattern 'fantasy-maps-rtdetr-v1.tar.gz*' --dir "$work"
(cd "$work" && shasum -a 256 -c fantasy-maps-rtdetr-v1.tar.gz.sha256)
tar -xzf "$work/fantasy-maps-rtdetr-v1.tar.gz" -C "$work" model
python "$pilot/crops.py" "$work/maps"
python "$pilot/finetune.py" "$work/maps" "$work/model" "$work/tuned"
python "$pilot/compare.py" "$work/maps" "$work/model" "$work/tuned" "$work/results.csv"
python -m unittest discover -s "$pilot"
```

The measured run used Linux x86-64, Python 3.13.5, PyTorch 2.16.0+cpu,
torchvision 0.29.2+cpu, Transformers 5.27.1, NumPy 2.5.5, Pillow 13.0.0
and SciPy 1.18.1. The starting model.safetensors SHA-256 was
`ecbe5167c3a75ebf8b249eede9293e28d0cfe967c4b896fb5f2eb63c39288c98`.
Checkpoints and extracted images stay under the ignored work directory.
The tuned output contains model weights and config. The comparison feeds RGB
tensors directly and needs no processor. A fixed seed controls crops and
initialization, but results may vary with libraries and hardware.

## Method

- Seed 731. Sample a parent uniformly, then choose a square covering roughly
  4.5 to 15 cells per side, capped at the shorter image dimension. Shift its
  origin, flip axes independently, vary contrast and occasionally recompress
  as JPEG. Resize to 256 × 256. Supervise complete cells with normalized
  center, width and height targets. No gridless negatives enter training.
- Freeze the backbone and its batch statistics. Run AdamW for 300 steps
  with four crops per step, weight decay 0.0001, gradient norm limit 0.1
  and a cosine learning rate from 0.00005 to 0.000005.
- For evaluation, halve oversized rasters until they fit 40 megapixels
  and 12,000 pixels per side. Take two windows at each available scale
  (480, 896, 1536 pixels, capped at the shorter side). Search for periodic
  alignment of confident cell centers across both windows and axes.
  This decoder differs from the default prediction API.
- Only the scoring code reads the reference grid dimensions. A hit requires
  a predicted spacing within one pixel of both width / columns and height / rows
  on the evaluated raster. Missing predictions count as misses. This metric
  does not measure origin, drift across a map or whether a grid exists.
