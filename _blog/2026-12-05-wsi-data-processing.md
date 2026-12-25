---
layout: post
title: "A comprehensive guide to WSI data processing"
date: 2026-12-05
category: how-to
tags: [pathology, medical-imaging, preprocessing]
related_posts: false
description: "A reusable recipe for turning whole-slide images into tile embeddings: slide table, tissue mask, tiles, features and checks, with code and common traps."
og_image: /assets/img/blog/preview-wsi-guide.jpg
last_modified_at: 2026-12-25
_styles: |
  /* an enlarged figure covers the menu bar; on a phone, dense figures keep a readable size and slide sideways */
  .medium-zoom-overlay, .medium-zoom-image--opened { z-index: 1040; }
  @media (max-width: 768px) {
    .fig-scroll { overflow-x: auto; }
    .fig-scroll > * { min-width: 50rem; }
  }
redirect_from: /journal/2026-12-05-wsi-data-processing/ # its address before the journal became the blog
---

A practical, reusable recipe for turning a pathology dataset into tile embeddings that any downstream model can train on: download the slides, find the tissue, cut tiles at a fixed resolution, encode them with a foundation model, and store the result so the work never has to be repeated. The steps are the same for every dataset; what changes is where the data comes from and what form it arrives in. This note covers the general pipeline first, then the three kinds of source you will meet most: a **data portal** (TCGA through the GDC), a **competition** (Kaggle: PANDA, UBC-OCEAN) and an **open bucket** (CAMELYON on AWS).

For why the field works this way (tiles, frozen encoders, attention MIL), see [Where computational pathology stands](/blog/2026-12-06-computational-pathology-state/).

<details markdown="1">
<summary>Contents</summary>

<!-- prettier-ignore -->
- TOC
{:toc}

</details>

## TL;DR

- **Think in microns per pixel, not "magnification".** Fix a target (usually 0.5 µm/px, "20×") and compute tile sizes from each slide's own resolution. Never assume level 0 is 40×.
- **Coordinates are level-0 pixels.** Store them that way, with the tile size at level 0, in the same file as the features.
- **Store features, not tiles.** One `.h5` per slide with `features (N, D)` and `coords (N, 2)`. A dataset's tiles cost hundreds of gigabytes or more; one slide's features cost roughly 10 to 80 MB at half precision.
- **The source decides the first steps.** Portals give pyramidal files and labels you must assemble; competitions give a `train.csv` but sometimes non-pyramidal images, masks with their own encoding, or mixed resolutions.
- **Write every file atomically, make every step resumable, and check the output on the slide.** Most preprocessing bugs are silent.

## The pipeline at a glance

<figure class="nb-fig">
<div class="fig-scroll"><img src="/assets/img/blog/cpath-prep-pipeline.jpg" alt="Six panels on a real slide: the slide pyramid with its levels, a tissue mask from a threshold, the tile grid on the tissue, example tiles, the features file with a feature matrix and a coordinates table, and the first three principal components of the features painted back on the slide" width="3000" height="2085" loading="lazy" data-zoomable></div>
<figcaption>The six steps on one real slide; read the top row left to right, then the bottom row right to left. (a) A slide file stores the image at several resolutions. (b) Tissue is found on a low-resolution level. (c) A grid of tiles is laid over the tissue, in level-0 pixels. (d) Tiles are read at the target resolution. (e) A frozen encoder turns each tile into a vector; features and coordinates go into one file. (f) A check: the features, painted back on the slide, should follow the tissue structure. Slide: CAMELYON16 <code>tumor_009</code> (Radboud UMC, CC0); features from Phikon.</figcaption>
</figure>

```
download ──▶ slide table ──▶ tissue mask ──▶ tile coords ──▶ tiles ──▶ tile features ──▶ (slide features)
              one CSV        low-res level    level-0 px     streamed    .h5 per slide      optional
```

Steps 2 to 6 are identical for every dataset once the slides are readable. Step 1, and the small decisions inside steps 2 and 3, depend on the source.

## Background you need

### Slide files are pyramids

A whole-slide image is too large to open as one picture: a 40× scan is often 100,000 × 200,000 pixels. Scanners therefore save a **pyramid**: the full-resolution image (level 0) plus smaller copies, typically each 2× or 4× smaller. A reader such as [OpenSlide](https://openslide.org/) returns any rectangle at any level without decoding the rest of the file. Common formats: `.svs` (Aperio), `.tiff`/`.tif` (generic or Philips), `.ndpi` (Hamamatsu), `.mrxs` (3DHistech). All of them are tiled and compressed internally, usually with JPEG.

Two rules hold everywhere:

- **Coordinates are in level-0 pixels**, whatever level you read. OpenSlide's `read_region((x, y), level, size)` takes `x, y` at level 0 and `size` at the chosen level.
- **Downsamples are not always powers of two.** A level may be 4.00016 times smaller, not 4. Use the file's own `level_downsamples`.

Some datasets ship **flat images** instead (PNG or JPEG, one level). They have no pyramid, OpenSlide cannot read them, and they must be decoded whole or converted first (see the UBC-OCEAN example).

### Resolution: microns per pixel

"20×" and "40×" refer to the microscope objective and are only a convention. What a model actually sees is the physical size of a pixel:

<figure class="nb-fig">
<div class="fig-scroll"><img src="/assets/img/blog/cpath-prep-mpp.jpg" alt="The same tissue region as a 512 by 512 tile at 0.24, 0.49, 0.97 and 1.94 microns per pixel; coloured boxes show the area each finer tile covers" width="3000" height="1035" loading="lazy" data-zoomable></div>
<figcaption>The same 512 × 512 tile read at four pyramid levels of one slide. At 0.24 µm/px (≈ 40×) individual nuclei fill the tile; at 1.94 µm/px (≈ 5×) the tile shows tissue architecture. Encoders are trained at one resolution, almost always ≈ 0.5 µm/px (b), and work worse at others. Slide: CAMELYON16 <code>tumor_009</code> (CC0).</figcaption>
</figure>

| conventional name | µm per pixel | 512 px covers | used for |
|---|---|---|---|
| 40× | ≈ 0.25 | ≈ 128 µm | nuclear detail, mitoses |
| 20× | ≈ 0.5 | ≈ 256 µm | **the default of nearly every foundation model** |
| 10× | ≈ 1.0 | ≈ 512 µm | glands, architecture, faster |
| 5× | ≈ 2.0 | ≈ 1 mm | tissue layout, thumbnails |

The resolution of a slide is in its metadata (`openslide.mpp-x`; Aperio files also have `aperio.AppMag`). When it is missing, take it from the dataset's description, and write it into your slide table so nobody has to look it up again. The tile size to read at level 0 is then

```
tile_size_level0 = tile_size × target_mpp / slide_mpp      e.g. 256 × 0.5 / 0.25 = 512
```

## Where the data comes from

The download step is where datasets differ most. Most fall into one of three types:

| | **Data portal** (e.g. TCGA, CPTAC) | **Competition** (e.g. Kaggle PANDA, UBC-OCEAN) | **Open bucket** (e.g. CAMELYON16/17 on AWS) |
|---|---|---|---|
| access | browse, filter, export a manifest, download with the portal's tool | accept the rules on the website, download with the Kaggle API | plain HTTP or `aws s3 cp --no-sign-request` |
| file layout | one folder per file ID; names carry patient and sample codes | `train_images/`, `train.csv`, sometimes masks and thumbnails | `images/`, `annotations/`, a reference CSV |
| image format | pyramidal (`.svs`) | pyramidal `.tiff` **or flat `.png`** | pyramidal `.tif` |
| resolution metadata | usually in the file | often missing: read the competition description | usually in the file |
| labels | **you assemble them**: clinical and biospecimen tables, or published subtype tables, joined on patient IDs | one label per image in `train.csv` | a reference CSV; region annotations as XML |
| typical traps | several slides per patient, frozen and FFPE sections mixed, labels at patient level | mask encodings that differ by centre, mixed resolutions, non-pyramidal images, test labels hidden | annotation coordinates at level 0 |

### Portal example: TCGA through the GDC

The TCGA slides are open access on the [GDC Data Portal](https://portal.gdc.cancer.gov/).

1. **Select files.** In the repository view, filter by project (for example `TCGA-LGG`), *Data Type: Slide Image*, and *Experimental Strategy: Diagnostic Slide*. Add them to the cart and download the **manifest** (a TSV with file ID, file name, md5 and size).
2. **Download** with the [GDC Data Transfer Tool](https://gdc.cancer.gov/access-data/gdc-data-transfer-tool):
   ```bash
   gdc-client download -m gdc_manifest.txt -d raw/TCGA-LGG/  # resumable; re-run to fill gaps
   ```
   Each slide lands in its own folder named by the file UUID: `raw/TCGA-LGG/<uuid>/<slide>.svs`. Keep the manifest: it is the map from file name to UUID, and its md5 column lets you verify the files.
3. **Read the slide name.** `TCGA-CS-4938-01Z-00-DX1.<uuid>.svs` encodes the patient (`TCGA-CS-4938`, the first 12 characters), the sample type (`01` = primary tumour, `11` = solid tissue normal) and the slide type (**`DX`** = formalin-fixed diagnostic slide; **`TS`/`BS`** = top/bottom frozen section). Frozen and FFPE sections look very different. Decide which you want before downloading; for most tasks it is `DX` only.
4. **Build the labels yourself.** TCGA has no `train.csv`. Labels come from the clinical and biospecimen tables on the portal, or from published molecular subtype tables. Join them on the **patient ID**, not the slide ID: a patient can have several slides, and all of them must go into the same split.

### Competition example: Kaggle

Kaggle datasets need an account, an API token (`~/.kaggle/kaggle.json`) and acceptance of the competition rules on the website before the API allows the download:

```bash
kaggle competitions download -c prostate-cancer-grade-assessment   # PANDA
kaggle competitions download -c UBC-OCEAN                          # UBC-OCEAN
kaggle competitions download -c UBC-OCEAN -f train.csv             # one file only
```

Both are hundreds of gigabytes; check the disk first, and read the competition's data and rules pages, which are also where the resolution and the label definitions are documented.

**PANDA** (prostate biopsies, ISUP grade 0–5, from two centres).

- `train_images/<image_id>.tiff`: pyramidal, three levels with downsamples 1, 4 and 16. **Level 0 is about 0.5 µm/px (20×)**, not 40×; the files carry no objective tag, so it is easy to get wrong. A 512-px tile at level 0 is already the usual 20× tile; reading 1,024 px and halving it gives about 1 µm/px (10×).
- `train_label_masks/<image_id>_mask.tiff`: per-pixel labels, useful as a ready-made tissue mask. The labels are stored in the **red channel**, and their meaning **depends on the centre** (`data_provider` in `train.csv`): Radboud uses 0 background, 1 stroma, 2 benign epithelium, 3–5 Gleason patterns 3–5; Karolinska uses 0 background, 1 benign tissue, 2 cancer. A few slides have no mask, so keep a threshold-based fallback.
- Trap: converting a mask to greyscale (`Image.convert("L")`) scales the red channel by 0.299, so labels 0 to 5 become 0, 0, 1, 1, 1, 1. Label 1 (stroma or benign tissue) silently disappears, and labels 2 to 5 merge into one. Read the red channel directly.

**UBC-OCEAN** (ovarian carcinoma subtypes CC, EC, HGSC, LGSC, MC).

- `train_images/<image_id>.png`: **flat PNGs**, not pyramids. OpenSlide cannot open them, and PIL refuses images this large unless you set `Image.MAX_IMAGE_PIXELS = None`. Decoding a whole image needs several GB of memory.
- **Two resolutions in one folder.** Whole-slide images are at 20×; tissue microarray cores (`is_tma` in `train.csv`, about 4,000 × 4,000 px) are at 40×. Downscale the TMAs by 2 before tiling, or the encoder sees them at a different scale from everything else.
- Everything outside the tissue is already black. A tissue rule based on brightness and saturation handles this; a rule based only on "not white" does not.
- The easiest way to bring flat images into the standard pipeline is to convert them once to pyramidal TIFF with [libvips](https://www.libvips.org/), and write the resolution into the file (the `xres`/`yres` values are pixels per millimetre, so 1000 / µm-per-pixel):
  ```bash
  vips tiffsave in.png out.tif --tile --pyramid --bigtiff \
       --compression jpeg --Q 90 --tile-width 256 --tile-height 256 \
       --xres 2000 --yres 2000     # 0.5 µm/px
  ```

### Open-bucket example: CAMELYON

CAMELYON16 and 17 (lymph-node metastases) are public on AWS. No account is needed:

```bash
aws s3 ls --no-sign-request s3://camelyon-dataset/CAMELYON16/
aws s3 cp --no-sign-request s3://camelyon-dataset/CAMELYON16/images/tumor_009.tif raw/CAMELYON16/
```

Region annotations come as XML polygons in level-0 coordinates, and the test labels are in `evaluation/reference.csv`. The figures in this note use one of these slides.

## Step 1: one slide table

Before any processing, build a single CSV with one row per slide. Every later step reads it, and it is the one place to record what you learned about the data:

```
slide_id, case_id, label, path, mpp, width, height, n_levels, source, notes
```

Fill `mpp`, `width` and `height` by opening each file once:

```python
import openslide

s = openslide.OpenSlide(path)
mpp = float(s.properties.get(openslide.PROPERTY_NAME_MPP_X, "nan"))   # NaN: take it from the dataset description
width, height = s.dimensions
levels = list(zip(s.level_dimensions, s.level_downsamples))
```

A file that fails to open here is a corrupt or truncated download; re-download it now rather than discover it halfway through feature extraction. **Make the train / validation / test split here, by `case_id`**, and save it next to the table.

## Step 2: tissue mask

Most of a slide is empty glass. Find the tissue on a low-resolution level (a thumbnail of a few thousand pixels is enough):

- **Saturation threshold.** Stained tissue is coloured; glass is white or grey. Threshold the saturation channel (Otsu or a fixed value), then clean the mask with a median blur and a morphological closing, and drop tiny components. This is what [CLAM](https://github.com/mahmoodlab/CLAM) does and it works for most H&E slides.
- **Brightness and saturation together** (`brightness < 220 and saturation > 0.08`, on 0–255 brightness) also rejects black backgrounds and dark scanner borders.
- **Masks shipped with the data** (PANDA): use them, with a threshold fallback for slides that have none.
- **Learned tissue segmenters and QC tools** ([HistoQC](https://github.com/choosehappy/HistoQC), [GrandQC](https://github.com/cpath-ukk/grandqc), the segmenter in [TRIDENT](https://github.com/mahmoodlab/TRIDENT)) also remove pen marks, folds, bubbles and blur. Simple thresholds keep pen ink and dark debris, because ink is saturated too.

## Step 3: tile coordinates

Lay a grid over the slide in level-0 pixels, with the cell size computed from the slide's resolution, and keep the cells that are mostly tissue:

```python
import numpy as np, openslide
from skimage.filters import threshold_otsu

def tissue_coords(path, target_mpp=0.5, tile=256, min_tissue=0.5, thumb_ds=32, mpp=None):
    s = openslide.OpenSlide(path)
    mpp0 = float(mpp or s.properties[openslide.PROPERTY_NAME_MPP_X])   # pass mpp if missing
    step0 = int(round(tile * target_mpp / mpp0))                  # tile size at level 0
    W, H = s.dimensions
    th = np.asarray(s.get_thumbnail((W // thumb_ds, H // thumb_ds)).convert("RGB"), float) / 255
    sat = (th.max(2) - th.min(2)) / (th.max(2) + 1e-6)
    mask = sat > threshold_otsu(sat)
    fy, fx = mask.shape[0] / H, mask.shape[1] / W
    coords = [(x, y)
              for y in range(0, H - step0 + 1, step0)
              for x in range(0, W - step0 + 1, step0)
              if mask[int(y * fy):int((y + step0) * fy) + 1, int(x * fx):int((x + step0) * fx) + 1].mean() >= min_tissue]
    return np.array(coords, np.int32).reshape(-1, 2), step0
```

A file without a resolution tag raises an error here instead of guessing. Pass the `mpp` from the slide table for those.

Choices to make once and write down: the target resolution, the tile size the encoder expects, overlap (usually none), and the keep rule (tile centre inside the mask, or at least *p* % tissue). Avoid padding tiles past the slide edge: the missing part is read as black or white and becomes a strange tile.

## Step 4: read tiles

Read each tile from the **finest level that is still at least as sharp as the target**, then resize to the encoder's size. Reading from level 0 and shrinking a lot is slow; reading from a coarser level and enlarging loses detail.

```python
from PIL import Image

def read_tile(s, x, y, step0, tile):
    level = s.get_best_level_for_downsample(step0 / tile)        # level with downsample <= what we need
    size = int(round(step0 / s.level_downsamples[level]))
    im = s.read_region((x, y), level, (size, size)).convert("RGB")   # x, y in level-0 px
    return im if size == tile else im.resize((tile, tile), Image.BICUBIC)
```

**Do not save the tiles** unless you need them for something other than encoding. A few hundred slides at 20× are hundreds of gigabytes to terabytes of tiles (more with 512-px tiles or PNG storage), while their features are roughly 5 to 25 GB. Read and encode in one pass, with a thread pool doing the reading (OpenSlide and PIL release the GIL) while the GPU encodes the previous batch.

## Step 5: tile features

Use the encoder exactly as its model card says: input size, resolution, normalisation, and **which output** is the feature.

| encoder | input | feature | dim | notes |
|---|---|---|---|---|
| [UNI](https://huggingface.co/MahmoodLab/UNI) / UNI2-h | 224 px, 20× | CLS token | 1024 / 1536 | gated on Hugging Face |
| [CONCH](https://huggingface.co/MahmoodLab/CONCH) | 448 px (its transform resizes) | image embedding | 512 | the projected, normalised embedding is the one aligned with text; the trunk output is a different space |
| [Virchow](https://huggingface.co/paige-ai/Virchow) / Virchow2 | 224 px, 20× | CLS **concatenated with the mean of patch tokens** | 2560 | the model card's recommended feature; PRISM expects it |
| [Prov-GigaPath](https://huggingface.co/prov-gigapath/prov-gigapath) | 224 px, 20× | CLS token | 1536 | its slide encoder needs these features plus coordinates |
| [H-optimus-0](https://huggingface.co/bioptimus/H-optimus-0) | 224 px, 20× | CLS token | 1536 | uses its own normalisation constants |
| [Phikon](https://huggingface.co/owkin/phikon) / Phikon-v2 | 224 px, 20× | CLS token | 768 / 1024 | open weights, non-commercial licence |

Write one file per slide, through a temporary file so a crash never leaves a half-written file that looks complete:

```python
import h5py, os

def write_features(out_path, features, coords, **attrs):
    tmp = out_path + ".tmp"
    with h5py.File(tmp, "w") as f:
        f.create_dataset("features", data=features)          # (N, D) float16 or float32
        f.create_dataset("coords", data=coords)              # (N, 2) int32, level-0 px, top-left
        f.attrs.update(attrs)    # encoder, encoder_version, target_mpp, tile, tile_size_level0, slide_mpp
    os.replace(tmp, out_path)                                # atomic: the file is complete or absent
```

Put together, one slide is one function call. This version uses Phikon because its weights are open:

```python
import torch
from concurrent.futures import ThreadPoolExecutor
from transformers import AutoImageProcessor, AutoModel

name = "owkin/phikon"                                  # open weights; swap in your encoder
device = "cuda" if torch.cuda.is_available() else "cpu"
processor = AutoImageProcessor.from_pretrained(name)   # its own resize and normalisation
model = AutoModel.from_pretrained(name).to(device).eval()

@torch.inference_mode()
def encode_slide(path, out_path, target_mpp=0.5, tile=224, batch=128, mpp=None):
    if os.path.exists(out_path):                       # already done: safe to re-run
        return
    coords, step0 = tissue_coords(path, target_mpp, tile, mpp=mpp)
    if len(coords) == 0:
        raise ValueError(f"no tissue found in {path}")
    s = openslide.OpenSlide(path)
    read = lambda c: read_tile(s, int(c[0]), int(c[1]), step0, tile)
    features = []
    with ThreadPoolExecutor(8) as pool:
        for i in range(0, len(coords), batch):
            tiles = list(pool.map(read, coords[i:i + batch]))
            inputs = processor(tiles, return_tensors="pt").to(device)
            cls = model(**inputs).last_hidden_state[:, 0]    # CLS token, as the model card says
            features.append(cls.half().cpu().numpy())
    write_features(out_path, np.concatenate(features), coords,
                   encoder=name, target_mpp=target_mpp, tile=tile, tile_size_level0=step0)
```

Loop over the slide table and pass each row's `mpp`. The function reads a batch and then encodes it, to stay short; for a large dataset, read the next batch while the GPU works on the current one.

Store the metadata in the file itself. Six months later, "which model, which output, which resolution" is the first question, and the answer should not depend on someone's memory.

## Step 6 (optional): slide features

Slide encoders turn the bag of tile features into one vector, and each expects a specific input:

- **[TITAN](https://huggingface.co/MahmoodLab/TITAN)**: CONCH v1.5 features of 512 × 512 tiles at 20×, the coordinates, and `patch_size_lv0`, the tile size **in level-0 pixels** (512 for a 20× slide, 1,024 for a 40× slide). It places tiles on a grid by dividing coordinates by this number, so a wrong value scrambles the layout without any error.
- **PRISM**: Virchow features (CLS + mean, 2560-d).
- **Prov-GigaPath slide encoder**: Prov-GigaPath tile features plus coordinates.

This is the main reason to store coordinates with every feature file, even when the first model you train ignores them.

## Organise it so it can be re-run

A layout that has worked across many datasets:

```
data/
  raw/<dataset>/...                         as downloaded; never modified
  processed/<dataset>/
    <dataset>.csv                           slide table (step 1)
    splits/                                 train / val / test by case
    coords/<target>/<slide_id>.h5           tile coordinates (step 3)
    features/<encoder>/<slide_id>.h5        features + coords + attrs (step 5)
    slide_features/<encoder>.npz            optional (step 6)
```

- **Resumable.** Skip slides whose output already exists, so a job that dies can simply be started again.
- **Sharded.** Give every script `--start` / `--end` indices into the slide table, so many GPUs or cluster jobs can split the work without coordination.
- **Configured, not edited.** Target resolution, tile size, keep rule and encoder are arguments or a config file, saved next to the outputs.
- **Separate environments if needed.** Tissue detection needs OpenSlide (and often OpenCV); encoders need PyTorch and model-specific packages. A small container for the first and a conda environment for the second is common.

## Check the output

Silent errors are the norm in this pipeline, so check before training anything:

1. **Tiles per slide.** Plot the distribution. Zero or a handful of tiles means a failed mask; far too many means the background was kept.
2. **Look at tiles.** A random grid of 50 tiles from a few slides catches pen marks, black padding, blur and the wrong resolution in a minute.
3. **Features on the slide.** Project each slide's features to three principal components and paint them as RGB at their coordinates (panel f above). Tissue types should form coherent regions. Noise or stripes mean the coordinates and features are out of order. The function below draws this picture.
4. **Feature statistics.** Norms and means should be similar across slides and centres. A projected, normalised embedding has norm 1 everywhere; a sudden change in norm usually means a different model output or preprocessing.
5. **Reproduce one slide.** Re-run the pipeline on one slide from scratch and compare coordinates and features with the stored ones. Matching exactly (cosine 1.0) is achievable and is the best guarantee that the code and the files agree.

```python
def paint_features(h5_path, png_path, scale=4):
    with h5py.File(h5_path) as f:
        x, coords = f["features"][:].astype("f4"), f["coords"][:]
        step0 = f.attrs["tile_size_level0"]
    x -= x.mean(0)
    pcs = x @ np.linalg.svd(x, full_matrices=False)[2][:3].T    # first three principal components
    lo, hi = np.percentile(pcs, [2, 98], axis=0)
    rgb = 0.85 * np.clip((pcs - lo) / (hi - lo), 0, 1)          # never white, so every tile shows
    col, row = (coords // step0).T
    canvas = np.ones((row.max() + 1, col.max() + 1, 3))         # white where there is no tile
    canvas[row, col] = rgb
    im = Image.fromarray((canvas * 255).astype("uint8"))
    im.resize((im.width * scale, im.height * scale), Image.NEAREST).save(png_path)
```

## Common traps

| trap | what happens | fix |
|---|---|---|
| assuming level 0 is 40× | tiles at the wrong scale, worse features | read the µm/px of every slide; fall back to the dataset description |
| mixed resolutions in one dataset | some slides encoded at a different scale | resize per slide from its own µm/px (UBC-OCEAN TMAs, TCGA 20× and 40× scans) |
| greyscale conversion of a label mask | label 1 becomes 0, labels 2 to 5 all become 1 | read the channel that holds the labels |
| mask meaning differs by centre | wrong tissue classes | map labels per `data_provider` |
| splitting by slide | the same patient in train and test | split by patient or case ID |
| frozen and FFPE sections mixed | two kinds of image under one label | filter by slide type (`DX` in TCGA) |
| padded border tiles | black or white strips become tiles | do not pad; drop incomplete tiles |
| pen marks and debris | saturated ink kept as tissue | QC tool or an ink filter |
| wrong encoder output | features in an unexpected space | follow the model card; record the output in the file |
| wrong `patch_size_lv0` | slide encoder sees a scrambled grid | compute it from the slide's resolution |
| huge flat images | PIL refuses them, or memory runs out | convert to pyramidal TIFF once |
| partial output files | a crashed job leaves files that look complete | write to a temporary file, then rename |

## Tools worth knowing

- **Reading slides:** [OpenSlide](https://openslide.org/) (most formats), [tiffslide](https://github.com/ap--/tiffslide) (pure Python, can read over HTTP), [libvips / pyvips](https://www.libvips.org/) (fast conversion and resizing), cuCIM (GPU reading).
- **End-to-end pipelines:** [CLAM](https://github.com/mahmoodlab/CLAM) (segmentation, tiling, features; the format most MIL code expects) and its successor [TRIDENT](https://github.com/mahmoodlab/TRIDENT), which supports many encoders and slide encoders out of the box. Reading one of them is the fastest way to see a complete, tested implementation of every step above.
- **Quality control:** [HistoQC](https://github.com/choosehappy/HistoQC), [GrandQC](https://github.com/cpath-ukk/grandqc).
- **Download clients:** [GDC Data Transfer Tool](https://gdc.cancer.gov/access-data/gdc-data-transfer-tool), the [Kaggle API](https://github.com/Kaggle/kaggle-api), the AWS CLI.

## Checklist

1. Download; verify checksums or at least that every file opens.
2. Build the slide table with µm/px, sizes and labels; split by case.
3. Choose target resolution, tile size and keep rule; write them in a config.
4. Tissue mask and coordinates (level-0 px), one file per slide.
5. Read and encode in one pass; write features, coordinates and metadata atomically.
6. Optional slide features, with the right `patch_size_lv0`.
7. Check: tile counts, a tile grid, features on the slide, feature statistics, one slide reproduced from scratch.
