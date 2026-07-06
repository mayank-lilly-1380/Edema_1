# Classical SfM + MVS — Pipeline Specification

The full stage-by-stage spec for the classical photogrammetry path to a metric
foot mesh. Each stage lists **every method option**, what it needs, and when to
prefer it. You select a method **inside the notebook cell** with a `METHOD = "..."`
constant (no widgets, fully reproducible).

```
video / photos
      │
  ┌───▼───┐  ┌────────┐  ┌─────────┐  ┌──────────┐  ┌────────┐  ┌──────────┐
  │1 frames│→│2 quality│→│3 segment│→│4 features │→│5 match │→│6 two-view│
  └────────┘  └────────┘  └─────────┘  └──────────┘  └────────┘  └────┬─────┘
                                                                       │ (diagnostic)
  ┌────────┐  ┌────────┐  ┌──────────────┐  ┌────────┐  ┌────────────┐ │
  │7 SfM   │→ │8 MVS   │→ │9 cloud clean │→ │10 mesh │→ │11 mesh clean│ │
  └───▲────┘  └────────┘  └──────────────┘  └────────┘  └─────┬───────┘ │
      └───────────────────────────────────────────────────────┘         │
                                                                         ▼
                                                          ┌────────────────────┐
                                                          │12 scale & measure  │
                                                          └────────────────────┘
```

## How "choose a method" works

Every stage module owns a small **registry** (`csfm/registry.py`). Each method is
registered with a name and an optional `requires=(...)` list of capabilities:

```python
FEATURES = Registry("features")

@FEATURES.register("sift")                       # always available
def _sift(image, max_features=4000, **kw): ...

@FEATURES.register("disk", requires=("torch", "lightglue"))   # gated
def _disk(image, **kw): ...
```

In the notebook you pick by name; the registry validates it (suggesting close
matches on a typo) and checks `requires` **before** running, turning a missing
optional dependency into a clear install hint instead of an obscure crash:

```python
METHOD = "sift"
print(s04_features.METHODS)          # ['akaze','aliked','brisk','disk','orb','sift','superpoint']
fs = s04_features.run(METHOD, image, max_features=4000)
```

Run a capability snapshot any time with `csfm.capabilities.report()`.

---

## Stage 1 — Frame extraction  · `csfm/stages/s01_frames.py`
Turn the input into candidate frames on disk.

| method | needs | when to use |
|---|---|---|
| `ffmpeg` | ffmpeg | robust fixed-rate decode of any codec/container |
| `opencv_every_n` | — | quick, dependency-free; keep every Nth frame |
| `blur_adaptive` | — | handheld video: keep the **sharpest** frame per window |
| `image_dir` | — | you captured stills, not video (copies/links them in) |

**Guidance:** aim for 100–300 frames with good overlap. `blur_adaptive` is the
best default for phone video; `ffmpeg` for awkward codecs.

## Stage 2 — Frame quality filtering · `csfm/stages/s02_quality.py`
Score sharpness and flag a sharp / well-exposed / non-duplicate `keep` subset.

| sharpness method | notes |
|---|---|
| `laplacian` | variance of Laplacian; classic, fast |
| `tenengrad` | mean squared Sobel gradient; more noise-robust |
| `fft` | high-frequency energy ratio; resolution-independent |
| `combined` | average of the three |

`select(...)` thresholds sharpness (absolute or an adaptive percentile),
brightness range, and frame-to-frame difference (drops near-duplicates).

## Stage 3 — Segmentation / masking · `csfm/stages/s03_segment.py`
Isolate the foot so background/floor don't dominate. Masks → COLMAP
`--ImageReader.mask_path`, or null out background pixels with `apply_mask`.

| method | needs | when to use |
|---|---|---|
| `none` | — | scene already clean / featureless background |
| `threshold` | — | light, near-uniform tabletop background (fast baseline) |
| `grabcut` | — | object centred; better edges, still no ML weights |
| `rembg` | rembg | busy background, general-purpose U²-Net |
| `sam` | torch, segment_anything (+ checkpoint) | best quality, prompt with point/box |

## Stage 4 — Feature detection & description · `csfm/stages/s04_features.py`
All methods return a common `FeatureSet` (keypoints, descriptors, scores).

| method | family | distance | needs |
|---|---|---|---|
| `sift` | classical | L2 | — |
| `orb` | classical | Hamming | — |
| `akaze` | classical | Hamming | — |
| `brisk` | classical | Hamming | — |
| `superpoint` | deep | L2 | torch, lightglue |
| `disk` | deep | L2 | torch, lightglue |
| `aliked` | deep | L2 | torch, lightglue |

> COLMAP/GLOMAP (Stage 7) extract their **own** SIFT internally — this stage feeds
> the diagnostic / custom-matcher path (Stages 5–6). To make COLMAP use deep
> features, import them into its database with `s07_sfm.import_features` (advanced).

## Stage 5 — Feature matching · `csfm/stages/s05_match.py`
Two orthogonal choices.

**Matcher**

| method | needs | notes |
|---|---|---|
| `bf_ratio` | — | brute-force kNN + Lowe ratio (exact default) |
| `flann` | — | approximate kNN; faster on large SIFT sets |
| `mnn` | — | mutual nearest neighbour (strict, cleaner) |
| `lightglue` | torch, lightglue | learned matcher over deep features (best under hard change) |

**Pair strategy** — which image pairs to attempt

| strategy | notes |
|---|---|
| `exhaustive` | all pairs, O(N²); best for < ~150 images |
| `sequential` | each frame vs. its temporal neighbours (video; `window`, `loop`) |
| `retrieval` | top-k similar pairs by a global descriptor; scales to many images |

## Stage 6 — Two-view geometry · `csfm/stages/s06_twoview.py`
Robust verification & diagnostics (COLMAP redoes this internally during SfM).

| method | needs | recovers |
|---|---|---|
| `fundamental` | ≥8 matches | F matrix + inliers (uncalibrated) |
| `essential` | K (intrinsics), ≥5 matches | E + relative R,t (calibrated) |
| `homography` | ≥4 matches | H + inliers (planar/pure-rotation warning) |

A high homography inlier ratio means a near-planar / pure-rotation pair — weak
for triangulation.

## Stage 7 — Sparse reconstruction (SfM) · `csfm/stages/s07_sfm.py`
Camera intrinsics + poses + sparse points → COLMAP-format model.

| method | needs | notes |
|---|---|---|
| `colmap_cli` | colmap | incremental mapper via the binary (battle-tested default) |
| `pycolmap` | pycolmap | same incremental SfM through the Python API |
| `glomap` | colmap + glomap | **global** SfM: faster on large unordered sets, less drift |

COLMAP-side matcher via `match_method`: `exhaustive | sequential | spatial |
vocab_tree`. Camera model via `camera_model` (`SIMPLE_RADIAL`, `OPENCV`, …).

## Stage 8 — Dense reconstruction (MVS) · `csfm/stages/s08_mvs.py`
Posed images + sparse model → dense fused point cloud `.ply`.

| method | needs | notes |
|---|---|---|
| `colmap` | colmap (GPU preferred) | patch-match stereo + fusion; `geom_consistency` on |
| `openmvs` | colmap + openmvs | often denser/cleaner, CPU-capable; flows into OpenMVS meshing |

> **Mesh the dense cloud, never the sparse one** — the sparse cloud is ~30× thinner.

## Stage 9 — Point-cloud cleanup · `csfm/stages/s09_cloud_clean.py`
**Composable** ops, applied in the order you list. `clean(pcd, ops, params)`.

| op | purpose |
|---|---|
| `voxel_downsample` | even density / speed |
| `statistical_outlier` | drop points far from k-NN mean |
| `radius_outlier` | drop points with too few neighbours in a radius |
| `remove_dominant_plane` | RANSAC-remove the floor/table (can dominate the cloud) |
| `keep_largest_cluster` | DBSCAN; keep the foot blob |
| `estimate_normals` | oriented normals (needed before Poisson/BPA) |
| `crop_bbox` | keep an axis-aligned region |

**Foot-on-table workhorse:** `statistical_outlier → remove_dominant_plane →
keep_largest_cluster → estimate_normals`.

## Stage 10 — Surface meshing · `csfm/stages/s10_mesh.py`

| method | needs | notes |
|---|---|---|
| `poisson` | — | screened Poisson; watertight, smooth — best for organic shapes |
| `ball_pivoting` | — | detail-preserving, leaves holes in sparse regions |
| `alpha_shape` | — | closes concavities; sensitive to `alpha` |
| `screened_poisson` | pymeshlab | finer control of depth/samples |
| `openmvs` | openmvs | Delaunay + graph-cut on the OpenMVS dense scene (`openmvs_reconstruct_mesh`) |

## Stage 11 — Mesh cleanup · `csfm/stages/s11_mesh_clean.py`
**Composable** ops. `clean(mesh, ops, params)`.

| op | purpose |
|---|---|
| `remove_degenerate` | drop degenerate/duplicate tris & loose verts |
| `keep_largest_component` | keep the foot component |
| `smooth_taubin` | volume-preserving smoothing (anti-shrink) |
| `smooth_laplacian` | simple smoothing (shrinks; sparing use) |
| `decimate` | quadric decimation to a triangle budget |
| `fill_holes` | fill holes up to a size |

## Stage 12 — Metric scale & measurement · `csfm/stages/s12_scale_measure.py`
Reconstructions are scale-free; recover the factor, scale, then measure.

| method | needs | notes |
|---|---|---|
| `manual` | — | supply the units→mm factor directly |
| `reference_distance` | — | two reconstructed points + their known mm distance |
| `aruco` | K + recon camera centres | marker in ≥2 images; PnP camera baseline vs. recon baseline |
| `charuco` | K + recon camera centres + board spec | as above, more robust corners |

`measure_foot` returns length/width/height from a **PCA-oriented** box (length =
longest axis) plus raw axis-aligned extents → `reports/measurements.json`.

---

## Capture protocol (this dominates final quality)
The biggest failure mode is a **thin, one-sided shell** the cameras never saw.
- Raise the foot on a small stand so the sole and sides are visible.
- Orbit at ≥3 heights including low angles; dedicated passes around heel, toes,
  medial arch, lateral side.
- Bright diffuse light; avoid shiny skin, hard shadows, motion blur; fixed zoom.
- Put a textured surface under the object; include a scale reference (ruler or
  ArUco/ChArUco) for Stage 12.
- Start with a rigid shoe last / mannequin foot before a live foot.

## Recommended default route
`blur_adaptive → laplacian → threshold/rembg → (COLMAP internal SIFT) →
sequential matching → colmap_cli SfM → colmap MVS → [statistical_outlier,
remove_dominant_plane, keep_largest_cluster, estimate_normals] → poisson →
[remove_degenerate, keep_largest_component, smooth_taubin] → reference_distance /
aruco`.
