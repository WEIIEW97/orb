# DSP-Friendly Vectorized FAST/ORB Specification

## 1. Document Purpose

This document specifies the design, intent, constraints, APIs, algorithmic behavior, and verification plan for the DSP-oriented FAST detector prototype implemented in [orb_fast_vectorized.py](./orb_fast_vectorized.py).

The goal of this spec is to make the prototype implementation understandable and portable to a real DSP backend. It is written as an engineering handoff document rather than just a code summary.

This spec covers:

- why the original `fast_detect_aligned_cv2` implementation is difficult for DSP execution
- how the new vectorized FAST detector restructures the computation
- what behavior is preserved from the reference implementation
- where approximation or implementation latitude is acceptable
- how to verify correctness, quality, and performance
- which open datasets are appropriate for detector/descriptor evaluation

This spec does not claim that the Python implementation is itself DSP-optimized. Instead, it defines a DSP-friendly algorithm shape and provides a branch-light prototype whose structure is much closer to a SIMD/SIMT or VLIW DSP kernel than the original scalar code.


## 2. Background and Problem Statement

The reference implementation in [ORB.py](./ref/ORB.py) contains a scalar FAST detector:

- `fast_detect_aligned_cv2`

That detector is faithful to OpenCV-style FAST behavior, but it is not well suited to DSP execution because it relies heavily on:

- per-pixel nested loops
- repeated scalar neighbor fetches
- frequent early-exit branching
- per-candidate control-flow divergence
- local score evaluation embedded in the detection loop

For CPUs, that structure can be acceptable because branch prediction and cache behavior are often reasonable for small kernels. For DSPs, the same structure is problematic because it reduces SIMD occupancy and limits throughput.

The main pain points in the original function are:

1. Ring sample access is scalarized.
   Every candidate pixel reads the FAST circle one point at a time.

2. Candidate rejection is branch-heavy.
   The detector uses multiple stages of `if d == 0: continue`, followed by separate bright/dark run searches.

3. Contiguous arc detection is loop-based and early-exit driven.
   This is efficient for a scalar implementation, but maps poorly to uniform vector execution.

4. Non-max suppression is fused with row buffering and conditional updates.
   That is compact, but it ties detection and suppression together in a form that is harder to parallelize.

5. Score computation is local and control-flow dependent.
   The detector computes score only once a valid corner candidate is found.

The DSP-oriented design therefore aims to replace:

- control-flow-driven detection

with:

- data-parallel mask generation
- fixed-shape reductions
- score-map computation
- standalone non-max suppression


## 3. Design Goals

The new design has the following goals.

### 3.1 Functional Goals

- Detect FAST-like corners with behavior close to the reference path.
- Return `cv2.KeyPoint` objects compatible with the existing ORB pipeline.
- Preserve the ORB pyramid, Harris reranking, orientation computation, and descriptor generation stages unless explicitly replaced later.
- Allow the new detector to be swapped into the ORB pipeline with minimal surface change.

### 3.2 DSP Portability Goals

- Minimize unpredictable branches inside the main detection kernel.
- Convert neighbor access into regular aligned slice/gather operations.
- Make the main kernel operate on dense arrays rather than one pixel at a time.
- Separate candidate scoring from keypoint materialization.
- Express contiguous-arc tests as fixed-size reductions over binary masks.
- Make non-max suppression a separate pass over a score map.

### 3.3 Verification Goals

- Be easy to compare against the existing reference implementation.
- Support per-stage verification:
  - raw corner mask
  - score map
  - NMS output
  - full ORB keypoints
  - final descriptor shape

### 3.4 Non-Goals

- This work does not yet implement DSP intrinsics.
- This work does not yet vectorize the BRIEF descriptor stage.
- This work does not target bit-exact equivalence with OpenCV internals across all inputs.
- This work does not yet optimize memory traffic for a specific DSP architecture.


## 4. High-Level Architecture

The file [orb_fast_vectorized.py](./orb_fast_vectorized.py) loads the reference module and reuses most of the original ORB pipeline:

- pyramid construction from `ORB.py`
- Harris rescoring from `ORB.py`
- IC angle computation from `ORB.py`
- descriptor generation from `ORB.py`

Only the FAST detector stage is replaced.

The DSP pipeline is:

1. Build pyramid with the reference implementation.
2. For each pyramid level, run the vectorized FAST detector.
3. Filter by image border and optional mask.
4. Keep the top candidates per level.
5. If Harris mode is enabled, recompute Harris responses and rerank.
6. Compute orientation with the reference IC-angle method.
7. Map coordinates back to the original scale.
8. Compute descriptors using the existing descriptor code.

This is implemented through:

- `fast_detect_score_map_dsp`
- `fast_detect_vectorized_dsp`
- `compute_keypoints_dsp`
- `orb_detect_and_compute_dsp`


## 5. Public API

### 5.1 `fast_detect_score_map_dsp(img, threshold=20, use_pretest=True)`

Purpose:

- Perform branch-light FAST evaluation over the full valid image interior.
- Return a score map and a binary corner mask before keypoint conversion.

Inputs:

- `img`: grayscale `uint8` image
- `threshold`: FAST intensity threshold in `[0, 255]`
- `use_pretest`: whether to apply a fast candidate seed test based on canonical FAST opposite-pair checks

Outputs:

- `score_map`: 2D signed integer map over the valid image interior
- `corner_mask`: 2D boolean map indicating pixels that satisfy the 9-contiguous-point FAST criterion

Coordinate convention:

- Output coordinates correspond to the interior image domain with a border of `FAST_RADIUS = 3` removed.
- To recover original image coordinates, add `(3, 3)`.

### 5.2 `fast_detect_vectorized_dsp(img, threshold=20, nonmax_suppression=True, use_pretest=True)`

Purpose:

- Convert the score map into `cv2.KeyPoint` objects.

Inputs:

- same detection inputs as above
- `nonmax_suppression`: whether to keep only strict 3x3 local maxima in the score map

Outputs:

- list of `cv2.KeyPoint`

KeyPoint fields:

- `pt`: image-space coordinates after border restoration
- `size`: fixed to `7.0`
- `angle`: left unset here (`-1`)
- `response`: FAST score approximation from the score map

### 5.3 `compute_keypoints_dsp(...)`

Purpose:

- Drop-in replacement for the reference `compute_keypoints`, but using the vectorized FAST detector.

Behavior:

- preserves level allocation logic
- preserves border filtering
- preserves optional mask filtering
- preserves Harris reranking
- preserves orientation computation
- preserves scale remapping back to original image coordinates

### 5.4 `orb_detect_and_compute_dsp(...)`

Purpose:

- Full ORB entry point using the DSP-friendly FAST detector and the existing descriptor code.

This is the main integration function to use if you want to compare:

- original ORB path
- DSP-oriented detector path

under the same pyramid/orientation/descriptor stack.


## 6. Key Constants

The implementation defines:

- `FAST_RING_OFFSETS`
- `FAST_RADIUS = 3`
- `FAST_ARC_LENGTH = 9`
- `FAST_NMS_SIZE = 7.0`
- `PRETEST_PAIRS`

### 6.1 FAST Ring Geometry

The FAST-16 detector uses the 16-point Bresenham circle of radius 3 around the center pixel. The order of offsets matches the reference logic and standard FAST ring ordering.

This ordering is critical because the contiguous 9-sample test is evaluated over this cyclic order.

### 6.2 Arc Length

The implementation uses `FAST_ARC_LENGTH = 9`, meaning a candidate is considered a corner if there exists:

- a contiguous arc of 9 samples brighter than `center + threshold`, or
- a contiguous arc of 9 samples darker than `center - threshold`

This corresponds to the classic FAST-9 criterion over the FAST-16 ring.


## 7. Detailed Algorithm Specification

## 7.1 Stage A: Interior Extraction

Function:

- `_stack_fast_ring`

Input:

- image of shape `(H, W)`

Operation:

- remove a border of 3 pixels on all sides from the center domain
- create:
  - `center`: shape `(H - 6, W - 6)`
  - `ring`: shape `(16, H - 6, W - 6)`

Where:

- `center[y, x]` is the candidate center pixel
- `ring[k, y, x]` is the `k`-th ring sample around that center

Engineering rationale:

- all ring accesses become regular slice operations
- no per-pixel address recomputation is required in the main kernel
- this structure maps naturally to DSP vector lanes and aligned loads


## 7.2 Stage B: Difference Volume

Operation:

- compute:

  `diff = ring - center`

Result:

- `diff` shape is `(16, H - 6, W - 6)`

Interpretation:

- positive values mean ring pixels are brighter than the center
- negative values mean ring pixels are darker than the center

This transforms the corner test from repeated threshold comparisons into array-wise relational masks.


## 7.3 Stage C: Bright and Dark Threshold Masks

Operation:

- `bright_mask = diff > threshold`
- `dark_mask = diff < -threshold`

Result:

- both masks are boolean arrays of shape `(16, H - 6, W - 6)`

Interpretation:

- `bright_mask[k, y, x] = True` means ring sample `k` is sufficiently brighter than the center
- `dark_mask[k, y, x] = True` means ring sample `k` is sufficiently darker than the center


## 7.4 Stage D: Optional FAST Pretest

Function:

- `_fast_pretest`

Purpose:

- cheaply reject many non-corner pixels before evaluating all contiguous arcs

Method:

- test opposite-point pairs from the FAST ring:
  - `(0, 8)`
  - `(2, 10)`
  - `(4, 12)`
  - `(6, 14)`
  - `(1, 9)`
  - `(3, 11)`
  - `(5, 13)`
  - `(7, 15)`

Operation:

- for bright candidates, each pair contributes `(bright[a] OR bright[b])`
- for dark candidates, each pair contributes `(dark[a] OR dark[b])`
- all pair conditions are ANDed together

Outputs:

- `bright_seed`
- `dark_seed`

Important note:

This is not intended as a mathematically complete reformulation of the FAST decision test. It is a cheap seed filter that preserves the spirit of the reference short-circuit logic while remaining array-friendly.

In the current prototype, it performed well in synthetic equivalence checks, but it should still be treated as a tunable stage for a production DSP backend.


## 7.5 Stage E: Cyclic Contiguous-Arc Test

Functions:

- `_window_sums`

Purpose:

- determine whether there exists a contiguous run of length 9 in the cyclic FAST ring

Method:

1. Extend the 16-sample mask by appending the first `arc_length - 1 = 8` samples.
2. Compute cumulative sums along the ring dimension.
3. For each start position, compute the sum over a 9-sample window.
4. A window is valid if its sum equals 9.

This is done independently for:

- bright mask
- dark mask

Outputs:

- `bright_valid`: shape `(16, H - 6, W - 6)`
- `dark_valid`: shape `(16, H - 6, W - 6)`

Where:

- `bright_valid[s, y, x] = True` means the 9-sample arc starting at ring index `s` is all bright
- `dark_valid[s, y, x] = True` means the 9-sample arc starting at ring index `s` is all dark

Then:

- `bright_run_mask = bright_seed & any(bright_valid over s)`
- `dark_run_mask = dark_seed & any(dark_valid over s)`
- `corner_mask = bright_run_mask | dark_run_mask`

This converts a highly branched scalar search into:

- binary masks
- fixed-size scans
- reductions

which is much better suited to DSP hardware.


## 7.6 Stage F: FAST Score Approximation

Functions:

- `_window_mins`

Purpose:

- assign a strength to each candidate so that non-max suppression and ranking can operate on a dense score map

Score definition:

For each valid 9-sample arc:

- bright arc score = minimum positive margin within that arc
- dark arc score = minimum positive dark margin within that arc, computed using `-diff`

Then:

- `bright_score = max(valid bright arc strengths)`
- `dark_score = max(valid dark arc strengths)`
- `score_map = max(bright_score, dark_score)`

This score is a practical branch-light proxy for the scalar FAST response logic in the reference implementation.

Properties:

- larger score means greater contrast margin
- score is zero where no valid arc exists
- score can be used for local-max suppression and candidate sorting

Important note:

This score is designed to be stable and useful for ranking. It is not guaranteed to match OpenCV internals bit-for-bit. In the current pipeline this is acceptable because:

- Harris rescoring is later applied when `scoreType == HARRIS_SCORE`
- the FAST score is mainly used for initial candidate ordering and NMS


## 7.7 Stage G: Non-Max Suppression

Function:

- `_strict_nms_3x3`

Purpose:

- keep only strict local maxima in the score map

Method:

- pad the score map with zeros
- compare the center score to all 8 neighbors in a 3x3 neighborhood
- keep only locations with `score > max(neighbors)`

Characteristics:

- branch-light
- separable from the main detector
- easy to map to windowed DSP max operations

Important behavioral note:

The reference detector performs NMS using a rolling 3-row buffering scheme integrated with detection. The new version performs explicit post-hoc NMS on a complete score map. These are algorithmically close, but not structurally identical.


## 7.8 Stage H: KeyPoint Materialization

Function:

- `fast_detect_vectorized_dsp`

Method:

- collect `(y, x)` indices where:
  - `corner_mask` is true, and
  - NMS passes if enabled
- restore original image coordinates by adding the radius offset
- create `cv2.KeyPoint` objects

Output semantics:

- coordinates are valid in the original level image
- response is populated from the score map
- octave/scale are set later by the ORB pipeline


## 8. ORB Pipeline Integration

The DSP detector is integrated conservatively.

### 8.1 What Changed

Changed:

- FAST detection kernel

Unchanged:

- pyramid construction
- per-level feature quotas
- border filtering
- optional mask filtering
- Harris rescoring
- orientation estimation
- descriptor generation

This reduces risk and keeps validation focused.

### 8.2 Why Harris Rescoring Is Still Useful

Even if the DSP FAST score differs slightly from the reference implementation, Harris rescoring provides:

- a stable ranking measure across candidate sets
- better downstream consistency
- reduced sensitivity to exact FAST score definition

Therefore the current design intentionally reuses the reference Harris stage.


## 9. DSP Mapping Guidance

This section describes how the Python prototype should be interpreted when porting to a DSP implementation.

## 9.1 Preferred Execution Model

The intended DSP kernel shape is:

- process a tile or stripe of candidate pixels at a time
- load center pixels in a vector register
- gather or prefetch 16 ring positions as aligned vectors
- compute threshold masks in parallel
- use fixed reductions for arc validity
- write out a score map

The Python code uses NumPy arrays to approximate that bulk execution pattern.

## 9.2 Memory Layout Recommendations

For a DSP C/C++ implementation, prefer:

- contiguous planar grayscale input
- explicit stride-aware access
- tile-based processing if on-chip SRAM is limited
- precomputed row pointers for the 16 ring offsets
- score map stored in `int16` or `uint16`
- boolean masks packed to bytes or bits if bandwidth is constrained

Potential implementation layouts:

1. Full-frame score-map generation
   Best for simple logic and desktop verification.

2. Row stripe processing
   Good for moderate on-chip memory limits.

3. Tile processing
   Best when scratchpad memory is small and DMA is available.

## 9.3 Branch Elimination Strategy

The key DSP design principle is:

- replace conditional candidate refinement with mask propagation

Examples:

- instead of `if d == 0: continue`, compute a seed mask and zero out invalid lanes
- instead of scanning until the first valid arc, compute validity for all possible arc starts and reduce
- instead of conditional score updates, compute dense per-pixel scores and mask invalid ones to zero

## 9.4 SIMD/VLIW-Friendly Operations

The following operations are especially suitable for DSP acceleration:

- subtract center from ring samples
- compare against threshold
- OR/AND pair reductions
- prefix sums or rolling window sums on binary masks
- min reductions over fixed-length windows
- max reductions over candidate arc scores
- 3x3 max neighborhood reduction for NMS

## 9.5 Parts That Still Need Architecture-Specific Work

The Python prototype still hides several practical DSP concerns:

- aligned vector loads versus gather costs
- DMA tiling strategy
- halo handling for borders
- packed mask representation
- minimizing temporary buffer footprint
- NMS fusion versus separate pass tradeoff

Those decisions should be made against the target DSP’s:

- vector width
- local memory size
- load/store bandwidth
- support for horizontal reductions
- support for predication or masked instructions


## 10. Complexity and Resource Considerations

## 10.1 Reference Scalar Detector

The reference detector has:

- control flow dependent on image content
- variable work per pixel due to early exits
- low arithmetic density relative to address/control overhead

This is often good for scalar CPU implementations because easy negatives exit early.

## 10.2 DSP-Oriented Detector

The DSP-oriented detector has:

- more uniform work per interior pixel
- significantly reduced control divergence
- more dense intermediate tensors
- easier vectorization

Tradeoff:

- more predictable compute
- potentially higher temporary memory use

This is often the right tradeoff on DSPs, where regularity matters more than minimizing scalar operations.

## 10.3 Temporary Buffers in the Python Prototype

Main temporaries:

- `ring`: `(16, H-6, W-6)`
- `diff`
- `bright_mask`
- `dark_mask`
- window validity arrays
- `score_map`

For production DSP deployment, this may be too memory-heavy if naively materialized. A real implementation should consider:

- streaming arc evaluation
- tiled ring staging
- on-the-fly min/max reductions
- packed masks


## 11. Expected Behavioral Differences vs Reference

The goal is close agreement, not blind bitwise identity.

Potential sources of divergence:

1. FAST score formulation
   The new score map is defined through valid-arc margin reductions, not the exact scalar control path.

2. NMS implementation details
   The reference uses row-buffered suppression coupled to detection order.
   The DSP path uses an explicit 3x3 strict local-max pass.

3. Pretest behavior
   The vectorized pretest is a structured seed mask rather than a direct transcription of scalar short-circuit logic.

4. Tie handling
   Strict `>` local-max behavior may differ subtly from alternative tie semantics.

Despite those theoretical differences, the initial synthetic checks used during implementation showed exact agreement in detected coordinates on several test cases.


## 12. Verification Strategy

Verification should happen in layers.

## 12.1 Unit-Level Checks

For a set of test images, compare:

- number of FAST keypoints
- exact keypoint coordinates
- score-map sparsity pattern
- score rank ordering

Useful assertions:

- detector output count difference is within tolerance
- coordinate overlap is high or exact
- score maps are strongly correlated on corner locations

## 12.2 ORB Pipeline Checks

Compare:

- number of keypoints after per-level pruning
- keypoint distributions across pyramid levels
- Harris-reranked top features
- descriptor shape and dtype

Recommended metrics:

- per-level keypoint count
- overlap after Harris reranking
- descriptor match repeatability under image transforms

## 12.3 Downstream System Checks

If the detector will be used in matching, VO, or SLAM, evaluate:

- match count
- inlier ratio after geometric verification
- pose estimation stability
- tracking longevity over sequences

Recommended metrics:

- repeatability
- precision/recall of tentative matches
- homography or essential matrix inlier count
- trajectory drift for VO/SLAM datasets


## 13. Recommended Open Datasets for Verification

Yes, there are several good open datasets for this, and they serve different purposes. The best choice depends on whether you want to validate:

- detector/descriptor repeatability in isolation
- matching robustness under viewpoint or illumination changes
- downstream tracking/VO/SLAM behavior

### 13.1 Best First Choice: HPatches

Official site:

- https://hpatches.github.io/

Why it is a strong fit:

- designed specifically for evaluating local descriptors and patch/matching behavior
- contains viewpoint and illumination changes
- widely used for handcrafted vs learned local feature comparisons
- fast to iterate on compared with full SLAM datasets

Use HPatches when you want to answer:

- does the DSP detector keep enough stable points?
- do descriptors remain matchable under illumination/viewpoint change?
- is repeatability close to the reference ORB path?

Recommended usage for this project:

- run original ORB and DSP-FAST ORB on the same sequences
- compare keypoint repeatability under homography
- compare descriptor matching precision using Hamming distance
- measure inlier counts after homography verification

### 13.2 Best Classical Detector Benchmark: Oxford Affine / VGG Affine Covariant Features

Official site:

- https://www.robots.ox.ac.uk/~vgg/research/affine/

Why it is useful:

- classic benchmark for detector repeatability and descriptor robustness
- explicitly built around evaluating interest point detectors and descriptors
- includes image transformations such as blur, rotation, zoom, viewpoint, illumination, and JPEG compression

Use this dataset when you want:

- a classical detector benchmark with known geometric transforms
- a lightweight repeatability-focused benchmark for FAST/ORB style detectors

Recommended usage:

- compare repeatability of the reference and DSP detectors
- compare how many correspondences survive after descriptor matching
- test robustness under specific nuisance factors one at a time

### 13.3 Best System-Level Driving Benchmark: KITTI Odometry

Official site:

- https://www.cvlibs.net/datasets/kitti/eval_odometry.php

Why it is useful:

- common downstream benchmark for feature-based visual odometry
- includes real outdoor driving scenes with ground-truth trajectories
- useful if this detector is ultimately meant for tracking, localization, or SLAM

Use KITTI when you want to answer:

- does the DSP detector hurt VO stability?
- how does feature count and match quality affect trajectory drift?
- are there regressions on large outdoor sequences?

Recommended usage:

- plug the detector into a feature-matching or VO stack
- compare inlier counts and motion estimation quality per frame pair
- compare trajectory drift if you have a full odometry pipeline

### 13.4 Best Indoor Trajectory Benchmark: TUM RGB-D

Official site:

- https://cvg.cit.tum.de/data/datasets/rgbd-dataset

Why it is useful:

- open benchmark with RGB images and accurate ground-truth trajectory
- good for indoor motion, texture variation, and moderate viewpoint change
- lighter-weight than some full SLAM datasets

Use TUM RGB-D when you want:

- quick feature tracking verification indoors
- pairwise or short-horizon geometric verification
- a trajectory-backed benchmark without needing a car-scale dataset

### 13.5 Best Visual-Inertial / Hard Motion Benchmark: EuRoC MAV

Official site:

- https://projects.asl.ethz.ch/datasets/euroc-mav/

Why it is useful:

- stereo images plus accurate motion/structure ground truth
- challenging motion, blur, exposure change, and indoor industrial scenes
- widely used in VO/VIO and SLAM research

Use EuRoC when you want:

- a harder downstream test than simple image pair matching
- to understand behavior under aggressive motion and lighting change


## 14. Dataset Recommendation by Goal

If your goal is local feature equivalence testing:

- start with HPatches
- add Oxford Affine

If your goal is detector robustness under classical nuisances:

- start with Oxford Affine
- use HPatches as a second validation set

If your goal is downstream SLAM/VO viability:

- start with KITTI for outdoor
- start with TUM RGB-D for indoor RGB/RGB-D
- add EuRoC for harder motion and VIO-style conditions

If you only want one dataset first:

- choose HPatches

It gives the best cost-to-signal ratio for a new detector/descriptor variant.


## 15. Concrete Verification Plan

Below is a practical staged validation plan for this project.

### Phase 1: Synthetic and Sanity Tests

Use:

- simple geometric scenes
- corners with known structure
- blur/noise perturbations

Check:

- detector count equality or near-equality
- exact point overlap
- stable NMS behavior

### Phase 2: HPatches

Check:

- repeatability under homography
- match count with Hamming distance
- inlier ratio after homography filtering

Success criteria:

- DSP path is within a small tolerance of reference ORB
- no systematic loss under illumination or viewpoint splits

### Phase 3: Oxford Affine

Check:

- repeatability under each nuisance family
- degradation curves by transform severity

Success criteria:

- no major regression on blur, viewpoint, or illumination subsets

### Phase 4: KITTI / TUM / EuRoC

Check:

- frame-to-frame match count
- geometric verification inliers
- pose stability in downstream pipelines

Success criteria:

- no major drop in inlier ratio
- no large trajectory-quality regression


## 16. Suggested Metrics

Recommended metrics for a report or validation dashboard:

- keypoint count per frame
- per-level pyramid keypoint count
- detector overlap with reference
- repeatability
- matching precision
- matching recall
- inlier ratio after homography or essential matrix estimation
- runtime per image
- temporary memory footprint

For DSP implementation specifically, also track:

- cycles per pixel
- bytes moved per pixel
- scratch memory usage
- vector utilization


## 17. Known Limitations of the Current Prototype

The current prototype is intentionally conservative.

Limitations:

1. Descriptor stage is still the reference implementation.
   The BRIEF/ORB descriptor generation still contains scalar loops and interpolation logic.

2. The NumPy implementation materializes large intermediate arrays.
   This is good for clarity and desktop verification, but a real DSP backend should stream or tile.

3. The score function is practical, not sacred.
   It should be treated as a tunable approximation if later datasets show regressions.

4. NMS is done as a separate pass.
   Some DSP targets may benefit from partially fused scoring/NMS.

5. Mask packing and low-level memory optimization are not implemented.


## 18. Future Work

The next logical improvements are:

1. Vectorize the descriptor stage.
   Replace per-keypoint scalar sampling with batch-oriented sampling where possible.

2. Introduce tiled score-map generation.
   Reduce peak memory and make DSP transfer scheduling realistic.

3. Add benchmarking harnesses.
   Include repeatability, inlier, and runtime measurement scripts.

4. Add dataset-based regression tests.
   Use HPatches and one trajectory dataset as CI-style quality gates.

5. Investigate packed-mask or bitmask FAST evaluation.
   This may further improve DSP throughput.


## 19. Summary

The new DSP-friendly FAST design changes the computational shape of the detector from:

- scalar, branch-heavy, early-exit logic

to:

- array-oriented mask generation
- fixed-size reductions
- explicit score-map construction
- separate local-max suppression

This structure is much better aligned with DSP execution models and easier to port into vectorized C/C++ kernels.

For verification, the best first open dataset is HPatches, followed by Oxford Affine for classical detector benchmarking, and KITTI/TUM RGB-D/EuRoC for downstream tracking or odometry validation.
