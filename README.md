# Chest X-ray lung segmentation with PyTorch and MATLAB

Does contrast enhancement help a small neural network trace lung boundaries? On one split of the Montgomery County dataset, both models achieved their highest mean test Dice with plain grayscale inputs. The selected model scored lower on radiographs from a second site.

[**Open the Streamlit demo**](https://sangini-lung-segmentation.onrender.com/) · [Run the local demo](STUDY.md#local-demo) · [Reproduce the study](STUDY.md#reproduce-the-study) · [View per-case results](reports/study/) · [MATLAB pipeline](#matlab-pipeline)

The free Render demo may take a minute to wake up. Upload only de-identified PNG or JPEG images (up to 10 MB). The hosted app processes uploads on Render.

**Research use only.** These models estimate lung regions. They cannot diagnose disease.

## Where the model makes mistakes

![Median and lowest Dice examples from the Montgomery test set with masks and pixel errors](reports/study/errors.png)

Teal shows overlap, orange shows extra predicted pixels and purple marks missed regions. In the lower example, the predicted mask extends below the reference boundary on the right side of the image.

## Preprocessing experiment

All six runs used the same 96 training, 21 validation and 21 test cases. Validation Dice determined both the checkpoint for each run and the model used for the external evaluation. Scores are means of individual image scores at 96 × 96 resolution.

| Model | Input | Validation Dice | Test Dice | Test IoU |
|---|---|---:|---:|---:|
| U-Net | Grayscale | 0.9174 | 0.9358 | 0.8800 |
| Attention U-Net | Grayscale | 0.9352 | 0.9452 | 0.8964 |
| U-Net | CLAHE | 0.9170 | 0.9346 | 0.8777 |
| Attention U-Net | CLAHE | 0.9279 | 0.9383 | 0.8846 |
| U-Net | CLAHE + Wiener | 0.9263 | 0.9343 | 0.8775 |
| Attention U-Net | CLAHE + Wiener | 0.9171 | 0.9236 | 0.8594 |

For U-Net, the [paired 95% bootstrap intervals](reports/study/contrasts.csv) for both changes in Dice included zero. For Attention U-Net, adding CLAHE and Wiener filtering reduced mean Dice by 0.0216 compared with grayscale (95% interval for the change −0.0309 to −0.0152). This experiment used one seed and one split, so the effect may vary with retraining.

### External evaluation

The grayscale Attention U-Net reached **0.945 mean Dice on Montgomery** and **0.868 on [40 Shenzhen cases](reports/study/external.csv)** without retraining. On Shenzhen the median Dice was 0.900 and the lowest was 0.444. Differences in image acquisition, case selection and reference masks may all contribute. This small balanced sample cannot establish clinical performance.

See the [full metrics](reports/study/summary.csv) for precision, recall, boundary distance, CPU timing and checkpoint size. The historical MATLAB scores below cover all 138 Montgomery images at a different resolution. They are separate from the held-out experiment.

## Classical image processing in MATLAB

The original project uses contrast enhancement, noise removal, thresholding, morphology and a heuristic region-of-interest analysis.

### Classical segmentation example

![Montgomery chest radiograph beside the estimated lung regions and the reference lung mask](reports/figures/montgomery.png)

The middle panel misses part of the lung near the lower right of the image. Compare its jagged inner edges with the smoother expert outlines on the right.

This **Python demonstration** uses a reduced-resolution copy of `MCUCXR_0001_0.png` from the [National Library of Medicine and Montgomery County dataset](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet/index.html). It follows the main steps of [the MATLAB script](src/chest_xray_improved.m). The resolution and filter implementations differ, so the example is separate from the reported MATLAB averages below.

<details>
<summary>Reproduce the example or export the original MATLAB figures</summary>

With NumPy, SciPy, Matplotlib and opencv-python-headless installed, run [the preview script](examples/montgomery_preview.py) from the repository root. Supply the folder containing `CXR_png` and `ManualMask`.

```sh
python examples/montgomery_preview.py /path/to/MontgomerySet
```

To save MATLAB outputs without screenshots, run these commands from the repository root in MATLAB R2020a or later. Select the X-ray and both matching masks when prompted. Each run creates a separate local output folder.

```matlab
addpath('src')
chest_xray_improved
outDir = tempname(fullfile(pwd, 'reports', 'figures'));
mkdir(outDir)
for f = reshape(findall(groot, 'Type', 'figure'), 1, [])
    exportgraphics(f, fullfile(outDir, sprintf('figure-%d.png', f.Number)), 'Resolution', 180)
end
disp(outDir)
```

</details>

## MATLAB pipeline

1. Grayscale conversion
2. Contrast enhancement with CLAHE (`adapthisteq`)
3. Noise removal with a Wiener filter (`wiener2`, 5x5)
4. Lung segmentation (Otsu threshold, morphological closing/opening, hole filling, keep two largest regions)
5. Evaluation against reference lung masks (Dice, IoU)
6. ROI analysis from local contrast, local texture and Canny edge density, with rib-like structures suppressed

## Reported MATLAB results

### Segmentation (138 images)

![Mean Dice rose from 0.2678 to 0.6690 and mean IoU from 0.2162 to 0.5441.](reports/figures/segmentation.png)

The chart uses the values in the [MATLAB comparison script](src/plot_segmentation_comparison.m). Both measures describe how closely the predicted lung masks overlap the reference masks. A score of 1 means exact agreement.

| Method | Mean Dice | Mean IoU |
|---|---|---|
| Basic (global threshold) | 0.2678 | 0.2162 |
| Improved (chest-region-restricted threshold + morphology) | 0.6690 | 0.5441 |

The improved method restricts thresholding to the central chest region, removes small objects, and applies stronger morphological closing.

### Enhancement quality (mean over 138 images)

![Entropy, RMS contrast and edge strength before enhancement, after CLAHE and after Wiener filtering.](reports/figures/enhancement.png)

Each panel uses its own scale to compare processing stages for one metric.

| Method | Entropy | RMS Contrast | Edge Strength |
|---|---|---|---|
| Original | 7.092 | 0.3255 | 0.0266 |
| CLAHE | 7.181 | 0.3121 | 0.0889 |
| CLAHE + Wiener | 7.193 | 0.3118 | 0.0410 |

CLAHE increases information content (entropy) and edge detail; the Wiener filter then suppresses part of the amplified noise. Global RMS contrast changes slightly because CLAHE equalizes contrast locally rather than globally.


## Repository structure

```
.
├── app.py                                 # Local Streamlit viewer
├── lung/                                  # PyTorch study and evaluation
├── tests/                                 # Training and metric checks
├── STUDY.md                               # Reproduction guide
├── requirements.txt
├── reports/study/                         # Scores, split, figure and selected weights
├── examples/                              # Optional Python preview
├── reports/figures/                       # Sample and result charts
├── src/
│   ├── heldout_scores.m                   # Filter workbook rows to the test split
│   ├── chest_xray_main.m                  # basic pipeline
│   ├── chest_xray_groundtruth.m           # segmentation + Dice/IoU on one image
│   ├── chest_xray_improved.m              # improved segmentation
│   ├── chest_xray_roi_analysis.m          # ROI analysis (v1)
│   ├── chest_xray_roi_improved.m          # ROI analysis (improved)
│   ├── enhancement_metrics.m              # single-image enhancement metrics
│   ├── evaluate_montgomery.m              # batch eval, basic method
│   ├── evaluate_montgomery_improved.m     # batch eval, improved method
│   ├── evaluate_enhancement_montgomery.m  # batch enhancement metrics
│   ├── inspect_worst_cases.m
│   ├── plot_segmentation_comparison.m
│   └── roi_analysis_figure.m
└── README.md
```

## Run the MATLAB scripts

**Requirements:** MATLAB with the Image Processing Toolbox.

1. Download the [Montgomery County X-ray Set](https://www.kaggle.com/datasets/raddar/tuberculosis-chest-xrays-montgomery) (not included in this repo).
2. From the repository root, run `addpath("src")` in MATLAB and run any script from `src/`, for example `chest_xray_improved.m`.
3. Pick the X-ray (and the left/right lung masks) in the file dialogs. Batch scripts ask for the `CXR_png` folder.

## Notes and limitations

- The ROI analysis highlights regions with unusual local contrast/texture. It is a heuristic visualization, **not a diagnostic tool**.
- Segmentation is threshold-based, so it struggles on low-contrast images (see `inspect_worst_cases.m`).

## Author

Sangini Verma, B.Tech Electronics & Telecommunication Engineering, Symbiosis Institute of Technology, Pune
