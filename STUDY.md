# Does contrast enhancement help a small U-Net segment lungs?

This is a single-split study of lung boundaries in frontal radiographs. It does not predict tuberculosis, disease severity or treatment. Use de-identified data only.

## Local demo

Use Python 3.12 in a virtual environment. Run all commands from the repository root. The tested Linux configuration uses CPU PyTorch. On other platforms choose the appropriate PyTorch build.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests
streamlit run app.py --server.address 127.0.0.1
```

On Windows PowerShell activate with `.venv\Scripts\Activate.ps1`. The viewer includes the validation-selected checkpoint. It accepts 8-bit PNG or JPEG files, displays the square model input and overlays a thresholded mask on the resized image. It does not read DICOM or write uploads to disk. The displayed latency covers one forward pass on CPU. Only use trusted local checkpoints.

## Reproduce the study

The download scripts require curl. Allow several GB for the environment and data. The first command retrieves 138 radiographs and 276 masks from the [NLM Montgomery County collection](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet/index.html). Alternatively place the existing `CXR_png` and `ManualMask` directories inside `data/`.

```sh
python -m lung.download
python -m lung.train
python -m lung.report
python -m lung.shenzhen
python -m lung.external data/shenzhen
```

Training creates a new `runs/study/` and refuses to overwrite it. Use `--out runs/repeat --seed 43` for a separate training run. The seed controls initialization and training order. The split stays fixed. Reporting and tracking default to the original study folder. The [saved split](reports/study/split.json), per-case scores, histories and summary allow inspection without downloading data.

### Design

- Stratify on the filename screening label, with 96 training, 21 validation and 21 test images. Reject repeated numeric case IDs. Case ID is a proxy for patient identity. No independent patient linkage is available.
- Resize to 96 × 96 with area resampling, combine left and right reference masks with a union and resize masks by nearest neighbor. This square grid distorts aspect ratios and limits boundary precision.
- Compare grayscale, CLAHE (8 × 8 tiles, clip limit 2.56), and CLAHE followed by a 5 × 5 Wiener filter. Preprocess after resizing and scale intensities to [0, 1]. Apply horizontal flips to paired training images and masks only.
- Use three encoder stages with 8, 16 and 32 channels and a 64-channel bridge. The attention variant learns a spatial gate for each skip connection. Both use group normalization, AdamW (initial learning rate 0.003), cosine decay, batch size 8, binary cross-entropy plus soft Dice loss and seed 42.
- Select the highest validation Dice epoch within 15 epochs, stopping after five unimproved epochs. Use a fixed probability threshold of 0.5. Choose the demo and external checkpoint by validation Dice across the six runs. No external fine-tuning.
- Average Dice, IoU, precision and recall per case. HD95 is the 95th percentile of pooled bidirectional boundary distances in model pixels. Empty predictions count as zero overlap and precision. Undefined distances are omitted and empty predictions counted. Benchmark time is batch duration divided by case count after a warm-up.
- Estimate uncertainty in mean Dice differences with 10,000 paired case bootstrap samples, seed 42. The percentile intervals describe this test sample only. They exclude training variability and are unadjusted for multiple comparisons.

### External check

The external script pairs [NLM Shenzhen images](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Shenzhen-Hospital-CXR-Set/CXR_png/index.html) with the [Shenzhen lung mask collection](https://www.kaggle.com/datasets/yoctoman/shcxr-lung-mask). It draws 20 available cases per screening label with Python's random seed 42. If Kaggle requires sign-in, save the downloaded archive as `data/shenzhen/masks.zip` before running the command. The balanced subset and annotation conventions may differ from clinical practice. The [source datasets are described by Jaeger et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC4256233/).

For another independent dataset, use matching grayscale PNG filenames under `images/` and `masks/` with nonzero foreground. Verify patient independence and mask alignment before running `python -m lung.external PATH --output runs/other.csv`. Filename checks alone cannot identify renamed duplicates.

### MATLAB comparison

After running the original two batch evaluations, call the following from the repository root with the generated spreadsheets in the current directory.

```matlab
addpath('src')
splitFile = 'reports/study/split.json';
basic = heldout_scores(splitFile, 'Montgomery_Segmentation_Results.xlsx');
improved = heldout_scores(splitFile, 'Montgomery_Segmentation_Results_Improved.xlsx');
```

This filters the original metrics by case. Their native resolution differs from the neural network grid. Comparing boundary accuracy rigorously requires rescoring all masks on a common grid.

### Optional local tracking

```sh
python -m pip install mlflow==3.18.2
python -m lung.track
mlflow ui --backend-store-uri sqlite:///runs/tracking.db --host 127.0.0.1
```

Each import creates six new local runs with aggregate scores and training curves. No images are logged.
