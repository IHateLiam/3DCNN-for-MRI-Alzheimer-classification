# Alzheimer's Disease Classification from 3D T1w MRI (with LRP Explainability)

A university project using baseline T1-weighted structural MRI scans from the **Alzheimer's Disease Neuroimaging Initiative (ADNI)** database to classify **Alzheimer's Disease (AD)** versus **Cognitively Normal (CN)** subjects with a **3D Convolutional Neural Network (3D CNN)**, explaining its predictions using **Layer-Wise Relevance Propagation (LRP)** attribution maps. Particular attention was paid to keeping the process reproducible from end to end.


## Repository Contents

```text
.
├── atlas_visualization/
│   ├── atlas_util_functions.py                                    # Atlas XML parsing, region saliency stats
│   ├── filtered_atlas_from_npheatmap.py                           # Interactive 3D PyVista viewer for LRP maps
│   ├── visualizations.py                                          # Plotting helper functions
│   ├── warped_bet_IXI635-HH-2691-T1_lrp_heatmap_class0_beta0.npy  # IXI demo heatmap (CN, beta=0)
│   └── warped_bet_IXI635-HH-2691-T1_lrp_heatmap_class1_beta-1.npy # IXI demo heatmap (AD, beta=-1)
├── lrp_repo/                                                      # Vendored Pytorch-LRP code from their public repository
│   ├── innvestigator.py
│   ├── inverter_util.py
│   ├── license.txt
│   └── utils.py
├── plot_functions/
│   ├── confusion_matrix_functions.py                              # Per-fold and aggregated OOF confusion matrices
│   ├── fold_stability_functions.py                                # Bump chart of regional ranks across folds
│   ├── laterality_index_functions.py                              # Left/right asymmetry index plot
│   ├── train_plots.py                                             # Cross validation learning curves
│   └── violin_plot_functions.py                                   # Regional LRP distributions
├── dataset.csv                                                    # Empty dataset template (column headers only)
├── dataset.py                                                     # preloads nifti volumes into RAM
├── HarvardOxford-Subcortical.xml                                  # Harvard-Oxford atlas region labels (CC BY-SA 4.0)
├── HarvardOxford-sub-maxprob-thr0-2mm.nii.gz                      # Harvard-Oxford 2 mm atlas mask (CC BY-SA 4.0)
├── LICENSE                                                        
├── lrp_map_generation.py                                          # Out-of-fold 3D LRP heatmap generation
├── model.py                                                       
├── my_utils.py                                                    
├── notebook.ipynb                                                 # Main notebook: 5-fold CV, evaluation & LRP
├── read_csv.ipynb                                                 # Filters raw ADNI metadata CSV into dataset.csv
├── README.md
├── requirements.txt                                               # Python dependencies
├── run_pipeline_parallel.sh                                       # FSL preprocessing script
└── train.py                                                       
```

Not included in this repository:
* ADNI MRI volumes (`*.nii` / `*.nii.gz`) and populated `dataset.csv`
* Trained model weights / checkpoints
* FSL binaries and MNI152 templates

## Requirements

### Python Environment (Python 3.10+)
Install packages with:

```bash
pip install -r requirements.txt
```

A few notes:
- `pyvista==0.48.4`: only needed for local interactive 3D visualization.
- Do not install `innvestigator` from PyPI; copy the code on your machine and set `LRP_REPO_DIR` in the main notebook pointing to the directory containing it.
- FSL Commands used: `bet`, `flirt`, `fslstats`, `fslmaths`, `fnirt`, `applywarp`.
- Reference files bundled with FSL: `${FSLDIR}/data/standard/MNI152_T1_2mm_brain` and and the built in FNIRT configuration file `T1_2_MNI152_2mm`.

The Harvard-Oxford Subcortical atlas files (`HarvardOxford-Subcortical.xml` and `HarvardOxford-sub-maxprob-thr0-2mm.nii.gz`) are already included in the repository root.

- Preprocessing (`run_pipeline_parallel.sh`) runs entirely on CPU. Because individual FSL commands process one scan on a single CPU core at a time, the script runs multiple scans in parallel. Processing all 70 scans took almost 4 hours on an old laptop with 16 GB of RAM (3 workers).
- Executing the main notebook from start to end took approximately 1.5 hours.


## How to Run

Before running the code, replace every `#` placeholder where local directory paths were removed (in `notebook.ipynb`, `read_csv.ipynb`, and any script paths you point to locally). Colab data download logic was removed from `notebook.ipynb`, so point `dataset_dir` directly to your local folder containing the preprocessed NIfTI files.

### 1. Prepare ADNI Metadata (`dataset.csv`)
1. Request access and download baseline ADNI1 T1-weighted NIfTI scans and their metadata CSV from [ADNI LONI](https://adni.loni.usc.edu).
2. Run `read_csv.ipynb` to filter the metadata, map labels `CN -> 0` and `AD -> 1` and populate `dataset.csv` (the version in this repo contains only column headers).

### 2. Preprocess MRI Scans (FSL)
```bash
chmod +x run_pipeline_parallel.sh
./run_pipeline_parallel.sh <raw_input_dir> <output_dir> [num_workers]
```
For each `*.nii` scan, the script runs `bet -B`, `flirt`, 99th percentile intensity clipping on the full head, `fnirt`, and `applywarp` to produce `warped_bet/warped_bet_<file>` (`91 x 109 x 91`, 2 mm isotropic).

### 3. Train, Evaluate, Generate LRP Maps
Open and run `notebook.ipynb` after setting the correct parameters.

Outputs are created automatically in:
- `checkpoints_LRP_5fold/fold_0..4/` (`best.pt`, `history.json`, `split_info.json`, `train_log.txt`, `training_curves.png`)
- `lrp_results/` (`*_lrp_heatmap.npy`)
- `plots/trainings/` and `plots/lrp_plots/`

Notes on `Pytorch-LRP`:
* When `beta=0.0`, `innvestigator.py` prints an inverted warning saying only negative contributions are kept. Checking `inverter_util.py` confirms that positive blocks use `(1 + beta)` and negative blocks use `-beta`, so `beta=0.0` keeps positive contributions only.
* `InnvestigateModel` defaults to CPU internally; `lrp_map_generation.py` explicitly calls `.cuda(...)` or `.cpu()` to keep device placement synced.

### Interactive 3D Viewer
Run `atlas_visualization/filtered_atlas_from_npheatmap.py` locally (pointing it to the atlas files in the root and to a `.npy` heatmap). You can try it right away without ADNI data using the two IXI demo heatmaps in `atlas_visualization/`. Checkboxes toggle individual regions and contours and `h` hides them.

## Licenses

The root `LICENSE` (**MIT License**) applies **only** to the original code written for this project. Third party code, atlas files, derived IXI demo files, and external tools/datasets keep their own terms.


### `lrp_repo/` (`Pytorch-LRP`) BSD 3-Clause License
Redistributed from [`moboehle/Pytorch-LRP`](https://github.com/moboehle/Pytorch-LRP) (Copyright 2019 Moritz Böhle) under the BSD 3-Clause License. The original notice and disclaimer are retained in `lrp_repo/license.txt`. No endorsement by the original authors is implied.

> Böhle, M., Eitel, F., Weygandt, M., & Ritter, K. (2019). *Layer-Wise Relevance Propagation for Explaining Deep Neural Network Decisions in MRI-Based Alzheimer's Disease Classification.* Front. Aging Neurosci. 11:194. https://doi.org/10.3389/fnagi.2019.00194

### Harvard-Oxford Subcortical Atlas CC BY-SA 4.0
`HarvardOxford-Subcortical.xml` and `HarvardOxford-sub-maxprob-thr0-2mm.nii.gz` are sourced from the Harvard-Oxford Subcortical Atlas (distributed via FSL; not owned by the University of Oxford) and included unmodified under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Any adapted versions must be shared under the same license with attribution and without additional restrictions.

### IXI Demo Heatmaps CC BY-SA 3.0
`atlas_visualization/warped_bet_IXI635-HH-2691-T1_lrp_heatmap_class0_beta0.npy` and `atlas_visualization/warped_bet_IXI635-HH-2691-T1_lrp_heatmap_class1_beta-1.npy` are derived from a T1w scan of the [IXI Dataset](https://brain-development.org/ixi-dataset/) (*Information eXtraction from Images*, EPSRC GR/S21533/02), modified via FSL preprocessing and 3D CNN-based LRP attribution mapping. Both files (and any screenshots derived from them) are licensed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) and are not covered by the MIT License.

### FSL 
Preprocessing used FSL (FMRIB Software Library, University of Oxford; [licensing](https://fsl.fmrib.ox.ac.uk/fsl/docs/license.html)). FSL is free for non-commercial research and educational use only; commercial use requires a license from Oxford University Innovation. No FSL code or binaries are included here.

### ADNI Data Use Agreement & Acknowledgments
No ADNI participant-level data, images, or model weights are included in this repository. Under the [ADNI Data Use Agreement](https://adni.loni.usc.edu), participant-level ADNI data must not be redistributed or submitted to public AI tools; to reproduce the experiments, register directly at `adni.loni.usc.edu`.

> Data used in the preparation of this project were obtained from the Alzheimer's Disease Neuroimaging Initiative (ADNI) database (`adni.loni.usc.edu`), funded by the National Institute on Aging (NIH Grant `U19AG024904`) and coordinated by Principal Investigator Michael W. Weiner, MD (grantee organization: Northern California Institute for Research and Education). ADNI investigators contributed to the design and implementation of ADNI and/or provided data, but did not participate in the analysis or writing of this project. A complete listing of ADNI investigators is available at: http://adni.loni.usc.edu/wp-content/uploads/how_to_apply/ADNI_Acknowledgement_List.pdf
