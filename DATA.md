# Datasets

The study uses three public breast ultrasound datasets. No image is distributed in this repository. Download each dataset from its source and cite it as requested.

Checked on 2026-12-28 from the pages listed below.

| Dataset | Used for | Source and DOI | Licence stated there | Citation requested |
|---|---|---|---|---|
| Curated BUSI (450 images: 64 normal, 222 benign, 164 malignant) | Training and testing (5 folds) | Zenodo, version 1.0, published 16 March 2026. DOI [10.5281/zenodo.19047974](https://doi.org/10.5281/zenodo.19047974) | Creative Commons Attribution 4.0 International (licence field of the record) | Aumente-Maestro C, Díez J, Remeseiro B. Curated BUSI dataset (2026), and the paper: A multi-task framework for breast cancer segmentation and classification in ultrasound imaging, Comput Methods Programs Biomed 260:108540 (2025), DOI 10.1016/j.cmpb.2024.108540 |
| BUSI (original, 780 images) | Source of the curated release | Al-Dhabyani W, Gomaa M, Khaled H, Fahmy A. Dataset of breast ultrasound images. Data in Brief 28:104863 (2020). DOI 10.1016/j.dib.2019.104863. Data page: https://scholar.cu.edu.eg/?q=afahmy/pages/dataset | The article is open access under CC BY 4.0. The data page itself could not be read (it showed a verification page), so its terms were not checked | The article above |
| BUS-BRA (1,875 images, 1,064 patients) | Training and testing (official patient-disjoint folds) | Zenodo, version 1.0. DOI [10.5281/zenodo.8231412](https://doi.org/10.5281/zenodo.8231412) | Creative Commons Attribution 4.0 International (licence field of the record). The record states that PEB/COPPE-UFRJ holds the copyright and is the principal distributor | Gómez-Flores W, Gregorio-Calas MJ, Coelho de Albuquerque Pereira W. BUS-BRA: a breast ultrasound dataset for assessing computer-aided diagnosis systems. Med Phys 51:3110-3123 (2024). DOI 10.1002/mp.16812 |
| BUS-UCLM (683 images, 38 patients: 174 benign, 90 malignant, 419 normal) | External test of the BUSI-trained U-Nets only | Mendeley Data, version 3, published 27 January 2025. DOI [10.17632/7fvgj4jsp7.3](https://doi.org/10.17632/7fvgj4jsp7.3) | CC BY 4.0 (licence field of the record) | The record gives no citation request and links no paper. The manuscript also cites a Scientific Data article (Vallez et al., 2025, DOI 10.1038/s41597-025-04562-3). The DOI resolves, but its page could not be read at the time of checking, so title and authors are not yet verified |

Reuse and redistribution: CC BY 4.0 allows copying, redistribution and adaptation, including in publications, if attribution is given, the licence is linked and changes are stated. The figures of the paper show images of Curated BUSI and BUS-BRA with overlays and resizing only. This is a reading of the licence field, not legal advice. The upstream terms of the original BUSI data page were not verified.

Known issue: the Curated BUSI Zenodo record gives the DOI of the original BUSI article as 10.1016/j.dib.2023.109247. The correct DOI is 10.1016/j.dib.2019.104863.

## Expected folder layout

The scripts read the datasets from folders under one project root (`PROJ`, default `/dist_home/siju/AFS`):

* `Curated BUSI/` with the images and masks as released.
* `BUS-BRA/` built from the Zenodo archive with `experiments/jobs/BRA/convert_BRA.py`. It writes `images/`, `masks/` and `folds.csv` (official fold, patient group, pathology, device).
* `BUS-UCLM/` built with `experiments/code_AB/transform_BUS.py` and `experiments/code_AB/label.py` from the downloaded archive.

Splits are generated from the split seed (0) by the code. Near-duplicate images of BUSI are grouped with a 256-bit difference hash and a Hamming distance of at most 32 before the stratified group split.
