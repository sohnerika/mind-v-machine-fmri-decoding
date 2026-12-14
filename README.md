# Mind vs. Machine: fMRI Decoding with CNNs and Bayesian Inference
 
<p align="center">
  <img src="assets/brain_scan.gif" alt="Animated brain scan with visual cortex activation" width="320">
</p>
Do artificial and biological vision systems process images in similar ways?
 
The human visual system processes what we see in a hierarchy: early regions respond to edges and colors, while later regions respond to whole objects and scenes. CNNs were inspired by this design and learn a similar layered sequence. Drawing on the efficient coding hypothesis, which builds on Claude Shannon's information theory, many researchers argue this is no coincidence: any system that efficiently encodes natural images may converge on a similar solution.
 
This project puts that idea to the test. Using fMRI scans from people viewing ~5,000 natural images (BOLD5000), we build **encoding models** that predict voxel-level brain activity from CNN features, then flip them into a **Bayesian decoder** that identifies which image a person was viewing from their brain activity alone.

**Poster:** [assets/poster_final.pdf](assets/poster_final.pdf)
 
---
 
## Research Questions
 
| # | Question | Approach |
|---|----------|----------|
| **RQ1** | Do early, middle, and deep CNN layers strictly correspond to early, middle, and late visual processing regions in the human brain? | Compare encoding accuracy of each CNN layer across each visual region of interest or ROI |
| **RQ2** | How much does adding an image prior help the Bayesian model pick the right image, compared to relying only on the predicted brain response? | Compare identification accuracy of likelihood-only vs. full posterior (likelihood × prior) decoding |
| **RQ3** | Which copula family best captures the non-linear dependency structure and tail behavior between CNN-based predictions and actual fMRI voxel responses? | Fit copulas to each voxel's predicted vs. actual responses and compare independence, Gaussian, and Student-t copulas by AIC and tail dependence |
 
---
 
## Pipeline Overview
 
```mermaid
flowchart LR
    A[Images] --> B[Pretrained CNN<br/>ResNet]
    B --> C[Features from 4 layers<br/>early to deep]
    C --> D[Regression model]
    E[fMRI voxel data] --> D
    D --> F[Predicted brain response]
    F --> G[Bayesian decoder]
    G --> H[Guess which image<br/>they were viewing]
```
 
**Step 1: Get CNN features.** We run each image through a pretrained ResNet-50 and extract features from all four of its layers, from early to deep. Each layer slides small learned filters, called kernels, across the image to produce feature maps. Early kernels detect edges and colors, while deeper ones combine these to detect textures, object parts, and whole objects. We average each layer's feature maps down to a 4x4 grid, which keeps coarse information about where things are in the image, and flatten it into one feature vector per image.
 
<p align="center">
  <img src="assets/resnet_architecture.svg" alt="ResNet-50 architecture with the early, middle, and deep layers used for feature extraction" width="700">
</p>

**Step 2: Predict brain activity.** A regression model learns how the CNN features relate to fMRI voxel activity in each brain region. We reduce each layer's features with PCA, fit a ridge regression for every voxel, and check how well it predicts brain responses for images it hasn't seen before.
 
**Step 3: Decode the image with Bayes.** Now we flip it. Given a brain scan, we score every candidate image by its likelihood (how well its predicted brain response matches the real scan) and its prior (how likely that image was to begin with), then pick the image with the best combined score.
 
**Step 4: Compare layers to brain regions.** We check which CNN layer best predicts each brain region. If CNNs really mirror the brain, early layers should match early regions and deep layers should match later regions. The figure shows the brain from two angles because some regions sit on the outside of the brain and others on the inside. The **lateral** view is the outer surface seen from the side, and the **medial** view is the inner surface you'd see if you split the brain down the middle. LOC and OPA appear mainly in the lateral view because they sit on the outer surface, while RSC and PPA appear in the medial view because they sit on the inner surface and underside. Early visual cortex shows up in both because it wraps around the back of the brain.
 
<p align="center">
  <img src="assets/cnn_layers_brain_regions.svg" alt="CNN layers mapped to expected brain regions: early to EVC, middle to LOC, deep to PPA, OPA, and RSC" width="900">
</p>

**Step 5: Copulas.** Regression captures the average relationship between predicted and actual brain activity, but not whether that relationship changes at the extremes. Using unseen images, we pair each voxel's predicted response with its actual response, rank-transform both so only how they move together is left, and test three hypotheses: no dependence at all (independence, the baseline), dependence without extra agreement at the extremes (Gaussian copula), and dependence with extra agreement at both extremes (Student-t copula). We pick the best-fitting one using AIC.
 
---
 
## Data
 
We use the **BOLD5000** dataset, where 4 participants viewed around 5,000 images (from SUN, COCO, and ImageNet) inside an fMRI scanner.
 
We focus on participant **CSI1** (15 sessions, 5,254 trials, 4,916 unique images) and use the Release 2.0 single-trial brain responses, estimated with GLMsingle, for five visual regions: early visual cortex (EarlyVis, labeled EVC in the figures), LOC, OPA, PPA, and RSC.
 
| Source | What's there |
|--------|--------------|
| [BOLD5000 website](https://bold5000-dataset.github.io/website/) | Overview, download links, and stimulus images |
| [Figshare (Release 2.0)](https://figshare.com/articles/dataset/BOLD5000_Release_2_0/14456124) | Updated, less noisy fMRI estimates (used in this project) |
| [Figshare (Release 1.0)](https://figshare.com/articles/BOLD5000/6459449) | Original release: ROI data, image labels, behavioral data |
| [OpenNeuro](https://openneuro.org/datasets/ds001499) | Raw fMRI data, event files (trial order), and ROI masks |
| [BOLD5000 paper](https://arxiv.org/abs/1809.01281) | Chang et al. (2019) |
 
### Getting the data
1. Download the stimulus images (`BOLD5000_Stimuli.zip`) from the [BOLD5000 download page](https://bold5000-dataset.github.io/website/download.html) and unzip them into `data/stimuli/`
2. Download `BOLD5000_GLMsingle_ROI_betas.zip` from Figshare Release 2.0 and unzip it into `data/fmri/roi_betas/`
3. Download CSI1's event files from OpenNeuro into `data/fmri/ds001499/`. These record which image was shown on each trial, in scan order:
```bash
aws s3 cp --no-sign-request s3://openneuro.org/ds001499/ data/fmri/ds001499 --recursive --exclude "*" --include "sub-CSI1/*events.tsv"
```
The raw data files are too big for GitHub, so they're not included in this repo.
 
### Running the pipeline
Install the packages with `pip install -r requirements.txt`, then run the scripts in `src/` in order, from the repo root:
 
| Step | Script | What it does |
|------|--------|--------------|
| 1 | `01_download_csi1_typed.sh` | Optional: downloads CSI1's whole-brain betas and image-name list from Figshare. The pipeline only needs the files in "Getting the data" |
| 2 | `02_build_trial_table_events.py` | Builds the trial table that maps each trial to its image and saves it to `data/CSI1_trials.csv` for the next step |
| 3 | `03_build_y.py` | Builds the brain response matrices. Combines hemispheres, z-scores each voxel within each session, and averages repeated images |
| 4 | `04_make_split.py` | Splits images into train (80%) and test (20%), stratified by image source, with 5 CV folds |
| 5 | `05_extract_features.py` | Extracts ResNet-50 features from all four layers |
| 6 | `06_fit_encoding.py` | Fits the encoding model (PCA + ridge regression per voxel) and scores it against each voxel's noise ceiling |
| 7 | `07_table2_bootstrap.py` | Bootstrap confidence intervals for the layer comparisons |
| 8 | `08_composite_model.py` | Builds one composite encoding model for decoding, using each voxel's best layer by CV score |
| 9 | `09_decode.py` | Bayesian image identification with a flat prior, treating voxels as independent (baseline) |
| 10 | `10_priors.py` | Compares the flat prior with a prior based on image source (RQ2) |
| 11 | `11_decode_covariance.py` | Decodes with the full voxel noise covariance, with shrinkage and temperature picked on the training images |
| 12 | `12_gaussian_prior.py` | Adds a Gaussian prior over CNN features, with its weight picked on the training images (RQ2) |
| 13 | `13_decoding_bootstrap.py` | Bootstrap confidence intervals for decoding accuracy |
| 14 | `14_single_layer_decoding.py` | Compares decoding with each single layer against the composite model |
| 15 | `15_decoding_figures.py` | Makes the Method 2 figures |
| 16 | `16_nc_cutoff_robustness.py` | Checks whether the Method 1 results depend on the noise ceiling cutoff |
| 17 | `17_encoding_figures.py` | Makes the Method 1 figures |
| 18 | `18_copulas.py` | Fits copulas to predicted vs. actual voxel responses (RQ3) |
| 19 | `19_mlp_encoder.py` | Trains a small neural network (MLP) on ridge's residuals for Layer 3, as a nonlinear comparison model (needs PyTorch) |
| 20 | `20_encoding_comparison.py` | Compares ridge and ridge + MLP on the test images before decoding (r / noise ceiling, R², RMSE, MAE) |
| 21 | `21_mlp_decoding.py` | Compares ridge and ridge + MLP after decoding, with the same decoder as `11_decode_covariance.py` |
 
Most scripts finish in seconds. `11_decode_covariance.py` and `14_single_layer_decoding.py` take a few minutes each and `12_gaussian_prior.py` about 1 minute, since they refit the ridge models on every CV fold. `18_copulas.py` takes about 2 minutes and `21_mlp_decoding.py` about 3 minutes.

`check_outputs.py` confirms the split, brain responses, encoding results, decoding results, copula results, and ridge vs. ridge + MLP comparison match our report. `inspect_roi_betas.py` is an optional look at the raw ROI data.
 
---
 
## Method 1 Findings: Encoding
 
### Results
- Deeper layers predict the higher visual regions much better. Layer 4 beats Layer 1 in LOC, OPA, PPA, and RSC by 0.15-0.21 in r / noise ceiling
- Early visual cortex shows no difference between Layer 1 and Layer 4, so the expected early-layer match doesn't appear. Layer 3 predicts it best
- The best layer for each region reaches 67-79% of the correlation a perfect model could reach, given fMRI noise

<p align="center">
  <img src="results/encoding/resnet50/figures/layer_profile.png" alt="Median r / noise ceiling by ResNet-50 layer for each ROI" width="440">
  <img src="results/encoding/resnet50/figures/layer_differences.png" alt="Paired layer differences in r / noise ceiling with 95% bootstrap CIs" width="440">
</p>

Running Method 1 also surfaced a few weaknesses in our analysis. Some are already fixed and the rest are planned for the next stage.
 
### Fixed
 
| Issue | What we found | Fix |
|-------|---------------|-----|
| Noise ceilings were too low | Total variance was estimated from only the 113 repeated images, which underestimated it and inflated scores (RSC was 0.906) | Responses are z-scored within each session, so total variance across all trials is exactly 1; we use that value, following Allen et al. (2022). RSC dropped to 0.790, and the best layer per region was unchanged |
| Confidence intervals were too narrow | Our first CIs resampled voxels, but neighboring voxels share signal and noise, so they aren't independent. This made the intervals 2-5x too narrow | Resample test images instead (`07_table2_bootstrap.py`). This showed PPA's Layer 3 advantage over Layer 4 is not reliable, so it's now treated as a tie |
| Results might depend on the noise ceiling cutoff | We drop voxels with a noise ceiling below 0.1, which was an arbitrary choice | Reran with cutoffs from 0.05 to 0.3 (`16_nc_cutoff_robustness.py`). The best layer per region holds from 0.1 to 0.3, and only OPA's tie flips to Layer 4 at 0.05 |
| Linear readout only | Ridge regression can only find linear relationships between features and voxels | Added a small neural network (MLP, one hidden layer of 512 units) trained on ridge's residuals for Layer 3 (`19_mlp_encoder.py`). It starts as exactly ridge and only keeps changes that help on held-out CV images. Before decoding, it raises median r / noise ceiling by only 0.002 (95% CI 0.001-0.008; `20_encoding_comparison.py`). After decoding, top-1 is 17.6% vs. 17.4% for ridge built from the same five fold models (17.3% in the single-layer table comes from ridge refit on all training images), a difference of +0.2 points (95% CI -0.8 to 1.1; `21_mlp_decoding.py`). So the linear readout already captures nearly everything these features predict |
 
### Next steps
 
| Issue | Why it matters | Plan |
|-------|----------------|------|
| No baseline | We can't tell if the layer pattern comes from ImageNet training or just the CNN's architecture | Repeat Method 1 with an untrained, random-weights ResNet-50 |
| Coarse feature pooling | Averaging each feature map to a 4x4 grid blurs fine spatial detail, which may hurt layer1 for early visual cortex | Try finer pooling for layer1 |
| PCA keeps different amounts of each layer | 1,000 components keep 97.6% of layer1's variance but only 74.4% of layer3's | Rerun with other numbers of components |
| Small leak in model selection | Standardization and PCA are fit on all training images, including the CV folds used to pick lambda | Fit them inside each CV fold. The test set is not affected |
| Noise ceiling uncertainty | Each voxel's noise is estimated from only 113 repeated images, so about 5-12% of voxels still score above their ceiling | Resample the repeated images to see how stable the ceiling is |
 
---
 
## Method 2 Findings: Bayesian Decoding

Given CSI1's brain response to a test image, the decoder scores all 983 test images by their posterior and picks the most likely one. Chance is 1 in 983 (0.1%).

### Results
- Treating voxels as independent, the decoder picks the right image 4.6% of the time, but it's badly overconfident: it puts 85% of the posterior on its top guess on average
- Neighboring voxels share noise, so the independent model counts the same evidence many times. Modeling the full noise covariance, estimated from held-out training residuals and shrunk toward the diagonal, raises top-1 accuracy to **16.0%** (95% CI 13.6-18.1%) and top-5 to 34.4%. The gain is +11.4 points (95% CI 9.1-13.7). With a temperature picked on the training images, the decoder's confidence (16.5%) now matches its accuracy
- **RQ2:** neither prior changes accuracy. The source prior comes out flat because the split is stratified by source, and a Gaussian prior over CNN features only hurts, so CV on the training images picks a weight of 0. Since every test image is the right answer exactly once, the true prior is flat, so a prior can only help by correcting errors in the encoding model
- Layer 3 alone decodes as well as the composite model (17.3% vs 16.0%, difference not significant), while layers 1, 2, and 4 are 10-13 points below Layer 3. This lines up with Method 1, where Layer 3 also predicted most regions best

<p align="center">
  <img src="results/decoding/resnet50/figures/topk_accuracy.png" alt="Top-k identification accuracy for the full-covariance and independent-voxel decoders vs chance" width="440">
  <img src="results/decoding/resnet50/figures/single_layer_top1.png" alt="Top-1 identification accuracy for each ResNet-50 layer and the composite model with 95% bootstrap CIs" width="440">
</p>

### Fixed

| Issue | What we found | Fix |
|-------|---------------|-----|
| Overconfident likelihood | Treating voxels as independent made the decoder 85% confident while right 4.6% of the time | Full noise covariance with shrinkage picked on the training images (`11_decode_covariance.py`) |
| Default shrinkage was too weak | Ledoit-Wolf picked almost no shrinkage (0.02), which only reached 5.5% top-1 | Pick the shrinkage by decoding accuracy on the training CV folds instead (best around 0.7) |
| Image prior couldn't change results | A prior based on image source gives every test image the same probability | Tried a Gaussian prior over CNN features that differs across images (`12_gaussian_prior.py`); it doesn't help either, for the reason above |

---

## RQ3 Findings: Copulas

For each of the 1,423 voxels and each of the 4 layers, we rank-transform the 983 pairs of predicted and actual test responses and compare the three hypotheses by AIC: independence, a Gaussian copula, and a Student-t copula.

| ROI | H1: Independence | H2: Gaussian | H3: Student-t |
|-----|------------------|--------------|---------------|
| EarlyVis | 4.2% | **83.6%** | 12.2% |
| LOC | 2.7% | **91.0%** | 6.3% |
| OPA | 1.8% | **94.2%** | 4.1% |
| PPA | 2.5% | **90.6%** | 6.9% |
| RSC | 0.4% | **93.6%** | 6.0% |

*Share of fits where each hypothesis has the lowest AIC, pooled across layers (each voxel is counted once per layer)*

- **The Gaussian copula wins in every region.** Independence is rejected almost everywhere, so the predictions carry real information about the brain responses. Most Student-t wins in the table are by less than 2 AIC points, which counts as a tie; the Student-t is better by more than 2 AIC points in only 2.2% of fits. This supports the Gaussian likelihood used in our Bayesian decoder
- **No tail dependence.** For the median voxel in LOC, OPA, PPA, and RSC, the fitted Student-t degrees of freedom reach the upper bound we allow (200), which makes it the same as a Gaussian. When a prediction is in its top or bottom 5%, the actual response is too in 8-11% of cases in these regions, a bit below the 11-13% a Gaussian copula predicts and well above the 5% expected under independence. This is consistent with ridge regression shrinking predictions toward the mean, so extreme responses are predicted less extremely
- **One exception in early visual cortex.** In EarlyVis, when a prediction is in its bottom 5%, the actual response is too 13.2% of the time, vs. 9.3% for the top 5%. The model agrees more closely with weak early visual responses than with strong ones. Gaussian and Student-t copulas are both symmetric, so neither can capture this asymmetry

---
 
## Repo Structure
 
```
mind-v-machine-fmri-decoding/
├── assets/          # Images and diagrams used in this README, and the final poster
├── data/            # BOLD5000 images and fMRI data (not tracked)
├── src/             # Feature extraction, models, and decoding code
├── results/         # Outputs (all except the ResNet features, which are too large for GitHub)
├── requirements.txt # Python packages
├── LICENSE
└── README.md
```
 
---
 
## Skills
Python, PyTorch, CNNs, regression, Bayesian inference, copulas, fMRI analysis, data visualization
 
## References
Allen, E. J., St-Yves, G., Wu, Y., Breedlove, J. L., Prince, J. S., Dowdle, L. T., Nau, M., Caron, B., Pestilli, F., Charest, I., Hutchinson, J. B., Naselaris, T., & Kay, K. (2022). A massive 7T fMRI dataset to bridge cognitive neuroscience and artificial intelligence. *Nature Neuroscience, 25*(1), 116-126.

Chang, N., Pyles, J. A., Marcus, A., Gupta, A., Tarr, M. J., & Aminoff, E. M. (2019). BOLD5000, a public fMRI dataset while viewing 5000 visual images. *Scientific Data, 6*, 49.
 
He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, 770-778.
 
Naselaris, T., Prenger, R. J., Kay, K. N., Oliver, M., & Gallant, J. L. (2009). Bayesian reconstruction of natural images from human brain activity. *Neuron, 63*(6), 902-915.
 
Prince, J. S., Charest, I., Kurzawski, J. W., Pyles, J. A., Tarr, M. J., & Kay, K. N. (2022). Improving the accuracy of single-trial fMRI response estimates using GLMsingle. *eLife, 11*, e77599.
