# Model Card — Image2EEG

## Model details

| Item | Description |
| --- | --- |
| Model | Image2EEG: subject-specific visual EEG prediction |
| Release | Revised experimental pipeline and checkpoints (v1.0.0) |
| Authors | Jiaqi Yang, Hanchuan Peng and Baodan Bai |
| Associated manuscript | *Predicting Subject-Specific EEG Responses to Natural Visual Stimuli* |
| Task | Predict trial-averaged, visually evoked EEG responses from natural images |
| Architecture | FoveaBlur, frozen CLIP RN50, AdaLN Transformer decoder, dilated temporal convolutional refinement and channel-specific prediction heads |
| Framework | Python 3.10, PyTorch 2.4.1, torchvision 0.19.1 |
| Code license | Apache-2.0, subject to the third-party exceptions in [NOTICE](NOTICE) |
| Checkpoints | [GitHub Release v1.0.0](https://github.com/yangjiaqi0209-create/Image2eeg/releases/tag/v1.0.0) |

The brain encoder extends the Uncertainty-Aware Blur Prior (UBP) framework of Wu et al. (CVPR 2025). The EEG generator maps visual features to temporal EEG representations. Separate models are trained for individual participants.

## Intended use

Image2EEG is designed for research on visual neural encoding, stimulus-dependent EEG prediction and relationships between visual representations and neural dynamics. It can support investigations of synthetic neural signals, subject-specific modelling and potential data augmentation.

The model has not been validated for clinical diagnosis, treatment decisions, real-time BCI control or prediction for uncalibrated participants. Generated EEG is not a substitute for measured neural activity or independent experimental validation.

## Inputs and outputs

- **Input:** natural images, processed with FoveaBlur and frozen CLIP RN50 to produce 1,024-dimensional visual representations.
- **Output:** trial-averaged EEG predictions with 250 time samples (1 s at 250 Hz), using 63 coordinates for THINGS-EEG2 or 32 coordinates for Alljoined-1.6M.
- **Signal space:** primary predictions are in MVNN-whitened coordinates, not physical scalp voltages. Electrode-space analyses use inverse-whitening procedures described in the manuscript.
- **Participant selection:** the checkpoint and preprocessing configuration must correspond to the intended participant and dataset.

## Training and evaluation data

| Dataset | Participants | EEG coordinates | Source |
| --- | ---: | ---: | --- |
| THINGS-EEG2 | 10 | 63 | [Open Science Framework](https://osf.io/3jk45/) |
| Alljoined-1.6M | 20 | 32 | [Hugging Face](https://huggingface.co/datasets/Alljoined/Alljoined-1.6M) |

For THINGS-EEG2, the official training partition contains 16,540 images. The revised protocol reserves 740 images for validation and uses 15,800 for training. The 200 official test images belong to unseen concepts and are held out for final evaluation. The shared image split uses seed 2023. Training and test images were presented four and 80 times, respectively, and repeated responses were averaged at the image level.

Preprocessing includes epoching, baseline correction, resampling to 250 Hz and multivariate noise normalization (MVNN). Whitening parameters are estimated exclusively from training-image trials. The test partition is not used for checkpoint selection.

Alljoined-1.6M is evaluated using the buffered 20-participant protocol with 200 held-out test concepts. The framework is retrained independently for each participant, adapting the output dimensions to the 32-channel montage. This evaluates reproducibility across datasets and acquisition settings; it does not establish zero-shot transfer of a frozen THINGS-EEG2 model.

The datasets are distributed by their respective providers and are not bundled with this repository. Their original access conditions and licenses apply.

## Training procedure

The generator is optimized in two stages. Stage 1 combines temporal waveform, Fourier-amplitude, band-power and semantic-alignment objectives. Stage 2 replaces Fourier-amplitude and band-power losses with band-limited waveform correlation, retaining temporal and semantic objectives. A frozen UBP brain encoder supplies semantic features during generator training.

In the revised THINGS-EEG2 protocol, the brain encoder is selected by validation top-1 retrieval. Generator Stage 1 monitors validation loss. Stage 2 starts from the Stage 1 final checkpoint and monitors the validation semantic guard; the selected Stage 2 checkpoint is used for final testing.

Representative generator settings from the released sub-01 checkpoint parameter views:

| Setting | Stage 1 | Stage 2 |
| --- | ---: | ---: |
| Optimizer | AdamW | AdamW |
| Batch size | 64 | 64 |
| Learning rate | 1 × 10⁻⁴ | 1.5 × 10⁻⁵ |
| Weight decay | 1 × 10⁻⁵ | 1 × 10⁻⁵ |
| Early stopping patience | 15 | 8 |

The hidden dimension is 256, with four Transformer layers and temporal dilations of 1, 2, 4, 8 and 16. These reference settings are not substitutes for the actual participant- and dataset-specific configurations. See the [Stage 1 reference](configs/things_eeg2/generator_stage1_reference.json), [Stage 2 reference](configs/things_eeg2/generator_stage2_reference.json), [Alljoined encoder configuration](configs/alljoined/encoder_final.yaml) and [README](README.md).

## Evaluation and reported performance

Evaluation includes waveform errors and Pearson correlations, event-related potentials, spectral and band-power agreement, image-specific response analyses, independent EEG-to-image retrieval and representational similarity analysis (RSA). Participants are the statistical units of inference.

Selected results from the revised manuscript (participant mean ± SD):

| Metric | THINGS-EEG2 (n = 10) | Alljoined-1.6M (n = 20) |
| --- | ---: | ---: |
| Mean channel-wise waveform correlation | 0.313 ± 0.033 | 0.137 ± 0.059 |
| Mean band-power correlation | 0.687 ± 0.025 | 0.360 ± 0.116 |

On THINGS-EEG2, the independent-encoder matched-versus-mismatched cosine margin is 0.199 ± 0.015. Alljoined results additionally include whole-scalp log-PSD correlation of 0.951 ± 0.026 and pooled waveform correlation of 0.163 ± 0.079. Mean channel-wise waveform correlation is distinct from pooled correlation and grand-average ERP correlation.

The manuscript compares Image2EEG with a training-mean ERP baseline, CLIP+MLP and an adapted Gifford EEG encoder under shared partitions. These comparisons do not establish superiority on every metric. Architecture and loss ablations, participant-matching analyses, RSVP controls and independent representational analyses provide complementary evidence.

The 63-coordinate generator has approximately 9.16 million trainable parameters. The full pipeline, including frozen CLIP RN50, contains approximately 47.5 million parameters. Single-image inference latency on an NVIDIA GeForce RTX 4090 using FP32, batch size 1 and CUDA Graph was 2.191 ± 0.004 ms end to end and 1.117 ± 0.003 ms with precomputed visual features. These timings depend on the reported hardware and measurement protocol.

## Limitations and responsible use

- Predictions represent trial-averaged responses rather than the stochastic dynamics of individual EEG trials.
- Shared evoked activity contributes to waveform correlations; image-specific controls and representational metrics should also be considered.
- Prediction quality varies by participant, scalp region and frequency. Anterior coordinates and higher frequencies are more challenging.
- RSVP can introduce overlapping responses to successive stimuli.
- Participant-specific training is required in the reported protocol. Generalization to unseen participants, recording sessions, devices and natural viewing conditions remains to be established.
- The evaluated cohorts and stimulus sets do not establish population-wide representativeness.
- Synthetic responses should be identified as predictions. Downstream data augmentation and BCI applications require validation using independent recorded EEG.

## Access and reproduction

Follow the [README](README.md) to install dependencies, obtain the datasets, configure data paths and download the official weights from [Release v1.0.0](https://github.com/yangjiaqi0209-create/Image2eeg/releases/tag/v1.0.0). Example commands, from the repository root after configuring the data paths:

```bash
EEG_RUN_ROOT=results/reproductions/things_sub01 GPU=0 \
  bash scripts/train_things.sh 1

bash scripts/python.sh -m encoder.registry list
bash scripts/python.sh scripts/validate_revision.py --report /tmp/eeg_validation_new.json
```

Use new output directories for reproduction. Official checkpoints are published as release assets. Raw EEG, processed arrays and final figure inputs are not all bundled in Git. The associated manuscript provides a separate supplementary source-data workbook for figure values. The validation and figure-reproduction scripts have the scope documented in the README; they do not guarantee exact recreation of every historical plot.

## Citation and attribution

When using Image2EEG, cite the associated manuscript *Predicting Subject-Specific EEG Responses to Natural Visual Stimuli* (Yang, Peng and Bai), this repository and the relevant original dataset publications. See [NOTICE](NOTICE) for upstream code attribution and third-party terms. The Apache-2.0 code license does not supersede the separate licenses of external datasets, pretrained weights or third-party baseline implementations.
