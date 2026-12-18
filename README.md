# StressMAE

Code for the paper **"StressMAE: A Self-Supervised Masked Autoencoder Framework for Stress Detection from Chest-Worn Physiological Signals"** (Milad Ghalejughi, Muhammad Nawaz, Zawar Hussain).

StressMAE is a masked autoencoder for the six signals of the chest-worn RespiBAN device in the WESAD dataset
(ECG, EDA, EMG, respiration, temperature, acceleration). It is trained in two stages and applied to a new person
with a label-free inference step:

1. **Stage 1, self-supervised pre-training.** Masked patch reconstruction (6 of 10 patches of 0.5 s) plus
   cross-modal masking (for half of the windows one sensor is hidden and must be rebuilt from the others).
   Five encoders are trained, each on the complete unlabelled recordings of the 12 subjects outside one group of three.
2. **Stage 2, supervised fine-tuning** on labelled 5 s windows of other subjects (baseline, stress, amusement).
3. **Inference for a new person, without any of its labels:** per-person score calibration, a consensus vote over
   k-means clusters of the person's own frozen embeddings, and Viterbi temporal decoding. The settings of this step
   are chosen on two validation subjects.

The main evaluation is strict leave-one-subject-out (LOSO): the test person is never used for pre-training,
fine-tuning or any model choice.

## Data

WESAD is not included (its licence does not allow redistribution). Download it from the dataset authors
(Schmidt et al., ICMI 2018) and set `WESAD_DIR` to the folder that contains `S2/S2.pkl`, ..., `S17/S17.pkl`.

## Installation

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt      # Windows: .venv\Scripts\pip install -r requirements.txt
```

The experiments of the paper were run on a CPU (8 cores) with Python 3.13, PyTorch 2.14 and scikit-learn 1.9.

## Reproducing the paper

Run the steps in this order from the repository folder (outputs go to `cache/` and `results/`):

```bash
export WESAD_DIR=/path/to/WESAD

# pre-processing (no labels are used for any fitted step)
python run_experiments.py cache        # single-lead ECG windows (used by the ECG-only ablation)
python make_hrv_cache.py               # handcrafted ECG features of every window (feature baselines)
python cache_multi.py                  # six chest signals at 100 Hz

# Stage 1: pre-training (5 encoders each)
python run_multi.py pretrain           # six-channel StressMAE
python run_experiments.py pretrain     # ECG-only StressMAE (ablation)

# Stage 2: strict LOSO fine-tuning
python run_multi.py loso               # StressMAE (2 seeds) and the same network without pre-training (seed 0)
python run_scratch_seed.py             # second seed of the network without pre-training
python run_ens.py                      # ECG-only StressMAE (3 seeds)
python run_multi.py lowlabel           # label efficiency (1, 5, 10, 25 % of the labels)

# same-person protocols (comparison with the literature only)
python run_multi.py cv --classes 3 --tag v2c3        # random 10-fold, 3 classes
python run_multi.py cv --classes 4 --tag v2c4        # random 10-fold, 4 classes (with meditation)
python run_multi.py cv --classes 3 --tag v2chrono3   # chronological: first 2/3 of each condition trains
python nonstrict_baselines.py

# strict evaluation of all models with the same label-free inference step, statistics, tables
python baselines_fair.py
python make_numbers_v2.py              # writes the tables and numbers used in the manuscript
```

`make_numbers_v2.py` writes into `PAPER_DIR` (default `../stressmae_extracted`); set `PAPER_DIR` to choose another folder.

## Files

| File | Content |
|---|---|
| `run_experiments.py` | ECG pre-processing, ECG-only StressMAE, common training utilities |
| `cache_multi.py` | filtering, down-sampling and per-subject standardization of the six chest signals |
| `run_multi.py` | six-channel StressMAE: pre-training, LOSO fine-tuning, label efficiency, same-person protocols |
| `postproc.py` | score calibration, moving average, Viterbi decoding |
| `select_eval.py` | validation-based choice of the inference settings, consensus vote |
| `baselines_fair.py` | strict comparison of all models with the identical pipeline, Wilcoxon tests with Holm correction |
| `nonstrict_baselines.py` | handcrafted-feature baselines in the same-person protocols |
| `run_ens.py`, `run_scratch_seed.py`, `make_hrv_cache.py` | ablations and baselines |
| `make_numbers_v2.py` | tables, figure and numbers of the manuscript |
| `results/` | per-subject result summaries (JSON) |

## Saved results

`results/` contains the per-subject summaries from which the tables of the manuscript are computed:

| Path | Content |
|---|---|
| `final_strict.json`, `final_strict_stats.json` | strict LOSO scores of all models and the Wilcoxon / Holm tests (written by `baselines_fair.py`) |
| `multi_lowlabel/` | label efficiency (written by `run_multi.py lowlabel`) |
| `multi_cv3_v2/`, `multi_cv4_v2/`, `multi_cv3_chrono_v2/`, `final_nonstrict_baselines.json` | same-person protocols |
| `encoders_multi/multi_group*.json`, `log_multi_pretrain*.txt` | pre-training loss curves and window counts |

Model weights, cached signals and per-window predictions (`*.pt`, `*.npz`) are not included; they are produced by the
commands above. `make_numbers_v2.py` additionally reads the cached signals (`cache/multi`) to report the recording
lengths and class distribution, so it needs the pre-processing step.

## Zero-shot tests on other datasets (Section 5.4)

These tests use a smaller StressMAE, because the other datasets do not have all six chest signals. Its inputs are the heart rate,
the beat-to-beat change and the skin conductance level at 4 Hz, standardized over each person's recording. Every 5 s piece gives one
heart token and one skin token; a transformer encoder (3 layers, width 96) sees 24 pieces (2 min). Pre-training reconstructs hidden
spans of 10 to 60 s and whole hidden sensors. Three encoders are pre-trained on unlabelled POPANE recordings and frozen; linear
read-outs on their outputs and one linear path on simple statistics are fitted on the labels of the training dataset only, and the
four scores are averaged (threshold 0.5).

The rules were written before any score was computed and contain the SHA-256 of the scripts used (the scripts here are those files,
unchanged):

| Rule | Test |
|---|---|
| `results/zs/prereg_zero_shot.txt`, `results/zs/prereg_zero_shot_final.txt` | trained on WESAD, tested once on 154 POPANE recordings of 152 people |
| `results/zs/prereg_pairs.txt`, `results/zs/prereg_pairs_repair.txt` | the 16 dataset-to-dataset comparisons with published results |
| `results/zs/prereg_pairs_new.txt` | one more comparison (PhysioNet stress sessions -> WESAD, Abu Owida et al. 2026), added 18 Dec 2026 |

### Data (not included)

Download each dataset from its authors and place it in `data_new/` with the folder names used by the scripts:
`popane` (POPANE, Behnke et al. 2022, CC BY 4.0), `stress_predict` (Stress-Predict, Iqbal et al. 2022), `timepatch`
(test windows shared by the TimePatch-SSL authors), `campanella` (Campanella et al. 2023), `affective_road` (AffectiveROAD,
El Haouij et al. 2018), `exam_stress` (Wearable Exam Stress Dataset, PhysioNet) and `swell` (SWELL-KW, Koldijk et al. 2014,
DANS doi 10.17026/dans-x55-69zp, fetched by `swell_fetch.py`) and `physio_stress/d.zip` (Wearable Device Dataset from Induced
Stress and Structured Exercise Sessions, Hongn et al., PhysioNet). WESAD (chest and wrist) is read from `WESAD_DIR` as above.
The person split of POPANE is included (`data_new/popane/people.json`).

### Commands

```bash
# POPANE test (trained on the WESAD labels)
python pop_prepare.py convert S1 S2 S3 S4 S5 S6     # POPANE signals (the split people.json is included)
python zs.py cache                                 # WESAD and POPANE windows (needs cache/multi from cache_multi.py)
python zs3_data.py build                           # heart rate, beat change and skin level at 4 Hz
#   encoders b1 (zs3.py pretrain), c1 and c2 (zs4.py pretrain); settings and loss curves: results/zs/pretrain_b1.txt, ..._c1.txt, ..._c2.txt
python zs_final.py dry                             # rehearsal on the development people
python zs_final.py final                           # the 154 test recordings, run once

# dataset-to-dataset comparisons (Table 9 and the comparisons named in the text)
python zp_data.py wesadw stresspredict campanella affective exam swell
python zp2_data.py affleft                         # AffectiveROAD, left wrist, whole recording
python zp_pretrain.py p1 && python zp_pretrain.py p2 && python zp_pretrain.py p3   # pre-trained on POPANE only
python zp_test.py run "W>SP 60" "W>SP 30" "SP>W 60" "SP>W 30" ...                 # every pair once
python zp2_repair.py data && python zp2_repair.py run                             # the four AffectiveROAD pairs
python zp2_data.py physio && python zp4_new.py data && python zp4_new.py run   # PhysioNet -> WESAD (Abu Owida et al.)
python zs_pairs_summary.py                         # results/zs/summary_pairs.txt
```

### Files

| File | Content |
|---|---|
| `zs.py`, `zs3_data.py`, `zs3.py`, `zs4.py`, `zs3_wide.py` | windows and inputs, the two encoder designs, read-outs |
| `zs_final.py`, `pop_prepare.py` | the POPANE test and the POPANE preparation |
| `zp_data.py`, `zp2_data.py`, `zp_labels.py`, `zp2_labels.py` | signals and labels of the other datasets, copied from the compared papers |
| `zp_pretrain.py`, `zp_test.py`, `zp2_repair.py`, `zp4_new.py`, `zs_pairs_summary.py` | encoders for the pairs, the pair tests, the summary |
| `zp_qc.py`, `zp_qc2.py`, `zp_qc_det.py` | choice of the wrist pulse-peak finder by agreement with the chest ECG heart rate (no stress labels) |
| `zp_why.py`, `zn_swell.py` | checks done after the tests (mean signals per class; SWELL-KW labels against the authors' table) |
| `swell_fetch.py`, `swell_fetch_b.py`, `swell_chain.py` | download and conversion of SWELL-KW |
| `results/zs/final_result.json`, `final_log.txt` | POPANE test result (AUROC 0.942, macro F1 0.752, means of the two studies) |
| `results/zs/pairs/*.json`, `pairs_*log.txt`, `summary_pairs.txt` | every pair; the AffectiveROAD pairs of the paper are the `*_left` files (the first runs used the right wrist and the drive only and were replaced, see `prereg_pairs_repair.txt`) |
| `results/zs/dev_log.txt`, `dry_result.json`, `pretrain_*.txt` | all tries on the development people, rehearsal, pre-training logs |

The result files also contain the other models computed in the same runs (pre-trained part only, no pre-training, logistic
regression, random forest, time in the recording only).
