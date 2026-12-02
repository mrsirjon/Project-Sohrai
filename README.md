# Santali speech recognition with Whisper

Fine-tuning OpenAI Whisper to transcribe **Santali** (ISO 639-3 `sat`) in **Ol Chiki** script. Santali has about
7 million speakers across India, Bangladesh and Nepal, but very little speech technology. Whisper has no Santali
language token, so the model has to learn the script and language through fine-tuning.

This repo holds the training and evaluation code behind the speech-recognition part of
[Sohr.ai](https://sohr.ai), an open Santali language-technology project. Most of the effort went into
**the evaluation**: frozen, fingerprinted data splits; verification that train and test share no speakers or
sentences; and confidence intervals that resample speakers rather than clips.

## Results

Word error rate (WER, %) on the `norm+spelling-v1` view, with 95 % speaker-bootstrap intervals.
**`test` is the main result: 6,460 clips from 30 speakers who never appear in training.**

| Model | Training data | `test` WER | `test` CER | `dev` WER | `rasa_test` WER |
|---|---|---|---|---|---|
| Whisper small (E5, "v2") | IndicVoices 312 h + IndicTTS 16 h | 30.9 [27.9, 34.1] | 10.3 | 31.4 | 38.2 |
| Whisper small (E7, "v3") | v2 + Rasa 44 h, 1 epoch | 30.6 [27.6, 33.9] | 10.2 | 31.2 | 29.0 |
| **Whisper large-v3 (E6)** | IndicVoices 312 h | **27.8 [25.2, 30.5]** | **8.8** | **28.6** | — |

**Does adding studio speech help? (E7 vs E5, paired on the same clips)**

| Set | WER v2 | WER v3 | v3 − v2 | 95 % paired interval |
|---|---|---|---|---|
| `test` (unseen speakers) | 30.89 | 30.59 | −0.30 | [−0.49, −0.12] |
| `dev` | 31.38 | 31.22 | −0.16 | [−0.34, +0.03] |
| `valid_seen` | 33.20 | 32.80 | −0.40 | [−0.72, −0.09] |
| `rasa_test` | 38.16 | 28.96 | −9.20 | [−10.62, −7.73] |

What this shows:
- Adding 44 h of clean studio speech from 2 voices gives a **small but reliable** gain on unseen conversational
  speakers (−0.3 WER; the whole interval is below zero). The large `rasa_test` gain is in-domain: those two voices
  were in v3's training data, so it is not evidence of generalisation.
- Model size helps more than this extra data: large-v3 is about 3 WER points better than small on the same data.
  It costs about 9 GPU-hours on an H100, against 1.5 h on an RTX 4090 for E7.
- Earlier, on a 46-clip pilot set (`E0_test`), the first Santali Whisper model scored 73.8 % WER. The v2 recipe
  brought that to 34.4 % on the same clips (`results/e5_small_v2/final_results.csv`).

All result files are in [`results/`](results/). Per-clip predictions are not included because they contain
IndicVoices transcripts, which are released under gated terms.

## Data and leakage control

| Split | Clips | Speakers | Hours | Role |
|---|---|---|---|---|
| train | 187,817 | 803 | 311.6 | training |
| dev | 6,399 | 30 | 10.9 | checkpoint selection |
| test | 6,460 | 30 | 11.0 | **held-out speakers, reported** |
| valid_seen | 2,304 | 289 | 3.6 | official IndicVoices valid set (speakers also in train) |

- **Source:** [`ai4bharat/IndicVoices`](https://huggingface.co/datasets/ai4bharat/IndicVoices) (Santali config),
  pinned to revision `c96f9088`. The manifest is frozen, and every run re-checks its SHA-256 fingerprint
  (`7d897a1d…`) before training.
- **Filters:** 0.5–30 s clips, at least 95 % Ol Chiki characters in the transcript, at most 440 label tokens,
  annotation tags removed, exact in-split duplicates dropped ([`results/data_report.json`](results/data_report.json)).
- **Leak checks, all zero:** no speaker is shared between train, dev and test, and no dev/test/valid_seen utterance
  is repeated by the same speaker in train. For Rasa, any sentence that equals or shares a **6-word sequence** with
  an evaluation sentence is dropped. Rasa's own test split is never used for training.
- **Audio verification:** every clip fetched from the Hub must match the manifest's hashed speaker ID, and its
  duration must agree to within 0.1 s. A mismatch stops the run instead of training on misaligned audio.

## Scoring

Three views, so that a formatting difference is never counted as a recognition error:
`raw` (Unicode NFC, collapsed spaces), `norm` (no punctuation or zero-width characters), and `norm+spelling-v1`
(12 word-level rules for common Ol Chiki spelling variants, e.g. ᱟᱰᱤ → ᱟᱹᱰᱤ). WER is pooled over the corpus.
Intervals come from 2,000 bootstrap resamples of **speakers**, because clips from one speaker are correlated.
Model comparisons use a paired bootstrap on identical clips (`src/sohrai_asr/metrics.py`).

## Training recipe (E7)

Continue from v2 with a learning rate of 5e-6 (half the original), 300 warmup steps, effective batch 64 (16 × 4
accumulation), 1 epoch, bf16, and SpecAugment time masking at 5 %. Dev WER is checked every 1,000 steps on a fixed
1,000-clip subset, and the best checkpoint is kept. Audio is stored as 16-bit shards that are memory-mapped, and
log-mel features are computed in the data-loader workers. RAM use stays flat for about 360 h of speech, and an
RTX 4090 sustains about 50 clips/s.

## Usage

```bash
pip install -e ".[test]"
export HF_TOKEN=...            # read access; accept the IndicVoices and Rasa terms on huggingface.co first
# inputs/manifest_v1.parquet + inputs/data_report.json: the frozen manifest from the preprocessing step

python -m sohrai_asr.train --config configs/e7_small_v3_rasa.yaml --speed-test   # ~10 min: time and cost estimate
python -m sohrai_asr.train --config configs/e7_small_v3_rasa.yaml                # full run, resumable
python -m sohrai_asr.evaluate --config configs/e7_small_v3_rasa.yaml \
    --model v2=<v2 checkpoint> --model v3=runs/sohrai/best_model
pytest                                                                           # text and metric unit tests
```

Fetching the IndicVoices audio takes about 36 GB of disk and roughly an hour. The original experiment notebook
(Kaggle/Vast.ai) is in [`notebooks/`](notebooks/) with its outputs cleared.

## Repository layout

```
src/sohrai_asr/
  text.py       Ol Chiki normalisation, spelling-v1 rules, script detection
  metrics.py    WER/CER, S/D/I alignment, speaker bootstrap, paired bootstrap
  data.py       manifest checks, verified audio fetch, Rasa prep + leak filter, dataset/collator
  train.py      fine-tuning (speed test, resumable training, private Hub push)
  evaluate.py   multi-model evaluation on every set
configs/        E5, E6, E7 recipes
results/        metrics, paired comparisons, training logs, data report
tests/          unit tests (CPU, no data needed)
```

## Citation and licences

Code: MIT, © 2026 Sirjon Murmu. Data: IndicVoices and Rasa (AI4Bharat) under their own terms; Rasa is CC-BY-4.0.
Base models: OpenAI Whisper (MIT).
