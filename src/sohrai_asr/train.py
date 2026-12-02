"""Fine-tune Whisper on Santali.

    python -m sohrai_asr.train --config configs/e7_small_v3_rasa.yaml --speed-test   # ~10 min: time and cost estimate
    python -m sohrai_asr.train --config configs/e7_small_v3_rasa.yaml                # full run (resumable)
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import time

import numpy as np
import pandas as pd

from .config import Config, hf_token
from .data import ClipDataset, Collator, fetch_audio, load_manifest, prepare_rasa
from .metrics import corpus_wer


def prepare_data(cfg: Config, token: str):
    """Manifest -> verified audio (+ Rasa). Returns (man, rasa_test, info). Shared with evaluate.py."""
    man, rep, fp, checks = load_manifest(cfg.manifest, cfg.data_report, cfg.expected_fingerprint_prefix)
    print(man.groupby("split").agg(clips=("text", "size"), speakers=("speaker", "nunique"),
                                   hours=("duration", lambda d: round(d.sum() / 3600, 2))).to_string())
    man = fetch_audio(man, rep, cfg.audio, token, cfg.prep_workers)
    info = {"manifest_fingerprint": fp, "data_source": f"{rep['repo']}@{rep['revision']}", "checks": checks}
    rasa_test = pd.DataFrame()
    if cfg.use_rasa:
        rasa_train, rasa_test, info["rasa"] = prepare_rasa(man, cfg.audio, token, cfg.rasa_repo, cfg.rasa_dir)
        man = pd.concat([man] + [rasa_train] * cfg.rasa_weight, ignore_index=True)
    return man, rasa_test, info


def load_model(cfg: Config, token: str):
    import torch
    import transformers
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    try:
        processor = WhisperProcessor.from_pretrained(cfg.base_model, token=token)
    except Exception:
        processor = WhisperProcessor.from_pretrained(cfg.processor_fallback)
    processor.tokenizer.set_prefix_tokens(language=cfg.language, task=cfg.task, predict_timestamps=False)
    dtype_kw = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
    model = WhisperForConditionalGeneration.from_pretrained(cfg.base_model, token=token, **{dtype_kw: torch.float32})
    model.config.apply_spec_augment, model.config.mask_time_prob = True, cfg.spec_augment_time_mask
    model.config.use_cache = False
    model.generation_config.language, model.generation_config.task = cfg.language, cfg.task
    model.generation_config.forced_decoder_ids = None
    return model, processor


def training_args(cfg: Config, out, bf16: bool, max_steps: int = -1, evaluate: bool = True):
    from transformers import Seq2SeqTrainingArguments

    kw = dict(output_dir=str(out), per_device_train_batch_size=cfg.per_device_batch,
              gradient_accumulation_steps=cfg.grad_accum, learning_rate=cfg.learning_rate,
              warmup_steps=cfg.warmup_steps, lr_scheduler_type="linear", num_train_epochs=cfg.epochs,
              max_steps=max_steps, bf16=bf16, fp16=not bf16, gradient_checkpointing=cfg.gradient_checkpointing,
              logging_steps=50, report_to="none", seed=cfg.seed, dataloader_num_workers=cfg.num_workers,
              dataloader_persistent_workers=cfg.num_workers > 0, remove_unused_columns=False,
              predict_with_generate=True, generation_max_length=448,
              per_device_eval_batch_size=cfg.per_device_batch, save_total_limit=2)
    if evaluate:
        kw.update(eval_strategy="steps", eval_steps=cfg.eval_every, save_strategy="steps", save_steps=cfg.eval_every,
                  load_best_model_at_end=True, metric_for_best_model="wer", greater_is_better=False)
    else:
        kw.update(eval_strategy="no", save_strategy="no")
    return Seq2SeqTrainingArguments(**kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--speed-test", action="store_true", help="time a short run and print the full-run estimate")
    args = ap.parse_args()

    import torch
    from transformers import Seq2SeqTrainer, set_seed

    cfg = Config.load(args.config)
    token = hf_token()
    if not token:
        raise SystemExit("Set HF_TOKEN (read access to ai4bharat/IndicVoices) or run `hf auth login`.")
    set_seed(cfg.seed)
    bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())

    man, rasa_test, info = prepare_data(cfg, token)
    model, processor = load_model(cfg, token)
    tok, fe = processor.tokenizer, processor.feature_extractor

    # Whisper's decoder holds 448 tokens including the prompt: drop the few longer training labels.
    tr = man.index[man.split == "train"]
    lengths = pd.Series(tok(man.loc[tr, "text"].astype(str).tolist()).input_ids, index=tr).map(len)
    too_long = lengths.index[lengths > cfg.max_label_tokens]
    print(f"dropping {len(too_long)} training clips with labels over {cfg.max_label_tokens} tokens")
    man = man.drop(index=too_long)

    rng = np.random.default_rng(cfg.seed)
    dev = man[man.split == "dev"].reset_index(drop=True)
    dev_sub = dev.iloc[np.sort(rng.choice(len(dev), size=min(cfg.dev_eval_clips, len(dev)), replace=False))]
    train_ds = ClipDataset(man[man.split == "train"].sample(frac=1, random_state=cfg.seed), fe, tok)
    dev_ds = ClipDataset(dev_sub, fe, tok)
    collator = Collator(model.config.decoder_start_token_id)

    def compute_metrics(pred):
        ids = np.where(pred.predictions < 0, tok.pad_token_id, pred.predictions)
        lab = np.where(pred.label_ids == -100, tok.pad_token_id, pred.label_ids)
        return {"wer": corpus_wer(tok.batch_decode(lab, skip_special_tokens=True),
                                  tok.batch_decode(ids, skip_special_tokens=True))}

    if args.speed_test:
        st = Seq2SeqTrainer(model=model, args=training_args(cfg, cfg.work / "speedtest", bf16, cfg.speed_test_steps, False),
                            train_dataset=train_ds, data_collator=collator)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        st.train()
        dt = time.time() - t0
        steps = math.ceil(len(train_ds) / (cfg.per_device_batch * cfg.grad_accum)) * cfg.epochs
        hours = steps * dt / cfg.speed_test_steps / 3600
        est = {"clips_per_second": round(cfg.speed_test_steps * cfg.per_device_batch * cfg.grad_accum / dt, 1),
               "peak_gpu_mem_gib": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 1),
               "total_steps": int(steps), "train_hours": round(hours, 1),
               "estimated_cost_usd": round(hours * cfg.price_per_hour, 2)}
        (cfg.work / "speed_test.json").write_text(json.dumps(est, indent=2))
        print(json.dumps(est, indent=2))
        shutil.rmtree(cfg.work / "speedtest", ignore_errors=True)
        return

    ckpt = cfg.work / "checkpoints"
    trainer = Seq2SeqTrainer(model=model, args=training_args(cfg, ckpt, bf16), train_dataset=train_ds,
                             eval_dataset=dev_ds, data_collator=collator, compute_metrics=compute_metrics,
                             processing_class=processor)
    resume = any(ckpt.glob("checkpoint-*"))
    print("Resuming from last checkpoint" if resume else "Starting fresh")
    t0 = time.time()
    trainer.train(resume_from_checkpoint=True if resume else None)
    best = cfg.work / "best_model"
    trainer.save_model(best)
    processor.save_pretrained(best)
    s = trainer.state
    (cfg.work / "train_log.json").write_text(json.dumps(
        {"experiment": cfg.experiment, **info, "log_history": s.log_history,
         "best_checkpoint": s.best_model_checkpoint, "best_dev_subset_wer": s.best_metric,
         "hours": round((time.time() - t0) / 3600, 2)}, ensure_ascii=False, indent=2, default=str))
    print("Best checkpoint:", s.best_model_checkpoint, "| dev-subset WER:", s.best_metric)

    if cfg.push_to_hub_repo:  # always a new, private repo; Config.load refuses the base model's repo
        from huggingface_hub import create_repo, upload_folder

        create_repo(cfg.push_to_hub_repo, private=True, exist_ok=True, token=token)
        upload_folder(repo_id=cfg.push_to_hub_repo, folder_path=str(best), token=token)
        print("Pushed (private):", cfg.push_to_hub_repo)


if __name__ == "__main__":
    main()
