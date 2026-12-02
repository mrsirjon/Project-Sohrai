"""Score one or two models on every evaluation set with the same scorer.

    python -m sohrai_asr.evaluate --config configs/e7_small_v3_rasa.yaml \
        --model v2=mrsirjon/sohrai-whisper-small-sat-v2 --model v3=runs/sohrai/best_model

Sets: test (main result, 30 unseen speakers), dev (used for checkpoint selection), valid_seen
(official valid set, speakers also in train) and, with Rasa, rasa_test.
With two models it adds a paired speaker-bootstrap of the difference (second minus first).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from .config import Config, hf_token
from .data import read_clip
from .metrics import paired_bootstrap, score_set, verdict
from .train import prepare_data


def transcribe(model, fe, tok, waves, cfg: Config, batch: int = 32) -> list[str]:
    import torch

    order = np.argsort([len(w) for w in waves])  # length-sorted batches: far less padding
    out = [None] * len(waves)
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        f = fe([waves[i] for i in idx], sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        with torch.inference_mode():
            ids = model.generate(f.input_features.cuda().half(), attention_mask=f.attention_mask.cuda(),
                                 language=cfg.language, task=cfg.task, num_beams=1, max_new_tokens=444)
        for k, i in enumerate(idx):
            out[i] = tok.decode(ids[k], skip_special_tokens=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", action="append", required=True, help="name=path_or_repo (give one or two)")
    args = ap.parse_args()

    import torch
    import transformers
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    cfg = Config.load(args.config)
    token = hf_token()
    man, rasa_test, _ = prepare_data(cfg, token)
    models = dict(m.split("=", 1) for m in args.model)
    dtype_kw = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"

    sets = ["test", "dev", "valid_seen"] + (["rasa_test"] if len(rasa_test) else [])
    data = {s: (rasa_test if s == "rasa_test" else man[man.split == s]) for s in sets}
    results, preds, hyps = [], [], {}
    for name, path in models.items():
        proc = WhisperProcessor.from_pretrained(path, token=token)
        model = WhisperForConditionalGeneration.from_pretrained(path, token=token, **{dtype_kw: torch.float16}).cuda().eval()
        model.generation_config.language, model.generation_config.task = cfg.language, cfg.task
        model.generation_config.forced_decoder_ids = None
        for s, d in data.items():
            t0 = time.time()
            waves = [read_clip(a, b, c) for a, b, c in zip(d.shard, d.offset, d.length)]
            h = transcribe(model, proc.feature_extractor, proc.tokenizer, waves, cfg)
            hyps[(name, s)] = h
            results += [dict(r, model=name) for r in score_set(s, d.text.tolist(), h, d.speaker.tolist(), cfg.seed)]
            preds.append(pd.DataFrame({"model": name, "set": s, "speaker": d.speaker, "reference": d.text, "prediction": h}))
            print(f"{name} {s}: {len(d):,} clips in {time.time() - t0:.0f}s")
        del model
        torch.cuda.empty_cache()

    res = pd.DataFrame(results)
    res.to_csv(cfg.work / "final_results.csv", index=False)
    # predictions contain gated IndicVoices transcripts: keep them private
    pd.concat(preds).to_csv(cfg.work / "final_predictions.csv", index=False, encoding="utf-8-sig")
    print(res[res.view == "norm+spelling-v1"].pivot_table(index="set", columns="model", values=["WER", "CER"]).round(1))

    if len(models) == 2:
        a, b = models
        paired = pd.DataFrame([paired_bootstrap(s, data[s].text, hyps[(a, s)], hyps[(b, s)], data[s].speaker,
                                                seed=cfg.seed) for s in sets])
        paired.to_csv(cfg.work / f"paired_{b}_vs_{a}.csv", index=False)
        print(paired.round(2).to_string(index=False))
        print(f"\nOn unseen speakers (test), {b} vs {a}:", verdict(paired.set_index("set").loc["test"].to_dict()))
    (cfg.work / "final_results.json").write_text(json.dumps(
        {"experiment": cfg.experiment, "models": models, "results": res.to_dict("records")},
        ensure_ascii=False, indent=2, default=float))


if __name__ == "__main__":
    main()
