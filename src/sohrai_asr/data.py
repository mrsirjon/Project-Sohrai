"""Data: manifest verification, verified audio fetch, Rasa preparation, and the training dataset.

Audio is stored as one flat 16 kHz / 16-bit shard per source Parquet file and memory-mapped at
training time, so RAM stays flat for ~360 h of speech.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from .text import clean_training_text, ngrams, olchiki_share

SR = 16000


# ---------------------------------------------------------------- manifest
def manifest_fingerprint(man: pd.DataFrame) -> str:
    rows = man.sort_values(["split", "source_file", "row_in_file"]).itertuples()
    return hashlib.sha256("\n".join(f"{r.split}|{r.source_file}|{r.row_in_file}|{r.text}" for r in rows)
                          .encode()).hexdigest()


def load_manifest(manifest: str | Path, report: str | Path, expected_prefix: str):
    """Load the frozen manifest and re-run the leak checks. Raises if any check fails."""
    man = pd.read_parquet(manifest)
    rep = json.loads(Path(report).read_text(encoding="utf-8"))
    fp = manifest_fingerprint(man)
    spk = {s: set(g["speaker"]) for s, g in man.groupby("split")}
    train = man.split == "train"
    train_pairs = set(zip(man.loc[train, "speaker"], man.loc[train, "text"]))
    checks = {
        "fingerprint_matches_report": fp.startswith(expected_prefix) and fp == rep["manifest_fingerprint"],
        "splits": sorted(spk) == ["dev", "test", "train", "valid_seen"],
        "train_dev_test_speaker_disjoint": not (spk["train"] & spk["dev"]) and not (spk["train"] & spk["test"])
                                           and not (spk["dev"] & spk["test"]),
        "no_eval_utterance_repeated_in_train": not any(
            (s, t) in train_pairs for s, t in zip(man.loc[~train, "speaker"], man.loc[~train, "text"])),
    }
    if not all(checks.values()):
        raise RuntimeError(f"Manifest checks failed, do not train on it: {checks}")
    return man, rep, fp, checks


# ---------------------------------------------------------------- IndicVoices audio
def _speaker_hash(v) -> str:
    return hashlib.sha256(("indicvoices-r|" + str(v)).encode()).hexdigest()[:24]


def _to_pcm16(blob: bytes) -> np.ndarray:
    import soundfile as sf
    import soxr

    wav, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != SR:
        wav = soxr.resample(wav, sr, SR, quality="HQ")
    return np.clip(np.rint(wav * 32767), -32768, 32767).astype("<i2")


def fetch_audio(man: pd.DataFrame, rep: dict, audio_dir: Path, token: str, workers: int = 8) -> pd.DataFrame:
    """Download only the manifest's rows, verify every clip, write one int16 shard per source file.

    Each clip must match the manifest's (hashed) speaker ID and its duration to within 0.1 s;
    any mismatch fails that file instead of silently training on wrong audio. Resumable.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    out, dl = audio_dir / "audio16k", audio_dir / "downloads"
    out.mkdir(parents=True, exist_ok=True)
    dl.mkdir(exist_ok=True)
    spk_col = rep["columns"]["speaker"]

    def one(source_file, rows, speakers, durations):
        stem = Path(source_file).stem
        if (out / f"{stem}.json").exists():
            return stem, "cached", 0
        local = hf_hub_download(rep["repo"], source_file, repo_type="dataset", revision=rep["revision"],
                                token=token, local_dir=dl)
        pf = pq.ParquetFile(local)
        audio_col = next(f.name for f in pf.schema_arrow if f.name.startswith("audio"))
        tab = pf.read(columns=[audio_col, spk_col])
        chunks, index, offset, bad = [], [], 0, []
        for r, spk_expected, dur_expected in zip(rows, speakers, durations):
            if _speaker_hash(tab.column(spk_col)[int(r)].as_py()) != spk_expected:
                bad.append((int(r), "speaker mismatch"))
                continue
            cell = tab.column(audio_col)[int(r)].as_py()
            pcm = _to_pcm16(cell.get("bytes") if isinstance(cell, dict) else cell)
            if abs(len(pcm) / SR - dur_expected) > 0.1:
                bad.append((int(r), f"duration {len(pcm) / SR:.2f}s vs {dur_expected:.2f}s"))
                continue
            chunks.append(pcm)
            index.append((int(r), offset, len(pcm)))
            offset += len(pcm)
        if bad:
            raise RuntimeError(f"{source_file}: {len(bad)} clips failed verification, e.g. {bad[:3]}")
        np.concatenate(chunks).tofile(out / f"{stem}.int16")
        (out / f"{stem}.json").write_text(json.dumps({"source_file": source_file, "index": index}))
        os.remove(local)
        return stem, "fetched", len(index)

    groups = {f: g.sort_values("row_in_file") for f, g in man.groupby("source_file")}
    t0, failures = time.time(), []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, f, g.row_in_file.tolist(), g.speaker.tolist(), g.duration.tolist()): f
                for f, g in groups.items()}
        for fut in as_completed(futs):
            try:
                stem, status, n = fut.result()
                print(f"  {stem}: {status} {n:,} clips ({time.time() - t0:.0f}s)")
            except Exception as exc:  # report all failures, finished files are kept
                failures.append((futs[fut], repr(exc)))
                print("  FAILED", futs[fut], repr(exc)[:300])
    if failures:
        raise RuntimeError(f"{len(failures)} files failed; run again (finished files are kept).")

    loc = {}
    for j in out.glob("*.json"):
        meta = json.loads(j.read_text())
        shard = str(out / (Path(meta["source_file"]).stem + ".int16"))
        for r, off, n in meta["index"]:
            loc[(meta["source_file"], r)] = (shard, off, n)
    man = man.copy()
    man["shard"], man["offset"], man["length"] = zip(*[loc[(f, r)] for f, r in zip(man.source_file, man.row_in_file)])
    return man


# ---------------------------------------------------------------- Rasa (extra training data)
def prepare_rasa(man: pd.DataFrame, audio_dir: Path, token: str, repo: str = "ai4bharat/Rasa",
                 subdir: str = "Santali", workers: int = 4) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Download Rasa Santali (pinned revision), clean it, remove evaluation-text leaks, shard it.

    Returns (rasa_train, rasa_test, summary). Rasa's own test files are never trained on.
    Leak rule: drop any sentence equal to, or sharing a 6-word sequence with, a dev/test/valid_seen sentence.
    """
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=token)
    revision = api.dataset_info(repo, token=token).sha
    files = sorted(f for f in api.list_repo_files(repo, repo_type="dataset", revision=revision)
                   if f.lower().startswith(subdir.lower() + "/") and f.endswith(".parquet"))
    if not files:
        raise RuntimeError(f"No parquet files under {subdir}/ in {repo} (accept the dataset terms on huggingface.co)")

    eval_clean = [clean_training_text(t) for t in man.loc[man.split != "train", "text"]]
    eval_sent = set(eval_clean)
    eval_6 = set().union(*(ngrams(s.split()) for s in eval_clean))
    out, dl = audio_dir / "audio16k_rasa", audio_dir / "downloads"
    out.mkdir(parents=True, exist_ok=True)
    dl.mkdir(exist_ok=True)

    def one(f):
        tag = hashlib.sha1(f.encode()).hexdigest()[:10]
        idx_f = out / f"{tag}.json"
        if idx_f.exists():
            return json.loads(idx_f.read_text(encoding="utf-8"))
        split = "rasa_test" if any(p.lower().startswith("test") for p in Path(f).parts) else "train"
        local = hf_hub_download(repo, f, repo_type="dataset", revision=revision, token=token, local_dir=dl)
        schema = pq.ParquetFile(local).schema_arrow
        tab = pq.read_table(local).to_pandas()
        audio_col = next(n for n in schema.names if "bytes" in str(schema.field(n).type))
        str_cols = [n for n in schema.names if str(schema.field(n).type) in ("string", "large_string")]

        def oc(n):
            v = [x for x in tab[n].head(50) if isinstance(x, str)]
            return sum(olchiki_share(x) for x in v) / len(v) if v else 0.0

        text_col = max(str_cols, key=oc)
        g_col = next((n for n in tab.columns if "gender" in n.lower()), None)
        chunks, rows, off, st = [], [], 0, Counter()
        for rec in tab.to_dict("records"):
            text = clean_training_text(rec[text_col]) if isinstance(rec[text_col], str) else ""
            if not text or olchiki_share(text) < 0.95:
                st["not_olchiki"] += 1
                continue
            if text in eval_sent or ngrams(text.split()) & eval_6:
                st["leak_eval_text"] += 1
                continue
            a = rec[audio_col]
            pcm = _to_pcm16(a.get("bytes") if isinstance(a, dict) else a)
            if len(pcm) / SR > 30:
                st["over_30s"] += 1
                continue
            spk = f"rasa_{rec[g_col] if g_col else 'unknown'}"
            rows.append([spk, text, round(len(pcm) / SR, 3), off, len(pcm)])
            chunks.append(pcm)
            off += len(pcm)
            st["kept"] += 1
        if chunks:
            np.concatenate(chunks).tofile(out / f"{tag}.int16")
        info = {"split": split, "file": f, "shard": str(out / f"{tag}.int16"), "rows": rows, **st}
        idx_f.write_text(json.dumps(info, ensure_ascii=False))
        os.remove(local)
        return info

    with ThreadPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(one, files))

    recs = [dict(split=p["split"], source_file=f"rasa/{Path(p['file']).name}", row_in_file=-1, speaker=s, text=t,
                 duration=d, shard=p["shard"], offset=o, length=n)
            for p in parts for s, t, d, o, n in p["rows"]]
    ext = pd.DataFrame(recs)
    if set(ext.speaker) & set(man.loc[man.split != "train", "speaker"]):
        raise RuntimeError("A Rasa speaker id collides with an evaluation speaker")
    rasa_test = ext[ext.split == "rasa_test"]
    rasa_train = ext[(ext.split == "train") & ~ext.text.isin(set(rasa_test.text))]
    summary = {"source": f"{repo} ({subdir}, CC-BY-4.0)", "revision": revision, "files": len(files),
               "train_clips": len(rasa_train), "train_hours": round(rasa_train.duration.sum() / 3600, 2),
               "test_clips": len(rasa_test), "test_hours": round(rasa_test.duration.sum() / 3600, 2),
               "dropped": {k: int(sum(p.get(k, 0) for p in parts)) for k in ("not_olchiki", "leak_eval_text", "over_30s")}}
    return rasa_train, rasa_test, summary


# ---------------------------------------------------------------- training dataset
def read_clip(shard: str, offset: int, length: int) -> np.ndarray:
    return np.memmap(shard, dtype="<i2", mode="r")[offset:offset + length].astype(np.float32) / 32768.0


class ClipDataset:
    """Memory-mapped clips -> Whisper log-mel features + label ids, computed in the loader workers."""

    def __init__(self, df: pd.DataFrame, feature_extractor, tokenizer):
        self.shard, self.off, self.n = df["shard"].tolist(), df["offset"].tolist(), df["length"].tolist()
        self.text = df["text"].tolist()
        self.fe, self.tok, self._mm = feature_extractor, tokenizer, {}

    def __len__(self):
        return len(self.text)

    def __getitem__(self, i):
        mm = self._mm.get(self.shard[i])
        if mm is None:
            mm = self._mm[self.shard[i]] = np.memmap(self.shard[i], dtype="<i2", mode="r")
        wav = mm[self.off[i]:self.off[i] + self.n[i]].astype(np.float32) / 32768.0
        return {"input_features": self.fe(wav, sampling_rate=SR).input_features[0],
                "labels": self.tok(self.text[i]).input_ids}


class Collator:
    """Pads labels with -100 and drops <|startoftranscript|>, which the model prepends itself."""

    def __init__(self, decoder_start_token_id: int):
        self.start_id = decoder_start_token_id

    def __call__(self, batch):
        import torch

        feats = torch.tensor(np.stack([b["input_features"] for b in batch]))
        L = max(len(b["labels"]) for b in batch)
        labels = torch.full((len(batch), L), -100, dtype=torch.long)
        for k, b in enumerate(batch):
            labels[k, :len(b["labels"])] = torch.tensor(b["labels"])
        if (labels[:, 0] == self.start_id).all():
            labels = labels[:, 1:]
        return {"input_features": feats, "labels": labels}
