import pytest

from sohrai_asr.metrics import corpus_wer, edit_ops, paired_bootstrap, score_set, verdict


def test_edit_ops_counts():
    assert edit_ops("a b c".split(), "a x c d".split()) == (1, 0, 1)
    assert edit_ops("a b c".split(), "a c".split()) == (0, 1, 0)
    assert edit_ops([], "a".split()) == (0, 0, 1)


def test_corpus_wer_is_pooled_not_averaged():
    # 1 error over 4 reference words in total, not the mean of per-sentence WERs
    assert corpus_wer(["a b c", "d"], ["a b c", "x"]) == pytest.approx(25.0)


def test_edit_ops_agrees_with_jiwer():
    jiwer = pytest.importorskip("jiwer")
    ref, hyp = "ᱟ ᱵ ᱪ ᱰ ᱮ", "ᱟ ᱪ ᱪ ᱰ ᱮ ᱯ"
    w = jiwer.process_words(ref, hyp)
    assert edit_ops(ref.split(), hyp.split()) == (w.substitutions, w.deletions, w.insertions)


def test_score_set_and_paired_bootstrap():
    pytest.importorskip("jiwer")
    refs = ["a b c d"] * 6
    spk = ["s1", "s1", "s2", "s2", "s3", "s3"]
    worse = ["a b x d"] * 6
    better = ["a b c d"] * 6
    rows = score_set("toy", refs, worse, spk)
    assert {r["view"] for r in rows} == {"raw", "norm", "norm+spelling-v1"}
    assert rows[0]["WER"] == pytest.approx(25.0) and rows[0]["speakers"] == 3
    p = paired_bootstrap("toy", refs, worse, better, spk)
    assert p["diff_b_minus_a"] == pytest.approx(-25.0)
    assert verdict(p) == "better"
