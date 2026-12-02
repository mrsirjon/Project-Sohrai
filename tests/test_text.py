from sohrai_asr.text import clean_training_text, ngrams, norm_spelling, norm_strict, olchiki_share


def test_norm_strict_removes_punctuation_zero_width_and_case():
    assert norm_strict("ᱟᱢ​ ᱫᱚ,  ᱪᱮᱫ? ABC") == "ᱟᱢ ᱫᱚ ᱪᱮᱫ abc"


def test_spelling_rules_apply_to_whole_words_only():
    assert norm_spelling("ᱟᱰᱤ ᱥᱩᱱᱫᱟᱨ") == "ᱟᱹᱰᱤ ᱥᱩᱱᱫᱟᱨ"
    assert norm_spelling("ᱟᱰᱤᱭᱟ") == "ᱟᱰᱤᱭᱟ"  # rule word inside a longer word: unchanged


def test_olchiki_share():
    assert olchiki_share("ᱥᱟᱱᱛᱟᱲᱤ") == 1.0
    assert olchiki_share("Santali") == 0.0
    assert olchiki_share("123 !!") == 0.0


def test_clean_training_text_and_ngrams():
    t = clean_training_text("ᱟ, ᱵ. ᱪ ᱰ ᱮ ᱯ ᱜ")
    assert t == "ᱟ ᱵ ᱪ ᱰ ᱮ ᱯ ᱜ"
    assert len(ngrams(t.split(), 6)) == 2
