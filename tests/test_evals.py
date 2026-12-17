import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
from retrieval_eval import contains_gold, contract_phrase, wilson  # noqa: E402


def test_contract_phrase_is_readable():
    assert contract_phrase("EmbarkComInc_19991008_S-1A_EX-10.10_6487661_EX-10.10_Co-Branding Agreement") \
        == "Embark Com Inc Co-Branding Agreement"
    assert contract_phrase("SPORTHALEYINC_09_29_1997-EX-10.2-10-ENDORSEMENT AGREEMENT") \
        == "SPORTHALEYINC ENDORSEMENT AGREEMENT"


def test_gold_match_ignores_spacing_and_markup():
    assert contains_gold("| 5.2 Either party  may\nterminate |", ["Either party may terminate"])
    assert not contains_gold("Neither party may assign", ["Either party may terminate"])


def test_wilson_interval_brackets_the_rate():
    lo, hi = wilson(80, 100)
    assert lo < 0.8 < hi and round(hi - lo, 2) == 0.16
