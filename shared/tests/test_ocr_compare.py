import pytest
from scripts.ocr_compare import compare


def test_errors_count_missing_and_extra_while_preserving_values():
    result = compare({"1":"90 degrees", "2":"A"}, {"1":"100 degrees", "3":"B"})
    assert result["words"] == 3 and result["word_edits"] == 3
    assert result["character_edits"] == 4
    assert not result["samples"]["1"]["numbers_match"]
    assert result["samples"]["2"]["missing"] and result["samples"]["3"]["unexpected"]
    assert compare({"a":"x\ny"}, {"a":"x  y"})["cer"] == 0
    assert compare({"a":"x\ny"}, {"a":"X  y"})["cer"] == 1/3
    with pytest.raises(ValueError):
        compare({"a":" "}, {})
