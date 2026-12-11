from me_sito_mcp.parser import extract_acf_text, strip_html


def test_strip_html():
    assert strip_html("<p>Ciao <strong>museo</strong></p>") == "Ciao museo"


def test_extract_acf_text():
    acf = {"sections_0_description": "<p>Storia del museo</p>"}
    parts = extract_acf_text(acf)
    assert "Storia del museo" in parts[0]
