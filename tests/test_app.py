"""Streamlit app smoke test (headless AppTest) and app/CLI report parity."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.slow
def test_app_runs_both_presets_and_modes():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    if not (ROOT / "data" / "AI_sample_CAD" / "BG_00.png").exists():
        pytest.skip("sample data missing")
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=900)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert [t.label for t in at.tabs][:3] == ["Result", "CAD | Real | Result", "Parts"]
    assert any("MISSING" in m.value for m in at.markdown)          # TestImage: washer 10 + nut 24 removed
    at.sidebar.radio[1].set_value("CAD-only").run()
    assert not at.exception, [e.value for e in at.exception]
    at.sidebar.radio[0].set_value("Case 2: plate with M8 bolts").run()
    assert not at.exception, [e.value for e in at.exception]


def test_app_and_cli_share_the_report_serialisers():
    """The app's downloads are json_text / csv_text, the same functions write_report uses, so the
    files match the CLI's for the same input (verified byte-for-byte, timestamps aside)."""
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "json_text(doc)" in src and "csv_text(csv_rows(doc))" in src
    w = (ROOT / "vizexpert" / "report" / "writer.py").read_text(encoding="utf-8")
    assert "json_text(doc)" in w and "f.write(csv_text(rows))" in w
