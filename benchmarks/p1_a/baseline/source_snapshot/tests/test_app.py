from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parents[1] / "app.py")


def test_streamlit_app_starts_with_exact_four_steps():
    app = AppTest.from_file(APP).run(timeout=30)
    assert not app.exception
    rendered = " ".join(item.value for item in app.markdown)
    for label in ("VERİ YÜKLEME", "OTOMATİK KEŞİF", "ÜRETİM", "SONUÇLAR"):
        assert label in rendered
    assert [item.label for item in app.radio] == ["Başlangıç", "İşlem amacı"]


def test_demo_mode_has_no_upload_widget_and_reset_clears_session():
    app = AppTest.from_file(APP).run(timeout=30)
    app.radio[0].set_value("Kurgusal demo")
    app.run(timeout=30)
    assert not app.file_uploader
    app.button[0].click().run(timeout=30)
    assert app.session_state["step"] == 2
    assert app.session_state["source"] is not None
    app.button[2].click().run(timeout=30)
    assert app.session_state["step"] == 1
    assert app.session_state["source"] is None
    assert app.session_state["profile"] is None


def test_demo_anonymization_runs_through_evaluation_without_automatic_export():
    app = AppTest.from_file(APP).run(timeout=30)
    app.radio[0].set_value("Kurgusal demo")
    app.run(timeout=30)
    app.button[0].click().run(timeout=30)
    app.button[0].click().run(timeout=60)
    assert app.session_state["manager"].prepare_summary(
        app.session_state["profile"], app.session_state["source"]
    )["approval_ready"]
    app.button[1].click().run(timeout=30)
    app.button[0].click().run(timeout=120)
    assert not app.exception
    assert app.session_state["step"] == 4
    assert app.session_state["generated"].completion_status == "complete"
    assert app.session_state["evaluation"].release_decision.state in {"REVIEW_REQUIRED", "BLOCKED"}
    assert not app.session_state["evaluation"].release_decision.export_authorized
    assert not app.download_button


def test_demo_synthesis_runs_through_holdout_evaluation_without_export_bypass():
    app = AppTest.from_file(APP).run(timeout=30)
    app.radio[0].set_value("Kurgusal demo")
    app.radio[1].set_value("Sentetik veri üretimi")
    app.run(timeout=30)
    app.button[0].click().run(timeout=30)
    app.button[0].click().run(timeout=60)
    assert app.session_state["manager"].prepare_summary(
        app.session_state["profile"], app.session_state["source"]
    )["approval_ready"]
    app.button[1].click().run(timeout=30)
    assert app.session_state["step"] == 3
    app.button[0].click().run(timeout=180)
    assert not app.exception
    assert app.session_state["step"] == 4
    evaluation = app.session_state["evaluation"]
    assert evaluation.privacy_report.assessments["nearest_neighbor_holdout"]["valid_holdout"]
    assert evaluation.release_decision.state in {"REVIEW_REQUIRED", "BLOCKED"}
    assert not evaluation.release_decision.export_authorized
    assert any("İndirme kapalı" in item.value for item in app.subheader)
    assert not any("dosyasını indir" in item.label for item in app.download_button)
