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
    next(button for button in app.button if button.label == "← Profil kararlarını düzenle").click().run(timeout=30)
    assert app.session_state["step"] == 2
    assert app.session_state["generated"] is None
    assert app.session_state["evaluation"] is None
    assert app.session_state["evaluator"] is None


def test_non_demo_generation_is_blocked_without_verified_gateway_prerequisite():
    import pandas as pd

    class CurrentApprovalStub:
        @staticmethod
        def is_current(_profile, _source):
            return True

    app = AppTest.from_file(APP).run(timeout=30)
    app.session_state["step"] = 3
    app.session_state["source"] = pd.DataFrame({"value": [1]})
    app.session_state["profile"] = object()
    app.session_state["manager"] = CurrentApprovalStub()
    app.session_state["security_verified"] = False
    app.session_state["demo_mode"] = False
    app.run(timeout=30)
    next(button for button in app.button if button.label == "Üret ve değerlendir").click().run(timeout=30)
    assert not app.exception
    assert any("doğrulanmış yerel-only gateway" in item.value.casefold() for item in app.error)


def test_profile_reports_gateway_and_approval_blockers_without_leaking_values():
    import pandas as pd

    from datasynth.discovery import ProfileApprovalManager, SemanticDiscoveryService

    marker = "fixture.person@example.test"
    frame = pd.DataFrame({"memo": [f"Fictional support message with contact {marker}."]})
    profile = SemanticDiscoveryService.deterministic_profile(frame)
    profile.metadata["semantic_gateway_status"] = "response_verification_failed"
    app = AppTest.from_file(APP).run(timeout=30)
    app.session_state["step"] = 2
    app.session_state["source"] = frame
    app.session_state["profile"] = profile
    app.session_state["operation"] = "anonymization"
    app.session_state["manager"] = ProfileApprovalManager()
    app.session_state["security_verified"] = True
    app.run(timeout=30)

    assert any("yanıtı şema veya güvenlik" in item.value for item in app.warning)
    assert any("Metin incelemesi eksik" in item.value and "memo" in item.value for item in app.warning)
    next(button for button in app.button if button.label == "Profili onayla ve devam et").click().run(timeout=30)
    assert not app.exception
    assert app.session_state["step"] == 2
    assert any("Gönderilen kararlar" in item.value for item in app.error)
    assert all(marker not in item.value for item in [*app.warning, *app.error])


def test_identity_scope_preflight_suggests_row_or_entity_key_from_local_counts():
    import pandas as pd

    from app import _identity_scope_issues

    source = pd.DataFrame({
        "claim_id": ["c1", "c2", "c3"],
        "customer_id": ["u1", "u1", "u2"],
    })
    edited = pd.DataFrame([
        {"Sütun": "claim_id", "Kimlik kapsamı": "entity_key"},
        {"Sütun": "customer_id", "Kimlik kapsamı": "row_key"},
    ])

    issues = _identity_scope_issues(edited, source)

    assert issues == [
        "claim_id: tekrarlanan varlık grubu bulunamadı; öneri: row_key.",
        "customer_id: row_key koşulu sağlanmıyor; öneri: entity_key.",
    ]
