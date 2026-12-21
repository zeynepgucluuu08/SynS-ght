"""Four-step, Turkish-first Streamlit MVP for local data processing.

The app reads Gateway settings from the process environment only; it does not
load .env files, persist uploaded data, or display source records.
"""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import streamlit as st

from datasynth.discovery import profile_dataframe
from datasynth.discovery.semantic import ProfileApprovalManager, SemanticDiscoveryService
from datasynth.engines.anonymization import AnonymizationEngine
from datasynth.engines.synthesis import SyntheticDataEngine
from datasynth.evaluation import EvaluationPolicy, QualityAndPrivacyEvaluator
from datasynth.gateway.client import GatewayClient, GatewayConfig, GatewayConfigurationError
from datasynth.workflow import (
	UploadLimits,
	add_holdout_evidence,
	demo_employee_profile,
	demo_general_profile,
	load_limited_upload,
	safe_export_bytes,
	split_training_holdout,
)


st.set_page_config(page_title="DataSynth | Güvenli veri hazırlama", page_icon="◈", layout="wide")
st.markdown("""
<style>
:root { --ink:#142d3d; --muted:#607781; --teal:#087f78; --pale:#eaf5f3; --line:#dce7e9; }
html, body, [class*="css"] { font-family:ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif; color:var(--ink); }
.stApp { background:linear-gradient(180deg,#f7fbfb 0%,#f3f7f8 100%); }
.block-container { padding-top:2rem; max-width:1180px; }
h1,h2,h3 { font-family:ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif; letter-spacing:-.03em; }
.hero { padding:1.55rem 1.8rem; border:1px solid var(--line); border-radius:20px; background:linear-gradient(115deg,#fff 15%,#eaf6f3 100%); box-shadow:0 12px 32px #163c4a0b; }
.kicker { text-transform:uppercase; letter-spacing:.14em; color:var(--teal); font-weight:700; font-size:.72rem; }
.step { min-height:74px; padding:14px 16px; border:1px solid var(--line); border-radius:14px; background:#fff; }
.step.active { border:1px solid #087f78; background:#e9f5f2; box-shadow:0 5px 16px #087f7815; }
.step.done { border-color:#a9d8d1; }
.step-num { color:#087f78; font-size:.72rem; font-weight:700; letter-spacing:.1em; }
.step-name { margin-top:5px; font-family:ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif; font-size:.91rem; font-weight:700; }
.demo { padding:12px 14px; border-radius:10px; background:#edf5ff; border:1px solid #cfe0f8; color:#294e75; }
.notice { padding:12px 14px; border-radius:10px; background:#fff8e9; border:1px solid #f0dfb8; color:#6d5520; }
button[kind="primary"] { background:#087f78; border-color:#087f78; }
footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)


_STEP_LABELS = ("VERİ YÜKLEME", "OTOMATİK KEŞİF", "ÜRETİM", "SONUÇLAR")
_STATE_DEFAULTS: dict[str, Any] = {
	"step": 1, "uploader_key": 0, "source": None, "holdout": None,
	"source_name": None, "operation": None, "demo_mode": False,
	"manager": None, "profile": None, "discovery_note": None,
	"security_verified": False, "generated": None, "evaluation": None,
	"evaluator": None,
}
for _key, _value in _STATE_DEFAULTS.items():
	if _key not in st.session_state:
		st.session_state[_key] = _value


def _reset() -> None:
	uploader_key = int(st.session_state.uploader_key) + 1
	st.session_state.clear()
	st.session_state.update(_STATE_DEFAULTS)
	st.session_state.uploader_key = uploader_key
	st.rerun()


def _clear_downstream() -> None:
	for key in ("manager", "profile", "discovery_note", "security_verified", "generated", "evaluation", "evaluator"):
		st.session_state[key] = _STATE_DEFAULTS[key]


def _safe_gateway_config() -> GatewayConfig | None:
	try:
		return GatewayConfig.from_env(os.environ)
	except GatewayConfigurationError:
		return None


def _step_header() -> None:
	cols = st.columns(4)
	for index, (column, label) in enumerate(zip(cols, _STEP_LABELS, strict=True), start=1):
		classes = "step active" if index == st.session_state.step else "step done" if index < st.session_state.step else "step"
		column.markdown(f'<div class="{classes}"><div class="step-num">ADIM 0{index}</div><div class="step-name">{label}</div></div>', unsafe_allow_html=True)
	st.write("")


def _load_demo(kind: str) -> pd.DataFrame:
	# This selector exposes only the bundled, deterministic fictional fixtures.
	if kind == "Çalışan verisi (anonimleştirme)":
		from tests.fixtures.employee_dataset import generate_employee_dataset
		return generate_employee_dataset()
	from tests.fixtures.general_quality_dataset import generate_general_quality_dataset
	return generate_general_quality_dataset()


def _profile_table(profile: Any) -> pd.DataFrame:
	return pd.DataFrame([
		{
			"Sütun": column.name,
			"Algılanan anlam": column.semantic.meaning if column.semantic else "Çözümlenmedi",
			"Rol": column.semantic.role if column.semantic else "unknown",
			"Hassasiyet": column.semantic.sensitivity if column.semantic else "unknown",
			"Anonimleştirme": column.semantic.recommended_anonymization_strategy if column.semantic else "review_required",
			"Sentez": column.semantic.recommended_synthesis_strategy if column.semantic else "review_required",
		}
		for column in profile.columns
	])


def _render_upload_step() -> None:
	st.markdown('<div class="kicker">ADIM 01 · BAŞLANGIÇ</div>', unsafe_allow_html=True)
	st.header("Veri kümenizi hazırlayın")
	st.write("Dosyanız tarayıcı oturumu içinde işlenir. Bu ekranda ham satırları göstermiyoruz.")
	source_mode = st.radio("Başlangıç", ["Dosya yükle", "Kurgusal demo"], horizontal=True, key="source_mode")
	operation_label = st.radio("İşlem amacı", ["Anonimleştirme", "Sentetik veri üretimi"], horizontal=True, key="operation_choice")
	operation = "anonymization" if operation_label == "Anonimleştirme" else "synthesis"
	frame: pd.DataFrame | None = None
	source_name = ""
	if source_mode == "Kurgusal demo":
		demo_kind = "Çalışan verisi (anonimleştirme)" if operation == "anonymization" else "Operasyon verisi (sentez)"
		st.markdown('<div class="demo">Demo modu yalnızca paketteki kurgusal fixture değerlerini kullanır. Yüklenen dosyalar demo kontrollerini atlayamaz; keşif profili mocked olarak etiketlenir.</div>', unsafe_allow_html=True)
		st.caption(f"Seçilen örnek: {demo_kind}")
		if st.button("Kurgusal örneği hazırla", type="primary", width="stretch"):
			try:
				frame = _load_demo(demo_kind)
				source_name = "bundled_fictional_demo"
			except Exception:
				st.error("Kurgusal demo örneği yüklenemedi.")
				return
	else:
		uploaded = st.file_uploader("CSV veya tek sayfalı XLSX", type=["csv", "xlsx"], key=f"upload_{st.session_state.uploader_key}")
		st.caption("Uygulama sınırı: 10 MiB, en fazla 10.000 satır ve 100 sütun. XLSX açılımı ayrıca sınırlandırılır.")
		if st.button("Dosyayı güvenli biçimde hazırla", type="primary", disabled=uploaded is None, width="stretch"):
			try:
				frame = load_limited_upload(uploaded.name, uploaded.getvalue(), UploadLimits())
				source_name = uploaded.name
			except Exception:
				st.error("Dosya biçimi, boyutu veya içerik sınırları uygun değil; ham içerik hata ekranında gösterilmedi.")
				return
	if frame is None:
		return
	_clear_downstream()
	st.session_state.operation = operation
	st.session_state.demo_mode = source_mode == "Kurgusal demo"
	st.session_state.source_name = source_name
	try:
		if operation == "synthesis":
			training, holdout = split_training_holdout(frame)
			st.session_state.source = training
			st.session_state.holdout = holdout
		else:
			st.session_state.source = frame.copy(deep=True)
			st.session_state.holdout = None
	except ValueError as exc:
		st.error(str(exc))
		return
	st.session_state.manager = ProfileApprovalManager()
	st.session_state.step = 2
	st.rerun()


def _render_discovery_step() -> None:
	source: pd.DataFrame = st.session_state.source
	st.markdown('<div class="kicker">ADIM 02 · PROFİL</div>', unsafe_allow_html=True)
	st.header("Otomatik keşif ve profil onayı")
	st.write("Yerel profil; veri türlerini, hassas içerik işaretlerini ve olası iş kurallarını özetler.")
	if st.session_state.operation == "synthesis":
		st.info(f"Gizlilik değerlendirmesi için kayıtların %20’si ayrıldı. Profil ve model yalnızca {len(source):,} eğitim satırını kullanır; ayrılmış kayıtlar keşif ve model eğitimine verilmez.")
	if st.session_state.demo_mode:
		st.markdown('<div class="demo">MOCKED DEMO · Yalnızca mevcut kurgusal fixture ve sabit demo semantiği kullanılır.</div>', unsafe_allow_html=True)
	if st.button("Otomatik keşfi çalıştır", type="primary", width="stretch"):
		try:
			if st.session_state.demo_mode:
				profile = demo_employee_profile(source) if st.session_state.operation == "anonymization" else demo_general_profile(source)
				st.session_state.security_verified = True  # Bundled fictional data only; no external processing.
				st.session_state.discovery_note = "Kurgusal fixture için yerel mocked demo profili kullanıldı."
			else:
				config = _safe_gateway_config()
				if config is None or not config.local_only_restrictions_verified:
					profile = profile_dataframe(source, source_name=st.session_state.source_name)
					st.session_state.security_verified = False
					st.session_state.discovery_note = "Doğrulanmış yerel Gateway yapılandırması yok. Deterministik profil gösterilir; anlamsal onay ve üretim kapalıdır. .env otomatik okunmaz."
				else:
					with st.status("Keşif hazırlanıyor", expanded=True) as discovery_status:
						discovery_progress = st.progress(0.0, text="Yerel profil hazırlanıyor")

						def update_discovery_progress(message: str, fraction: float) -> None:
							discovery_progress.progress(fraction, text=message)
							discovery_status.update(label=message, state="running")

						with GatewayClient(config=config, timeout_seconds=180.0, max_attempts=1) as gateway:
							profile = SemanticDiscoveryService(gateway).discover(
								source,
								source_name=st.session_state.source_name,
								progress_callback=update_discovery_progress,
							)
					complete = profile.coverage is not None and profile.coverage.status == "complete"
					discovery_status.update(
						label="Keşif tamamlandı" if complete else "Keşif kısmi kaldı; onay kapalı",
						state="complete" if complete else "error",
					)
					st.session_state.security_verified = True
					st.session_state.discovery_note = (
						"Doğrulanmış yerel Gateway ile anlamsal keşif tamamlandı."
						if complete else "Gateway doğrulandı; ancak anlamsal keşif kısmi kaldı ve profil onayı kapalıdır."
					)
			st.session_state.profile = profile
			st.session_state.generated = None
			st.session_state.evaluation = None
		except Exception:
			st.session_state.profile = None
			st.session_state.security_verified = False
			st.error("Keşif tamamlanamadı. Ham içerik ve Gateway yanıtları gösterilmedi veya kaydedilmedi.")
	profile = st.session_state.profile
	if profile is not None:
		st.caption(st.session_state.discovery_note or "")
		gateway_status = profile.metadata.get("semantic_gateway_status")
		if gateway_status == "request_rejected":
			st.error("Gateway bağlantısı ve model erişimi çalışıyor; ancak semantik keşif isteği Gateway policy/guardrail tarafından reddedildi. Gateway yöneticisinden bu uygulamanın yapılandırılmış semantik keşif isteklerine, yalnızca onaylı yerel model ve fallback kapalı olacak şekilde izin vermesini isteyin. Uygulama bu kısıtı atlamaz.")
		elif gateway_status == "rate_limited":
			st.warning("Gateway istek kotası dolu. Kota yenilendiğinde keşfi yeniden çalıştırın.")
		elif gateway_status == "authentication_failed":
			st.error("Gateway kimlik doğrulaması başarısız. Uygulama anahtarı ve uygulama yetkilerini Gateway yöneticisiyle doğrulayın.")
		elif gateway_status == "model_unavailable":
			st.error("Yapılandırılmış model Gateway kataloğunda kullanılamıyor. Model adını ve uygulama yetkisini yöneticinizle doğrulayın.")
		elif gateway_status in {"configuration_error", "gateway_error", "transient_failure"}:
			st.error("Gateway isteği tamamlanamadı. Bağlantı, yapılandırma ve sunucu günlüklerini Gateway yöneticisiyle kontrol edin; hassas istek içeriğini paylaşmayın.")
		ready = st.session_state.manager.prepare_summary(profile, source)
		c1, c2, c3 = st.columns(3)
		c1.metric("Satır", f"{len(source):,}")
		c2.metric("Sütun", len(profile.columns))
		c3.metric("Onay için hazır", "Evet" if ready["approval_ready"] else "Hayır")
		profile_table = _profile_table(profile)
		edited_profile = st.data_editor(
			profile_table,
			width="stretch",
			hide_index=True,
			key=f"profile_editor_{ready['dataset_fingerprint'][:12]}",
			disabled=["Sütun", "Algılanan anlam"],
			column_config={
				"Rol": st.column_config.SelectboxColumn("Rol", options=[
					"direct_identifier", "quasi_identifier", "sensitive_attribute", "free_text",
					"measure", "dimension", "temporal", "key", "other", "unknown",
				]),
				"Hassasiyet": st.column_config.SelectboxColumn("Hassasiyet", options=[
					"direct_identifier", "quasi_identifier", "sensitive_business_attribute",
					"personal_data", "non_sensitive", "unknown",
				]),
				"Anonimleştirme": st.column_config.SelectboxColumn("Anonimleştirme", options=[
					"suppress", "pseudonymize", "generalize", "redact_entities", "aggregate",
					"retain", "review_required", "not_applicable",
				]),
				"Sentez": st.column_config.SelectboxColumn("Sentez", options=[
					"sample", "categorical_resample", "parametric", "preserve_relationship",
					"generate_text", "exclude", "review_required", "not_applicable",
				]),
			},
		)
		if profile.warnings:
			with st.expander("Profil uyarıları"):
				for warning in profile.warnings:
					st.write(f"• {warning}")
		observed = [rule for rule in profile.business_rules if rule.status == "observed_constraint_candidate"]
		approved_ids: list[str] = []
		if observed:
			st.write("Doğrulanmış kural adayları — yalnızca gerekli olanları açıkça onaylayın:")
			for rule in observed:
				label = f"{rule.rule_type} · {', '.join(rule.referenced_columns)} (destek {rule.observed_support or 0:.0%})"
				if st.checkbox(label, key=f"rule_{rule.rule_id}"):
					approved_ids.append(rule.rule_id)
		if st.button("Profili onayla ve devam et", type="primary", disabled=not ready["approval_ready"], width="stretch"):
			try:
				from datasynth.core.contracts import ColumnSemanticCorrection, ProfileCorrections
				original_by_name = {row["Sütun"]: row for row in profile_table.to_dict(orient="records")}
				column_corrections = []
				for row in edited_profile.to_dict(orient="records"):
					previous = original_by_name[row["Sütun"]]
					changes = {
						field: row[field] for field in ("Rol", "Hassasiyet", "Anonimleştirme", "Sentez")
						if row[field] != previous[field]
					}
					if changes:
						column_corrections.append(ColumnSemanticCorrection(
							column=row["Sütun"],
							role=changes.get("Rol"),
							sensitivity=changes.get("Hassasiyet"),
							recommended_anonymization_strategy=changes.get("Anonimleştirme"),
							recommended_synthesis_strategy=changes.get("Sentez"),
						))
				approved_profile = st.session_state.manager.approve(
					profile, source, corrections=ProfileCorrections(
						column_corrections=column_corrections,
						approved_constraint_ids=approved_ids,
					)
				)
				st.session_state.profile = approved_profile
				st.session_state.step = 3
				st.rerun()
			except Exception:
				st.error("Profil onayı yapılamadı; çözülmemiş keşif bulguları işleme engel oluyor.")
		if not ready["approval_ready"]:
			st.markdown('<div class="notice">Profil tam anlamsal kapsama ulaşmadığı için işleme onay verilemez. Gerçek veri için doğrulanmış yerel Gateway ayarı gereklidir.</div>', unsafe_allow_html=True)
	b1, b2 = st.columns(2)
	if b1.button("← Geri", width="stretch"):
		st.session_state.step = 1
		st.rerun()
	if b2.button("Oturumu sıfırla", width="stretch"):
		_reset()


def _render_generation_step() -> None:
	source = st.session_state.source
	profile = st.session_state.profile
	st.markdown('<div class="kicker">ADIM 03 · İŞLEM</div>', unsafe_allow_html=True)
	st.header("İşlemi başlatın")
	operation = st.session_state.operation
	st.write("Seçilen işlem: **Anonimleştirme**" if operation == "anonymization" else "Seçilen işlem: **Sentetik veri üretimi · Gaussian Copula**")
	st.caption("Model seçimi, parametre ayarı ve ham kayıt önizlemesi bu MVP kapsamına alınmamıştır.")
	if st.button("Üret ve değerlendir", type="primary", width="stretch"):
		if not st.session_state.manager.is_current(profile, source):
			st.error("Profil onayı güncel değil. Keşif adımını yeniden çalıştırın.")
			return
		try:
			if operation == "anonymization":
				generated = AnonymizationEngine(st.session_state.manager).anonymize(source, profile)
			else:
				generated = SyntheticDataEngine(st.session_state.manager).generate(source, profile, len(source), seed=2026)
				add_holdout_evidence(generated, source, st.session_state.holdout, profile, seed=2026)
			evaluator = QualityAndPrivacyEvaluator()
			policy = EvaluationPolicy(
				security_prerequisites_satisfied=bool(st.session_state.security_verified),
				require_nearest_neighbor=(operation == "synthesis"),
			)
			evaluation = evaluator.evaluate(source, generated, profile, operation, policy)
			st.session_state.generated = generated
			st.session_state.evaluation = evaluation
			st.session_state.evaluator = evaluator
			st.session_state.step = 4
			st.rerun()
		except Exception:
			st.error("İşlem güvenli biçimde tamamlanamadı. Ayrıntılar ham veri veya model çıktısı içerebileceğinden gizlendi.")
	if st.button("← Profil adımına dön", width="stretch"):
		st.session_state.step = 2
		st.rerun()


def _render_results_step() -> None:
	generated = st.session_state.generated
	evaluation = st.session_state.evaluation
	source = st.session_state.source
	profile = st.session_state.profile
	st.markdown('<div class="kicker">ADIM 04 · KARAR</div>', unsafe_allow_html=True)
	st.header("Kalite, gizlilik ve sürüm kararı")
	if generated is None or evaluation is None:
		st.warning("Bu oturumda değerlendirilecek bir çıktı yok.")
		if st.button("Başlangıca dön", type="primary"):
			_reset()
		return
	state = evaluation.release_decision.state
	badge = {"PASS": "✅ PASS · İndirme teknik kapıdan geçti", "REVIEW_REQUIRED": "🟠 REVIEW_REQUIRED · İndirme kapalı", "BLOCKED": "⛔ BLOCKED · İndirme kapalı"}[state]
	st.subheader(badge)
	c1, c2, c3 = st.columns(3)
	c1.metric("Üretilen satır", f"{evaluation.output_size:,}")
	c2.metric("Kalite metriği", len(evaluation.quality_report.metrics))
	c3.metric("Gizlilik işareti", len(evaluation.privacy_report.findings))
	if st.session_state.demo_mode:
		st.markdown('<div class="demo">KURGUSAL DEMO · Çıktı ve keşif davranışı mocked demo profiliyle değerlendirilmiştir; gerçek veriye ilişkin kanıt değildir.</div>', unsafe_allow_html=True)
	if evaluation.release_decision.reasons:
		with st.expander("Karar gerekçeleri", expanded=state != "PASS"):
			for reason in evaluation.release_decision.reasons:
				st.write(f"• {reason}")
	metrics = pd.DataFrame([
		{"Metrik": item.name, "Durum": item.status, "Skor": item.value, "Hedef": item.target,
		 "Hedef karşılandı": item.meets_target, "Destek": item.support}
		for item in evaluation.quality_report.metrics
	])
	if not metrics.empty:
		st.subheader("Kalite özeti")
		st.dataframe(metrics, width="stretch", hide_index=True)
	privacy = pd.DataFrame([
		{"Kontrol": name, **{key: value for key, value in item.items() if isinstance(value, (str, int, float, bool, type(None)))} }
		for name, item in evaluation.privacy_report.assessments.items()
	])
	if not privacy.empty:
		st.subheader("Gizlilik kanıtı")
		st.dataframe(privacy, width="stretch", hide_index=True)
	current = st.session_state.evaluator.decision_is_current(evaluation.release_decision, source, generated, profile)
	if state == "PASS" and evaluation.release_decision.export_authorized and current:
		st.success("Karar bu kaynak, profil ve çıktı özetiyle eşleşiyor. İndirmeden hemen önce kapı yeniden doğrulanıyor.")
		st.dataframe(generated.dataframe.head(10), width="stretch", hide_index=True)
		left, right = st.columns(2)
		if left.button("CSV indirme hazırla", type="primary", width="stretch"):
			if st.session_state.evaluator.decision_is_current(evaluation.release_decision, source, generated, profile):
				st.download_button("CSV dosyasını indir", safe_export_bytes(generated.dataframe, "csv"), file_name="datasynth_output.csv", mime="text/csv", width="stretch")
		if right.button("XLSX indirme hazırla", width="stretch"):
			if st.session_state.evaluator.decision_is_current(evaluation.release_decision, source, generated, profile):
				st.download_button("XLSX dosyasını indir", safe_export_bytes(generated.dataframe, "xlsx"), file_name="datasynth_output.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
	else:
		st.markdown('<div class="notice">Çıktı önizlemesi ve indirme kapalıdır. Yalnızca güncel PASS kararı veri dışa aktarımına izin verir.</div>', unsafe_allow_html=True)
	if st.button("Yeni oturum başlat", type="primary", width="stretch"):
		_reset()


st.markdown('<div class="hero"><div class="kicker">DATASYNTH · LOCAL-FIRST MVP</div><h1 style="margin:.35rem 0">Veriyi güvenle dönüştürün.</h1><div style="color:#607781">Anonimleştirme ve yapay veri üretimi için dört adımlı, kanıt odaklı akış.</div></div>', unsafe_allow_html=True)
st.write("")
_step_header()
if st.session_state.step == 1:
	_render_upload_step()
elif st.session_state.step == 2:
	_render_discovery_step()
elif st.session_state.step == 3:
	_render_generation_step()
else:
	_render_results_step()
