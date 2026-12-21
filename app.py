"""Four-step, Turkish-first Streamlit MVP for local data processing.

The app reads Gateway settings from the process environment only; it does not
load .env files, persist uploaded data, or display source records.
"""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import streamlit as st

from datasynth.core.contracts import FidelityTarget, SemanticEvidence
from datasynth.discovery.semantic import ProfileApprovalError, ProfileApprovalManager, SemanticDiscoveryService, dataset_fingerprint
from datasynth.discovery.rule_preflight import analyze_rule_transform_compatibility, rule_direction
from datasynth.engines.anonymization import AnonymizationEngine
from datasynth.engines.synthesis import SyntheticDataConfig, SyntheticDataEngine
from datasynth.evaluation.fidelity import measure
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


_GATEWAY_STATUS_LABELS = {
	"request_rejected": "Gateway isteği reddetti; yerel Gateway politikasını yöneticiyle doğrulayın.",
	"rate_limited": "Gateway istek sınırına ulaştı; daha sonra tekrar deneyin.",
	"authentication_failed": "Gateway kimlik doğrulaması başarısız; sunucu ayarlarını yöneticiyle doğrulayın.",
	"model_unavailable": "Onaylı yerel model kullanılamıyor; modelin durumunu doğrulayın.",
	"configuration_error": "Gateway yapılandırması geçersiz; sunucu ayarlarını yöneticiyle doğrulayın.",
	"gateway_error": "Gateway hatası oluştu; yerel hizmeti kontrol edin.",
	"transient_failure": "Gateway bağlantısı geçici olarak başarısız oldu; hizmeti kontrol edip yeniden deneyin.",
	"response_verification_failed": "Model yanıtı şema veya güvenlik doğrulamasından geçmedi.",
	"unexpected_worker_failure": "Semantik inceleme tamamlanamadı.",
	"workflow_deadline_exceeded": "Semantik inceleme süre sınırını aştı.",
	"workflow_cancelled": "Semantik inceleme iptal edildi.",
}


def _show_approval_blockers(blockers: dict[str, list[str]]) -> None:
	labels = {
		"summary_incomplete": "Özet semantik eksik. Gateway uyarısını kontrol edin veya eksik sütun kararlarını düzeltin.",
		"unknown_context": "Veri kümesi iş alanını seçin.",
		"text_review_required": "Metin incelemesi eksik. Ayrıntılı incelemeyi tamamlayın; çözülemeyen hücreler kalırsa bu sütunun Anonimleştirme kararını 'suppress' yaparak sütunun tamamını güvenli biçimde boşaltabilirsiniz.",
		"text_policy_required": "Sentez için serbest metin politikasını seçin.",
		"unresolved_semantics": "Rolü veya hassasiyeti belirsiz ya da kanıtla çelişen sütunları inceleyin.",
		"unresolved_findings": "Bu sütunlarda açık keşif bulguları var; rol, hassasiyet ve metin kapsamını kontrol edin.",
		"identity_scope_required": "Tanımlayıcının kimlik kapsamını seçin: satır anahtarı, varlık anahtarı veya nitelik.",
		"invalid_row_key": "Satır anahtarı eksiksiz ve benzersiz olmalıdır.",
		"invalid_entity_key": "Bu sütunda tekrarlanan gruplar yok. Değerler eksiksiz ve benzersizse Kimlik kapsamını 'row_key' yapın; değilse 'attribute' seçin.",
		"rule_transform_conflict": "Seçili zorunlu kural, işlem planıyla uyumsuz. İlgili sütun kararlarını veya seçili kuralı düzeltin.",
	}
	for code, columns in blockers.items():
		st.warning(labels[code] + (" Sütunlar: " + ", ".join(columns) if columns else ""), icon="⚠️")


def _identity_scope_issues(edited_profile: pd.DataFrame, source: pd.DataFrame) -> list[str]:
	issues: list[str] = []
	for row in edited_profile.to_dict(orient="records"):
		name = row.get("Sütun")
		scope = row.get("Kimlik kapsamı")
		if name not in source.columns or scope not in {"row_key", "entity_key"}:
			continue
		values = source[name].dropna()
		unique_count = int(values.nunique())
		complete = len(values) == len(source)
		unique = unique_count == len(values)
		if scope == "row_key" and (not complete or not unique or not len(values)):
			suggestion = "entity_key" if 1 < unique_count < len(values) else "attribute"
			issues.append(f"{name}: row_key koşulu sağlanmıyor; öneri: {suggestion}.")
		elif scope == "entity_key" and not 1 < unique_count < len(values):
			suggestion = "row_key" if complete and unique and len(values) else "attribute"
			issues.append(f"{name}: tekrarlanan varlık grubu bulunamadı; öneri: {suggestion}.")
	return issues


def _discovery_concurrency() -> int:
	try:
		value = int(os.environ.get("DATASYNTH_DISCOVERY_CONCURRENCY", "1"))
	except ValueError:
		return 1
	return value if value in {1, 2, 3, 4} else 1


def _discovery_batch_size() -> int:
	try:
		value = int(os.environ.get("DATASYNTH_DISCOVERY_BATCH_SIZE", "10"))
	except ValueError:
		return 10
	return value if 1 <= value <= 10 else 10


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
			"Kimlik kapsamı": column.semantic.identity_scope if column.semantic else "unknown",
			"Kullanıcı onayı": False,
			"Karar kaynağı": column.semantic.decision_source if column.semantic else "deterministic",
			"Belirsizlik": column.semantic.uncertainty if column.semantic and column.semantic.uncertainty else "—",
			"Anonimleştirme": column.semantic.recommended_anonymization_strategy if column.semantic else "review_required",
			"Sentez": column.semantic.recommended_synthesis_strategy if column.semantic else "review_required",
			"Kaynak çakışma kontrolü": column.semantic.source_collision_check_required if column.semantic else False,
			"Çakışma gerekçesi": column.semantic.source_collision_check_reason if column.semantic else "Çözümlenmedi; inceleme gerekli.",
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


def _render_fidelity_targets(source: pd.DataFrame) -> tuple[list[FidelityTarget], bool]:
	st.subheader("Onaylanacak istatistiksel sadakat hedefleri")
	st.caption("Hedefler ve toleranslar oran için 0–1 ölçeğindedir. Kaynak ölçümü yalnızca eğitim satırlarını kullanır; eksik veya geçersiz değerler paydaya katılmaz.")
	count = int(st.number_input("Hedef sayısı", min_value=0, max_value=10, value=0, step=1))
	targets: list[FidelityTarget] = []
	for index in range(count):
		with st.expander(f"Hedef {index + 1}", expanded=True):
			key = f"fidelity_{index}_"
			kind = st.selectbox("Ölçüm", ("numeric_mean", "conditional_category_rate"), format_func=lambda value: "Sayısal ortalama" if value == "numeric_mean" else "Alt grupta kategori oranı", key=key + "kind")
			column = st.selectbox("Ölçülecek sütun", list(source.columns), key=key + "column")
			options: dict[str, Any] = {}
			if kind == "conditional_category_rate":
				options["category_value"] = st.text_input("Sayılacak kategori değeri", key=key + "category")
				options["condition_column"] = st.selectbox("Alt grup koşulu sütunu", list(source.columns), key=key + "condition")
				options["condition_operator"] = st.selectbox("Koşul", (">", ">=", "<", "<=", "=="), key=key + "operator")
				text_equality = options["condition_operator"] == "==" and st.checkbox("Metin eşitliği", key=key + "text_equality")
				options["condition_value"] = st.text_input("Koşul değeri", key=key + "text") if text_equality else st.number_input("Sayısal eşik", key=key + "threshold")
			target_value = st.number_input("Hedef değer", min_value=0.0 if options else None, max_value=1.0 if options else None, value=0.0, key=key + "value")
			tolerance = st.number_input("Mutlak tolerans", min_value=0.0, value=0.0, key=key + "tolerance")
			if options and not options["category_value"]:
				st.warning("Sayılacak kategori değerini girin.")
				continue
			target = FidelityTarget(target_id=f"target-{index + 1}", kind=kind, value_column=column, target_value=target_value, tolerance=tolerance, **options)
			baseline = measure(source, target)
			st.caption(f"Kaynak: {baseline['value'] if baseline['value'] is not None else 'ölçülemez'} · payda {baseline['denominator']} · eksik/geçersiz {baseline['missing_or_invalid_excluded']} · alt grup dışı {baseline['outside_subgroup']}")
			targets.append(target)
	return targets, len(targets) == count


def _render_discovery_step() -> None:
	source: pd.DataFrame = st.session_state.source
	operation = st.session_state.operation
	st.markdown('<div class="kicker">ADIM 02 · PROFİL</div>', unsafe_allow_html=True)
	st.header("Otomatik keşif ve profil onayı")
	st.write("Önce deterministik profil çıkarılır. Belirsiz semantik alanlar sınırlı Gateway isteğine eklenir; serbest metnin ayrıntılı incelemesi ayrı kapsamdadır.")
	if operation == "synthesis":
		st.info(f"Gizlilik değerlendirmesi için kayıtların %20’si ayrıldı. Profil ve model yalnızca {len(source):,} eğitim satırını kullanır; ayrılmış kayıtlar keşif ve model eğitimine verilmez.")
	if st.session_state.demo_mode:
		st.markdown('<div class="demo">MOCKED DEMO · Yalnızca mevcut kurgusal fixture ve sabit demo semantiği kullanılır.</div>', unsafe_allow_html=True)
	if st.button("Otomatik keşfi çalıştır", type="primary", width="stretch"):
		try:
			if st.session_state.demo_mode:
				profile = demo_employee_profile(source) if operation == "anonymization" else demo_general_profile(source)
				st.session_state.security_verified = True
				st.session_state.discovery_note = "Kurgusal fixture için yerel mocked demo profili kullanıldı."
			else:
				config = _safe_gateway_config()
				if config is None or not config.local_only_restrictions_verified:
					profile = SemanticDiscoveryService.deterministic_profile(source, source_name=st.session_state.source_name)
					st.session_state.security_verified = False
					st.session_state.discovery_note = "Doğrulanmış yerel Gateway yapılandırması yok. Deterministik profil gösterilir; anlamsal onay ve üretim kapalıdır. .env otomatik okunmaz."
				else:
					with st.status("Keşif hazırlanıyor", expanded=True) as discovery_status:
						discovery_progress = st.progress(0.0, text="Yerel profil hazırlanıyor")

						def update_discovery_progress(message: str, fraction: float) -> None:
							discovery_progress.progress(fraction, text=message)
							discovery_status.update(label=message, state="running")

						with GatewayClient(config=config, timeout_seconds=180.0, max_attempts=1) as gateway:
							profile = SemanticDiscoveryService(
								gateway, concurrency=_discovery_concurrency(), batch_size=_discovery_batch_size(),
							).discover(source, source_name=st.session_state.source_name, progress_callback=update_discovery_progress)
					complete = profile.coverage is not None and profile.coverage.summary_status == "complete"
					discovery_status.update(label="Özet keşif tamamlandı" if complete else "Özet keşif kısmi; belirsizlikler korunuyor", state="complete" if complete else "error")
					st.session_state.security_verified = True
					st.session_state.discovery_note = "Deterministik özet ve hedefli semantik keşif tamamlandı." if complete else "Deterministik profil korunuyor; çözümlenemeyen semantik alanlar onay öncesi incelenmelidir."
			if operation == "synthesis":
				profile.metadata["synthesis_free_text_policy"] = "exclude_source_text"
				if profile.coverage:
					profile.coverage.operation_readiness["synthesis"] = "ready" if profile.coverage.summary_status == "complete" else "review_required"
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
		if gateway_status in _GATEWAY_STATUS_LABELS:
			st.warning(f"{_GATEWAY_STATUS_LABELS[gateway_status]} Yerel bulgular korundu. Yeniden denemek için Otomatik keşfi çalıştır düğmesini kullanın.")
		if operation == "synthesis":
			text_policy = st.radio("Sentezde serbest metin", ("exclude_source_text", "generate_new_text"), format_func=lambda value: "Serbest metni dışla" if value == "exclude_source_text" else "Yeni serbest metin üret", key=f"text_policy_{dataset_fingerprint(source)[:12]}")
		context = profile.context
		if context is not None:
			domains = ["unknown", "human_resources", "commerce", "finance", "logistics", "healthcare", "education", "marketing", "customer_support", "operations", "technology", "public_sector", "other"]
			domain = st.selectbox("Veri kümesi iş alanı (belirsizse düzeltin)", domains, index=domains.index(context.domain), key=f"domain_{dataset_fingerprint(source)[:12]}")
			business_context = st.text_input("İş bağlamı (isteğe bağlı)", value=context.business_context, max_chars=240, key=f"business_context_{dataset_fingerprint(source)[:12]}")
			if domain != context.domain or business_context != context.business_context:
				context.domain = domain
				context.business_context = business_context
				context.validation_status = "unverified"
				context.evidence.append(SemanticEvidence(source="user", supporting_facts=["User reviewed or corrected dataset context."], validation_status="user_approved"))

		ready = st.session_state.manager.prepare_summary(profile, source, operation=operation)
		c1, c2, c3 = st.columns(3)
		c1.metric("Satır", f"{len(source):,}")
		c2.metric("Sütun", len(profile.columns))
		c3.metric("Özet onay durumu", "Hazır" if ready["approval_ready"] else "İnceleme gerekli")
		profile_table = _profile_table(profile)
		edited_profile = st.data_editor(
			profile_table, width="stretch", hide_index=True,
			key=f"profile_editor_{ready['dataset_fingerprint'][:12]}",
			disabled=["Sütun", "Algılanan anlam", "Karar kaynağı", "Belirsizlik", "Kaynak çakışma kontrolü", "Çakışma gerekçesi"],
			column_config={
				"Kullanıcı onayı": st.column_config.CheckboxColumn("İnceledim ve kararı onaylıyorum"),
				"Rol": st.column_config.SelectboxColumn("Rol", options=["direct_identifier", "quasi_identifier", "sensitive_attribute", "free_text", "measure", "dimension", "temporal", "key", "other", "unknown"]),
				"Hassasiyet": st.column_config.SelectboxColumn("Hassasiyet", options=["direct_identifier", "quasi_identifier", "sensitive_business_attribute", "personal_data", "non_sensitive", "unknown"]),
				"Kimlik kapsamı": st.column_config.SelectboxColumn("Kimlik kapsamı", options=["unknown", "attribute", "row_key", "entity_key"]),
				"Anonimleştirme": st.column_config.SelectboxColumn("Anonimleştirme", options=["suppress", "pseudonymize", "generalize", "redact_entities", "aggregate", "retain", "review_required", "not_applicable"]),
				"Sentez": st.column_config.SelectboxColumn("Sentez", options=["sample", "categorical_resample", "parametric", "preserve_relationship", "generate_text", "exclude", "review_required", "not_applicable"]),
			},
		)
		decision_map = {
			row["Sütun"]: {
				"role": row["Rol"], "sensitivity": row["Hassasiyet"],
				"identity_scope": row["Kimlik kapsamı"],
				"anonymization_strategy": row["Anonimleştirme"],
				"synthesis_strategy": row["Sentez"],
			}
			for row in edited_profile.to_dict(orient="records")
		}
		for issue in _identity_scope_issues(edited_profile, source):
			st.warning("Kimlik kapsamı önerisi — " + issue, icon="⚠️")
		if profile.coverage is not None:
			st.subheader("Keşif kapsamı")
			scope_columns = st.columns(4)
			scope_columns[0].metric("Yerel tarama", profile.coverage.deterministic_scan_status)
			scope_columns[1].metric("Özet semantik", profile.coverage.summary_status)
			scope_columns[2].metric("LLM metin incelemesi", profile.coverage.llm_content_scan_status)
			scope_columns[3].metric("LLM çağrısı", profile.coverage.llm_calls)
			st.caption(f"Metin hücresi: yerel {profile.coverage.deterministic_text_cells_processed:,} / {profile.coverage.text_cells_total:,}; ayrıntılı LLM {profile.coverage.llm_text_cells_processed:,}; çözülemeyen {profile.coverage.unresolved_text_cells:,}. Yerel tarama, hassasiyetin yokluğunu kanıtlamaz.")
		if operation == "anonymization" and profile.coverage and profile.coverage.llm_content_scan_status in {"not_started", "partial"}:
			if st.session_state.demo_mode:
				st.info("Kurgusal demo profili için gerçek metin taraması yapılmaz.")
			elif st.button("Ayrıntılı hassas metin incelemesini çalıştır", type="secondary", width="stretch"):
				config = _safe_gateway_config()
				if config is None or not config.local_only_restrictions_verified:
					st.error("Doğrulanmış yerel Gateway bulunmadığından ayrıntılı metin incelemesi başlatılmadı.")
				else:
					try:
						with st.status("Ayrıntılı metin incelemesi", expanded=True) as review_status:
							review_progress = st.progress(0.0, text="Güvenli metin parçaları hazırlanıyor")

							def update_review_progress(message: str, fraction: float) -> None:
								review_progress.progress(fraction, text=message)
								review_status.update(label=message, state="running")

							with GatewayClient(config=config, timeout_seconds=180.0, max_attempts=1) as gateway:
								profile = SemanticDiscoveryService(gateway, concurrency=_discovery_concurrency(), batch_size=_discovery_batch_size()).review_free_text(source, profile, progress_callback=update_review_progress)
							review_status.update(label="Ayrıntılı inceleme tamamlandı" if profile.coverage and profile.coverage.llm_content_scan_status == "complete" else "İnceleme kısmi kaldı", state="complete" if profile.coverage and profile.coverage.llm_content_scan_status == "complete" else "error")
						st.session_state.profile = profile
						st.rerun()
					except Exception:
						st.error("Metin incelemesi tamamlanamadı; içerik çözümlenmemiş olarak kaldı.")
		if operation == "synthesis":
			st.info("Kaynak serbest metin iki seçenekte de tablosal eğitimin dışındadır. Yeni metin yalnızca güvenli sentetik alanlardan üretilir; doğrulanamayan çıktı teslim edilmez.")
			fidelity_targets, targets_valid = _render_fidelity_targets(source)
		else:
			fidelity_targets, targets_valid = [], True
		with st.expander("Yerel ölçümler ve hassas desen kanıtı"):
			st.dataframe(pd.DataFrame([{"Sütun": c.name, "Fiziksel tip": c.dtype, "Çıkarılan tip": c.inferred.get("data_type", "unknown"), "Yerel ölçümler": c.measured} for c in profile.columns]), hide_index=True)
			st.caption("Biçim ve sağlama toplamı, kişi veya hesap sahipliğini doğrulamaz.")
			st.dataframe(pd.DataFrame([{"Sütun": f.column, "Desen": f.category, "Sınıf": f.classification, "Satır": f.sample_size, "Kanıt": f.evidence} for f in profile.sensitive_findings]), hide_index=True)
		if profile.relationships:
			st.subheader("İstatistiksel ilişkiler")
			st.dataframe(pd.DataFrame([{"Sütunlar": " · ".join(item.columns), "Tür": item.kind, "Güç": item.strength, "Destek satırı": item.sample_size, "Yorum": item.nature, "Sınırlamalar": "; ".join(item.limitations)} for item in profile.relationships]), width="stretch", hide_index=True)
		if profile.candidate_constraints:
			st.subheader("Aday anahtarlar ve kısıt bulguları")
			st.dataframe(pd.DataFrame([{"Sütunlar": " · ".join(item.columns), "Tür": item.kind, "Örneklem": item.sample_size, "Kanıt": str(item.evidence), "Sınırlamalar": "; ".join(item.limitations)} for item in profile.candidate_constraints]), width="stretch", hide_index=True)
		if profile.warnings:
			with st.expander("Profil uyarıları"):
				for warning in profile.warnings:
					st.write(f"• {warning}")
		previously_approved_ids = set(profile.approval.approved_constraint_ids if profile.approval else ())
		observed = [rule for rule in profile.business_rules if rule.status == "observed_constraint_candidate" or rule.rule_id in previously_approved_ids]
		approved_ids: list[str] = []
		for rule in observed:
			label = f"{rule.rule_type} · {rule_direction(rule)}"
			if rule.rule_type == "arithmetic_dependency":
				st.caption(f"Mutlak tolerans: {rule.absolute_tolerance}; bağıl tolerans: {rule.relative_tolerance}")
			if st.checkbox(label, value=rule.rule_id in previously_approved_ids, key=f"rule_{rule.rule_id}"):
				approved_ids.append(rule.rule_id)
			st.caption(f"Değerlendirilen: {rule.applicable_rows} · sağlanan: {rule.satisfied_rows} · kapsam dışı: {rule.out_of_scope_rows} · ihlal: {rule.violation_count}")
		preflight = analyze_rule_transform_compatibility(
			profile, operation, approved_rule_ids=set(approved_ids),
			column_decisions=decision_map,
			text_policy=text_policy if operation == "synthesis" else None,
		)
		preflight_errors = [item for item in preflight if item["severity"] == "error"]
		if preflight:
			st.subheader("İşlem öncesi kural ve dönüşüm kontrolü")
			for item in preflight:
				columns = ", ".join(item["columns"])
				detail = f"{item['direction']} · sütunlar: {columns}"
				if item.get("excluded_columns"):
					detail += " · model dışında: " + ", ".join(item["excluded_columns"])
				if item.get("transformed_columns"):
					detail += " · dönüştürülecek: " + ", ".join(item["transformed_columns"])
				if item["severity"] == "error":
					st.error(item["message"] + " " + detail)
				else:
					st.warning(item["message"] + " " + detail)
		if st.button("Profili onayla ve devam et", type="primary", disabled=not st.session_state.security_verified or profile.coverage is None or not targets_valid or bool(preflight_errors), width="stretch"):
			try:
				from datasynth.core.contracts import ColumnSemanticCorrection, ProfileCorrections
				original_by_name = {row["Sütun"]: row for row in profile_table.to_dict(orient="records")}
				corrections = []
				for row in edited_profile.to_dict(orient="records"):
					previous = original_by_name[row["Sütun"]]
					changes = {field: row[field] for field in ("Rol", "Hassasiyet", "Anonimleştirme", "Sentez", "Kimlik kapsamı") if row[field] != previous[field]}
					if changes or row.get("Kullanıcı onayı"):
						corrections.append(ColumnSemanticCorrection(
							column=row["Sütun"],
							role=changes.get("Rol", row["Rol"] if row.get("Kullanıcı onayı") else None),
							sensitivity=changes.get("Hassasiyet", row["Hassasiyet"] if row.get("Kullanıcı onayı") else None),
							identity_scope=changes.get("Kimlik kapsamı"),
							recommended_anonymization_strategy=changes.get("Anonimleştirme", row["Anonimleştirme"] if row.get("Kullanıcı onayı") else None),
							recommended_synthesis_strategy=changes.get("Sentez", row["Sentez"] if row.get("Kullanıcı onayı") else None),
						))
				candidate = profile.model_copy(deep=True)
				if operation == "synthesis":
					candidate.metadata["synthesis_free_text_policy"] = text_policy
				approved_profile = st.session_state.manager.approve(candidate, source, operation=operation, corrections=ProfileCorrections(column_corrections=corrections, approved_constraint_ids=approved_ids, fidelity_targets=fidelity_targets if operation == "synthesis" else None))
				st.session_state.profile = approved_profile
				st.session_state.step = 3
				st.rerun()
			except ProfileApprovalError as error:
				st.error("Profil onaylanmadı. Gönderilen kararlar için aşağıdaki engelleri giderin.")
				_show_approval_blockers(error.blockers)
			except ValueError:
				st.error("Profil onaylanmadı. Sütun kararlarını, seçili kuralları ve varsa sadakat hedeflerini gözden geçirin.")
			except Exception:
				st.error("Profil onayı sırasında beklenmeyen bir hata oluştu. Ham hata ayrıntıları gösterilmedi.")
		if not ready["approval_ready"]:
			with st.expander("Keşif profilindeki onay engelleri", expanded=True):
				st.caption("Tabloda yaptığınız düzeltmeler, onay düğmesine bastığınızda ayrıca değerlendirilir.")
				_show_approval_blockers(ready["approval_blockers"])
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
	requested_rows = len(source)
	if operation == "synthesis":
		requested_rows = int(st.number_input("Üretilecek satır sayısı", min_value=1, max_value=SyntheticDataConfig().max_output_rows, value=len(source), step=1))
	if st.button("Üret ve değerlendir", type="primary", width="stretch"):
		if not st.session_state.demo_mode and not st.session_state.security_verified:
			st.error("Doğrulanmış yerel-only Gateway koşulları bu oturumda sağlanmadığından üretim kapalıdır.")
			return
		if not st.session_state.manager.is_current(profile, source) or getattr(profile, "approval", None) is None or profile.approval.operation != operation:
			st.error("Profil onayı güncel değil. Keşif adımını yeniden çalıştırın.")
			return
		try:
			gateway = None
			if not st.session_state.demo_mode:
				config = _safe_gateway_config()
				if config is None or not config.local_only_restrictions_verified:
					st.error("Onaylı yerel Gateway yapılandırması artık kullanılamıyor; üretim engellendi.")
					return
				gateway = GatewayClient(config=config, timeout_seconds=180.0, max_attempts=1)
			if operation == "anonymization":
				generated = AnonymizationEngine(st.session_state.manager, gateway_client=gateway).anonymize(source, profile)
			else:
				generated = SyntheticDataEngine(st.session_state.manager, gateway_client=gateway).generate(source, profile, requested_rows, seed=2026)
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
		finally:
			if gateway is not None:
				gateway.close()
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
	if getattr(generated.summary, "fidelity_targets", None):
		st.subheader("Onaylı sadakat hedefleri")
		st.dataframe(pd.DataFrame([
			{**{k: v for k, v in item.items() if k not in {"source", "output"}},
			 **{f"{side} · {key}": value for side in ("source", "output") for key, value in item[side].items()}}
			for item in generated.summary.fidelity_targets
		]), hide_index=True)
	if getattr(generated.summary, "hard_rule_checks", None):
		st.subheader("Zorunlu kural doğrulaması · çıktı")
		rules_by_id = {rule.rule_id: rule for rule in profile.business_rules}
		hard_rule_rows = []
		for rule_id, check in generated.summary.hard_rule_checks.items():
			rule = rules_by_id.get(rule_id)
			hard_rule_rows.append({
				"Kural": rule_id,
				"Yön": rule_direction(rule) if rule else "bilinmiyor",
				"Sütunlar": ", ".join(rule.referenced_columns) if rule else "bilinmiyor",
				**check,
			})
		st.dataframe(pd.DataFrame(hard_rule_rows), width="stretch", hide_index=True)
	if getattr(generated.summary, "text_failure_counts", None):
		st.subheader("Metin işleme ve doğrulama")
		st.write(dict(generated.summary.text_failure_counts))
	if st.session_state.operation == "synthesis":
		st.subheader("Model kapsamı ve destek")
		coverage = {
			"Model eğitimine alınan sütunlar": getattr(generated.summary, "training_columns", []),
			"Plan gereği dışlanan sütunlar": getattr(generated.summary, "excluded_columns", {}),
			"Yetersiz destek veya çözümlenemeyen sütunlar": getattr(generated.summary, "unsupported_columns", []),
			"Eksik durum desteği yetersiz sütunlar": getattr(generated.summary, "missingness_indicator_skips", {}),
		}
		st.json(coverage, expanded=False)
	if getattr(generated, "residual_privacy_risks", None):
		st.subheader("Kalan yeniden tanımlama riski")
		for risk in generated.residual_privacy_risks:
			st.write(f"• {risk}")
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
	left, right = st.columns(2)
	if left.button("← Profil kararlarını düzenle", width="stretch"):
		st.session_state.generated = None
		st.session_state.evaluation = None
		st.session_state.evaluator = None
		st.session_state.step = 2
		st.rerun()
	if right.button("Yeni oturum başlat", type="primary", width="stretch"):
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
