"""M8 advisor brief generation contracts.

The brief is written for the ADVISOR (never sent to students — README
boundary). The LLM only receives a minimal, PII-free context (hashed
``student_key`` + aggregate behavioural/academic features, no id_student)
and every reason must cite evidence features that were actually supplied.
Ungrounded citations are removed and reported in ``limitations``. Any LLM
failure degrades to an explicit ``fallback_review`` / ``unavailable`` state
instead of fabricating content (status mapping: LLM OK + clean citations ->
``generated``).
"""

import json
import logging
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any, Protocol

from learnguard_backend.services.llm import LLMService

logger = logging.getLogger("learnguard_backend.briefs")

STATUS_GENERATED = "generated"
STATUS_FALLBACK_REVIEW = "fallback_review"
STATUS_UNAVAILABLE = "unavailable"

PREDICTION_INSUFFICIENT_DATA = "insufficient_data"
PREDICTION_MANUAL_REVIEW = "manual_review"
PROVISIONAL_PREFIX = "[TẠM THỜI] "
PROVISIONAL_NOTE = (
    "Kết quả TẠM THỜI: dự đoán ở trạng thái manual_review, cố vấn phải xem "
    "xét thủ công trước khi kết luận."
)
MANUAL_REVIEW_NOTE = (
    "Mô hình chưa đủ chắc chắn để kết luận về hồ sơ này. "
    "Hệ thống không gọi LLM và không tạo lời khuyên can thiệp tự động. "
    "Cố vấn cần đối chiếu dữ liệu học tập, xác minh thông tin với sinh viên "
    "và bổ sung dữ liệu trước khi đánh giá lại."
)
INSUFFICIENT_DATA_NOTE = (
    "Không gọi mô hình AI: dự đoán ở trạng thái insufficient_data (thiếu dữ "
    "liệu học tập/hành vi đầu vào) nên mọi phân tích tự động sẽ không có cơ sở. "
    "Cố vấn cần kiểm tra dữ liệu học vụ hoặc liên hệ trực tiếp sinh viên."
)

BRIEF_SYSTEM_PROMPT = (
    "Bạn là trợ lý phân tích học vụ của LearnGuard, viết brief tiếng Việt cho "
    "CỐ VẤN học tập (brief KHÔNG BAO GIỜ được gửi trực tiếp cho sinh viên).\n"
    "Quy tắc bắt buộc:\n"
    "1. Chỉ sử dụng dữ liệu có trong phần DỮ LIỆU bên dưới. Không bịa số liệu, "
    "không suy đoán ngoài dữ liệu.\n"
    "2. Mỗi reason phải trích dẫn ít nhất một feature nằm trong DỮ LIỆU "
    "(ghi trong evidence_features); không được dùng feature nào khác.\n"
    "3. Không nhắc đến bất kỳ định danh cá nhân nào; chỉ được dùng student_key "
    "đã băm nếu cần.\n"
    "4. Phải kiểm tra trạng thái 'status': nếu là 'manual_review', chỉ đưa ra quan điểm "
    "phân tích tham khảo, KHÔNG tự động kết luận khẳng định (nêu rõ cần cố vấn xem xét thủ công trong limitations); "
    "nếu là 'insufficient_data', phải nêu rõ hồ sơ thiếu dữ liệu và đưa vào limitations.\n"
    "5. Trả về DUY NHẤT một đối tượng JSON hợp lệ, không kèm markdown hay giải "
    "thích, theo đúng schema:\n"
    '{"summary": str, "reasons": [{"text": str, "evidence_features": [str]}], '
    '"support_suggestions": [str], "limitations": [str]}'
    '\nKhông biến SHAP hoặc dự báo thành kết luận nhân quả. Không suy diễn động cơ, '
    'năng lực, tâm lý, phẩm chất hay hoàn cảnh cá nhân. Fail/Withdrawn là nhãn proxy, '
    'không xác nhận nguyên nhân hoặc nhu cầu hỗ trợ. Chỉ đề xuất cho cố vấn xem xét; '
    'không quyết định can thiệp hoặc tự gửi thông báo. Nêu rõ dữ liệu thiếu và độ bất định.'
)


def brief_prompt():
    path = Path(__file__).with_name('advisor_guidelines.md')
    guidelines = path.read_text(encoding='utf-8')
    prompt = BRIEF_SYSTEM_PROMPT + '\nHƯỚNG DẪN CỐ VẤN (cùng bộ hướng dẫn với chatbot):\n' + guidelines
    return prompt, {'prompt_sha256': sha256(prompt.encode()).hexdigest(),
                    'guidelines_sha256': sha256(guidelines.encode()).hexdigest()}


@dataclass(frozen=True)
class BriefEvidence:
    feature_name: str
    observed_value: Any
    contribution: float | None = None


@dataclass
class BriefReason:
    text: str
    evidence_features: list[str] = field(default_factory=list)


@dataclass
class AdvisorBriefDraft:
    summary: str
    reasons: list[BriefReason]
    evidence: list[BriefEvidence]
    support_template_ids: list[str]
    limitations: list[str] = field(default_factory=list)
    generation_status: str = STATUS_GENERATED


@dataclass
class BriefGenerationResult:
    status: str  # generated | fallback_review | unavailable
    draft: AdvisorBriefDraft | None
    model_name: str | None = None
    latency_ms: int | None = None
    cost_usd: float | None = None
    error_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    # True when an llm_calls row is due (an attempt, or no LLM to attempt).
    llm_attempted: bool = False
    provisional: bool = False
    provenance: dict[str, str] | None = None


class BriefProvider(Protocol):
    def generate(self, context: dict[str, Any]) -> AdvisorBriefDraft: ...


def _parse_json_object(raw: Any) -> dict[str, Any] | None:
    """Defensively parse a JSON object out of an LLM text response."""
    if not isinstance(raw, str) or not raw:
        return None
    text = raw.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        payload = json.loads(text[start : end + 1])
    except (ValueError, RecursionError):
        return None
    return payload if isinstance(payload, dict) else None


def _is_text(value: Any) -> bool:
    """A string the database and the JSON response can both carry."""
    if not isinstance(value, str) or "\x00" in value:
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _is_filled_text(value: Any) -> bool:
    return _is_text(value) and bool(value.strip())


def _is_text_list(value: Any) -> bool:
    return isinstance(value, list) and all(_is_text(item) for item in value)


def parse_brief_payload(content: Any) -> AdvisorBriefDraft | None:
    """Validate the whole LLM brief response; ``None`` for any invalid shape.

    ``reasons``, ``evidence_features``, ``support_suggestions`` and
    ``limitations`` may be omitted, but a present value must have its type.
    """
    payload = content if isinstance(content, dict) else _parse_json_object(content)
    if payload is None or not _is_filled_text(payload.get("summary")):
        return None
    raw_reasons = payload.get("reasons", [])
    support = payload.get("support_suggestions", [])
    limitations = payload.get("limitations", [])
    if not (
        isinstance(raw_reasons, list)
        and _is_text_list(support)
        and _is_text_list(limitations)
    ):
        return None
    reasons: list[BriefReason] = []
    for item in raw_reasons:
        if not isinstance(item, dict) or not _is_filled_text(item.get("text")):
            return None
        features = item.get("evidence_features", [])
        if not _is_text_list(features):
            return None
        reasons.append(BriefReason(text=item["text"], evidence_features=list(features)))
    return AdvisorBriefDraft(
        summary=payload["summary"],
        reasons=reasons,
        evidence=[],
        support_template_ids=list(support),
        limitations=list(limitations),
    )


def _observed_for(feature_name: str, features: dict[str, Any]) -> Any:
    """Map a pipeline signal name (e.g. ``clicks__n_clicks_before_cutoff`` or
    ``score__missingindicator_avg_score_submitted``) to its raw feature value
    via prefix/suffix matching against the available feature keys."""
    if feature_name in features:
        return features[feature_name]
    tail = feature_name.split("__")[-1]
    if tail in features:
        return features[tail]
    for key in sorted(features, key=len, reverse=True):
        if feature_name.endswith(key):
            return features[key]
    return None


def build_context(record: Any) -> dict[str, Any]:
    """Build the minimal PII-free LLM context from an ``ml_predictions`` row.

    Only the hashed ``student_key`` leaves the backend — never id_student or
    any direct identifier (DB_CONTRACT.md PII policy).
    """
    features: dict[str, Any] = {}
    try:
        raw_features = json.loads(record.features_json) if record.features_json else {}
    except json.JSONDecodeError:
        raw_features = {}
    if isinstance(raw_features, dict):
        features = {
            name: value
            for name, value in raw_features.items()
            if isinstance(name, str)
        }

    top_signals: list[dict[str, Any]] = []
    try:
        raw_signals = json.loads(record.top_signals_json) if record.top_signals_json else []
    except json.JSONDecodeError:
        raw_signals = []
    for signal in raw_signals if isinstance(raw_signals, list) else []:
        if not isinstance(signal, dict):
            continue
        name = signal.get("feature_name")
        if not isinstance(name, str):
            continue
        contribution = signal.get("contribution")
        top_signals.append(
            {
                "feature_name": name,
                "contribution": contribution if isinstance(contribution, (int, float)) else None,
                "direction": signal.get("direction"),
                "observed_value": _observed_for(name, features),
            }
        )

    return {
        "student_key": record.student_key,
        "status": record.status,
        "risk_score": record.risk_score,
        "threshold": record.threshold,
        "uncertainty": record.uncertainty,
        "review_reason": getattr(record, "review_reason", None),
        "cutoff_day": record.cutoff_day,
        "top_signals": top_signals,
        "features": features,
    }


class AdvisorBriefService:
    """Generates advisor brief drafts through the shared LLM service."""

    def __init__(self, llm: LLMService | Any | None = None, llm_resolver: Any = None) -> None:
        # ``llm`` may be any object exposing ``complete(messages, **options)``
        # returning an ``LLMResponse``; tests inject fakes here.
        self._llm = llm
        self._llm_resolver = llm_resolver

    def _llm_service(self) -> Any:
        if self._llm_resolver is not None:
            return self._llm_resolver()
        if self._llm is None:
            from learnguard_backend.services.llm import get_llm_service

            self._llm = get_llm_service()
        return self._llm

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        prediction_id: int | str,
        context: dict[str, Any] | None = None,
    ) -> BriefGenerationResult:
        """Build the minimal context, call the LLM, validate, and fallback.

        Never raises: any LLM/config/parse failure returns an explicit
        ``fallback_review`` result without fabrication. ``insufficient_data``
        and ``manual_review`` predictions never reach the LLM.
        """
        if not context:
            return self.make_fallback(prediction_id, "missing_prediction_context")
        if context.get("status") == PREDICTION_INSUFFICIENT_DATA:
            return self.make_insufficient_data(prediction_id, context)
        if context.get("status") == PREDICTION_MANUAL_REVIEW:
            return self.make_manual_review(prediction_id, context)
        try:
            prompt, provenance = brief_prompt()
        except OSError:
            result = self.make_fallback(
                prediction_id, "advisor_guidelines_unavailable", context=context
            )
            return self.mark_provisional(result, context)
        result = self._generate_with_llm(prediction_id, context, prompt)
        result.llm_attempted = True
        result.provenance = provenance
        return self.mark_provisional(result, context)

    def _generate_with_llm(
        self, prediction_id: int | str, context: dict[str, Any], prompt: str
    ) -> BriefGenerationResult:
        allowed_evidence = self._evidence_from_context(context)
        llm_context = {
            key: value for key, value in context.items() if key != "allowed_evidence"
        }
        messages = [
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": (
                    "DỮ LIỆU DỰ ĐOÁN (JSON, chỉ được dùng dữ liệu này):\n"
                    + json.dumps(llm_context, ensure_ascii=False, default=str)
                ),
            },
        ]

        logger.info(
            "[AdvisorBrief.generate] Generating brief for prediction '%s'...",
            prediction_id,
        )

        try:
            llm = self._llm_service()
        except Exception as exc:  # noqa: BLE001 — degrade, never 500
            logger.error(
                "[AdvisorBrief.generate ERROR] LLM not configured for prediction '%s' (%s)",
                prediction_id,
                type(exc).__name__,
            )
            return self.make_fallback(
                prediction_id,
                f"llm_not_configured ({type(exc).__name__})",
                context=context,
            )

        try:
            logger.info(
                "[AdvisorBrief.generate] Calling LLM model '%s'...",
                getattr(llm, "model_name", "unknown"),
            )
            response = llm.complete(messages, temperature=1.0, response_format={"type": "json_object"})
            logger.info(
                "[AdvisorBrief.generate SUCCESS] Generated brief for '%s' in %s ms",
                prediction_id,
                getattr(response, "latency_ms", None),
            )
        except Exception as exc:  # noqa: BLE001 — degrade, never 500
            logger.error(
                "[AdvisorBrief.generate ERROR] LLM error for prediction '%s' (%s)",
                prediction_id,
                type(exc).__name__,
            )
            result = self.make_fallback(
                prediction_id, f"llm_error ({type(exc).__name__})", context=context
            )
            result.model_name = getattr(llm, "model_name", None)
            return result

        usage = getattr(response, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", None)
        completion_tokens = getattr(usage, "completion_tokens", None)

        draft = (
            None if getattr(response, "finish_reason", None) == "length"
            else parse_brief_payload(getattr(response, "content", None))
        )
        if draft is None:
            result = self.make_fallback(
                prediction_id, "llm_response_not_parseable", context=context
            )
            result.model_name = getattr(response, "model", None)
            result.latency_ms = getattr(response, "latency_ms", None)
            result.cost_usd = getattr(response, "cost_usd", None)
            result.prompt_tokens = prompt_tokens
            result.completion_tokens = completion_tokens
            return result

        draft.evidence = allowed_evidence
        removed = self.remove_ungrounded_reasons(
            draft, {evidence.feature_name for evidence in allowed_evidence}
        )

        return BriefGenerationResult(
            status=STATUS_FALLBACK_REVIEW if removed else STATUS_GENERATED,
            error_reason="ungrounded_reasons_removed" if removed else None,
            draft=draft,
            model_name=getattr(response, "model", None),
            latency_ms=getattr(response, "latency_ms", None),
            cost_usd=getattr(response, "cost_usd", None),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def validate_citations(
        self, draft: AdvisorBriefDraft, allowed_evidence: list[BriefEvidence]
    ) -> list[str]:
        """Report feature names cited by reasons but absent from the evidence
        actually supplied to the LLM (ungrounded claims)."""
        allowed = {evidence.feature_name for evidence in allowed_evidence}
        cited: set[str] = set()
        for reason in draft.reasons:
            cited.update(
                name for name in reason.evidence_features if isinstance(name, str)
            )
        return sorted(cited - allowed)

    def remove_ungrounded_reasons(
        self, draft: AdvisorBriefDraft, allowed: set[str]
    ) -> int:
        """Drop reasons that cite nothing or cite a feature that was not
        supplied, and say so in ``limitations``. Returns the number removed."""
        kept = [
            reason
            for reason in draft.reasons
            if reason.evidence_features and set(reason.evidence_features) <= allowed
        ]
        removed = len(draft.reasons) - len(kept)
        if not removed:
            return 0
        unknown = sorted(
            {name for reason in draft.reasons for name in reason.evidence_features}
            - allowed
        )
        draft.reasons = kept
        note = (
            f"Đã gỡ {removed} reason không trích dẫn hoặc trích dẫn feature "
            "không có trong dữ liệu đầu vào"
        )
        draft.limitations.append(note + (": " + ", ".join(unknown) if unknown else "."))
        return removed

    def make_fallback(
        self,
        prediction_id: int | str,
        reason: str,
        status: str = STATUS_FALLBACK_REVIEW,
        context: dict[str, Any] | None = None,
    ) -> BriefGenerationResult:
        """Explicit fallback/unavailable state with no model inference. With a
        ``context`` the summary also restates the prediction data by rule."""
        summary = (
            "Hệ thống chưa tạo được bản phân tích tự động cho sinh viên này. "
            "Vui lòng xem dữ liệu dự đoán (risk score, top signals) và tự "
            "đánh giá trước khi quyết định hỗ trợ."
        )
        if context:
            summary += " " + self._rule_based_facts(context)
        draft = AdvisorBriefDraft(
            summary=summary,
            generation_status=status,
            reasons=[],
            evidence=[],
            support_template_ids=["support_advisor_followup"] if context else [],
            limitations=[
                f"Không tạo được brief bằng LLM (lý do: {reason}).",
                ("Nội dung dưới đây không có suy luận từ mô hình; advisor cần "
                "tự đánh giá dựa trên dữ liệu dự đoán."),
            ],
        )
        return BriefGenerationResult(status=status, draft=draft, error_reason=reason)

    def make_not_configured(
        self, prediction_id: int | str, context: dict[str, Any]
    ) -> BriefGenerationResult:
        """Rule-based brief when no LLM is configured."""
        if context.get("status") == PREDICTION_INSUFFICIENT_DATA:
            return self.make_insufficient_data(prediction_id, context)
        if context.get("status") == PREDICTION_MANUAL_REVIEW:
            return self.make_manual_review(prediction_id, context)
        result = self.make_fallback(prediction_id, "llm_not_configured", context=context)
        result.llm_attempted = True
        return self.mark_provisional(result, context)

    def make_insufficient_data(
        self, prediction_id: int | str, context: dict[str, Any]
    ) -> BriefGenerationResult:
        """Status gate: no LLM call and no score restated; explain why."""
        result = self.make_fallback(prediction_id, PREDICTION_INSUFFICIENT_DATA)
        assert result.draft is not None
        result.draft.summary = INSUFFICIENT_DATA_NOTE
        result.draft.support_template_ids = ["support_advisor_followup"]
        return result

    def make_manual_review(
        self, prediction_id: int | str, context: dict[str, Any]
    ) -> BriefGenerationResult:
        """Uncertain predictions only receive a fixed verification notice."""
        result = self.make_fallback(prediction_id, PREDICTION_MANUAL_REVIEW)
        assert result.draft is not None
        result.draft.summary = MANUAL_REVIEW_NOTE
        result.draft.support_template_ids = []
        result.draft.limitations = [
            "Không tạo được brief bằng LLM (lý do: manual_review).",
            "Chưa đủ cơ sở để đưa ra kết luận hoặc đề xuất can thiệp tự động.",
        ]
        return self.mark_provisional(result, context)

    @staticmethod
    def mark_provisional(
        result: BriefGenerationResult, context: dict[str, Any]
    ) -> BriefGenerationResult:
        if context.get("status") == PREDICTION_MANUAL_REVIEW and result.draft:
            result.provisional = True
            result.draft.summary = PROVISIONAL_PREFIX + result.draft.summary
            result.draft.limitations.insert(0, PROVISIONAL_NOTE)
        return result

    @staticmethod
    def _rule_based_facts(context: dict[str, Any]) -> str:
        facts = [f"Dữ liệu theo quy tắc: trạng thái {context.get('status')}"]
        score, threshold = context.get("risk_score"), context.get("threshold")
        if isinstance(score, (int, float)) and isinstance(threshold, (int, float)):
            facts.append(f"risk score {score:.2f} (ngưỡng {threshold:.2f})")
        signals = [
            str(signal.get("feature_name"))
            for signal in context.get("top_signals") or []
            if signal.get("feature_name")
        ][:3]
        if signals:
            facts.append("tín hiệu chính: " + ", ".join(signals))
        return "; ".join(facts) + "."

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _evidence_from_context(context: dict[str, Any]) -> list[BriefEvidence]:
        """Every feature the LLM was actually given is citable evidence."""
        features = context.get("features") or {}
        evidence: list[BriefEvidence] = []
        seen: set[str] = set()
        for signal in context.get("top_signals") or []:
            name = signal.get("feature_name")
            if not isinstance(name, str) or name in seen:
                continue
            seen.add(name)
            observed = signal.get("observed_value")
            if observed is None:
                observed = _observed_for(name, features)
            contribution = signal.get("contribution")
            evidence.append(
                BriefEvidence(
                    feature_name=name,
                    observed_value=observed,
                    contribution=(
                        contribution
                        if isinstance(contribution, (int, float))
                        and not isinstance(contribution, bool)
                        else None
                    ),
                )
            )
        for name, value in features.items():
            if name in seen:
                continue
            seen.add(name)
            evidence.append(BriefEvidence(feature_name=name, observed_value=value))
        return evidence
