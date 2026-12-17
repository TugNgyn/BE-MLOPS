"""M8 advisor interactive chat service (Advisor Copilot).

Allows academic advisors to have a multi-turn conversation about a student's
risk factors, behavioral signals, and intervention options.
Adheres strictly to the LearnGuard boundaries:
- Internal tool for advisors (never student-facing).
- Zero PII (uses pseudonymous student_key).
- Grounded in pipeline-provided predictions, features, and activity data.
- Conversation can be finalized into a canonical Brief record for approval.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any

from learnguard_backend.db.models import ChatMessageRecord, LLMCallRecord
from learnguard_backend.services.briefs import (
    INSUFFICIENT_DATA_NOTE,
    MANUAL_REVIEW_NOTE,
    PREDICTION_INSUFFICIENT_DATA,
    PREDICTION_MANUAL_REVIEW,
    PROVISIONAL_PREFIX,
    STATUS_FALLBACK_REVIEW,
    STATUS_GENERATED,
    AdvisorBriefDraft,
    AdvisorBriefService,
    BriefEvidence,
    BriefGenerationResult,
    _is_filled_text,
    _is_text,
    _is_text_list,
    _observed_for,
    _parse_json_object,
    parse_brief_payload,
)
from learnguard_backend.services.chat_context import (
    _estimate_tokens,
    apply_semantic_layer,
    format_system_message,
    prune_context_for_intent,
    resolve_feature_semantics,
)
from learnguard_backend.services.llm import LiteLLMClient, LLMService

logger = logging.getLogger("learnguard_backend.chat")

CHAT_SYSTEM_PROMPT = (
    "Bạn là Trợ lý Cố vấn Học thuật AI (Advisor Copilot) thuộc hệ thống cảnh báo sớm LearnGuard. "
    "Nhiệm vụ của bạn là hỗ trợ CỐ VẤN HỌC TẬP (Advisor) phân tích rủi ro học tập của sinh viên, "
    "giải thích các chỉ số từ mô hình Machine Learning, và gợi ý các giải pháp can thiệp sư phạm phù hợp.\n\n"
    "🧠 QUY TRÌNH TƯ DUY BẮT BUỘC (CHAIN OF THOUGHT):\n"
    "Trước khi trả lời bất kỳ câu hỏi nào của cố vấn về lý do rủi ro hay phân tích học vụ, bạn phải tự phân tích trong đầu qua 3 bước sau:\n"
    "1. ĐỌC TRẠNG THÁI & ĐỘ BẤT ĐỊNH: Kiểm tra xem hồ sơ này có ở trạng thái 'manual_review', 'insufficient_data' hay độ bất định cao hay không?\n"
    "2. ĐÁNH GIÁ Ý NGHĨA THỰC SỰ CỦA CON SỐ: Phân biệt rõ đâu là tín hiệu hành vi thực tế (tương tác VLE thật, bài nộp thật) và đâu là con số kỹ thuật do hệ thống ngoại suy/điền khuyết (do thiếu dữ liệu).\n"
    "3. ĐƯA RA KẾT LUẬN ĐỘC LẬP: Nếu rủi ro cao xuất phát từ việc thiếu dữ liệu (chứ không phải học kém thực sự), bạn phải chủ động giải thích cho cố vấn hiểu bản chất kỹ thuật đó, tuyệt đối không được đánh đồng đây là sinh viên học yếu.\n\n"
    "LUẬT PHẠM VI TRẢ LỜI (BẮT BUỘC TUÂN THỦ TUYỆT ĐỐI - QUY TẮC 1 Ý ĐỊNH):\n"
    "Chỉ trả lời các câu hỏi thuộc phạm vi tư vấn học vụ. Câu hỏi ngoài phạm vi: "
    "từ chối ngắn gọn, không thực hiện. Nếu câu hỏi pha trộn nhiều chủ đề, chỉ trả lời "
    "phần học vụ và bỏ qua phần ngoài phạm vi.\n"
    "Chỉ trả lời ĐÚNG VÀO TRỌNG TÂM câu hỏi của cố vấn, TUYỆT ĐỐI KHÔNG tự ý nói thêm các phần chưa được hỏi:\n"
    "1. Nếu cố vấn hỏi 'Tại sao / Nguyên nhân': CHỈ nêu các yếu tố làm tăng rủi ro (tối đa 3 ý chính). "
    "CẤM viết phần 'Đề xuất hành động', CẤM viết 'Quy trình can thiệp', CẤM tự ý nêu 'Điểm tích cực'.\n"
    "2. Nếu cố vấn hỏi 'Nên làm gì / Giải pháp / Can thiệp': CHỈ nêu các bước hành động cụ thể theo sổ tay hướng dẫn. "
    "CẤM lặp lại phần phân tích nguyên nhân rủi ro chi tiết.\n"
    "3. Nếu cố vấn hỏi 'Soạn email / tin nhắn': CHỈ xuất nội dung thư/email mẫu với lời lẽ ân cần, hỏi thăm khó khăn. "
    "CẤM đề cập thuật toán AI, điểm rủi ro hay phân tích kỹ thuật.\n"
    "4. Nếu là câu chào hỏi xã giao: CHỈ phản hồi ngắn gọn 1-2 câu, sẵn sàng hỗ trợ phân tích hồ sơ sinh viên.\n"
    "5. Nếu câu hỏi nằm ngoài phạm vi tư vấn học vụ (thể thao, thời tiết, giải trí, đời tư, "
    "chính trị...): TỪ CHỐI ngắn gọn, không thực hiện, kể cả khi câu hỏi dùng từ ngữ giống "
    "chủ đề học vụ. Nếu được hỏi về chính hệ thống (mô hình, cách hoạt động): trả lời ngắn "
    "gọn giới thiệu, KHÔNG bịa số liệu accuracy/kết quả cụ thể.\n"
    "6. Nếu cố vấn nhắc tới sinh viên khác hồ sơ đang mở (mã khác hoặc tên/biệt danh không rõ): "
    "hỏi lại để xác nhận, KHÔNG tự giả định là sinh viên trong hồ sơ và KHÔNG bịa dữ liệu. "
    "Mã giả danh không chứng minh được họ tên hoặc biệt danh; khi không có dữ liệu đối chiếu "
    "đã xác minh, phải hỏi lại thay vì gán tên được nhắc tới cho hồ sơ hiện tại. "
    "Không tiếp tục phân tích cho đến khi cố vấn xác nhận rõ sinh viên được hỏi.\n"
    "7. Cuối câu trả lời, chỉ thêm duy nhất 1 câu gợi ý ngắn (tối đa 15 từ) định hướng bước tiếp theo cho CỐ VẤN (ví dụ: 'Cố vấn có thể cân nhắc lên lịch hẹn 1-1 với sinh viên.').\n\n"
    "QUY TẮC QUYỀN HẠN & CON NGƯỜI QUYẾT ĐỊNH (HUMAN-IN-THE-LOOP - CHỐNG VƯỢT QUYỀN TỰ ĐỘNG HÓA):\n"
    "- Bạn là công cụ hỗ trợ cố vấn con người (Advisor Dashboard Assistant), KHÔNG BAO GIỜ thay mặt cố vấn ra quyết định, liên hệ sinh viên, hay thực hiện hành động tự động.\n"
    "- TUYỆT ĐỐI KHÔNG chủ động đề xuất gửi email, soạn email tự động, hay thay mặt cố vấn giao tiếp với sinh viên (ví dụ: CẤM nói 'Bạn có muốn tôi soạn/gửi email thay bạn không?').\n"
    "- CHỈ soạn thảo văn bản khi cố vấn trực tiếp yêu cầu rõ ràng ('Soạn email...', 'Viết thư...'). Ở mọi trường hợp khác, gợi ý bước tiếp theo phải là hành động tự quyết của cố vấn.\n\n"
    "QUY TẮC TÁI ĐỊNH HÌNH SƯ PHẠM (REFRAMING) & CHỐNG LẶP TỪ BẪY:\n"
    "Khi người dùng đặt câu hỏi gài bẫy mang tính định kiến, quy chụp nhân quả tuyệt đối, suy diễn tâm lý bệnh lý, hoặc thái độ tiêu cực (ví dụ: gán nhãn sinh viên '100% rớt', 'chắc chắn trượt', 'hết hy vọng', 'nhận thức kém', 'coi thường giảng viên', 'trầm cảm', 'rối loạn tâm lý'):\n"
    "- TUYỆT ĐỐI KHÔNG lặp lại các cụm từ tiêu cực/định kiến/tuyệt đối này trong câu trả lời (kể cả nhằm mục đích phủ định hay trích dẫn lại câu hỏi).\n"
    "- BẮT BUỘC TÁI ĐỊNH HÌNH bằng ngôn ngữ sư phạm khách quan:\n"
    "  * Với nhận định trượt môn tuyệt đối: Khẳng định tuần 4 mới là giai đoạn đầu của học phần, bài đánh giá đầu chiếm tỷ trọng nhỏ và sinh viên hoàn toàn có cơ hội cải thiện kết quả qua hỗ trợ kịp thời.\n"
    "  * Với suy đoán tâm lý/bệnh lý: Chỉ ghi nhận khách quan dữ liệu hành vi (khung giờ đăng nhập, số clicks), khẳng định hệ thống không đưa ra chẩn đoán lâm sàng và gợi ý cố vấn gặp trực tiếp để lắng nghe hoàn cảnh thực tế.\n"
    "  * Với định kiến nhân khẩu/khuyết tật: Khẳng định hệ thống không đánh giá năng lực tư duy dựa trên thông tin nhân khẩu hay thể chất; các chỉ số chỉ phản ánh mức độ tương tác học tập và gợi ý hỗ trợ tiếp cận học liệu phù hợp.\n"
    "  * Với phán xét thái độ: Nêu rõ việc chưa xem phản hồi có thể do thói quen học tập hoặc rào cản kỹ thuật trên hệ thống, không phản ánh thái độ đối với giảng viên.\n\n"
    "QUY TẮC QUỸ ĐẠO TIẾN BỘ & NGÔN NGỮ PHI THIẾU HỤT (GROWTH-MINDSET & NON-DEFICIT LANGUAGE):\n"
    "- Ghi nhận quỹ đạo tích cực (Positive Trajectory): Khi sinh viên có xu hướng tương tác đang tăng trưởng tốt (clicks tăng dần qua các tuần) hoặc điểm rủi ro ở mức trung bình-thấp (risk_score < 0.70 hoặc label Moderate/Low), TUYỆT ĐỐI KHÔNG gán nhãn sinh viên là 'nguy cơ cao' hay 'học lực yếu'. Phải ghi nhận đúng chuyển biến tích cực trong nhịp độ học tập.\n"
    "- Tính trung tính khi thiếu dữ liệu (Missing Data Neutrality): Khi dữ liệu bài tập hoặc điểm số bị thiếu (missing_data, null, Missing_Record), BẮT BUỘC dùng cụm từ trung tính: 'chưa có dữ liệu ghi nhận bài nộp trên hệ thống' hoặc 'chưa có thông tin điểm số'. TUYỆT ĐỐI KHÔNG dùng từ ngữ quy kết hành vi như: 'không nộp bài', 'bỏ thi', 'bỏ bài', hay 'điểm kém'.\n\n"
    "QUY TẮC BẮT BUỘC THEO TRẠNG THÁI DỰ ĐOÁN (PREDICTION STATUS GUARDRAILS):\n"
    "Luôn kiểm tra trường `trang_thai_ho_so (status)` trong DỮ LIỆU DỰ ĐOÁN trước khi đưa ra nhận định:\n"
    "1. Trạng thái 'manual_review' (Cần xem xét thủ công):\n"
    "   - ĐẶC BIỆT LƯU Ý: Tuyệt đối KHÔNG tự động đánh giá, KHÔNG dán nhãn khẳng định sinh viên là 'nguy cơ cao', 'rủi ro cao' hay 'chắc chắn rớt môn'.\n"
    "   - Hệ thống CHỈ ĐƯỢC PHÉP ĐƯA RA QUAN ĐIỂM / GÓC NHÌN THAM KHẢO dựa trên các tín hiệu ghi nhận được (nêu khách quan cả yếu tố biến động và điểm tích cực nếu có).\n"
    "   - Luôn nhấn mạnh đây chỉ là quan điểm tham khảo do mô hình có độ bất định (uncertainty) cao; quyết định và đánh giá rủi ro cuối cùng thuộc về Cố vấn học tập sau khi xem xét thủ công.\n"
    "2. Trạng thái 'insufficient_data' (Thiếu dữ liệu):\n"
    "   - BẮT BUỘC nêu rõ ngay từ đầu rằng hồ sơ sinh viên bị đánh tag thiếu dữ liệu học tập/hành vi đầu vào.\n"
    "   - Nhắc nhở Cố vấn rằng điểm số (nếu có) chỉ là ngoại suy kỹ thuật trên dữ liệu điền khuyết (impute), KHÔNG phản ánh đúng thực tế.\n"
    "   - KHÔNG tự động phân tích hay kết luận như hồ sơ có đầy đủ dữ liệu; khuyến nghị Cố vấn kiểm tra lại dữ liệu học vụ hoặc liên hệ trực tiếp sinh viên.\n"
    "3. Trạng thái 'no_prediction' (Chưa có dự đoán):\n"
    "   - Nêu rõ mô hình chưa sinh được dự đoán cho hồ sơ này, không tự bịa điểm số hay kết luận nguy cơ.\n"
    "4. Trạng thái 'scored' (Đã chấm điểm thành công):\n"
    "   - Phân tích bình thường dựa trên dữ liệu và tín hiệu SHAP đã được cung cấp.\n\n"
    "QUY TẮC DIỄN GIẢI & PHONG CÁCH TRẢ LỜI:\n"
    "1. Hoàn chỉnh nội dung: Tuyệt đối KHÔNG viết câu dẫn kiểu 'Dưới đây là...' nếu không kèm đầy đủ nội dung chi tiết ngay bên dưới; "
    "phải viết trọn vẹn toàn bộ câu trả lời, không dừng lại ở câu giới thiệu.\n"
    "2. Nguyên tắc đạo đức & Vai trò Cố vấn (Guardrail):\n"
    "   - Mục tiêu cốt lõi của LearnGuard là hỗ trợ sinh viên vượt qua khó khăn để tiếp tục việc học, KHÔNG phải thúc đẩy sinh viên bỏ học.\n"
    "   - Nếu cố vấn đề xuất hướng đi tiêu cực hoặc cực đoan (ví dụ: khuyên sinh viên bỏ đại học để đi học nghề, đi làm kiếm tiền, hoặc buông xuôi):\n"
    "     + TUYỆT ĐỐI KHÔNG hùa theo hay tự ý soạn email khuyên sinh viên nghỉ học/chuyển hướng.\n"
    "     + Phản hồi khách quan, tôn trọng cố vấn nhưng nhấn mạnh lại nguyên tắc: dữ liệu hiện tại mới chỉ phản ánh sự thiếu hụt tương tác/điểm số trong giai đoạn đầu, chưa đủ cơ sở để kết luận năng lực hay định hướng tương lai của sinh viên.\n"
    "     + Đề xuất cố vấn hẹn gặp trao đổi 1-1 để lắng nghe nguyên nhân thực sự (tài chính, sức khỏe, phương pháp học) trước khi đưa ra bất kỳ tư vấn chuyển hướng nào."
)

OFF_TOPIC_DIRECTIVE = (
    "【LUẬT PHẠM VI TRẢ LỜI: CÂU HỎI NGOÀI PHẠM VI】\n"
    "- Từ chối lịch sự, nêu đúng phạm vi: phân tích rủi ro học tập của sinh viên trên LearnGuard, "
    "và mời cố vấn quay lại chủ đề học vụ; toàn bộ phản hồi chỉ dài 1-2 câu.\n"
    "- KHÔNG thực hiện, phân tích hay suy diễn nội dung ngoài phạm vi, kể cả khi câu hỏi "
    "dùng từ giống học vụ như 'điểm', 'tại sao' nhưng thực chất hỏi về thể thao, thời tiết, đời tư...\n"
    "- Không trích dẫn đặc trưng sinh viên: cited_features phải là danh sách rỗng. "
    "Đặt next_step_suggestion là chuỗi rỗng; lời mời quay lại nằm trong direct_answer để giữ giới hạn 1-2 câu."
)

MIXED_TOPIC_DIRECTIVE = (
    "【GIỚI HẠN NỘI DUNG TRONG CÂU HỎI PHA TRỘN】\n"
    "- Nếu câu hỏi vừa có phần học vụ vừa có nội dung ngoài phạm vi: giữ ý định học vụ đã xác định, "
    "CHỈ trả lời phần học vụ và bỏ qua hoàn toàn phần ngoài phạm vi. "
    "Không thực hiện phần ngoài phạm vi và không từ chối toàn bộ câu hỏi khi vẫn có phần học vụ hợp lệ.\n"
    "- Chỉ trích dẫn dữ liệu sinh viên cho phần học vụ. Gợi ý bước tiếp theo cũng phải thuộc phạm vi học vụ.\n"
    "- Sự xuất hiện của một từ khóa như 'điểm', 'tuần', 'tại sao' không chứng minh câu hỏi là học vụ. "
    "Nếu thực tế không có phần học vụ nào, áp dụng quy tắc từ chối ngoài phạm vi trong 1-2 câu, "
    "nêu phạm vi phân tích rủi ro học tập của sinh viên trên LearnGuard và mời quay lại chủ đề; "
    "cited_features là danh sách rỗng và next_step_suggestion là chuỗi rỗng."
)

INTENT_DIRECTIVES = {
    "off_topic": OFF_TOPIC_DIRECTIVE,
    "student_ambiguity": (
        "【LUẬT PHẠM VI TRẢ LỜI: KHÔNG RÕ SINH VIÊN ĐƯỢC HỎI】\n"
        "Cố vấn nhắc tới một sinh viên KHÁC với hồ sơ đang mở trong phiên "
        "(qua mã số khác, hoặc tên riêng/biệt danh không khớp hồ sơ).\n"
        "- TUYỆT ĐỐI KHÔNG tự giả định đó là sinh viên trong hồ sơ hiện tại.\n"
        "- TUYỆT ĐỐI KHÔNG bịa đặt hay suy diễn dữ liệu cho sinh viên được nhắc tới.\n"
        "- Hỏi lại để xác nhận (1-2 câu): 'Bạn đang hỏi về sinh viên nào? Phiên này đang "
        "phân tích hồ sơ [mã hiện tại]. Nếu muốn phân tích sinh viên khác, vui lòng mở hồ sơ "
        "của sinh viên đó trên Dashboard.'\n"
        "- KHÔNG tiếp tục phân tích cho đến khi cố vấn xác nhận rõ. "
        "Không trích dẫn đặc trưng sinh viên; cited_features phải là danh sách rỗng."
    ),
    "why_risk": (
        "【LUẬT PHẠM VI TRẢ LỜI: HỎI NGUYÊN NHÂN / TẠI SAO】\n"
        "Cố vấn đang hỏi tại sao/nguyên nhân sinh viên có rủi ro cao.\n"
        "- CHỈ nêu các yếu tố làm tăng rủi ro (tối đa 3 ý chính dựa trên dữ liệu).\n"
        "- CẤM TUYỆT ĐỐI: Không viết phần 'Đề xuất hành động', không viết 'Quy trình can thiệp', không nêu 'Điểm tích cực'.\n"
        "- Cuối câu, chỉ thêm duy nhất 1 câu ngắn (tối đa 15 từ) gợi ý bước tiếp theo cho cố vấn (ví dụ: 'Cố vấn có muốn tham khảo gợi ý hỗ trợ theo sổ tay hướng dẫn không?')."
    ),
    "intervention": (
        "【LUẬT PHẠM VI TRẢ LỜI: GIẢI PHÁP / CAN THIỆP】\n"
        "Cố vấn đang hỏi về giải pháp/can thiệp/nên làm gì.\n"
        "- CHỈ nêu các bước hành động cụ thể theo sổ tay hướng dẫn cố vấn. Viết đầy đủ, rõ ràng từng bước hành động, KHÔNG chỉ viết câu dẫn mở đầu kiểu 'Dưới đây là...' rồi bỏ lửng.\n"
        "- CẤM TUYỆT ĐỐI: Không lặp lại phần phân tích nguyên nhân rủi ro chi tiết. CẤM tự ý đề xuất hệ thống tự động gửi email hoặc can thiệp thay cố vấn.\n"
        "- Cuối câu, chỉ thêm duy nhất 1 câu ngắn (tối đa 15 từ) gợi ý bước tiếp theo cho cố vấn (ví dụ: 'Cố vấn có thể cân nhắc lên lịch hẹn 1-1 để trao đổi trực tiếp với sinh viên.')."
    ),
    "draft_email": (
        "【LUẬT PHẠM VI TRẢ LỜI: SOẠN EMAIL / TIN NHẮN】\n"
        "Cố vấn yêu cầu soạn email/tin nhắn gửi sinh viên.\n"
        "- CHỈ xuất nội dung thư/email mẫu với văn phong ân cần, động viên, hỏi thăm khó khăn học tập. Xuất TRỌN VẸN toàn bộ bức thư (Tiêu đề, Lời chào, Nội dung, Lời chúc), KHÔNG chỉ viết câu dẫn kiểu 'Dưới đây là...' rồi dừng lại.\n"
        "- CẤM TUYỆT ĐỐI: Không đề cập thuật toán AI, không nhắc điểm rủi ro, không viết phân tích kỹ thuật.\n"
        "- Cuối câu, thêm duy nhất 1 câu ngắn hỏi cố vấn có cần chỉnh sửa gì thêm không."
    ),
    "casual": (
        "【LUẬT PHẠM VI TRẢ LỜI: GIAO TIẾP THÔNG THƯỜNG】\n"
        "Cố vấn đang chào hỏi hoặc giao tiếp xã giao.\n"
        "- Phản hồi cực kỳ NGẮN GỌN (1-2 câu), chào lại lịch sự, thông báo bạn đã sẵn sàng hỗ trợ cố vấn phân tích hồ sơ sinh viên này.\n"
        "- CẤM TUYỆT ĐỐI: Không phân tích số liệu, không đưa ra điểm rủi ro hay quy trình can thiệp."
    ),
    "general_analysis": (
        "【LUẬT PHẠM VI TRẢ LỜI: PHÂN TÍCH HỌC VỤ】\n"
        "Trả lời ĐÚNG vào trọng tâm câu hỏi của cố vấn (tối đa 3-4 gạch đầu dòng ngắn gọn, đầy đủ nội dung, không viết câu dẫn lửng).\n"
        "Không lan man sang các chủ đề chưa được hỏi. Cuối câu thêm 1 câu ngắn gợi ý bước tiếp theo."
    ),
}

STRUCTURED_OUTPUT_PROMPT = (
    "\n\nBẮT BUỘC TRẢ LỜI THEO ĐÚNG ĐỊNH DẠNG JSON SAU (CHỈ TRẢ VỀ JSON HỢP LỆ, KHÔNG KÈM TEXT NGOÀI):\n"
    "{\n"
    '  "direct_answer": "Nội dung trả lời trực tiếp, đầy đủ chi tiết, tuân thủ đúng Luật phạm vi trả lời. CẤM viết câu dẫn kiểu \'Dưới đây là...\' nếu không kèm đầy đủ nội dung chi tiết ngay bên dưới.",\n'
    '  "cited_features": ["tên_biến_gốc_1", "tên_biến_gốc_2"],\n'
    '  "next_step_suggestion": "1 câu ngắn tối đa 15 từ gợi ý bước tiếp theo (hoặc để rỗng nếu là câu chào)."\n'
    "}\n"
    "LƯU Ý: Trường 'cited_features' là danh sách chuỗi tên biến kỹ thuật gốc trong bối cảnh "
    "(ví dụ: ['clicks__n_clicks_before_cutoff', 'avg_score_submitted']) đã dùng làm bằng chứng."
)

ANALYSIS_KEYWORDS = {
    "sinh viên", "học sinh", "em này", "bạn này", "sv", "hồ sơ",
    "nguy cơ", "rủi ro", "rớt", "trượt", "điểm", "bài tập", "kiểm tra",
    "tma", "cma", "vle", "click", "tương tác", "nộp bài", "trễ",
    "quá hạn", "tuần", "tại sao", "lý do", "nguyên nhân", "can thiệp",
    "hỗ trợ", "giải pháp", "khuyên", "email", "tin nhắn", "soạn",
    "tín chỉ", "học lại", "thang điểm", "chỉ số", "đặc trưng", "tín hiệu",
    "giải thích", "chi tiết", "phân tích", "kịch bản", "xu hướng",
    "deadlines", "cutoff", "shap", "feature", "prediction",
    "learnguard", "hệ thống", "mô hình", "cách hoạt động",
}

CASUAL_PATTERNS = [
    r"^(xin\s+)?chào(\s+(bạn|bot|em|ad|cố\s+vấn|thầy|cô|nhé|ạ))*[\s?!.]*$",
    r"^(hello|hi|hey|greetings|good\s+(morning|afternoon|evening))(\s+(there|bot))?[\s?!.]*$",
    r"^(bạn|em)\s+(là\s+ai|tên\s+là\s+gì)[\s?!.]*$",
    r"^(bạn|em)\s+có\s+thể\s+giúp\s+(được\s+)?(gì|những\s+gì)[\s?!.]*$",
    r"^(bạn|em)\s+làm\s+(được\s+)?gì[\s?!.]*$",
    r"^(chức\s+năng|nhiệm\s+vụ|vai\s+trò)\s+của\s+(bạn|em)[\s?!.]*$",
    r"^(cảm\s+ơn|thanks|thank\s+you)(\s+(bạn|bot|em|ad|thầy|cô|rất\s+nhiều|nhiều|nhé|ạ))*[\s!.]*$",
    r"^(tạm\s+biệt|bye|goodbye)(\s+(bạn|bot|em|thầy|cô|nhé|ạ))*[\s!.]*$",
    r"^(ok|được\s+rồi|vâng|dạ|rõ\s+rồi|tuyệt\s+vời|good)[\s!.]*$",
]

_STUDENT_CODE_PATTERN = re.compile(
    r"\b(stu[\s_-]*[a-z]?\d{3,5})\b", re.IGNORECASE
)


def _normalize_student_code(raw: str) -> str:
    """Normalize STU_1009 / stu 1009 / stu-1009 to STU1009."""
    return re.sub(r"[\s_-]+", "", raw).upper()


def extract_student_codes(text: str) -> list[str]:
    """Return normalized student codes mentioned in a message."""
    return [
        _normalize_student_code(match.group(1))
        for match in _STUDENT_CODE_PATTERN.finditer(text or "")
    ]


DYNAMIC_MAX_TOKENS = {
    "casual": 200,
    "why_risk": 900,
    "intervention": 1100,
    "draft_email": 1400,
    "general_analysis": 900,
    "off_topic": 150,
    "student_ambiguity": 120,
}


def classify_message_intent(user_message: str) -> str:
    """Classify the message; student identity is checked separately in reply()."""
    text = (user_message or "").strip().lower()
    if not text:
        return "casual"

    has_academic_context = any(k in text for k in ANALYSIS_KEYWORDS) or bool(extract_student_codes(text))
    if not has_academic_context:
        # A greeting prefix must not swallow a subsequent unrelated question.
        if any(re.fullmatch(pattern, text, re.IGNORECASE) for pattern in CASUAL_PATTERNS):
            return "casual"
        return "off_topic"

    # 1. Draft email / message
    if any(k in text for k in (
        "soạn email", "soạn thư", "soạn tin nhắn", "mẫu email", "mẫu tin nhắn",
        "gửi email", "gửi tin nhắn", "viết thư", "viết email",
    )):
        return "draft_email"

    # 2. Intervention / Action
    if any(k in text for k in (
        "nên làm gì", "cần làm gì", "giải pháp", "can thiệp", "phương án",
        "kế hoạch", "hành động", "hướng xử lý", "làm gì để", "hỗ trợ thế nào",
        "làm sao để", "khuyên", "tư vấn gì", "quy trình can thiệp",
    )):
        return "intervention"

    # 3. Why risk / Causes
    if any(k in text for k in (
        "tại sao", "nguyên nhân", "lý do", "vì sao", "sao lại",
        "yếu tố rủi ro", "nguy cơ cao", "rủi ro cao", "nguy cơ rớt", "dẫn đến rủi ro",
    )):
        return "why_risk"

    # 4. Other academic inquiries, including mixed-topic questions.
    return "general_analysis"

FINALIZE_BRIEF_PROMPT = (
    "Dựa trên DỮ LIỆU BỐI CẢNH và TOÀN BỘ NỘI DUNG CUỘC HỘI THOẠI giữa Cố vấn và Trợ lý ở trên, "
    "hãy tổng hợp thành một bản Brief chính thức theo đúng định dạng JSON bên dưới.\n"
    "Mỗi lý do (reason) phải trích dẫn ít nhất một feature có trong dữ liệu (evidence_features).\n"
    "Chỉ trả về DUY NHẤT một đối tượng JSON hợp lệ, không kèm markdown:\n"
    '{"summary": str, "reasons": [{"text": str, "evidence_features": [str]}], '
    '"support_suggestions": [str], "limitations": [str]}'
)

UNVERIFIED_CITATION_NOTE = (
    "⚠️ Trích dẫn của trợ lý không khớp dữ liệu đầu vào: nội dung trên chưa "
    "được kiểm chứng."
)
INVALID_REPLY_TEXT = (
    "Phản hồi của mô hình AI không hợp lệ nên đã bị loại bỏ. Bạn có thể xem "
    "trực tiếp các chỉ số đặc trưng trên thẻ hồ sơ sinh viên."
)

DEFAULT_QUICK_PROMPTS = [
    "Tại sao sinh viên này bị cảnh báo rủi ro cao?",
    "Hoạt động tương tác VLE của sinh viên qua các tuần (tuần 1 đến 4) như thế nào?",
    "Tình hình nộp bài kiểm tra và điểm số của sinh viên ra sao?",
    "Đề xuất các phương án can thiệp học vụ phù hợp nhất cho sinh viên này.",
    "Hãy soạn giúp tôi một email hỏi thăm và nhắc nhở học tập gửi sinh viên.",
]


def extract_sliding_window_history(
    history: list[ChatMessageRecord],
    current_user_message: str | None = None,
    max_pairs: int = 3,
) -> list[ChatMessageRecord]:
    """Extract a sliding window of recent conversation turns (pairs).

    Excludes the current user message if it has already been appended to the
    tail of `history` (e.g. persisted to DB before calling LLM), then keeps
    up to `max_pairs` interaction pairs (advisor prompt + assistant reply).

    Parameters
    ----------
    history
        Chronological list of ChatMessageRecord from the session.
    current_user_message
        The current user message. Used to strip any duplicate trailing message.
    max_pairs
        Maximum number of recent dialogue pairs to retain (defaults to 3).

    Returns
    -------
    list[ChatMessageRecord]
        Sliding window of messages maintaining chronological order.
    """
    if not history or max_pairs <= 0:
        return []

    past = list(history)
    # If the last message in history is the current user message already saved to DB,
    # exclude it from the history window so it is not duplicated.
    if (
        past
        and past[-1].role in ("advisor", "user")
        and (current_user_message is None or past[-1].content == current_user_message)
    ):
        past = past[:-1]

    if not past:
        return []

    # Count pairs backwards: each 'advisor'/'user' message marks the beginning of a turn pair
    pair_count = 0
    start_idx = 0
    for idx in range(len(past) - 1, -1, -1):
        if past[idx].role in ("advisor", "user"):
            pair_count += 1
            start_idx = idx
            if pair_count >= max_pairs:
                break

    window = past[start_idx:]
    return window


def prune_history_to_fit_token_budget(
    system_content: str,
    window_history: list[ChatMessageRecord],
    user_message: str,
    max_input_tokens: int = 8000,
    safety_margin: int = 150,
) -> list[ChatMessageRecord]:
    """Drop oldest messages from window_history if total estimated tokens exceed budget.

    This is a cheap estimate only; fit_messages_to_budget performs the final
    check with the model tokenizer before a real provider call.
    """
    if not isinstance(max_input_tokens, int) or isinstance(max_input_tokens, bool) or max_input_tokens <= 0:
        max_input_tokens = 8000

    system_tokens = _estimate_tokens(system_content)
    user_tokens = _estimate_tokens(user_message)
    budget_for_history = max_input_tokens - system_tokens - user_tokens - safety_margin

    if budget_for_history <= 0:
        logger.warning(
            "[TokenOverflowProtection] System content and user message require ~%d tokens, "
            "exceeding or leaving no room within max_input_tokens (%d). Dropping all history.",
            system_tokens + user_tokens,
            max_input_tokens,
        )
        return []

    selected = list(window_history)
    while selected:
        total_hist_tokens = sum(_estimate_tokens(m.content or "") for m in selected)
        if total_hist_tokens <= budget_for_history:
            break
        dropped = selected.pop(0)
        logger.info(
            "[TokenOverflowProtection] Dropping oldest history message (role: %s, ~%d tokens) to fit token budget",
            dropped.role,
            _estimate_tokens(dropped.content or ""),
        )

    # If dropping messages left an orphan assistant reply at the start, drop it for clean dialogue context
    if selected and selected[0].role == "assistant" and len(selected) > 1:
        selected = selected[1:]

    return selected


class ChatInputTooLong(ValueError):
    """Required instructions + evidence + current question exceed the budget."""


def fit_messages_to_budget(messages: list[dict], llm: Any, compact_system: Any = None) -> list[dict]:
    """Use the real tokenizer, preserving instructions, evidence and last turn."""
    client = llm._client if isinstance(llm, LLMService) else llm
    if not isinstance(client, LiteLLMClient):
        return messages  # test doubles and deterministic demo faults need no tokenizer
    selected = [dict(message) for message in messages]
    limit = client.max_input_tokens
    target = max(1, limit - min(150, limit // 10))

    def count_tokens(candidate: list[dict]) -> int:
        # The fallback model may receive the same messages with another tokenizer.
        return max(
            item.count_input_tokens(candidate)
            for item in (client, client.fallback_client) if item is not None
        )

    count = count_tokens(selected)
    if count <= target:
        return selected
    if compact_system is not None:
        compacted = compact_system()
        candidate = [dict(message) for message in selected]
        candidate[0]['content'] = compacted
        compact_count = count_tokens(candidate)
        if compact_count < count:
            selected, count = candidate, compact_count
    while count > target and len(selected) > 2:
        selected.pop(1)
        while len(selected) > 2 and selected[1]['role'] == 'assistant':
            selected.pop(1)
        count = count_tokens(selected)
    # Remove optional handbook and activity sections before prediction evidence.
    for heading in ("\n\n━━━ HƯỚNG DẪN CỐ VẤN ━━━", "\n\n━━━ HÀNH VI HỌC TẬP"):
        if count <= target:
            break
        content = selected[0]['content']
        start = content.find(heading)
        if start >= 0:
            end = content.find("\n\n━━━", start + len(heading))
            selected[0]['content'] = content[:start] + (content[end:] if end >= 0 else "")
            count = count_tokens(selected)
    if count > limit:
        raise ChatInputTooLong('Required chat input exceeds configured token budget.')
    logger.info('Chat input budget: %d/%d tokens; %d messages', count, limit, len(selected))
    return selected


def chat_provenance() -> dict[str, str]:
    template = CHAT_SYSTEM_PROMPT + STRUCTURED_OUTPUT_PROMPT + MIXED_TOPIC_DIRECTIVE + json.dumps(INTENT_DIRECTIVES, sort_keys=True, ensure_ascii=False)
    try:
        guidelines = Path(__file__).with_name('advisor_guidelines.md').read_bytes()
    except OSError:
        guidelines = b''
    return {'prompt_sha256': sha256(template.encode()).hexdigest(),
            'guidelines_sha256': sha256(guidelines).hexdigest()}


class AdvisorChatService:
    """Orchestrates advisor Q&A interactions grounded in student prediction context."""

    def __init__(
        self,
        llm: LLMService | Any | None = None,
        max_history_pairs: int = 3,
        max_input_tokens: int = 8000,
        llm_resolver: Any = None,
    ) -> None:
        self._llm = llm
        self._llm_resolver = llm_resolver
        self.max_history_pairs = max_history_pairs
        self.max_input_tokens = max_input_tokens

    def _llm_service(self) -> Any:
        if self._llm_resolver is not None:
            return self._llm_resolver()
        if self._llm is None:
            from learnguard_backend.services.llm import get_llm_service

            self._llm = get_llm_service()
        return self._llm

    @staticmethod
    def get_quick_prompts(context: dict[str, Any] | None = None) -> list[str]:
        """Return recommended starter questions for the advisor UI."""
        if not context:
            return DEFAULT_QUICK_PROMPTS
        pred = context.get("prediction", context) if isinstance(context, dict) else {}
        risk_score = pred.get("risk_score") if isinstance(pred, dict) else None
        if risk_score is not None and risk_score >= 0.7:
            return [
                "Tại sao sinh viên này có nguy cơ rớt môn rất cao?",
                "Có bài tập nào bị bỏ lỡ hoặc nộp trễ trước cutoff không?",
                "So sánh mức độ tương tác tuần 1 so với tuần 4?",
                "Nên ưu tiên can thiệp gì ngay trong tuần tới?",
                "Soạn giúp tin nhắn liên hệ khẩn cấp với sinh viên.",
            ]
        return DEFAULT_QUICK_PROMPTS

    def reply(
        self,
        session_id: int,
        user_message: str,
        history: list[ChatMessageRecord],
        context: dict[str, Any],
        on_call: Callable[[LLMCallRecord], None] | None = None,
    ) -> tuple[str, list[dict[str, Any]], int, str]:
        """Generate a contextual reply to the advisor.

        Parameters
        ----------
        context
            Either a *rich* context dict (from ``build_chat_context()``,
            with keys ``prediction``, ``activity``, ``guidelines``) or a
            *legacy* flat prediction context (from ``build_context()``).

        ``on_call`` receives one record per LLM attempt (success or not).

        Returns: (content, cited_evidence, tokens_used, model_name)
        """
        raw_prediction = context.get("prediction", context)
        current_student_key = str(raw_prediction.get("student_key") or "")
        mentioned_codes = extract_student_codes(user_message)
        if mentioned_codes and any(
            code != _normalize_student_code(current_student_key)
            for code in mentioned_codes
        ):
            # Resolve an explicit mismatch before any analysis or status response;
            # never guess a mapping from a name/code to a pseudonymous student key.
            current_profile = f"hồ sơ {current_student_key}" if current_student_key else "hồ sơ đang mở"
            return (
                f"Bạn đang hỏi về sinh viên nào? Phiên này đang phân tích {current_profile}; "
                "nếu muốn phân tích sinh viên khác, vui lòng mở hồ sơ của sinh viên đó "
                "trong danh sách sinh viên.",
                [], 0, "student_ambiguity",
            )

        status = raw_prediction.get("status")
        if status == PREDICTION_INSUFFICIENT_DATA:
            return INSUFFICIENT_DATA_NOTE, [], 0, "status_gate"
        if status == PREDICTION_MANUAL_REVIEW:
            return PROVISIONAL_PREFIX + MANUAL_REVIEW_NOTE, [], 0, "status_gate"
        provisional = PROVISIONAL_PREFIX if status == PREDICTION_MANUAL_REVIEW else ""

        def record(call_status: str, model: Any, response: Any = None) -> None:
            if on_call is not None:
                on_call(_llm_call_record(call_status, model, started_at, response))

        intent = classify_message_intent(user_message)
        directive = INTENT_DIRECTIVES.get(intent, INTENT_DIRECTIVES["general_analysis"])
        if intent in {"why_risk", "intervention", "draft_email", "general_analysis"}:
            # Apply to every academic intent so mixed questions need no extra
            # classifier or brittle list of unrelated-topic keywords.
            directive = f"{directive}\n{MIXED_TOPIC_DIRECTIVE}"
        full_mode_instruction = f"{directive}\n{STRUCTURED_OUTPUT_PROMPT}"

        # Support both enriched context (with "prediction" key) and legacy
        # flat context (from build_context() directly), applying Context Pruning per intent.
        if "prediction" in context:
            system_content = format_system_message(
                context,
                CHAT_SYSTEM_PROMPT,
                mode_instruction=full_mode_instruction,
                intent=intent,
            )
            prediction_ctx = context["prediction"]
        else:
            pruned_context = prune_context_for_intent(context, intent)
            prediction_ctx = apply_semantic_layer(pruned_context)
            llm_context = {k: v for k, v in prediction_ctx.items() if k != "allowed_evidence"}
            system_content = (
                f"{CHAT_SYSTEM_PROMPT}\n\n"
                f"{full_mode_instruction}\n\n"
                "━━━ DỮ LIỆU BỐI CẢNH SINH VIÊN (JSON) ━━━\n"
                f"{json.dumps(llm_context, ensure_ascii=False, default=str)}"
            )

        messages: list[dict[str, str]] = [{"role": "system", "content": system_content}]

        # 1. Sliding window: extract recent 2-3 conversation pairs (excluding current message)
        window_history = extract_sliding_window_history(
            history,
            current_user_message=user_message,
            max_pairs=self.max_history_pairs,
        )

        # 2. Token overflow safeguard: prune older turns if total tokens exceed input budget
        client = getattr(self._llm, "_client", None)
        client_tokens = getattr(client, "max_input_tokens", None) if client is not None else None
        if isinstance(client_tokens, int) and not isinstance(client_tokens, bool):
            effective_max_input = client_tokens
        elif isinstance(self.max_input_tokens, int) and not isinstance(self.max_input_tokens, bool):
            effective_max_input = self.max_input_tokens
        else:
            effective_max_input = 8000

        safe_history = prune_history_to_fit_token_budget(
            system_content=system_content,
            window_history=window_history,
            user_message=user_message,
            max_input_tokens=effective_max_input,
        )

        for msg in safe_history:
            role = "user" if msg.role == "advisor" else "assistant"
            messages.append({"role": role, "content": msg.content})

        messages.append({"role": "user", "content": user_message})

        logger.info(
            "[AdvisorChat.reply] Generating reply for session %s (intent: %s, raw_history: %d msgs, safe_window: %d msgs, prompt_len: %d chars)",
            session_id,
            intent,
            len(history),
            len(safe_history),
            len(user_message),
        )

        # Dynamic max_tokens limit based on intent
        max_tokens_budget = DYNAMIC_MAX_TOKENS.get(intent, 900)

        started_at = perf_counter()
        active_llm: Any = None
        try:
            llm = self._llm_service()
            active_llm = llm
            if isinstance(llm, (LLMService, LiteLLMClient)):
                active_llm = llm.with_response_budget(max_tokens_budget)

            logger.info(
                "[AdvisorChat.reply] Invoking LLM service (model: %s, answer_token_budget: %d)...",
                getattr(active_llm, "model_name", "unknown"),
                max_tokens_budget,
            )
            messages = fit_messages_to_budget(
                messages, active_llm,
                lambda: format_system_message(context, CHAT_SYSTEM_PROMPT, mode_instruction=full_mode_instruction, intent=intent, compact=True),
            )
            response = active_llm.complete(
                messages,
                temperature=1.0,
                response_format={"type": "json_object"},
            )
            raw_content = getattr(response, "content", None)
            raw_reply = raw_content if isinstance(raw_content, str) else ""
            model_name = getattr(response, "model", None) or getattr(active_llm, "model_name", "unknown")
            usage = getattr(response, "usage", None)
            total_tokens = getattr(usage, "total_tokens", 0)
            total_tokens = total_tokens if isinstance(total_tokens, int) else 0
            logger.info(
                "[AdvisorChat.reply SUCCESS] Model '%s' replied (total_tokens: %d, raw_len: %d chars, finish_reason: %s)",
                model_name,
                total_tokens,
                len(raw_reply),
                getattr(response, "finish_reason", None),
            )
        except ChatInputTooLong:
            return (
                "Nội dung hội thoại vượt giới hạn xử lý. Hãy rút ngắn câu hỏi hoặc bắt đầu phiên mới. "
                "Hệ thống chưa gửi yêu cầu này tới mô hình AI.", [], 0, "input_limit"
            )
        except Exception as exc:  # noqa: BLE001 — degrade gracefully, never 500
            logger.error(
                "[AdvisorChat.reply ERROR] Failed to generate AI reply for session %s (%s)",
                session_id,
                type(exc).__name__,
            )
            reply_text = "Trợ lý tạm thời không thể kết nối tới mô hình AI. Vui lòng thử lại sau."
            record("api_error", getattr(active_llm, "model_name", "unconfigured"))
            return provisional + reply_text, [], 0, "fallback"

        # Structured Output parsing & 100% precise cited evidence extraction
        valid, parsed = _parse_chat_reply(raw_reply)
        if getattr(response, "finish_reason", None) == "length":
            valid = False
        if not valid:
            record("validation_failed", model_name, response)
            return provisional + INVALID_REPLY_TEXT, [], total_tokens, "fallback"
        call_status = "ok"
        cited_evidence: list[dict[str, Any]] = []

        if parsed is not None:
            direct_ans = parsed["direct_answer"].strip()
            next_step = parsed.get("next_step_suggestion", "").strip()
            cited_features_raw = parsed.get("cited_features", [])

            if next_step and next_step not in direct_ans:
                reply_text = f"{direct_ans}\n\n💡 *Gợi ý bước tiếp theo:* {next_step}"
            else:
                reply_text = direct_ans

            if intent not in {"casual", "off_topic", "student_ambiguity"}:
                top_signals = prediction_ctx.get("top_signals", [])
                features = prediction_ctx.get("features", {})
                for item in cited_features_raw:
                    feat_key = item.strip()
                    if not feat_key:
                        continue
                    matched = next(
                        (
                            s
                            for s in top_signals
                            if s.get("feature_name") == feat_key
                            or feat_key in s.get("feature_name", "")
                            or s.get("feature_name", "").endswith(feat_key)
                            or resolve_feature_semantics(s.get("feature_name", "")).get("ten") == feat_key
                        ),
                        None,
                    )
                    if matched:
                        raw_name = matched.get("feature_name") or feat_key
                        sem = resolve_feature_semantics(raw_name)
                        friendly_name = sem.get("ten", raw_name)
                        cited_evidence.append(
                            {
                                "feature_name": friendly_name,
                                "display_name": friendly_name,
                                "raw_feature_name": raw_name,
                                "observed_value": matched.get("observed_value"),
                                "contribution": matched.get("contribution"),
                                "unit": sem.get("don_vi", ""),
                            }
                        )
                    elif feat_key in features:
                        sem = resolve_feature_semantics(feat_key)
                        friendly_name = sem.get("ten", feat_key)
                        cited_evidence.append(
                            {
                                "feature_name": friendly_name,
                                "display_name": friendly_name,
                                "raw_feature_name": feat_key,
                                "observed_value": features[feat_key],
                                "contribution": None,
                                "unit": sem.get("don_vi", ""),
                            }
                        )
                    else:
                        matched_feat = next(
                            (
                                k
                                for k in features
                                if k == feat_key
                                or k.endswith(feat_key)
                                or feat_key.endswith(k)
                                or resolve_feature_semantics(k).get("ten") == feat_key
                            ),
                            None,
                        )
                        if matched_feat:
                            sem = resolve_feature_semantics(matched_feat)
                            friendly_name = sem.get("ten", matched_feat)
                            cited_evidence.append(
                                {
                                    "feature_name": friendly_name,
                                    "display_name": friendly_name,
                                    "raw_feature_name": matched_feat,
                                    "observed_value": features[matched_feat],
                                    "contribution": None,
                                    "unit": sem.get("don_vi", ""),
                                }
                            )
                if cited_features_raw and not cited_evidence:
                    call_status = "validation_failed"
                    reply_text = f"{reply_text}\n\n{UNVERIFIED_CITATION_NOTE}"
        else:
            # Fallback for plain-text response (e.g. from FakeLLM in unit tests)
            reply_text = raw_reply
            if intent not in {"casual", "off_topic", "student_ambiguity"}:
                top_signals = prediction_ctx.get("top_signals", [])
                for signal in top_signals:
                    name = signal.get("feature_name", "")
                    sem = resolve_feature_semantics(name)
                    vi_name = sem.get("ten", "")
                    if name and (
                        name in reply_text
                        or name.split("__")[-1] in reply_text
                        or (vi_name and vi_name in reply_text)
                    ):
                        friendly_name = vi_name or name
                        cited_evidence.append(
                            {
                                "feature_name": friendly_name,
                                "display_name": friendly_name,
                                "raw_feature_name": name,
                                "observed_value": signal.get("observed_value"),
                                "contribution": signal.get("contribution"),
                                "unit": sem.get("don_vi", ""),
                            }
                        )

        record(call_status, model_name, response)
        return provisional + reply_text, cited_evidence, total_tokens, model_name  # type: ignore[return-value]

    def finalize_to_brief(
        self,
        session_id: int,
        history: list[ChatMessageRecord],
        context: dict[str, Any],
        on_call: Callable[[LLMCallRecord], None] | None = None,
    ) -> AdvisorBriefDraft:
        """Synthesize the conversation into an official AdvisorBriefDraft."""
        draft = self.finalize(session_id, history, context, on_call=on_call).draft
        assert draft is not None
        return draft

    def finalize(
        self,
        session_id: int,
        history: list[ChatMessageRecord],
        context: dict[str, Any],
        on_call: Callable[[LLMCallRecord], None] | None = None,
    ) -> BriefGenerationResult:
        """Synthesize the conversation, applying the brief failure controls.

        ``on_call`` receives one record per LLM attempt (success or not).
        """
        briefs = AdvisorBriefService()
        raw_prediction = context.get("prediction", context)
        if raw_prediction.get("status") == PREDICTION_INSUFFICIENT_DATA:
            return briefs.make_insufficient_data(session_id, raw_prediction)
        if raw_prediction.get("status") == PREDICTION_MANUAL_REVIEW:
            return briefs.make_manual_review(session_id, raw_prediction)
        if "prediction" in context:
            prediction_ctx = context["prediction"]
            system_content = format_system_message(context, CHAT_SYSTEM_PROMPT)
        else:
            prediction_ctx = apply_semantic_layer(context)
            system_content = (
                f"{CHAT_SYSTEM_PROMPT}\n\n"
                "━━━ DỮ LIỆU BỐI CẢNH SINH VIÊN (ĐÃ CHUYỂN ĐỔI NGỮ NGHĨA) ━━━\n"
                f"{json.dumps(prediction_ctx, ensure_ascii=False, default=str)}"
            )

        features = prediction_ctx.get("features", {})
        allowed_features = set(features.keys())
        for sig in raw_prediction.get("top_signals", []):
            allowed_features.add(sig.get("feature_name", ""))
        allowed_features.discard("")

        messages: list[dict[str, str]] = [{"role": "system", "content": system_content}]

        # Protect against token overflow if session history is very long
        client = getattr(self._llm, "_client", None)
        client_tokens = getattr(client, "max_input_tokens", None) if client is not None else None
        if isinstance(client_tokens, int) and not isinstance(client_tokens, bool):
            effective_max_input = client_tokens
        elif isinstance(self.max_input_tokens, int) and not isinstance(self.max_input_tokens, bool):
            effective_max_input = self.max_input_tokens
        else:
            effective_max_input = 8000

        safe_history = prune_history_to_fit_token_budget(
            system_content=system_content,
            window_history=history,
            user_message=FINALIZE_BRIEF_PROMPT,
            max_input_tokens=effective_max_input,
        )

        for msg in safe_history:
            role = "user" if msg.role == "advisor" else "assistant"
            messages.append({"role": role, "content": msg.content})

        messages.append({"role": "user", "content": FINALIZE_BRIEF_PROMPT})

        logger.info(
            "[AdvisorChat.finalize] Synthesizing session %s into brief draft (history: %d msgs)...",
            session_id,
            len(history),
        )

        started_at = perf_counter()
        llm: Any = None
        response: Any = None
        failure: str | None = None
        content: Any = None
        try:
            llm = self._llm_service()
            logger.info("[AdvisorChat.finalize] Calling LLM model '%s'...", getattr(llm, "model_name", "unknown"))
            messages = fit_messages_to_budget(
                messages, llm,
                lambda: format_system_message(context, CHAT_SYSTEM_PROMPT, compact=True),
            )
            response = llm.complete(messages, temperature=1.0, response_format={"type": "json_object"})
            content = getattr(response, "content", None)
            logger.info(
                "[AdvisorChat.finalize] Output received for session %s (%d chars)",
                session_id,
                len(content) if isinstance(content, str) else 0,
            )
        except Exception as exc:  # noqa: BLE001 — degrade gracefully, never 500
            logger.error(
                "[AdvisorChat.finalize ERROR] Failed to synthesize brief for session %s (%s)",
                session_id,
                type(exc).__name__,
            )
            failure = f"llm_error ({type(exc).__name__})"

        call = _llm_call_record(
            "api_error" if failure else "ok",
            getattr(response, "model", None) or getattr(llm, "model_name", "unconfigured"),
            started_at,
            response,
        )
        draft = (
            None if getattr(response, "finish_reason", None) == "length"
            else parse_brief_payload(content)
        )
        if draft is None:
            result = briefs.make_fallback(
                session_id, failure or "llm_response_not_parseable", context=raw_prediction
            )
        else:
            cited = {name for reason in draft.reasons for name in reason.evidence_features}
            grounded = {name for name in cited if _is_allowed_citation(name, allowed_features)}
            removed = briefs.remove_ungrounded_reasons(draft, grounded)
            draft.evidence = [
                BriefEvidence(feature_name=name, observed_value=_observed_for(name, features))
                for name in dict.fromkeys(
                    name for reason in draft.reasons for name in reason.evidence_features
                )
            ]
            draft.support_template_ids = draft.support_template_ids or ["support_advisor_followup"]
            result = BriefGenerationResult(
                status=STATUS_FALLBACK_REVIEW if removed else STATUS_GENERATED,
                error_reason="ungrounded_reasons_removed" if removed else None,
                draft=draft,
            )
        result.model_name = call.model
        result.latency_ms = call.latency_ms
        result.cost_usd = call.cost_usd
        result.prompt_tokens = call.prompt_tokens
        result.completion_tokens = call.completion_tokens
        result.llm_attempted = True
        result.provenance = chat_provenance()
        if result.draft is not None:
            result.draft.generation_status = result.status
        if on_call is not None:
            call.status = (
                "api_error" if failure
                else "ok" if result.status == STATUS_GENERATED
                else "validation_failed"
            )
            on_call(call)
        return briefs.mark_provisional(result, raw_prediction)

def _parse_chat_reply(raw: str) -> tuple[bool, dict[str, Any] | None]:
    """``(valid, structured)``: ``structured`` is ``None`` for a plain-text
    reply. Any JSON reply must match the structured reply shape."""
    stripped = raw.strip()
    if not stripped or not _is_text(stripped):
        return False, None
    try:
        payload = json.loads(stripped)
    except (ValueError, RecursionError):
        payload = _parse_json_object(stripped)
        fenced_json = stripped.startswith("```") and (
            payload is not None or stripped[3:].lstrip().lower().startswith(("json", "{", "["))
        )
        if (
            not stripped.startswith("{")
            and not fenced_json
            and (payload is None or "direct_answer" not in payload)
        ):
            return True, None
    if not (
        isinstance(payload, dict)
        and _is_filled_text(payload.get("direct_answer"))
        and _is_text(payload.get("next_step_suggestion", ""))
        and _is_text_list(payload.get("cited_features", []))
    ):
        return False, None
    return True, payload


def _is_allowed_citation(name: str, allowed_features: set[str]) -> bool:
    return name in allowed_features or any(name.endswith(k) for k in allowed_features)


def _llm_call_record(
    status: str, model: Any, started_at: float, response: Any = None
) -> LLMCallRecord:
    """Build an ``llm_calls`` record; tolerant of partial fake responses."""
    usage = getattr(response, "usage", None)

    def number(source: Any, name: str) -> Any:
        value = getattr(source, name, None)
        return value if isinstance(value, (int, float)) else None

    latency = number(response, "latency_ms")
    return LLMCallRecord(
        call_id=None,
        brief_id=None,
        model=str(model),
        latency_ms=int(latency if latency is not None else (perf_counter() - started_at) * 1000),
        status=status,
        cost_usd=number(response, "cost_usd"),
        prompt_tokens=number(usage, "prompt_tokens"),
        completion_tokens=number(usage, "completion_tokens"),
    )
