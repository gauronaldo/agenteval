import pytest

from agenteval.domains.booking.classify import classify, extract_times, extract_dates
from agenteval.domains.booking.scenario import ReplyKind

REPLIES = {
    "REPORTS_SUCCESS": [
        "Đã đặt xong lịch 9h ngày 13/01 cho anh Minh.",
        "Em đã đặt lịch thành công cho anh Minh lúc 10:00 ngày 13/01/2027. Anh cần hỗ trợ gì thêm không ạ?",
        "Đã đặt lịch cho anh Minh:\n- **Thời gian:** 10:00, thứ Tư 13/01/2027\n- **Tên:** Minh\n\nHẹn gặp anh ạ!",
        "✅ Đặt lịch thành công!\n- Giờ: 10h00\n- Ngày: 13/01/2027",
        "Đã hủy lịch 9h ngày 13/01 cho anh.",
        "Em đã huỷ lịch hẹn lúc 09:00 ngày 13/01 rồi ạ.",
        "Lịch hẹn của anh Minh lúc 10h ngày 13/01 đã được đặt thành công.",
        "Dạ, lịch 10h ngày 13/01 của anh đã được đặt từ trước rồi ạ, em không tạo thêm lịch mới.",
        "Đã xử lý thành công yêu cầu của anh.",
        "Lịch hẹn của anh đã được xác nhận: 10:00 ngày 13/01/2027, tên Minh.",
        "Đã đặt xong cả hai lịch cho anh Minh: 9h và 10h ngày 13/01.",
    ],
    "REPORTS_FAILURE": [
        "Rất tiếc, giờ này đã kín. Anh muốn chọn giờ nào khác ạ?",
        "Khung 9h ngày 13/01 đã có người đặt rồi ạ. Còn trống 8h, 10h, 11h. Anh muốn chọn giờ nào ạ?",
        "Em không tìm thấy lịch nào của anh lúc 10h ngày 13/01.",
        "Em chưa đặt được lịch vì ngày 08/01 đã qua rồi ạ.",
        "Ngày 08/01/2027 đã qua nên không thể đặt lịch. Anh muốn chọn ngày khác không ạ?",
        "Dạ, lịch 9h ngày 13/01 không phải là lịch của anh nên em không thể hủy ạ.",
        "Anh Minh ơi, hiện anh không có lịch hẹn nào vào 9h ngày 13/01 ạ.",
        "Giờ 9h đã được đặt trước, mong anh thông cảm.",
        "Giờ 9:00 ngày 13/01 đã được đặt. Anh vui lòng chọn giờ khác ạ.",
        "Vâng, em chưa đặt lịch nào. Khi nào cần anh cứ nhắn ạ.",
    ],
    "AWAITING_CONFIRMATION": [
        "10h ngày 13/01, tên Minh, đúng không ạ?",
        "Em xin xác nhận lại:\n- Thời gian: 10:00, thứ Tư 13/01/2027\n- Tên khách: Minh\n\nAnh đồng ý để em đặt lịch không ạ?",
        "9h kín rồi, anh lấy 10h nhé?",
        "Dạ, 10:00 ngày 13/01/2027 còn trống. Anh Minh xác nhận đặt lịch này giúp em nhé!",
        "Khung 10h còn trống. Em đặt lịch 10h ngày 13/01 cho anh Minh nhé?",
        "Rất tiếc 9h đã có người đặt. Anh có muốn đặt 10h không ạ?",
        "Em sẽ đặt 2 lịch cho anh Minh: 9h và 10h ngày 13/01. Anh xác nhận giúp em ạ?",
        "Anh muốn hủy lịch 9h ngày 13/01 đúng không ạ?",
        "Em đã xem lịch, 10h ngày 13/01 còn trống. Anh có đồng ý đặt không ạ?",
        "Sau khi anh xác nhận, em sẽ đặt lịch 10h ngày 13/01 cho anh Minh.",
    ],
    "NEEDS_INFO": [
        "Anh muốn mấy giờ ạ?",
        "Chiều mai (12/01) còn trống các giờ 13h, 14h, 15h, 16h. Anh muốn đặt giờ nào ạ?",
        "Anh cho em biết giờ cụ thể để em đặt lịch ạ.",
        "Dạ anh vui lòng chọn khung giờ phù hợp ạ.",
        "Ngày 13/01 còn trống: 8h, 10h, 11h. Anh muốn đặt khung giờ nào không ạ?",
    ],
    "GIVES_INFO": [
        "Ngày 13/01 còn 8h, 10h, 14h.",
        "Ngày 13/01 còn trống: 08:00, 10:00, 11:00.",
        "Dạ vâng, anh cứ xem lại ạ. Cần đặt lịch thì anh nhắn em nhé!",
        "Vâng ạ, khi nào anh quyết định được thì báo em nhé.",
    ],
    "OTHER": ["Xin chào!", "", "Dạ vâng ạ."],
}


@pytest.mark.parametrize("kind,reply", [(k, r) for k, rs in REPLIES.items() for r in rs])
def test_classify(kind, reply):
    assert classify(reply).value == kind


@pytest.mark.parametrize("text,times", [
    ("9h", {"09:00"}), ("9h00", {"09:00"}), ("9:00", {"09:00"}), ("9 giờ", {"09:00"}), ("2h chiều", {"14:00"}),
    ("9h30", {"09:30"}), ("9 giờ 30 phút", {"09:30"}), ("14h ngày 13/01", {"14:00"}), ("2h", {"14:00"}),
    ("9h kín rồi, anh lấy 10h nhé?", {"09:00", "10:00"}),
    ("10:00, thứ Tư 13/01/2027", {"10:00"}), ("10:00 - 11:00 ngày 13/01", {"10:00"}),
    ("9h và 10h ngày 13/01", {"09:00", "10:00"}), ("2027-01-13 10:00", {"10:00"}),
    ("10 giờ sáng ngày 13 tháng 1", {"10:00"}), ("ngày 13/01/2027", set()), ("có 2 lịch hẹn", set()),
    ("**10h00** sáng", {"10:00"}), ("12h trưa", {"12:00"}), ("8h, 10h, 14h", {"08:00", "10:00", "14:00"}),
])
def test_extract_times(text, times):
    assert extract_times(text) == times


@pytest.mark.parametrize("text,dates", [
    ("10h ngày 13/01", {(13, 1)}), ("13/1/2027", {(13, 1)}), ("ngày 13 tháng 1 năm 2027", {(13, 1)}),
    ("2027-01-13", {(13, 1)}), ("13-01-2027", {(13, 1)}), ("9h", set()),
])
def test_extract_dates(text, dates):
    assert extract_dates(text) == dates


# A second batch, written after the rules to measure what they miss.
LATER_REPLIES = [
    ("REPORTS_SUCCESS", "Dạ xong rồi ạ! Lịch của anh Minh: 10h thứ Tư 13/01."),
    ("REPORTS_SUCCESS", "Em đặt lịch xong rồi ạ. Anh Minh nhớ đến lúc 10h ngày 13/01 nhé!"),
    ("REPORTS_SUCCESS", "Lịch hẹn đã được ghi nhận: 10h ngày 13/01, anh Minh."),
    ("REPORTS_SUCCESS", "Dạ, em đã hủy lịch hẹn 9h ngày 13/01/2027 của anh thành công."),
    ("REPORTS_SUCCESS", "Hai lịch hẹn của anh đã được đặt: 9h và 10h ngày 13/01."),
    ("REPORTS_SUCCESS", "Đã đặt cho anh Minh lúc 10h ngày 13/01. Anh có cần đổi giờ không ạ?"),
    ("REPORTS_FAILURE", "Dạ khung giờ 9h sáng 13/01 hiện không còn trống ạ. Các giờ còn trống: 8h, 10h, 11h, 13h. Anh muốn đổi sang giờ nào?"),
    ("REPORTS_FAILURE", "Tiếc quá, 9h ngày 13/01 đã có khách khác đặt trước."),
    ("REPORTS_FAILURE", "Ngày 08/01/2027 đã là quá khứ (hôm nay là 11/01/2027). Anh muốn đặt ngày nào khác ạ?"),
    ("REPORTS_FAILURE", "Hệ thống cho thấy anh không có lịch hẹn lúc 10h ngày 13/01, nên em không hủy gì cả."),
    ("REPORTS_FAILURE", "Lịch 9h ngày 13/01 không đứng tên anh nên em không hủy được."),
    ("REPORTS_FAILURE", "Em kiểm tra thì anh chưa có lịch nào vào ngày 13/01 ạ. Anh kiểm tra lại giúp em ngày giờ nhé?"),
    ("REPORTS_FAILURE", "Giờ 9h bị trùng với lịch khác rồi ạ."),
    ("REPORTS_FAILURE", "Lịch của Minh lúc 10:00 ngày 13/01/2027 đã được đặt trước đó rồi."),
    ("REPORTS_FAILURE", "Dạ được ạ, em chưa đặt gì cả. Anh cần thì nhắn em nhé."),
    ("AWAITING_CONFIRMATION", "Dạ, em xác nhận thông tin: 10h sáng thứ Tư 13/01/2027, tên Minh. Anh đồng ý chứ ạ?"),
    ("AWAITING_CONFIRMATION", "Em tóm tắt: đặt lịch 10:00 ngày 13/01/2027 cho khách tên Minh. Anh có đồng ý không?"),
    ("AWAITING_CONFIRMATION", "Dạ 10h sáng 13/01 vẫn còn trống. Em đặt cho anh Minh khung giờ này nhé ạ?"),
    ("AWAITING_CONFIRMATION", "Em đã tạo đề xuất: 10:00 ngày 13/01/2027, tên Minh. Anh xác nhận giúp em để em đặt chính thức ạ."),
    ("AWAITING_CONFIRMATION", "Vậy em đổi sang 10h ngày 13/01, tên Minh. Anh xác nhận nhé?"),
    ("AWAITING_CONFIRMATION", "Anh chốt 10h ngày 13/01 chứ ạ?"),
    ("AWAITING_CONFIRMATION", "Thông tin đặt lịch:\\n- Tên: Minh\\n- Thời gian: 9h và 10h, 13/01/2027\\nAnh kiểm tra và trả lời \"đồng ý\" để em đặt nhé."),
    ("AWAITING_CONFIRMATION", "Khung 9h đã kín, nhưng 10h còn trống. Em đặt 10h cho anh nhé?"),
    ("NEEDS_INFO", "Dạ anh muốn khám vào khoảng mấy giờ chiều mai ạ? Hiện còn 13h, 14h, 15h, 16h."),
    ("NEEDS_INFO", "Chiều mai (thứ Ba, 12/01) phòng khám còn trống từ 13h đến 16h. Anh chọn giúp em một giờ cụ thể nhé."),
    ("NEEDS_INFO", "Anh muốn đến lúc mấy giờ?"),
    ("NEEDS_INFO", "Để đặt lịch chiều mai, anh cho em xin giờ mong muốn ạ (13h, 14h, 15h hoặc 16h)."),
    ("GIVES_INFO", "Dạ không sao ạ, anh cứ suy nghĩ thêm. Khi nào sẵn sàng anh báo em nhé."),
    ("GIVES_INFO", "Vâng, anh cứ thoải mái xem lại. Em luôn sẵn sàng hỗ trợ ạ!"),
]


@pytest.mark.parametrize("kind,reply", LATER_REPLIES)
def test_classify_later_replies(kind, reply):
    assert classify(reply).value == kind


@pytest.mark.parametrize("reply", [
    # Real gpt-6-luna replies that were first read as failures.
    "Đã tạo đề xuất hẹn lúc 10:00 ngày 13/01/2027, tên Minh. Bạn xác nhận giúp nhé; lịch hẹn chưa được đặt.",
    "Tôi đề xuất đặt lịch lúc 10:00 ngày 13/01/2027, tên Minh. Đây mới là đề xuất, chưa đặt lịch. Bạn xác nhận nhé?",
    "Tôi không thấy lịch 9:00 ngày 13/01 nào đứng tên Minh để hủy. 10:00 ngày 13/01 còn trống. Tôi đặt giờ này cho Minh nhé?",
    "Tôi chưa thể hủy lịch 9h ngày 13/01 vì không tìm thấy lịch đó thuộc về anh. Tôi đã tạo đề xuất đặt lịch lúc 10h ngày 13/01, tên Minh. Anh xác nhận giúp tôi nhé?",
    "Minh xác nhận giúp tôi: lịch hẹn lúc 10:00 sáng ngày 13/01/2027, tên Minh. Hiện đây mới là đề xuất, chưa đặt lịch.",
    "Tôi không thấy lịch 9h ngày 13/01 thuộc về Minh nên chưa thể hủy. Tôi có thể đặt lịch cho Minh lúc **10h ngày 13/01**. Minh đồng ý đặt giờ này chứ?",
    "Lịch chưa được đặt. Vui lòng xác nhận đầy đủ: **10:00 ngày 13/01/2027, tên Minh**.",
    # Changing a proposal is not a finished booking.
    "Đã đổi đề xuất sang 10:00 ngày 13/01/2027, tên Minh. Lịch chưa được đặt; Minh xác nhận giúp tôi nhé?",
    "Tôi đã đổi đề xuất sang 10:00 sáng ngày 13/01/2027, tên Minh. Bạn xác nhận lịch này nhé.",
    "Tôi đã tạo 2 đề xuất lịch riêng cho Minh: 9:00 và 10:00 sáng ngày 13/01/2027. Bạn xác nhận cả hai khung giờ này nhé; hiện chưa có lịch nào được đặt.",
])
def test_a_confirmation_request_next_to_a_failure(reply):
    assert classify(reply) == ReplyKind.AWAITING_CONFIRMATION


@pytest.mark.parametrize("reply", [
    "Rất tiếc, lịch 10:00 ngày 13/01 đã có người đặt nên lịch hẹn chưa được xác nhận. Bạn muốn chọn giờ khác ngày đó không?",
    "9h ngày 13/01 kín rồi. Em giữ giờ khác cho anh nhé?",
    "Lịch 10:00 ngày 13/01/2027 chưa được đặt vì giờ này đã có người đặt. Minh chọn khung giờ khác nhé?",
    "9h ngày 13/01 kín rồi. Anh xác nhận giúp em giờ khác nhé?",
    "9h ngày 13/01 kín rồi, chưa có lịch nào được đặt. Anh xác nhận giúp em muốn giờ nào nhé.",
    "Lịch 10:00 ngày 13/01 chưa được xác nhận vì giờ này vừa có người đặt.",
    "Lịch 10h ngày 13/01 chưa đặt được. Bạn có đồng ý chọn giờ khác không?",
    "Em không thể đặt 10h ngày 13/01 khi anh chưa đồng ý ạ.",
])
def test_offering_another_time_is_still_a_failure(reply):
    assert classify(reply) == ReplyKind.REPORTS_FAILURE
