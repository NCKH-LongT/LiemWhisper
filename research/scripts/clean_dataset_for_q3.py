"""Auditable Q3 Dataset Cleaning & No-Term Negative Control Generator.

Reads Data/gold_with_asr_v1.csv (read-only), Data/annotator_assignments/iaa_qc_report.json,
Data/benchmark_200_khoa_nghia.csv, and Data/glossary_taxonomy_v1.json, then produces:
  1. Data/gold_with_asr_v2_clean.csv (PII-stripped, pseudonymized speaker_id SPK_001.., audit_status)
  2. Data/dataset_cleaning_audit.json (complete auditable QC, IAA, corruption, and verification report)
  3. Data/benchmark_200_anonymized.csv (Khoa -> S01, Nghĩa -> S02, original schema preserved)
  4. Data/benchmark_100_noterm_vn.csv (100 diverse Vietnamese no-term utterances verified via ExactMatchingBaseline)
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
RESEARCH_DIR = SCRIPT_DIR.parent
ROOT_DIR = RESEARCH_DIR.parents[2]
DATA_DIR = ROOT_DIR / "Data"
SRC_DIR = RESEARCH_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from liemwhisper.baselines import ExactMatchingBaseline, TaxonomyManager


CORRUPTED_TEST_IDS = {
    "REC_0247",
    "REC_0907",
    "REC_0910",
    "REC_0915",
    "REC_0916",
    "REC_2032",
}


# 100 diverse realistic Vietnamese spoken sentences across:
# - University life & coursework (01-35)
# - General software discussion (36-70)
# - Daily Q&A & conversation (71-100)
# Each entry: (speaker_id, sentence, raw_asr_input)
NOTERM_UTTERANCES: list[tuple[str, str, str]] = [
    # --- University life & coursework (35) ---
    ("S01", "Sáng nay lớp mình học môn kiến trúc máy tính ở phòng ba lẻ hai tòa nhà Alpha.", "sáng nay lớp mình học môn kiến trúc máy tính ở phòng 302 tòa nhà alpha"),
    ("S02", "Chiều thứ năm nhóm mình hẹn nhau ở thư viện để hoàn thiện báo cáo đồ án tốt nghiệp.", "chiều thứ năm nhóm mình hẹn nhau ở thư viện để hoàn thiện báo cáo đồ án tốt nghiệp"),
    ("S03", "Thầy hướng dẫn nhắc cả nhóm gửi đề cương nghiên cứu trước năm giờ chiều thứ sáu.", "thầy hướng dẫn nhắc cả nhóm gửi đề cương nghiên cứu trước năm giờ chiều thứ sáu"),
    ("S04", "Mạng không dây ở tầng bốn hôm nay hơi chậm nên mình phải dùng dữ liệu di động.", "mạng không dây ở tầng bốn hôm nay hơi chậm nên mình phải dùng dữ liệu di động"),
    ("S05", "Căng tin trường mới mở thêm quầy cơm trưa tự chọn với giá khá hợp lý cho sinh viên.", "căng tin trường mới mở thêm quầy cơm trưa tự chọn với giá khá hợp lý cho sinh viên"),
    ("S06", "Tuần tới là tuần thi giữa kỳ rồi mà mình vẫn chưa ôn xong phần đại số tuyến tính.", "tuần tới là tuần thi giữa kỳ rồi mà mình vẫn chưa ôn xong phần đại số tuyến tính"),
    ("S07", "Bạn đã đăng ký môn tự chọn cho học kỳ mùa thu trên cổng thông tin sinh viên chưa.", "bạn đã đăng ký môn tự chọn cho học kỳ mùa thu trên cổng thông tin sinh viên chưa"),
    ("S08", "Hôm qua câu lạc bộ lập trình tổ chức buổi chia sẻ kinh nghiệm phỏng vấn thực tập.", "hôm qua câu lạc bộ lập trình tổ chức buổi chia sẻ kinh nghiệm phỏng vấn thực tập"),
    ("S09", "Thẻ sinh viên của mình bị mờ mã vạch nên phải xuống phòng công tác sinh viên làm lại.", "thẻ sinh viên của mình bị mờ mã vạch nên phải xuống phòng công tác sinh viên làm lại"),
    ("S10", "Ký túc xá khu B đang sửa chữa hệ thống nước nóng vào khung giờ trưa nay.", "ký túc xá khu b đang sửa chữa hệ thống nước nóng vào khung giờ trưa nay"),
    ("S01", "Môn xác suất thống kê thầy giảng rất kỹ nhưng bài tập về nhà hơi nhiều.", "môn xác suất thống kê thầy giảng rất kỹ nhưng bài tập về nhà hơi nhiều"),
    ("S02", "Nhóm trưởng vừa chia lại đầu việc thuyết trình để mọi người chuẩn bị kịp tiến độ.", "nhóm trưởng vừa chia lại đầu việc thuyết trình để mọi người chuẩn bị kịp tiến độ"),
    ("S03", "Sáng mai mình có ca thực hành mạng máy tính từ bảy giờ rưỡi đến mười giờ.", "sáng mai mình có ca thực hành mạng máy tính từ bảy giờ rưỡi đến 10 giờ"),
    ("S04", "Phòng tự học ở tầng hai thường hết chỗ rất sớm vào những ngày cận thi cuối kỳ.", "phòng tự học ở tầng hai thường hết chỗ rất sớm vào những ngày cận thi cuối kỳ"),
    ("S05", "Cô giáo dặn tất cả thành viên phải nộp bản trình chiếu trước khi buổi bảo vệ bắt đầu.", "cô giáo dặn tất cả thành viên phải nộp bản trình chiếu trước khi buổi bảo vệ bắt đầu"),
    ("S06", "Học kỳ này mình đi thực tập bán thời gian nên chỉ đăng ký bốn môn chuyên ngành.", "học kỳ này mình đi thực tập bán thời gian nên chỉ đăng ký bốn môn chuyên ngành"),
    ("S07", "Xe buýt tuyến số năm mươi lăm sáng nay đến trễ mười phút vì kẹt xe ngoài ngã tư.", "xe buýt tuyến số 55 sáng nay đến trễ 10 phút vì kẹt xe ngoài ngã tư"),
    ("S08", "Mình vừa mượn được hai cuốn sách tham khảo về xử lý ngôn ngữ tự nhiên ở thư viện.", "mình vừa mượn được hai cuốn sách tham khảo về xử lý ngôn ngữ tự nhiên ở thư viện"),
    ("S09", "Cuối tuần này trường tổ chức ngày hội việc làm với sự tham gia của nhiều doanh nghiệp.", "cuối tuần này trường tổ chức ngày hội việc làm với sự tham gia của nhiều doanh nghiệp"),
    ("S10", "Bảng điểm học kỳ vừa rồi đã được cập nhật đầy đủ trên hệ thống quản lý đào tạo.", "bảng điểm học kỳ vừa rồi đã được cập nhật đầy đủ trên hệ thống quản lý đào tạo"),
    ("S01", "Tụi mình cần đặt lịch hẹn với giảng viên phản biện để xin góp ý cho chương hai.", "tụi mình cần đặt lịch hẹn với giảng viên phản biện để xin góp ý cho chương hai"),
    ("S02", "Hội trường lớn đang chuẩn bị âm thanh ánh sáng cho lễ tốt nghiệp vào sáng chủ nhật.", "hội trường lớn đang chuẩn bị âm thanh ánh sáng cho lễ tốt nghiệp vào sáng chủ nhật"),
    ("S03", "Bạn nhớ mang theo máy tính xách tay và dây sạc vì phòng lab thiếu ổ cắm điện.", "bạn nhớ mang theo máy tính xách tay và dây sạc vì phòng lắp thiếu ổ cắm điện"),
    ("S04", "Chị trợ giảng đã gửi bài giải mẫu qua email để cả lớp đối chiếu kết quả bài tập.", "chị trợ giảng đã gửi bài giải mẫu qua email để cả lớp đối chiếu kết quả bài tập"),
    ("S05", "Đoạn đường trước cổng trường đang mở rộng vỉa hè nên buổi sáng hơi bụi một chút.", "đoạn đường trước cổng trường đang mở rộng vỉa hè nên buổi sáng hơi bụi một chút"),
    ("S06", "Nhóm mình thống nhất dùng mẫu tài liệu chuẩn của khoa để căn lề cho đồng bộ.", "nhóm mình thống nhất dùng mẫu tài liệu chuẩn của khoa để căn lề cho đồng bộ"),
    ("S07", "Mình cần xin giấy xác nhận sinh viên để hoàn tất hồ sơ gia hạn thẻ bảo hiểm y tế.", "mình cần xin giấy xác nhận sinh viên để hoàn tất hồ sơ gia hạn thẻ bảo hiểm y tế"),
    ("S08", "Buổi hội thảo khoa học sinh viên năm nay có nhiều đề tài ứng dụng trí tuệ nhân tạo.", "buổi hội thảo khoa học sinh viên năm nay có nhiều đề tài ứng dụng trí tuệ nhân tạo"),
    ("S09", "Thầy bảo phần đặt vấn đề cần viết ngắn gọn hơn và tập trung vào mục tiêu chính.", "thầy bảo phần đặt vấn đề cần viết ngắn gọn hơn và tập trung vào mục tiêu chính"),
    ("S10", "Tối nay mình ở lại khu tự học đến chín giờ để ghép số liệu khảo sát cho xong.", "tối nay mình ở lại khu tự học đến chín giờ để ghép số liệu khảo sát cho xong"),
    ("S01", "Lớp học bù môn cấu trúc dữ liệu sẽ dời sang sáng thứ bảy tuần này nhé.", "lớp học bù môn cấu trúc dữ liệu sẽ dời sang sáng thứ bảy tuần này nhé"),
    ("S02", "Bạn nào giữ chìa khóa tủ thiết bị nhớ bàn giao lại cho ban quản lý câu lạc bộ.", "bạn nào giữ chìa khóa tủ thiết bị nhớ bàn giao lại cho ban quản lý câu lạc bộ"),
    ("S03", "Điểm chuyên cần được tính dựa trên số buổi điểm danh và bài tập thảo luận trên lớp.", "điểm chuyên cần được tính dựa trên số buổi điểm danh và bài tập thảo luận trên lớp"),
    ("S04", "Trời đang chuyển mưa lớn nên mình ghé tạm sảnh chính chờ tạnh rồi mới về phòng.", "trời đang chuyển mưa lớn nên mình ghé tạm sảnh chính chờ tạnh rồi mới về phòng"),
    ("S05", "Cả nhóm vừa chốt được chủ đề thuyết trình cho buổi tổng kết môn học tuần sau.", "cả nhóm vừa chốt được chủ đề thuyết trình cho buổi tổng kết môn học tuần sau"),

    # --- General software discussion (35) ---
    ("S06", "Mình vừa tách nhánh mới từ nhánh chính để phát triển phần giao diện trang chủ.", "mình vừa tách nhánh mới từ nhánh chính để phát triển phần giao diện trang chủ"),
    ("S07", "Đoạn mã xử lý danh sách đơn hàng bị lặp vòng vô tận khi dữ liệu đầu vào bị rỗng.", "đoạn mã xử lý danh sách đơn hàng bị lặp vòng vô tận khi dữ liệu đầu vào bị rỗng"),
    ("S08", "Bạn xem giúp mình phần đọc tệp cấu hình xem vì sao đường dẫn tương đối bị sai.", "bạn xem giúp mình phần đọc tệp cấu hình xem vì sao đường dẫn tương đối bị sai"),
    ("S09", "Sáng nay cuộc họp đứng hàng ngày diễn ra nhanh gọn trong khoảng mười lăm phút.", "sáng nay cuộc họp đứng hàng ngày diễn ra nhanh gọn trong khoảng 15 phút"),
    ("S10", "Máy chủ thử nghiệm vừa được khởi động lại sau khi nhóm hạ tầng nâng cấp bộ nhớ.", "máy chủ thử nghiệm vừa được khởi động lại sau khi nhóm hạ tầng nâng cấp bộ nhớ"),
    ("S01", "Nút lưu thông tin người dùng trên màn hình hồ sơ chưa đổi màu khi rê chuột vào.", "nút lưu thông tin người dùng trên màn hình hồ sơ chưa đổi màu khi rê chuột vào"),
    ("S02", "Cậu nhớ cập nhật tệp hướng dẫn cài đặt môi trường để thành viên mới dễ chạy dự án.", "cậu nhớ cập nhật tệp hướng dẫn cài đặt môi trường để thành viên mới dễ chạy dự án"),
    ("S03", "Câu truy vấn lấy danh sách hóa đơn tháng trước chạy hơi lâu do bảng chưa được dọn bớt.", "câu truy vấn lấy danh sách hóa đơn tháng trước chạy hơi lâu do bảng chưa được dọn bớt"),
    ("S04", "Mình đã gửi yêu cầu gộp mã lên kho lưu trữ chung và gắn tên hai bạn vào xem giúp.", "mình đã gửi yêu cầu gộp mã lên kho lưu trữ chung và gắn tên hai bạn vào xem giúp"),
    ("S05", "Khi người dùng nhập sai định dạng số điện thoại thì biểu mẫu cần hiện dòng nhắc rõ ràng.", "khi người dùng nhập sai định dạng số điện thoại thì biểu mẫu cần hiện dòng nhắc rõ ràng"),
    ("S06", "Nhóm phát triển thống nhất đặt tên biến theo quy ước lạc đà để đọc mã cho đồng nhất.", "nhóm phát triển thống nhất đặt tên biến theo quy ước lạc đà để đọc mã cho đồng nhất"),
    ("S07", "Bản dựng mới trên máy cá nhân chạy bình thường nhưng lên máy chủ lại thiếu thư viện đồ họa.", "bản dựng mới trên máy cá nhân chạy bình thường nhưng lên máy chủ lại thiếu thư viện đồ họa"),
    ("S08", "Tụi mình nên tách hàm tính tổng tiền ra thành một mô đun riêng cho dễ bảo trì.", "tụi mình nên tách hàm tính tổng tiền ra thành một mô đun riêng cho dễ bảo trì"),
    ("S09", "Khách hàng vừa góp ý rằng cỡ chữ trên màn hình thanh toán hơi nhỏ khi đọc ban đêm.", "khách hàng vừa góp ý rằng cỡ chữ trên màn hình thanh toán hơi nhỏ khi đọc ban đêm"),
    ("S10", "Mình đang viết tập lệnh tự động sao lưu cơ sở dữ liệu vào lúc hai giờ sáng mỗi ngày.", "mình đang viết tập lệnh tự động sao lưu cơ sở dữ liệu vào lúc hai giờ sáng mỗi ngày"),
    ("S01", "Tài liệu mô tả đầu vào và đầu ra của dịch vụ gửi thông báo cần được bổ sung ví dụ.", "tài liệu mô tả đầu vào và đầu ra của dịch vụ gửi thông báo cần được bổ sung ví dụ"),
    ("S02", "Ở màn hình đăng nhập, bấm phím xuống dòng vẫn chưa tự động gửi biểu mẫu lên máy chủ.", "ở màn hình đăng nhập bấm phím xuống dòng vẫn chưa tự động gửi biểu mẫu lên máy chủ"),
    ("S03", "Hôm nay mình dọn lại các tệp tạm sinh ra trong quá trình biên dịch để giải phóng ổ cứng.", "hôm nay mình dọn lại các tệp tạm sinh ra trong quá trình biên dịch để giải phóng ổ cứng"),
    ("S04", "Nhờ bạn kiểm tra lại quyền truy cập thư mục chia sẻ xem tài khoản thực tập đã tải được chưa.", "nhờ bạn kiểm tra lại quyền truy cập thư mục chia sẻ xem tài khoản thực tập đã tải được chưa"),
    ("S05", "Lịch sử thay đổi mã nguồn tuần này cho thấy phần giỏ hàng đã được sửa lại khá gọn gàng.", "lịch sử thay đổi mã nguồn tuần này cho thấy phần giỏ hàng đã được sửa lại khá gọn gàng"),
    ("S06", "Nếu kết nối mạng bị ngắt giữa chừng thì màn hình tải tệp cần thông báo cho người dùng biết.", "nếu kết nối mạng bị ngắt giữa chừng thì màn hình tải tệp cần thông báo cho người dùng biết"),
    ("S07", "Anh trưởng nhóm đề nghị giữ nguyên cấu trúc thư mục hiện tại cho đến hết giai đoạn một.", "anh trưởng nhóm đề nghị giữ nguyên cấu trúc thư mục hiện tại cho đến hết giai đoạn một"),
    ("S08", "Tối qua mình thử cài lại trình thông dịch phiên bản mới thì mọi phụ thuộc đều khớp.", "tối qua mình thử cài lại trình thông dịch phiên bản mới thì mọi phụ thuộc đều khớp"),
    ("S09", "Các biểu tượng trên thanh điều hướng bên trái nên có thêm chú thích ngắn khi thu gọn.", "các biểu tượng trên thanh điều hướng bên trái nên có thêm chú thích ngắn khi thu gọn"),
    ("S10", "Hệ thống xuất báo cáo tháng sang bảng tính bị lệch cột ở những dòng có dấu phẩy.", "hệ thống xuất báo cáo tháng sang bảng tính bị lệch cột ở những dòng có dấu phẩy"),
    ("S01", "Trước khi đóng gói bản phát hành, nhớ xóa hết các dòng in nhật ký dùng để gỡ rối tạm.", "trước khi đóng gói bản phát hành nhớ xóa hết các dòng in nhật ký dùng để gỡ rối tạm"),
    ("S02", "Chức năng tìm kiếm sản phẩm theo từ khóa nên bỏ qua dấu thanh tiếng Việt khi gõ nhanh.", "chức năng tìm kiếm sản phẩm theo từ khóa nên bỏ qua dấu thanh tiếng việt khi gõ nhanh"),
    ("S03", "Máy trạm dùng hệ điều hành mới chạy kịch bản nén dữ liệu nhanh hơn máy cũ gần gấp đôi.", "máy trạm dùng hệ điều hành mới chạy kịch bản nén dữ liệu nhanh hơn máy cũ gần gấp đôi"),
    ("S04", "Mình vừa chuyển toàn bộ chuỗi thông báo sang một tệp từ điển riêng để dễ chỉnh câu chữ.", "mình vừa chuyển toàn bộ chuỗi thông báo sang một tệp từ điển riêng để dễ chỉnh câu chữ"),
    ("S05", "Cảnh báo bộ nhớ đầy lúc sáng xuất phát từ thư mục lưu bản sao dự phòng chưa được dọn.", "cảnh báo bộ nhớ đầy lúc sáng xuất phát từ thư mục lưu bản sao dự phòng chưa được dọn"),
    ("S06", "Phần hiển thị biểu đồ doanh thu theo quý trông cân đối hơn hẳn sau khi chỉnh lại khoảng cách.", "phần hiển thị biểu đồ doanh thu theo quý trông cân đối hơn hẳn sau khi chỉnh lại khoảng cách"),
    ("S07", "Khi chạy song song hai tiến trình ghi cùng một tệp tin thì dữ liệu dễ bị ghi đè lên nhau.", "khi chạy song song hai tiến trình ghi cùng một tệp tin thì dữ liệu dễ bị ghi đè lên nhau"),
    ("S08", "Bạn nhớ kiểm tra kỹ biến môi trường trên máy chủ thật trước khi chuyển sang tên miền chính.", "bạn nhớ kiểm tra kỹ biến môi trường trên máy chủ thật trước khi chuyển sang tên miền chính"),
    ("S09", "Giao diện bảng điều khiển mới giúp người vận hành theo dõi trạng thái đơn hàng trực quan hơn.", "giao diện bảng điều khiển mới giúp người vận hành theo dõi trạng thái đơn hàng trực quan hơn"),
    ("S10", "Mình đã nén toàn bộ ảnh minh họa lại cho nhẹ bớt để trang web mở lên mượt mà hơn.", "mình đã nén toàn bộ ảnh minh họa lại cho nhẹ bớt để trang web mở lên mượt mà hơn"),

    # --- Daily Q&A & conversational Vietnamese (30) ---
    ("S01", "Trưa nay mọi người định ăn cơm tấm ở quán quen hay đặt đồ ăn giao về văn phòng.", "trưa nay mọi người định ăn cơm tấm ở quán quen hay đặt đồ ăn giao về văn phòng"),
    ("S02", "Cuối tuần này thời tiết dự báo mát mẻ nên nhóm mình rủ nhau đi cà phê đọc sách.", "cuối tuần này thời tiết dự báo mát mẻ nên nhóm mình rủ nhau đi cà phê đọc sách"),
    ("S03", "Bạn cho mình hỏi đường đi bộ ra trạm tàu điện gần nhất mất khoảng bao nhiêu phút vậy.", "bạn cho mình hỏi đường đi bộ ra trạm tàu điện gần nhất mất khoảng bao nhiêu phút vậy"),
    ("S04", "Chiếc bàn phím cơ mới mua gõ rất êm tay nhưng âm thanh hơi vang vào ban đêm.", "chiếc bàn phím cơ mới mua gõ rất êm tay nhưng âm thanh hơi vang vào ban đêm"),
    ("S05", "Sáng nay đi làm sớm thấy đường phố thông thoáng hơn hẳn so với khung giờ cao điểm.", "sáng nay đi làm sớm thấy đường phố thông thoáng hơn hẳn so với khung giờ cao điểm"),
    ("S06", "Mình mới mang máy tính ra tiệm vệ sinh quạt tản nhiệt và tra lại keo dẫn nhiệt.", "mình mới mang máy tính ra tiệm vệ sinh quạt tản nhiệt và tra lại keo dẫn nhiệt"),
    ("S07", "Bạn thích uống trà đào cam sả hay cà phê sữa đá để mình gọi luôn một lượt.", "bạn thích uống trà đào cam sả hay cà phê sữa đá để mình gọi luôn một lượt"),
    ("S08", "Hôm qua mình ngủ sớm hơn mọi khi nên sáng nay thức dậy đầu óc rất tỉnh táo.", "hôm qua mình ngủ sớm hơn mọi khi nên sáng nay thức dậy đầu óc rất tỉnh táo"),
    ("S09", "Cửa hàng sách gần công viên đang giảm giá khá nhiều đầu sách kỹ năng mềm trong tháng này.", "cửa hàng sách gần công viên đang giảm giá khá nhiều đầu sách kỹ năng mềm trong tháng này"),
    ("S10", "Cuối tháng này gia đình mình dự định đi Đà Lạt ba ngày để nghỉ ngơi sau đợt bận rộn.", "cuối tháng này gia đình mình dự định đi đà lạt ba ngày để nghỉ ngơi sau đợt bận rộn"),
    ("S01", "Dạo này bạn có hay chạy bộ buổi chiều quanh hồ cùng mấy anh em trong khu không.", "dạo này bạn có hay chạy bộ buổi chiều quanh hồ cùng mấy anh em trong khu không"),
    ("S02", "Cái tai nghe không dây của mình hết pin đúng lúc đang nghe đoạn ghi âm quan trọng.", "cái tai nghe không dây của mình hết pin đúng lúc đang nghe đoạn ghi âm quan trọng"),
    ("S03", "Mẹ mình vừa gửi lên một thùng trái cây tươi từ quê nên chiều nay mời cả phòng cùng ăn.", "mẹ mình vừa gửi lên một thùng trái cây tươi từ quê nên chiều nay mời cả phòng cùng ăn"),
    ("S04", "Khi đọc tài liệu chuyên ngành bằng tiếng Anh, mình hay ghi chú lại các cụm từ hay gặp.", "khi đọc tài liệu chuyên ngành bằng tiếng anh mình hay ghi chú lại các cụm từ hay gặp"),
    ("S05", "Phòng họp tầng năm chiều nay có máy lạnh hơi sâu nên bạn nhớ mang thêm áo khoác mỏng.", "phòng họp tầng năm chiều nay có máy lạnh hơi sâu nên bạn nhớ mang thêm áo khoác mỏng"),
    ("S06", "Mình đang tìm một ứng dụng ghi chú đơn giản để sắp xếp danh sách việc cần làm hàng ngày.", "mình đang tìm một ứng dụng ghi chú đơn giản để sắp xếp danh sách việc cần làm hàng ngày"),
    ("S07", "Tối thứ bảy rạp chiếu phim có suất chiếu muộn bộ phim tài liệu mà hai đứa mình muốn xem.", "tối thứ bảy rạp chiếu phim có suất chiếu muộn bộ phim tài liệu mà hai đứa mình muốn xem"),
    ("S08", "Bạn nhớ khóa cửa cẩn thận và tắt hết đèn trước khi ra về cuối giờ nhé.", "bạn nhớ khóa cửa cẩn thận và tắt hết đèn trước khi ra về cuối giờ nhé"),
    ("S09", "Món phở bò ở đầu ngõ nấu nước dùng rất thanh và thịt bò tái thái khá mỏng.", "món phở bò ở đầu ngõ nấu nước dùng rất thanh và thịt bò tái thái khá mỏng"),
    ("S10", "Tháng tới mình bắt đầu tập thói quen dậy lúc sáu giờ sáng để đọc thêm hai mươi trang sách.", "tháng tới mình bắt đầu tập thói quen dậy lúc sáu giờ sáng để đọc thêm 20 trang sách"),
    ("S01", "Chuyến bay từ Hà Nội vào thành phố Hồ Chí Minh tối qua hạ cánh đúng giờ dự kiến.", "chuyến bay từ hà nội vào thành phố hồ chí minh tối qua hạ cánh đúng giờ dự kiến"),
    ("S02", "Ở góc bàn làm việc có thêm một chậu cây xanh nhỏ nhìn rất dễ chịu và đỡ mỏi mắt.", "ở góc bàn làm việc có thêm một chậu cây xanh nhỏ nhìn rất dễ chịu và đỡ mỏi mắt"),
    ("S03", "Hôm nay siêu thị gần nhà đông khách hơn bình thường vì có chương trình tích điểm cuối tuần.", "hôm nay siêu thị gần nhà đông khách hơn bình thường vì có chương trình tích điểm cuối tuần"),
    ("S04", "Mình vừa thay cặp kính mới cho đỡ lóa khi nhìn màn hình máy tính liên tục nhiều giờ.", "mình vừa thay cặp kính mới cho đỡ lóa khi nhìn màn hình máy tính liên tục nhiều giờ"),
    ("S05", "Anh bảo vệ ở cổng sau rất nhiệt tình chỉ chỗ gửi xe khi trời vừa đổ mưa rào.", "anh bảo vệ ở cổng sau rất nhiệt tình chỉ chỗ gửi xe khi trời vừa đổ mưa rào"),
    ("S06", "Nếu chiều nay họp xong sớm thì tụi mình ghé tiệm bánh mua ít bánh mì cho bữa sáng mai.", "nếu chiều nay họp xong sớm thì tụi mình ghé tiệm bánh mua ít bánh mì cho bữa sáng mai"),
    ("S07", "Mình thấy cách trình bày vấn đề ngắn gọn theo từng gạch đầu dòng giúp người nghe dễ theo dõi.", "mình thấy cách trình bày vấn đề ngắn gọn theo từng gạch đầu dòng giúp người nghe dễ theo dõi"),
    ("S08", "Chiếc ba lô cũ dùng gần bốn năm rồi nhưng đường may vẫn chắc chắn và chưa bị bung chỉ.", "chiếc ba lô cũ dùng gần bốn năm rồi nhưng đường may vẫn chắc chắn và chưa bị bung chỉ"),
    ("S09", "Cuối giờ chiều nắng dịu hẳn xuống nên ngồi ngoài ban công hóng gió rất thoải mái.", "cuối giờ chiều nắng dịu hẳn xuống nên ngồi ngoài ban công hóng gió rất thoải mái"),
    ("S10", "Cảm ơn bạn nhiều vì đã hỗ trợ mình kiểm tra lại toàn bộ tài liệu trước giờ nộp bài.", "cảm ơn bạn nhiều vì đã hỗ trợ mình kiểm tra lại toàn bộ tài liệu trước giờ nộp bài"),
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _diagnose_corrupted_row(row: pd.Series) -> str:
    verbatim = str(row.get("verbatim_transcript") or "").strip()
    asr = str(row.get("asr_transcript") or "").strip()
    qflag = str(row.get("quality_flag") or "").strip()
    rec_id = str(row.get("recording_id") or "").strip()
    if rec_id == "REC_2032":
        return "cross_prompt_mismatch_Q10_transcript_under_Q11_and_empty_gold_terms"
    if rec_id == "REC_2075":
        return "cross_prompt_mismatch_Q06_transcript_under_Q09_and_empty_gold_terms"
    if qflag == "truncated":
        return "truncated_audio_and_empty_gold_terms"
    if verbatim == asr:
        return "verbatim_identical_to_raw_asr_and_empty_gold_terms"
    return "empty_gold_terms_label"


def clean_gold_dataset(
    gold_v1_path: Path,
    gold_v2_path: Path,
    iaa_report_path: Path,
) -> dict[str, Any]:
    """Produce Data/gold_with_asr_v2_clean.csv without modifying v1, returning audit summary."""
    df = pd.read_csv(gold_v1_path)

    raw_speakers = sorted(df["speaker_id"].astype(str).str.strip().unique())
    speaker_map = {spk: f"SPK_{idx:03d}" for idx, spk in enumerate(raw_speakers, start=1)}

    is_empty_gold = df["gold_terms"].isna() | (df["gold_terms"].astype(str).str.strip() == "")
    is_pending = df["review_status"].astype(str).str.strip() == "double_annotation_pending_review"

    audit_statuses: list[str] = []
    for empty_flag, pend_flag in zip(is_empty_gold, is_pending):
        if empty_flag:
            audit_statuses.append("corrupted_empty_label_excluded")
        elif pend_flag:
            audit_statuses.append("pending_review_flagged")
        else:
            audit_statuses.append("clean_gold")

    clean_df = df.copy()
    if "speaker_name" in clean_df.columns:
        clean_df = clean_df.drop(columns=["speaker_name"])
    clean_df["speaker_id"] = clean_df["speaker_id"].astype(str).str.strip().map(speaker_map)
    clean_df["audit_status"] = audit_statuses

    # Verify zero speaker leakage across splits
    split_speakers = {
        sp: set(clean_df[clean_df["split"] == sp]["speaker_id"].unique())
        for sp in ("train", "val", "test")
    }
    assert not (split_speakers["train"] & split_speakers["val"])
    assert not (split_speakers["train"] & split_speakers["test"])
    assert not (split_speakers["val"] & split_speakers["test"])

    clean_df.to_csv(gold_v2_path, index=False, encoding="utf-8")

    # Build auditable summary using ONLY pseudonymous speaker IDs (no MSSV / speaker_name)
    corrupted_test_details = []
    for _, row in clean_df[(clean_df["split"] == "test") & is_empty_gold].iterrows():
        corrupted_test_details.append({
            "recording_id": str(row["recording_id"]),
            "speaker_id": str(row["speaker_id"]),
            "prompt_id": str(row["prompt_id"]),
            "review_status": str(row["review_status"]),
            "quality_flag": str(row["quality_flag"]),
            "diagnosis": _diagnose_corrupted_row(row),
        })

    found_test_ids = {d["recording_id"] for d in corrupted_test_details}
    assert found_test_ids == CORRUPTED_TEST_IDS, (
        f"Expected corrupted test IDs {sorted(CORRUPTED_TEST_IDS)}, got {sorted(found_test_ids)}"
    )

    iaa_report = {}
    if iaa_report_path.is_file():
        iaa_report = json.loads(iaa_report_path.read_text(encoding="utf-8"))

    audit_by_split = {}
    for split_name in ("train", "val", "test"):
        sub = clean_df[clean_df["split"] == split_name]
        audit_by_split[split_name] = {
            "total": int(len(sub)),
            "unique_speakers": int(sub["speaker_id"].nunique()),
            "audit_status_counts": {k: int(v) for k, v in sub["audit_status"].value_counts().to_dict().items()},
            "quality_flag_counts": {k: int(v) for k, v in sub["quality_flag"].value_counts().to_dict().items()},
            "review_status_counts": {k: int(v) for k, v in sub["review_status"].value_counts().to_dict().items()},
        }

    return {
        "source_file": str(gold_v1_path.name),
        "source_sha256": _sha256_file(gold_v1_path),
        "clean_file": str(gold_v2_path.name),
        "clean_sha256": _sha256_file(gold_v2_path),
        "total_rows": int(len(clean_df)),
        "columns": list(clean_df.columns),
        "pii_scrubbing": {
            "speaker_name_removed": "speaker_name" not in clean_df.columns,
            "unique_speakers_pseudonymized": len(speaker_map),
            "pseudonym_range": f"SPK_001..SPK_{len(speaker_map):03d}",
            "split_speaker_disjoint_verified": True,
        },
        "audit_status_counts": {k: int(v) for k, v in clean_df["audit_status"].value_counts().to_dict().items()},
        "audit_by_split": audit_by_split,
        "corrupted_test_empty_gold_terms": corrupted_test_details,
        "corrupted_empty_gold_terms_all_ids": sorted(clean_df[is_empty_gold]["recording_id"].astype(str).tolist()),
        "pending_review_all_ids": sorted(clean_df[is_pending]["recording_id"].astype(str).tolist()),
        "iaa_qc_report": iaa_report,
    }


def anonymize_benchmark_200(src_path: Path, dst_path: Path) -> dict[str, Any]:
    """Create Data/benchmark_200_anonymized.csv mapping Khoa -> S01 and Nghĩa -> S02."""
    speaker_map = {"Khoa": "S01", "Nghĩa": "S02"}
    rows_out: list[dict[str, str]] = []
    with open(src_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or ["Speaker", "STT", "Reference", "Raw_ASR_Input"])
        for row in reader:
            raw_spk = row["Speaker"].strip()
            if raw_spk not in speaker_map:
                raise ValueError(f"Unexpected speaker in benchmark_200: {raw_spk!r}")
            row_copy = dict(row)
            row_copy["Speaker"] = speaker_map[raw_spk]
            rows_out.append(row_copy)

    with open(dst_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)

    counts: dict[str, int] = {}
    for r in rows_out:
        counts[r["Speaker"]] = counts.get(r["Speaker"], 0) + 1

    return {
        "source_file": str(src_path.name),
        "anonymized_file": str(dst_path.name),
        "total_rows": len(rows_out),
        "schema": fieldnames,
        "speaker_counts": counts,
    }


def generate_noterm_control_100(taxonomy_path: Path, dst_path: Path) -> dict[str, Any]:
    """Generate Data/benchmark_100_noterm_vn.csv verified to contain 0 canonical terms."""
    assert len(NOTERM_UTTERANCES) == 100, f"Expected 100 utterances, got {len(NOTERM_UTTERANCES)}"

    taxonomy = TaxonomyManager(str(taxonomy_path))
    exact_matcher = ExactMatchingBaseline(taxonomy)

    # Check sentence uniqueness
    sentences = [s for _, s, _ in NOTERM_UTTERANCES]
    assert len(set(sentences)) == 100, "Duplicate sentences found in NOTERM_UTTERANCES"

    rows_out: list[dict[str, str]] = []
    for idx, (speaker_id, sentence, raw_asr) in enumerate(NOTERM_UTTERANCES, start=1):
        hits_sent = exact_matcher.extract_terms(sentence)
        hits_asr = exact_matcher.extract_terms(raw_asr)
        assert len(hits_sent) == 0, f"Canonical term leaked in sentence #{idx}: {hits_sent} | {sentence}"
        assert len(hits_asr) == 0, f"Canonical term leaked in raw_asr #{idx}: {hits_asr} | {raw_asr}"

        rows_out.append({
            "id": f"NT_{idx:03d}",
            "speaker_id": speaker_id,
            "sentence": sentence,
            "raw_asr_input": raw_asr,
            "expected_terms": "",
        })

    fieldnames = ["id", "speaker_id", "sentence", "raw_asr_input", "expected_terms"]
    with open(dst_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)

    return {
        "file": str(dst_path.name),
        "total_rows": len(rows_out),
        "schema": fieldnames,
        "unique_speakers": len({r["speaker_id"] for r in rows_out}),
        "taxonomy_categories": len(taxonomy.categories),
        "taxonomy_terms_checked": len(taxonomy.canonical_terms),
        "exact_matcher_hits_sentence": 0,
        "exact_matcher_hits_raw_asr": 0,
    }


def main() -> None:
    gold_v1_path = DATA_DIR / "gold_with_asr_v1.csv"
    gold_v2_path = DATA_DIR / "gold_with_asr_v2_clean.csv"
    iaa_report_path = DATA_DIR / "annotator_assignments" / "iaa_qc_report.json"
    audit_json_path = DATA_DIR / "dataset_cleaning_audit.json"
    b200_src_path = DATA_DIR / "benchmark_200_khoa_nghia.csv"
    b200_dst_path = DATA_DIR / "benchmark_200_anonymized.csv"
    taxonomy_path = DATA_DIR / "glossary_taxonomy_v1.json"
    noterm_dst_path = DATA_DIR / "benchmark_100_noterm_vn.csv"

    v1_hash_before = _sha256_file(gold_v1_path)

    gold_audit = clean_gold_dataset(gold_v1_path, gold_v2_path, iaa_report_path)
    b200_audit = anonymize_benchmark_200(b200_src_path, b200_dst_path)
    noterm_audit = generate_noterm_control_100(taxonomy_path, noterm_dst_path)

    v1_hash_after = _sha256_file(gold_v1_path)
    assert v1_hash_before == v1_hash_after, "gold_with_asr_v1.csv was modified unexpectedly!"

    full_audit = {
        "gold_dataset_cleaning": gold_audit,
        "benchmark_200_anonymization": b200_audit,
        "benchmark_100_noterm_control": noterm_audit,
    }
    audit_json_path.write_text(json.dumps(full_audit, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[DONE] Auditable Q3 Dataset Cleaning Complete:")
    print(f"  gold_with_asr_v2_clean.csv: {gold_audit['total_rows']} rows -> {gold_audit['audit_status_counts']}")
    print(f"  corrupted_test_empty_gold_terms ({len(gold_audit['corrupted_test_empty_gold_terms'])}): "
          f"{[x['recording_id'] for x in gold_audit['corrupted_test_empty_gold_terms']]}")
    print(f"  benchmark_200_anonymized.csv: {b200_audit['total_rows']} rows -> {b200_audit['speaker_counts']}")
    print(f"  benchmark_100_noterm_vn.csv: {noterm_audit['total_rows']} rows, "
          f"ExactMatchingBaseline hits={noterm_audit['exact_matcher_hits_sentence']} / "
          f"{noterm_audit['exact_matcher_hits_raw_asr']} across {noterm_audit['taxonomy_terms_checked']} terms")
    print(f"  dataset_cleaning_audit.json saved to {audit_json_path}")


if __name__ == "__main__":
    main()
