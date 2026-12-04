# LiemWhisper — Kịch bản Thuyết trình Tiếng Việt (FU-HCM SRC / Capstone, ~13.5 phút)

Bản ghi chú đồng bộ 1:1 với Speaker Notes bên trong tệp `LiemWhisper_FU_HCM_SRC_Presentation.pptx`.

## Slide 1

[00:00 - 00:35 | Slide 1/16 — Trang bìa]
Kính chào quý thầy cô trong Hội đồng FPT University HCMC Student Research Competition. Em là đại diện nhóm Gehihi, ngành Kỹ thuật Phần mềm, dưới sự hướng dẫn của thầy Trương Long. Hôm nay nhóm xin trình bày đề tài LiemWhisper: một kiến trúc hậu xử lý có kiểm chứng đa bằng chứng và neo đối chiếu mở rộng từ vựng, giúp phục hồi thuật ngữ tiếng Anh chuyên ngành trong lời nói tiếng Việt mà vẫn giữ nguyên vẹn ngữ pháp và dấu thanh tiếng Việt.

## Slide 2

[00:35 - 01:25 | Slide 2/16 — Đặt vấn đề]
Trong giảng dạy và thi vấn đáp CNTT tại Việt Nam, sinh viên thường chêm thuật ngữ tiếng Anh vào câu tiếng Việt — ví dụ câu: 'Equivalence Partitioning chia tập dữ liệu đầu vào... test case cần thiết'. Tuy nhiên, khi đưa qua các mô hình ASR đóng băng, chúng ta gặp 3 lỗi nghiêm trọng: Whisper-Small gốc giữ tốt ngữ pháp tiếng Việt nhưng chỉ nhớ được 28.70% thuật ngữ tiếng Anh, biến 'test case' thành 'tết cay'. Ngược lại, PhoWhisper fine-tune thuần tiếng Việt lại phiên âm hết từ tiếng Anh sang âm Việt khiến F1 sập xuống còn 1.75% và tỷ lệ sửa hỏng HCR lên 100%. Còn nếu dùng một mô hình T5-Small LoRA sửa text thuần túy không có từ vựng dấu tiếng Việt, tỷ lệ lỗi từ WER vọt từ 33.4% lên 78.84% do mất sạch dấu.

## Slide 3

[01:25 - 02:10 | Slide 3/16 — Khoảng trống nghiên cứu]
So sánh 4 hướng tiếp cận hiện có trên bảng: các mô hình thiên về fine-tune như CB-Whisper hay ReCAST cần dữ liệu song ngữ lớn và phải huấn luyện lại trọng số ASR; kỹ thuật Glossary Prompting cho Whisper tăng recall nhanh nhưng không có chốt chặn ảo giác (dễ chèn nhầm thuật ngữ gần nghĩa); còn Post-ASR LLM/T5 chỉ nhìn văn bản đầu ra mà bỏ quên tín hiệu âm thanh gốc. LiemWhisper giải quyết khoảng trống này: giữ đóng băng hoàn toàn Whisper-Small, bổ sung từ vựng plug-and-play không cần train lại, và kiểm soát sửa lỗi theo từng đoạn với bằng chứng âm thanh.

## Slide 4

[02:10 - 02:55 | Slide 4/16 — Triết lý cốt lõi & 4 Câu hỏi nghiên cứu]
Nguyên tắc thiết kế xuyên suốt của nhóm là 'Bảo thủ an toàn' (Conservative Retention): hệ thống CHỈ được phép thay thế một cụm từ khi tổng hợp đủ bằng chứng âm thanh, ngữ âm và ngữ cảnh vượt ngưỡng hiệu chuẩn; nếu không chắc chắn thì giữ nguyên văn bản gốc. Từ đó nhóm đặt ra 4 câu hỏi nghiên cứu tương ứng với độ chính xác phục hồi (RQ1), cổng lọc lai kết hợp prompting (RQ2), kiểm soát không chèn nhầm trên câu thuần Việt (RQ3), và khả năng tổng quát hóa truy xuất thuật ngữ chưa từng thấy (RQ4).

## Slide 5

[02:55 - 03:55 | Slide 5/16 — Bộ dữ liệu kiểm toán & Bảng thuật ngữ]
Về dữ liệu, nhóm đã thu thập và kiểm toán 2,096 file ghi âm 16 kHz (tổng 7.77 giờ) từ 136 sinh viên đã ẩn danh bằng mã băm SHA-256, tách hoàn toàn người nói qua 3 tập Train (98 người), Val (20 người) và Test (18 người). Quy trình làm sạch tách riêng 88 bản ghi khuyết nhãn và gắn cờ 40 bản ghi chờ phân xử để giữ 1,968 mẫu clean_gold. Trên 300 mẫu chấm chéo đôi, độ đồng thuận phân loại đạt kappa = 0.8713 (AC1 = 0.9122). Điểm trung thực quan trọng: từ điển có 253 thuật ngữ thuộc 8 nhóm, nhưng 1,968 mẫu sạch thực tế đánh giá trên 24 thuật ngữ mục tiêu thuộc 5 nhóm Kiểm thử Phần mềm, còn 229 từ còn lại đóng vai trò tập nhiễu đánh lạc hướng khi suy luận.

## Slide 6

[03:55 - 04:55 | Slide 6/16 — Kiến trúc tổng thể 3 giai đoạn]
Đây là sơ đồ toàn hệ thống LiemWhisper gồm 3 giai đoạn phối hợp. Đầu vào là audio 16 kHz và bộ thuật ngữ V. Giai đoạn 1 dùng Whisper-Small đóng băng tạo bản ghi gốc y_raw (và tùy chọn bản ghi prompted y_B1). Giai đoạn 2 tạo điểm ưu tiên ngữ âm-ngữ nghĩa mở rộng từ vựng s_ctrl từ frame Whisper-Tiny và embedding T5-Small. Giai đoạn 3 quét cửa sổ 1-5 từ bằng chỉ mục ngược 3-gram, đối chiếu G2P Anh-Việt, TF-IDF ngữ cảnh và kiểm chứng log-likelihood âm thanh theo lô bằng Whisper-Tiny 39M, sau đó qua bộ xếp hạng hiệu chuẩn trên tập Val và quy hoạch động 1D MWIS để chọn cụm từ tối ưu không chồng lấn.

## Slide 7

[04:55 - 05:45 | Slide 7/16 — Chi tiết Giai đoạn 2 (Contrastive Cross-Attention)]
Ở Giai đoạn 2, vì các từ tiếng Anh thường chỉ xuất hiện thoáng qua 0.5-1 giây trong câu tiếng Việt dài 13 giây, việc lấy trung bình toàn đoạn dễ làm loãng tín hiệu. Do đó nhóm trích xuất 64 frame hoạt động đều từ Whisper-Tiny và vector tên thuật ngữ từ T5-Small, chiếu về mặt cầu đơn vị 256 chiều với hệ số nhiệt độ học được exp(theta), rồi dùng Cross-Attention 4 đầu để mỗi thuật ngữ tự chú ý tới đúng frame liên quan cộng phần dư trung bình. Mô hình được huấn luyện với hàm mất mát kết hợp Cross-Entropy, Hard-Negative và điều chuẩn hình học MSE trên 685 bản ghi train (12 thuật ngữ đã thấy), xuất trực tiếp điểm cosine làm tín hiệu phụ trợ cho Giai đoạn 3.

## Slide 8

[05:45 - 06:45 | Slide 8/16 — Chi tiết Giai đoạn 3 & Cổng lọc Hybrid B1]
Trọng tâm quyết định độ chính xác nằm ở Giai đoạn 3 với 6 đặc trưng trực giao học hệ số bằng Logistic Regression cân bằng lớp duy nhất trên tập Val (N=304). Mạnh nhất là Ngữ cảnh TF-IDF theo neo 8 nhóm (+8.63, không rò rỉ từ đồng nhóm) và Ngữ âm G2P có trọng số (+6.50, giảm phạt rơi phụ âm cuối t/d/k/p của người Việt). Tiếp đến là điểm Contrastive (+2.99) và hiệu số log-likelihood âm thanh Whisper-Tiny CT2 (+1.26) kèm ngưỡng phạt thích ứng theo số từ. Cuối cùng quy hoạch động 1D MWIS chọn tập chỉnh sửa không đè lên nhau. Với chế độ Hybrid B1 + Selective Gate, những thay đổi ngoài thuật ngữ của B1 được giữ, còn mỗi thuật ngữ do B1 chèn thêm đều phải qua kiểm chứng chéo lại với y_raw và âm thanh trước khi vào Giai đoạn 3.

## Slide 9

[06:45 - 07:35 | Slide 9/16 — Kết quả Giai đoạn 2 & Tính trung thực]
Kết quả truy xuất thuật ngữ chưa từng thấy trên tập kiểm tra tách hoàn toàn cả người nói lẫn từ vựng (38 người nói, 12 thuật ngữ mới): Cross-Attention đạt 52.49% Micro R@5 và 31.47% MRR (tương đương 51.65% R@5 trên 18 người test-only), vượt trội Dual MLP E0-ProtoCE (43.2%) và E0-HardNeg (45.6%). Tuy nhiên nhóm báo cáo rất thẳng thắn hai điểm hạn chế: R@1 mới đạt 13.06% (và gộp 24 từ chỉ còn 2.38% vì lực kéo lớp đã học), đồng thời baseline text câu hỏi đề mục (prompt_id) đạt 82.66% R@5 do trùng từ khóa đề bài. Vì vậy Stage 2 không thay thế độc lập mà chỉ đóng vai trò tín hiệu phụ trợ s_ctrl trong Stage 3.

## Slide 10

[07:35 - 08:40 | Slide 10/16 — Kết quả chính trên 235 mẫu kiểm toán]
Đây là kết quả cốt lõi trên 235 mẫu clean_gold độc lập 18 người nói. Whisper-Small gốc chỉ đạt 43.92% F1. PhoWhisper sập xuống 1.75% F1 với 100% HCR, T5-LoRA còn 41.32% F1 và 78.84% WER. Hệ thống P của nhóm — ngay cả khi tắt hoàn toàn từ điển phiên âm tay (Zero-Alias G2P) — vẫn đạt tới 81.72% F1 và chỉ 3.33% HCR. Bật đầy đủ nâng lên 82.50% F1. Đặc biệt, Hybrid B1 + Selective Gate vươn lên 87.23% Term-Category F1 (+43.31 điểm phần trăm so với Whisper gốc), 89.20% Category Macro-F1 và giữ HCR ở mức rất thấp 3.33% (chỉ 1 ca sai trên 30 câu đúng sẵn).

## Slide 11

[08:40 - 09:35 | Slide 11/16 — Biên Pareto An toàn & Kiểm định thống kê]
Biểu đồ Pareto minh họa rõ vị thế vượt trội ở góc trên bên trái (vùng an toàn HCR <= 10%). Khi chạy kiểm định bootstrap 2,000 lần gom cụm theo 18 người nói kèm hiệu chỉnh đa kiểm định Holm-Bonferroni: cả P_Full lẫn Hybrid đều thắng Whisper gốc và B1 về F1 với p = 0.0045. Riêng Hybrid là hệ thống duy nhất hạ được WER có ý nghĩa thống kê sâu hơn cả B1 gốc (từ 29.29% xuống 28.46%, p = 0.0045), trong khi mức chênh WER của P_Full với B1 (-0.57%) chưa có ý nghĩa thống kê (p = 0.0805). Ngoài ra trên N=245 mẫu gốc chưa lọc, HCR tăng ảo lên 14.3–17.1% là do 5 câu rỗng nhãn đối chiếu, không phải lỗi suy thoái mô hình.

## Slide 12

[09:35 - 10:25 | Slide 12/16 — Tại sao chỉ khớp ngữ âm là chưa đủ?]
Để trả lời RQ3, hình này đo độ tương đồng ngữ âm cực đại đối xứng qua tất cả 253 từ vựng. Dù 98.8% thuật ngữ bị Whisper đọc sai có điểm tương đồng >= 0.50, điều đáng ngại là có tới 69.0% câu tiếng Việt bình thường không chứa thuật ngữ (No-Term 100) và 83.5% cửa sổ ngữ cảnh tự nhiên CŨNG vô tình vượt ngưỡng 0.50! Lý do vì âm tiết tiếng Việt như 'tết cay' rất dễ trùng mặt chữ với thuật ngữ. Phân tích 163 ca lỗi cho thấy 38.7% bị phiên âm sang tiếng Việt, 32.5% bị cắt cụt và 28.8% trôi âm tiếng Anh. Điều này chứng minh vai trò bắt buộc của bộ lọc TF-IDF ngữ cảnh và xác minh âm thanh.

## Slide 13

[10:25 - 11:15 | Slide 13/16 — Kiểm soát 0% False Insertion & Pilot 200 câu]
Trên tập No-Term 100 (lưu ý đây là tập kiểm soát 100 câu text thuần Việt chạy với audio_path=None để thử kỷ luật bộ lọc văn bản-ngữ âm-ngữ cảnh): P chưa hiệu chuẩn và T5-LoRA chèn nhầm 2.0% câu (và T5 làm WER vọt lên 119.98%), trong khi cả 3 cấu hình đã hiệu chuẩn trên tập Val đều đạt đúng 0.00% FIR và 0.69% WER nguyên bản. Bên trái là thực nghiệm pilot 200 câu từ 2 đồng tác giả S01/S02: G2P thuần thuật toán đưa độ chính xác từ 18.5% lên 82.5% (giảm 49.9% WER), và thêm bảng alias đạt 97.5%.

## Slide 14

[11:15 - 12:05 | Slide 14/16 — Ví dụ thực tế, Độ trễ CPU & Long-Form]
Trên ca thực tế SPK_018: ở REC_0249, B0 nhận nhầm 'Requirement Traceability Matrix' thành 'rửa ngoài mình chắc ability magic' và T5 chèn nhầm 'Firewall', còn LiemWhisper phục hồi chuẩn cụm 3 từ; ở REC_0243, B1 bị trôi sang 'Regression Table Testing' và Stage 3 của Hybrid ghi đè lại chính xác 'Decision Table Testing'. Về tốc độ trên CPU (lưu ý đo bằng Whisper-Tiny CT2 int8 beam=1): nhánh post-processing chỉ tốn 44–49 ms khi trúng cache (99.8% hit) và 971 ms khi chạy live acoustic không cache (RTF = 0.3774, nhanh gấp đôi T5-LoRA). Module bài giảng dài cắt 12 đoạn trên audio 236 giây đạt 0.1682 RTF với recall 4/21 do giải mã tham lam beam=1.

## Slide 15

[12:05 - 12:50 | Slide 15/16 — Giới hạn trung thực, Đạo đức & Lộ trình]
Nhóm minh bạch đầy đủ 6 điểm giới hạn để hội đồng đánh giá khách quan: (1) Mã IRB chính thức đang chờ phòng ban FPTU cấp (pending institutional assignment), nhưng backend đã thi hành chặt xác nhận đồng ý HTTP 400, xóa dữ liệu dây chuyền khi rút lui, ẩn danh SHA-256 và lọc sạch thông tin cá nhân; (2) Còn 44 ca bất đồng nhãn đôi chưa chấm tay xong và 3 ca sót nhãn trong clean_gold; (3) Cần bổ sung ablation tắt riêng Stage 2, baseline ViT5/LLM tiếng Việt có dấu, tập No-Term có file âm thanh thật, đo RTF đầy đủ trên Whisper-Small 2 pass và vá 2 bug nhỏ ở ExactMatchingBaseline / normalization.

## Slide 16

[12:50 - 13:30 | Slide 16/16 — Kết luận & Hỏi đáp]
Tóm lại, LiemWhisper giải quyết bài toán đánh đổi giữa phục hồi thuật ngữ và bảo toàn tiếng Việt với 3 kết quả nổi bật: Hybrid B1 + Selective Gate nâng F1 từ 43.92% lên 87.23% (WER 28.46%, HCR 3.33%, p=0.0045); thuật toán Zero-Alias G2P đạt 81.72% F1 mà không cần từ điển thủ công; toàn bộ mã nguồn, metadata kiểm toán, 165 test cases và manifest SHA-256 được mở theo giấy phép Apache-2.0. Em xin trân trọng cảm ơn quý thầy cô và rất mong nhận được câu hỏi phản biện từ Hội đồng.

## Câu hỏi dự phòng Hội đồng hay hỏi (Q&A Cheat Sheet)

- **Câu hỏi 1: Tại sao Stage 2 R@1 chỉ đạt 13% mà vẫn giữ?** Stage 2 không chạy độc lập để sửa chữ mà đóng góp điểm ưu tiên liên tục `s_ctrl` (`w = +2.99`) vào tổ hợp 6 bằng chứng của Stage 3; thực nghiệm tách rời `P w/o Stage 2` là bước nâng cấp tiếp theo nhóm đã ghi rõ ở Slide 15.
- **Câu hỏi 2: Có công bằng khi `No-Term 100` chỉ dùng text (`audio_path=None`) và RTF dùng Whisper-Tiny?** Nhóm công khai minh bạch ở cả Slide 13, 14 và 15: `No-Term 100` kiểm tra kỷ luật chống chèn nhầm của bộ lọc text/ngữ âm/ngữ cảnh (`0.00% FIR`), còn CPU RTF `0.3774` đo tốc độ bộ xác minh `Whisper-Tiny 39M`.
- **Câu hỏi 3: Thu thập giọng nói sinh viên đã có IRB chưa?** Mã IRB chính thức đang chờ phòng ban FPTU cấp, nhưng hệ thống backend đã cưỡng chế xác nhận đồng ý (`HTTP 400`), xóa dây chuyền khi rút lui, ẩn danh `SPK_` SHA-256 và loại bỏ PII.
