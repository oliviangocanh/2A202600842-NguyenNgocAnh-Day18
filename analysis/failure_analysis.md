# Failure Analysis - Lab 18: Production RAG

**Nhóm:** Cá nhân  
**Thành viên:** Nguyễn Ngọc Anh

---

## RAGAS Scores

| Metric | Naive Baseline | Production | Δ |
|--------|---------------|------------|---|
| Faithfulness | 0.4368 | 0.4602 | +0.0234 |
| Answer Relevancy | 0.1584 | 0.1762 | +0.0178 |
| Context Precision | 0.4368 | 0.4602 | +0.0234 |
| Context Recall | 0.1430 | 0.1687 | +0.0257 |

## Bottom-5 Failures

### #1
- **Question:** Lương thử việc của nhân viên Junior mức cao nhất là bao nhiêu?
- **Expected:** Trả lời đúng theo chính sách lương/thử việc trong corpus
- **Got:** Context truy hồi chưa đúng trọng tâm, câu trả lời không bám sát mức lương thử việc
- **Worst metric:** `context_recall`
- **Error Tree:** Output sai -> Context đúng? -> Query OK? -> Retrieval chưa tìm đúng đoạn chính sách lương
- **Root cause:** Thiếu context liên quan do truy hồi chưa kéo được chunk salary phù hợp
- **Suggested fix:** Tăng recall bằng chunking tốt hơn, thêm lexical signal cho cụm lương/thử việc, và ưu tiên rerank mạnh hơn

### #2
- **Question:** Phụ cấp ăn trưa hàng tháng là bao nhiêu?
- **Expected:** Trả lời đúng giá trị phụ cấp ăn trưa từ tài liệu
- **Got:** Answer lệch chủ đề hoặc chưa khớp dữ kiện
- **Worst metric:** `answer_relevancy`
- **Error Tree:** Output sai -> Context đúng? -> Query OK? -> Prompt trả lời chưa bám câu hỏi
- **Root cause:** Prompt sinh đáp án quá phụ thuộc context top-1, trong khi câu hỏi numeric cần trích số liệu chính xác
- **Suggested fix:** Ép mô hình trả lời ngắn gọn theo số tiền và kiểm tra numeric grounding

### #3
- **Question:** Nhân viên thử việc có được nghỉ phép năm không?
- **Expected:** Có/không theo policy nghỉ phép
- **Got:** Context recall thấp, thiếu đoạn policy phù hợp
- **Worst metric:** `context_recall`
- **Error Tree:** Output sai -> Context đúng? -> Query OK? -> Retrieval bỏ sót đoạn liên quan
- **Root cause:** Query ngắn và dễ bị over-match với các section nghỉ phép khác
- **Suggested fix:** Thêm hybrid retrieval và structure-aware chunking cho policy headings

### #4
- **Question:** Một nhân viên Senior có 9 năm thâm niên được nghỉ bao nhiêu ngày phép năm và lương trong khoảng nào?
- **Expected:** Cần ghép đúng quy định thâm niên + phép năm + lương
- **Got:** Context bị thiếu một phần thông tin multi-hop
- **Worst metric:** `context_recall`
- **Error Tree:** Output sai -> Context đúng? -> Query OK? -> Multi-hop retrieval chưa gom đủ nguồn
- **Root cause:** Một truy vấn cần nhiều đoạn từ nhiều file nhưng retriever chỉ trả về vài chunk gần nhất
- **Suggested fix:** Tăng số chunk truy hồi, dùng multi-hop query decomposition hoặc rerank theo sub-question

### #5
- **Question:** Có cần kích hoạt xác thực đa yếu tố (MFA) không?
- **Expected:** Trả lời đúng quy định bảo mật
- **Got:** Answer chưa bám sát đúng yêu cầu yes/no
- **Worst metric:** `answer_relevancy`
- **Error Tree:** Output sai -> Context đúng? -> Query OK? -> Prompt chưa ép dạng trả lời rõ ràng
- **Root cause:** Câu hỏi policy ngắn nhưng model trả lời rộng, thiếu grounding
- **Suggested fix:** Dùng answer template yes/no + trích dẫn ngắn từ context

## Case Study (cho presentation)

**Question chọn phân tích:** Nhân viên thử việc có được nghỉ phép năm không?

**Error Tree walkthrough:**
1. Output đúng? -> Chưa, câu trả lời chưa khớp chính sách
2. Context đúng? -> Chưa đủ, retriever bỏ sót chunk policy liên quan
3. Query rewrite OK? -> Chưa tối ưu, query ngắn nên dễ match sai section
4. Fix ở bước: tăng hybrid retrieval + rerank + ưu tiên section header có `structure-aware chunking`

**Nếu có thêm 1 giờ, sẽ optimize:**
- Thêm query expansion cho các câu hỏi policy
- Tăng trọng số BM25 cho keyword tiếng Việt
- OCR PDF scan để không mất nguồn dữ liệu safety/compliance
