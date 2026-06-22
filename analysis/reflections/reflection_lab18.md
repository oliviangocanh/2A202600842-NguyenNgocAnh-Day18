# Reflection - Lab 18: Production RAG

**Họ tên:** [Điền họ tên của bạn]  
**Môn:** Production RAG Pipeline

---

## 1. Mapping bài giảng -> code

| Lecture Concept | Module | Hàm cụ thể | Observation |
|----------------|--------|------------|-------------|
| Semantic chunking | M1 | `chunk_semantic()` | Gom theo block thay vì cắt từng câu giúp giảm fragmentation và giữ ngữ nghĩa tốt hơn baseline. |
| Hierarchical retrieval | M1 | `chunk_hierarchical()` | Parent/child giúp truy hồi chunk nhỏ nhưng vẫn giữ ngữ cảnh lớn khi cần. |
| Structure-aware chunking | M1 | `chunk_structure_aware()` | Giữ header Markdown làm section metadata, rất hữu ích cho policy docs. |
| BM25 + Dense fusion | M2 | `reciprocal_rank_fusion()` | Kết hợp lexical và semantic để tăng khả năng bắt đúng câu hỏi tiếng Việt. |
| Cross-encoder reranking | M3 | `CrossEncoderReranker.rerank()` | Rerank giúp đưa câu liên quan lên đầu, giảm nhiễu từ retrieval bước trước. |
| RAGAS 4 metrics | M4 | `evaluate_ragas()` | 4 metric phản ánh được chất lượng end-to-end thay vì chỉ đo retrieval. |
| Contextual enrichment | M5 | `contextual_prepend()` | Gắn ngữ cảnh trước khi embed giúp chunk rõ nguồn gốc hơn. |

## 2. Khó khăn và cách giải quyết

- Lỗi gặp phải: `ModuleNotFoundError: No module named 'pypdf'`
- Cách debug: kiểm tra môi trường, thêm fallback để bỏ qua PDF scan ảnh và giữ pipeline chạy được
- Lỗi gặp phải: `UnicodeEncodeError` trên Windows console
- Cách debug: reconfigure stdout sang UTF-8 trong các file có output tiếng Việt
- Kiến thức thiếu: cách ghép BM25 với tiếng Việt
- Cách bổ sung: chuẩn hoá underscore `_` thành khoảng trắng và dùng fallback lexical score khi thư viện nặng không sẵn sàng

## 3. Action plan cho project cá nhân

**Project:** [Tên project của bạn]

### Hiện tại
- RAG pipeline hiện tại: có chunking, search, rerank và evaluation cơ bản
- Known issues: recall còn thấp, đặc biệt với query numeric/multi-hop và tài liệu scan ảnh

### Plan áp dụng
1. [ ] Chunking strategy: giữ structure-aware cho tài liệu policy, kết hợp hierarchical cho long docs
2. [ ] Search: dùng hybrid search (BM25 + dense) vì query tiếng Việt có cả keyword và semantic intent
3. [ ] Reranking: bật cross-encoder cho top-k nhỏ để giảm nhiễu
4. [ ] Evaluation: dùng RAGAS khi có điều kiện, thêm custom checks cho câu hỏi numeric/policy yes-no
5. [ ] Enrichment: contextual prepend + summary cho các chunk chính sách và compliance

### Timeline
- Tuần 1: chuẩn hóa dữ liệu và chunking
- Tuần 2: hoàn thiện retrieval + reranking
- Tuần 3: xây evaluation và failure analysis
- Tuần 4: tối ưu prompt, benchmark, và viết báo cáo cuối
