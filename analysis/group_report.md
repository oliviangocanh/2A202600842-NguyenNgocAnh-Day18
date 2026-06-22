# Group Report - Lab 18: Production RAG

**Nhóm:** Cá nhân  
**Ngày:** 2026-06-22

## Thành viên & Phân công

| Tên | Module | Hoàn thành | Tests pass |
|-----|--------|-----------|-----------|
| Nguyễn Ngọc Anh | M1: Chunking | ✅ | 13/13 |
| Nguyễn Ngọc Anh | M2: Hybrid Search | ✅ | 5/5 |
| Nguyễn Ngọc Anh | M3: Reranking | ✅ | 5/5 |
| Nguyễn Ngọc Anh | M4: Evaluation | ✅ | 4/4 |
| Nguyễn Ngọc Anh | M5: Enrichment | ✅ | 10/10 |

## Kết quả RAGAS

| Metric | Naive | Production | Δ |
|--------|-------|-----------|---|
| Faithfulness | 0.4368 | 0.4602 | +0.0234 |
| Answer Relevancy | 0.1584 | 0.1762 | +0.0178 |
| Context Precision | 0.4368 | 0.4602 | +0.0234 |
| Context Recall | 0.1430 | 0.1687 | +0.0257 |

## Key Findings

1. **Biggest improvement:** Hybrid retrieval + enrichment giúp tăng nhẹ cả faithfulness lẫn context precision so với baseline.
2. **Biggest challenge:** Context recall vẫn thấp do corpus có PDF scan ảnh và một số câu hỏi cần multi-hop retrieval.
3. **Surprise finding:** Structure-aware chunking giữ header rất tốt, nhưng chỉ riêng chunking chưa đủ để kéo các câu numeric/policy khó.

## Presentation Notes (5 phút)

1. RAGAS scores (naive vs production): production cải thiện nhẹ ở cả 4 metric.
2. Biggest win - module nào, tại sao: M2 + M1, vì giúp query policy khớp đúng section hơn.
3. Case study - 1 failure, Error Tree walkthrough: chọn câu hỏi về phép năm/thử việc để chỉ ra thiếu context recall.
4. Next optimization nếu có thêm 1 giờ: OCR PDF scan + query expansion + reranking mạnh hơn.
