# closureplan-lab — Biên dịch không gian hành động: đóng kín tiền điều kiện AND-OR có xét rủi ro

Mô phỏng quy mô đồ chơi của bài báo **Chen, Lin, Yu & Yan, "ClosurePlan:
Executable and Least-Privilege Action-Space Compilation for Multi-Step
Tool Planning via AND-OR Precondition Closure"** (arXiv:2612.24421,
nộp 15/12/2026).

Bài toán: agent chỉ được thấy một tập con tool trong ngân sách token.
Xếp hạng theo relevance (Flat-TopK) phá hai bất biến: một tiền điều
kiện bắc cầu bị bỏ sót (login/search) làm mọi kế hoạch sụp, và tool
phá hoại (delete) bị phơi ra khi tool an toàn hơn (archive) đủ dùng.
ClosurePlan mô hình hóa việc chọn tập tool thành **đóng kín tiền điều
kiện AND-OR có xét rủi ro**: mỗi tool AND qua các slot tiền điều kiện,
mỗi slot OR qua các provider; tập A *executable* khi A = Reach(A)
(điểm cố định nhỏ nhất của phép grounding, loại chu trình tự đỡ mà
ràng buộc cục bộ x_t ≤ Σx_p không bắt được); mục tiêu cộng tính hoặc
hiệu chuẩn bao phủ J_cal với intent fallback Effect-Typed OR; giải
chính xác bằng MILP cắt lười theo SCC, hoặc đóng gói closure kèm
chứng chỉ đối ngẫu LP U(μ) và chỉ escalate lên solver chính xác khi
chứng chỉ lỏng (CP-Adapt, bảo đảm (1−τ)). Bài báo chứng minh NP-hard
mạnh, greedy tệ tùy ý (Định lý 1), và báo cáo AppWorld completion
0,0% → 8,9–29,8%, phơi nhiễm high-risk giảm 7,4–8,2% so greedy closure
tương đương, prompt-injection exposure 63,2% → 29,2% (số liệu tác giả
công bố, lab này không tái lập phần thực nghiệm LLM).

## Cài đặt những gì

- **Grounding**: Reach(A), level, MPR (tỉ lệ slot thiếu provider, kiểm
  tra cục bộ), HRE (số tool rủi ro ≥ 0,6), kiểm tra executable.
- **Mục tiêu** J_base/J_cal đúng mục 2.1: surplus làm sắc, fallback
  Effect-Typed OR (destructive → mọi sibling an toàn hơn; constructive
  write → chỉ reversible staging, không bao giờ read-only; δ = 0,15),
  khử thiên lệch chi phí u_i(c_i/c_ref)^α và bao phủ mutation
  (1−γ)max + γΣ qua intent telescoping.
- **Oracle chính xác** liệt kê 2^n trên tập executable trong ngân
  sách; **nới lỏng bao phủ cục bộ + cắt lười witness** (bản tương
  đương CP-Exact): mỗi vòng cắt cấm tập chứa toàn bộ phần chưa
  grounding U mà không chạm provider ngoài U của các slot chứng nhân.
- **CP-Dual**: đóng gói bundle closure rẻ nhất theo slot (chi phí hiệu
  chỉnh rủi ro), chọn theo ΔJ/Δtoken, safe-swap; **chứng chỉ LP**
  U(μ) theo công thức (8) bằng simplex hai pha tự cài (quy tắc Bland);
  **CP-Adapt** cổng chứng chỉ τ.
- **Rút gọn active-set** A(q) = Clos(pool ∪ Subs(pool)) + cắt provider
  bị trội (Lemma 2).
- **Baseline**: Flat-TopK, greedy đơn lẻ trên Φ(S)=J(Reach(S)), greedy
  closure theo slot, BFS-closure, atomic-closure, risk filter, local
  search swap/add/drop.
- **Họ chứng nhân**: ví dụ login/search/archive/delete/draft, hai họ
  greedy-failure của Định lý 1, vòng tự đỡ, catalog ngẫu nhiên trồng
  tập needed (tiền điều kiện relevance thấp, decoy relevance cao),
  xóa cạnh FN (Định lý 2), slot giả (Lemma 1), mặt Pareto J/HRE/cost.

## Phát hiện chính (benchmark 15 bảng, ~26 giây)

- **Flat-TopK sụp đúng như bài báo mô tả.** Trên 30 catalog ngẫu nhiên
  n = 13: MPR = 0,576, executable 0/30, J chỉ 0,269 của oracle, HRE
  3,73 (cao nhất); ngân sách càng chặt càng tệ (B = 0,25 tổng cost:
  tỉ lệ 0,070). RiskFilter cứng cũng không cứu được (MPR 0,511,
  executable 0,03): lọc rủi ro mà không đóng kín tiền điều kiện thì
  vẫn không chạy được.
- **Greedy tệ tùy ý là thật, và CP-Dual cũng cần chứng chỉ.** Họ
  Định lý 1(2): tỉ lệ greedy/oracle = đúng ε (0,5 → 0,0001). Nhưng ở
  ε = 0,5 chính CP-Dual cũng chọn decoy vì mật độ ΔJ/Δtoken của decoy
  thắng bundle đắt — đóng gói theo mật độ không có bảo đảm; thứ cứu
  nó là chứng chỉ LP. Ở họ provider dùng chung Định lý 1(3), bundle
  rẻ nhất theo từng slot {t,a,b} tốn 5 > B = 4 trong khi {t,p} tốn 4:
  U(μ) = 1,000 = J* nên cổng chứng chỉ escalate và CP-Adapt trả đúng
  tối ưu ở mọi ε.
- **Chu trình tự đỡ là lỗ hổng thật của nới lỏng cục bộ.** Vòng k tool
  tự đỡ nhau: nới lỏng cho giá trị k, oracle chỉ 0,40 (decoy
  grounding được), gap k − 0,4; cắt lười witness khôi phục tối ưu
  trong 2 vòng. Catalog ngẫu nhiên có chu trình: gap nới lỏng đầu
  trung bình 1,052 (max 4,279), số vòng cắt trung bình 2,95 (max
  14), lỗi so oracle bằng 0 tuyệt đối 20/20.
- **CP-Dual gần oracle, greedy closure phơi rủi ro hơn.** J/oracle:
  CP-Dual 0,922 (min 0,708), +local search 0,949, greedy closure
  0,874 nhưng HRE 3,13 so CP-Dual 2,57 và oracle 2,63 — greedy
  closure "mua" thêm utility bằng tool rủi ro. Atomic-closure
  executable nhưng phình: 0,673. Ngân sách 0,25: CP-Dual 0,869 so
  greedy closure 0,699.
- **Chứng chỉ LP khá chặt nhưng ở quy mô đồ chơi escalate vẫn
  thường xuyên.** U(μ)/J* trung bình 1,074, trung vị 1,051, max
  1,406; chỉ 50% instance có U ≤ 1,05J*. Với τ = 0,05 mặc định của
  bài báo, CP-Adapt escalate 73% instance (và đạt đúng tối ưu);
  τ = 0,2 escalate 30%, tỉ lệ J/J* = 0,978 (min 0,874, vẫn trên sàn
  bảo đảm 0,8). Tính "mili-giây, hiếm khi escalate" của bài báo phụ
  thuộc catalog lớn/pool top-K thưa, không tự có ở mọi instance.
- **Intent fallback cho tín dụng thừa cho sibling yếu.** Trong ví dụ
  chạy: {login, search, draft} có J = 1,417 thắng {login, search,
  archive} J = 0,968, dù utility thô của draft chỉ 0,53 so archive
  1,03 — intent mang peak utility của delete (0,95) bị kích hoạt
  trọn vẹn bởi sibling yếu nhất trong h, trong khi sibling mạnh nhất
  bị trừ peak khỏi trọng số. Cơ chế vẫn đúng mục tiêu least-privilege
  (bật fallback: HRE 3,33 → 2,80) nhưng trả giá utility thô
  4,065 → 3,485 và có thể chọn tool an toàn-yếu thay vì an toàn-mạnh.
- **J_cal đánh đổi proxy lấy cấu trúc.** (α, γ) = (0,5; 0,25) của bài
  báo: |A| 6,93 → 5,80, số mutation 5,40 → 4,27, cost trung bình
  82 → 86, nhưng tập chọn chỉ đạt 0,849 của J_base tối ưu — hiệu
  chuẩn chỉ thắng nếu J_base thật sự là proxy lệch, điều mô phỏng
  này không tự chứng minh được. Quét λ: HRE 3,33 (λ=0) → 0,13 (λ=2),
  utility thô 3,58 → 1,46.
- **Lemma 2 cần đúng giả thiết của nó.** Rút gọn active-set chỉ
  lossless 30/30 khi utility ngoài pool top-K bằng 0 (surplus làm
  sắc) **và** bước cắt provider bị trội không chạm thành viên intent
  fallback (utility thô 0 nhưng mang giá trị intent; thiếu điều kiện
  này mất tối ưu 2/30). |A(q)| vẫn 0,81n ở n = 13 — rút gọn mạnh của
  bài báo đến từ pool top-K trên catalog hàng nghìn tool.
- **Cận nhiễu rất lỏng.** Xóa cạnh FN = 0,4: witness vẫn sống sót
  0,855 so cận (1−FN)^d = 0,129 của Định lý 2 (d đếm slot, không đếm
  cạnh witness phân biệt, và provider dự phòng cứu hầu hết). Slot
  giả một provider (Lemma 1): 11% làm tool không grounding được,
  chi phí tăng trung bình bằng 0,683 cận trên.
- **Completion proxy phơi bày khoảng cách proxy–ngữ nghĩa.** Ngay cả
  oracle của J chỉ chứa trọn tập needed trồng sẵn 10% instance
  (needed tốn trung bình 0,89B): tối ưu đúng mục tiêu proxy không
  đồng nghĩa giữ đủ tool cần cho task, đúng cảnh báo tách bạch ba
  tầng của bài báo.
- **Quy mô**: CP-Dual thuần Python n = 160 tốn ~1,0 giây (tính lại
  bundle mỗi vòng), LP ~0,27 giây, gap chứng chỉ 0,037; oracle
  n = 16 đã 0,56 giây.

## Chạy

```bash
PYTHONPATH=. python3 -m unittest discover -s tests -v   # 19 test
PYTHONPATH=. python3 benchmarks/bench_closureplan.py    # 15 bảng
```

## English summary

Toy-scale simulation of ClosurePlan (arXiv:2612.24421): risk-aware
AND-OR precondition closure for token-budgeted tool selection.
Implements executable grounding Reach(A), J_base/J_cal objectives with
Effect-Typed OR fallback intents, exact 2^n oracle, local-coverage
relaxation with lazy witness cuts, amortized closure packing (CP-Dual)
with an LP dual certificate U(mu), certificate-gated CP-Adapt,
lossless active-set reduction, and the Theorem 1/2 + Lemma 1 witness
families. Findings: Flat-TopK has MPR 0.576 and 0/30 executable sets;
single-item greedy ratio equals epsilon exactly, and CP-Dual itself
needs the LP certificate (it picks the decoy at eps=0.5); self-
supporting cycles fool local coverage by k-0.4 while lazy cuts recover
the optimum; CP-Dual reaches 0.922 of oracle with lower high-risk
exposure than greedy closure (2.57 vs 3.13); the LP certificate is
tight (U/J* mean 1.074) yet tau=0.05 still escalates 73% of toy
instances; fallback intents over-credit weak safe siblings (draft
J=1.417 beats archive J=0.968 despite raw utility 0.53 vs 1.03);
active-set reduction is lossless only under zero utility outside the
pool and intent-aware pruning.
