---
title: Pretraining and Scaling Laws
updated: 2026-12-27
order: 3
tags: [llms, scaling]
aliases: [Scaling Laws, Pretraining, Chinchilla]
---

> **Vì sao quan trọng?** Pretraining một mô hình lớn tốn hàng triệu giờ GPU, nên bạn chỉ có một lần để làm đúng. Scaling law (quy luật mở rộng quy mô) là phát hiện thực nghiệm rằng loss của một [[Language Model|mô hình ngôn ngữ]] giảm theo một quy luật lũy thừa trơn tru, dự đoán được, theo kích thước mô hình, lượng dữ liệu và lượng tính toán. Nhờ đó, bạn có thể chạy các thí nghiệm nhỏ, khớp một đường cong, rồi quyết định *trước* lần chạy lớn rằng mô hình nên lớn cỡ nào và cần cho nó học bao nhiêu token.

**Cần biết trước:** [[Language Models]] · [[Tokenization]] · [[Transformer]] · [[Stochastic Gradient Descent]] · [[Overfitting and Generalization]] · [[Lagrange Multipliers]]<br>**Đọc tiếp:** [[Fine-Tuning and LoRA]] · [[In-Context Learning]] · [[FLOPs and Memory of a Transformer]] · [[Data Parallelism]] · [[Mixed Precision]] · [[Long Context]]
{: .nb-path}

## Một ngân sách, hai cách tiêu {#one-budget-two-ways-to-spend-it}

**Pretraining** chỉ đơn giản là dự đoán token kế tiếp trên một kho văn bản khổng lồ, phần lớn không có nhãn (trang web, sách, code, bài báo), thường cỡ hàng nghìn tỷ token, và chỉ đi qua dữ liệu một lần hoặc gần như vậy. Mục tiêu huấn luyện không có gì đặc biệt; điều đặc biệt là quy mô, và công sức bỏ vào kho văn bản.

**Chuẩn bị kho văn bản.** Văn bản web thô không được dùng nguyên trạng. Người ta tách lấy phần chữ của từng trang, bỏ các trang gần trùng nhau ([[Data Quality]]), lọc trang kém chất lượng bằng quy tắc hoặc bằng một bộ phân loại nhỏ, rồi trộn các nguồn theo tỷ lệ đã chọn. Với cùng một ngân sách, khâu này làm kết quả thay đổi rất nhiều. Trong một thí nghiệm có đối chứng, cùng một mô hình 7B được huấn luyện hai lần trên 138B token với cùng thiết lập. Việc chỉ giữ lại 10% số trang web được một bộ phân loại nhỏ chấm điểm cao nhất đã nâng accuracy trên MMLU, một bộ câu hỏi thi bốn lựa chọn, từ 25.5% (đoán bừa được 25%) lên 38.3% (DCLM, Li và cộng sự, 2024). Với learning rate thấp hơn, cũng bộ lọc đó giúp được ít hơn, chỉ lên 29.2%. Các scaling law bên dưới đúng với một kho văn bản cố định.

Với một ngân sách tính toán cố định, bạn phải đánh đổi: mô hình lớn hơn học được nhiều hơn trên mỗi token nhưng được thấy ít token hơn; mô hình nhỏ hơn thấy nhiều token hơn nhưng sớm bão hòa. Quá lớn thì bạn phải dừng khi mô hình vẫn còn được huấn luyện chưa đủ; quá nhỏ thì thêm dữ liệu cũng chẳng giúp được gì. Scaling law cho bạn biết điểm cân bằng nằm ở đâu, và điều bất ngờ là các đường cong *đều đặn* đến mức nào: chúng là những đường thẳng trên đồ thị log-log, trải dài qua nhiều bậc độ lớn.

## Đếm lượng tính toán: C ≈ 6ND từ đâu ra {#counting-compute-where-c--6nd-comes-from}

Huấn luyện một dense Transformer (mọi tham số đều được dùng cho mỗi token) có $$N$$ tham số trên $$D$$ token tốn khoảng

$$
C \approx 6 N D \ \text{FLOPs}.
$$

Gần như mọi tham số đều nằm trong các ma trận trọng số, và gần như mọi phép tính đều là nhân ma trận. Hãy đếm cho một lớp tuyến tính $$y = x W$$ với $$W \in \mathbb{R}^{m \times n}$$, tức có $$mn$$ tham số, áp dụng cho một token $$x \in \mathbb{R}^{m}$$:

- **Forward pass:** mỗi đầu ra là tổng của $$m$$ tích, nên có $$mn$$ phép nhân và $$mn$$ phép cộng: $$2mn$$ FLOP, tức **2 FLOP cho mỗi tham số**.
- **Backward pass, gradient theo đầu vào:** $$\partial L / \partial x = (\partial L / \partial y)\, W^\top$$, thêm một phép nhân ma trận cùng kích thước: 2 FLOP cho mỗi tham số. Đây là thứ giúp gradient chảy về các lớp phía trước ([[Backpropagation]]).
- **Backward pass, gradient theo trọng số:** $$\partial L / \partial W = x^\top (\partial L / \partial y)$$, một tích ngoài cùng kích thước: thêm 2 FLOP cho mỗi tham số.

Tổng cộng $$2 + 2 + 2 = 6$$ FLOP cho mỗi tham số trên mỗi token; nhân với $$N$$ tham số và $$D$$ token. Có hai thứ bị bỏ qua: các điểm attention $$QK^\top$$ và tích của chúng với $$V$$ không có tham số, và chúng nhỏ trừ khi ngữ cảnh rất dài; còn bước cập nhật của optimizer tốn vài FLOP cho mỗi tham số trên mỗi *bước*, không phải trên mỗi token, nên không đáng kể. Với một mô hình [[Mixture of Experts]], $$N$$ là số tham số hoạt động cho mỗi token, không phải tổng số tham số. Xem cách đếm đầy đủ trong [[FLOPs and Memory of a Transformer]].

## Các quy luật lũy thừa của Kaplan {#kaplans-power-laws}

**Kaplan và cộng sự (2020).** Bằng cách khớp rất nhiều lần chạy, OpenAI tìm ra các quy luật lũy thừa như $$L(N) \propto N^{-0.076}$$ (khi có đủ dữ liệu), $$L(D) \propto D^{-0.095}$$ (khi mô hình đủ lớn) và, dọc theo những lần chạy tốt nhất, $$L(C) \propto C^{-0.050}$$. Một quy luật lũy thừa là một đường thẳng trên đồ thị log-log: $$\log L = \text{const} - 0.076 \log N$$. Hãy đọc số mũ như sau: "tăng số tham số lên 10× thì loss được nhân với $$10^{-0.076} = 0.84$$". Khuyến nghị của họ về cách phân bổ lượng tính toán là

$$
N_{\text{opt}} \propto C^{0.73}, \qquad D_{\text{opt}} \propto C^{0.27},
$$

tức là dồn phần lớn ngân sách tăng thêm vào một mô hình lớn hơn. GPT-3 (175B tham số, 300B token, chưa tới 2 token cho mỗi tham số) đi theo công thức này.

<figure class="nb-fig">
<img src="/assets/img/notebook/pretraining-scaling-kaplan-power-laws.png" alt="Ba ô hình log-log của loss trên tập test. Trái: loss theo lượng tính toán tính bằng PF-day từ 1e-9 đến 10, với nhiều đường học mờ màu xanh dương có đường bao dưới bám theo một đường màu cam L = (C_min / 2.3e8)^-0.050. Giữa: loss theo kích thước tập dữ liệu tính bằng token từ khoảng 2e7 đến 2e9, các điểm nằm trên một đường thẳng L = (D / 5.4e13)^-0.095. Phải: loss theo số tham số không tính embedding từ khoảng 1e4 đến 1e9, các điểm nằm trên một đường thẳng L = (N / 8.8e13)^-0.076." width="680" loading="lazy">
<figcaption>Hình 1. Ba quy luật lũy thừa của Kaplan: loss trên tập test của mô hình ngôn ngữ theo lượng tính toán, kích thước tập dữ liệu và số tham số, mỗi đồ thị dùng trục log-log, nơi một quy luật lũy thừa là một đường thẳng. Ở bên trái, mỗi đường mờ là một lần huấn luyện; đường bao dưới màu đen là loss tốt nhất đạt được ở mỗi mức ngân sách tính toán. Ở ô giữa và ô phải, hai nguồn lực còn lại được đặt đủ lớn để không giới hạn loss.
<span class="nb-credit">Nguồn: Kaplan và cộng sự (2020), <a href="https://arxiv.org/abs/2001.08361">Scaling Laws for Neural Language Models</a>, Hình 1.</span></figcaption>
</figure>

## Mặt loss của Chinchilla {#chinchillas-loss-surface}

**Chinchilla (Hoffmann và cộng sự, 2022).** DeepMind làm lại phân tích bằng ba phương pháp. Phương pháp trực tiếp nhất là **iso-FLOP**: cố định một ngân sách $$C$$, huấn luyện vài mô hình kích thước khác nhau, mỗi mô hình trên $$D = C / 6N$$ token, rồi vẽ loss cuối cùng theo $$N$$. Đường cong có hình chữ U (mô hình quá nhỏ thì underfitting, mô hình quá lớn thì được thấy quá ít token); điểm thấp nhất của nó là $$N$$ tốt nhất cho ngân sách đó. Lặp lại với nhiều mức ngân sách và khớp một đường thẳng qua các điểm cực tiểu trên đồ thị log-log (Hình 2). Phương pháp thứ ba khớp một công thức duy nhất cho mọi lần chạy:

$$
L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}} .
$$

Mỗi số hạng đều có ý nghĩa: $$E$$ là loss không thể giảm thêm (entropy của chính văn bản), $$A / N^\alpha$$ là cái giá của việc mô hình có hữu hạn tham số, $$B / D^\beta$$ là cái giá của việc dữ liệu có hạn. Khi số tham số và dữ liệu đều vô hạn, cả hai khoản phạt biến mất và loss tiến về $$E$$.

<figure class="nb-fig">
<img src="/assets/img/notebook/pretraining-scaling-chinchilla-isoflop.svg" alt="Ba ô hình. Trái: loss huấn luyện theo số tham số từ khoảng 50M đến 30B trên trục log, mỗi mức trong chín ngân sách tính toán từ 6e18 đến 3e21 FLOP là một đường cong hình chữ U gồm các điểm; ngân sách cao hơn cho đường cong thấp hơn, với điểm cực tiểu dịch sang các mô hình lớn hơn. Giữa: số tham số tối ưu ở mỗi mức ngân sách, các chấm đen nằm trên một đường thẳng màu cam trên trục log-log, được ngoại suy tới 63B tham số ở khoảng 5.8e23 FLOP. Phải: số token tối ưu, cũng nằm trên một đường thẳng, được ngoại suy tới 1.4T token ở cùng ngân sách." width="680" loading="lazy">
<figcaption>Hình 2. Phương pháp iso-FLOP trên chính các lần chạy của Chinchilla. Trái: ở mỗi mức ngân sách cố định (mỗi màu một ngân sách, từ 6 × 10¹⁸ đến 3 × 10²¹ FLOP), loss cuối cùng theo kích thước mô hình có một đáy rõ rệt. Giữa và phải: vị trí các đáy nằm trên những đường thẳng trong không gian log-log, cả với số tham số tối ưu lẫn số token tối ưu. Ngoại suy tới ngân sách của Gopher, các đường này cho ra 63B tham số và 1.4T token, dẫn tới mô hình Chinchilla 70B.
<span class="nb-credit">Nguồn: Hoffmann và cộng sự (2022), <a href="https://arxiv.org/abs/2203.15556">Training Compute-Optimal Large Language Models</a>, Hình 3.</span></figcaption>
</figure>

Các con số trong bài này và trong widget bên dưới dùng hàm loss đã khớp của Chinchilla theo bản khớp lại của Besiroglu và cộng sự (2024): $$E = 1.82$$, $$A = 482.0$$, $$B = 2085.4$$, $$\alpha = 0.348$$, $$\beta = 0.366$$. Khi đó $$\beta/(\alpha+\beta) = 0.51$$, khớp với kết luận "tăng N và D như nhau".

Vì sao không dùng các hằng số in trong bài báo Chinchilla? Các giá trị trong Hoffmann và cộng sự (E = 1.69, A = 406.4, B = 410.7, α = 0.34, β = 0.28) ngụ ý khoảng 90 token cho mỗi tham số ở ngân sách của Chinchilla, mâu thuẫn với con số ~20 của chính bài báo. (Đường xanh lá trong Hình 4 cho khoảng 70 với cùng bản khớp này; kết quả nhạy với việc làm tròn đến mức đó.) Optimizer dùng để khớp các hằng số này đã dừng trước khi hội tụ, như các tác giả xác nhận về sau. Bản tái lập của Besiroglu và cộng sự khớp lại dữ liệu và thu được ~18–20; hãy dùng các hằng số của bản này (như ở đây) mỗi khi bạn thay số vào công thức.

## Suy ra kích thước mô hình tối ưu về tính toán {#deriving-the-compute-optimal-model-size}

Câu hỏi là: với một ngân sách cố định, cặp $$N$$ và $$D$$ nào cho loss thấp nhất?

$$
\min_{N, D}\ E + A N^{-\alpha} + B D^{-\beta} \quad \text{subject to} \quad 6 N D = C .
$$

Dùng một [[Lagrange Multipliers|nhân tử Lagrange]] $$\lambda$$: tại điểm tối ưu, gradient của loss song song với gradient của ràng buộc.

$$
\frac{\partial L}{\partial N} = -\alpha A N^{-\alpha - 1} = \lambda \cdot 6 D, \qquad \frac{\partial L}{\partial D} = -\beta B D^{-\beta - 1} = \lambda \cdot 6 N .
$$

Nhân phương trình thứ nhất với $$N$$ và phương trình thứ hai với $$D$$. Cả hai vế phải đều trở thành $$6 \lambda N D$$, nên hai vế trái bằng nhau:

$$
\alpha \cdot \frac{A}{N^{\alpha}} = \beta \cdot \frac{B}{D^{\beta}} .
$$

Đây là toàn bộ câu trả lời, nói bằng lời: **phân bổ tính toán sao cho hai khoản phạt, nhân với số mũ tương ứng, bằng nhau.** Nếu số hạng của mô hình lớn hơn, chuyển một chút tính toán từ token sang tham số sẽ làm loss giảm, và ngược lại. (Thay $$D = C / 6N$$ vào rồi cho $$dL/dN = 0$$ cũng cho ra đúng điều kiện này.)

Giải điều kiện này cùng với ràng buộc ngân sách, ta được hai định luật lũy thừa:

$$
N_{\text{opt}} = G \left(\tfrac{C}{6}\right)^{\beta / (\alpha + \beta)}, \qquad D_{\text{opt}} = \frac{C/6}{N_{\text{opt}}} = G^{-1} \left(\tfrac{C}{6}\right)^{\alpha / (\alpha + \beta)}, \qquad G = \left(\frac{\alpha A}{\beta B}\right)^{1/(\alpha + \beta)} .
$$

<details class="nb-more" markdown="1">
<summary markdown="span">Giải tìm N</summary>

Thay $$D = C / (6N)$$, nên $$D^{-\beta} = (C/6)^{-\beta} N^{\beta}$$:

$$
\alpha A N^{-\alpha} = \beta B \left(\tfrac{C}{6}\right)^{-\beta} N^{\beta}
$$

$$
N^{\alpha + \beta} = \frac{\alpha A}{\beta B} \left(\tfrac{C}{6}\right)^{\beta}
$$

Lấy căn bậc $$(\alpha + \beta)$$ ta được $$N_{\text{opt}}$$; ngân sách khi đó cho $$D_{\text{opt}}$$.

</details>

Hai số mũ cộng lại bằng 1, đúng như phải thế vì $$N D = C/6$$. Các bản khớp của Chinchilla cho cả hai số mũ xấp xỉ **0.5**, nên số tham số và số token nên tăng *như nhau*, theo tỷ lệ khoảng

$$
D_{\text{opt}} \approx 20\, N_{\text{opt}} \quad \text{(about 20 tokens per parameter)}.
$$

Tỷ lệ này không hoàn toàn cố định: $$D_{\text{opt}} / N_{\text{opt}} = G^{-2} (C/6)^{(\alpha - \beta)/(\alpha + \beta)}$$, và với các giá trị khớp lại $$\alpha = 0.348$$, $$\beta = 0.366$$ (ở trên), số mũ là $$-0.025$$, nên tỷ lệ trôi chậm từ khoảng 22 token mỗi tham số ở $$10^{21}$$ FLOP xuống 18 ở $$10^{24}$$.

## Chọn kích thước mô hình cho 10²¹ FLOP {#sizing-a-model-for-10-flops}

Với $$C = 10^{21}$$ FLOP và quy tắc kinh nghiệm $$D = 20N$$: $$C = 6 \cdot N \cdot 20N = 120 N^2$$, nên

$$
N = \sqrt{10^{21} / 120} = 2.9 \times 10^{9}, \qquad D = 20N = 5.8 \times 10^{10} .
$$

Tức là một mô hình 2.9B trên 58B token. Cực tiểu hóa bằng phương pháp số hàm $$L$$ đã khớp dọc theo $$6ND = 10^{21}$$ cho 2.8B tham số và 60B token (22 token mỗi tham số), với loss dự đoán là 2.31 nat mỗi token. Tại điểm tối ưu, hai khoản phạt là 0.249 (mô hình) và 0.237 (dữ liệu), và đúng là $$0.348 \times 0.249 = 0.366 \times 0.237 = 0.087$$.

**Đáy phẳng đến mức nào?** Với cùng ngân sách, một mô hình nhỏ hơn hoặc lớn hơn mức tối ưu 2× chỉ mất 0.015 nat; lệch 4× mất 0.06; lệch 10× mất 0.17. Chọn gần đúng là quan trọng, còn chọn chính xác tuyệt đối thì không.

<figure class="nb-fig">
<div class="nb-widget" data-widget="scaling" data-config='{"log_c":21}'></div>
<figcaption>Thử xem: mỗi ngân sách tính toán C ứng với một đường cong gồm các cách chia (N, D = C / 6N) có thể có. Mô hình quá nhỏ (bên trái) hay quá lớn (bên phải) đều thiệt; điểm cực tiểu được đánh dấu là mô hình tối ưu về tính toán. Hãy để ý đáy phẳng đến mức nào, và điểm tối ưu dịch sang phải khoảng √10 lần mỗi khi lượng tính toán tăng 10×.</figcaption>
</figure>

## Vì sao Kaplan ra kết quả khác {#why-kaplan-got-a-different-answer}

Hai khuyến nghị khác nhau rất xa. Hình 3 cho thấy mỗi bên sẽ tiêu một ngân sách lớn gấp 100× như thế nào.

<figure class="nb-fig">
<svg viewBox="0 0 520 250" width="520" role="img" aria-label="Với lượng tính toán gấp 100 lần, cách scaling của Kaplan tăng số tham số khoảng 29 lần và số token 3.5 lần; Chinchilla tăng cả hai 10 lần">
<text class="tb" x="20" y="22">Tính toán gấp 100× (C = 6ND): N và D tăng bao nhiêu?</text>
<text class="t" x="130" y="48">Kaplan et al. 2020: N ∝ C^0.73, D ∝ C^0.27</text>
<text class="ts" x="122" y="69" text-anchor="end">tham số N</text>
<rect class="f2" x="130" y="56" width="204.4" height="18" fill-opacity="0.8"/>
<text class="t" x="340.4" y="70">×29</text>
<text class="ts" x="122" y="93" text-anchor="end">token D</text>
<rect class="f2" x="130" y="80" width="75.6" height="18" fill-opacity="0.8"/>
<text class="t" x="211.6" y="94">×3.5</text>
<text class="t" x="130" y="136">Chinchilla 2022: N ∝ C^0.5, D ∝ C^0.5</text>
<text class="ts" x="122" y="157" text-anchor="end">tham số N</text>
<rect class="f1" x="130" y="144" width="140.0" height="18" fill-opacity="0.8"/>
<text class="t" x="276.0" y="158">×10</text>
<text class="ts" x="122" y="181" text-anchor="end">token D</text>
<rect class="f1" x="130" y="168" width="140.0" height="18" fill-opacity="0.8"/>
<text class="t" x="276.0" y="182">×10</text>
<line class="grid" x1="130" y1="52" x2="130" y2="102"/><line class="grid" x1="130" y1="140" x2="130" y2="216"/><text class="ts tc" x="130" y="232">×1</text>
<line class="grid" x1="270" y1="52" x2="270" y2="102"/><line class="grid" x1="270" y1="140" x2="270" y2="216"/><text class="ts tc" x="270" y="232">×10</text>
<line class="grid" x1="410" y1="52" x2="410" y2="102"/><line class="grid" x1="410" y1="140" x2="410" y2="216"/><text class="ts tc" x="410" y="232">×100</text>
<text class="ts" x="434" y="232">(thang log)</text>
</svg><figcaption>Hình 3. Mỗi khuyến nghị chia một ngân sách tính toán lớn gấp 100× như thế nào. Kaplan dồn phần lớn vào tham số (mô hình ×29, dữ liệu ×3.5); Chinchilla chia đều (mỗi bên ×10), giữ số token trên mỗi tham số cố định ở khoảng 20.</figcaption>
</figure>

Vì sao lại khác nhau? Nhóm tác giả Chinchilla cho rằng nguyên nhân là lịch learning rate (learning-rate schedule): Kaplan dùng chung một lịch cosine dài cho mọi lần chạy, nên các lần chạy ngắn bị dừng khi learning rate chưa kịp giảm và trông tệ hơn thực tế. Các thí nghiệm về sau cho thấy đây chỉ là phần nhỏ nhất của câu trả lời. Porian và cộng sự (2024) tái lập số mũ lớn của Kaplan rồi sửa thiết lập từng bước một:

| thiết lập | số mũ $$a$$ trong $$N_{\text{opt}} \propto C^{a}$$ |
|---|---|
| như Kaplan và cộng sự | 0.84 |
| thêm: tính cả lớp đầu ra vào $$N$$ và vào số FLOP | 0.71 |
| thêm: rút ngắn giai đoạn warmup của learning rate cho các mô hình nhỏ | 0.60 |
| thêm: khớp lịch cosine với độ dài của từng lần chạy | 0.57 |
| thay cho lịch cosine: tinh chỉnh batch size, learning rate và $$\beta_2$$ của Adam theo từng kích thước mô hình | 0.50 |

(Bản khớp thô của Kaplan cho 0.88; con số 0.73 đã công bố có kèm một phép hiệu chỉnh cho batch size.)

Những chỗ sửa quan trọng nhất đều liên quan đến các lần chạy nhỏ. Lớp đầu ra chiếm một phần lớn trong một mô hình nhỏ, nên bỏ nó ra khỏi phép đếm khiến mô hình nhỏ trông rẻ hơn thực tế. Dùng chung một giai đoạn warmup dài và một batch size lớn cho mọi lần chạy thì khiến mô hình nhỏ cần nhiều token hơn mức đáng ra phải có. Cả hai đều làm cho mô hình tốt nhất ở ngân sách nhỏ có kích thước quá nhỏ, trong khi các ngân sách lớn hầu như không bị ảnh hưởng, nên đường khớp dốc quá mức. Bài học này đúng với mọi nghiên cứu về scaling: hãy tinh chỉnh các lần chạy nhỏ kỹ như các lần chạy lớn, và đếm đủ lượng tính toán của chúng.

## Chinchilla và Gopher {#chinchilla-versus-gopher}

Để kiểm chứng quy tắc 20:1, DeepMind huấn luyện Chinchilla, 70B tham số trên 1.4T token, với cùng lượng tính toán như Gopher 280B tham số của họ (huấn luyện trên 300B token), và Chinchilla tốt hơn trên gần như mọi benchmark. Nhiều mô hình lớn trước đó đã được huấn luyện trên quá ít token (undertrained).

Thay cả hai vào quy luật đã khớp: Chinchilla (70B, 1.4T token, $$C \approx 5.9 \times 10^{23}$$) có $$L = 1.976$$; Gopher (280B, 300B token, $$C \approx 5.0 \times 10^{23}$$) có $$L = 2.001$$. Số tham số ít hơn bốn lần, loss lại thấp hơn, và về sau chạy rẻ hơn 4×.

## Tính chi phí một lần huấn luyện theo giờ GPU {#costing-a-training-run-in-gpu-hours}

Một mô hình 7B với 20 token mỗi tham số cần $$D = 140$$B token và

$$
C = 6 \times 7 \times 10^{9} \times 1.4 \times 10^{11} = 5.9 \times 10^{21} \ \text{FLOPs}.
$$

Một A100 cho khoảng 312 TFLOP/s ở bf16 lúc đạt đỉnh; với mức tận dụng thực tế 40%, con số là khoảng $$1.25 \times 10^{14}$$ FLOP/s, nên lần chạy mất $$5.9 \times 10^{21} / 1.25 \times 10^{14} \approx 4.7 \times 10^{7}$$ GPU-giây $$\approx 13{,}000$$ giờ GPU, tức khoảng 13 giờ trên 1,024 GPU.

[[FLOPs and Memory of a Transformer]] tinh chỉnh cách đếm này và bổ sung lượng bộ nhớ một lần chạy cần; [[Data Parallelism]] và [[Mixed Precision]] là cách bạn thực sự tiêu $$10^{21}$$+ FLOP trên một cụm máy.

## Over-training để inference rẻ hơn {#over-training-for-cheaper-inference}

Chinchilla cực tiểu hóa lượng tính toán khi *huấn luyện* để đạt một mức loss cho trước. Nhưng một mô hình khi triển khai còn phải trả chi phí cho mỗi token nó sinh ra, và mô hình nhỏ hơn thì rẻ hơn trên mỗi token. Huấn luyện một mô hình 7B trên 15T token (khoảng 2,100 token mỗi tham số) tốn $$C = 6.3 \times 10^{23}$$, bằng ngân sách của Chinchilla. Mô hình tối ưu về tính toán cho ngân sách đó (khoảng 76B trên 1.4T token) đạt $$L = 1.974$$; mô hình 7B đạt 2.032, chỉ kém 0.06 nat, nhưng mỗi token sinh ra lại rẻ hơn khoảng 10×. Vì một mô hình đã triển khai phục vụ nhiều token hơn rất nhiều so với lượng token nó được huấn luyện, các mô hình mở hiện đại (ví dụ Llama 3 8B trên hơn 15T token) được cố ý huấn luyện vượt xa mốc 20:1.

Nói gọn, tối ưu về tính toán không có nghĩa là tối ưu cho triển khai: khi chi phí inference chiếm phần lớn, một mô hình nhỏ hơn được huấn luyện lâu hơn sẽ tốt hơn.

## Những gì scaling law không cho bạn biết {#what-scaling-laws-do-not-tell-you}

Các quy luật này đúng với một kiến trúc cố định, một hỗn hợp dữ liệu cố định và các siêu tham số đã được tinh chỉnh tốt; thay đổi bất kỳ yếu tố nào (hoặc hết dữ liệu mới và phải lặp lại nhiều epoch) đều làm dịch chuyển các đường cong, nên ngoại suy quá xa phạm vi đã khớp là rủi ro. Lặp lại dữ liệu lúc đầu gần như vô hại: trong một nghiên cứu, học cùng một văn bản đến khoảng bốn lượt vẫn gần tốt bằng văn bản mới, còn các lượt sau đó thì có ích ít dần (Muennighoff và cộng sự, 2023).

Ngay cả trong phạm vi đã khớp, các hằng số vẫn không chắc chắn. Một bản tái lập đã khớp lại quy luật tham số của Chinchilla trên các điểm dữ liệu đọc từ chính các đồ thị trong bài báo, và phát hiện rằng bản khớp đã công bố ngụ ý một tỷ lệ token trên tham số cứ tăng mãi theo lượng tính toán, trái với tỷ lệ 20:1 mà hai phương pháp còn lại của Chinchilla cho ra; quy luật khớp lại thì đồng ý với 20:1, nhưng với một dải tin cậy rộng (Hình 4).

<figure class="nb-fig">
<img src="/assets/img/notebook/pretraining-scaling-tokens-per-parameter.svg" alt="Đồ thị log-log của tỷ lệ tối ưu về tính toán giữa số token huấn luyện và số tham số, từ 5 đến 200, theo lượng tính toán huấn luyện từ 10^18 đến 10^28 FLOP. Một đường ngang màu xám đánh dấu quy tắc kinh nghiệm D/N = 20, và một chấm đen trên đường đó đánh dấu mô hình Chinchilla ở khoảng 6 nhân 10^23 FLOP. Đường màu xanh lá từ bản khớp tham số đã công bố của Hoffmann và cộng sự tăng từ khoảng 22 lên khoảng 180. Đường màu xanh dương từ bản khớp lại của nghiên cứu tái lập giảm chậm từ khoảng 26 xuống 14, nằm trong một dải tin cậy 80% được tô nền, rộng dần từ khoảng 20 đến 30 ở bên trái thành khoảng 5 đến 40 ở bên phải." width="560" loading="lazy">
<figcaption>Hình 4. Số token huấn luyện tối ưu về tính toán trên mỗi tham số, suy ra từ hai bản khớp của cùng một quy luật loss L(N, D), theo ngân sách huấn luyện. Bản khớp đã công bố (xanh lá) trôi xa khỏi quy tắc 20:1 mà chính Chinchilla đã dùng để huấn luyện (chấm đen); một bản khớp lại trên cùng dữ liệu (xanh dương, kèm dải tin cậy 80%) nằm gần 20, nhưng không xác định được chính xác tỷ lệ ở các ngân sách lớn, nơi nó có thể nằm bất kỳ đâu trong khoảng từ 5 đến 40.
<span class="nb-credit">Nguồn: Besiroglu và cộng sự (2024), <a href="https://arxiv.org/abs/2404.10102">Chinchilla Scaling: A replication attempt</a>, Hình 5. CC BY 4.0.</span></figcaption>
</figure>

"Token" trong $$D$$ phụ thuộc vào [[Tokenization|tokenizer]], nên số token của các mô hình khác nhau không so sánh trực tiếp được với nhau.

Cuối cùng, scaling law dự đoán *loss*, không phải khả năng. [[In-Context Learning|In-context learning]] và các kỹ năng khác xuất hiện khi loss pretraining giảm xuống, nhưng thời điểm một kỹ năng cụ thể nào đó xuất hiện thì khó dự đoán hơn nhiều so với chính loss. Scaling law cũng bỏ qua lượng tính toán dùng lúc inference: để mô hình suy nghĩ lâu hơn chính là trục scaling thứ hai (xem [[Reasoning and Chain-of-Thought#Test-time compute as a scaling axis|test-time compute]]).

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn có $$1.2 \times 10^{20}$$ FLOP và theo quy tắc khoảng 20 token mỗi tham số. Mô hình nên lớn bao nhiêu, và huấn luyện trên bao nhiêu token?</summary>

Với $$D = 20N$$, ta có $$C = 6 \cdot N \cdot 20N = 120 N^2$$, nên $$N^2 = 1.2 \times 10^{20} / 120 = 10^{18}$$. Suy ra $$N = 10^9$$ (mô hình 1B) và $$D = 2 \times 10^{10}$$ (20B token).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Số 6 trong $$C \approx 6ND$$ từ đâu mà ra?</summary>

Với mỗi token, mỗi tham số tham gia một phép nhân và một phép cộng trong cả ba phép nhân ma trận: lượt forward, phép tính ngược cho gradient theo đầu vào, và phép tính ngược cho gradient theo trọng số. Tổng cộng $$2 + 2 + 2 = 6$$ FLOP cho mỗi tham số trên mỗi token; điểm attention và bước cập nhật của optimizer chỉ thêm một phần nhỏ.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Ngân sách tính toán của bạn tăng 100×. Theo cách chia của Chinchilla, kích thước mô hình và số token nên thay đổi thế nào?</summary>

Cả hai số mũ đều khoảng 0.5, nên mỗi đại lượng tăng $$\sqrt{100} = 10$$ lần: mô hình lớn gấp 10 trên lượng token gấp 10, giữ khoảng 20 token mỗi tham số. Quy tắc cũ của Kaplan thì sẽ tăng mô hình khoảng 29× còn dữ liệu chỉ 3.5×.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một nhóm sẽ đưa mô hình phục vụ hàng triệu người dùng, nên họ chọn kích thước tối ưu theo Chinchilla cho ngân sách huấn luyện của mình. Vì sao đó có thể là lựa chọn sai?</summary>

Chinchilla cực tiểu hóa lượng tính toán khi huấn luyện cho một mức loss và bỏ qua chi phí inference. Một mô hình nhỏ hơn được huấn luyện trên nhiều hơn hẳn 20 token mỗi tham số chỉ kém một chút về loss nhưng rẻ hơn nhiều trên mỗi token sinh ra, và khi mô hình phục vụ nhiều token hơn hẳn lượng nó được huấn luyện thì khoản tiết kiệm này chiếm ưu thế (xem [Over-training để inference rẻ hơn](#over-training-for-cheaper-inference)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Kaplan và cộng sự kết luận rằng phần lớn lượng tính toán thêm nên dành cho tham số. Điều gì trong thí nghiệm của họ đã đẩy kết quả khớp về phía đó?</summary>

Chủ yếu là những lựa chọn làm méo kết quả của các lần chạy nhỏ. Lớp đầu ra không được tính vào số tham số và số FLOP, còn mọi mô hình đều dùng chung một giai đoạn warmup dài và một batch lớn. Mỗi điều này khiến mô hình tốt nhất ở ngân sách nhỏ trông nhỏ hơn mức đáng ra phải có, nên đường khớp dốc quá mức. Việc giảm learning rate, nguyên nhân mà nhóm tác giả Chinchilla đưa ra, chỉ giải thích được một phần nhỏ (xem [Vì sao Kaplan ra kết quả khác](#why-kaplan-got-a-different-answer)).

</details>

## Tìm hiểu thêm {#learn-more}

- [Kaplan et al., Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361): các đồ thị quy luật lũy thừa và quy tắc phân bổ tính toán ban đầu.
- [Hoffmann et al., Training Compute-Optimal Large Language Models (Chinchilla)](https://arxiv.org/abs/2203.15556): ba cách ước lượng, các đường cong iso-FLOP và phép so sánh 70B với 280B.
- [Besiroglu et al., Chinchilla Scaling: A replication attempt](https://arxiv.org/abs/2404.10102): các hằng số khớp lại được dùng ở trên, và vì sao các hằng số gốc mâu thuẫn với quy tắc 20:1.
- [Porian et al., Resolving Discrepancies in Compute-Optimal Scaling of Language Models](https://arxiv.org/abs/2406.19146): các thí nghiệm đứng sau bảng đưa số mũ của Kaplan về số mũ của Chinchilla.
- [Li et al., DataComp-LM: In search of the next generation of training sets for language models](https://arxiv.org/abs/2406.11794): với cùng một ngân sách, việc lọc, khử trùng lặp và trộn kho văn bản làm kết quả thay đổi ra sao.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): các bài giảng và bài tập về scaling law.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): chuyển số FLOP thành thời gian chạy thực tế trên các accelerator (bộ tăng tốc) thật.
