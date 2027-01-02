---
title: Pretraining and Scaling Laws
updated: 2027-01-02
order: 3
tags: [llms, scaling]
aliases: [Scaling Laws, Pretraining, Chinchilla]
---

> **Vì sao quan trọng?** Pretraining một mô hình lớn có thể tốn hàng triệu giờ GPU (một GPU chạy trong một giờ là một giờ GPU), quá đắt để thử nhiều kích thước rồi giữ lại kích thước tốt nhất. Scaling law (quy luật mở rộng quy mô) là các công thức tìm ra bằng thí nghiệm, cho biết loss của một [[Language Model|mô hình ngôn ngữ]] giảm thế nào khi mô hình, dữ liệu và lượng tính toán tăng lên. Nhờ chúng, bạn có thể huấn luyện vài mô hình nhỏ, khớp một đường cong qua các loss đó, rồi quyết định *trước* lần chạy lớn rằng mô hình nên lớn cỡ nào và nên được thấy bao nhiêu token.

**Cần biết trước:** [[Language Models]] · [[Tokenization]] · [[Transformer]] · [[Stochastic Gradient Descent]] · [[Overfitting and Generalization]] · [[Lagrange Multipliers]]<br>**Đọc tiếp:** [[Fine-Tuning and LoRA]] · [[In-Context Learning]] · [[FLOPs and Memory of a Transformer]] · [[Data Parallelism]] · [[Mixed Precision]] · [[Long Context]]
{: .nb-path}

## Một ngân sách, hai cách tiêu {#one-budget-two-ways-to-spend-it}

**Pretraining** là giai đoạn đầu tiên và dài nhất khi huấn luyện một mô hình ngôn ngữ: dự đoán token kế tiếp trên một kho văn bản rất lớn (trang web, sách, code, bài báo), thường cỡ hàng nghìn tỷ token. Không ai phải gán nhãn cho văn bản này, vì token kế tiếp chính là đích. Mô hình đọc mỗi văn bản một lần hoặc chỉ vài lần.

**Chuẩn bị kho văn bản.** Văn bản web thô không được dùng nguyên trạng. Người ta tách lấy phần chữ của từng trang, bỏ các trang gần trùng nhau ([[Data Quality]]), lọc trang kém chất lượng bằng quy tắc hoặc bằng một bộ phân loại nhỏ, rồi trộn các nguồn theo tỷ lệ đã chọn. Khâu này làm thay đổi kết quả ngay cả khi lượng huấn luyện giữ nguyên. Trong một thí nghiệm có đối chứng, cùng một mô hình 7B (B là tỷ, tức 7 tỷ tham số) được huấn luyện hai lần trên 138B token với cùng thiết lập. Việc chỉ giữ lại 10% số trang web được một bộ phân loại nhỏ chấm điểm cao nhất đã nâng accuracy trên MMLU, một bộ câu hỏi thi bốn lựa chọn, từ 25.5% (đoán bừa được 25%) lên 38.3% (DCLM, Li và cộng sự, 2024). Mức tăng này còn tùy thiết lập: với learning rate thấp hơn (bước huấn luyện nhỏ hơn), cũng bộ lọc đó chỉ đạt 29.2%. Vì kho văn bản ảnh hưởng nhiều như vậy, mỗi scaling law bên dưới chỉ đúng với kho văn bản mà nó được đo.

Giờ hãy cố định **ngân sách tính toán**, tức tổng số phép tính mà bạn có thể chi. Trong mô hình lớn hơn, mỗi token tốn nhiều phép tính hơn, nên với cùng ngân sách, mô hình lớn hơn đọc được ít token hơn. Nếu mô hình quá lớn, ngân sách cạn khi loss của nó vẫn còn đang giảm nhanh. Nếu mô hình quá nhỏ, nó đã đọc nhiều văn bản đến mức thêm văn bản hầu như không làm loss giảm nữa. Kích thước tốt nhất nằm ở giữa, và scaling law cho bạn biết nó ở đâu. Làm được vậy vì các loss đo được đi theo những đường cong đơn giản. Trên **đồ thị log-log**, nơi mỗi nấc trên cả hai trục nhân giá trị lên 10 lần, chúng là những đường thẳng, và vẫn thẳng khi lượng tính toán tăng gấp một triệu lần trở lên (Hình 1).

## C ≈ 6ND từ đâu ra {#where-c--6nd-comes-from}

Một phép cộng hoặc một phép nhân hai số là một **FLOP** (floating-point operation). Xét một dense Transformer, tức loại dùng mọi tham số cho mỗi token. Huấn luyện một mô hình như vậy, có $$N$$ tham số, trên $$D$$ token tốn tổng cộng khoảng

$$
C \approx 6 N D \ \text{FLOPs}.
$$

Gần như mọi tham số đều nằm trong các ma trận trọng số, và gần như mọi phép tính đều là nhân ma trận. Hãy đếm cho một lớp tuyến tính $$y = x W$$ với $$W \in \mathbb{R}^{m \times n}$$, tức có $$mn$$ tham số, áp dụng cho một token, tức một vector hàng $$x$$ gồm $$m$$ con số. Đầu ra $$y$$ có $$n$$ con số, và $$L$$ là loss huấn luyện:

- **Forward pass:** mỗi đầu ra trong $$n$$ đầu ra là tổng của $$m$$ tích, nên có $$mn$$ phép nhân và khoảng $$mn$$ phép cộng: $$2mn$$ FLOP, tức **2 FLOP cho mỗi tham số**.
- **Backward pass, gradient theo đầu vào:** $$\partial L / \partial x = (\partial L / \partial y)\, W^\top$$, thêm một phép nhân ma trận cùng kích thước: 2 FLOP cho mỗi tham số. Đây là thứ giúp gradient chảy về các lớp phía trước ([[Backpropagation]]).
- **Backward pass, gradient theo trọng số:** $$\partial L / \partial W = x^\top (\partial L / \partial y)$$, mỗi thành phần của $$x$$ nhân với mỗi thành phần của $$\partial L / \partial y$$. Mỗi trọng số cần một phép nhân, và một phép cộng để cộng kết quả vào gradient của các token khác: thêm 2 FLOP cho mỗi tham số.

Tổng cộng là $$2 + 2 + 2 = 6$$ FLOP cho mỗi tham số trên mỗi token. Nhân với $$N$$ tham số và $$D$$ token, ta được $$6ND$$. Có hai thứ bị bỏ qua. Thứ nhất, các điểm [[Attention]] $$QK^\top$$ (query nhân với key) và tích của chúng với các value $$V$$ không dùng tham số nào, nên cách đếm này bỏ sót chúng; chúng chỉ chiếm phần nhỏ, trừ khi ngữ cảnh rất dài. Thứ hai, bước cập nhật của optimizer tốn vài FLOP cho mỗi tham số, nhưng chỉ một lần mỗi *bước* huấn luyện. Một bước xử lý rất nhiều nghìn token, nên phần này không đáng kể. Với một mô hình [[Mixture of Experts]], loại chỉ cho mỗi token đi qua một phần tham số, $$N$$ là số tham số hoạt động cho mỗi token, không phải tổng số tham số. Xem cách đếm đầy đủ trong [[FLOPs and Memory of a Transformer]].

## Các quy luật lũy thừa của Kaplan {#kaplans-power-laws}

**Kaplan và cộng sự (2020).** Một nhóm ở OpenAI huấn luyện rất nhiều mô hình và đo loss $$L$$ của chúng trên văn bản giữ riêng. Khi có đủ dữ liệu, loss phụ thuộc vào số tham số theo $$L(N) \propto N^{-0.076}$$ ($$\propto$$ nghĩa là "tỷ lệ với"). Khi mô hình đủ lớn, loss phụ thuộc vào dữ liệu theo $$L(D) \propto D^{-0.095}$$. Còn loss thấp nhất đạt được với lượng tính toán $$C$$ thì theo $$L(C) \propto C^{-0.050}$$. Một quan hệ có dạng này, tức một đại lượng bằng một hằng số nhân với lũy thừa của đại lượng kia, gọi là **quy luật lũy thừa** (power law). Lấy logarit ta được $$\log L = \text{const} - 0.076 \log N$$, vì vậy nó là một đường thẳng trên đồ thị log-log. Số mũ cho biết loss giảm nhanh đến đâu: với số tham số gấp 10 lần, loss được nhân với $$10^{-0.076} = 0.84$$. Từ các quy luật này, họ tính ra kích thước mô hình tốt nhất $$N_{\text{opt}}$$ và số token tốt nhất $$D_{\text{opt}}$$ cho mỗi ngân sách tính toán:

$$
N_{\text{opt}} \propto C^{0.73}, \qquad D_{\text{opt}} \propto C^{0.27}.
$$

Vậy phần lớn ngân sách tăng thêm nên dành cho một mô hình lớn hơn. Hai số mũ cộng lại bằng 1, vì $$6 N D$$ phải bằng $$C$$. GPT-3 của OpenAI (2020) khớp với lời khuyên này: nó có 175B tham số và được huấn luyện trên 300B token, chỉ $$300 / 175 \approx 1.7$$ token cho mỗi tham số.

<figure class="nb-fig">
<img src="/assets/img/notebook/pretraining-scaling-kaplan-power-laws.png" alt="Ba ô hình log-log của loss trên tập test. Trái: loss theo lượng tính toán tính bằng PF-day từ 1e-9 đến 10, với nhiều đường học mờ màu xanh dương có mép dưới, vẽ bằng đường đen, bám theo một đường nét đứt màu cam L = (C_min / 2.3e8)^-0.050. Giữa: loss theo kích thước tập dữ liệu tính bằng token từ khoảng 2e7 đến 2e9, các điểm nằm trên một đường thẳng L = (D / 5.4e13)^-0.095. Phải: loss theo số tham số không tính embedding từ khoảng 1e4 đến 1e9, các điểm nằm trên một đường thẳng L = (N / 8.8e13)^-0.076." width="680" loading="lazy">
<figcaption>Hình 1. Ba quy luật lũy thừa của Kaplan: loss trên tập test của mô hình ngôn ngữ theo lượng tính toán, kích thước tập dữ liệu và số tham số, mỗi đồ thị dùng trục log-log, nơi một quy luật lũy thừa là một đường thẳng. Ở bên trái, mỗi đường mờ là một lần huấn luyện; đường đen chạy dọc mép dưới của chúng là loss tốt nhất đạt được ở mỗi mức ngân sách tính toán, còn đường nét đứt màu cam là quy luật lũy thừa khớp với nó. Lượng tính toán tính bằng PF-day: một PF-day là 10¹⁵ phép tính mỗi giây trong suốt một ngày, khoảng 8.6 × 10¹⁹ FLOP. Ở ô giữa và ô phải, hai nguồn lực còn lại được đặt đủ lớn để không giới hạn loss.
<span class="nb-credit">Nguồn: Kaplan và cộng sự (2020), <a href="https://arxiv.org/abs/2001.08361">Scaling Laws for Neural Language Models</a>, Hình 1.</span></figcaption>
</figure>

## Mặt loss của Chinchilla {#chinchillas-loss-surface}

**Chinchilla (Hoffmann và cộng sự, 2022).** DeepMind đặt lại đúng câu hỏi đó và trả lời bằng ba phương pháp. Phần này mô tả hai trong số đó. (Chinchilla là tên của mô hình mà sau đó họ huấn luyện.) Phương pháp trực tiếp nhất là **iso-FLOP** ("cùng số FLOP"), so sánh những mô hình có cùng chi phí huấn luyện:

1. Cố định một ngân sách $$C$$.
2. Huấn luyện vài mô hình có kích thước $$N$$ khác nhau, mỗi mô hình trên số token mà ngân sách cho phép, $$D = C / 6N$$.
3. Vẽ loss cuối cùng theo $$N$$. Đường cong có hình chữ U: mô hình quá nhỏ thì underfitting, mô hình quá lớn thì được thấy quá ít token. Điểm thấp nhất của nó là $$N$$ tốt nhất cho ngân sách đó.
4. Lặp lại với nhiều mức ngân sách và khớp một đường thẳng qua các điểm cực tiểu trên đồ thị log-log (Hình 2).

Một phương pháp khác, phương pháp thứ ba trong bài báo, khớp một công thức duy nhất cho loss của mọi lần chạy:

$$
L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}} .
$$

$$E$$, $$A$$, $$B$$, $$\alpha$$ và $$\beta$$ là năm số dương, được chọn sao cho công thức sát nhất có thể với các loss đo được. Mỗi số hạng đều có ý nghĩa:

- $$E$$ là phần loss mà không mô hình nào tránh được, vì văn bản không đoán trước được hoàn toàn (entropy của nó, xem [[Language Models]]).
- $$A / N^\alpha$$ là phần loss thêm vào vì mô hình chỉ có $$N$$ tham số. Nó nhỏ dần khi $$N$$ tăng.
- $$B / D^\beta$$ là phần loss thêm vào vì mô hình chỉ được thấy $$D$$ token. Nó nhỏ dần khi $$D$$ tăng.

<figure class="nb-fig">
<img src="/assets/img/notebook/pretraining-scaling-chinchilla-isoflop.svg" alt="Ba ô hình. Trái: loss huấn luyện theo số tham số từ khoảng 50M đến 30B trên trục log, mỗi mức trong chín ngân sách tính toán từ 6e18 đến 3e21 FLOP là một đường cong hình chữ U gồm các điểm; ngân sách cao hơn cho đường cong thấp hơn, với điểm cực tiểu dịch sang các mô hình lớn hơn. Giữa: số tham số tối ưu ở mỗi mức ngân sách, các chấm đen nằm trên một đường thẳng màu cam trên trục log-log, được ngoại suy tới 63B tham số ở khoảng 5.8e23 FLOP. Phải: số token tối ưu, cũng nằm trên một đường thẳng, được ngoại suy tới 1.4T token ở cùng ngân sách." width="680" loading="lazy">
<figcaption>Hình 2. Phương pháp iso-FLOP trên chính các lần chạy của Chinchilla. Trái: ở mỗi mức ngân sách cố định (mỗi màu một ngân sách, từ 6 × 10¹⁸ đến 3 × 10²¹ FLOP), loss cuối cùng theo kích thước mô hình có một đáy rõ rệt. Giữa và phải: vị trí các đáy nằm trên những đường thẳng trong không gian log-log, cả với số tham số tối ưu lẫn số token tối ưu. Gopher là mô hình trước đó của DeepMind, có 280B tham số. Kéo dài tới ngân sách tính toán của Gopher, các đường này cho ra 63B tham số và 1.4T token (T là nghìn tỷ), dẫn tới mô hình Chinchilla 70B.
<span class="nb-credit">Nguồn: Hoffmann và cộng sự (2022), <a href="https://arxiv.org/abs/2203.15556">Training Compute-Optimal Large Language Models</a>, Hình 3.</span></figcaption>
</figure>

Các con số trong bài này và trong widget bên dưới dùng hàm loss đã khớp của Chinchilla theo bản khớp lại của Besiroglu và cộng sự (2024): $$E = 1.82$$, $$A = 482.0$$, $$B = 2085.4$$, $$\alpha = 0.348$$, $$\beta = 0.366$$. Với các giá trị này, kích thước mô hình tốt nhất tăng theo $$C^{0.51}$$, trong đó $$0.51 = \beta/(\alpha+\beta)$$; phần sau sẽ suy ra điều này. Phần còn lại của ngân sách, $$C^{0.49}$$, dành cho token, nên mô hình và dữ liệu nên tăng với tốc độ gần như nhau.

Vì sao không dùng các hằng số in trong bài báo Chinchilla? Kết luận chính của bài báo là khoảng 20 token huấn luyện cho mỗi tham số, nhưng ở các ngân sách lớn, các hằng số in trong đó lại cho ra con số lớn hơn nhiều (đường xanh lá trong Hình 3). Lý do là chương trình khớp các hằng số này đã dừng trước khi tìm được bản khớp tốt nhất, như các tác giả xác nhận về sau.

## Suy ra kích thước mô hình tối ưu về tính toán {#deriving-the-compute-optimal-model-size}

Với một ngân sách cố định, cặp $$N$$ và $$D$$ nào cho loss thấp nhất?

Trước hết hãy thử vài kích thước. Với $$C = 10^{21}$$ FLOP, mỗi lựa chọn $$N$$ ấn định luôn $$D = C / 6N$$. Với $$N = 2.8 \times 10^9$$, ta có $$D = 10^{21} / (6 \cdot 2.8 \times 10^9) = 6.0 \times 10^{10}$$, tức 60B token. Công thức khi đó cho hai phần loss thêm vào, mà ta gọi là các khoản phạt: $$482.0 / (2.8 \times 10^9)^{0.348} = 0.249$$ và $$2085.4 / (6.0 \times 10^{10})^{0.366} = 0.237$$. Loss bằng $$E$$ cộng cả hai, $$1.82 + 0.249 + 0.237 = 2.306$$ nat mỗi token. Làm tương tự với ba kích thước:

| $$N$$ | $$D$$ | khoản phạt mô hình $$A / N^\alpha$$ | khoản phạt dữ liệu $$B / D^\beta$$ | loss |
|---|---|---|---|---|
| 0.7B | 238B | 0.403 | 0.143 | 2.366 |
| 2.8B | 60B | 0.249 | 0.237 | 2.306 |
| 11B | 15B | 0.154 | 0.392 | 2.366 |

Mô hình lớn hơn làm khoản phạt thứ nhất giảm và khoản phạt thứ hai tăng. Loss thấp nhất ở hàng giữa, nơi hai khoản phạt gần bằng nhau. Để tìm đúng điểm đó, với ngân sách bất kỳ, ta giải

$$
\min_{N, D}\ E + A N^{-\alpha} + B D^{-\beta} \quad \text{subject to} \quad 6 N D = C .
$$

Dùng một [[Lagrange Multipliers|nhân tử Lagrange]] $$\lambda$$: tại điểm tối ưu, gradient của loss bằng $$\lambda$$ lần gradient của ràng buộc $$6ND$$. Đạo hàm của $$6ND$$ là $$6D$$ theo $$N$$ và $$6N$$ theo $$D$$:

$$
\frac{\partial L}{\partial N} = -\alpha A N^{-\alpha - 1} = \lambda \cdot 6 D, \qquad \frac{\partial L}{\partial D} = -\beta B D^{-\beta - 1} = \lambda \cdot 6 N .
$$

Nhân phương trình thứ nhất với $$N$$ và phương trình thứ hai với $$D$$. Cả hai vế phải đều trở thành $$6 \lambda N D$$, nên hai vế trái bằng nhau. Bỏ dấu trừ ở cả hai vế:

$$
\alpha \cdot \frac{A}{N^{\alpha}} = \beta \cdot \frac{B}{D^{\beta}} .
$$

Nói bằng lời: **ở cách chia tốt nhất, hai khoản phạt, mỗi khoản nhân với số mũ của nó, bằng nhau.** Nếu vế trái lớn hơn, một mô hình lớn hơn một chút, học trên ít token hơn một chút, sẽ có loss thấp hơn. Nếu vế phải lớn hơn thì ngược lại: một mô hình nhỏ hơn một chút với nhiều token hơn sẽ có loss thấp hơn. (Thay $$D = C / 6N$$ vào rồi cho $$dL/dN = 0$$ cũng cho ra đúng điều kiện này.)

Giải điều kiện này cùng với ràng buộc ngân sách, ta được hai định luật lũy thừa, trong đó $$G$$ là một hằng số tính từ các số đã khớp:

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

Hai số mũ cộng lại bằng 1, đúng như phải thế vì $$N D = C/6$$. Các bản khớp của Chinchilla cho cả hai số mũ xấp xỉ **0.5**. Vậy khi lượng tính toán tăng 100 lần, cả số tham số lẫn số token nên tăng $$100^{0.5} = 10$$ lần, và tỷ lệ giữa chúng giữ nguyên, vào khoảng

$$
D_{\text{opt}} \approx 20\, N_{\text{opt}} \quad \text{(about 20 tokens per parameter)}.
$$

Tỷ lệ này không hoàn toàn cố định: $$D_{\text{opt}} / N_{\text{opt}} = G^{-2} (C/6)^{(\alpha - \beta)/(\alpha + \beta)}$$, và với các giá trị khớp lại $$\alpha = 0.348$$, $$\beta = 0.366$$ (ở trên), số mũ là $$-0.025$$, nên tỷ lệ trôi chậm từ khoảng 22 token mỗi tham số ở $$10^{21}$$ FLOP xuống 18 ở $$10^{24}$$.

## Chọn kích thước mô hình cho 10²¹ FLOP {#sizing-a-model-for-10-flops}

Với $$C = 10^{21}$$ FLOP và quy tắc kinh nghiệm $$D = 20N$$: $$C = 6 \cdot N \cdot 20N = 120 N^2$$, nên

$$
N = \sqrt{10^{21} / 120} = 2.9 \times 10^{9}, \qquad D = 20N = 5.8 \times 10^{10} .
$$

Tức là một mô hình 2.9B trên 58B token. Công thức đã khớp, dùng đúng điều kiện ở trên, cho kết quả gần như vậy: 2.8B tham số và 60B token (22 token mỗi tham số), với loss dự đoán là 2.31 nat mỗi token. Tại điểm tối ưu, hai khoản phạt là 0.249 (mô hình) và 0.237 (dữ liệu), và đúng là $$0.348 \times 0.249 = 0.366 \times 0.237 = 0.087$$.

**Đáy phẳng đến mức nào?** Với cùng ngân sách, một mô hình nhỏ hơn hoặc lớn hơn mức tối ưu 2 lần có loss cuối cùng chỉ cao hơn mức tốt nhất 0.015 nat. Lệch 4 lần thì cao hơn 0.06 (hàng đầu và hàng cuối của bảng: $$2.366 - 2.306 = 0.06$$), và lệch 10 lần thì cao hơn 0.17. Vậy kích thước chỉ cần đúng trong phạm vi khoảng 2 lần.

<figure class="nb-fig">
<div class="nb-widget" data-widget="scaling" data-config='{"log_c":21}'></div>
<figcaption>Thử xem: mỗi ngân sách tính toán C ứng với một đường cong gồm các cách chia (N, D = C / 6N) có thể có. Mô hình quá nhỏ (bên trái) hay quá lớn (bên phải) đều thiệt; điểm cực tiểu được đánh dấu là mô hình tối ưu về tính toán. Hãy để ý đáy phẳng đến mức nào, và điểm tối ưu dịch sang phải khoảng √10 lần mỗi khi lượng tính toán tăng 10×.</figcaption>
</figure>

## Vì sao Kaplan ra kết quả khác {#why-kaplan-got-a-different-answer}

Với ngân sách lớn gấp 100×, quy tắc của Kaplan cho một mô hình lớn gấp $$100^{0.73} \approx 29$$ lần, nhưng chỉ huấn luyện trên lượng token gấp $$100^{0.27} \approx 3.5$$ lần. Quy tắc của Chinchilla làm cả hai lớn gấp 10 lần.

Vì sao lại khác nhau? Nhóm tác giả Chinchilla cho rằng nguyên nhân là lịch learning rate (learning-rate schedule), tức kế hoạch thay đổi độ dài bước trong quá trình huấn luyện. Lịch cosine giảm nó một cách trơn tru xuống gần 0 ở cuối, và loss thường giảm thêm trong giai đoạn cuối này. Kaplan dùng chung một lịch cosine dài cho mọi lần chạy, nên các lần chạy ngắn bị dừng khi learning rate còn cao, và loss của chúng trông tệ hơn thực tế. Các thí nghiệm về sau cho thấy đây chỉ là phần nhỏ nhất của câu trả lời. Porian và cộng sự (2024) trước hết lặp lại thiết lập của Kaplan và cũng thu được một số mũ cao tương tự. Sau đó họ sửa thiết lập từng bước một. (Warmup là giai đoạn ngắn lúc đầu, khi learning rate tăng dần từ gần 0; $$\beta_2$$ là một thiết lập của optimizer [[Momentum and Adam|Adam]].)

| thiết lập | số mũ $$a$$ trong $$N_{\text{opt}} \propto C^{a}$$ |
|---|---|
| như Kaplan và cộng sự | 0.84 |
| thêm: tính cả lớp đầu ra vào $$N$$ và vào số FLOP | 0.71 |
| thêm: rút ngắn giai đoạn warmup của learning rate cho các mô hình nhỏ | 0.60 |
| thêm: khớp lịch cosine với độ dài của từng lần chạy | 0.57 |
| thay cho lịch cosine: tinh chỉnh batch size, learning rate và $$\beta_2$$ của Adam theo từng kích thước mô hình | 0.50 |

(Bản khớp thô của Kaplan cho 0.88; con số 0.73 đã công bố có kèm một phép hiệu chỉnh cho batch size.)

Những chỗ sửa quan trọng nhất đều liên quan đến các lần chạy nhỏ. Lớp đầu ra chiếm một phần lớn trong một mô hình nhỏ, nên bỏ nó ra khỏi phép đếm khiến mô hình nhỏ trông rẻ hơn thực tế. Dùng chung một giai đoạn warmup dài và một batch size lớn cho mọi lần chạy thì khiến mô hình nhỏ cần nhiều token hơn mức đáng ra phải có. Mô hình nhỏ trông rẻ hơn thực tế, hay mô hình nhỏ cần quá nhiều token, đều làm cho kích thước tốt nhất ở ngân sách nhỏ trở nên quá nhỏ. Ở các ngân sách lớn, kích thước tốt nhất hầu như không đổi. Vì vậy đường khớp của kích thước tốt nhất theo ngân sách dốc quá mức, và số mũ của nó quá cao. Bài học này đúng với mọi nghiên cứu về scaling: hãy tinh chỉnh các lần chạy nhỏ kỹ như các lần chạy lớn, và đếm đủ lượng tính toán của chúng.

## Chinchilla và Gopher {#chinchilla-versus-gopher}

Để kiểm chứng quy tắc 20:1, DeepMind huấn luyện Chinchilla, 70B tham số trên 1.4T token, với cùng lượng tính toán như Gopher 280B tham số của họ (huấn luyện trên 300B token), và Chinchilla tốt hơn trên gần như mọi benchmark (bộ kiểm tra chuẩn) mà họ thử. Gopher chỉ được thấy $$300 / 280 \approx 1.1$$ token cho mỗi tham số, thấp hơn 20 rất nhiều, còn GPT-3 chỉ 1.7. Theo nghĩa đó, các mô hình lớn thời ấy được **huấn luyện chưa đủ** (undertrained): với cùng lượng tính toán, một mô hình nhỏ hơn học nhiều token hơn sẽ tốt hơn.

Công thức đã khớp $$L(N, D)$$ cho kết quả phù hợp với điều đó. Với Chinchilla (70B, 1.4T token, $$C = 6ND \approx 5.9 \times 10^{23}$$) nó dự đoán $$L = 1.976$$; với Gopher (280B, 300B token, $$C \approx 5.0 \times 10^{23}$$) nó dự đoán $$L = 2.001$$. Chinchilla còn có ít tham số hơn bốn lần, nên về sau mỗi token nó sinh ra tốn ít phép tính hơn khoảng 4 lần.

## Tính chi phí một lần huấn luyện theo giờ GPU {#costing-a-training-run-in-gpu-hours}

Một mô hình 7B với 20 token mỗi tham số cần $$D = 20 \times 7\text{B} = 140$$B token và

$$
C = 6 \times 7 \times 10^{9} \times 1.4 \times 10^{11} = 5.9 \times 10^{21} \ \text{FLOPs}.
$$

Một A100, GPU cho trung tâm dữ liệu của NVIDIA ra mắt năm 2020, làm được nhiều nhất khoảng 312 TFLOP/s, tức $$312 \times 10^{12}$$ phép tính mỗi giây, khi các số được lưu ở định dạng 16 bit bf16. Huấn luyện thật còn phải chờ bộ nhớ và chờ các GPU khác. Ta giả định nó đạt 40% mức đỉnh, $$0.4 \times 312 \times 10^{12} \approx 1.25 \times 10^{14}$$ FLOP/s. Khi đó lần chạy mất $$5.9 \times 10^{21} / (1.25 \times 10^{14}) \approx 4.7 \times 10^{7}$$ GPU-giây. Chia cho 3,600 ta được khoảng 13,000 giờ GPU, hay khoảng 13 giờ trên 1,024 GPU.

[[FLOPs and Memory of a Transformer]] tinh chỉnh cách đếm này và bổ sung lượng bộ nhớ một lần chạy cần; [[Data Parallelism]] cho thấy nhiều GPU cùng chia nhau một lần huấn luyện ra sao, còn [[Mixed Precision]] giải thích các định dạng như bf16.

## Over-training để inference rẻ hơn {#over-training-for-cheaper-inference}

Chinchilla cực tiểu hóa lượng tính toán khi *huấn luyện* để đạt một mức loss cho trước. Nhưng khi mô hình được đem ra dùng, mỗi token nó sinh ra cũng tốn phép tính (việc dùng này gọi là **inference**), và mô hình nhỏ hơn thì tốn ít hơn trên mỗi token. Vì vậy có khi đáng để huấn luyện một mô hình nhỏ trên nhiều token hơn hẳn mức 20 token mỗi tham số, vốn tối ưu cho việc huấn luyện. Ở đây ta gọi đó là over-training; nó không liên quan gì đến overfitting. Huấn luyện một mô hình 7B trên 15T token ($$15{,}000 / 7 \approx 2{,}100$$ token mỗi tham số) tốn $$C = 6ND = 6.3 \times 10^{23}$$, xấp xỉ Chinchilla. Mô hình tối ưu về tính toán cho ngân sách đó (khoảng 76B trên 1.4T token) đạt loss dự đoán $$L = 1.974$$. Mô hình 7B đạt 2.032, chỉ kém 0.06 nat, nhưng có ít tham số hơn khoảng 11 lần, nên mỗi token sinh ra rẻ hơn khoảng 11 lần. Nếu mô hình sẽ sinh ra nhiều token hơn hẳn lượng token nó được huấn luyện, khoản tiết kiệm này đáng giá hơn phần chất lượng kém đi chút ít. Đó là lý do, chẳng hạn, Meta huấn luyện Llama 3 8B trên hơn 15T token, vượt xa mức 20 token mỗi tham số.

## Những gì scaling law không cho bạn biết {#what-scaling-laws-do-not-tell-you}

Mỗi quy luật được đo cho một kiến trúc, một hỗn hợp dữ liệu và các thiết lập huấn luyện đã chọn kỹ. Thay đổi bất kỳ yếu tố nào cũng làm dịch chuyển các đường cong. Hết văn bản mới và phải đọc lại cùng một văn bản nhiều lần cũng vậy. Vì thế, dùng một quy luật quá xa các kích thước và ngân sách mà nó được khớp là rủi ro. Lặp lại dữ liệu lúc đầu gần như vô hại: trong một nghiên cứu, học cùng một văn bản đến khoảng bốn lượt vẫn gần tốt bằng văn bản mới, còn các lượt sau đó thì có ích ít dần (Muennighoff và cộng sự, 2023).

Ngay cả trong phạm vi đã khớp, các hằng số vẫn không chắc chắn. Bản khớp do chính Chinchilla công bố ngụ ý một tỷ lệ token trên tham số cứ tăng mãi theo lượng tính toán, trong khi hai phương pháp còn lại của họ cho khoảng 20 ở mọi ngân sách. Bản khớp lại dùng trong bài này cũng cho khoảng 20, nhưng không chính xác lắm: dải tin cậy 80%, tức khoảng giá trị được tính sao cho nó chứa giá trị thật trong 80% số nghiên cứu như vậy, khá rộng (Hình 3).

<figure class="nb-fig">
<img src="/assets/img/notebook/pretraining-scaling-tokens-per-parameter.svg" alt="Đồ thị log-log của tỷ lệ tối ưu về tính toán giữa số token huấn luyện và số tham số, từ 5 đến 200, theo lượng tính toán huấn luyện từ 10^18 đến 10^28 FLOP. Một đường ngang màu xám đánh dấu quy tắc kinh nghiệm D/N = 20, và một chấm đen trên đường đó đánh dấu mô hình Chinchilla ở khoảng 6 nhân 10^23 FLOP. Đường màu xanh lá từ bản khớp tham số đã công bố của Hoffmann và cộng sự tăng từ khoảng 22 lên khoảng 180. Đường màu xanh dương từ bản khớp lại của nghiên cứu tái lập giảm chậm từ khoảng 26 xuống 14, nằm trong một dải tin cậy 80% được tô nền, rộng dần từ khoảng 20 đến 30 ở bên trái thành khoảng 5 đến 40 ở bên phải." width="560" loading="lazy">
<figcaption>Hình 3. Số token huấn luyện tối ưu về tính toán trên mỗi tham số, suy ra từ hai bản khớp của cùng một quy luật loss L(N, D), theo ngân sách huấn luyện. Xanh lá: bản khớp đã công bố. Xanh dương: bản khớp lại, trên các điểm dữ liệu đọc từ đồ thị trong bài báo, kèm dải tin cậy 80%; ở các ngân sách lớn, tỷ lệ có thể nằm bất kỳ đâu trong khoảng từ 5 đến 40. Chấm đen: chính Chinchilla, huấn luyện ở tỷ lệ 20:1.
<span class="nb-credit">Nguồn: Besiroglu và cộng sự (2024), <a href="https://arxiv.org/abs/2404.10102">Chinchilla Scaling: A replication attempt</a>, Hình 5. CC BY 4.0.</span></figcaption>
</figure>

"Token" trong $$D$$ phụ thuộc vào [[Tokenization|tokenizer]], nên số token của các mô hình khác nhau không so sánh trực tiếp được với nhau.

Cuối cùng, scaling law dự đoán *loss*, không phải những việc mô hình làm được. Các kỹ năng như học một tác vụ từ ví dụ trong prompt ([[In-Context Learning]]) xuất hiện khi loss giảm xuống, nhưng một kỹ năng cụ thể xuất hiện ở mức loss nào thì khó dự đoán hơn nhiều. Các quy luật này cũng chỉ tính phần tính toán lúc huấn luyện. Một mô hình đã huấn luyện xong có thể trả lời tốt hơn nếu dùng nhiều phép tính hơn cho mỗi câu trả lời, chẳng hạn viết ra phần suy luận trước (xem [[Reasoning and Chain-of-Thought#Test-time compute as a scaling axis|test-time compute]]).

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
<summary markdown="span">Một nhóm sẽ đưa mô hình phục vụ hàng triệu người dùng, nên họ chọn kích thước tối ưu theo Chinchilla cho ngân sách huấn luyện của mình. Vì sao đó có thể là lựa chọn sai?</summary>

Chinchilla cực tiểu hóa lượng tính toán khi huấn luyện cho một mức loss và bỏ qua chi phí inference. Một mô hình nhỏ hơn được huấn luyện trên nhiều hơn hẳn 20 token mỗi tham số chỉ kém một chút về loss nhưng rẻ hơn nhiều trên mỗi token sinh ra, và khi mô hình phục vụ nhiều token hơn hẳn lượng nó được huấn luyện thì khoản tiết kiệm này chiếm ưu thế (xem [Over-training để inference rẻ hơn](#over-training-for-cheaper-inference)).

</details>

## Tìm hiểu thêm {#learn-more}

- [Kaplan et al., Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361): các đồ thị quy luật lũy thừa và quy tắc phân bổ tính toán ban đầu.
- [Hoffmann et al., Training Compute-Optimal Large Language Models (Chinchilla)](https://arxiv.org/abs/2203.15556): ba cách ước lượng, các đường cong iso-FLOP và phép so sánh 70B với 280B.
- [Besiroglu et al., Chinchilla Scaling: A replication attempt](https://arxiv.org/abs/2404.10102): các hằng số khớp lại được dùng ở trên, và vì sao các hằng số gốc mâu thuẫn với quy tắc 20:1.
- [Porian et al., Resolving Discrepancies in Compute-Optimal Scaling of Language Models](https://arxiv.org/abs/2406.19146): các thí nghiệm đứng sau bảng đưa số mũ của Kaplan về số mũ của Chinchilla.
- [Li et al., DataComp-LM: In search of the next generation of training sets for language models](https://arxiv.org/abs/2406.11794): với cùng một ngân sách, việc lọc, khử trùng lặp và trộn kho văn bản làm kết quả thay đổi ra sao.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): các bài giảng và bài tập về scaling law.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): chuyển số FLOP thành thời gian chạy thực tế trên các accelerator (bộ tăng tốc) thật.
