---
title: What Is Machine Learning
subtitle: "Học máy là gì?"
updated: 2027-01-01
order: 1
tags: [foundations]
aliases: [Supervised Learning]
---

> **Vì sao quan trọng?** Có những hàm quá phức tạp để viết bằng tay: "email này có phải spam không?", "căn nhà này đáng giá bao nhiêu?", "từ tiếp theo là gì?". Học máy viết những hàm đó thay ta, bằng cách khớp một hàm linh hoạt với các ví dụ. Mọi bài sau trong phần này đều là một lựa chọn về *mô hình*, *loss* hay *optimizer* bên trong vòng lặp được mô tả ở đây.

**Cần biết trước:** [[Vectors]] · [[Random Variables and Distributions]] · [[Expectation and Variance]] · [[Partial Derivatives and Gradients]]<br>**Đọc tiếp:** [[Loss Functions]] · [[Overfitting and Generalization]] · [[Linear Regression]] · [[Gradient Descent]]
{: .nb-path}

## Dữ liệu, mô hình và quy tắc học {#data-a-model-and-a-learning-rule}

Hãy hình dung một sinh viên ôn thi với một chồng đề cũ đã có lời giải. Bạn ấy không học thuộc đáp án, mà điều chỉnh cách suy nghĩ của mình cho đến khi tự giải ra đúng các đáp án đó, rồi hy vọng cách nghĩ ấy cũng đúng với những bài *mới*. Học máy cũng vậy, gồm ba thành phần:

1. **Dữ liệu**: các ví dụ, thường là cặp (đầu vào, đáp án).
2. **Mô hình**: một họ hàm có những "núm vặn" điều chỉnh được (các tham số).
3. **Quy tắc học**: cách vặn các núm để câu trả lời của mô hình khớp với dữ liệu, và mức độ khớp được đo bằng một **loss**.

Mục tiêu thật sự nằm ở vế cuối của phép so sánh: làm tốt trên những bài *chưa từng gặp*. Khả năng đó gọi là **tổng quát hóa (generalization)**.

## Học là cực tiểu hóa rủi ro {#learning-as-risk-minimization}

**Supervised learning** (học có giám sát). Ta có một tập huấn luyện gồm $$n$$ cặp có nhãn

$$
\mathcal{D} = \{(x_1, y_1), \dots, (x_n, y_n)\}, \qquad x_i \in \mathbb{R}^d,
$$

được lấy từ một phân phối chưa biết $$p(x, y)$$. Mỗi $$x_i$$ là một [[Vectors|vector]] đặc trưng (feature); $$y_i$$ là một số (bài toán **hồi quy**, regression) hoặc một lớp (bài toán **phân loại**, classification). Mô hình $$h_\theta$$ với tham số $$\theta$$ đưa ra dự đoán $$\hat{y} = h_\theta(x)$$, và một [[Loss Functions|hàm mất mát]] $$\ell(\hat{y}, y) \ge 0$$ cho biết dự đoán đó tệ đến mức nào.

Điều ta *muốn* cực tiểu hóa là **rủi ro (risk)**, tức loss kỳ vọng trên dữ liệu mới:

$$
R(\theta) = \mathbb{E}_{(x, y) \sim p}\big[\ell(h_\theta(x), y)\big].
$$

Ta không tính được đại lượng này (vì không biết $$p$$), nên ta cực tiểu hóa trung bình của nó trên mẫu, gọi là **rủi ro thực nghiệm (empirical risk)**:

$$
\hat{R}(\theta) = \frac{1}{n} \sum_{i=1}^{n} \ell\big(h_\theta(x_i), y_i\big).
$$

Cách làm này gọi là **empirical risk minimization** (ERM, cực tiểu hóa rủi ro thực nghiệm). Huấn luyện chính là giải bài toán $$\min_\theta \hat{R}(\theta)$$, thường bằng [[Gradient Descent]]; khoảng cách giữa $$\hat{R}$$ và $$R$$ là chủ đề của bài [[Overfitting and Generalization]].

ERM còn giả định rằng dữ liệu huấn luyện và dữ liệu kiểm tra đến từ cùng một $$p(x, y)$$: nếu thế giới thay đổi (người dùng mới, camera mới) thì các đảm bảo cũng mất theo. Trong một benchmark, mô hình nhận diện động vật từ ảnh bẫy camera đạt macro F1 (một điểm số từ 0 đến 100, tính mọi lớp như nhau, xem [[Evaluation Metrics]]) 47.0 ở những camera đã dùng để huấn luyện, nhưng chỉ còn 31.0 ở camera mới (Koh et al., 2021). Cách xử lý nằm trong bài [[Distribution Shift]].

<figure class="nb-fig">
<svg viewBox="0 0 600 225" width="600" role="img" aria-label="Pipeline supervised learning: dữ liệu, mô hình, loss, vòng cập nhật, rồi suy luận">
<rect class="fm" x="20" y="40" width="120" height="56" rx="8"/>
<text class="tb tc" x="80" y="63">Dữ liệu</text>
<text class="ts tc" x="80" y="83">(xᵢ, yᵢ)</text>
<rect class="fm" x="160" y="40" width="120" height="56" rx="8"/>
<text class="tb tc" x="220" y="63">Mô hình h_θ</text>
<text class="ts tc" x="220" y="83">ŷ = h_θ(x)</text>
<rect class="fm" x="300" y="40" width="120" height="56" rx="8"/>
<text class="tb tc" x="360" y="63">Loss</text>
<text class="ts tc" x="360" y="83">L(ŷ, y)</text>
<rect class="fm" x="440" y="40" width="120" height="56" rx="8"/>
<text class="tb tc" x="500" y="63">Cập nhật θ</text>
<text class="ts tc" x="500" y="83">θ ← θ − η∇L</text>
<line class="ax" x1="140" y1="68" x2="160" y2="68"/>
<path class="ax" d="M152,72 L160,68 L152,64"/>
<line class="ax" x1="280" y1="68" x2="300" y2="68"/>
<path class="ax" d="M292,72 L300,68 L292,64"/>
<line class="ax" x1="420" y1="68" x2="440" y2="68"/>
<path class="ax" d="M432,72 L440,68 L432,64"/>
<path class="c1 dash" d="M500,96 L500,130 L220,130 L220,104"/>
<polygon class="f1" points="220,97 216,106 224,106"/>
<text class="ts tc" x="360" y="146">lặp đến khi loss thôi giảm (huấn luyện)</text>
<rect class="fm" x="160" y="170" width="120" height="40" rx="8"/>
<text class="tb tc" x="220" y="195">h_θ đã học</text>
<line class="c2" x1="70" y1="190" x2="152" y2="190"/>
<polygon class="f2" points="160,190 152,194 152,186"/>
<text class="t" x="20" y="194">x mới</text>
<line class="c2" x1="280" y1="190" x2="362" y2="190"/>
<polygon class="f2" points="370,190 362,194 362,186"/>
<text class="t" x="378" y="194">dự đoán ŷ</text>
<text class="ts tc" x="560" y="194">(suy luận)</text>
<text class="ts tc" x="300" y="22">Supervised learning: khớp θ trên cặp có nhãn, rồi dự đoán đầu vào mới</text>
</svg>
<figcaption>Hình 1. Vòng lặp của supervised learning. Khi huấn luyện, ta lặp lại mô hình → loss → cập nhật trên các cặp có nhãn (vòng nét đứt màu xanh); sau đó mô hình được giữ cố định và biến một đầu vào mới thành một dự đoán (màu cam).</figcaption>
</figure>

Khuôn mẫu này áp dụng cho nhiều thứ hơn hẳn các bảng số: một [[Language Models|mô hình ngôn ngữ]] chính là supervised learning trên văn bản, với $$x$$ = phần ngữ cảnh đã có và $$y$$ = token tiếp theo.

## Vì sao trung bình mẫu là một đại diện tốt {#why-the-average-is-a-good-stand-in}

Hãy cố định một tham số $$\theta$$ *trước khi* nhìn vào dữ liệu. Khi đó $$n$$ giá trị loss $$\ell(h_\theta(x_i), y_i)$$ là các mẫu độc lập của cùng một biến ngẫu nhiên có trung bình $$R(\theta)$$. Vì vậy trung bình của chúng thỏa mãn ([[Expectation and Variance]])

$$
\mathbb{E}\big[\hat{R}(\theta)\big] = R(\theta), \qquad \operatorname{Var}\big[\hat{R}(\theta)\big] = \frac{\operatorname{Var}[\ell]}{n}.
$$

Rủi ro thực nghiệm là một ước lượng không chệch của rủi ro, và sai số của nó giảm theo $$1/\sqrt{n}$$: với $$n = 10{,}000$$ ví dụ, độ lệch chuẩn của nó chỉ bằng 1% độ phân tán của chính loss. Đây là luật số lớn, và đó chính là lý do ta có thể tin vào ERM.

Nhưng có một điểm cần lưu ý. Quá trình huấn luyện không dùng một $$\theta$$ cố định: nó *tìm kiếm* tham số cho $$\hat{R}$$ nhỏ nhất trên chính các ví dụ này, nên nó cũng tận dụng luôn cả nhiễu của chúng. Do đó sai số huấn luyện của mô hình đã học thường lạc quan quá mức.

Một thí nghiệm tưởng tượng cho thấy hiệu ứng này mạnh cỡ nào. Cho 1,024 người đoán kết quả mười lần tung đồng xu. Ai cũng đoán bừa, nên mỗi người đúng khoảng một nửa số lần, và đoán đúng cả mười lần với xác suất $$1/2^{10} = 1/1024$$. Thế nhưng xác suất để *ít nhất một* người đúng 10 trên 10 lại là $$1 - (1 - 1/1024)^{1024} \approx 63\%$$. Chọn người thắng cuộc thì thành tích trông hoàn hảo, nhưng ở lần tung tiếp theo họ lại chỉ đúng 50%. Không điểm số riêng lẻ nào bị chệch; chính việc chọn điểm cao nhất mới gây chệch. Huấn luyện cũng làm y như vậy, với hàng triệu hàm ứng viên thay vì 1,024 người, và một nhà nghiên cứu thử nhiều mô hình rồi báo cáo mô hình tốt nhất cũng thế.

Mức lạc quan lớn đến đâu thì tùy vào độ linh hoạt của mô hình. Đó là chủ đề của bài [[Overfitting and Generalization]].

Hình 2 minh họa cả hai nửa của lập luận này trên dữ liệu thật. Ta coi 342 con chim cánh cụt Palmer là toàn bộ quần thể $$p(x, y)$$, lấy các mẫu huấn luyện từ đó (có hoàn lại), rồi khớp một đường thẳng dự đoán cân nặng từ chiều dài vây.

<figure class="nb-fig">
<img src="/assets/img/notebook/what-is-machine-learning-erm.png" alt="Ba hình con. a: rủi ro thực nghiệm của một đường thẳng cố định trên các mẫu cỡ từ 5 đến 1000; trung bình của nó luôn nằm đúng ở rủi ro thật 0.155 kg bình phương với mọi cỡ mẫu, còn dải giữa phân vị 10 và 90 thì hẹp dần. b: với các đường thẳng khớp bằng bình phương tối thiểu trên từng mẫu, sai số huấn luyện trung bình tăng dần lên 0.155 từ phía dưới, còn rủi ro thật trung bình giảm dần xuống 0.155 từ phía trên khi mẫu lớn lên. c: hệ số chặn và độ dốc của 300 đường thẳng, mỗi đường khớp trên 10 con chim cánh cụt, nằm rải rác quanh đường tốt nhất, và của 300 đường thẳng khớp trên 100 con mỗi đường, tụ sát quanh nó, vẽ chồng lên các đường đồng mức hình tròn của rủi ro thật." loading="lazy">
<figcaption>Hình 2. Rủi ro thực nghiệm so với rủi ro thật, coi 342 con chim cánh cụt là toàn bộ quần thể. (a) Một đường thẳng cố định: điểm trung bình trên các mẫu ngẫu nhiên bằng đúng rủi ro thật ở mọi n, chỉ có độ phân tán là giảm. (b) Một đường thẳng huấn luyện trên từng mẫu: sai số huấn luyện trông quá đẹp, rủi ro thật tệ hơn của đường tốt nhất, và hai giá trị chỉ gặp nhau khi n tăng. (c) Các đường huấn luyện trên 10 con rơi xa đường tốt nhất (dấu chữ thập), các đường huấn luyện trên 100 con rơi gần nó. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Tính tay một đường giá nhà {#fitting-a-price-line-by-hand}

Dự đoán giá $$y$$ của một căn hộ (đơn vị 100 nghìn €) từ diện tích $$x$$ (đơn vị 100 m²) bằng một đường thẳng $$h_\theta(x) = \theta_0 + \theta_1 x$$ với loss bình phương. Dữ liệu huấn luyện: $$(1, 2), (2, 4), (3, 5)$$.

Thử $$\theta = (0, 2)$$: dự đoán là $$2, 4, 6$$, sai số là $$0, 0, 1$$, nên

$$
\hat{R} = \tfrac{1}{3}(0^2 + 0^2 + 1^2) = 0.333.
$$

Thử $$\theta = (0.5, 1.5)$$: dự đoán là $$2, 3.5, 5$$, sai số là $$0, -0.5, 0$$, nên $$\hat{R} = \tfrac{1}{3}(0.25) = 0.083$$. Tốt hơn.

Đường thẳng tốt nhất (giải chính xác trong bài [[Linear Regression]]) là $$\theta = (0.667, 1.5)$$ với $$\hat{R} = 0.056$$. Việc học chỉ là quá trình tìm kiếm này, được làm tự động, trong hàng triệu chiều. Còn $$\theta$$ có dự đoán tốt căn hộ thứ tư hay không, đó là câu hỏi về tổng quát hóa.

## Ba nguồn sai số {#three-sources-of-error}

Giả sử mô hình ta đưa vào sử dụng có rủi ro 0.12, trong khi hàm tốt nhất có thể có rủi ro 0.05 (nhiễu đặt ra mức sàn này). Phần chênh 0.07 đến từ đâu? Hãy so sánh bốn mô hình:

| Mô hình | Ký hiệu | Rủi ro trong ví dụ này |
|---|---|---|
| hàm tốt nhất trong mọi hàm | rủi ro $$R^\ast$$ | 0.05 |
| mô hình tốt nhất trong họ mô hình của ta | $$\theta_{\mathcal{H}}$$ | 0.08 |
| điểm cực tiểu chính xác của rủi ro thực nghiệm | $$\hat\theta$$ | 0.11 |
| mô hình ta đưa vào sử dụng | $$\tilde\theta$$ | 0.12 |

Mỗi lần xuống một hàng trong bảng là thêm một sai số: $$0.03 + 0.03 + 0.01 = 0.07$$. Ba bước này có tên riêng, và tổng của chúng luôn khớp chính xác:

$$
R(\tilde\theta) - R^\ast = \underbrace{R(\theta_{\mathcal{H}}) - R^\ast}_{\text{approximation}} + \underbrace{R(\hat\theta) - R(\theta_{\mathcal{H}})}_{\text{estimation}} + \underbrace{R(\tilde\theta) - R(\hat\theta)}_{\text{optimization}}.
$$

- **Sai số xấp xỉ (approximation error)**: họ mô hình không biểu diễn được sự thật (một đường thẳng không thể vẽ ra một làn sóng). Cách sửa: dùng mô hình lớn hơn hoặc tốt hơn.
- **Sai số ước lượng (estimation error)**: dữ liệu hữu hạn làm $$\hat{R}$$ khác $$R$$, nên tham số tốt nhất theo ERM không phải là tham số tốt nhất thật sự. Cách sửa: thêm dữ liệu hoặc dùng [[Regularization|chính quy hóa]].
- **Sai số tối ưu hóa (optimization error)**: optimizer dừng lại trước khi tới $$\hat\theta$$ (hoặc, với mô hình không lồi, tìm ra một điểm khác). Cách sửa: tối ưu hóa tốt hơn hoặc chạy thêm bước.

Phần lớn các quyết định trong thực tế là đánh đổi số hạng này lấy số hạng kia: mô hình lớn hơn làm giảm sai số xấp xỉ nhưng tăng sai số ước lượng, và một ngân sách tính toán cố định phải chia giữa kích thước mô hình (xấp xỉ) và số bước huấn luyện (tối ưu hóa).

## Vì sao thuật toán học nào cũng cần giả định {#why-every-learner-needs-assumptions}

Chỉ riêng dữ liệu thì không bao giờ quyết định được câu trả lời cho đầu vào mới. Giả sử bạn đã thấy $$1, 2, 3$$ cho ra $$2, 4, 6$$. Quy tắc "nhân đôi" khớp, nhưng "nhân đôi, riêng 4 thì cho ra 100" cũng khớp. Không có gì trong dữ liệu bác bỏ quy tắc thứ hai; bạn bác bỏ nó vì bạn chờ đợi những quy tắc đơn giản.

Một sự ưu tiên có sẵn như vậy gọi là **inductive bias** (thiên kiến quy nạp), và phương pháp nào cũng có. Đường thẳng giả định rằng các bước bằng nhau của $$x$$ có tác động bằng nhau. [[k-Nearest Neighbors]] giả định rằng các đầu vào gần nhau có câu trả lời giống nhau. [[CNN]] giả định rằng một họa tiết mang cùng ý nghĩa dù nằm ở đâu trong ảnh.

**Định lý no-free-lunch** (Wolpert, 1996, "không có bữa trưa miễn phí") nói chính xác điều này. Nếu mọi cách gán nhãn cho các đầu vào đều có khả năng như nhau, thì nhãn huấn luyện không cho biết gì về những nhãn chưa thấy, và mọi thuật toán học có cùng accuracy trung bình ở đó: với hai lớp là 50%. Học được là nhờ thế giới thật không như vậy: nó có quy luật, và thiên kiến của một phương pháp tốt hợp với các quy luật đó. Vì thế định lý không nói rằng mọi phương pháp đều tốt như nhau trên bài toán thật; Goldblum et al. (2024) lập luận rằng dữ liệu thật phần lớn có cấu trúc đơn giản, và mạng nơ-ron cũng ưu tiên sự đơn giản ấy. Bài học thực hành: hãy hỏi mô hình đang giả định điều gì, và bài toán của bạn có giống như vậy không. Khi dữ liệu ít, giả định gánh phần lớn công việc; khi dữ liệu nhiều, một mô hình linh hoạt có thể tự học được nhiều cấu trúc hơn.

## Khi không chỉ có nhãn {#beyond-labels}

Trong **unsupervised learning** (học không giám sát) không có nhãn: ta tìm cấu trúc chỉ dựa trên $$x$$, chẳng hạn các cụm ([[k-Means Clustering]]) hay các hướng biến thiên ([[Principal Component Analysis]]). Trong **self-supervised learning** (học tự giám sát), nhãn lấy từ chính đầu vào, chẳng hạn token tiếp theo của một đoạn văn bản hay một mảnh ảnh bị che; phần lớn các mô hình lớn được pretrain theo cách này ([[Self-Supervised Learning]]). Trong **reinforcement learning** (học tăng cường), một agent hành động và chỉ nhận về một tín hiệu phần thưởng ([[Markov Decision Processes]]).

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Với loss bình phương, hãy tính rủi ro thực nghiệm của đường thẳng $$h_\theta(x) = 1 + 1.5x$$ trên các cặp huấn luyện $$(0, 1), (1, 2), (2, 5)$$.</summary>

Dự đoán là $$1, 2.5, 4$$; sai số là $$0, 0.5, -1$$; nên $$\hat R = \tfrac13(0 + 0.25 + 1) = 0.417$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Ta không tính được rủi ro $$R(\theta)$$. Vì sao cực tiểu hóa rủi ro thực nghiệm thay cho nó lại là hợp lý?</summary>

Với một $$\theta$$ cố định, các loss huấn luyện là những mẫu độc lập có trung bình $$R(\theta)$$, nên $$\hat R(\theta)$$ là ước lượng không chệch của nó, với phương sai $$\operatorname{Var}[\ell]/n$$. Khi đủ dữ liệu, trung bình mẫu sát với kỳ vọng ở mọi chỗ ta xét, nên điểm cực tiểu của nó cũng nằm gần một mô hình tốt (xem [Vì sao trung bình mẫu là một đại diện tốt](#why-the-average-is-a-good-stand-in)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">"Rủi ro thực nghiệm không chệch, nên sai số huấn luyện của mô hình đã học là ước lượng không chệch cho rủi ro thật của nó." Câu này sai ở đâu?</summary>

Tính không chệch chỉ đúng với một $$\theta$$ được cố định trước khi nhìn dữ liệu. Quá trình huấn luyện tìm $$\theta$$ cho $$\hat R$$ nhỏ nhất trên chính các ví dụ này và tận dụng cả nhiễu của chúng, nên sai số huấn luyện của mô hình đã học lạc quan quá mức (0.124 so với rủi ro thật 0.195 khi $$n = 10$$ trong Hình 2b).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với một $$\theta$$ cố định, cần nhiều dữ liệu hơn bao nhiêu lần để độ lệch chuẩn của $$\hat R(\theta)$$ giảm một nửa?</summary>

Bốn lần. Phương sai bằng $$\operatorname{Var}[\ell]/n$$, nên độ lệch chuẩn tỉ lệ với $$1/\sqrt{n}$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình tuyến tính huấn luyện trên một triệu ví dụ có sai số huấn luyện và sai số validation gần bằng nhau và đều cao, còn loss huấn luyện đã ngừng giảm từ lâu. Thành phần nào trong ba nguồn sai số chiếm ưu thế, và nên thay đổi gì?</summary>

Sai số xấp xỉ. Sai số ước lượng nhỏ (huấn luyện và validation khớp nhau, dữ liệu lại dồi dào) và việc tối ưu hóa đã hội tụ, nên chính họ mô hình không biểu diễn được hàm cần học. Hãy dùng mô hình linh hoạt hơn hoặc đặc trưng tốt hơn (xem [Ba nguồn sai số](#three-sources-of-error)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn thử 200 mô hình trên cùng 50 ví dụ validation rồi báo cáo điểm cao nhất. Không mô hình nào được huấn luyện trên các ví dụ đó. Vì sao điểm này vẫn quá lạc quan?</summary>

Điểm của từng mô hình, xét riêng, là không chệch, nhưng một phần của nó là may mắn, và lấy điểm cao nhất trong 200 điểm sẽ thiên về những mô hình gặp may, giống người thắng cuộc thi đoán đồng xu. Hãy đo lại mô hình đã chọn một lần nữa trên những ví dụ không tham gia vào việc chọn ([[Train, Validation and Test Sets]]).

</details>

## Tìm hiểu thêm {#learn-more}

- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): phần mở đầu của Part I (thiết lập bài toán supervised learning, giả thuyết, ví dụ về giá nhà).
- [Mathematics for Machine Learning](https://mml-book.github.io/), chương 8 "When Models Meet Data": dữ liệu, mô hình, cực tiểu hóa rủi ro thực nghiệm.
- [Deep Learning book](https://www.deeplearningbook.org/), chương 5 "Machine Learning Basics", mục 5.1 (thuật toán học: nhiệm vụ, thước đo hiệu năng, kinh nghiệm).
- [An Introduction to Statistical Learning](https://www.statlearning.com/), chương 2 "Statistical Learning": dự đoán và suy diễn, supervised và unsupervised learning.
- [Goldblum et al., The No Free Lunch Theorem, Kolmogorov Complexity, and the Role of Inductive Biases in Machine Learning](https://arxiv.org/abs/2304.05366): định lý này nói gì và không nói gì về các bài toán thật.
- [Koh et al., WILDS](https://arxiv.org/abs/2012.07421): mô hình mất bao nhiêu hiệu năng khi gặp dịch chuyển phân phối thật, từ camera động vật hoang dã đến ảnh vệ tinh.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Rủi ro thực nghiệm so với rủi ro, coi toàn bộ 342 con chim cánh cụt Palmer là quần thể và dùng loss bình phương khi dự đoán cân nặng (kg) từ chiều dài vây.

(a) Một đường thẳng cố định, là đường tốt nhất cho quần thể, được chấm điểm trên 3,000 mẫu ngẫu nhiên cho mỗi cỡ mẫu n. Trung bình của R̂(θ) bằng đúng rủi ro R(θ) = 0.155 kg² ở mọi n, kể cả n = 5: không chệch. Độ phân tán của nó giảm theo 1/√n: 80% mẫu ở giữa nằm trong khoảng 0.075 đến 0.246 khi n = 10, và 0.146 đến 0.164 khi n = 1,000.

(b) Một đường thẳng huấn luyện bằng bình phương tối thiểu trên từng mẫu. Sai số huấn luyện của nó lạc quan quá mức (trung bình 0.124 khi n = 10) và rủi ro thật của nó tệ hơn của đường tốt nhất (0.195 khi n = 10). Cả hai chỉ tiến về 0.155 khi n tăng.

(c) Các đường đã huấn luyện rơi vào đâu: 300 lần khớp trên 10 con nằm rải rác quanh đường tốt nhất trong họ, 300 lần khớp trên 100 con tụ lại gần nó. Khoảng cách tới dấu chữ thập chính là sai số ước lượng trong phép phân tách ở phần trên.

</div>
