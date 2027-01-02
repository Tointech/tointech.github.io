---
title: What Is Machine Learning
subtitle: "Học máy là gì?"
updated: 2027-01-02
order: 1
tags: [foundations]
aliases: [Supervised Learning]
---

> **Vì sao quan trọng?** Có những hàm quá phức tạp để viết bằng tay: "email này có phải spam không?", "căn nhà này đáng giá bao nhiêu?", "từ tiếp theo là gì?". Học máy viết những hàm đó thay ta, bằng cách khớp một hàm linh hoạt với các ví dụ. Các bài sau trong phần này đi sâu vào ba lựa chọn: *mô hình* (khớp loại hàm nào), *loss* (chấm điểm sai sót ra sao) và *optimizer* (làm giảm điểm sai sót đó bằng cách nào).

**Cần biết trước:** [[Vectors]] · [[Random Variables and Distributions]] · [[Expectation and Variance]] · [[Partial Derivatives and Gradients]]<br>**Đọc tiếp:** [[Loss Functions]] · [[Overfitting and Generalization]] · [[Linear Regression]] · [[Gradient Descent]]
{: .nb-path}

## Dữ liệu, mô hình và quy tắc học {#data-a-model-and-a-learning-rule}

Hãy hình dung một sinh viên ôn thi với một chồng đề cũ đã có lời giải. Bạn ấy không học thuộc đáp án, mà điều chỉnh cách suy nghĩ của mình cho đến khi tự giải ra đúng các đáp án đó, rồi hy vọng cách nghĩ ấy cũng đúng với những bài *mới*. Học máy cũng có ba thành phần như thế. Lấy ví dụ dự đoán giá một căn hộ từ diện tích của nó:

1. **Dữ liệu**: các ví dụ, thường là cặp (đầu vào, đáp án). Ở đây mỗi cặp là diện tích một căn hộ và giá bán của nó. Đây chính là những đề đã có lời giải.
2. **Mô hình**: một họ hàm có những con số điều chỉnh được, gọi là **tham số** (parameter). Ở đây nó có thể là "giá = một khoản cố định + đơn giá × diện tích". Khoản cố định và đơn giá là hai tham số, và mỗi cách chọn chúng cho ra một hàm khác nhau. Đây là cách suy nghĩ của sinh viên.
3. **Quy tắc học**: cách thay đổi các tham số để câu trả lời của mô hình tiến gần hơn tới đáp án trong dữ liệu. Chúng còn cách đáp án bao xa được đo bằng một con số gọi là **loss**: loss càng nhỏ thì càng khớp.

Mục tiêu thật sự nằm ở vế cuối của phép so sánh: làm tốt trên những bài *chưa từng gặp*. Khả năng đó gọi là **tổng quát hóa (generalization)**.

## Học là cực tiểu hóa rủi ro {#learning-as-risk-minimization}

**Supervised learning** (học có giám sát). Ta có một tập huấn luyện gồm $$n$$ cặp có nhãn

$$
\mathcal{D} = \{(x_1, y_1), \dots, (x_n, y_n)\}, \qquad x_i \in \mathbb{R}^d .
$$

Ta đọc công thức này với ví dụ căn hộ:

- $$(x_i, y_i)$$ là cặp thứ $$i$$: đầu vào $$x_i$$ mô tả căn hộ số $$i$$, còn **nhãn** (label) $$y_i$$ là giá của nó. $$\mathcal{D}$$ là tên của cả tập.
- $$x_i \in \mathbb{R}^d$$ nghĩa là đầu vào là một [[Vectors|vector]] gồm $$d$$ con số, gọi là các **đặc trưng** (feature). Nếu chỉ có diện tích thì $$d = 1$$. Nếu có diện tích, căn hộ ở tầng mấy và tuổi của tòa nhà thì $$d = 3$$.
- Nhãn có thể là một con số, như ở đây, và bài toán khi đó là **hồi quy** (regression). Nhãn cũng có thể là một trong vài lớp, chẳng hạn spam hay không spam, và bài toán khi đó là **phân loại** (classification).

Ta giả định mỗi cặp được lấy độc lập từ cùng một phân phối $$p(x, y)$$. Phân phối này cho biết mỗi tổ hợp đầu vào và nhãn hay gặp đến mức nào, chẳng hạn căn hộ 60 m² giá 150,000 € phổ biến ra sao. Không ai biết phân phối này; ta chỉ có $$n$$ cặp được lấy từ nó.

Mô hình được viết là $$h_\theta$$, trong đó $$\theta$$ (theta) là tất cả tham số của nó gộp lại. Với đầu vào $$x$$, nó đưa ra dự đoán $$\hat{y} = h_\theta(x)$$; dấu mũ nghĩa là "được dự đoán", để phân biệt với $$y$$ thật. [[Loss Functions|Hàm mất mát]] $$\ell(\hat{y}, y) \ge 0$$ cho biết riêng dự đoán đó tệ đến mức nào. Một lựa chọn phổ biến là **loss bình phương** $$(\hat y - y)^2$$: dự đoán 2 trong khi giá trị thật là 5 thì loss là $$(2 - 5)^2 = 9$$.

Điều ta *muốn* cực tiểu hóa là **rủi ro (risk)**, tức loss kỳ vọng trên dữ liệu mới:

$$
R(\theta) = \mathbb{E}_{(x, y) \sim p}\big[\ell(h_\theta(x), y)\big].
$$

Ký hiệu $$\mathbb{E}_{(x, y) \sim p}$$ nghĩa là lấy trung bình trên các cặp được lấy từ $$p$$. Vậy $$R(\theta)$$ là loss trung bình ta sẽ nhận được nếu cứ thử mô hình mãi trên những căn hộ mới. Ta không tính được nó, vì không biết $$p$$. Thay vào đó, ta lấy trung bình loss trên $$n$$ ví dụ mà ta có. Đó là **rủi ro thực nghiệm (empirical risk)** ("thực nghiệm" nghĩa là đo trên dữ liệu):

$$
\hat{R}(\theta) = \frac{1}{n} \sum_{i=1}^{n} \ell\big(h_\theta(x_i), y_i\big).
$$

Huấn luyện nghĩa là tìm tham số $$\theta$$ làm cho $$\hat{R}(\theta)$$ nhỏ nhất có thể, viết là $$\min_\theta \hat{R}(\theta)$$. Cách làm này gọi là **empirical risk minimization** (ERM, cực tiểu hóa rủi ro thực nghiệm). Việc tìm kiếm thường dùng [[Gradient Descent]], tức là cải thiện $$\theta$$ qua nhiều bước nhỏ. $$\hat{R}$$ nhỏ không bảo đảm $$R$$ cũng nhỏ; khoảng cách giữa hai đại lượng là chủ đề của bài [[Overfitting and Generalization]].

ERM còn giả định rằng dữ liệu mà mô hình gặp về sau đến từ cùng $$p(x, y)$$ với dữ liệu huấn luyện. Nếu chúng đến từ nơi khác (người dùng mới, camera mới) thì trung bình trên các ví dụ huấn luyện không còn cho ta biết về loss ở đó nữa. Trong một benchmark, mô hình nhận diện động vật từ ảnh bẫy camera (camera đặt ngoài tự nhiên, tự chụp khi có vật chuyển động) đạt macro F1 (một điểm số từ 0 đến 100, tính mọi lớp như nhau, xem [[Evaluation Metrics]]) 47.0 ở những camera đã dùng để huấn luyện, nhưng chỉ còn 31.0 ở camera mới (Koh et al., 2021). Cách xử lý nằm trong bài [[Distribution Shift]].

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
<figcaption>Hình 1. Vòng lặp của supervised learning. Khi huấn luyện, ta lặp lại mô hình → loss → cập nhật trên các cặp có nhãn (vòng nét đứt màu xanh). L là loss. Phép cập nhật θ ← θ − η∇L thay θ bằng một giá trị cách đó một bước nhỏ η, đi ngược gradient ∇L, tức hướng làm loss giảm nhanh nhất. Sau đó θ không thay đổi nữa, và mô hình biến một đầu vào mới thành một dự đoán (màu cam). Giai đoạn thứ hai này gọi là suy luận (inference).</figcaption>
</figure>

Khuôn mẫu này áp dụng cho nhiều thứ hơn hẳn các bảng số: một [[Language Models|mô hình ngôn ngữ]], loại mô hình đứng sau các chatbot, học cách viết tiếp văn bản. Đầu vào $$x$$ của nó là phần văn bản đã có, còn nhãn $$y$$ là **token** tiếp theo, tức một từ hoặc một mẩu của từ.

## Vì sao trung bình mẫu là một đại diện tốt {#why-the-average-is-a-good-stand-in}

Hãy chọn tham số $$\theta$$ *trước khi* nhìn vào dữ liệu, rồi giữ cố định. Vì $$n$$ cặp được lấy độc lập từ $$p$$, nên $$n$$ giá trị loss $$\ell(h_\theta(x_i), y_i)$$ là các mẫu độc lập của cùng một biến ngẫu nhiên. Trung bình của biến này là $$R(\theta)$$, vì rủi ro được định nghĩa đúng như vậy. Với trung bình của $$n$$ mẫu độc lập, bài [[Expectation and Variance]] đã cho thấy kỳ vọng giữ nguyên còn phương sai được chia cho $$n$$:

$$
\mathbb{E}\big[\hat{R}(\theta)\big] = R(\theta), \qquad \operatorname{Var}\big[\hat{R}(\theta)\big] = \frac{\operatorname{Var}[\ell]}{n}.
$$

Ở đây $$\operatorname{Var}[\ell]$$ là phương sai của loss trên một ví dụ. Đẳng thức thứ nhất nói rằng rủi ro thực nghiệm là một ước lượng **không chệch** (unbiased) của rủi ro: lúc cao quá, lúc thấp quá, nhưng trung bình thì đúng. Đẳng thức thứ hai cho biết nó thường lệch bao xa. Độ lệch chuẩn là căn bậc hai của phương sai, nên nó giảm theo $$1/\sqrt{n}$$. Với $$n = 10{,}000$$ ví dụ, $$1/\sqrt{10{,}000} = 1/100$$, nên độ lệch chuẩn của $$\hat{R}$$ chỉ bằng 1% độ lệch chuẩn của một giá trị loss đơn lẻ. Việc trung bình mẫu tiến dần về kỳ vọng khi $$n$$ tăng gọi là **luật số lớn**, và đó là lý do ERM có cơ sở.

Nhưng có một điểm cần lưu ý. Quá trình huấn luyện không dùng một $$\theta$$ cố định: nó *tìm kiếm* tham số cho $$\hat{R}$$ nhỏ nhất trên chính các ví dụ này, nên nó cũng khớp luôn cả nhiễu của chúng, tức những điều ngẫu nhiên của riêng mẫu này (chẳng hạn một căn hộ tình cờ được bán rẻ). Những điều ngẫu nhiên đó sẽ không lặp lại trong dữ liệu mới. Do đó **sai số huấn luyện** (training error) của mô hình đã học, tức $$\hat{R}$$ của nó trên chính các ví dụ đã dùng để huấn luyện, lạc quan quá mức: tính trung bình, nó thấp hơn rủi ro.

Một thí nghiệm tưởng tượng cho thấy hiệu ứng này mạnh cỡ nào. Cho 1,024 người đoán kết quả mười lần tung đồng xu. Ai cũng đoán bừa, nên mỗi người đúng khoảng một nửa số lần, và đoán đúng cả mười lần với xác suất $$1/2^{10} = 1/1024$$. Giờ hãy hỏi khả năng để *ít nhất một* người đúng 10 trên 10 là bao nhiêu. Một người không làm được với xác suất $$1 - 1/1024$$, cả 1,024 người đều không làm được với xác suất $$(1 - 1/1024)^{1024} \approx 0.37$$, nên có ít nhất một người làm được với xác suất $$1 - 0.37 = 0.63$$, tức 63%. Chọn người thắng cuộc thì thành tích trông hoàn hảo, nhưng ở lần tung tiếp theo họ lại chỉ đúng 50%. Không điểm số riêng lẻ nào bị chệch; chính việc chọn điểm cao nhất mới gây chệch. Huấn luyện cũng làm y như vậy, với hàng triệu hàm ứng viên thay vì 1,024 người, và một nhà nghiên cứu thử nhiều mô hình rồi báo cáo mô hình tốt nhất cũng thế.

Mức lạc quan lớn đến đâu thì tùy vào độ linh hoạt của mô hình, tức là nó có thể chọn trong bao nhiêu hàm khác nhau. Bài [[Overfitting and Generalization]] giải thích điều này.

Hình 2 minh họa cả hai trường hợp trên dữ liệu thật: một đường thẳng cố định từ trước, có điểm trung bình đúng, và một đường thẳng được huấn luyện trên mẫu, có điểm quá lạc quan. Dữ liệu là 342 con chim cánh cụt Palmer, và mỗi đường thẳng dự đoán cân nặng của một con từ chiều dài vây của nó. Để biết được rủi ro thật, hình này giả vờ rằng 342 con ấy là toàn bộ quần thể $$p(x, y)$$, nên rủi ro của một đường thẳng là loss trung bình của nó trên cả 342 con. Các mẫu huấn luyện được lấy ngẫu nhiên từ đó, có hoàn lại, nghĩa là một con có thể được chọn nhiều lần.

<figure class="nb-fig">
<img src="/assets/img/notebook/what-is-machine-learning-erm.png" alt="Ba hình con. a: rủi ro thực nghiệm của một đường thẳng cố định trên các mẫu cỡ từ 5 đến 1000; trung bình của nó luôn nằm đúng ở rủi ro thật 0.155 kg bình phương với mọi cỡ mẫu, còn dải giữa phân vị 10 và 90 thì hẹp dần. b: với các đường thẳng khớp bằng bình phương tối thiểu trên từng mẫu, sai số huấn luyện trung bình tăng dần lên 0.155 từ phía dưới, còn rủi ro thật trung bình giảm dần xuống 0.155 từ phía trên khi mẫu lớn lên. c: hệ số chặn và độ dốc của 300 đường thẳng, mỗi đường khớp trên 10 con chim cánh cụt, nằm rải rác quanh đường tốt nhất, và của 300 đường thẳng khớp trên 100 con mỗi đường, tụ sát quanh nó, vẽ chồng lên các đường đồng mức hình tròn của rủi ro thật." loading="lazy">
<figcaption>Hình 2. Rủi ro thực nghiệm so với rủi ro thật, coi 342 con chim cánh cụt là toàn bộ quần thể. (a) Một đường thẳng cố định: điểm trung bình trên các mẫu ngẫu nhiên bằng đúng rủi ro thật ở mọi n, chỉ có độ phân tán là giảm. (b) Một đường thẳng huấn luyện trên từng mẫu: sai số huấn luyện trông quá đẹp, rủi ro thật tệ hơn của đường tốt nhất, và hai giá trị chỉ gặp nhau khi n tăng. (c) Các đường huấn luyện trên 10 con rơi xa đường tốt nhất (dấu chữ thập), các đường huấn luyện trên 100 con rơi gần nó. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Tính tay một đường giá nhà {#fitting-a-price-line-by-hand}

Dự đoán giá $$y$$ của một căn hộ (đơn vị 100 nghìn €) từ diện tích $$x$$ (đơn vị 100 m²) bằng một đường thẳng $$h_\theta(x) = \theta_0 + \theta_1 x$$ với loss bình phương. Hai tham số là giá khi diện tích bằng không, $$\theta_0$$, và phần giá tăng thêm cho mỗi 100 m², $$\theta_1$$. Ta viết gộp chúng thành $$\theta = (\theta_0, \theta_1)$$. Dữ liệu huấn luyện là ba căn hộ, $$(1, 2), (2, 4), (3, 5)$$. Chẳng hạn, cặp thứ nhất là một căn hộ 100 m² có giá 200,000 €.

Thử $$\theta = (0, 2)$$, tức đường thẳng $$0 + 2x$$. Với các diện tích 1, 2 và 3, nó dự đoán $$2, 4, 6$$. Giá thật là $$2, 4, 5$$, nên sai số (dự đoán trừ giá trị thật) là $$0, 0, 1$$. Bình phương chúng rồi lấy trung bình:

$$
\hat{R} = \tfrac{1}{3}(0^2 + 0^2 + 1^2) = 0.333.
$$

Thử $$\theta = (0.5, 1.5)$$, tức đường thẳng $$0.5 + 1.5x$$. Nó dự đoán $$2, 3.5, 5$$, nên sai số là $$0, -0.5, 0$$ và $$\hat{R} = \tfrac{1}{3}(0^2 + 0.5^2 + 0^2) = \tfrac{1}{3}(0.25) = 0.083$$. Con số này nhỏ hơn 0.333, nên đường thứ hai khớp với ba căn hộ tốt hơn.

Đường thẳng tốt nhất (giải chính xác trong bài [[Linear Regression]]) là $$\theta = (0.667, 1.5)$$ với $$\hat{R} = 0.056$$: nó dự đoán $$2.167, 3.667, 5.167$$, và trung bình của các sai số bình phương $$0.028, 0.111, 0.028$$ là 0.056. Thuật toán học làm việc tìm kiếm này một cách tự động, kể cả khi mô hình có hàng triệu tham số thay vì hai. Còn $$\theta$$ có dự đoán tốt căn hộ thứ tư hay không, đó là câu hỏi về tổng quát hóa.

## Ba nguồn sai số {#three-sources-of-error}

Đây là một ví dụ với số liệu tự đặt ra. Mô hình cuối cùng ta dùng có rủi ro 0.12. Ngay cả hàm tốt nhất có thể cũng có rủi ro 0.05, vì nhãn có nhiễu: hai căn hộ có cùng mô tả vẫn có thể bán với giá khác nhau, và không hàm nào của phần mô tả đoán đúng được cả hai. Phần chênh $$0.12 - 0.05 = 0.07$$ còn lại đến từ đâu? Hãy so sánh bốn mô hình. $$\mathcal{H}$$ là tên của họ mô hình ta dùng, chẳng hạn mọi đường thẳng.

| Mô hình | Ký hiệu | Rủi ro trong ví dụ này |
|---|---|---|
| hàm tốt nhất trong mọi hàm | rủi ro $$R^\ast$$ | 0.05 |
| mô hình có rủi ro thật thấp nhất trong họ của ta | $$\theta_{\mathcal{H}}$$ | 0.08 |
| mô hình có rủi ro thực nghiệm thấp nhất trong họ của ta | $$\hat\theta$$ | 0.11 |
| mô hình mà lần huấn luyện thực sự đạt tới, và ta đem dùng | $$\tilde\theta$$ | 0.12 |

Mỗi lần xuống một hàng trong bảng là thêm một sai số: $$0.08 - 0.05 = 0.03$$, rồi $$0.11 - 0.08 = 0.03$$, rồi $$0.12 - 0.11 = 0.01$$, và cộng lại $$0.03 + 0.03 + 0.01 = 0.07$$. Ba bước này có tên riêng. Tổng của chúng luôn khớp chính xác, vì mỗi bước bắt đầu đúng ở chỗ bước trước kết thúc:

$$
R(\tilde\theta) - R^\ast = \underbrace{R(\theta_{\mathcal{H}}) - R^\ast}_{\text{approximation}} + \underbrace{R(\hat\theta) - R(\theta_{\mathcal{H}})}_{\text{estimation}} + \underbrace{R(\tilde\theta) - R(\hat\theta)}_{\text{optimization}}.
$$

- **Sai số xấp xỉ (approximation error)**: họ mô hình không biểu diễn được sự thật (một đường thẳng không thể vẽ ra một làn sóng). Cách sửa: dùng mô hình linh hoạt hơn, hoặc hợp với bài toán hơn.
- **Sai số ước lượng (estimation error)**: dữ liệu hữu hạn làm $$\hat{R}$$ khác $$R$$, nên tham số trông tốt nhất trên tập huấn luyện không phải là tham số có rủi ro thật thấp nhất. Cách sửa: thêm dữ liệu, hoặc dùng [[Regularization|chính quy hóa]], tức là thêm sự ưu tiên cho những hàm đơn giản hơn.
- **Sai số tối ưu hóa (optimization error)**: optimizer dừng lại trước khi tới $$\hat\theta$$ (hoặc, khi loss có nhiều thung lũng như ở mạng nơ-ron, kết thúc ở một thung lũng khác). Cách sửa: chạy thêm bước hoặc dùng optimizer tốt hơn.

Giảm sai số này thường làm tăng sai số khác. Mô hình lớn hơn biểu diễn được nhiều hàm hơn nên giảm sai số xấp xỉ, nhưng nó cũng có nhiều cách hơn để khớp nhiễu trong cùng một tập dữ liệu, nên tăng sai số ước lượng. Và với một lượng thời gian tính toán cố định, mô hình lớn hơn được huấn luyện ít bước hơn, nên sai số tối ưu hóa tăng.

## Vì sao thuật toán học nào cũng cần giả định {#why-every-learner-needs-assumptions}

Chỉ riêng dữ liệu thì không bao giờ quyết định được câu trả lời cho đầu vào mới. Giả sử bạn đã thấy $$1, 2, 3$$ cho ra $$2, 4, 6$$. Quy tắc "nhân đôi" khớp, nhưng "nhân đôi, riêng 4 thì cho ra 100" cũng khớp. Không có gì trong dữ liệu bác bỏ quy tắc thứ hai; bạn bác bỏ nó vì bạn chờ đợi những quy tắc đơn giản.

Một sự ưu tiên có sẵn như vậy gọi là **inductive bias** (thiên kiến quy nạp), và phương pháp nào cũng có. Đường thẳng giả định rằng các bước bằng nhau của $$x$$ có tác động bằng nhau. [[k-Nearest Neighbors]], phương pháp trả lời câu hỏi mới bằng cách nhìn vào những ví dụ huấn luyện giống nó nhất, giả định rằng các đầu vào gần nhau có câu trả lời giống nhau. [[CNN]] (convolutional neural network, mạng nơ-ron tích chập), một loại mô hình cho ảnh, giả định rằng một họa tiết mang cùng ý nghĩa dù nằm ở đâu trong ảnh.

**Định lý no-free-lunch** (Wolpert, 1996, "không có bữa trưa miễn phí") nói chính xác điều này. Nếu mọi cách gán nhãn cho các đầu vào đều có khả năng như nhau, thì nhãn huấn luyện không cho biết gì về những nhãn chưa thấy, và mọi phương pháp học có cùng **accuracy** (tỉ lệ trả lời đúng) trung bình trên những đầu vào chưa thấy ấy. Với hai lớp, con số đó là 50%, không hơn gì tung đồng xu. Học được là nhờ thế giới thật không như vậy: nó có quy luật, và thiên kiến của một phương pháp tốt hợp với các quy luật đó. Vì thế định lý không nói rằng mọi phương pháp đều tốt như nhau trên bài toán thật; Goldblum et al. (2024) lập luận rằng dữ liệu thật phần lớn có cấu trúc đơn giản, và mạng nơ-ron cũng ưu tiên sự đơn giản ấy. Trong thực hành, hãy hỏi mô hình đang giả định điều gì, và bài toán của bạn có giống như vậy không. Điều này quan trọng nhất khi bạn có ít dữ liệu, vì khi đó nhiều quy tắc khác nhau cùng khớp với các ví dụ, và giả định quyết định chọn quy tắc nào. Khi có nhiều dữ liệu hơn, chính các ví dụ sẽ loại bỏ nhiều quy tắc sai hơn.

## Khi không chỉ có nhãn {#beyond-labels}

Trong **unsupervised learning** (học không giám sát) không có nhãn: ta tìm cấu trúc chỉ dựa trên $$x$$, chẳng hạn các cụm, tức những nhóm điểm giống nhau ([[k-Means Clustering]]), hay các hướng mà dữ liệu biến thiên nhiều nhất ([[Principal Component Analysis]]). Trong **self-supervised learning** (học tự giám sát), nhãn lấy từ chính đầu vào, chẳng hạn token tiếp theo của một đoạn văn bản hay một mảnh ảnh bị che; nên không ai phải viết nhãn bằng tay. Phần lớn các mô hình lớn được huấn luyện bước đầu theo cách này, gọi là pretraining ([[Self-Supervised Learning]]). Trong **reinforcement learning** (học tăng cường), một chương trình, gọi là agent, chọn các hành động, chẳng hạn các nước đi trong một trò chơi. Không ai nói cho nó biết nước đi đúng; nó chỉ nhận về một con số, gọi là phần thưởng, cho biết mọi việc diễn ra tốt đến đâu ([[Markov Decision Processes]]).

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Với loss bình phương, hãy tính rủi ro thực nghiệm của đường thẳng $$h_\theta(x) = 1 + 1.5x$$ trên các cặp huấn luyện $$(0, 1), (1, 2), (2, 5)$$.</summary>

Tại $$x = 0, 1, 2$$ đường thẳng dự đoán $$1, 2.5, 4$$. Nhãn là $$1, 2, 5$$, nên sai số là $$0, 0.5, -1$$ và $$\hat R = \tfrac13(0 + 0.25 + 1) = 0.417$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Ta không tính được rủi ro $$R(\theta)$$. Vì sao cực tiểu hóa rủi ro thực nghiệm thay cho nó lại là hợp lý?</summary>

Với một $$\theta$$ cố định, các loss huấn luyện là những mẫu độc lập có trung bình $$R(\theta)$$, nên $$\hat R(\theta)$$ là ước lượng không chệch của nó, với phương sai $$\operatorname{Var}[\ell]/n$$. Nếu có đủ dữ liệu để $$\hat R(\theta)$$ sát với $$R(\theta)$$ với mọi $$\theta$$ trong họ, thì $$\theta$$ có $$\hat R$$ nhỏ nhất cũng có rủi ro gần với mức nhỏ nhất có thể trong họ (xem [Vì sao trung bình mẫu là một đại diện tốt](#why-the-average-is-a-good-stand-in)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">"Rủi ro thực nghiệm không chệch, nên sai số huấn luyện của mô hình đã học là ước lượng không chệch cho rủi ro thật của nó." Câu này sai ở đâu?</summary>

Tính không chệch chỉ đúng với một $$\theta$$ được cố định trước khi nhìn dữ liệu. Quá trình huấn luyện tìm $$\theta$$ cho $$\hat R$$ nhỏ nhất trên chính các ví dụ này và tận dụng cả nhiễu của chúng, nên sai số huấn luyện của mô hình đã học lạc quan quá mức. Trong Hình 2b, các đường huấn luyện trên $$n = 10$$ con chim cánh cụt có sai số huấn luyện trung bình 0.124, nhưng rủi ro thật là 0.195.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với một $$\theta$$ cố định, cần nhiều dữ liệu hơn bao nhiêu lần để độ lệch chuẩn của $$\hat R(\theta)$$ giảm một nửa?</summary>

Bốn lần. Phương sai bằng $$\operatorname{Var}[\ell]/n$$, nên độ lệch chuẩn tỉ lệ với $$1/\sqrt{n}$$, và $$1/\sqrt{4n}$$ bằng một nửa $$1/\sqrt{n}$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình tuyến tính được huấn luyện trên một triệu ví dụ. Sai số huấn luyện và sai số trên những ví dụ riêng không dùng để huấn luyện (sai số validation) gần bằng nhau và đều cao, còn loss huấn luyện đã ngừng giảm từ lâu. Thành phần nào trong ba nguồn sai số chiếm ưu thế, và nên thay đổi gì?</summary>

Sai số xấp xỉ. Sai số ước lượng nhỏ (huấn luyện và validation khớp nhau, dữ liệu lại dồi dào) và việc tối ưu hóa đã hội tụ, nên chính họ mô hình không biểu diễn được hàm cần học. Hãy dùng mô hình linh hoạt hơn hoặc đặc trưng tốt hơn (xem [Ba nguồn sai số](#three-sources-of-error)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn thử 200 mô hình trên cùng 50 ví dụ validation (những ví dụ không dùng để huấn luyện) rồi báo cáo điểm cao nhất. Không mô hình nào được huấn luyện trên các ví dụ đó. Vì sao điểm này vẫn quá lạc quan?</summary>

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
