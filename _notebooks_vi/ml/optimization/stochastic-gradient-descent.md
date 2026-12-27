---
title: Stochastic Gradient Descent
subtitle: "Gradient descent ngẫu nhiên"
updated: 2026-12-27
order: 3
tags: [optimization]
aliases: [SGD, Mini-batch]
---

> **Vì sao quan trọng?** Gradient chính xác của loss huấn luyện là trung bình trên *mọi* mẫu dữ liệu. Với hàng triệu mẫu, mỗi bước cập nhật chính xác phải duyệt qua toàn bộ dữ liệu. Stochastic gradient descent (SGD, gradient descent ngẫu nhiên) thì ước lượng gradient từ một **mini-batch** nhỏ chọn ngẫu nhiên. Nhờ vậy, trong thời gian [[Gradient Descent]] đi được một bước, SGD đi được hàng nghìn bước rẻ, dù hơi nhiễu. Gần như mọi mạng nơ-ron sâu đều được huấn luyện theo cách này.

**Cần biết trước:** [[Gradient Descent]] · [[Expectation and Variance]] · [[Loss Functions]] · [[Linear Regression]]<br>**Đọc tiếp:** [[Momentum and Adam]] · [[Neural Networks]] · [[Backpropagation]] · [[Data Parallelism]] · [[Debugging Training]] · [[Hyperparameter Tuning]] · [[PyTorch Essentials]]
{: .nb-path}

## Gradient là một trung bình, nên có thể lấy mẫu {#a-gradient-is-an-average-so-sample-it}

Giả sử bạn muốn ước lượng chiều cao trung bình của cả một quốc gia. Bạn không cần đo tất cả mọi người: đo 100 người chọn ngẫu nhiên đã cho một câu trả lời khá tốt, chỉ hơi nhiễu, mà rẻ hơn tới 100 nghìn lần. Gradient trên toàn bộ dữ liệu cũng chỉ là một trung bình, nên một mẫu ngẫu nhiên cũng ước lượng nó khá tốt. Phần lớn loss huấn luyện là trung bình trên $$N$$ mẫu:

$$
L(\theta) = \frac{1}{N} \sum_{i=1}^{N} \ell_i(\theta), \qquad \nabla L(\theta) = \frac{1}{N} \sum_{i=1}^{N} \nabla \ell_i(\theta),
$$

trong đó $$\ell_i$$ là loss trên mẫu thứ $$i$$. SGD lấy ngẫu nhiên một mini-batch $$B$$ gồm $$b$$ chỉ số (thường từ 32 đến vài nghìn) rồi dùng

$$
\hat g = \frac{1}{b} \sum_{i \in B} \nabla \ell_i(\theta), \qquad \theta \leftarrow \theta - \eta \, \hat g .
$$

Trong thực tế, dữ liệu được xáo trộn một lần ở mỗi **epoch** (một lượt duyệt hết dữ liệu) rồi cắt thành các mini-batch liên tiếp. Bước xáo trộn rất quan trọng: nếu dữ liệu được sắp xếp sẵn (chẳng hạn toàn mèo trước rồi toàn chó sau), các mini-batch liên tiếp không còn là mẫu ngẫu nhiên và quá trình huấn luyện có thể dao động rất mạnh. Trong các bài báo, "SGD" gần như luôn có nghĩa là SGD theo mini-batch; phiên bản gốc dùng $$b = 1$$.

Cái giá phải trả là nhiễu. Mỗi bước chỉ đi *gần đúng* xuống dốc chứ không đi đúng hướng dốc nhất, nên đường đi bị chao đảo. Có hai lý do khiến sự đánh đổi này đáng giá: ước lượng đúng về mặt trung bình, và nhiễu của nó giảm theo $$b$$ một cách có thể dự đoán được.

Hai người đi bộ dưới đây đi cùng số bước, nhưng người màu cam chỉ xem một mẫu mỗi bước, còn người màu xanh dương xem cả 40. Người màu cam làm ít việc hơn 40 lần. Vậy họ mất gì?

<figure class="nb-fig">
<div class="nb-widget" data-widget="sgd" data-config='{"n":40,"lr":0.15,"batch":1,"steps":60,"play":true}'></div>
<figcaption>Hình 1. Khớp đường thẳng ŷ = w·x + b với 40 điểm. Đường xanh dương xem cả 40 điểm trước mỗi bước; đường cam chỉ xem một điểm ngẫu nhiên. Cả hai xuất phát từ cùng một chỗ, và chấm xanh lá là điểm cực tiểu. Bấm nút Đi từng bước, rồi thay đổi batch size và η. Bấm vào hình để chọn điểm xuất phát khác.</figcaption>
</figure>

Bạn thấy gì?

- Đường cam tới được vùng quanh điểm cực tiểu sau số bước gần bằng đường xanh dương.
- Sau đó nó không bao giờ dừng hẳn. Nó cứ rung lắc quanh điểm cực tiểu, và loss của nó (bên phải) không giảm nữa.
- Batch lớn hơn thì rung ít hơn. Ở batch size 40, hai đường trùng nhau.
- η nhỏ hơn cũng làm giảm độ rung, nhưng lúc đầu đi chậm hơn.

## Vì sao gradient mini-batch không bị chệch {#why-the-mini-batch-gradient-is-unbiased}

Nếu mẫu nào cũng có khả năng được chọn như nhau, thì trung bình trên mọi lần chọn có thể xảy ra chính là trung bình trên dữ liệu, tức gradient đầy đủ. Vì vậy một bước riêng lẻ có thể chỉ sai hướng, nhưng xét trung bình thì các bước là đúng: $$\mathbb{E}[\hat g] = \nabla L(\theta)$$. Đó là ý nghĩa của **không chệch (unbiased)**.

Rút một chỉ số $$i$$ đều trên $$\{1, \dots, N\}$$. Mỗi mẫu có xác suất $$1/N$$, nên gradient kỳ vọng là ([[Expectation and Variance|kỳ vọng]])

$$
\mathbb{E}\big[\nabla \ell_i(\theta)\big] = \sum_{i=1}^{N} \frac{1}{N}\, \nabla \ell_i(\theta) = \nabla L(\theta).
$$

Một mini-batch lấy trung bình $$b$$ lần rút như vậy, và kỳ vọng có tính tuyến tính, nên

$$
\mathbb{E}[\hat g] = \frac{1}{b}\sum_{j=1}^{b} \mathbb{E}\big[\nabla \ell_{i_j}(\theta)\big] = \frac{1}{b} \cdot b \cdot \nabla L(\theta) = \nabla L(\theta).
$$

Lập luận này chỉ cần từng chỉ số, khi xét riêng lẻ, có phân phối đều. Vì thế nó vẫn đúng khi batch được rút không hoàn lại (như khi xáo trộn theo epoch). Xét trung bình, một bước SGD chính là một bước gradient đầy đủ.

## Nhiễu thay đổi thế nào theo batch size {#how-the-noise-scales-with-batch-size}

Lấy trung bình làm nhiễu triệt tiêu bớt: khi một mẫu kéo quá sang trái còn mẫu khác kéo quá sang phải, hai lực kéo bù trừ nhau một phần. Gọi $$\sigma^2$$ là độ phân tán của gradient từng mẫu quanh giá trị trung bình của chúng. Với một batch gồm $$b$$ mẫu rút độc lập, độ phân tán này nhỏ đi $$b$$ lần, $$\operatorname{Var}[\hat g] = \sigma^2 / b$$.

Đặt $$\sigma^2 = \frac{1}{N}\sum_i \lVert \nabla \ell_i(\theta) - \nabla L(\theta) \rVert^2$$ là độ phân tán của các gradient từng mẫu quanh giá trị trung bình của chúng (tổng phương sai trên mọi tọa độ). Nếu $$b$$ chỉ số được rút độc lập (có hoàn lại), phương sai của tổng các số hạng độc lập bằng tổng các phương sai:

$$
\operatorname{Var}[\hat g] = \frac{1}{b^2} \sum_{j=1}^{b} \operatorname{Var}\big[\nabla \ell_{i_j}\big] = \frac{1}{b^2} \cdot b\, \sigma^2 = \frac{\sigma^2}{b}.
$$

Khi rút không hoàn lại, các lần rút hơi tương quan âm với nhau nên phương sai nhỏ hơn một chút, $$\frac{\sigma^2}{b} \cdot \frac{N - b}{N - 1}$$. Công thức này giảm về đúng 0 khi $$b = N$$ (gradient đầy đủ), đúng như ta mong đợi.

Như vậy, độ lệch chuẩn của nhiễu giảm theo $$1/\sqrt{b}$$, trong khi chi phí mỗi bước tăng theo $$b$$. Tăng batch lên gấp bốn chỉ giảm được một nửa nhiễu, nhưng tốn gấp bốn lần tính toán. Có đáng hay không còn tùy nhiễu lớn cỡ nào so với tín hiệu $$\lVert \nabla L \rVert$$:

- Đầu quá trình huấn luyện, $$\lVert \nabla L \rVert$$ lớn, bước nào đi đại khái xuống dốc cũng có ích, nên batch nhỏ là hiệu quả.
- Gần điểm cực tiểu, $$\nabla L \to 0$$ nhưng $$\sigma$$ thì không, nên nhiễu lấn át tín hiệu và batch lớn hơn (hoặc bước nhỏ hơn) mới đáng giá.

Tỉ số $$\sigma^2 / \lVert \nabla L \rVert^2$$, đôi khi gọi là gradient noise scale, cho ta ước lượng **critical batch size** (batch size tới hạn): dưới ngưỡng này, tăng gấp đôi $$b$$ gần như giảm một nửa số bước cần thiết; vượt xa ngưỡng này, các mẫu thêm vào mỗi bước phần lớn bị lãng phí.

## Tính tay: khớp y = wx với ba điểm {#fitting-y--wx-to-three-points-by-hand}

Khớp $$\hat y = w x$$ (không có hệ số chặn) với ba điểm $$(x, y) = (1, 2), (2, 4), (3, 5)$$, dùng loss từng mẫu $$\ell_i(w) = (w x_i - y_i)^2$$, có gradient $$\nabla \ell_i(w) = 2 x_i (w x_i - y_i)$$. Bắt đầu tại $$w = 1$$ với $$\eta = 0.05$$.

**Gradient từng mẫu tại w = 1:**

- điểm 1: $$2 \cdot 1 \cdot (1 - 2) = -2$$
- điểm 2: $$2 \cdot 2 \cdot (2 - 4) = -8$$
- điểm 3: $$2 \cdot 3 \cdot (3 - 5) = -12$$

**Gradient đầy đủ** (trung bình): $$(-2 - 8 - 12)/3 = -22/3 \approx -7.33$$. Một bước full-batch cho $$w = 1 + 0.05 \cdot 7.33 = 1.367$$.

**SGD với b = 1** chọn ngẫu nhiên một điểm. Ba bước có thể xảy ra sẽ đưa tới $$w = 1.1$$, $$1.4$$ hoặc $$1.6$$. Trung bình của chúng là $$(1.1 + 1.4 + 1.6)/3 = 1.367$$, đúng bằng bước full-batch: ước lượng không bị chệch.

**Nhiễu:** ước lượng gradient có phương sai $$\big((-2 + 7.33)^2 + (-8 + 7.33)^2 + (-12 + 7.33)^2\big)/3 \approx 16.9$$ (độ lệch chuẩn khoảng 4.1, lớn hơn một nửa độ lớn của chính gradient). Lấy trung bình $$b$$ mẫu rút độc lập sẽ chia phương sai này cho $$b$$.

Nghiệm bình phương tối thiểu là $$w^\star = \sum x_i y_i / \sum x_i^2 = 25/14 \approx 1.786$$. Bước SGD nào cũng tiến về phía nó, chỉ là nhiều hay ít. Nhưng ngay tại $$w^\star$$, các gradient từng mẫu là $$-0.43$$, $$-1.71$$ và $$+2.14$$: trung bình của chúng bằng 0, nhưng từng cái riêng lẻ thì khác 0, nên SGD vẫn tiếp tục di chuyển. Đó là nội dung của phần tiếp theo.

## Quả cầu nhiễu: vì sao SGD không bao giờ dừng hẳn {#the-noise-ball-why-sgd-never-quite-settles}

Độ rung trong Hình 1 có một nguyên nhân đơn giản. Gần điểm cực tiểu, độ dốc thật gần như bằng 0, nhưng nhiễu thì không, nên bước nào cũng vẫn hất điểm đó đi một chút. Với $$\eta$$ cố định, rốt cuộc SGD cứ di chuyển bên trong một **quả cầu nhiễu (noise ball)** quanh điểm cực tiểu. Trong một chiều, với một thung lũng có độ cong $$a$$ và nhiễu gradient có phương sai $$s^2/b$$, phương sai của vị trí vào khoảng $$\eta s^2 / (2ab)$$.

<details class="nb-more" markdown="1">
<summary markdown="span">Quả cầu lớn cỡ nào? Phép tính một chiều</summary>

Với $$\eta$$ cố định, SGD không hội tụ về điểm cực tiểu; nó cứ rung lắc mãi bên trong một **quả cầu nhiễu (noise ball)** quanh điểm đó. Một hàm bậc hai một chiều cho thấy quả cầu này lớn cỡ nào. Đặt $$L(w) = \tfrac{a}{2} w^2$$ (cực tiểu tại 0, độ cong $$a$$), và mô hình hóa gradient mini-batch bằng gradient thật cộng một nhiễu độc lập, $$\hat g = a w + \xi$$ với $$\mathbb{E}[\xi] = 0$$ và $$\operatorname{Var}[\xi] = s^2 / b$$. Một bước:

$$
w_{t+1} = w_t - \eta (a w_t + \xi_t) = (1 - \eta a)\, w_t - \eta\, \xi_t .
$$

Giá trị trung bình co lại theo hệ số $$1 - \eta a$$ sau mỗi bước, giống hệt [[Gradient Descent]], nên nó tiến về 0. Phương sai $$v_t = \operatorname{Var}[w_t]$$ thỏa mãn ($$\xi_t$$ độc lập với $$w_t$$)

$$
v_{t+1} = (1 - \eta a)^2\, v_t + \eta^2 \frac{s^2}{b}.
$$

Phương sai này ổn định ở giá trị thỏa mãn $$v_{t+1} = v_t = v$$:

$$
v = \frac{\eta^2 s^2 / b}{1 - (1 - \eta a)^2} = \frac{\eta^2 s^2 / b}{\eta a\,(2 - \eta a)} = \frac{\eta\, s^2}{a\, b\,(2 - \eta a)} \approx \frac{\eta\, s^2}{2 a b} \quad (\eta a \ll 1).
$$

</details>

Kích thước quả cầu tăng theo learning rate và giảm theo batch size, thông qua tỉ số $$\eta / b$$. Giảm $$\eta$$ đi một nửa hoặc tăng $$b$$ gấp đôi đều làm phương sai giảm một nửa. Trong ví dụ ba điểm ($$a = 28/3$$, $$s^2 = 2.57$$ tại $$w^\star$$, $$\eta = 0.05$$, $$b = 1$$), công thức dự đoán độ phân tán khoảng $$0.09$$ quanh $$w^\star = 1.786$$; mô phỏng cho khoảng $$0.10$$ (công thức bỏ qua việc nhiễu cũng phụ thuộc vào $$w$$).

Đây cũng là lý do loss theo mini-batch trông rất nhiễu ngay cả khi huấn luyện đang diễn ra tốt: hãy đánh giá tiến độ bằng trung bình trượt hoặc bằng loss trên toàn bộ tập validation, đừng nhìn từng bước.

Hình 2 kiểm tra cả hai công thức, nhiễu $$\sigma^2/b$$ và quả cầu nhiễu theo $$\eta/b$$, trên một mô hình thật: softmax regression trên 1797 ảnh chữ số viết tay.

<figure class="nb-fig">
<img src="/assets/img/notebook/stochastic-gradient-descent-digits.png" alt="Ba panel cho softmax regression trên bộ chữ số của scikit-learn. a: đồ thị log-log của sai số bình phương trung bình của gradient mini-batch theo batch size từ 1 đến 1797, đo tại điểm tối ưu; các điểm lấy mẫu có hoàn lại nằm trên đường sigma bình phương chia b, các điểm lấy mẫu không hoàn lại đi theo một đường nét đứt cong xuống 0 tại toàn bộ tập dữ liệu. b: phần loss huấn luyện còn dư theo thang log qua 30 epoch, xuất phát từ trọng số bằng 0 với learning rate 0.2; batch size 1 (cam) giảm nhanh rồi dao động quanh 0.2, batch size 16 (xanh lá) giảm rồi dao động quanh 0.01, còn gradient descent full-batch (xanh dương) giảm chậm theo đường thẳng xuống khoảng 0.7. c: đồ thị log-log của phần loss còn dư ở trạng thái dừng theo eta chia b cho 16 lần chạy với bốn learning rate và bốn batch size; các điểm của mọi batch size nằm trên cùng một đường, eta sigma bình phương chia 4b, chỉ cong lên phía trên ở eta chia b lớn nhất." loading="lazy">
<figcaption>Hình 2. Hai công thức được đo trên 1797 ảnh chữ số viết tay. (a) Nhiễu giảm theo 1/b, đúng như dự đoán. (b) Với cùng lượng tính toán, một mẫu mỗi bước tiến gần nhanh nhất nhưng vẫn nhiễu; batch size 16 ổn định ở mức thấp hơn nhiều; full batch thì hầu như mới bắt đầu. (c) Loss dừng lại cao hơn cực tiểu bao nhiêu chỉ phụ thuộc vào η/b, miễn là bước đủ nhỏ. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: scikit-learn digits (UCI Optical Recognition of Handwritten Digits, Alpaydin và Kaynak 1998, CC BY 4.0). Hình vẽ riêng cho notebook này (đo trên CPU của máy chủ).</span></figcaption>
</figure>

## Lịch learning rate: warmup rồi giảm dần {#learning-rate-schedules-warmup-then-decay}

Quả cầu nhiễu gợi ý công thức kinh điển: lúc đầu dùng $$\eta$$ lớn để đi nhanh khi tín hiệu gradient còn mạnh, về cuối dùng $$\eta$$ nhỏ để thu nhỏ quả cầu. Lý thuyết cho bài toán lồi dùng $$\eta_t \propto 1/t$$ hoặc $$1/\sqrt{t}$$; deep learning dùng những dạng trơn hơn. Phổ biến nhất hiện nay là **warmup tuyến tính rồi giảm theo cosine (cosine decay)**. Với learning rate đỉnh $$\eta_{\max}$$, mức sàn $$\eta_{\min}$$, $$W$$ bước warmup và tổng cộng $$T$$ bước:

$$
\eta_t = \eta_{\max}\,\frac{t}{W} \quad (t < W), \qquad \eta_t = \eta_{\min} + \tfrac12(\eta_{\max} - \eta_{\min})\Big(1 + \cos\Big(\pi\,\frac{t - W}{T - W}\Big)\Big) \quad (t \ge W).
$$

Đường cosine lúc đầu khá phẳng (giảm ít khi mô hình đang tiến nhanh), giảm nhanh nhất ở giữa, rồi phẳng trở lại khi chạm $$\eta_{\min}$$. Ví dụ, Llama 2 dùng 2000 bước warmup và giảm theo cosine xuống 10% learning rate đỉnh.

**Vì sao cần warmup?** Lúc khởi tạo, mạng còn ở rất xa mọi vùng tốt, gradient có thể lớn và độ cong có thể cao. Nhớ lại từ [[Gradient Descent]]: một bước chỉ ổn định khi $$\eta$$ nhỏ hơn khoảng $$2/\lambda_{\max}$$. Learning rate đỉnh vốn ổn về sau có thể làm những bước đầu tiên phân kỳ (loss tăng vọt, hoặc ra NaN). Tăng dần learning rate cho tham số thời gian để đi vào một vùng "êm" hơn trước đã. Với [[Momentum and Adam|Adam]] còn có lý do thứ hai: kích thước bước riêng cho từng tham số được tính từ trung bình trượt của bình phương gradient, mà các ước lượng này rất kém trong những bước đầu.

**Vì sao giảm dần về cuối?** Giảm $$\eta$$ làm quả cầu nhiễu nhỏ lại, nên loss thường giảm rõ rệt trong giai đoạn giảm cuối cùng. Nhận xét này là nền tảng của lịch **warmup-stable-decay** (WSD): giữ $$\eta$$ cố định sau warmup và chỉ giảm trong một giai đoạn ngắn ở cuối. Ưu điểm của nó là linh hoạt: giai đoạn cố định có thể dừng ở bất kỳ thời điểm nào để rẽ nhánh sang giai đoạn giảm, nên một lần chạy dùng được cho nhiều độ dài huấn luyện khác nhau.

<figure class="nb-fig">
<svg viewBox="0 0 600 240" width="600" role="img" aria-label="Learning rate theo bước huấn luyện với warmup cộng giảm theo cosine và với warmup-stable-decay">
<line class="grid" x1="60" y1="40" x2="540" y2="40"/>
<line class="grid" x1="60" y1="120" x2="540" y2="120"/>
<line class="grid" x1="60" y1="184" x2="540" y2="184"/>
<line class="ax" x1="60" y1="200" x2="548" y2="200"/>
<line class="ax" x1="60" y1="200" x2="60" y2="32"/>
<text class="ts" x="54" y="44" text-anchor="end">η_max</text>
<text class="ts" x="54" y="124" text-anchor="end">0.5</text>
<text class="ts" x="54" y="188" text-anchor="end">0.1</text>
<text class="ts tc" x="60" y="214">0</text>
<text class="ts tc" x="252" y="214">400</text>
<text class="ts tc" x="444" y="214">800</text>
<text class="ts tc" x="540" y="214">1000</text>
<line class="cm dash" x1="84" y1="40" x2="84" y2="200"/>
<text class="ts" x="88" y="194">warmup (50 bước)</text>
<path class="c1 thick" d="M60,200 L64.8,168 L69.6,136 L74.4,104 L79.2,72 L84,40 L91.7,40.1 L99.5,40.4 L107.2,40.9 L114.9,41.6 L122.6,42.5 L130.4,43.6 L138.1,44.9 L145.8,46.4 L153.6,48.1 L161.3,50 L169,52 L176.7,54.2 L184.5,56.6 L192.2,59.1 L199.9,61.8 L207.7,64.6 L215.4,67.5 L223.1,70.6 L230.8,73.8 L238.6,77.1 L246.3,80.5 L254,84 L261.8,87.6 L269.5,91.2 L277.2,94.9 L284.9,98.7 L292.7,102.4 L300.4,106.3 L308.1,110.1 L315.9,113.9 L323.6,117.7 L331.3,121.6 L339.1,125.3 L346.8,129.1 L354.5,132.8 L362.2,136.4 L370,140 L377.7,143.5 L385.4,146.9 L393.2,150.2 L400.9,153.4 L408.6,156.5 L416.3,159.4 L424.1,162.2 L431.8,164.9 L439.5,167.4 L447.3,169.8 L455,172 L462.7,174 L470.4,175.9 L478.2,177.6 L485.9,179.1 L493.6,180.4 L501.4,181.5 L509.1,182.4 L516.8,183.1 L524.5,183.6 L532.3,183.9 L540,184"/>
<path class="c2 thick dash" d="M60,200 L84,40 L444,40 L540,184"/>
<text class="t tc" x="300" y="234">bước huấn luyện t (trên T = 1000)</text>
<line class="c1 thick" x1="330" y1="70" x2="354" y2="70"/>
<text class="ts" x="360" y="74">warmup + giảm cosine</text>
<line class="c2 thick dash" x1="330" y1="90" x2="354" y2="90"/>
<text class="ts" x="360" y="94">warmup-stable-decay</text>
<text class="tb tc" x="300" y="22">Learning rate khi huấn luyện (η_min = 0.1 η_max)</text>
</svg>
<figcaption>Hình 3. Hai lịch learning rate thông dụng trên 1000 bước với 50 bước warmup. Lịch cosine (xanh dương) giảm trơn tru từ đỉnh xuống mức sàn; nó giảm được một nửa đúng ở giữa giai đoạn giảm. Lịch warmup-stable-decay (cam) giữ nguyên mức đỉnh và chỉ giảm trong 200 bước cuối, nên cùng một lần chạy có thể dừng lại và cho giảm ở bất kỳ độ dài nào.</figcaption>
</figure>

## Batch size và learning rate đi cùng nhau {#batch-size-and-learning-rate-together}

Vì quả cầu nhiễu phụ thuộc vào $$\eta / b$$, hai siêu tham số này không thể chỉnh độc lập với nhau. Một quy tắc kinh nghiệm phổ biến cho SGD là **linear scaling rule** (quy tắc co giãn tuyến tính): khi batch tăng lên $$k$$ lần, hãy nhân $$\eta$$ lên $$k$$ lần (thường kèm theo warmup). Trực giác như sau: $$k$$ bước nhỏ trên $$k$$ mini-batch khác nhau đi được quãng đường xấp xỉ một bước lớn gấp $$k$$ lần trên batch gộp, miễn là gradient thay đổi ít trong những bước đó. Quy tắc này không còn đúng khi $$b$$ vượt quá batch size tới hạn, hoặc khi $$k\eta$$ vượt ngưỡng ổn định đã nói trong [[Gradient Descent]]. Với Adam, quy tắc kinh nghiệm thường dùng nhẹ tay hơn: chỉ nhân $$\eta$$ với $$\sqrt{k}$$ ([[Hyperparameter Tuning#Batch size and learning rate move together|Hyperparameter Tuning]]). Vì vậy, đổi batch size mà không chỉnh lại $$\eta$$ là một lỗi thường gặp.

Batch lớn quan trọng vì phần cứng: [[Data Parallelism]] chia một mini-batch lớn ra nhiều GPU, mỗi GPU tính gradient trên phần của mình, rồi các gradient được lấy trung bình, đúng bằng ước lượng $$\hat g$$ ở trên. Ý tưởng ước lượng gradient bằng lấy mẫu này cũng là cốt lõi của reinforcement learning (học tăng cường), nơi [[Q-Learning]] và [[Policy Gradients]] ước lượng gradient từ kinh nghiệm được lấy mẫu.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Tại tham số hiện tại, bốn ví dụ huấn luyện có gradient $$-4, 0, 2, 6$$. Gradient đầy đủ, phương sai của ước lượng từ một ví dụ, và độ lệch chuẩn của ước lượng mini-batch với $$b = 4$$ (lấy có hoàn lại) là bao nhiêu?</summary>

Gradient đầy đủ là trung bình, $$4/4 = 1$$. Các độ lệch là $$-5, -1, 1, 5$$, nên $$\sigma^2 = (25 + 1 + 1 + 25)/4 = 13$$. Với $$b = 4$$, phương sai là $$13/4 = 3.25$$, tức độ lệch chuẩn khoảng $$1.8$$, vẫn lớn hơn cả bản thân gradient.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với learning rate cố định, loss của SGD ngừng cải thiện và cứ dao động ở giai đoạn cuối huấn luyện. Vì sao, và có hai cách khắc phục nào?</summary>

Tại điểm cực tiểu, gradient trung bình bằng 0 nhưng gradient của từng ví dụ thì không, nên bước nào cũng vẫn dịch chuyển: SGD rung lắc trong một quả cầu nhiễu có phương sai tỉ lệ với $$\eta/b$$ (xem [Quả cầu nhiễu](#the-noise-ball-why-sgd-never-quite-settles)). Hãy giảm dần learning rate về cuối quá trình huấn luyện, hoặc dùng batch lớn hơn.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">File huấn luyện được sắp xếp theo lớp (toàn mèo, rồi toàn chó), và các mini-batch được lấy theo đúng thứ tự trong file, không xáo trộn. Sai ở đâu?</summary>

Các mini-batch liên tiếp không còn là mẫu ngẫu nhiên, nên mỗi gradient là một ước lượng bị chệch của gradient đầy đủ: một thời gian mô hình chỉ thấy mèo và bị đẩy về phía "mèo", rồi lại chỉ thấy chó. Quá trình huấn luyện dao động mạnh. Hãy xáo trộn dữ liệu ở mỗi epoch.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn chuyển một thiết lập SGD đang chạy tốt từ batch size 256 lên 2048 để dùng thêm GPU, giữ nguyên learning rate. Nên dự đoán điều gì, và người ta thường điều chỉnh thế nào?</summary>

Với cùng $$\eta$$, mỗi bước đi được quãng đường gần như cũ nhưng số bước mỗi epoch ít đi 8 lần, nên tiến độ trên mỗi epoch giảm. Linear scaling rule nhân $$\eta$$ lên 8 lần, thường kèm warmup, và còn đúng chừng nào batch chưa vượt batch size tới hạn và $$8\eta$$ chưa vượt ngưỡng ổn định.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao hầu hết các lần huấn luyện tăng dần learning rate trong những bước đầu thay vì bắt đầu ngay từ giá trị đỉnh?</summary>

Lúc khởi tạo, gradient và độ cong có thể lớn, mà một bước chỉ ổn định khi $$\eta$$ nhỏ hơn khoảng $$2/\lambda_{\max}$$, nên learning rate đỉnh có thể làm những bước đầu phân kỳ. Warmup cho tham số thời gian đi tới một vùng êm hơn trước; với Adam, nó còn cho các trung bình trượt của bình phương gradient thời gian để trở nên đáng tin.

</details>

## Tìm hiểu thêm {#learn-more}

- [CS229 lecture notes](https://cs229.stanford.edu/main_notes.pdf): so sánh batch gradient descent và stochastic gradient descent cho bình phương tối thiểu, trong chương linear regression.
- [Sebastian Ruder, An overview of gradient descent optimization algorithms](https://www.ruder.io/optimizing-gradient-descent/): các phần về batch, stochastic và mini-batch gradient descent, cùng những khó khăn của chúng.
- [Deep Learning book](https://www.deeplearningbook.org/): chương 8 (Optimization for Training Deep Models), các phần về thuật toán mini-batch và SGD.
- [Dive into Deep Learning](https://d2l.ai/): chương Optimization Algorithms, có code SGD và minibatch SGD chạy được.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Nhiễu mini-batch đo trên softmax regression cho 1797 ảnh chữ số của scikit-learn (64 điểm ảnh cộng một hệ số chặn, phạt L2 bằng 0.01). (a) Tại điểm tối ưu W\*, các gradient từng mẫu có tổng phương sai σ² = 2.60. Lấy trung bình trên 400 mini-batch ngẫu nhiên cho mỗi kích thước, sai số bình phương của ĝ bám theo σ²/b với sai lệch vài phần trăm, từ b = 1 đến b = 1797, khi lấy mẫu có hoàn lại; khi không hoàn lại, nó bám theo σ²/b · (N − b)/(N − 1) và bằng đúng 0 với full batch.

(b) Sự đánh đổi trong huấn luyện, cả ba đều với η = 0.2, vẽ theo epoch (cùng lượng tính toán). Một mẫu mỗi bước tiến gần nhanh nhất nhưng sau đó dao động quanh phần loss còn dư cỡ 0.2; b = 16 ổn định quanh 0.01; gradient descent full-batch chỉ đi được 30 bước trong 30 epoch và vẫn còn ở 0.74.

(c) Quả cầu nhiễu: các lần chạy xuất phát tại W\* với η từ 0.05 đến 0.4 và b từ 1 đến 64. Cộng kết quả một chiều theo mọi hướng (mỗi hướng đóng góp a·v/2 = ηs²/(4b) vào loss) dự đoán loss dư ở trạng thái dừng là ησ²/(4b), bất kể độ cong; số đo của cả bốn batch size đều nằm trên đúng một đường đó, sai lệch dưới 13% với mọi lần chạy có η/b ≤ 0.025: ở bậc một, chỉ η/b là quan trọng. Ở bước lớn nhất (η = 0.4, b = 1), loss dư đo được gấp 2.8 lần dự đoán, vì ở đó cả xấp xỉ bước nhỏ lẫn giả định nhiễu không phụ thuộc W đều không còn đúng.

</div>
