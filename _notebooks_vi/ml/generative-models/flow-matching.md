---
title: Flow Matching
updated: 2027-01-01
order: 4
tags: [generative-models, flows]
aliases: [Rectified Flow, Continuous Normalizing Flows]
---

> **Vì sao quan trọng?** [[Diffusion Models]] sinh dữ liệu bằng cách tích phân ngược một quá trình ngẫu nhiên được suy ra rất công phu. Flow matching tạo ra cùng loại mô hình sinh từ một ý tưởng đơn giản hơn: học một trường vận tốc đưa nhiễu tới dữ liệu theo những đường đi do ta chọn, chỉ bằng hồi quy thông thường, rồi lấy mẫu bằng cách giải một phương trình vi phân thường (ODE). Cách làm này có lời giải thích gọn gàng, cho phép chọn đường đi thẳng để cần ít bước lấy mẫu hơn, và là mục tiêu huấn luyện của Stable Diffusion 3 cùng nhiều mô hình ảnh, video và âm thanh mới.

**Cần biết trước:** [[Diffusion Models]] · [[Gaussian Distribution]] · [[Expectation and Variance]] · [[Partial Derivatives and Gradients]] · [[Loss Functions]]<br>**Đọc tiếp:** [[Knowledge Distillation]] · [[Policy Gradients]]
{: .nb-path}

## Sinh dữ liệu bằng cách đi theo một trường vận tốc {#generating-by-following-a-velocity-field}

Hãy hình dung mỗi mẫu nhiễu là một hạt. Một **trường vận tốc (velocity field)** $$v(x, t)$$ cho mỗi hạt ở vị trí $$x$$ và thời điểm $$t$$ biết nên đi theo hướng nào và nhanh đến đâu. Cho các hạt xuất phát tại $$t = 0$$ là các mẫu từ một phân phối đơn giản $$p_0 = \mathcal{N}(0, I)$$, để mỗi hạt đi theo phương trình vi phân thường

$$
\frac{d x_t}{d t} = v(x_t, t)
$$

cho đến $$t = 1$$, rồi xem chúng dừng ở đâu. Nếu trường vận tốc đúng, đám điểm đến sẽ có phân phối giống dữ liệu. Một mô hình như vậy gọi là **continuous normalizing flow** (CNF): một ánh xạ tất định, khả nghịch từ nhiễu sang dữ liệu, được định nghĩa bởi một mạng nơ-ron $$v_\theta$$ và được tính bằng một bộ giải ODE. (Quy ước trong bài này: $$t = 0$$ là nhiễu và $$t = 1$$ là dữ liệu, giống các bài báo về flow matching; bài [[Diffusion Models]] cho thời gian chạy theo chiều ngược lại, và bài báo của Stable Diffusion 3 cũng vậy.)

Dưới đây, 260 hạt nhiễu đi theo một trường như vậy để thành hai nửa vầng trăng, qua 100 bước nhỏ. Chuyện gì xảy ra nếu mỗi hạt chỉ hỏi hướng một lần rồi đi thẳng tới cuối trong một bước?

<figure class="nb-fig">
<div class="nb-widget" data-widget="flow" data-config='{}'></div>
<figcaption>Xanh dương: các hạt xuất phát là nhiễu. Cam: nơi có dữ liệu. Ở đây không có mạng nơ-ron: với dữ liệu đơn giản thế này, ta tính được chính xác trường vận tốc đúng. Bấm nút Cho nhiễu chảy, rồi thử ít bước hơn.</figcaption>
</figure>

Bạn thấy gì?

- Không hạt nào được bảo phải dừng ở đâu. Mỗi hạt chỉ đi theo hướng tại chỗ của nó, và cùng nhau chúng tạo thành hai vầng trăng.
- Hãy bật đường đi lên: chúng uốn cong, vì hướng tốt nhất thay đổi dọc đường.
- Với một bước, mọi hạt đều rơi vào cùng một điểm, trung bình của dữ liệu, nơi hầu như không có dữ liệu. Lúc xuất phát, hạt nào cũng chỉ thấy hướng trung bình.
- Vậy đường cong thì cần nhiều bước. Đó là lý do bài này quan tâm đến các đường thẳng.

**Vì sao trước đây huấn luyện mô hình như vậy rất chậm.** CNF ra đời cùng neural ODE (Chen và cộng sự, 2018) và được huấn luyện bằng ước lượng hợp lý cực đại (maximum likelihood). Muốn vậy, mô hình phải cho biết mỗi mẫu huấn luyện có khả năng xảy ra đến đâu. Để biết điều đó, người ta phải dùng một bộ giải ODE đi theo mẫu đó dọc cả đường đi, và ở mọi bước của bộ giải phải theo dõi đám hạt xung quanh đang bị nén lại hay giãn ra bao nhiêu. Điều đó khiến việc huấn luyện rất chậm, và CNF chỉ được dùng trong phạm vi hẹp.

(Viết bằng ký hiệu, log mật độ dọc theo một quỹ đạo thỏa mãn $$\frac{d}{dt} \log p_t(x_t) = -\nabla \cdot v(x_t, t)$$. Vế phải chứa độ phân kỳ, tức vết của [[Jacobian|ma trận Jacobi]] của $$v$$. Nó dương ở nơi trường đẩy các hạt ra xa nhau, và ở đó mật độ giảm.)

**Flow matching** (Lipman và cộng sự, 2022; rất gần với rectified flow của Liu và cộng sự và stochastic interpolants của Albergo và Vanden-Eijnden, đều năm 2022) loại bỏ hoàn toàn việc mô phỏng khỏi quá trình huấn luyện: trường vận tốc được học bằng hồi quy trên các mẫu, rẻ như huấn luyện bộ đoán nhiễu của diffusion model.

## Đường xác suất và phương trình liên tục {#probability-paths-and-the-continuity-equation}

Khi các hạt di chuyển, phân phối của chúng thay đổi: $$p_0$$ là nhiễu, $$p_t$$ là đám hạt tại thời điểm $$t$$, còn $$p_1$$ phải là phân phối dữ liệu $$q$$. Họ $$(p_t)_{t \in [0,1]}$$ gọi là một **đường xác suất (probability path)**. Một trường $$v$$ **sinh ra** một đường nếu việc di chuyển các hạt theo $$v$$ biến $$p_0$$ thành đúng $$p_t$$ tại mọi $$t$$.

Làm sao kiểm tra một trường có sinh ra một đường hay không? Hãy đếm hạt. Lấy một khoảng nhỏ trên một đường thẳng, và giả sử khối lượng chảy vào ở đầu bên trái với tốc độ 0.3 mỗi đơn vị thời gian và chảy ra ở đầu bên phải với tốc độ 0.1. Khi đó khối lượng bên trong tăng với tốc độ 0.2. Các hạt chỉ được dời chỗ, không tự sinh ra hay mất đi, nên không có gì khác làm nó thay đổi được.

Tốc độ khối lượng đi qua một điểm $$x$$ bằng mật độ nhân vận tốc, $$p v$$. Vậy trong một chiều, quy tắc là $$\partial_t p = -\partial_x (p v)$$: mật độ tại một điểm giảm nếu khối lượng chảy ra bên phải nhiều hơn khối lượng chảy vào từ bên trái. Với số chiều bất kỳ, nó được gọi là **phương trình liên tục (continuity equation)**:

$$
\frac{\partial p_t(x)}{\partial t} + \nabla \cdot \big( p_t(x) \, v(x, t) \big) = 0 .
$$

Bài này chỉ dùng nó một lần, trong phần chứng minh đóng lại ở dưới.

## Mục tiêu flow matching {#the-flow-matching-objective}

Nếu ta biết một trường $$u_t(x)$$ sinh ra một đường từ nhiễu tới dữ liệu, ta có thể khớp mạng nơ-ron với nó:

$$
L_{\text{FM}}(\theta) = \mathbb{E}_{t \sim U[0,1]} \; \mathbb{E}_{x \sim p_t} \Big[ \big\lVert v_\theta(x, t) - u_t(x) \big\rVert^2 \Big] .
$$

Nhưng ta không biết: $$u_t$$ phụ thuộc vào toàn bộ phân phối dữ liệu chưa biết. Cách giải quyết là ghép đường xác suất từ nhiều mảnh đơn giản.

### Đường có điều kiện {#conditional-paths}

Cố định một điểm dữ liệu $$x_1$$ và chọn một đường đơn giản từ nhiễu tới điểm đó. Lựa chọn phổ biến nhất là đường thẳng: rút $$x_0 \sim \mathcal{N}(0, I)$$ và đặt

$$
x_t = (1 - t) \, x_0 + t \, x_1 .
$$

Tại thời điểm $$t$$, điểm này có phân phối Gauss, $$p_t(x \mid x_1) = \mathcal{N}\big( t x_1, (1 - t)^2 I \big)$$, trượt dần từ phân phối Gauss chuẩn tại $$t = 0$$ tới một đỉnh nhọn tại $$x_1$$ khi $$t = 1$$. Ví dụ, lấy nhiễu $$x_0 = -1$$ và điểm dữ liệu $$x_1 = 3$$. Tại $$t = 0.25$$, hạt ở vị trí $$0.75 \cdot (-1) + 0.25 \cdot 3 = 0$$. Nó đi quãng đường $$3 - (-1) = 4$$ trong một đơn vị thời gian, nên vận tốc của nó là 4 trên suốt đường đi. Tổng quát, vận tốc là hằng số,

$$
\frac{d x_t}{d t} = x_1 - x_0 .
$$

Một trường phải cho vận tốc chỉ từ vị trí $$x$$, không cần biết $$x_0$$. Vì vậy ta thay $$x_0 = (x - t x_1)/(1 - t)$$:

$$
u_t(x \mid x_1) = x_1 - \frac{x - t x_1}{1 - t} = \frac{x_1 - x}{1 - t} :
$$

hướng từ chỗ bạn đang đứng về phía $$x_1$$, với tốc độ vừa đủ để đến nơi đúng lúc $$t = 1$$. Trong ví dụ, tại vị trí 0 và $$t = 0.25$$, công thức này lại cho $$(3 - 0)/0.75 = 4$$. (Lipman và cộng sự giữ lại một độ rộng cuối rất nhỏ $$\sigma_{\min}$$, $$x_t = t x_1 + (1 - (1 - \sigma_{\min}) t) \, x_0$$; với $$\sigma_{\min} = 0$$ thì đó chính là đường thẳng ở trên, đường của rectified flow.)

### Đường và trường biên {#the-marginal-path-and-field}

Lấy trung bình các đường có điều kiện trên toàn bộ dữ liệu, ta được **đường biên (marginal path)**

$$
p_t(x) = \int p_t(x \mid x_1) \, q(x_1) \, dx_1 ,
$$

là nhiễu tại $$t = 0$$ và là phân phối dữ liệu tại $$t = 1$$, đúng như ta muốn. Vậy trường nào sinh ra nó?

Xét dữ liệu chỉ có hai điểm, $$-2$$ và $$+2$$, khả năng như nhau. Một hạt đang ở $$x = 0.25$$ tại thời điểm $$t = 0.5$$. Nếu nó đang đi tới $$+2$$, vận tốc của nó là $$(2 - 0.25)/0.5 = 3.5$$. Nếu nó đang đi tới $$-2$$, vận tốc là $$(-2 - 0.25)/0.5 = -4.5$$. Trường chỉ cho được một vận tốc tại chỗ này, và phỏng đoán tự nhiên là lấy trung bình, có trọng số theo khả năng của từng đích đến. Ở đây $$+2$$ có xác suất 0.88 và $$-2$$ có xác suất 0.12 ([ví dụ một chiều](#a-one-dimensional-example) ở dưới cho thấy cách tính), và trung bình có trọng số vào khoảng 2.55.

Với dữ liệu bất kỳ, cũng trung bình đó được viết là

$$
u_t(x) = \int u_t(x \mid x_1) \, \frac{p_t(x \mid x_1) \, q(x_1)}{p_t(x)} \, dx_1 = \mathbb{E}\big[ u_t(x \mid x_1) \;\big\vert\; x_t = x \big] .
$$

Phỏng đoán này đúng: trường trung bình này đưa nhiễu tới dữ liệu. Ta vẫn chưa tính được nó, vì nó lấy trung bình trên toàn bộ dữ liệu. Nhưng nó là trung bình của những mảnh đơn giản, mà trung bình chính là thứ hồi quy học được.

<details class="nb-more" markdown="1">
<summary markdown="span">Chứng minh bằng phương trình liên tục</summary>

Mỗi cặp có điều kiện thỏa mãn phương trình liên tục của riêng nó, $$\partial_t p_t(x \mid x_1) = -\nabla \cdot \big( p_t(x \mid x_1) \, u_t(x \mid x_1) \big)$$. Khi đó, từng bước một,

$$
\partial_t p_t(x) = \int \partial_t p_t(x \mid x_1) \, q(x_1) \, dx_1
$$

$$
= -\int \nabla \cdot \big( p_t(x \mid x_1) \, u_t(x \mid x_1) \big) \, q(x_1) \, dx_1
$$

$$
= -\nabla \cdot \int p_t(x \mid x_1) \, u_t(x \mid x_1) \, q(x_1) \, dx_1
$$

$$
= -\nabla \cdot \big( p_t(x) \, u_t(x) \big),
$$

trong đó dòng cuối dùng định nghĩa của $$u_t$$ (nhân cả hai vế của định nghĩa với $$p_t(x)$$). Vậy $$u_t$$ sinh ra đường biên. Nó vẫn không tính được, vì đó là một trung bình hậu nghiệm trên dữ liệu, nhưng giờ nó đã được viết thành kỳ vọng của một thứ đơn giản.

</details>

### Vì sao loss có điều kiện cho cùng gradient {#why-the-conditional-loss-has-the-same-gradient}

Ta muốn mạng học vận tốc trung bình $$u_t(x)$$, thứ mà ta không tính được. Điều ta làm được là rút ngẫu nhiên một điểm dữ liệu $$x_1$$ và tính vận tốc hướng tới nó. Vậy hãy dùng nó làm mục tiêu. Đó là loss **conditional flow matching**:

$$
L_{\text{CFM}}(\theta) = \mathbb{E}_{t, \; x_1 \sim q, \; x \sim p_t(\cdot \mid x_1)} \Big[ \big\lVert v_\theta(x, t) - u_t(x \mid x_1) \big\rVert^2 \Big] .
$$

Thoạt nhìn, đây có vẻ là mục tiêu sai, vì cùng một điểm có thể nhận những đáp án khác nhau. Tại $$x = 0.25$$ và $$t = 0.5$$ trong ví dụ ở trên, mạng được bảo là 3.5 trong 88% trường hợp và −4.5 trong 12% còn lại. Nhưng mạng phải đưa ra một câu trả lời duy nhất cho điểm đó, và câu trả lời có sai số bình phương nhỏ nhất là trung bình của các mục tiêu ([[Loss Functions]], [[Expectation and Variance]]). Trung bình đó là 2.55, đúng bằng $$u_t(x)$$ mà ta muốn.

Phát biểu tổng quát là $$L_{\text{CFM}}$$ chỉ khác $$L_{\text{FM}}$$ một hằng số không phụ thuộc $$\theta$$. Hằng số thì không có độ dốc, nên huấn luyện bằng loss nào cũng cho cùng một gradient.

<details class="nb-more" markdown="1">
<summary markdown="span">Chứng minh, từng số hạng một</summary>

Khẳng định: $$L_{\text{FM}}$$ và $$L_{\text{CFM}}$$ chỉ khác nhau một hằng số không phụ thuộc $$\theta$$, nên chúng có cùng gradient. Khai triển cả hai bình phương. Viết $$v = v_\theta(x, t)$$.

**Số hạng của mô hình.** Số hạng $$\lVert v \rVert^2$$: trong $$L_{\text{FM}}$$ nó được lấy trung bình theo $$x \sim p_t$$; trong $$L_{\text{CFM}}$$ thì theo $$x_1 \sim q$$ rồi $$x \sim p_t(\cdot \mid x_1)$$, và đây cũng chính là cùng một phân phối của $$x$$. Bằng nhau.

**Số hạng chéo.** Trong $$L_{\text{FM}}$$, dùng định nghĩa của $$u_t$$:

$$
\mathbb{E}_{x \sim p_t} \big[ v^\top u_t(x) \big] = \int p_t(x) \, v^\top \! \int u_t(x \mid x_1) \frac{p_t(x \mid x_1) \, q(x_1)}{p_t(x)} \, dx_1 \, dx
$$

$$
= \iint v^\top u_t(x \mid x_1) \, p_t(x \mid x_1) \, q(x_1) \, dx_1 \, dx = \mathbb{E}_{x_1, \, x} \big[ v^\top u_t(x \mid x_1) \big],
$$

chính là số hạng chéo của $$L_{\text{CFM}}$$. Bằng nhau.

**Phần còn lại.** Các số hạng còn lại, $$\lVert u_t(x) \rVert^2$$ và $$\lVert u_t(x \mid x_1) \rVert^2$$, không chứa $$\theta$$.

</details>

Do đó $$\nabla_\theta L_{\text{FM}} = \nabla_\theta L_{\text{CFM}}$$. Cùng lập luận này cũng lý giải loss đoán nhiễu của diffusion model.

## Công thức huấn luyện {#the-training-recipe}

Với đường thẳng, mục tiêu CFM dọc theo đường đơn giản là $$x_1 - x_0$$. Một bước huấn luyện:

1. lấy mẫu dữ liệu $$x_1 \sim q$$, nhiễu $$x_0 \sim \mathcal{N}(0, I)$$ và một thời điểm $$t \in [0, 1]$$;
2. tạo $$x_t = (1 - t) \, x_0 + t \, x_1$$;
3. cập nhật một bước gradient trên $$\big\lVert v_\theta(x_t, t) - (x_1 - x_0) \big\rVert^2$$.

Thuật toán kết thúc ở đây. Nó không cần lịch nhiễu, không cần ELBO và không cần mô phỏng. Kiến trúc mạng giống hệt những gì một diffusion model dùng (một U-Net hoặc một Transformer trên các patch latent), và cách đưa điều kiện (conditioning) lẫn classifier-free guidance vẫn dùng y như cũ, chỉ là áp lên vận tốc thay vì lên nhiễu dự đoán. Stable Diffusion 3 (Esser và cộng sự, 2024) huấn luyện với mục tiêu rectified flow này, và lấy mẫu $$t$$ từ một phân phối dồn nhiều trọng số hơn vào các thời điểm ở giữa, nơi việc dự đoán khó nhất, thay vì lấy mẫu đều.

## Một ví dụ một chiều {#a-one-dimensional-example}

Giả sử dữ liệu chỉ gồm hai điểm, $$x_1 = -2$$ hoặc $$x_1 = +2$$, mỗi điểm với xác suất $$\tfrac12$$, và dùng đường thẳng. Ở đây ta tính chính xác được trường biên.

**Phân phối hậu nghiệm.** Khi biết $$x_1 = m$$, hạt tại thời điểm $$t$$ có phân phối $$\mathcal{N}(t m, (1-t)^2)$$. Log của tỉ số hai likelihood tại vị trí $$x$$ là

$$
\frac{(x + 2t)^2 - (x - 2t)^2}{2 (1 - t)^2} = \frac{8 x t}{2 (1 - t)^2} = \frac{4 x t}{(1 - t)^2},
$$

nên $$P(x_1 = 2 \mid x_t = x)$$ là hàm sigmoid của đại lượng này, và kỳ vọng hậu nghiệm là

$$
\hat{x}_1(x, t) = \mathbb{E}[x_1 \mid x_t = x] = 2 \tanh\!\Big( \frac{2 x t}{(1 - t)^2} \Big)
$$

(dùng $$2 \sigma(z) - 1 = \tanh(z/2)$$; xem [[Logistic Regression]]).

**Trường vận tốc.** Lấy trung bình $$u_t(x \mid x_1) = (x_1 - x)/(1 - t)$$ theo phân phối hậu nghiệm,

$$
u_t(x) = \frac{\hat{x}_1(x, t) - x}{1 - t} .
$$

Tại mọi điểm, trường vận tốc nhắm tới đích là kỳ vọng hậu nghiệm. Lúc đầu ($$t$$ nhỏ), phân phối hậu nghiệm còn lưỡng lự và $$\hat{x}_1 \approx 0$$; khi $$t$$ tăng, hàm tanh dốc dần lên và mỗi hạt dứt khoát chọn điểm gần hơn.

<figure class="nb-fig">
<svg viewBox="0 0 560 320" width="560" role="img" aria-label="Flow matching trên một bài toán một chiều đơn giản: các đường có điều kiện thẳng từ nhiễu Gauss tới hai điểm dữ liệu cắt nhau, còn các quỹ đạo ODE đã học thì uốn cong và không bao giờ cắt nhau">
<line class="ax" x1="70" y1="270" x2="430" y2="270"/>
<line class="ax" x1="70" y1="30" x2="70" y2="270"/>
<line class="grid" x1="70" y1="230.0" x2="430" y2="230.0"/><text class="ts" x="62" y="234.0" text-anchor="end">−2</text>
<line class="grid" x1="70" y1="150.0" x2="430" y2="150.0"/><text class="ts" x="62" y="154.0" text-anchor="end">0</text>
<line class="grid" x1="70" y1="70.0" x2="430" y2="70.0"/><text class="ts" x="62" y="74.0" text-anchor="end">2</text>
<text class="ts tc" x="70.0" y="286">t = 0</text>
<text class="ts tc" x="250.0" y="286">t = 0.5</text>
<text class="ts tc" x="430.0" y="286">t = 1</text>
<text class="ts" x="62" y="20" text-anchor="end">x</text>
<line class="cm dash" x1="70.0" y1="126.0" x2="430.0" y2="230.0"/>
<line class="cm dash" x1="70.0" y1="174.0" x2="430.0" y2="70.0"/>
<line class="cm dash" x1="70.0" y1="102.0" x2="430.0" y2="230.0"/>
<line class="cm dash" x1="70.0" y1="198.0" x2="430.0" y2="70.0"/>
<line class="cm dash" x1="70.0" y1="142.0" x2="430.0" y2="70.0"/>
<line class="cm dash" x1="70.0" y1="158.0" x2="430.0" y2="230.0"/>
<path class="c1 thick" d="M70.0,230.0 L83.3,227.3 L96.6,225.0 L110.0,223.3 L123.3,222.1 L136.6,221.4 L149.9,221.1 L163.2,221.1 L176.5,221.4 L189.9,221.8 L203.2,222.2 L216.5,222.7 L229.8,223.1 L243.1,223.6 L256.6,224.0 L270.0,224.5 L283.3,224.9 L296.6,225.4 L309.9,225.9 L323.2,226.3 L336.6,226.8 L349.9,227.2 L363.2,227.7 L376.5,228.2 L389.8,228.6 L403.1,229.1 L416.5,229.5 L430.0,230.0"/>
<path class="c1 thick" d="M70.0,198.0 L83.3,196.4 L96.6,195.0 L110.0,194.0 L123.3,193.4 L136.6,193.1 L149.9,193.4 L163.2,194.0 L176.5,195.2 L189.9,196.6 L203.2,198.3 L216.5,200.1 L229.8,201.9 L243.1,203.8 L256.6,205.7 L270.0,207.6 L283.3,209.4 L296.6,211.3 L309.9,213.2 L323.2,215.0 L336.6,216.9 L349.9,218.8 L363.2,220.6 L376.5,222.5 L389.8,224.4 L403.1,226.2 L416.5,228.1 L430.0,230.0"/>
<path class="c1 thick" d="M70.0,174.0 L83.3,173.2 L96.6,172.5 L110.0,172.0 L123.3,171.7 L136.6,171.7 L149.9,171.9 L163.2,172.5 L176.5,173.6 L189.9,175.1 L203.2,177.3 L216.5,179.9 L229.8,182.9 L243.1,186.0 L256.6,189.1 L270.0,192.3 L283.3,195.4 L296.6,198.5 L309.9,201.7 L323.2,204.8 L336.6,208.0 L349.9,211.1 L363.2,214.2 L376.5,217.4 L389.8,220.5 L403.1,223.7 L416.5,226.8 L430.0,230.0"/>
<path class="c1 thick" d="M70.0,158.0 L83.3,157.7 L96.6,157.5 L110.0,157.3 L123.3,157.2 L136.6,157.2 L149.9,157.3 L163.2,157.6 L176.5,158.0 L189.9,158.7 L203.2,159.9 L216.5,161.7 L229.8,164.4 L243.1,168.0 L256.6,172.2 L270.0,176.6 L283.3,181.1 L296.6,185.5 L309.9,190.0 L323.2,194.4 L336.6,198.8 L349.9,203.3 L363.2,207.7 L376.5,212.2 L389.8,216.6 L403.1,221.0 L416.5,225.5 L430.0,230.0"/>
<path class="c1 thick" d="M70.0,142.0 L83.3,142.3 L96.6,142.5 L110.0,142.7 L123.3,142.8 L136.6,142.8 L149.9,142.7 L163.2,142.4 L176.5,142.0 L189.9,141.3 L203.2,140.1 L216.5,138.3 L229.8,135.6 L243.1,132.0 L256.6,127.8 L270.0,123.4 L283.3,118.9 L296.6,114.5 L309.9,110.0 L323.2,105.6 L336.6,101.2 L349.9,96.7 L363.2,92.3 L376.5,87.8 L389.8,83.4 L403.1,79.0 L416.5,74.5 L430.0,70.0"/>
<path class="c1 thick" d="M70.0,126.0 L83.3,126.8 L96.6,127.5 L110.0,128.0 L123.3,128.3 L136.6,128.3 L149.9,128.1 L163.2,127.5 L176.5,126.4 L189.9,124.9 L203.2,122.7 L216.5,120.1 L229.8,117.1 L243.1,114.0 L256.6,110.9 L270.0,107.7 L283.3,104.6 L296.6,101.5 L309.9,98.3 L323.2,95.2 L336.6,92.0 L349.9,88.9 L363.2,85.8 L376.5,82.6 L389.8,79.5 L403.1,76.3 L416.5,73.2 L430.0,70.0"/>
<path class="c1 thick" d="M70.0,102.0 L83.3,103.6 L96.6,105.0 L110.0,106.0 L123.3,106.6 L136.6,106.9 L149.9,106.6 L163.2,106.0 L176.5,104.8 L189.9,103.4 L203.2,101.7 L216.5,99.9 L229.8,98.1 L243.1,96.2 L256.6,94.3 L270.0,92.4 L283.3,90.6 L296.6,88.7 L309.9,86.8 L323.2,85.0 L336.6,83.1 L349.9,81.2 L363.2,79.4 L376.5,77.5 L389.8,75.6 L403.1,73.8 L416.5,71.9 L430.0,70.0"/>
<path class="c1 thick" d="M70.0,70.0 L83.3,72.7 L96.6,75.0 L110.0,76.7 L123.3,77.9 L136.6,78.6 L149.9,78.9 L163.2,78.9 L176.5,78.6 L189.9,78.2 L203.2,77.8 L216.5,77.3 L229.8,76.9 L243.1,76.4 L256.6,76.0 L270.0,75.5 L283.3,75.1 L296.6,74.6 L309.9,74.1 L323.2,73.7 L336.6,73.2 L349.9,72.8 L363.2,72.3 L376.5,71.8 L389.8,71.4 L403.1,70.9 L416.5,70.5 L430.0,70.0"/>
<polyline class="c2 thick" fill="none" points="70.0,130.0 250.0,140.0 430.0,89.1"/>
<circle class="f2" cx="70.0" cy="130.0" r="4"/>
<circle class="f2" cx="250.0" cy="140.0" r="4"/>
<circle class="f2" cx="430.0" cy="89.1" r="4"/>
<line class="c1 thick" x1="445" y1="140" x2="470" y2="140"/><text class="ts" x="476" y="144">đường ODE</text>
<line class="cm dash" x1="445" y1="162" x2="470" y2="162"/><text class="ts" x="476" y="166">có điều kiện</text><text class="ts" x="476" y="178">x₀→x₁</text>
<line class="c2 thick" x1="445" y1="200" x2="470" y2="200"/><text class="ts" x="476" y="204">Euler, 2 bước</text>
<text class="ts" x="445" y="74.0">dữ liệu x₁ = +2</text>
<text class="ts" x="445" y="234.0">dữ liệu x₁ = −2</text>
<text class="ts tc" x="70.0" y="300">nhiễu</text><text class="ts tc" x="430.0" y="300">dữ liệu</text>
</svg>
<figcaption>Hình 1. Nhiễu x₀ ~ N(0, 1) (trái) được đưa tới hai điểm dữ liệu ±2 (phải) theo đường thẳng. Nét đứt: các đường có điều kiện, là những đoạn thẳng cắt nhau. Xanh dương: quỹ đạo của trường biên đã học, tính chính xác cho ví dụ đơn giản này; chúng uốn cong và không bao giờ cắt nhau, nên mỗi giá trị nhiễu chỉ có một đích đến. Cam: hai bước Euler từ x₀ = 0.5 dừng ở 1.52, chưa tới 2.</figcaption>
</figure>

Hình 1 cho thấy điểm mấu chốt về mặt hình học. Các đường **có điều kiện** thì thẳng nhưng cắt nhau: nhiễu tại $$x_0 = 0.6$$ có thể được ghép cặp với $$-2$$, còn nhiễu tại $$-0.6$$ với $$+2$$. Các quỹ đạo **biên** thì không thể cắt nhau, vì một ODE chỉ gán cho mỗi điểm một vận tốc; ở chỗ các đường có điều kiện cắt nhau, trường vận tốc lấy trung bình chúng và quỹ đạo bị uốn cong. Nhiễu lớn hơn 0 đi tới $$+2$$, nhiễu nhỏ hơn 0 đi tới $$-2$$, và mỗi nửa của phân phối Gauss bị ép dồn vào điểm của nó.

**Lấy mẫu với ít bước.** Tích phân từ $$x_0 = 0.5$$ với các bước Euler $$x \leftarrow x + h \, u_t(x)$$.

- Một bước ($$h = 1$$): tại $$t = 0$$, $$\hat{x}_1 = 0$$, nên $$u_0(0.5) = -0.5$$ và $$x_1 = 0.5 - 0.5 = 0$$. Mọi điểm xuất phát đều rơi vào $$0$$, tức *trung bình* của dữ liệu, vốn chẳng phải điểm dữ liệu nào cả. Đây là lỗi chung của mọi mô hình kiểu này khi chỉ lấy mẫu một bước: vận tốc đầu tiên chỉ về giá trị trung bình, mà với ảnh thì đó là một ảnh nhòe.
- Hai bước ($$h = 0.5$$): trước hết $$x = 0.5 + 0.5 \cdot (-0.5) = 0.25$$ tại $$t = 0.5$$. Ở đó $$\hat{x}_1 = 2 \tanh(2 \cdot 0.25 \cdot 0.5 / 0.25) = 2 \tanh(1) = 1.523$$, nên $$u = (1.523 - 0.25)/0.5 = 2.546$$ và $$x = 0.25 + 0.5 \cdot 2.546 = 1.523$$.
- Bốn bước: 2.000 (làm tròn đến ba chữ số thập phân), trùng với nghiệm chính xác của ODE.

Để ý rằng bước Euler cuối cùng luôn rơi đúng vào $$\hat{x}_1$$ tính tại thời điểm cuối cùng mà bộ giải đi qua: một bước dài $$1 - t$$ theo hướng $$(\hat{x}_1 - x)/(1 - t)$$ nhảy thẳng tới đích đã dự đoán. Lấy mẫu là lặp lại: "đoán đích đến, đi một đoạn, rồi đoán lại".

## Đường thẳng và ít bước hơn {#straight-paths-and-fewer-steps}

Sai số của phương pháp Euler đến hoàn toàn từ độ cong. Nếu mọi quỹ đạo biên đều là đường thẳng đi với tốc độ không đổi, một bước Euler sẽ chính xác tuyệt đối, và mô hình có thể sinh dữ liệu chỉ với một lần chạy mạng. Đường thẳng có điều kiện làm cho các quỹ đạo *có điều kiện* thẳng, nhưng như ví dụ đã cho thấy, các quỹ đạo biên bị cong ở bất cứ đâu các đường có điều kiện cắt nhau. Có hai ý tưởng giúp giảm số chỗ cắt nhau.

**Reflow** (rectified flow, Liu và cộng sự). Huấn luyện một flow, rồi lấy mẫu nhiều cặp $$(x_0, \Phi(x_0))$$, trong đó $$\Phi$$ là ánh xạ ODE đã huấn luyện từ nhiễu sang dữ liệu. Các cặp này đến từ những quỹ đạo không cắt nhau, nên các đoạn thẳng nối chúng cắt nhau ít hơn hẳn so với các cặp ngẫu nhiên. Huấn luyện lại trên các cặp này với cùng loss đường thẳng. Flow mới có quỹ đạo thẳng hơn, và lặp lại quy trình sẽ làm nó thẳng hơn nữa; Liu và cộng sự chứng minh rằng reflow không bao giờ làm tăng chi phí vận chuyển, với bất kỳ hàm chi phí lồi nào. Sau đó, một flow đã được làm thẳng có thể được distill thành một mô hình sinh một bước ([[Knowledge Distillation]]).

<figure class="nb-fig">
<img src="/assets/img/notebook/flow-matching-rectified-flow.png" alt="Bốn ô quỹ đạo giữa hai cụm nhiễu màu tím bên trái và hai cụm dữ liệu màu đỏ bên phải, kèm một hình phác nhỏ và chú giải. (a) Các đoạn thẳng nét đứt nối các cặp ngẫu nhiên cắt nhau thành hình chữ X. (b) Các quỹ đạo rectified flow nét liền uốn tránh chỗ giao nhau, trên tới trên và dưới tới dưới. Một hình phác cho thấy hai mũi tên cắt nhau được nối lại tại giao điểm. (c) Các đoạn thẳng nét đứt nối các cặp mới chạy ngang, không cắt nhau. (d) Các quỹ đạo nét liền của flow huấn luyện lại thẳng và nằm ngang." width="680" loading="lazy">
<figcaption>Hình 2. Làm cho đường đi thẳng ra ("reflow"), từ nhiễu (tím) đến dữ liệu (đỏ). (a) Các đoạn thẳng nối những cặp ngẫu nhiên cắt nhau. (b) Flow không thể cắt nhau, nên đường đi của nó uốn cong. (c) Ghép mỗi điểm nhiễu với nơi mà flow đã đưa nó tới thì các đoạn thẳng không còn cắt nhau. (d) Flow được huấn luyện lại trên các cặp này là thẳng, nên một bước là đủ. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Nguồn: Liu, Gong và Liu (2022), <a href="https://arxiv.org/abs/2209.03003">Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow</a>, Fig. 2.</span></figcaption>
</figure>

**Ghép cặp tốt hơn.** Thay vì ghép mỗi điểm dữ liệu với một nhiễu độc lập, hãy ghép chúng trong từng minibatch bằng cách giải một bài toán gán nhỏ theo vận chuyển tối ưu (optimal transport), tức ghép mỗi mẫu nhiễu với một điểm dữ liệu ở gần. Các cặp gần nhau cho những đoạn thẳng ngắn hơn, ít cắt nhau hơn, và đường biên thẳng hơn ngay từ đầu.

**Học các bước dài.** Ý tưởng thứ ba để nguyên các quỹ đạo cong và đổi thứ mà mạng dự đoán. *Vận tốc trung bình* giữa hai thời điểm $$t$$ và $$s$$ là độ dời chia cho thời gian đi, $$(x_s - x_t)/(s - t)$$; chỉ một bước với vận tốc này là rơi đúng vào quỹ đạo, dù quỹ đạo cong đến đâu. Trong ví dụ ở trên, quỹ đạo chính xác từ $$x_0 = 0.5$$ kết thúc ở 2, nên vận tốc trung bình của nó trên $$[0, 1]$$ là 1.5, dù vận tốc tại $$t = 0$$ là −0.5. MeanFlow (Geng và cộng sự, 2025) huấn luyện một mạng dự đoán vận tốc trung bình này cho mọi cặp thời điểm mà không cần một mô hình thầy (teacher) đã huấn luyện sẵn. Consistency model (Song và cộng sự, 2023), ánh xạ mọi điểm trên một quỹ đạo tới điểm cuối của nó, và shortcut model (Frans và cộng sự, 2024), nhận độ dài bước làm đầu vào, là những họ hàng gần. Tất cả đều sinh được dữ liệu chỉ với một hoặc vài lần chạy mạng.

Trong thực tế, các mô hình ảnh huấn luyện với đường thẳng lấy mẫu tốt trong khoảng 20 đến 50 bước giải, so với 1,000 bước của bộ lấy mẫu DDPM ban đầu; các bộ giải bậc cao hơn như phương pháp Heun (hai lần chạy mạng mỗi bước, chính xác bậc hai) chấp nhận tốn thêm lần chạy mạng mỗi bước để đổi lấy ít bước hơn.

## Liên hệ với diffusion {#relation-to-diffusion}

Flow matching dùng được với bất kỳ đường có điều kiện nào, không chỉ đường thẳng. **Đường Gauss** tổng quát là

$$
x_t = \alpha_t \, x_1 + \sigma_t \, x_0, \qquad x_0 \sim \mathcal{N}(0, I),
$$

với $$\alpha_0 = 0, \sigma_0 = 1$$ (nhiễu) và $$\alpha_1 = 1, \sigma_1 \approx 0$$ (dữ liệu). Ở đây $$\alpha_t$$ là trọng số của dữ liệu và $$\sigma_t$$ là trọng số của nhiễu. (Vậy $$\alpha_t$$ ứng với $$\sqrt{\bar{\alpha}_t}$$ theo ký hiệu của [[Diffusion Models]], không phải $$1 - \beta_t$$.) Mục tiêu vận tốc có điều kiện là đạo hàm theo thời gian, $$\dot{\alpha}_t x_1 + \dot{\sigma}_t x_0$$.

Hai cách chọn trọng số cho ra hai họ:

- **Đường thẳng:** $$\alpha_t = t$$ và $$\sigma_t = 1 - t$$. Các trọng số có tổng bằng 1.
- **Đường của DDPM:** $$\alpha_t^2 + \sigma_t^2 = 1$$ (đảo chiều thời gian và tham số hóa lại). *Bình phương* các trọng số có tổng bằng 1, nhờ đó phương sai được giữ cố định, nên nó được gọi là bảo toàn phương sai (variance-preserving). Flow matching trên đường này cho lại ODE probability-flow tất định của diffusion model.

Vậy diffusion model và mô hình flow matching là cùng một loại đối tượng, một ODE giữa nhiễu và dữ liệu với các đường có điều kiện dạng Gauss. Chúng khác nhau ở đường đi (cong và bảo toàn phương sai, so với thẳng) và ở cách bài toán hồi quy được đánh trọng số theo thời gian.

<figure class="nb-fig">
<img src="/assets/img/notebook/flow-matching-diffusion-vs-ot-paths.png" alt="Hai ô vuông, mỗi ô có một vùng tô bóng thể hiện phân phối nhiễu, một hình vuông đen ở tâm và một chấm đen là một điểm dữ liệu. Bên trái, 'Diffusion': bảy đường màu từ các mẫu nhiễu khác nhau cong dần về phía chấm đen, vài đường vòng vượt qua nó rồi quay lại. Bên phải, 'OT': bảy đoạn thẳng màu đi từ cùng các điểm xuất phát tới chấm đen." width="480" loading="lazy">
<figcaption>Hình 3. Các đường có điều kiện từ một số mẫu nhiễu tới một điểm dữ liệu (chấm đen); vùng tô bóng là phân phối nhiễu. Trái: trên đường diffusion (bảo toàn phương sai), các quỹ đạo uốn cong và một số đi quá đích rồi mới quay lại. Phải: trên đường thẳng (vận chuyển tối ưu), mỗi mẫu đi theo một đường thẳng với tốc độ không đổi.
<span class="nb-credit">Nguồn: Lipman et al. (2022), <a href="https://arxiv.org/abs/2210.02747">Flow Matching for Generative Modeling</a>, Fig. 3.</span></figcaption>
</figure>

### Chuyển đổi giữa các kiểu dự đoán {#converting-between-predictions}

Trên đường thẳng, khi đã biết $$x_t$$ thì vận tốc, nhiễu và dữ liệu sạch xác định lẫn nhau. Từ $$x_t = t x_1 + (1 - t) x_0$$ và $$v = x_1 - x_0$$:

$$
\hat{x}_1 = x_t + (1 - t) \, v, \qquad \hat{x}_0 = x_t - t \, v .
$$

(Kiểm tra: $$x_t + (1 - t)(x_1 - x_0) = t x_1 + (1 - t) x_0 + (1 - t) x_1 - (1 - t) x_0 = x_1$$.) Vậy một mạng đoán vận tốc cũng là một bộ khử nhiễu ($$\hat{x}_1$$) và một bộ đoán nhiễu ($$\hat{x}_0$$, chính là $$\epsilon$$ trong diffusion model). Các loss chỉ khác nhau ở trọng số: vì $$\hat{x}_0 - x_0 = -t \, (v_\theta - v)$$, sai số vận tốc bằng sai số đoán nhiễu chia cho $$t$$,

$$
\lVert v_\theta - v \rVert^2 = \frac{1}{t^2} \lVert \hat{x}_0 - x_0 \rVert^2 = \frac{1}{(1 - t)^2} \lVert \hat{x}_1 - x_1 \rVert^2 .
$$

### Euler trên đường thẳng chính là DDIM {#euler-on-the-linear-path-is-ddim}

Thực hiện một bước Euler từ $$t$$ tới một thời điểm sau đó $$s$$, với vận tốc của mạng $$v = \hat{x}_1 - \hat{x}_0$$. Dùng $$x_t = t \hat{x}_1 + (1 - t) \hat{x}_0$$ (đúng theo các định nghĩa ở trên),

$$
x_s = x_t + (s - t) \, v
$$

$$
= t \hat{x}_1 + (1 - t) \hat{x}_0 + (s - t)(\hat{x}_1 - \hat{x}_0)
$$

$$
= s \, \hat{x}_1 + (1 - s) \, \hat{x}_0 .
$$

Bước Euler đoán mẫu sạch và nhiễu, rồi trộn chúng lại ở mức nhiễu mới với *cùng* phần nhiễu đó. Đây đúng là bước cập nhật DDIM tất định trong [[Diffusion Models]], viết cho đường thẳng. Việc DDIM cho chất lượng tốt đáng ngạc nhiên với ít bước, thực chất là nhờ nó chính là phép tích phân Euler của một flow, và đường càng thẳng thì phép tích phân đó càng chính xác.

## Likelihood và các ứng dụng khác {#likelihoods-and-other-uses}

Vì bộ lấy mẫu là một ODE khả nghịch, mô hình flow matching cũng cho log-likelihood chính xác thông qua công thức đổi biến ở trên (tích phân độ phân kỳ của $$v_\theta$$ dọc theo quỹ đạo). GAN không làm được điều này, còn diffusion model chỉ làm được thông qua ODE probability flow của nó. Khung lý thuyết này cũng không đòi hỏi nhiễu Gauss tại $$t = 0$$: phân phối nguồn nào và cách ghép cặp nào với dữ liệu cũng được, nên cùng công thức đó học được ánh xạ giữa hai phân phối dữ liệu (chuyển ảnh sang ảnh, hay dịch chuyển phân phối trạng thái tế bào trong sinh học), và mở rộng được cho dữ liệu trên đa tạp lẫn token rời rạc. Giống diffusion model, mô hình flow cũng có thể được fine-tuning hướng tới một phần thưởng bằng cách xem quỹ đạo lấy mẫu như một dãy hành động ([[Policy Gradients]]).

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một bước huấn luyện trên đường thẳng lấy nhiễu $$x_0 = (-1, 0.5)$$, dữ liệu $$x_1 = (3, 1)$$ và $$t = 0.25$$. Mạng nhận đầu vào $$x_t$$ nào, và mục tiêu hồi quy là gì?</summary>

$$x_t = 0.75 \cdot (-1, 0.5) + 0.25 \cdot (3, 1) = (0, 0.625)$$. Mục tiêu là vận tốc không đổi $$x_1 - x_0 = (4, 0.5)$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Mục tiêu hồi quy $$x_1 - x_0$$ phụ thuộc vào một cách ghép ngẫu nhiên giữa nhiễu và dữ liệu, và các cặp khác nhau có thể đi qua cùng một $$x_t$$ với mục tiêu khác nhau. Vì sao mạng vẫn học được đúng trường vận tốc?</summary>

Hồi quy sai số bình phương trên các mục tiêu nhiễu sẽ học được kỳ vọng có điều kiện của chúng, và kỳ vọng của các vận tốc có điều kiện khi biết $$x_t = x$$ chính là trường biên $$u_t(x)$$. Nói chặt chẽ hơn, loss có điều kiện chỉ khác loss biên (vốn không tính được) một hằng số, nên hai loss có cùng gradient (xem [Vì sao loss có điều kiện cho cùng gradient](#why-the-conditional-loss-has-the-same-gradient)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Mọi đường có điều kiện đều là đường thẳng. Vậy một mô hình flow matching đã huấn luyện có sinh dữ liệu được chỉ với một bước Euler không?</summary>

Không. Các đường có điều kiện cắt nhau, mà một ODE chỉ gán cho mỗi điểm một vận tốc, nên các quỹ đạo biên bị uốn cong ở chỗ lẽ ra chúng cắt nhau. Một bước duy nhất từ $$t = 0$$ đi theo vận tốc đầu tiên, vốn chỉ về trung bình của dữ liệu, nên rơi vào một trung bình nhòe chứ không phải một điểm dữ liệu.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trên đường thẳng tại $$t = 0.5$$, mạng nhận $$x_t = 1$$ và đoán vận tốc $$v = 2$$. Điều đó ứng với mẫu sạch nào và nhiễu nào?</summary>

$$\hat x_1 = x_t + (1 - t)\, v = 1 + 0.5 \cdot 2 = 2$$ và $$\hat x_0 = x_t - t\, v = 1 - 0.5 \cdot 2 = 0$$. Kiểm tra: $$0.5 \cdot 2 + 0.5 \cdot 0 = 1 = x_t$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Reflow làm thế nào để một flow đã huấn luyện cần ít bước lấy mẫu hơn?</summary>

Nó lấy các cặp $$(x_0, \Phi(x_0))$$ từ flow đã huấn luyện, mà quỹ đạo của flow này không cắt nhau, nên các đoạn thẳng nối những cặp đó cắt nhau ít hơn hẳn so với đoạn thẳng nối các cặp ngẫu nhiên. Huấn luyện lại trên chúng cho các quỹ đạo biên thẳng hơn, và trên một quỹ đạo thẳng đi với tốc độ không đổi thì một bước Euler là chính xác.

</details>

## Tìm hiểu thêm {#learn-more}

- Lipman et al., [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747): các mục tiêu FM và CFM, định lý về gradient bằng nhau và các đường Gauss.
- Liu, Gong và Liu, [Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow](https://arxiv.org/abs/2209.03003): đường thẳng, reflow và cách nó làm thẳng quỹ đạo.
- Geng et al., [Mean Flows for One-step Generative Modeling](https://arxiv.org/abs/2505.13447): học vận tốc trung bình thay cho vận tốc tức thời.
- Chen et al., [Neural Ordinary Differential Equations](https://arxiv.org/abs/1806.07366): continuous normalizing flow và công thức đổi biến tức thời.
- Lipman et al., [Flow Matching Guide and Code](https://arxiv.org/abs/2412.06264) (2024): một bài hướng dẫn dài, có đầy đủ chứng minh và một bản cài đặt tham khảo.
- [CS236 Deep Generative Models](https://deepgenerativemodels.github.io/): ghi chép về normalizing flow, điểm xuất phát để hiểu các flow liên tục.
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): quyển 2, các chương về normalizing flow và diffusion model.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Reflow trên một ví dụ 2 chiều đơn giản, từ nhiễu π₀ (tím) đến dữ liệu π₁ (đỏ). (a) Các đoạn thẳng nối những cặp ngẫu nhiên (X₀, X₁) cắt nhau.

(b) Flow đã huấn luyện không thể cắt nhau, nên quỹ đạo của nó uốn cong ở chỗ các đoạn thẳng gặp nhau (hình phác ở giữa).

(c) Các đoạn thẳng nối những cặp (Z₀, Z₁) do flow này tạo ra không còn cắt nhau nữa, và

(d) flow được huấn luyện lại trên chúng là thẳng, nên chỉ một bước Euler đã tới được dữ liệu.

</div>
