---
title: Flow Matching
updated: 2027-01-02
order: 4
tags: [generative-models, flows]
aliases: [Rectified Flow, Continuous Normalizing Flows]
---

> **Vì sao quan trọng?** [[Diffusion Models]] thêm nhiễu vào dữ liệu qua nhiều bước ngẫu nhiên rồi học cách đi ngược lại. Flow matching dựng cùng loại mô hình sinh theo một cách trực tiếp hơn. Ta chọn các đường đi dẫn từ nhiễu đến dữ liệu, rồi huấn luyện một mạng, bằng sai số bình phương, để nó cho biết ở mỗi điểm phải đi theo hướng nào và nhanh đến đâu. Để sinh dữ liệu, ta bắt đầu từ nhiễu và đi theo các hướng này. Có thể chọn đường đi thẳng, và khi đó cần ít bước hơn. Stable Diffusion 3 được huấn luyện theo cách này, và nhiều mô hình mới cho ảnh, video và âm thanh cũng vậy.

**Cần biết trước:** [[Diffusion Models]] · [[Gaussian Distribution]] · [[Expectation and Variance]] · [[Partial Derivatives and Gradients]] · [[Loss Functions]]<br>**Đọc tiếp:** [[Knowledge Distillation]] · [[Policy Gradients]]
{: .nb-path}

## Sinh dữ liệu bằng cách đi theo một trường vận tốc {#generating-by-following-a-velocity-field}

Hãy hình dung mỗi mẫu nhiễu là một hạt có thể di chuyển. Với một bức ảnh, vị trí $$x$$ của nó là vector gồm mọi giá trị pixel. Một **trường vận tốc (velocity field)** $$v(x, t)$$ cho hạt ở vị trí $$x$$ và thời điểm $$t$$ biết phải đi theo hướng nào và nhanh đến đâu. Tại $$t = 0$$, các vị trí xuất phát được rút từ phân phối Gauss chuẩn $$p_0 = \mathcal{N}(0, I)$$. Sau đó mỗi hạt di chuyển với vận tốc mà trường cho tại chỗ nó đang đứng. Nếu $$x_t$$ là vị trí của nó tại thời điểm $$t$$, quy tắc này là một phương trình vi phân thường (ODE):

$$
\frac{d x_t}{d t} = v(x_t, t)
$$

Ở đây $$dx_t / dt$$ là mức thay đổi vị trí trên một đơn vị thời gian, tức là vận tốc. Các hạt di chuyển cho đến $$t = 1$$. Nếu trường vận tốc đúng, các vị trí cuối của chúng tuân theo phân phối của dữ liệu.

Một mô hình như vậy gọi là **continuous normalizing flow** (CNF). Trường vận tốc là một mạng nơ-ron $$v_\theta$$ với các trọng số $$\theta$$. Trên đường đi không có ngẫu nhiên nào, nên cùng một nhiễu luôn cho cùng một kết quả, và đi ngược lại thì ta lấy lại được nhiễu từ kết quả. Để tính một đường đi, một chương trình gọi là bộ giải ODE thực hiện nhiều bước nhỏ: hỏi mạng về vận tốc, đi một chút, rồi hỏi lại.

(Trong bài này, $$t = 0$$ là nhiễu và $$t = 1$$ là dữ liệu, giống các bài báo về flow matching. Trong bài [[Diffusion Models]] và trong bài báo của Stable Diffusion 3, thời gian chạy theo chiều ngược lại.)

Dưới đây, 260 hạt nhiễu đi theo một trường như vậy để thành hai nửa vầng trăng, qua 100 bước nhỏ. Chuyện gì xảy ra nếu mỗi hạt chỉ hỏi hướng một lần rồi đi thẳng tới cuối trong một bước?

<figure class="nb-fig">
<div class="nb-widget" data-widget="flow" data-config='{}'></div>
<figcaption>Xanh dương: các hạt xuất phát là nhiễu. Cam: nơi có các điểm dữ liệu. Ở đây không có mạng nơ-ron, vì với dữ liệu đơn giản thế này, ta tính được chính xác trường vận tốc đúng. Bấm nút Cho nhiễu chảy, rồi thử ít bước hơn.</figcaption>
</figure>

Bạn thấy gì?

- Không hạt nào được bảo phải dừng ở đâu. Mỗi hạt chỉ đi theo hướng tại chỗ của nó, và cùng nhau chúng tạo thành hai vầng trăng.
- Hãy bật đường đi lên: chúng uốn cong, vì hướng tốt nhất thay đổi dọc đường.
- Với một bước, mọi hạt đều rơi vào cùng một điểm, trung bình của dữ liệu, nơi hầu như không có dữ liệu. Lúc xuất phát, hạt nào cũng chỉ thấy hướng trung bình.
- Vậy đường cong thì cần nhiều bước. Đó là lý do bài này quan tâm đến các đường thẳng.

**Vì sao trước đây huấn luyện mô hình như vậy rất chậm.** CNF ra đời cùng neural ODE (Chen và cộng sự, 2018) và được huấn luyện bằng ước lượng hợp lý cực đại (maximum likelihood). Muốn vậy, mô hình phải cho biết mỗi ví dụ huấn luyện có xác suất cao đến đâu. Để biết điều đó, người ta phải dùng một bộ giải ODE đi theo ví dụ đó dọc cả đường đi. Ở mỗi bước, còn phải tính xem các hạt xung quanh nó tiến lại gần nhau, làm mật độ tăng, hay ra xa nhau, làm mật độ giảm. Vì vậy một bước huấn luyện cần chạy mạng rất nhiều lần.

(Viết bằng ký hiệu, log mật độ dọc theo một đường đi thay đổi theo $$\frac{d}{dt} \log p_t(x_t) = -\nabla \cdot v(x_t, t)$$, trong đó $$p_t$$ là mật độ của các hạt tại thời điểm $$t$$. Biểu thức $$\nabla \cdot v$$ gọi là độ phân kỳ (divergence). Nó là tổng các đạo hàm của từng phần tử của $$v$$ theo chính phần tử tương ứng của $$x$$, tức vết của [[Jacobian|ma trận Jacobi]] của $$v$$. Nó dương ở nơi trường đẩy các hạt ra xa nhau, và ở đó mật độ giảm.)

**Flow matching** (Lipman và cộng sự, 2022) không đi theo đường nào trong lúc huấn luyện. Mạng học trường vận tốc bằng sai số bình phương tại các điểm ngẫu nhiên, và chỉ chạy một lần cho mỗi ví dụ, giống như mạng đoán nhiễu của diffusion model. Hai công trình khác cùng năm 2022 tìm ra gần như cùng phương pháp này: rectified flow (Liu và cộng sự) và stochastic interpolants (Albergo và Vanden-Eijnden).

## Đường xác suất và phương trình liên tục {#probability-paths-and-the-continuity-equation}

Khi các hạt di chuyển, phân phối của chúng thay đổi. Tại $$t = 0$$ nó là nhiễu $$p_0$$, tại thời điểm $$t$$ ta gọi nó là $$p_t$$, và tại $$t = 1$$ nó phải là phân phối của dữ liệu, mà ta gọi là $$q$$. Tất cả các phân phối này gộp lại, mỗi thời điểm giữa 0 và 1 một phân phối, là một **đường xác suất (probability path)**. Ta nói một trường $$v$$ **sinh ra** đường này nếu các hạt xuất phát từ $$p_0$$ và đi theo $$v$$ có đúng phân phối $$p_t$$ tại mọi thời điểm $$t$$.

Làm sao kiểm tra điều này với một trường cho trước? Hãy đếm hạt. Lấy một khoảng nhỏ trên một đường thẳng, và đo số hạt trong đó theo tỉ lệ trên tổng số hạt. Giả sử các hạt đi vào ở đầu bên trái với tốc độ 0.3 mỗi đơn vị thời gian và đi ra ở đầu bên phải với tốc độ 0.1. Khi đó tỉ lệ bên trong tăng với tốc độ 0.2. Không có gì khác làm nó thay đổi được, vì các hạt chỉ di chuyển chứ không tự xuất hiện hay biến mất.

Tốc độ các hạt đi qua một điểm $$x$$ bằng mật độ ở đó nhân với vận tốc, $$p v$$: có nhiều hạt đi qua hơn nếu chúng ở sát nhau hơn hoặc đi nhanh hơn. Vậy trong một chiều, quy tắc là $$\partial_t p = -\partial_x (p v)$$. Ở đây $$\partial_t$$ và $$\partial_x$$ là đạo hàm theo thời gian và theo vị trí. Mật độ tại một điểm giảm nếu dòng chảy $$p v$$ tăng từ trái sang phải, vì khi đó lượng đi ra ở bên phải nhiều hơn lượng đi vào ở bên trái. Trong nhiều chiều, ta cộng cùng đạo hàm đó theo mọi hướng, tức là độ phân kỳ ở trên. Quy tắc này được gọi là **phương trình liên tục (continuity equation)**:

$$
\frac{\partial p_t(x)}{\partial t} + \nabla \cdot \big( p_t(x) \, v(x, t) \big) = 0 .
$$

Bài này chỉ dùng nó một lần, trong phần chứng minh thu gọn đầu tiên ở dưới.

## Mục tiêu flow matching {#the-flow-matching-objective}

Giả sử ta biết một trường $$u_t(x)$$ đưa nhiễu tới dữ liệu. Khi đó ta có thể huấn luyện mạng $$v_\theta$$ để nó cho cùng các vận tốc. Ta rút một thời điểm ngẫu nhiên $$t$$ giữa 0 và 1, khả năng như nhau (viết là $$t \sim U[0,1]$$), và một vị trí ngẫu nhiên $$x$$ từ $$p_t$$, rồi đo sai số bình phương:

$$
L_{\text{FM}}(\theta) = \mathbb{E}_{t \sim U[0,1]} \; \mathbb{E}_{x \sim p_t} \Big[ \big\lVert v_\theta(x, t) - u_t(x) \big\rVert^2 \Big] .
$$

Đây là loss flow matching (FM). Nhưng ta không biết $$u_t$$, vì nó phụ thuộc vào phân phối của toàn bộ dữ liệu. Cách giải quyết là ghép đường xác suất từ nhiều mảnh đơn giản, mỗi điểm dữ liệu một mảnh.

### Đường có điều kiện {#conditional-paths}

Cố định một điểm dữ liệu $$x_1$$ và chọn một đường đơn giản từ nhiễu tới điểm đó. Lựa chọn phổ biến nhất là đường thẳng: rút $$x_0 \sim \mathcal{N}(0, I)$$ và đặt

$$
x_t = (1 - t) \, x_0 + t \, x_1 .
$$

Ví dụ, lấy nhiễu $$x_0 = -1$$ và điểm dữ liệu $$x_1 = 3$$. Tại $$t = 0.25$$, hạt ở vị trí $$0.75 \cdot (-1) + 0.25 \cdot 3 = 0$$. Nó đi quãng đường $$3 - (-1) = 4$$ trong một đơn vị thời gian, nên vận tốc của nó là 4 trên suốt đường đi.

Với $$x_1$$ cố định và nhiễu $$x_0$$ ngẫu nhiên, vị trí tại thời điểm $$t$$ cũng ngẫu nhiên. Nó là một biến Gauss nhân với $$1 - t$$ rồi dời đi $$t x_1$$, nên phân phối của nó là $$p_t(x \mid x_1) = \mathcal{N}\big( t x_1, (1 - t)^2 I \big)$$. Tại $$t = 0$$, đó là phân phối Gauss chuẩn. Khi $$t$$ tăng, tâm của nó dời về phía $$x_1$$ và nó hẹp dần, và tại $$t = 1$$ mọi hạt đều ở $$x_1$$.

Vận tốc trên một đường thẳng là hằng số:

$$
\frac{d x_t}{d t} = x_1 - x_0 .
$$

Một trường phải cho vận tốc từ vị trí $$x$$ và thời điểm $$t$$, không cần biết $$x_0$$. Vì vậy ta giải $$x = (1 - t) \, x_0 + t \, x_1$$ theo $$x_0$$, được $$x_0 = (x - t x_1)/(1 - t)$$, rồi thay vào $$x_1 - x_0$$:

$$
u_t(x \mid x_1) = x_1 - \frac{x - t x_1}{1 - t} = \frac{x_1 - x}{1 - t} .
$$

Đó là quãng đường còn lại $$x_1 - x$$ chia cho thời gian còn lại $$1 - t$$. Trong ví dụ, tại vị trí 0 và $$t = 0.25$$, công thức này lại cho $$(3 - 0)/0.75 = 4$$. (Trong bài báo của Lipman và cộng sự, các hạt không dừng đúng tại $$x_1$$ mà trong một phân phối Gauss rất hẹp quanh nó, với độ lệch chuẩn nhỏ $$\sigma_{\min}$$: $$x_t = t x_1 + (1 - (1 - \sigma_{\min}) t) \, x_0$$. Với $$\sigma_{\min} = 0$$ thì đó chính là đường thẳng ở trên, đường mà rectified flow dùng.)

### Đường và trường biên {#the-marginal-path-and-field}

Giờ cho $$x_1$$ là một điểm dữ liệu ngẫu nhiên, rút từ $$q$$. Khi đó các hạt của mọi đường có điều kiện gộp lại có phân phối

$$
p_t(x) = \int p_t(x \mid x_1) \, q(x_1) \, dx_1 ,
$$

tức là trung bình của các phân phối có điều kiện trên mọi điểm dữ liệu. Nó được gọi là **đường biên (marginal path)**. Tại $$t = 0$$, mọi đường có điều kiện đều là cùng một nhiễu, nên trung bình là nhiễu. Tại $$t = 1$$, mỗi đường ở tại điểm dữ liệu của mình, nên trung bình là phân phối của dữ liệu. Đây là đường ta muốn có. Vậy trường nào sinh ra nó?

Xét dữ liệu chỉ có hai điểm, $$-2$$ và $$+2$$, khả năng như nhau. Một hạt đang ở $$x = 0.25$$ tại thời điểm $$t = 0.5$$. Nếu nó đang đi tới $$+2$$, vận tốc của nó là $$(2 - 0.25)/0.5 = 3.5$$. Nếu nó đang đi tới $$-2$$, vận tốc là $$(-2 - 0.25)/0.5 = -4.5$$. Trường chỉ cho được một vận tốc tại vị trí và thời điểm này. Một phỏng đoán tự nhiên là lấy trung bình của hai vận tốc, trong đó mỗi đích đến được tính theo xác suất của nó đối với một hạt đang ở chỗ này. Ở đây $$+2$$ có xác suất 0.88 và $$-2$$ có xác suất 0.12 ([ví dụ một chiều](#a-one-dimensional-example) ở dưới cho thấy cách tính). Trung bình là $$0.88 \cdot 3.5 + 0.12 \cdot (-4.5) \approx 2.55$$ (tính với các xác suất chưa làm tròn).

Với dữ liệu bất kỳ, tổng này trở thành một tích phân trên mọi điểm dữ liệu. Theo [[Bayes' Theorem]], trọng số của $$x_1$$ là xác suất để một hạt đang ở $$x$$ đi tới $$x_1$$. Vế phải viết cùng trung bình đó thành một kỳ vọng có điều kiện, tức trung bình trên mọi hạt đang ở $$x$$ tại thời điểm $$t$$:

$$
u_t(x) = \int u_t(x \mid x_1) \, \frac{p_t(x \mid x_1) \, q(x_1)}{p_t(x)} \, dx_1 = \mathbb{E}\big[ u_t(x \mid x_1) \;\big\vert\; x_t = x \big] .
$$

Phỏng đoán này đúng: trường trung bình này đưa nhiễu tới dữ liệu. Ta vẫn chưa tính được nó, vì nó là trung bình trên toàn bộ phân phối của dữ liệu. Nhưng một mạng huấn luyện bằng sai số bình phương học được các trung bình, như mục tiếp theo sẽ cho thấy.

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

trong đó dòng cuối dùng định nghĩa của $$u_t$$ (nhân cả hai vế của định nghĩa với $$p_t(x)$$). Vậy $$p_t$$ và $$u_t$$ thỏa mãn phương trình liên tục, nghĩa là $$u_t$$ sinh ra đường biên.

</details>

### Vì sao loss có điều kiện cho cùng gradient {#why-the-conditional-loss-has-the-same-gradient}

Ta muốn mạng học vận tốc trung bình $$u_t(x)$$, thứ mà ta không tính được. Nhưng ta có thể rút ngẫu nhiên một điểm dữ liệu $$x_1$$ và một vị trí $$x$$ trên một đường tới nó, rồi tính vận tốc hướng về $$x_1$$. Vậy ta dùng vận tốc này làm mục tiêu. Đó là loss **conditional flow matching** (CFM):

$$
L_{\text{CFM}}(\theta) = \mathbb{E}_{t, \; x_1 \sim q, \; x \sim p_t(\cdot \mid x_1)} \Big[ \big\lVert v_\theta(x, t) - u_t(x \mid x_1) \big\rVert^2 \Big] .
$$

Thoạt nhìn, đây có vẻ là mục tiêu sai, vì cùng một điểm có thể nhận những đáp án khác nhau. Tại $$x = 0.25$$ và $$t = 0.5$$ trong ví dụ ở trên, mạng được bảo là 3.5 trong 88% trường hợp và −4.5 trong 12% còn lại. Nhưng mạng phải đưa ra một câu trả lời duy nhất cho điểm đó, và câu trả lời có sai số bình phương nhỏ nhất là trung bình của các mục tiêu ([[Loss Functions]], [[Expectation and Variance]]). Trung bình đó là 2.55, đúng bằng $$u_t(x)$$ mà ta muốn.

Tổng quát, $$L_{\text{CFM}}$$ bằng $$L_{\text{FM}}$$ cộng với một con số không phụ thuộc các trọng số $$\theta$$. Đạo hàm của một con số như vậy bằng 0, nên hai loss có cùng gradient.

<details class="nb-more" markdown="1">
<summary markdown="span">Chứng minh, từng số hạng một</summary>

Khẳng định: $$L_{\text{FM}}$$ và $$L_{\text{CFM}}$$ chỉ khác nhau một hằng số không phụ thuộc $$\theta$$, nên chúng có cùng gradient. Viết $$v = v_\theta(x, t)$$ và khai triển cả hai bình phương bằng $$\lVert v - u \rVert^2 = \lVert v \rVert^2 - 2 v^\top u + \lVert u \rVert^2$$.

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

Do đó $$\nabla_\theta L_{\text{FM}} = \nabla_\theta L_{\text{CFM}}$$, và ta có thể huấn luyện bằng loss mà ta tính được. Diffusion model cũng dùng điều này: với cùng một $$x_t$$, mạng gặp nhiều nhiễu có thể có và học trung bình của chúng.

## Công thức huấn luyện {#the-training-recipe}

Trên đường thẳng, vận tốc hướng về $$x_1$$ là $$x_1 - x_0$$, như ta đã thấy ở trên. Vậy đó là mục tiêu. Một bước huấn luyện:

1. rút một điểm dữ liệu $$x_1$$, một vector nhiễu $$x_0 \sim \mathcal{N}(0, I)$$ và một thời điểm $$t$$ giữa 0 và 1;
2. tính $$x_t = (1 - t) \, x_0 + t \, x_1$$;
3. cập nhật một bước gradient trên $$\big\lVert v_\theta(x_t, t) - (x_1 - x_0) \big\rVert^2$$.

Đó là toàn bộ phương pháp. Không có dãy $$\beta_t$$ nào phải chọn, không có cận dưới nào của likelihood phải suy ra, và không phải đi theo đường nào trong lúc huấn luyện. Mạng có thể giống hệt trong diffusion model, tức một U-Net hoặc một Transformer coi các patch của ảnh hay của mã ảnh là token. Prompt văn bản và classifier-free guidance được dùng như cũ, với vận tốc thay chỗ cho nhiễu dự đoán.

Stable Diffusion 3 (Esser và cộng sự, 2024) được huấn luyện với loss này. Nó không rút mọi thời điểm $$t$$ thường xuyên như nhau mà ưu tiên các thời điểm ở giữa, vì ở đó việc dự đoán khó nhất. Ở hai đầu, một phần lớn câu trả lời đã lộ ra: tại $$t = 0$$ mạng nhìn thấy nhiễu $$x_0$$, còn gần $$t = 1$$ nó nhìn thấy dữ liệu $$x_1$$ gần như sạch.

## Một ví dụ một chiều {#a-one-dimensional-example}

Lấy lại hai điểm dữ liệu ở trên, $$x_1 = -2$$ và $$x_1 = +2$$, mỗi điểm với xác suất $$\tfrac12$$, và đường thẳng. Với dữ liệu này, ta tính chính xác được trường biên.

**Đích đến nào có xác suất cao hơn?** Một hạt đang đi tới điểm $$m$$ có phân phối $$\mathcal{N}(t m, (1-t)^2)$$ tại thời điểm $$t$$. Ta so sánh mật độ của hai phân phối Gauss, với $$m = 2$$ và $$m = -2$$, tại vị trí $$x$$. Cả hai có cùng hệ số đứng trước, nên chỉ cần xét số mũ. Log của mật độ ứng với $$+2$$ chia cho mật độ ứng với $$-2$$ là

$$
\frac{(x + 2t)^2 - (x - 2t)^2}{2 (1 - t)^2} = \frac{8 x t}{2 (1 - t)^2} = \frac{4 x t}{(1 - t)^2},
$$

vì $$(x + 2t)^2 - (x - 2t)^2 = 8xt$$. Lúc đầu hai đích đến có xác suất bằng nhau, nên theo [[Bayes' Theorem]], xác suất của $$+2$$ là hàm sigmoid $$\sigma$$ của con số này, như trong [[Logistic Regression]]. Tại $$x = 0.25$$ và $$t = 0.5$$, con số này là $$4 \cdot 0.25 \cdot 0.5 / 0.25 = 2$$, và $$\sigma(2) \approx 0.88$$, đúng xác suất đã dùng ở trên.

Đích đến trung bình, mà ta gọi là $$\hat{x}_1$$, bằng 2 nhân xác suất của $$+2$$ trừ đi 2 nhân xác suất của $$-2$$, tức $$2 \, (2\sigma - 1)$$. Với $$2 \sigma(z) - 1 = \tanh(z/2)$$, nó bằng

$$
\hat{x}_1(x, t) = \mathbb{E}[x_1 \mid x_t = x] = 2 \tanh\!\Big( \frac{2 x t}{(1 - t)^2} \Big)
$$

**Trường vận tốc.** Vận tốc hướng về một đích đến là $$(x_1 - x)/(1 - t)$$. Khi lấy trung bình trên hai đích đến, chỉ có $$x_1$$ thay đổi, nên ta thay nó bằng trung bình $$\hat{x}_1$$:

$$
u_t(x) = \frac{\hat{x}_1(x, t) - x}{1 - t} .
$$

Vậy tại mọi vị trí, trường vận tốc chỉ về đích đến trung bình. Khi $$t$$ nhỏ, hai đích đến có xác suất gần bằng nhau và $$\hat{x}_1 \approx 0$$. Về sau, con số bên trong hàm tanh có độ lớn tăng lên, $$\hat{x}_1$$ gần bằng $$+2$$ hoặc $$-2$$, và mỗi hạt đi tới điểm nằm cùng phía với nó so với 0.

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
<figcaption>Hình 1. Nhiễu x₀ ~ N(0, 1) (trái) đi tới hai điểm dữ liệu ±2 (phải). Nét đứt: các đường có điều kiện, là những đoạn thẳng cắt nhau. Xanh dương: đường đi của các hạt theo trường biên, được tính chính xác cho ví dụ này. Chúng uốn cong và không bao giờ cắt nhau, nên mỗi giá trị nhiễu chỉ có một đích đến. Cam: hai bước lớn từ x₀ = 0.5, giải thích ở dưới, dừng ở 1.52 chứ không phải ở 2.</figcaption>
</figure>

Hình 1 cho thấy khác biệt giữa hai loại đường đi. Các đường **có điều kiện** thì thẳng, nhưng chúng cắt nhau: nhiễu tại $$x_0 = 0.6$$ có thể được ghép cặp với $$-2$$, còn nhiễu tại $$-0.6$$ với $$+2$$. Đường đi của các hạt theo trường **biên** thì không thể cắt nhau. Nếu hai hạt ở cùng một chỗ vào cùng một lúc, chúng sẽ có cùng vận tốc và đi cùng nhau từ đó trở đi. Ở chỗ các đoạn thẳng cắt nhau, trường cho trung bình của chúng, và vì vậy đường đi uốn cong. Nhiễu lớn hơn 0 kết thúc ở $$+2$$, nhiễu nhỏ hơn 0 kết thúc ở $$-2$$.

**Lấy mẫu với ít bước.** Bộ giải ODE đơn giản nhất là phương pháp Euler. Nó hỏi vận tốc, giữ nguyên vận tốc đó trong thời gian $$h$$, và đi một đoạn $$h \, u_t(x)$$. Sau đó nó hỏi lại. Ta bắt đầu từ $$x_0 = 0.5$$.

- Một bước ($$h = 1$$): tại $$t = 0$$, $$\hat{x}_1 = 0$$, nên vận tốc là $$u_0(0.5) = (0 - 0.5)/1 = -0.5$$, và hạt kết thúc ở $$0.5 - 0.5 = 0$$. Mọi điểm xuất phát đều kết thúc ở $$0$$. Đó là *trung bình* của dữ liệu, và không có điểm dữ liệu nào ở đó. Với ảnh cũng vậy: vận tốc đầu tiên chỉ về trung bình của mọi ảnh huấn luyện, và trung bình này là một ảnh nhòe.
- Hai bước ($$h = 0.5$$): trước hết $$x = 0.5 + 0.5 \cdot (-0.5) = 0.25$$ tại $$t = 0.5$$. Ở đó $$\hat{x}_1 = 2 \tanh(2 \cdot 0.25 \cdot 0.5 / 0.25) = 2 \tanh(1) = 1.523$$, nên $$u = (1.523 - 0.25)/0.5 = 2.546$$ và $$x = 0.25 + 0.5 \cdot 2.546 = 1.523$$.
- Bốn bước ($$h = 0.25$$): các vị trí lần lượt là 0.5, 0.375, 0.464, 1.185 và cuối cùng là 2.000, cũng là nơi đường đi chính xác kết thúc (làm tròn đến ba chữ số thập phân).

Bước cuối luôn kết thúc đúng tại đích đã dự đoán $$\hat{x}_1$$, vì đi trong thời gian còn lại $$1 - t$$ với vận tốc $$(\hat{x}_1 - x)/(1 - t)$$ thì đi hết đúng quãng đường từ $$x$$ đến $$\hat{x}_1$$. Vậy lấy mẫu nghĩa là: đoán đích đến, đi một phần quãng đường, rồi đoán lại từ chỗ mới.

## Đường thẳng và ít bước hơn {#straight-paths-and-fewer-steps}

Một bước Euler chỉ sai khi vận tốc thay đổi trong bước đó. Nếu mọi hạt đều đi trên một đường thẳng với tốc độ không đổi, một bước sẽ chính xác tuyệt đối, và mạng chỉ phải chạy một lần để tạo một ảnh. Các đường *có điều kiện* thì như vậy. Nhưng như ví dụ đã cho thấy, đường đi theo trường biên uốn cong ở chỗ các đường có điều kiện cắt nhau. Có hai ý tưởng giúp giảm số chỗ cắt nhau.

**Reflow** (từ bài báo rectified flow của Liu và cộng sự). Trước hết huấn luyện một flow. Sau đó rút nhiều vector nhiễu $$x_0$$, và với mỗi vector, tính xem flow đã huấn luyện đưa nó tới đâu. Gọi chỗ đó là $$\Phi(x_0)$$. Trong ví dụ trên, $$x_0 = 0.6$$ giờ luôn đi với $$+2$$ và không bao giờ đi với $$-2$$. Vì các đường đi của một flow không cắt nhau, các đoạn thẳng nối những cặp mới này cắt nhau ít hơn hẳn so với đoạn thẳng nối các cặp ngẫu nhiên. Giờ huấn luyện một flow thứ hai trên các cặp này với cùng loss. Đường đi của nó thẳng hơn, và lặp lại quy trình sẽ làm chúng thẳng hơn nữa. Liu và cộng sự còn chứng minh rằng chi phí trung bình để dời nhiễu tới dữ liệu không bao giờ tăng, nếu chi phí của một lần dời là một hàm lồi của vector từ điểm đầu đến điểm cuối, chẳng hạn bình phương khoảng cách. Sau đó, có thể huấn luyện một mạng đi hết cả quãng đường của một flow như vậy trong một bước ([[Knowledge Distillation]]).

<figure class="nb-fig">
<img src="/assets/img/notebook/flow-matching-rectified-flow.png" alt="Bốn ô quỹ đạo giữa hai cụm nhiễu màu tím bên trái và hai cụm dữ liệu màu đỏ bên phải, kèm một hình phác nhỏ và chú giải. (a) Các đoạn thẳng nét đứt nối các cặp ngẫu nhiên cắt nhau thành hình chữ X. (b) Các quỹ đạo rectified flow nét liền uốn tránh chỗ giao nhau, trên tới trên và dưới tới dưới. Một hình phác cho thấy hai mũi tên cắt nhau được nối lại tại giao điểm. (c) Các đoạn thẳng nét đứt nối các cặp mới chạy ngang, không cắt nhau. (d) Các quỹ đạo nét liền của flow huấn luyện lại thẳng và nằm ngang." width="680" loading="lazy">
<figcaption>Hình 2. Làm cho đường đi thẳng ra ("reflow"), từ nhiễu (tím) đến dữ liệu (đỏ). (a) Các đoạn thẳng nối những cặp ngẫu nhiên cắt nhau. (b) Flow không thể cắt nhau, nên đường đi của nó uốn cong. (c) Ghép mỗi điểm nhiễu với nơi mà flow đã đưa nó tới thì các đoạn thẳng không còn cắt nhau. (d) Flow được huấn luyện lại trên các cặp này là thẳng, nên một bước là đủ. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Nguồn: Liu, Gong và Liu (2022), <a href="https://arxiv.org/abs/2209.03003">Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow</a>, Fig. 2.</span></figcaption>
</figure>

**Ghép cặp tốt hơn.** Bình thường, mỗi điểm dữ liệu được ghép với một vector nhiễu ngẫu nhiên. Thay vào đó, ta có thể lấy một mini-batch các điểm dữ liệu và vector nhiễu rồi chọn cách ghép sao cho tổng khoảng cách giữa chúng nhỏ nhất. Đây là một bài toán nhỏ của vận chuyển tối ưu (optimal transport), ngành nghiên cứu cách rẻ nhất để dời một phân phối thành một phân phối khác. Các đoạn thẳng nối những cặp như vậy ngắn hơn và ít cắt nhau hơn, nên đường đi của flow thẳng hơn ngay từ đầu.

**Học các bước dài.** Ý tưởng thứ ba chấp nhận rằng đường đi uốn cong và đổi thứ mà mạng dự đoán. *Vận tốc trung bình* giữa hai thời điểm $$t$$ và $$s$$ là quãng đã dời chia cho thời gian đi, $$(x_s - x_t)/(s - t)$$. Một bước với vận tốc này kết thúc đúng trên đường đi, dù ở giữa đường đi cong đến đâu. Trong ví dụ ở trên, đường đi chính xác từ $$x_0 = 0.5$$ kết thúc ở 2. Vậy vận tốc trung bình của nó giữa $$t = 0$$ và $$t = 1$$ là $$(2 - 0.5)/1 = 1.5$$, dù vận tốc tại $$t = 0$$ là −0.5. Ba phương pháp dùng ý tưởng này:

- MeanFlow (Geng và cộng sự, 2025) huấn luyện một mạng dự đoán vận tốc trung bình giữa hai thời điểm bất kỳ. Nó không cần một mô hình đã huấn luyện khác để học theo.
- Consistency model (Song và cộng sự, 2023) dự đoán điểm cuối của đường đi từ bất kỳ điểm nào trên đó.
- Shortcut model (Frans và cộng sự, 2024) nhận độ dài của bước làm một đầu vào thêm.

Tất cả đều sinh được một ảnh chỉ với một hoặc vài lần chạy mạng.

Nếu không dùng các phương pháp này, các mô hình ảnh huấn luyện với đường thẳng cần khoảng 20 đến 50 bước để có ảnh tốt, so với 1,000 bước của DDPM ban đầu. Các bộ giải tốt hơn có thể giảm số bước thêm nữa. Chẳng hạn phương pháp Heun tính vận tốc ở đầu và ở cuối mỗi bước rồi dùng trung bình của hai vận tốc. Khi đó mỗi bước cần chạy mạng hai lần, nhưng các bước có thể dài hơn.

## Liên hệ với diffusion {#relation-to-diffusion}

Flow matching cũng dùng được với các đường có điều kiện không thẳng. Mọi đường trộn dữ liệu và nhiễu bằng hai trọng số thay đổi theo thời gian được gọi là một **đường Gauss**:

$$
x_t = \alpha_t \, x_1 + \sigma_t \, x_0, \qquad x_0 \sim \mathcal{N}(0, I),
$$

với $$\alpha_0 = 0, \sigma_0 = 1$$ (nhiễu) và $$\alpha_1 = 1, \sigma_1 \approx 0$$ (dữ liệu). Ở đây $$\alpha_t$$ là trọng số của dữ liệu và $$\sigma_t$$ là trọng số của nhiễu. (Vậy $$\alpha_t$$ ứng với $$\sqrt{\bar{\alpha}_t}$$ theo ký hiệu của [[Diffusion Models]], không phải $$1 - \beta_t$$.) Mục tiêu cho mạng vẫn là vận tốc, tức đạo hàm của $$x_t$$ theo thời gian, $$\dot{\alpha}_t x_1 + \dot{\sigma}_t x_0$$. Dấu chấm chỉ đạo hàm theo $$t$$. Với đường thẳng, $$\dot{\alpha}_t = 1$$ và $$\dot{\sigma}_t = -1$$, cho ra $$x_1 - x_0$$ như trước.

Có hai cách chọn trọng số phổ biến:

- **Đường thẳng:** $$\alpha_t = t$$ và $$\sigma_t = 1 - t$$. Các trọng số có tổng bằng 1.
- **Đường của DDPM:** $$\alpha_t^2 + \sigma_t^2 = 1$$, với thời gian chạy từ nhiễu đến dữ liệu. *Bình phương* các trọng số có tổng bằng 1. Nếu dữ liệu và nhiễu đều có phương sai 1 thì $$x_t$$ có phương sai 1 ở mọi thời điểm, nên đường này được gọi là bảo toàn phương sai (variance-preserving). Flow matching trên đường này cho ra ODE probability-flow của diffusion model, tức phương trình không có nhiễu ở bài trước.

Vậy cả diffusion model và mô hình flow matching đều có thể xem là một ODE đưa nhiễu tới dữ liệu, dựng từ các đường có điều kiện dạng Gauss. Chúng khác nhau ở hai điểm: các đường có điều kiện cong hay thẳng, và sai số ở các thời điểm khác nhau được tính khác nhau trong loss.

<figure class="nb-fig">
<img src="/assets/img/notebook/flow-matching-diffusion-vs-ot-paths.png" alt="Hai ô vuông, mỗi ô có một vùng tô bóng thể hiện phân phối nhiễu, một hình vuông đen ở tâm và một chấm đen là một điểm dữ liệu. Bên trái, 'Diffusion': bảy đường màu từ các mẫu nhiễu khác nhau cong dần về phía chấm đen, vài đường vòng vượt qua nó rồi quay lại. Bên phải, 'OT': bảy đoạn thẳng màu đi từ cùng các điểm xuất phát tới chấm đen." width="480" loading="lazy">
<figcaption>Hình 3. Các đường có điều kiện từ một số mẫu nhiễu tới một điểm dữ liệu (chấm đen). Vùng tô bóng là phân phối nhiễu. Trái: với các trọng số của diffusion model (bảo toàn phương sai), các đường đi bị cong, và một số đi quá điểm dữ liệu rồi mới quay lại. Phải: với đường thẳng, mà bài báo gọi là OT, viết tắt của vận chuyển tối ưu (optimal transport), mỗi mẫu đi theo một đường thẳng với tốc độ không đổi.
<span class="nb-credit">Nguồn: Lipman et al. (2022), <a href="https://arxiv.org/abs/2210.02747">Flow Matching for Generative Modeling</a>, Fig. 3.</span></figcaption>
</figure>

### Chuyển đổi giữa các kiểu dự đoán {#converting-between-predictions}

Trên đường thẳng, nếu biết $$x_t$$ và $$t$$ thì từ một trong ba đại lượng vận tốc, nhiễu và dữ liệu sạch ta tính được hai đại lượng kia. Để tới dữ liệu từ $$x_t$$, đi với vận tốc $$v$$ trong thời gian còn lại $$1 - t$$. Để quay về nhiễu, đi lùi trong thời gian $$t$$. Dấu mũ chỉ các giá trị tính từ một $$v$$ được dự đoán:

$$
\hat{x}_1 = x_t + (1 - t) \, v, \qquad \hat{x}_0 = x_t - t \, v .
$$

(Kiểm tra với vận tốc đúng $$v = x_1 - x_0$$: $$x_t + (1 - t)(x_1 - x_0) = t x_1 + (1 - t) x_0 + (1 - t) x_1 - (1 - t) x_0 = x_1$$.) Trong ví dụ đầu tiên, $$x_t = 0$$ tại $$t = 0.25$$ và $$v = 4$$. Khi đó $$\hat{x}_1 = 0 + 0.75 \cdot 4 = 3$$ và $$\hat{x}_0 = 0 - 0.25 \cdot 4 = -1$$, đúng là điểm dữ liệu và nhiễu ban đầu.

Vậy một mạng đoán vận tốc cũng đoán được dữ liệu sạch ($$\hat{x}_1$$) và nhiễu ($$\hat{x}_0$$, được gọi là $$\epsilon$$ trong bài về diffusion). Nếu vận tốc dự đoán $$v_\theta$$ có sai số $$v_\theta - v$$, nhiễu dự đoán có sai số $$\hat{x}_0 - x_0 = -t \, (v_\theta - v)$$, và dữ liệu dự đoán có sai số $$(1 - t)(v_\theta - v)$$. Vậy ba sai số bình phương chỉ khác nhau ở một hệ số phụ thuộc $$t$$:

$$
\lVert v_\theta - v \rVert^2 = \frac{1}{t^2} \lVert \hat{x}_0 - x_0 \rVert^2 = \frac{1}{(1 - t)^2} \lVert \hat{x}_1 - x_1 \rVert^2 .
$$

### Euler trên đường thẳng chính là DDIM {#euler-on-the-linear-path-is-ddim}

Thực hiện một bước Euler từ $$t$$ tới một thời điểm sau đó $$s$$, với vận tốc $$v$$ do mạng dự đoán. Từ hai công thức ở trên, $$v = \hat{x}_1 - \hat{x}_0$$ và $$x_t = t \hat{x}_1 + (1 - t) \hat{x}_0$$. Vậy

$$
x_s = x_t + (s - t) \, v
$$

$$
= t \hat{x}_1 + (1 - t) \hat{x}_0 + (s - t)(\hat{x}_1 - \hat{x}_0)
$$

$$
= s \, \hat{x}_1 + (1 - s) \, \hat{x}_0 .
$$

Vậy một bước Euler đoán mẫu sạch và nhiễu, rồi trộn chúng lại theo trọng số của thời điểm mới $$s$$, với *cùng* phần nhiễu đó. Đây đúng là bước DDIM không có ngẫu nhiên trong [[Diffusion Models]], viết cho đường thẳng. Vậy DDIM là phương pháp Euler cho một flow, điều này giải thích vì sao nó dùng được ít bước hơn DDPM rất nhiều. Đường đi càng thẳng thì sai số của mỗi bước càng nhỏ.

## Likelihood và các ứng dụng khác {#likelihoods-and-other-uses}

**Xác suất của một điểm dữ liệu.** Mô hình flow matching còn cho biết được một điểm dữ liệu cho trước có xác suất cao đến đâu. Đi ngược từ điểm đó về nhiễu, nơi mật độ đã biết, và cộng các thay đổi của $$\log p_t$$ dọc đường theo công thức ở mục đầu tiên. GAN không làm được điều này, còn diffusion model chỉ làm được nhờ ODE probability-flow của nó.

**Các điểm xuất phát khác.** Phân phối tại $$t = 0$$ không nhất thiết là nhiễu Gauss. Nó có thể là một tập dữ liệu khác, và các cặp $$(x_0, x_1)$$ có thể được chọn theo bất kỳ cách nào. Vì vậy cùng cách huấn luyện này học được việc biến một loại dữ liệu thành loại khác, chẳng hạn bản phác thảo thành ảnh chụp, hoặc ảnh mờ thành ảnh nét. Cũng có các phiên bản cho những điểm trên mặt cong, chẳng hạn các địa điểm trên quả địa cầu, và cho dữ liệu rời rạc như các token của một văn bản.

**Học từ phần thưởng.** Cũng như với diffusion model, mỗi bước lấy mẫu có thể xem là một hành động, và một mô hình đã huấn luyện có thể được huấn luyện tiếp để đạt phần thưởng cao hơn ([[Policy Gradients]]).

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một bước huấn luyện trên đường thẳng lấy nhiễu $$x_0 = (-1, 0.5)$$, dữ liệu $$x_1 = (3, 1)$$ và $$t = 0.25$$. Mạng nhận đầu vào $$x_t$$ nào, và mục tiêu hồi quy là gì?</summary>

$$x_t = 0.75 \cdot (-1, 0.5) + 0.25 \cdot (3, 1) = (0, 0.625)$$. Mục tiêu là vận tốc của đường thẳng, $$x_1 - x_0 = (3 - (-1), \, 1 - 0.5) = (4, 0.5)$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Mục tiêu hồi quy $$x_1 - x_0$$ phụ thuộc vào một cách ghép ngẫu nhiên giữa nhiễu và dữ liệu, và các cặp khác nhau có thể đi qua cùng một $$x_t$$ với mục tiêu khác nhau. Vì sao mạng vẫn học được đúng trường vận tốc?</summary>

Với mỗi vị trí và thời điểm, mạng chỉ đưa ra được một câu trả lời, và câu trả lời có sai số bình phương nhỏ nhất là trung bình của các mục tiêu. Vận tốc trung bình của mọi cặp đi qua $$x$$ tại thời điểm $$t$$ chính là trường $$u_t(x)$$ đưa nhiễu tới dữ liệu. Nói theo loss, loss ta dùng chỉ khác loss ta không tính được một hằng số, nên hai loss có cùng gradient (xem [Vì sao loss có điều kiện cho cùng gradient](#why-the-conditional-loss-has-the-same-gradient)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Mọi đường có điều kiện đều là đường thẳng. Vậy một mô hình flow matching đã huấn luyện có sinh dữ liệu được chỉ với một bước Euler không?</summary>

Không. Các đường có điều kiện cắt nhau, nhưng trường đã huấn luyện chỉ cho một vận tốc tại mỗi vị trí và thời điểm. Vì vậy đường mà các hạt thật sự đi uốn cong ở chỗ các đoạn thẳng cắt nhau. Một bước duy nhất từ $$t = 0$$ chỉ dùng vận tốc đầu tiên. Vận tốc này chỉ về trung bình của dữ liệu, nên bước đó kết thúc ở một trung bình nhòe chứ không phải ở một điểm dữ liệu.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trên đường thẳng tại $$t = 0.5$$, mạng nhận $$x_t = 1$$ và đoán vận tốc $$v = 2$$. Điều đó ứng với mẫu sạch nào và nhiễu nào?</summary>

Mẫu sạch là $$\hat x_1 = x_t + (1 - t)\, v = 1 + 0.5 \cdot 2 = 2$$, và nhiễu là $$\hat x_0 = x_t - t\, v = 1 - 0.5 \cdot 2 = 0$$. Kiểm tra: hỗn hợp tại $$t = 0.5$$ là $$0.5 \cdot 2 + 0.5 \cdot 0 = 1 = x_t$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Reflow làm thế nào để một flow đã huấn luyện cần ít bước lấy mẫu hơn?</summary>

Nó ghép mỗi vector nhiễu $$x_0$$ với chỗ $$\Phi(x_0)$$ mà flow đã huấn luyện đưa nó tới. Các đường đi của flow này không cắt nhau, nên các đoạn thẳng nối những cặp đó cắt nhau ít hơn hẳn so với đoạn thẳng nối các cặp ngẫu nhiên. Vì vậy một flow huấn luyện trên các cặp mới có đường đi thẳng hơn. Trên một đường thẳng với tốc độ không đổi thì một bước Euler là chính xác, nên đường đi càng thẳng thì càng cần ít bước.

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

**Hình 2: toàn bộ số đo.** Reflow trên một ví dụ với các điểm trong mặt phẳng, từ nhiễu π₀ (tím) đến dữ liệu π₁ (đỏ). (a) Các đoạn thẳng nối những cặp ngẫu nhiên (X₀, X₁) cắt nhau.

(b) Flow đã huấn luyện không thể cắt nhau, nên quỹ đạo của nó uốn cong ở chỗ các đoạn thẳng gặp nhau (hình phác ở giữa).

(c) Các đoạn thẳng nối những cặp (Z₀, Z₁) do flow này tạo ra không còn cắt nhau nữa, và

(d) flow được huấn luyện lại trên chúng là thẳng, nên chỉ một bước Euler đã tới được dữ liệu.

</div>
