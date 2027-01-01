---
title: Initialization and Normalization
subtitle: "Khởi tạo và chuẩn hóa"
updated: 2027-01-01
order: 4
tags: [deep-learning]
aliases: [Layer Normalization, Batch Normalization]
---
> **Vì sao quan trọng?** Một mạng sâu chỉ huấn luyện được khi tín hiệu và gradient giữ được thang đo hợp lý trong lúc đi qua nhiều lớp. Khởi tạo trọng số cẩn thận đặt thang đo đó ngay ở bước 0; các lớp chuẩn hóa (BatchNorm, LayerNorm, RMSNorm) giữ nó ổn định trong suốt quá trình huấn luyện. Nhờ cả hai mà một CNN 50 lớp hay một [[Transformer]] 100 lớp mới huấn luyện được, và trong mọi khối Transformer đều có một LayerNorm hoặc RMSNorm.

**Cần biết trước:** [[Expectation and Variance]] · [[Neural Networks]] · [[Activation Functions]] · [[Backpropagation]]<br>**Đọc tiếp:** [[Residual Connections]] · [[Dropout]] · [[CNN]] · [[Transformer]] · [[Debugging Training]]
{: .nb-path}

## Tín hiệu bùng nổ hoặc biến mất theo độ sâu {#signals-that-explode-or-vanish-with-depth}
Hãy dựng một mạng ReLU rộng 512, sâu 10 lớp, điền trọng số bằng nhiễu Gauss có kỳ vọng 0, rồi đưa vào các đầu vào theo phân phối chuẩn tắc. Sau đó nhìn vào giá trị tiền kích hoạt (pre-activation) ở các lớp 1, 5 và 10. Hình 1 làm đúng việc này với ba thang đo trọng số, chỉ khác nhau một hệ số 2 về phương sai.

<figure class="nb-fig">
<svg viewBox="0 0 600 330" width="600" role="img" aria-label="Histogram giá trị tiền kích hoạt ở các lớp 1, 5 và 10 của một mạng ReLU rộng 512 với ba thang đo khởi tạo">
<text class="tb tc" x="185" y="28">lớp 1</text>
<text class="tb tc" x="347" y="28">lớp 5</text>
<text class="tb tc" x="509" y="28">lớp 10</text>
<text class="t" x="4" y="71">σ² = 1/n</text>
<text class="ts" x="4" y="87">(quá nhỏ)</text>
<line class="ax" x1="110" y1="110" x2="260" y2="110"/>
<path class="f1" fill-opacity="0.6" d="M110,110V110H116V110H122V110H129V109H135V109H141V107H148V104H154V100H160V94H166V88H172V83H179V79H185V80H191V83H198V88H204V94H210V100H216V104H222V107H229V109H235V109H241V110H248V110H254V110H260V110Z"/>
<text class="ts" x="258" y="50" text-anchor="end">std 1</text>
<line class="ax" x1="272" y1="110" x2="422" y2="110"/>
<path class="f1" fill-opacity="0.6" d="M272,110V110H278V110H284V110H291V110H297V110H303V110H310V110H316V110H322V110H328V109H334V89H341V40H347V40H353V92H360V109H366V110H372V110H378V110H384V110H391V110H397V110H403V110H410V110H416V110H422V110Z"/>
<text class="ts" x="420" y="50" text-anchor="end">std 0.25</text>
<line class="ax" x1="434" y1="110" x2="584" y2="110"/>
<path class="f1" fill-opacity="0.6" d="M434,110V110H440V110H446V110H453V110H459V110H465V110H472V110H478V110H484V110H490V110H496V110H503V40H509V40H515V110H522V110H528V110H534V110H540V110H546V110H553V110H559V110H565V110H572V110H578V110H584V110Z"/>
<text class="ts" x="582" y="50" text-anchor="end">std 0.034</text>
<text class="t" x="4" y="171">σ² = 2/n</text>
<text class="ts" x="4" y="187">(He)</text>
<line class="ax" x1="110" y1="210" x2="260" y2="210"/>
<path class="f3" fill-opacity="0.6" d="M110,210V209H116V209H122V208H129V207H135V205H141V203H148V201H154V198H160V194H166V192H172V189H179V188H185V188H191V189H198V192H204V194H210V198H216V200H222V203H229V205H235V207H241V208H248V209H254V209H260V210Z"/>
<text class="ts" x="258" y="150" text-anchor="end">std 1.4</text>
<line class="ax" x1="272" y1="210" x2="422" y2="210"/>
<path class="f3" fill-opacity="0.6" d="M272,210V209H278V209H284V208H291V207H297V206H303V204H310V202H316V199H322V196H328V193H334V190H341V188H347V188H353V189H360V191H366V194H372V197H378V200H384V203H391V205H397V206H403V208H410V209H416V209H422V210Z"/>
<text class="ts" x="420" y="150" text-anchor="end">std 1.5</text>
<line class="ax" x1="434" y1="210" x2="584" y2="210"/>
<path class="f3" fill-opacity="0.6" d="M434,210V210H440V209H446V209H453V207H459V205H465V203H472V200H478V198H484V195H490V192H496V190H503V187H509V187H515V188H522V191H528V194H534V198H540V201H546V204H553V206H559V207H565V208H572V209H578V209H584V210Z"/>
<text class="ts" x="582" y="150" text-anchor="end">std 1.4</text>
<text class="t" x="4" y="271">σ² = 4/n</text>
<text class="ts" x="4" y="287">(quá lớn)</text>
<line class="ax" x1="110" y1="310" x2="260" y2="310"/>
<path class="f2" fill-opacity="0.6" d="M110,310V308H116V307H122V306H129V304H135V303H141V301H148V300H154V298H160V297H166V296H172V295H179V294H185V294H191V295H198V296H204V297H210V298H216V300H222V301H229V303H235V304H241V306H248V307H254V308H260V310Z"/>
<text class="ts" x="258" y="250" text-anchor="end">std 2</text>
<line class="ax" x1="272" y1="310" x2="422" y2="310"/>
<path class="f2" fill-opacity="0.6" d="M272,310V307H278V306H284V306H291V306H297V306H303V306H310V306H316V306H322V306H328V306H334V306H341V306H347V306H353V306H360V306H366V306H372V306H378V306H384V306H391V306H397V306H403V306H410V306H416V307H422V310Z"/>
<text class="ts" x="420" y="250" text-anchor="end">std 8</text>
<line class="ax" x1="434" y1="310" x2="584" y2="310"/>
<path class="f2" fill-opacity="0.6" d="M434,310V309H440V309H446V309H453V309H459V309H465V309H472V309H478V309H484V309H490V309H496V309H503V309H509V309H515V309H522V309H528V309H534V309H540V309H546V309H553V309H559V309H565V309H572V309H578V309H584V310Z"/>
<text class="ts" x="582" y="250" text-anchor="end">std 38</text>
<text class="ts tc" x="347.0" y="324">mỗi ô: giá trị tiền kích hoạt từ −4 đến 4 (mọi ô cùng một trục)</text>
</svg>
<figcaption>Hình 1. Giá trị tiền kích hoạt của một mạng ReLU rộng 512, 10 lớp, với trọng số Gauss có phương sai σ², ghi ở bên trái mỗi hàng (n = 512; một lần mô phỏng, 2,000 đầu vào; mọi ô có cùng trục ngang, từ −4 đến 4). Gai nhọn cao nhất bị cắt ở phía trên. Khởi tạo He là σ² = 2/n.</figcaption>
</figure>

Với thang đo nhỏ, mỗi lớp làm phương sai giảm một nửa: đến lớp 10, mọi giá trị dồn vào một gai nhọn tại 0 (độ lệch chuẩn 0.03). Với thang đo lớn, mỗi lớp làm phương sai tăng gấp đôi: đến lớp 10, độ lệch chuẩn khoảng 38 và gần như mọi giá trị đều nằm ngoài biểu đồ. Chỉ thang đo ở giữa giữ được phân phối như nhau ở mọi độ sâu.

Gradient cũng chịu cảnh y như vậy, vì lượt ngược (backward pass) nhân với chính các ma trận trọng số đó (đã chuyển vị). Một mạng có activation biến mất thì gradient ở các lớp đầu cũng biến mất, còn một mạng có activation bùng nổ sẽ sinh ra inf và NaN. Cả hai đều không huấn luyện được. Phần còn lại của bài nói về hai công cụ ngăn chặn chuyện này: chọn thang đo trọng số lúc bắt đầu (**khởi tạo**, initialization) và chuẩn hóa lại activation trong lúc huấn luyện (**chuẩn hóa**, normalization).

Hình 2 vẽ cả hai lượt cho một mạng sâu hơn và hẹp hơn (50 lớp, mỗi lớp 100 nơ-ron ReLU, phương sai trọng số $$\sigma^2$$ cố định từ trước). Phương sai ở lượt xuôi (forward pass) thay đổi cùng một hệ số ở mọi lớp, nên trên thang log nó đi theo một đường thẳng. Lượt ngược sau đó tiếp nối xu hướng ấy theo cùng chiều: gradient đến được các lớp đầu lệch đi hàng chục bậc độ lớn, trừ khi $$\sigma^2 = 2/100 = 0.02$$, đúng giá trị của khởi tạo He.

<figure class="nb-fig">
<img src="/assets/img/notebook/normalization-variance-forward-backward.png" alt="Hai đồ thị với trục đứng thang log từ 10 mũ trừ 100 đến 10 mũ 100, trục ngang là lớp từ 0 đến 50. Trái, lượt xuôi: phương sai của các nơ-ron ẩn là các mũi tên thẳng từ lớp 0 đến 50 với phương sai trọng số 1.0, 0.1, 0.02, 0.01 và 0.001; phương sai lớn thì đi lên, nhỏ thì đi xuống, 0.02 nằm ngang. Phải, lượt ngược: phương sai gradient là các mũi tên chạy từ lớp 50 về lớp 0, mỗi mũi tên tiếp nối xu hướng của đường lượt xuôi tương ứng, và 0.02 vẫn nằm ngang." width="620" loading="lazy">
<figcaption>Hình 2. Một mạng ReLU 50 lớp, 100 nơ-ron mỗi lớp, trọng số có phương sai σ² từ 0.001 đến 1.0 (trục đứng thang log). (a) Phương sai của activation dọc theo lượt xuôi. (b) Phương sai của gradient dọc theo lượt ngược (mũi tên liền, từ lớp 50 về lớp 0; các đường nét đứt lặp lại lượt xuôi). Chỉ σ² = 0.02 = 2/n, tức khởi tạo He, giữ cả hai nằm ngang. Trục ghi là phương sai, nhưng các giá trị được vẽ là căn bậc hai của nó, tức độ lệch chuẩn: với σ² = 1, mỗi lớp nhân phương sai với nσ²/2 = 50, nên đến lớp 50 phải là 50⁵⁰ ≈ 10⁸⁵, trong khi đường vẽ dừng ở gần 10⁴².
<span class="nb-credit">Nguồn: Simon J. D. Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 7.7. CC BY-NC-ND 4.0.</span></figcaption>
</figure>

## Tính phương sai qua một lớp {#variance-bookkeeping-for-one-layer}
Vì sao phương sai thay đổi một hệ số cố định qua mỗi lớp? Xét một lớp tuyến tính $$z = W h$$ với đầu vào $$h \in \mathbb{R}^{n}$$. Giả sử các trọng số $$W_{ij}$$ độc lập, có kỳ vọng 0 và phương sai $$\sigma_w^2$$, đồng thời độc lập với $$h$$. Một đầu ra là tổng của $$n$$ số hạng:

$$
z_i = \sum_{j=1}^{n} W_{ij} h_j .
$$

Mỗi số hạng có kỳ vọng $$\mathbb{E}[W_{ij}] \, \mathbb{E}[h_j] = 0$$. Phương sai của nó là

$$
\mathrm{Var}(W_{ij} h_j) = \mathbb{E}[W_{ij}^2 h_j^2] = \mathbb{E}[W_{ij}^2] \, \mathbb{E}[h_j^2] = \sigma_w^2 \, \mathbb{E}[h_j^2] .
$$

Các số hạng không tương quan với nhau (mỗi số hạng có trọng số riêng với kỳ vọng 0), nên phương sai của chúng cộng lại được ([[Expectation and Variance]]):

$$
\mathrm{Var}(z_i) = n \, \sigma_w^2 \, \mathbb{E}[h_j^2] .
$$

Đây là dòng mấu chốt. Phương sai đầu ra bằng số đầu vào (fan-in) $$n$$, nhân phương sai trọng số, nhân bình phương trung bình của đầu vào. Hàm kích hoạt quyết định thừa số cuối:

- **tanh**: gần 0 nó gần như là hàm đồng nhất, nên $$\mathbb{E}[h^2] \approx \mathrm{Var}(z_{\text{prev}})$$ và hệ số mỗi lớp là $$n \sigma_w^2$$.
- **ReLU** đưa nửa âm của một đầu vào đối xứng về 0, giữ lại một nửa mô-men bậc hai của nó: $$\mathbb{E}[h^2] = \tfrac12 \mathrm{Var}(z_{\text{prev}})$$, và hệ số là $$n \sigma_w^2 / 2$$.

Sau $$L$$ lớp, phương sai được nhân với hệ số đó mũ $$L$$. Với ReLU và $$\sigma_w^2 = 1/n$$, hệ số là $$1/2$$, nên mỗi lớp nhân độ lệch chuẩn với $$\sqrt{1/2} \approx 0.707$$; sau chín lớp nữa nó chỉ còn khoảng $$0.707^9 \approx 0.044$$ lần giá trị ở lớp 1 (mô phỏng trong Hình 1 cho 0.034). Với $$\sigma_w^2 = 4/n$$, hệ số là 2 và độ lệch chuẩn tăng $$1.414$$ lần mỗi lớp.

## Khởi tạo Xavier và He {#xavier-and-he-initialization}
Đặt hệ số đúng bằng 1, ta được hai cách khởi tạo chuẩn:

$$
\text{Xavier/Glorot (tanh):} \quad \sigma_w^2 = \frac{1}{n_{\text{in}}}, \qquad \text{He/Kaiming (ReLU):} \quad \sigma_w^2 = \frac{2}{n_{\text{in}}} .
$$

Các lựa chọn này giữ cho tín hiệu ở lượt *xuôi* ổn định. Lượt **ngược** cho thêm một điều kiện thứ hai:

1. Gradient theo $$h$$ là $$W^\top g$$, với $$g = \partial L / \partial z$$ ([[Backpropagation]]). Mỗi phần tử của nó là một tổng trên $$n_{\text{out}}$$ đầu ra, trong khi mỗi phần tử của $$z$$ là một tổng trên $$n_{\text{in}}$$ đầu vào.
2. Vì vậy cùng phép tính đó cho hệ số $$n_{\text{out}} \sigma_w^2$$ ở mỗi lớp (nhân thêm $$\tfrac12$$ với ReLU, vì độ dốc của nó bằng 0 trong một nửa số trường hợp).
3. Muốn lượt xuôi ổn định thì cần $$\sigma_w^2 \propto 1/n_{\text{in}}$$, muốn lượt ngược ổn định thì cần $$\sigma_w^2 \propto 1/n_{\text{out}}$$. Khi hai độ rộng khác nhau, một lớp không thể thỏa mãn cả hai.

Lấy một lớp tanh có 400 đầu vào và 100 đầu ra. Lượt xuôi cần $$\sigma_w^2 = 1/400 = 0.0025$$ còn lượt ngược cần $$1/100 = 0.01$$. Glorot và Bengio dung hòa bằng trung bình điều hòa, $$\sigma_w^2 = 2/(n_{\text{in}} + n_{\text{out}})$$, ở đây là $$2/500 = 0.004$$. Đó là ý nghĩa của "khởi tạo Xavier" trong hầu hết các thư viện.

He và cộng sự chỉ ra rằng với ReLU, chỉ cần một trong hai điều kiện là đủ. Với $$\sigma_w^2 = 2/n_{\text{in}}$$, mỗi lớp nhân phương sai của gradient với $$n_{\text{out}} / n_{\text{in}}$$, tức độ rộng đầu ra chia cho độ rộng đầu vào của nó. Độ rộng đầu ra của lớp này chính là độ rộng đầu vào của lớp kế tiếp, nên các tỉ số này triệt tiêu nhau trong tích trên toàn mạng. Với hai lớp đi từ độ rộng 400 xuống 100 rồi lên 200, tích là $$\tfrac{100}{400} \cdot \tfrac{200}{100} = \tfrac{200}{400}$$. Chỉ còn lại độ rộng cuối chia cho độ rộng đầu: một hằng số duy nhất, dù mạng có bao nhiêu lớp.

Ba điểm thực hành:

- **Phân phối đều hay Gauss không quan trọng**, chỉ phương sai là quan trọng. Phân phối đều trên $$[-a, a]$$ có phương sai $$a^2/3$$, nên He-uniform dùng $$a = \sqrt{6 / n_{\text{in}}}$$.
- **Với phép tích chập**, fan-in là $$k^2 C_{\text{in}}$$, tức số trọng số mà mỗi đầu ra đọc vào ([[CNN]]).
- **Mặc định của thư viện có thể khác.** `nn.Linear` của PyTorch lấy trọng số theo phân phối đều với $$a = 1/\sqrt{n_{\text{in}}}$$, nên $$\sigma_w^2 = 1/(3 n_{\text{in}})$$ và mỗi lớp ReLU nhân phương sai với $$1/6$$ thay vì 1. Các lớp chuẩn hóa che đi điều này; một mạng sâu không có chúng thì cần gọi thẳng `nn.init.kaiming_normal_(layer.weight)`.

**Bias** bắt đầu từ 0. **Trọng số bằng 0** thì không được: mọi nơ-ron trong một lớp sẽ tính cùng một hàm và nhận cùng một gradient, nên chúng sẽ giống hệt nhau mãi mãi. Khởi tạo ngẫu nhiên phá vỡ sự đối xứng này, còn thang đo phù hợp giúp mạng huấn luyện được.

### Khởi tạo trong Transformer {#initialization-in-transformers}
Các mô hình ngôn ngữ lớn thường dùng một độ lệch chuẩn nhỏ cố định (GPT-2 dùng 0.02) thay vì một công thức theo fan-in, và dựa vào các lớp chuẩn hóa để giữ thang đo của những gì mỗi lớp con đọc vào. Chúng cũng điều chỉnh theo độ sâu.

Trong một mạng [[Residual Connections|residual]] (bài tiếp theo), mỗi nhánh gồm vài lớp *cộng* đầu ra của mình vào một vector chạy dọc mạng, gọi là luồng residual (residual stream), thay vì thay thế vector đó. Mỗi khối Transformer có hai nhánh như vậy, attention và MLP. Với $$N$$ nhánh, luồng residual là tổng của $$N$$ đầu ra, nên lúc khởi tạo phương sai của nó tăng theo $$N$$: 24 nhánh có phương sai 1 cộng thêm phương sai khoảng 24. Vì vậy GPT-2 nhân trọng số của phép chiếu đầu ra trong mỗi nhánh với $$1/\sqrt{N}$$. Khi đó mỗi nhánh cộng thêm phương sai $$1/N$$, và cả $$N$$ nhánh cộng thêm khoảng 1, dù mạng sâu bao nhiêu.

Một cách làm tương tự cho ResNet là đặt hệ số thang đo cuối cùng $$\gamma$$ của mỗi nhánh residual bằng 0 ($$\gamma$$ thuộc về batch normalization, ở mục dưới). Khi đó lúc đầu mọi nhánh đều cho ra 0, nên mọi khối khởi đầu như hàm đồng nhất.

Còn thang khởi tạo và learning rate nên thay đổi thế nào theo *độ rộng* là chủ đề của μP ([[Hyperparameter Tuning]]).

## Batch normalization {#batch-normalization}
Khởi tạo chỉ kiểm soát được bước 0. Khi trọng số thay đổi, thang đo của đầu vào mỗi lớp cũng trôi dần, và mỗi lớp phải liên tục thích nghi với một phân phối đầu vào đang thay đổi. **Batch normalization** (Ioffe và Szegedy, 2015) chuẩn hóa lại activation ở mọi bước.

Với một đặc trưng (một nơ-ron ẩn, hoặc một kênh của phép tích chập), lấy các giá trị $$x_1, \dots, x_B$$ của nó trên $$B$$ ví dụ trong mini-batch (với tích chập thì lấy trên cả mọi vị trí không gian). Khi đó

$$
\mu = \frac{1}{B} \sum_{b=1}^{B} x_b, \qquad \sigma^2 = \frac{1}{B} \sum_{b=1}^{B} (x_b - \mu)^2 ,
$$

$$
\hat{x}_b = \frac{x_b - \mu}{\sqrt{\sigma^2 + \epsilon}}, \qquad y_b = \gamma \, \hat{x}_b + \beta .
$$

Ở đây $$\epsilon$$ (khoảng $$10^{-5}$$) để tránh chia cho 0, còn $$\gamma$$, $$\beta$$ được học riêng cho từng đặc trưng. Chúng thật sự cần thiết: chẳng hạn, nếu ép mọi đặc trưng về kỳ vọng 0 và phương sai 1 thì một hàm sigmoid phía sau sẽ luôn bị giữ ở vùng giữa, gần như tuyến tính. Với $$\gamma = \sigma$$ và $$\beta = \mu$$, lớp này có thể hoàn tác hoàn toàn việc chuẩn hóa, nên nó không mất gì về khả năng biểu diễn; điều thay đổi là giờ thang đo do hai tham số quyết định, thay vì do tác động chung của tất cả các lớp trước đó.

**Tính tay.** Một đặc trưng nhận các giá trị $$(2, 4, 6, 8)$$ trên một batch gồm 4 ví dụ. Kỳ vọng $$\mu = 5$$. Phương sai $$\sigma^2 = (9 + 1 + 1 + 9)/4 = 5$$, nên $$\sigma = 2.236$$. Sau chuẩn hóa: $$\hat{x} = (-1.342, -0.447, 0.447, 1.342)$$. Với $$\gamma = 2$$, $$\beta = 1$$, đầu ra là $$(-1.683, 0.106, 1.894, 3.683)$$: trung bình 1, độ lệch chuẩn 2, đúng như lớp đã chọn.

### Lúc huấn luyện và lúc đánh giá {#training-versus-evaluation}
Lúc test, có thể chỉ có một ví dụ duy nhất, và dự đoán cho nó không nên phụ thuộc vào những gì khác có trong batch. Vì vậy trong lúc huấn luyện, BatchNorm lưu **trung bình trượt** (running average) của $$\mu$$ và $$\sigma^2$$ (trong PyTorch, $$\text{running} \leftarrow 0.9 \cdot \text{running} + 0.1 \cdot \text{batch}$$) và dùng chúng, ở dạng cố định, khi đánh giá. Do đó lớp này chạy khác nhau ở hai chế độ, và quên chuyển mô hình sang chế độ eval là một bug kinh điển: dự đoán thay đổi theo batch.

Sự phụ thuộc vào batch còn gây ra các vấn đề khác. Với batch nhỏ (2 đến 8 ảnh, chuyện thường gặp trong phát hiện vật thể, phân đoạn ảnh và các bài toán ảnh độ phân giải cao), thống kê của batch bị nhiễu và độ chính xác giảm. Đầu ra của mỗi ví dụ phụ thuộc vào các ví dụ khác trong cùng batch, điều này làm rò rỉ thông tin trong một số thiết lập (chẳng hạn contrastive learning) và làm phức tạp việc huấn luyện trên nhiều GPU, nơi mỗi thiết bị chỉ thấy một phần batch trừ khi thống kê được đồng bộ. Còn với các chuỗi có độ dài khác nhau, không rõ nên lấy trung bình trên cái gì.

### Vì sao nó có ích {#why-it-helps}
Động lực ban đầu là giảm "internal covariate shift" (dịch chuyển hiệp biến nội tại), tức sự trôi dần của phân phối đầu vào ở mỗi lớp. Các thí nghiệm sau này đặt nghi vấn đó có phải là cơ chế thật sự hay không; một cách giải thích khác được trích dẫn nhiều là BatchNorm làm mặt loss trơn hơn, nhờ đó learning rate lớn hơn vẫn ổn định. Có một tác dụng chứng minh được dễ dàng.

**Thang đo của trọng số không còn quan trọng.** Nhân đôi các trọng số đi vào một lớp BatchNorm thì các giá trị $$W h$$, trung bình và độ lệch chuẩn của chúng đều tăng gấp đôi. Phép chia sau đó khử mất số 2. Điều này đúng với mọi hệ số $$a > 0$$:

$$
\mathrm{BN}(a W h) = \frac{a W h - a \mu}{a \sigma} = \mathrm{BN}(W h)
$$

(bỏ qua $$\epsilon$$). Chỉ *hướng* của $$W$$ ảnh hưởng đến đầu ra.

**Điều này làm gì với một bước huấn luyện.**

1. Kéo dài hay thu ngắn $$W$$ không làm loss thay đổi, nên gradient không có thành phần nào dọc theo $$W$$: nó vuông góc với $$W$$.
2. Gradient co lại theo $$1/\lVert W \rVert$$. Khi vector trọng số dài gấp đôi, cùng một bước nhỏ chỉ làm nó xoay đi một nửa, nên loss cũng chỉ thay đổi một nửa.
3. Vì vậy một bước có độ dài tỉ lệ với $$\eta / \lVert W \rVert$$, và nó làm xoay một vector có độ dài $$\lVert W \rVert$$. Bước nhảy *hiệu dụng* theo hướng của $$W$$ là $$\eta / \lVert W \rVert^2$$.

Nếu vector trọng số dài gấp đôi, bước hiệu dụng nhỏ đi 4 lần: khi trọng số lớn lên, việc học tự động chậm lại. Đây là một phần lý do mạng có BatchNorm chịu được learning rate cao.

Với BatchNorm, weight decay có một tác dụng khác thường. Nó hoàn toàn không chính quy hóa hàm số, vì thang đo của $$W$$ không có ảnh hưởng gì. Nó làm $$\lVert W \rVert$$ nhỏ đi và nhờ đó *tăng* learning rate hiệu dụng.

## Layer normalization {#layer-normalization}
**Layer normalization** (Ba, Kiros và Hinton, 2016) chuẩn hóa theo trục còn lại: trên $$d$$ đặc trưng của **một** ví dụ, thay vì trên cả batch cho một đặc trưng. Với một vector token $$x \in \mathbb{R}^{d}$$,

$$
\mu = \frac{1}{d} \sum_{i=1}^{d} x_i, \qquad \sigma^2 = \frac{1}{d} \sum_{i=1}^{d} (x_i - \mu)^2, \qquad \mathrm{LN}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta ,
$$

với $$\gamma, \beta \in \mathbb{R}^{d}$$ được học. Mỗi ví dụ được chuẩn hóa riêng, nên phép tính giống hệt nhau lúc huấn luyện và lúc đánh giá, chạy được với batch size 1, và xử lý độc lập từng vị trí của một chuỗi có độ dài thay đổi. Đó là lý do nó trở thành phép chuẩn hóa chuẩn của [[RNN]] và [[Transformer]].

**Tính tay.** $$x = (1, 2, 3, 6)$$, với $$\gamma = 1$$, $$\beta = 0$$ và $$\epsilon \approx 0$$:

1. Trung bình: $$\mu = 12/4 = 3$$.
2. Độ lệch: $$(-2, -1, 0, 3)$$; bình phương $$(4, 1, 0, 9)$$; phương sai $$\sigma^2 = 14/4 = 3.5$$.
3. Độ lệch chuẩn $$\sigma = \sqrt{3.5} = 1.871$$.
4. Đầu ra: $$(-2, -1, 0, 3)/1.871 = (-1.069, -0.535, 0, 1.604)$$.

Nhân $$x$$ với 10 thì đầu ra vẫn y nguyên: LayerNorm bỏ đi thang đo và độ dời của vector, chỉ giữ lại *hình dạng* của nó.

### RMSNorm {#rmsnorm}
**RMSNorm** bỏ qua bước trừ trung bình và bước dịch chuyển:

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}} .
$$

Với $$x = (1, 2, 3, 6)$$: bình phương trung bình $$(1 + 4 + 9 + 36)/4 = 12.5$$, RMS $$3.536$$, đầu ra $$(0.283, 0.566, 0.849, 1.697)$$. Nó giữ nguyên trung bình (ở đây là dương) và chỉ cố định thang đo. Hóa ra bước trừ trung bình không giúp được bao nhiêu, và bỏ nó đi tiết kiệm được một phép tính tổng (reduction) trên $$d$$ chiều mỗi lần gọi. Llama và phần lớn các LLM hiện nay dùng RMSNorm.

### Mỗi phương pháp chuẩn hóa theo trục nào {#which-axes-each-method-uses}
Các biến thể chỉ khác nhau ở chỗ trung bình và phương sai được lấy trên những trục nào. Với activation có kích thước (batch $$B$$, kênh $$C$$, chiều cao, chiều rộng), hoặc (batch, token, đặc trưng) với dữ liệu chuỗi:

| phương pháp | thống kê lấy trên | phụ thuộc batch | dùng điển hình |
|---|---|---|---|
| BatchNorm | batch (và các vị trí không gian), cho từng kênh | có | CNN với batch lớn |
| LayerNorm | mọi đặc trưng của một ví dụ (một token) | không | Transformer, RNN |
| GroupNorm | các nhóm kênh (và không gian), cho từng ví dụ | không | CNN với batch nhỏ, U-Net trong diffusion model |
| RMSNorm | các đặc trưng của một token, không trừ trung bình | không | các LLM hiện đại |

Hình 3 vẽ các lựa chọn này trên một tensor activation có trục batch, trục kênh và trục vị trí: các ô được tô màu là những ô được lấy trung bình chung với nhau để cho ra một giá trị trung bình và một phương sai.

<figure class="nb-fig">
<img src="/assets/img/notebook/normalization-batch-layer-group-norm.png" alt="Năm khối lập phương gồm các ô xám với các trục ghi position, channel và batch index, mỗi khối có một phần khác nhau được tô cam. BatchNorm: một kênh trên mọi phần tử của batch và mọi vị trí. GhostNorm: một kênh trên một phần của batch. LayerNorm: mọi kênh và mọi vị trí của một phần tử trong batch. GroupNorm: một nhóm kênh của một phần tử trong batch. InstanceNorm: một kênh của một phần tử trong batch." width="640" loading="lazy">
<figcaption>Hình 3. Những phần tử nào dùng chung thống kê. (a) BatchNorm: một kênh, trên toàn bộ batch và mọi vị trí. (b) GhostNorm: như trên, nhưng trên một batch con. (c) LayerNorm: một ví dụ, trên mọi kênh và mọi vị trí (Transformer chuẩn hóa riêng từng vị trí, nên ở đó chỉ các kênh của cùng một vị trí dùng chung thống kê). (d) GroupNorm: một ví dụ, một nhóm kênh. (e) InstanceNorm: một ví dụ, một kênh. Chỉ (a) và (b) trộn lẫn các ví dụ khác nhau, đó là lý do chúng hành xử khác nhau lúc huấn luyện và lúc đánh giá.
<span class="nb-credit">Nguồn: Simon J. D. Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 11.14 (trong sách được phỏng theo Wu và He, 2018). CC BY-NC-ND 4.0.</span></figcaption>
</figure>

## Gradient đi qua một lớp chuẩn hóa {#the-gradient-through-a-normalization-layer}
Chuẩn hóa cũng thay đổi lượt ngược. Có hai kiểu thay đổi ở đầu vào $$x$$ không ảnh hưởng gì đến đầu ra đã chuẩn hóa: cộng cùng một số vào mọi tọa độ, và kéo giãn mọi độ lệch so với trung bình theo cùng một hệ số. Vì vậy gradient không nên đòi hỏi kiểu nào trong hai kiểu đó, và công thức cho thấy đúng là như vậy.

Gọi $$\hat{x} = (x - \mu)/\sigma$$ trên $$d$$ tọa độ và $$g = \partial L / \partial \hat{x}$$ là gradient đi vào. Lấy đạo hàm qua cả $$\mu$$ và $$\sigma$$ (cả hai đều phụ thuộc vào mọi $$x_i$$) ta được

$$
\frac{\partial L}{\partial x} = \frac{1}{\sigma} \Big( g - \mathrm{mean}(g) \, \mathbf{1} - \mathrm{mean}(g \odot \hat{x}) \, \hat{x} \Big) .
$$

Hãy đọc từng số hạng:

- Trừ đi $$\mathrm{mean}(g)$$ loại bỏ phần làm mọi tọa độ dịch chuyển cùng nhau.
- Trừ đi số hạng $$\hat{x}$$ loại bỏ phần làm $$x$$ giãn ra quanh trung bình của nó.
- Thừa số $$1/\sigma$$ triệt tiêu thang đo của đầu vào: một lớp có đầu vào lớn gấp 10 lần sẽ nhận gradient nhỏ đi 10 lần.

**Tính tay.** Lấy $$x = (1, 1, 3, 3)$$, nên $$\mu = 2$$, $$\sigma = 1$$ và $$\hat{x} = (-1, -1, 1, 1)$$. Cho gradient đi vào là $$g = (1, 0, 0, 3)$$.

1. $$\mathrm{mean}(g) = 4/4 = 1$$. Trừ đi, còn lại $$(0, -1, -1, 2)$$.
2. $$\mathrm{mean}(g \odot \hat{x}) = (-1 + 0 + 0 + 3)/4 = 0.5$$. Trừ đi $$0.5 \, \hat{x}$$, còn lại $$(0.5, -0.5, -1.5, 1.5)$$.
3. Chia cho $$\sigma = 1$$ không thay đổi gì, nên đây chính là gradient theo $$x$$.

Các phần tử của nó có tổng bằng 0, nên nó không làm $$x$$ dịch chuyển; tích vô hướng của nó với $$\hat{x}$$ là $$-0.5 + 0.5 - 1.5 + 1.5 = 0$$, nên nó không làm $$x$$ giãn ra. Các framework cài đặt đúng công thức này, và chính nó giữ cho thang đo của gradient ổn định khi đi ngược qua nhiều lớp đã chuẩn hóa.

## Đặt lớp chuẩn hóa ở đâu {#where-the-normalization-goes}
Trong một khối CNN, thứ tự thường gặp là tích chập, BatchNorm, ReLU. Trong Transformer, thiết kế ban đầu chuẩn hóa *sau* khi cộng residual (post-norm); phần lớn các mô hình từ GPT-2 trở đi chuyển sang chuẩn hóa đầu vào của mỗi lớp con (pre-norm), để đường residual không bị phép chuẩn hóa nào chen vào, nhờ đó các mạng rất sâu huấn luyện ổn định. Một số mô hình gần đây chuẩn hóa thêm đầu ra của mỗi lớp con trước khi cộng (Gemma 2 và 3), hoặc chỉ chuẩn hóa đầu ra đó (OLMo 2); trong các thiết kế này, đường residual vẫn không có phép chuẩn hóa nào chen vào. Sự khác biệt này chỉ có ý nghĩa khi xét cùng với [[Residual Connections]], và bài [[Transformer]] so sánh hai cách này.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Áp dụng LayerNorm (với $$\gamma = 1$$, $$\beta = 0$$, $$\epsilon \approx 0$$) rồi RMSNorm (với $$\gamma = 1$$) cho $$x = (1, 1, 3, 3)$$.</summary>

LayerNorm: trung bình 2, độ lệch $$(-1, -1, 1, 1)$$, phương sai 1, nên đầu ra là $$(-1, -1, 1, 1)$$. RMSNorm: bình phương trung bình $$(1 + 1 + 9 + 9)/4 = 5$$, RMS $$\sqrt{5} \approx 2.236$$, nên đầu ra là $$(0.447, 0.447, 1.342, 1.342)$$. RMSNorm giữ nguyên trung bình dương và chỉ cố định thang đo.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một phép tích chập $$3 \times 3$$ với 64 kênh đầu vào, theo sau là ReLU. Khởi tạo He cho độ lệch chuẩn của trọng số bằng bao nhiêu?</summary>

Fan-in là $$k^2 C_{\text{in}} = 9 \cdot 64 = 576$$, nên $$\sigma_w^2 = 2/576 = 1/288$$ và $$\sigma_w \approx 0.059$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn huấn luyện một mạng phân đoạn ảnh trên ảnh lớn, và mỗi bước chỉ vừa 2 ảnh trong bộ nhớ GPU. Bạn sẽ chọn cách chuẩn hóa nào, và vì sao không dùng BatchNorm?</summary>

GroupNorm (hoặc LayerNorm), vì chúng tính thống kê bên trong từng ví dụ. Với hai ví dụ mỗi batch, trung bình và phương sai của BatchNorm là những ước lượng rất nhiễu, và độ chính xác giảm (xem [Mỗi phương pháp chuẩn hóa theo trục nào](#which-axes-each-method-uses)).

</details>

## Tìm hiểu thêm {#learn-more}
- [CS231n course notes](https://cs231n.github.io/): "Neural Networks Part 2: Setting up the Data and the Loss", các phần về khởi tạo trọng số và batch normalization.
- [Dive into Deep Learning](https://d2l.ai/): các mục "Numerical Stability and Initialization" (ổn định số học và khởi tạo) và "Normalization Layers" (các lớp chuẩn hóa).
- [Understanding Deep Learning](https://udlbook.github.io/udlbook/): chương 7 (Gradients and initialization) và chương 11 (Residual networks, bao gồm batch normalization).
