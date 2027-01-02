---
title: Initialization and Normalization
subtitle: "Khởi tạo và chuẩn hóa"
updated: 2027-01-02
order: 4
tags: [deep-learning]
aliases: [Layer Normalization, Batch Normalization]
---
> **Vì sao quan trọng?** Trong một mạng sâu, mỗi lớp nhân các số nó nhận được với trọng số của mình. Sau nhiều lớp, các số này có thể trở nên cực lớn hoặc cực nhỏ, và khi đó không huấn luyện được mạng nữa. Có hai công cụ ngăn chuyện này. **Khởi tạo** chọn độ lớn của các trọng số ngẫu nhiên ban đầu, để các số có độ lớn phù hợp trước bước huấn luyện đầu tiên. **Các lớp chuẩn hóa** (BatchNorm, LayerNorm, RMSNorm) chỉnh lại thang đo của các số trong suốt quá trình huấn luyện. Phần lớn các mạng xử lý ảnh có từ 50 lớp trở lên dùng những lớp như vậy, và mọi khối của [[Transformer]], mạng đứng sau các mô hình ngôn ngữ ngày nay, cũng thế.

**Cần biết trước:** [[Expectation and Variance]] · [[Neural Networks]] · [[Activation Functions]] · [[Backpropagation]]<br>**Đọc tiếp:** [[Residual Connections]] · [[Dropout]] · [[CNN]] · [[Transformer]] · [[Debugging Training]]
{: .nb-path}

## Tín hiệu bùng nổ hoặc biến mất theo độ sâu {#signals-that-explode-or-vanish-with-depth}
Hãy dựng một mạng 10 lớp, mỗi lớp 512 nơ-ron, với hàm kích hoạt ReLU. Lấy ngẫu nhiên mỗi trọng số từ phân phối chuẩn có trung bình 0 và phương sai $$\sigma^2$$. Đầu vào là các số ngẫu nhiên có trung bình 0 và phương sai 1. Sau đó nhìn vào các giá trị tiền kích hoạt (pre-activation), tức các số mà mỗi lớp tính ra trước khi qua ReLU. Hình 1 cho thấy chúng phân bố ra sao ở các lớp 1, 5 và 10, với ba giá trị của $$\sigma^2$$. Mỗi giá trị gấp đôi giá trị trước.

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
<figcaption>Hình 1. Giá trị tiền kích hoạt của một mạng ReLU rộng 512, 10 lớp, với trọng số Gauss có phương sai σ², ghi ở bên trái mỗi hàng (n = 512; một lần mô phỏng, 2,000 đầu vào; mọi ô có cùng trục ngang, từ −4 đến 4). "std" là độ lệch chuẩn, khoảng cách điển hình so với trung bình 0. Gai nhọn cao nhất bị cắt ở phía trên. Khởi tạo He là σ² = 2/n.</figcaption>
</figure>

Với $$\sigma^2 = 1/n$$, mỗi lớp làm phương sai giảm một nửa. Ở lớp 10, mọi giá trị nằm sát 0, với độ lệch chuẩn chỉ 0.034. Với $$\sigma^2 = 4/n$$, mỗi lớp làm phương sai tăng gấp đôi. Ở lớp 10, độ lệch chuẩn khoảng 38, và gần như mọi giá trị nằm ngoài khoảng từ −4 đến 4 mà hình vẽ. Chỉ với $$\sigma^2 = 2/n$$ thì phân phối mới gần như giữ nguyên ở mọi lớp.

Gradient cũng gặp vấn đề này, vì lượt ngược (backward pass) nhân với chính các ma trận trọng số đó (đã chuyển vị). Nếu các số trong mạng co dần về 0, gradient của các lớp đầu cũng vậy, và các lớp này không học được. Nếu các số trở nên quá lớn, máy tính không lưu được chúng nữa và ghi "vô cực" (inf) hoặc "không phải số" (NaN), và việc huấn luyện hỏng hẳn. Phần còn lại của bài giải thích cách khởi tạo (initialization) và chuẩn hóa (normalization) ngăn cả hai chuyện này.

Hình 2 vẽ lượt xuôi và lượt ngược cho một mạng sâu hơn: 50 lớp, mỗi lớp 100 nơ-ron ReLU. Mỗi đường ứng với một phương sai trọng số $$\sigma^2$$. Ở lượt xuôi (trái), mỗi lớp nhân phương sai với cùng một hệ số. Trên trục logarit, nơi các nấc bằng nhau ứng với các hệ số nhân bằng nhau, điều này cho một đường thẳng. Ở lượt ngược (phải), gradient bắt đầu từ lớp 50 và tiếp tục theo cùng chiều đó. Khi về đến các lớp đầu, độ lớn điển hình của nó lệch trên $$10^{7}$$ lần, quá lớn hoặc quá nhỏ, trừ trường hợp $$\sigma^2 = 2/100 = 0.02$$, đúng giá trị của khởi tạo He.

<figure class="nb-fig">
<img src="/assets/img/notebook/normalization-variance-forward-backward.png" alt="Hai đồ thị với trục đứng thang log từ 10 mũ trừ 100 đến 10 mũ 100, trục ngang là lớp từ 0 đến 50. Trái, lượt xuôi: phương sai của các nơ-ron ẩn là các mũi tên thẳng từ lớp 0 đến 50 với phương sai trọng số 1.0, 0.1, 0.02, 0.01 và 0.001; phương sai lớn thì đi lên, nhỏ thì đi xuống, 0.02 nằm ngang. Phải, lượt ngược: phương sai gradient là các mũi tên chạy từ lớp 50 về lớp 0, mỗi mũi tên tiếp nối xu hướng của đường lượt xuôi tương ứng, và 0.02 vẫn nằm ngang." width="620" loading="lazy">
<figcaption>Hình 2. Một mạng ReLU 50 lớp, 100 nơ-ron mỗi lớp, trọng số có phương sai σ² từ 0.001 đến 1.0 (trục đứng thang log). (a) Phương sai của activation dọc theo lượt xuôi. (b) Phương sai của gradient dọc theo lượt ngược (mũi tên liền, từ lớp 50 về lớp 0; các đường nét đứt lặp lại lượt xuôi). Chỉ σ² = 0.02 = 2/n, tức khởi tạo He, giữ cả hai nằm ngang. Trục ghi là phương sai, nhưng các giá trị được vẽ là căn bậc hai của nó, tức độ lệch chuẩn: với σ² = 1, mỗi lớp nhân phương sai với nσ²/2 = 50, nên đến lớp 50 phải là 50⁵⁰ ≈ 10⁸⁵, trong khi đường vẽ dừng ở gần 10⁴².
<span class="nb-credit">Nguồn: Simon J. D. Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 7.7. CC BY-NC-ND 4.0.</span></figcaption>
</figure>

## Tính phương sai qua một lớp {#variance-bookkeeping-for-one-layer}
Vì sao mọi lớp đều làm phương sai thay đổi cùng một hệ số? Xét một lớp tuyến tính $$z = W h$$ với $$n$$ đầu vào $$h_1, \dots, h_n$$. Các trọng số $$W_{ij}$$ được lấy ngẫu nhiên, độc lập với nhau và với đầu vào, có trung bình 0 và phương sai $$\sigma_w^2$$ (chữ $$w$$ chỉ trọng số, weights). Một đầu ra là tổng của $$n$$ số hạng:

$$
z_i = \sum_{j=1}^{n} W_{ij} h_j .
$$

Ta cần hai điều về trung bình $$\mathbb{E}$$ (kỳ vọng). Trung bình của một tích các số độc lập bằng tích các trung bình của chúng. Và phương sai của một số có trung bình 0 bằng trung bình của bình phương nó. Mỗi số hạng có trung bình $$\mathbb{E}[W_{ij}] \, \mathbb{E}[h_j] = 0$$, vì trọng số có trung bình 0. Vậy phương sai của nó là

$$
\mathrm{Var}(W_{ij} h_j) = \mathbb{E}[W_{ij}^2 h_j^2] = \mathbb{E}[W_{ij}^2] \, \mathbb{E}[h_j^2] = \sigma_w^2 \, \mathbb{E}[h_j^2] .
$$

Mỗi số hạng có trọng số riêng, được lấy độc lập với trung bình 0, nên các số hạng không tương quan và phương sai của chúng cộng lại được ([[Expectation and Variance]]). Có $$n$$ số hạng như nhau:

$$
\mathrm{Var}(z_i) = n \, \sigma_w^2 \, \mathbb{E}[h_j^2] .
$$

Vậy phương sai của một đầu ra bằng số đầu vào $$n$$ (gọi là **fan-in**), nhân phương sai của trọng số, nhân trung bình bình phương của các đầu vào. Các đầu vào $$h$$ đến từ lớp trước: $$h = \phi(z_{\text{prev}})$$, trong đó $$z_{\text{prev}}$$ là các giá trị tiền kích hoạt của lớp đó. Vì vậy thừa số cuối phụ thuộc vào hàm kích hoạt $$\phi$$:

- **tanh.** Gần 0, $$\tanh(z) \approx z$$: chẳng hạn $$\tanh(0.1) \approx 0.0997$$. Vậy $$h \approx z_{\text{prev}}$$ và $$\mathbb{E}[h^2] \approx \mathrm{Var}(z_{\text{prev}})$$. Mỗi lớp nhân phương sai với $$n \sigma_w^2$$.
- **ReLU.** Các giá trị dương và âm của $$z_{\text{prev}}$$ có khả năng xuất hiện như nhau, và ReLU thay các giá trị âm bằng 0. Một nửa tổng bình phương bị mất: $$\mathbb{E}[h^2] = \tfrac12 \mathrm{Var}(z_{\text{prev}})$$. Mỗi lớp nhân phương sai với $$n \sigma_w^2 / 2$$.

Giờ hãy so với Hình 1, nơi hàm kích hoạt là ReLU. Với $$\sigma_w^2 = 1/n$$, mỗi lớp nhân phương sai với $$1/2$$, tức nhân độ lệch chuẩn với $$\sqrt{1/2} \approx 0.707$$. Ở lớp 1 nó bằng 1. Lớp 10 nằm sau đó chín lớp, nên ta chờ đợi $$0.707^9 \approx 0.044$$. Mô phỏng cho 0.034, khá gần đối với một mạng ngẫu nhiên duy nhất. Với $$\sigma_w^2 = 4/n$$, phương sai được nhân với 2 và độ lệch chuẩn được nhân với $$\sqrt2 \approx 1.414$$. Từ giá trị 2 ở lớp 1, ta chờ đợi $$2 \cdot 1.414^9 \approx 45$$, còn mô phỏng cho 38.

## Khởi tạo Xavier và He {#xavier-and-he-initialization}
Muốn phương sai không đổi, hệ số phải bằng 1. Với tanh, $$n \sigma_w^2 = 1$$ cho $$\sigma_w^2 = 1/n$$. Với ReLU, $$n \sigma_w^2 / 2 = 1$$ cho $$\sigma_w^2 = 2/n$$. Đây là hai lựa chọn tiêu chuẩn, đặt theo tên tác giả của các bài báo (Xavier Glorot và Kaiming He). Từ đây ta viết $$n_{\text{in}}$$ cho số đầu vào:

$$
\text{Xavier/Glorot (tanh):} \quad \sigma_w^2 = \frac{1}{n_{\text{in}}}, \qquad \text{He/Kaiming (ReLU):} \quad \sigma_w^2 = \frac{2}{n_{\text{in}}} .
$$

Các lựa chọn này giữ cho các số ở lượt *xuôi* có độ lớn không đổi. Gradient ở lượt **ngược** cho thêm một điều kiện thứ hai:

1. Gọi $$g = \partial L / \partial z$$ là gradient đến các đầu ra của lớp. Gradient theo các đầu vào của lớp là $$W^\top g$$ ([[Backpropagation]]). Mỗi phần tử của nó là một tổng trên $$n_{\text{out}}$$ đầu ra của lớp. Ở lượt xuôi, mỗi phần tử của $$z$$ là một tổng trên $$n_{\text{in}}$$ đầu vào.
2. Vì vậy cùng phép tính đó, với $$n_{\text{out}}$$ thay chỗ cho $$n_{\text{in}}$$, cho thấy mỗi lớp nhân phương sai của gradient với $$n_{\text{out}} \sigma_w^2$$. Với ReLU lại có thêm hệ số $$\tfrac12$$, vì độ dốc của nó bằng 0 ở một nửa số nơ-ron.
3. Với tanh, lượt xuôi cần $$\sigma_w^2 = 1/n_{\text{in}}$$ và lượt ngược cần $$\sigma_w^2 = 1/n_{\text{out}}$$. Khi hai số này khác nhau, một lớp không thể thỏa mãn cả hai.

Lấy một lớp tanh có 400 đầu vào và 100 đầu ra. Lượt xuôi cần $$\sigma_w^2 = 1/400 = 0.0025$$ còn lượt ngược cần $$1/100 = 0.01$$. Glorot và Bengio đề xuất một giá trị ở giữa: đặt trung bình của hai số, $$(400 + 100)/2 = 250$$, vào chỗ của $$n$$. Ta được $$\sigma_w^2 = 1/250 = 0.004$$, hay tổng quát là $$\sigma_w^2 = 2/(n_{\text{in}} + n_{\text{out}})$$. Đó là ý nghĩa của "khởi tạo Xavier" trong hầu hết các thư viện.

He và cộng sự chỉ ra rằng với mạng ReLU, chỉ cần thỏa mãn một trong hai điều kiện là đủ. Lấy $$\sigma_w^2 = 2/n_{\text{in}}$$. Khi đó mỗi lớp nhân phương sai của gradient với $$\tfrac12 n_{\text{out}} \sigma_w^2 = n_{\text{out}} / n_{\text{in}}$$, tức số đầu ra chia cho số đầu vào của nó. Đầu ra của lớp này là đầu vào của lớp kế tiếp, nên phần lớn các số này triệt tiêu nhau. Với hai lớp đi từ 400 xuống 100 rồi lên 200 nơ-ron, tích là $$\tfrac{100}{400} \cdot \tfrac{200}{100} = \tfrac{200}{400}$$. Chỉ còn lại độ rộng cuối chia cho độ rộng đầu. Con số này không tăng hay giảm theo số lớp, nên gradient không bùng nổ cũng không biến mất.

Ba điểm thực hành:

- **Hình dạng của phân phối không quan trọng**, chỉ phương sai của nó là quan trọng. Thay vì phân phối chuẩn, bạn có thể lấy trọng số theo phân phối đều trên một khoảng $$[-a, a]$$. Nó có phương sai $$a^2/3$$, và đặt $$a^2/3 = 2/n_{\text{in}}$$ cho ta $$a = \sqrt{6 / n_{\text{in}}}$$ (He-uniform).
- **Phép tích chập**, loại lớp dùng cho ảnh, tính mỗi đầu ra từ một ô vuông nhỏ gồm $$k \times k$$ pixel. Tại mỗi pixel có $$C_{\text{in}}$$ con số, gọi là các kênh (chẳng hạn đỏ, lục và lam). Vậy mỗi đầu ra có $$k^2 C_{\text{in}}$$ đầu vào, và đó là fan-in ([[CNN]]).
- **Mặc định của thư viện có thể khác.** `nn.Linear` của PyTorch lấy trọng số theo phân phối đều với $$a = 1/\sqrt{n_{\text{in}}}$$, nên $$\sigma_w^2 = a^2/3 = 1/(3 n_{\text{in}})$$. Khi đó mỗi lớp ReLU nhân phương sai với $$\tfrac12 n_{\text{in}} \sigma_w^2 = 1/6$$ thay vì 1. Có các lớp chuẩn hóa thì điều này không gây hại, vì đằng nào chúng cũng chỉnh lại thang đo. Trong một mạng sâu không có chúng, hãy tự gọi `nn.init.kaiming_normal_(layer.weight)`.

**Bias** thường bắt đầu từ 0. Các **trọng số** thì không được cùng bắt đầu từ 0, hay từ một giá trị chung nào khác. Khi đó mọi nơ-ron trong một lớp sẽ tính ra cùng một số và nhận cùng một gradient. Sau mỗi lần cập nhật chúng vẫn bằng nhau, và 512 nơ-ron chỉ làm được việc của một nơ-ron. Trọng số ngẫu nhiên ban đầu làm cho các nơ-ron khác nhau.

### Khởi tạo trong Transformer {#initialization-in-transformers}
Các mô hình ngôn ngữ lớn thường lấy mọi trọng số với cùng một độ lệch chuẩn nhỏ, bất kể số đầu vào là bao nhiêu. Chẳng hạn GPT-2 dùng 0.02. Làm vậy được vì các lớp chuẩn hóa chỉnh lại thang đo của các số trước khi mỗi phần của mạng đọc chúng. Nhưng vẫn phải tính đến số lớp.

Transformer là một mạng [[Residual Connections|residual]], chủ đề của bài tiếp theo. Trong một mạng như vậy, một nhóm lớp (một **nhánh**) không thay thế vector mà nó nhận được. Nó *cộng* đầu ra của mình vào vector đó. Vì vậy có một vector chạy suốt mạng, gọi là **luồng residual** (residual stream), và mỗi nhánh cộng thêm một phần vào nó. Mỗi khối Transformer có hai nhánh, gọi là attention và MLP, nên 12 khối có 24 nhánh. Nếu mỗi nhánh cộng thêm một đầu ra độc lập có phương sai 1, phương sai của luồng tăng thêm 24.

GPT-2 điều chỉnh việc này. Với $$N$$ nhánh, lúc bắt đầu nó nhân trọng số của lớp tuyến tính cuối trong mỗi nhánh với $$1/\sqrt{N}$$. Phương sai của mỗi đầu ra nhờ đó được chia cho $$N$$. Cả $$N$$ nhánh cộng lại thêm một phương sai khoảng $$N \cdot \tfrac1N = 1$$, dù mạng sâu bao nhiêu.

Với ResNet, loại mạng residual dùng cho ảnh, có một cách làm tương tự. Một lớp chuẩn hóa ở cuối mỗi nhánh nhân đầu ra với một số học được $$\gamma$$ (giải thích ở dưới), và $$\gamma$$ bắt đầu từ 0. Khi đó lúc đầu mọi nhánh đều cộng thêm 0, nên mọi khối ban đầu chuyển nguyên đầu vào của mình đi tiếp.

Trọng số ban đầu và learning rate nên thay đổi thế nào khi mạng *rộng hơn* là điều được nghiên cứu bởi một phương pháp tên là μP ([[Hyperparameter Tuning]]).

## Batch normalization {#batch-normalization}
Khởi tạo chỉ đặt thang đo trước bước đầu tiên. Sau đó việc huấn luyện làm trọng số thay đổi, nên các số mà mỗi lớp nhận được lớn dần lên hoặc nhỏ dần đi theo thời gian. **Batch normalization** (BatchNorm; Ioffe và Szegedy, 2015) đưa chúng về một thang đo cố định ở mọi bước huấn luyện.

Nó làm việc trên từng đặc trưng một, tức là trên đầu ra của một nơ-ron ẩn. Gọi $$x_1, \dots, x_B$$ là các giá trị của đặc trưng này với $$B$$ ví dụ trong mini-batch. (Trong phép tích chập, một đặc trưng là một kênh, và các giá trị của nó tại mọi vị trí của ảnh được dùng chung.) BatchNorm tính trung bình $$\mu$$ và phương sai $$\sigma^2$$ của chúng,

$$
\mu = \frac{1}{B} \sum_{b=1}^{B} x_b, \qquad \sigma^2 = \frac{1}{B} \sum_{b=1}^{B} (x_b - \mu)^2 ,
$$

rồi trừ đi trung bình và chia cho độ lệch chuẩn, cuối cùng nhân với một số $$\gamma$$ và cộng thêm một số $$\beta$$:

$$
\hat{x}_b = \frac{x_b - \mu}{\sqrt{\sigma^2 + \epsilon}}, \qquad y_b = \gamma \, \hat{x}_b + \beta .
$$

Số nhỏ $$\epsilon$$ (khoảng $$10^{-5}$$) để tránh chia cho 0 khi mọi giá trị bằng nhau. Các giá trị $$\hat{x}_b$$ có trung bình 0 và phương sai 1. Các số $$\gamma$$ và $$\beta$$ được học, mỗi đặc trưng một cặp, và đầu ra $$y_b$$ có trung bình $$\beta$$ và độ lệch chuẩn $$\gamma$$.

Vì sao chuẩn hóa rồi lại thay đổi thang đo lần nữa? Trung bình 0 và phương sai 1 không phải lúc nào cũng là thứ mà lớp sau cần. Với $$\gamma$$ và $$\beta$$, mạng có thể học bất kỳ thang đo nào khác, và với $$\gamma = \sigma$$, $$\beta = \mu$$ nó còn lấy lại được đúng các giá trị ban đầu. Vì vậy lớp này không giới hạn những gì mạng tính được. Nhưng giờ thang đo của đặc trưng chỉ phụ thuộc vào hai số này, không còn phụ thuộc vào trọng số của tất cả các lớp phía trước.

**Tính tay.** Giả sử một đặc trưng có các giá trị $$(2, 4, 6, 8)$$ với một batch gồm 4 ví dụ.

1. Trung bình là $$\mu = 20/4 = 5$$.
2. Các khoảng lệch so với trung bình là $$(-3, -1, 1, 3)$$, nên phương sai là $$\sigma^2 = (9 + 1 + 1 + 9)/4 = 5$$ và $$\sigma = \sqrt5 \approx 2.236$$.
3. Chia các khoảng lệch cho 2.236, ta được $$\hat{x} = (-1.342, -0.447, 0.447, 1.342)$$.
4. Giả sử lớp đã học được $$\gamma = 2$$ và $$\beta = 1$$. Đầu ra $$2\hat{x} + 1$$ là $$(-1.683, 0.106, 1.894, 3.683)$$, có trung bình 1 và độ lệch chuẩn 2.

### Lúc huấn luyện và lúc đánh giá {#training-versus-evaluation}
Khi dùng mạng đã huấn luyện, có thể chỉ có một ví dụ duy nhất, và dự đoán cho nó không nên phụ thuộc vào những ví dụ khác được xử lý cùng. Vì vậy BatchNorm cần một $$\mu$$ và một $$\sigma^2$$ không lấy từ batch hiện tại. Trong lúc huấn luyện, nó giữ một **trung bình trượt** (running average) của cả hai. Trong PyTorch, mỗi bước thay trung bình cũ bằng 0.9 lần trung bình cũ cộng 0.1 lần giá trị của batch hiện tại. Nếu trung bình đang là 5 và batch mới có trung bình 7, trung bình mới là $$0.9 \cdot 5 + 0.1 \cdot 7 = 5.2$$. Khi đánh giá, các trung bình này được đem ra dùng và không thay đổi nữa.

Vì vậy lớp này làm hai việc khác nhau, và bạn phải cho mô hình biết mình muốn việc nào: `model.train()` hoặc `model.eval()` trong PyTorch. Quên gọi `model.eval()` là một lỗi thường gặp. Khi đó dự đoán cho một ví dụ thay đổi theo các ví dụ khác trong batch.

Sự phụ thuộc vào batch còn gây ra các vấn đề khác:

- **Batch nhỏ.** Ảnh lớn chiếm đầy bộ nhớ GPU, nên một batch có khi chỉ chứa được 2 đến 8 ảnh. Chuyện này thường gặp khi mạng phải tìm vật thể trong ảnh hoặc gán nhãn cho từng pixel (phân đoạn ảnh). Trung bình trên số ảnh ít như vậy thay đổi nhiều từ batch này sang batch khác, và độ chính xác giảm.
- **Nhiều GPU.** Mỗi GPU chỉ thấy phần batch của riêng nó và tính trung bình riêng, trừ khi các GPU trao đổi giá trị với nhau ở mỗi bước.
- **Các ví dụ ảnh hưởng lẫn nhau.** Trong một số bài toán, mạng có thể lợi dụng điều này để gian lận. Chẳng hạn trong [[Contrastive Learning]], nó phải tìm đúng ví dụ đi cặp với một ví dụ cho trước trong batch, và trung bình dùng chung có thể làm lộ đáp án.
- **Văn bản có độ dài khác nhau.** Không rõ nên lấy trung bình chung trên những vị trí nào của những văn bản nào.

### Vì sao nó có ích {#why-it-helps}
Các tác giả muốn giảm điều mà họ gọi là "internal covariate shift" (dịch chuyển hiệp biến nội tại): đầu vào của mỗi lớp thay đổi trong lúc huấn luyện, vì các lớp trước nó thay đổi. Các thí nghiệm sau này đặt nghi vấn đó có phải là lý do thật sự hay không. Một cách giải thích khác được trích dẫn nhiều là BatchNorm khiến loss thay đổi đều đặn hơn khi trọng số thay đổi, nên các bước lớn hơn vẫn an toàn. Chưa có câu trả lời cuối cùng, nhưng có một tác dụng chứng minh được.

**Thang đo của trọng số không còn quan trọng.** Lấy một lớp tính $$W h$$ và theo sau là BatchNorm, viết là $$\mathrm{BN}$$. Nếu nhân đôi mọi trọng số, các giá trị $$W h$$, trung bình và độ lệch chuẩn của chúng đều tăng gấp đôi. Phép chia cho độ lệch chuẩn sau đó lại khử mất số 2. Điều này đúng với mọi hệ số $$a > 0$$:

$$
\mathrm{BN}(a W h) = \frac{a W h - a \mu}{a \sigma} = \mathrm{BN}(W h)
$$

(bỏ qua $$\epsilon$$, và giữ nguyên $$\gamma$$ và $$\beta$$). Vậy hãy xem tất cả các trọng số trong $$W$$ như một mũi tên dài. Chỉ *hướng* của nó ảnh hưởng đến đầu ra, còn độ dài $$\lVert W \rVert$$ thì không.

**Điều này làm gì với một bước huấn luyện.** Gradient descent thay đổi $$W$$ một lượng bằng learning rate $$\eta$$ nhân với gradient.

1. Kéo dài hay thu ngắn $$W$$ không làm loss thay đổi. Gradient chỉ cho thấy những thay đổi có ảnh hưởng đến loss, nên nó vuông góc với $$W$$. Một bước làm mũi tên xoay đi.
2. Giờ giả sử mũi tên dài gấp đôi. Một bước sang ngang có cùng độ dài chỉ làm nó xoay một nửa góc, nên loss chỉ thay đổi một nửa. Điều này nghĩa là gradient nhỏ đi một nửa. Tổng quát, gradient tỉ lệ với $$1/\lVert W \rVert$$.
3. Vậy với mũi tên dài gấp đôi, có hai điều cùng xảy ra: bước ngắn đi một nửa, vì gradient giảm một nửa, và một bước có độ dài cho trước chỉ làm mũi tên xoay một nửa. Gộp lại, mũi tên chỉ xoay một phần tư. Tổng quát, độ dài bước *hiệu dụng* là $$\eta / \lVert W \rVert^2$$.

Giả sử learning rate quá cao. Các bước sang ngang làm mũi tên dài ra, và mũi tên dài hơn thì xoay ít hơn ở mỗi bước. Vậy việc huấn luyện tự chậm lại. Đây là một lý do khiến mạng có BatchNorm huấn luyện được với learning rate cao.

Điều này cũng thay đổi tác dụng của weight decay. Weight decay làm mọi trọng số nhỏ đi một chút ở mỗi bước, thường là để giữ cho mạng đơn giản ([[Regularization]]). Trước một lớp BatchNorm, trọng số nhỏ hơn hoàn toàn không làm đầu ra thay đổi. Nhưng chúng làm $$\lVert W \rVert$$ nhỏ đi, và nhờ đó làm độ dài bước hiệu dụng *lớn hơn*.

## Layer normalization {#layer-normalization}
**Layer normalization** (LayerNorm; Ba, Kiros và Hinton, 2016) dùng cùng công thức nhưng lấy trung bình trên những số khác. BatchNorm lấy một đặc trưng và tính trung bình trên các ví dụ trong batch. LayerNorm lấy **một** ví dụ và tính trung bình trên $$d$$ đặc trưng của nó. Trong Transformer, một văn bản được chia thành các **token**, những mẩu cỡ một từ, và mỗi token là một vector $$x$$ gồm $$d$$ số. Mỗi vector này được chuẩn hóa riêng:

$$
\mu = \frac{1}{d} \sum_{i=1}^{d} x_i, \qquad \sigma^2 = \frac{1}{d} \sum_{i=1}^{d} (x_i - \mu)^2, \qquad \mathrm{LN}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta ,
$$

trong đó $$\gamma$$ và $$\beta$$ là các vector học được, mỗi vector có $$d$$ phần tử, và $$\odot$$ nhân theo từng phần tử. Không có ví dụ nào khác tham gia. Vì vậy phép tính giống hệt nhau lúc huấn luyện và lúc đánh giá, chạy được với batch có kích thước 1, và văn bản có thể dài bao nhiêu cũng được, vì mỗi token được xử lý riêng. Đó là lý do [[RNN|mạng hồi quy]] và [[Transformer]], những mạng làm việc trên chuỗi, dùng LayerNorm.

**Tính tay.** $$x = (1, 2, 3, 6)$$, với $$\gamma = 1$$, $$\beta = 0$$ và $$\epsilon \approx 0$$:

1. Trung bình: $$\mu = 12/4 = 3$$.
2. Độ lệch: $$(-2, -1, 0, 3)$$; bình phương $$(4, 1, 0, 9)$$; phương sai $$\sigma^2 = 14/4 = 3.5$$.
3. Độ lệch chuẩn $$\sigma = \sqrt{3.5} = 1.871$$.
4. Đầu ra: $$(-2, -1, 0, 3)/1.871 = (-1.069, -0.535, 0, 1.604)$$.

Với $$10x = (10, 20, 30, 60)$$, trung bình, các độ lệch và $$\sigma$$ đều lớn gấp 10 lần, và đầu ra vẫn như cũ. Cộng 100 vào mọi phần tử cũng không làm đầu ra thay đổi, vì trung bình cũng tăng 100. LayerNorm chỉ giữ lại vị trí tương đối của các phần tử so với nhau.

### RMSNorm {#rmsnorm}
**RMSNorm** là một phiên bản đơn giản hơn. Nó không trừ trung bình và không có $$\beta$$. Nó chia $$x$$ cho căn bậc hai của trung bình bình phương (root mean square, RMS): bình phương mọi phần tử, lấy trung bình, rồi lấy căn bậc hai.

$$
\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\tfrac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}} .
$$

Với $$x = (1, 2, 3, 6)$$: trung bình bình phương là $$(1 + 4 + 9 + 36)/4 = 12.5$$ và RMS là $$\sqrt{12.5} \approx 3.536$$. Với $$\gamma = 1$$, đầu ra là $$x/3.536 = (0.283, 0.566, 0.849, 1.697)$$. Mọi phần tử vẫn dương, vì không có bước trừ trung bình. Chỉ thang đo được cố định. Trong thực tế, trừ trung bình đem lại ít lợi ích, và bỏ nó đi thì mỗi lần gọi bớt được một phép tính tổng trên $$d$$ phần tử. Các mô hình Llama và phần lớn các mô hình ngôn ngữ lớn (LLM) hiện nay dùng RMSNorm.

### Mỗi phương pháp chuẩn hóa theo trục nào {#which-axes-each-method-uses}
Các phương pháp khác nhau chủ yếu ở chỗ những số nào được lấy trung bình chung. Với ảnh, một lớp cho ra một số cho mỗi ảnh trong batch, mỗi kênh và mỗi vị trí trong ảnh. Với văn bản, đó là một số cho mỗi văn bản trong batch, mỗi token và mỗi đặc trưng. Trong bảng có một phương pháp mới là GroupNorm: nó chia các kênh của một ảnh thành các nhóm và chuẩn hóa riêng từng nhóm.

| phương pháp | lấy trung bình trên | phụ thuộc batch | dùng điển hình |
|---|---|---|---|
| BatchNorm | mọi ảnh trong batch và mọi vị trí, cho một kênh | có | mạng xử lý ảnh (CNN) với batch lớn |
| LayerNorm | mọi đặc trưng của một ví dụ (của một token) | không | Transformer, RNN |
| GroupNorm | một nhóm kênh và mọi vị trí, cho một ảnh | không | CNN với batch nhỏ, các mạng sinh ảnh |
| RMSNorm | mọi đặc trưng của một token, không trừ trung bình | không | các LLM hiện nay |

Hình 3 vẽ các lựa chọn này. Mỗi khối lập phương chứa tất cả các số mà một lớp cho ra, xếp theo chỉ số batch, kênh và vị trí. Các ô được tô màu được lấy trung bình chung và cho ra một giá trị trung bình và một phương sai.

<figure class="nb-fig">
<img src="/assets/img/notebook/normalization-batch-layer-group-norm.png" alt="Năm khối lập phương gồm các ô xám với các trục ghi position, channel và batch index, mỗi khối có một phần khác nhau được tô cam. BatchNorm: một kênh trên mọi phần tử của batch và mọi vị trí. GhostNorm: một kênh trên một phần của batch. LayerNorm: mọi kênh và mọi vị trí của một phần tử trong batch. GroupNorm: một nhóm kênh của một phần tử trong batch. InstanceNorm: một kênh của một phần tử trong batch." width="640" loading="lazy">
<figcaption>Hình 3. Những phần tử nào dùng chung một trung bình và một phương sai. (a) BatchNorm: một kênh, trên toàn bộ batch và mọi vị trí. (b) GhostNorm: như trên, nhưng chỉ trên một phần của batch. (c) LayerNorm: một ví dụ, trên mọi kênh và mọi vị trí (Transformer chuẩn hóa riêng từng vị trí, tức từng token, nên ở đó chỉ các kênh của cùng một vị trí được dùng chung). (d) GroupNorm: một ví dụ, một nhóm kênh. (e) InstanceNorm: một ví dụ, một kênh. Chỉ (a) và (b) trộn lẫn các ví dụ khác nhau, đó là lý do chúng hành xử khác nhau lúc huấn luyện và lúc đánh giá.
<span class="nb-credit">Nguồn: Simon J. D. Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 11.14 (trong sách được phỏng theo Wu và He, 2018). CC BY-NC-ND 4.0.</span></figcaption>
</figure>

## Gradient đi qua một lớp chuẩn hóa {#the-gradient-through-a-normalization-layer}
Chuẩn hóa cũng thay đổi lượt ngược. Ở trên ta đã thấy có hai kiểu thay đổi ở đầu vào $$x$$ không ảnh hưởng gì đến đầu ra của LayerNorm: cộng cùng một số vào mọi phần tử, và kéo giãn mọi độ lệch so với trung bình theo cùng một hệ số. Chúng không làm loss thay đổi, nên gradient không được chứa kiểu nào trong hai kiểu đó. Công thức dưới đây cho thấy đúng là như vậy.

Gọi $$\hat{x} = (x - \mu)/\sigma$$ là vector đã chuẩn hóa gồm $$d$$ phần tử, và $$g = \partial L / \partial \hat{x}$$ là gradient đến từ các lớp phía sau. Ta cần gradient theo $$x$$. Cả $$\mu$$ và $$\sigma$$ đều phụ thuộc vào mọi phần tử của $$x$$, và áp dụng quy tắc chuỗi qua cả hai cho ta

$$
\frac{\partial L}{\partial x} = \frac{1}{\sigma} \Big( g - \mathrm{mean}(g) \, \mathbf{1} - \mathrm{mean}(g \odot \hat{x}) \, \hat{x} \Big) .
$$

Ở đây $$\mathrm{mean}(\cdot)$$ là trung bình các phần tử của một vector, $$\mathbf{1}$$ là vector $$(1, 1, \dots, 1)$$ và $$\odot$$ nhân theo từng phần tử. Hãy đọc từng số hạng:

- Trừ $$\mathrm{mean}(g)$$ khỏi mọi phần tử loại bỏ phần làm mọi phần tử của $$x$$ dịch chuyển cùng nhau.
- Trừ đi bội số của $$\hat{x}$$ loại bỏ phần làm $$x$$ giãn ra quanh trung bình của nó.
- Thừa số $$1/\sigma$$ là độ dốc của phép chia cho $$\sigma$$. Nếu đầu vào lớn gấp 10 lần thì $$\sigma$$ cũng vậy, và gradient nhỏ đi 10 lần.

**Tính tay.** Lấy $$x = (1, 1, 3, 3)$$, nên $$\mu = 2$$, $$\sigma = 1$$ và $$\hat{x} = (-1, -1, 1, 1)$$. Cho gradient đi vào là $$g = (1, 0, 0, 3)$$.

1. $$\mathrm{mean}(g) = 4/4 = 1$$. Trừ đi, còn lại $$(0, -1, -1, 2)$$.
2. $$\mathrm{mean}(g \odot \hat{x}) = (-1 + 0 + 0 + 3)/4 = 0.5$$. Trừ đi $$0.5 \, \hat{x} = (-0.5, -0.5, 0.5, 0.5)$$, còn lại $$(0.5, -0.5, -1.5, 1.5)$$.
3. Chia cho $$\sigma = 1$$ không thay đổi gì, nên đây chính là gradient theo $$x$$.

Các phần tử của nó có tổng bằng 0, nên nó không làm $$x$$ dịch chuyển; tích vô hướng của nó với $$\hat{x}$$ là $$-0.5 + 0.5 - 1.5 + 1.5 = 0$$, nên nó không làm $$x$$ giãn ra. Thừa số $$1/\sigma$$ có một tác dụng hữu ích trong mạng sâu. Một lớp có trọng số quá lớn tạo ra $$\sigma$$ lớn, và phép chia cho $$\sigma$$ này cũng bù lại các trọng số lớn đó ở lượt ngược.

## Đặt lớp chuẩn hóa ở đâu {#where-the-normalization-goes}
Trong một mạng xử lý ảnh, thứ tự thường gặp là tích chập, BatchNorm, ReLU.

Trong Transformer, câu hỏi là đặt phép chuẩn hóa ở đâu so với luồng residual, tức vector mà mỗi nhánh cộng đầu ra của mình vào:

- **Sau phép cộng (post-norm).** Transformer ban đầu chuẩn hóa cả luồng sau khi cộng mỗi nhánh vào.
- **Trước nhánh (pre-norm).** Phần lớn các mô hình từ GPT-2 trở đi chỉ chuẩn hóa bản sao mà nhánh đọc vào. Bản thân luồng không bao giờ bị chỉnh thang đo, nên các số và gradient đi qua nó nguyên vẹn, và các mạng sâu huấn luyện ổn định hơn.
- **Ở đầu ra của nhánh.** Một số mô hình gần đây chuẩn hóa đầu ra của mỗi nhánh trước khi cộng, hoặc kết hợp với pre-norm (Gemma 2 và 3), hoặc thay cho pre-norm (OLMo 2). Ở đây luồng cũng không bị chỉnh thang đo.

Bài tiếp theo, [[Residual Connections]], giải thích vì sao một luồng không bị thay đổi lại quan trọng, và bài [[Transformer]] so sánh post-norm với pre-norm.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Áp dụng LayerNorm (với $$\gamma = 1$$, $$\beta = 0$$, $$\epsilon \approx 0$$) rồi RMSNorm (với $$\gamma = 1$$) cho $$x = (1, 1, 3, 3)$$.</summary>

LayerNorm: trung bình là $$8/4 = 2$$, các độ lệch là $$(-1, -1, 1, 1)$$ và phương sai là $$4/4 = 1$$, nên đầu ra là $$(-1, -1, 1, 1)$$. RMSNorm: trung bình bình phương là $$(1 + 1 + 9 + 9)/4 = 5$$ và RMS là $$\sqrt{5} \approx 2.236$$, nên đầu ra là $$x/2.236 = (0.447, 0.447, 1.342, 1.342)$$. RMSNorm không trừ trung bình, nên mọi phần tử vẫn dương.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một phép tích chập $$3 \times 3$$ với 64 kênh đầu vào, theo sau là ReLU. Khởi tạo He cho độ lệch chuẩn của trọng số bằng bao nhiêu?</summary>

Mỗi đầu ra đọc một ô vuông $$3 \times 3$$ với 64 số tại mỗi pixel, nên fan-in là $$k^2 C_{\text{in}} = 9 \cdot 64 = 576$$. Khởi tạo He cho phương sai $$\sigma_w^2 = 2/576 = 1/288$$, nên độ lệch chuẩn là $$\sigma_w = \sqrt{1/288} \approx 0.059$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn huấn luyện một mạng gán nhãn cho từng pixel của các ảnh lớn (phân đoạn ảnh), và mỗi bước chỉ vừa 2 ảnh trong bộ nhớ GPU. Bạn sẽ chọn cách chuẩn hóa nào, và vì sao không dùng BatchNorm?</summary>

GroupNorm (hoặc LayerNorm), vì nó tính trung bình và phương sai bên trong từng ảnh, nên kích thước batch không quan trọng. BatchNorm sẽ tính chúng chỉ từ hai ảnh. Chúng sẽ thay đổi nhiều từ batch này sang batch khác, và độ chính xác sẽ giảm (xem [Mỗi phương pháp chuẩn hóa theo trục nào](#which-axes-each-method-uses)).

</details>

## Tìm hiểu thêm {#learn-more}
- [CS231n course notes](https://cs231n.github.io/): "Neural Networks Part 2: Setting up the Data and the Loss", các phần về khởi tạo trọng số và batch normalization.
- [Dive into Deep Learning](https://d2l.ai/): các mục "Numerical Stability and Initialization" (ổn định số học và khởi tạo) và "Normalization Layers" (các lớp chuẩn hóa).
- [Understanding Deep Learning](https://udlbook.github.io/udlbook/): chương 7 (Gradients and initialization) và chương 11 (Residual networks, bao gồm batch normalization).
