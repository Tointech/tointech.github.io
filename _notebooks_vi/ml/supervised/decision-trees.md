---
title: Decision Trees and Ensembles
subtitle: "Cây quyết định và mô hình tổ hợp"
updated: 2027-01-01
order: 6
tags: [supervised]
aliases: [Decision Trees, Random Forests]
---

> **Vì sao quan trọng?** Decision tree (cây quyết định) chia không gian đầu vào bằng những câu hỏi có/không đơn giản, xử lý được các loại đặc trưng lẫn lộn mà không cần chuẩn hóa thang đo, và rất dễ đọc. Khi được cộng dồn lần lượt (gradient boosting), chúng vẫn thuộc nhóm mô hình mạnh nhất cho dữ liệu dạng bảng; khi được lấy trung bình (random forest), chúng là một baseline nhanh gọn.

**Cần biết trước:** [[Entropy]] · [[Overfitting and Generalization]] · [[Loss Functions]]<br>**Đọc tiếp:** [[Gradient Descent]] · [[Neural Networks]]
{: .nb-path}

## Trò chơi hai mươi câu hỏi với dữ liệu đầu vào {#twenty-questions-about-the-input}

Một bác sĩ phân loại bệnh nhân cấp cứu sẽ hỏi vài câu có/không: "Nhiệt độ có trên 38 °C không? Nếu có, bệnh nhân có trên 65 tuổi không?" Mỗi câu trả lời thu hẹp các khả năng, cho đến khi quyết định trở nên rõ ràng. Một **decision tree** (cây quyết định) học một chuỗi câu hỏi như thế từ dữ liệu.

Mỗi nút trong kiểm tra một đặc trưng so với một ngưỡng, $$x_j < s$$; mỗi nhánh dẫn tới một nút khác hoặc tới một **lá (leaf)**. Để dự đoán, bắt đầu từ gốc, đi theo các câu trả lời xuống tới một lá, rồi đưa ra điều mà các mẫu huấn luyện trong lá đó cho biết: lớp chiếm đa số với bài toán phân loại, giá trị trung bình của biến mục tiêu với bài toán hồi quy (ước lượng xác suất của một lớp là tỉ lệ mẫu thuộc lớp đó trong lá).

Về mặt hình học, mỗi phép kiểm tra cắt vùng hiện tại của không gian đặc trưng bằng một đường thẳng song song với một trục (một siêu phẳng khi có nhiều chiều hơn). Vì vậy, một cây chia không gian thành các hình chữ nhật $$R_1, \dots, R_M$$ và dự đoán một hằng số trong mỗi hình:

$$
f(x) = \sum_{m=1}^{M} c_m \,[x \in R_m],
$$

trong đó $$[x \in R_m]$$ bằng 1 nếu $$x$$ rơi vào vùng $$R_m$$ và bằng 0 trong trường hợp ngược lại, còn $$c_m$$ là giá trị dự đoán của lá.

<figure class="nb-fig">
<svg viewBox="0 0 580 270" width="580" role="img" aria-label="Một cây quyết định độ sâu 2 và bốn hình chữ nhật song song với các trục mà nó cắt ra trong không gian đặc trưng hai chiều">
<line class="ax" x1="140" y1="52" x2="70" y2="118"/>
<text class="ts" x="81" y="85">có</text>
<line class="ax" x1="140" y1="52" x2="210" y2="118"/>
<text class="ts" x="181" y="85">không</text>
<line class="ax" x1="70" y1="144" x2="35" y2="208"/>
<text class="ts" x="28" y="176">có</text>
<line class="ax" x1="70" y1="144" x2="105" y2="208"/>
<text class="ts" x="94" y="176">không</text>
<line class="ax" x1="210" y1="144" x2="175" y2="208"/>
<text class="ts" x="168" y="176">có</text>
<line class="ax" x1="210" y1="144" x2="245" y2="208"/>
<text class="ts" x="234" y="176">không</text>
<rect class="fb" x="98" y="26" width="84" height="26" rx="5"/><rect class="cm" x="98" y="26" width="84" height="26" rx="5"/><text class="t tc" x="140" y="44">x₁ &lt; 3 ?</text>
<rect class="fb" x="28" y="118" width="84" height="26" rx="5"/><rect class="cm" x="28" y="118" width="84" height="26" rx="5"/><text class="t tc" x="70" y="136">x₂ &lt; 2 ?</text>
<rect class="fb" x="168" y="118" width="84" height="26" rx="5"/><rect class="cm" x="168" y="118" width="84" height="26" rx="5"/><text class="t tc" x="210" y="136">x₂ &lt; 4 ?</text>
<rect class="f2" x="9" y="207" width="52" height="24" rx="4" fill-opacity="0.8"/><text class="t tc" x="35" y="224">R1</text>
<rect class="f1" x="79" y="207" width="52" height="24" rx="4" fill-opacity="0.8"/><text class="t tc" x="105" y="224">R2</text>
<rect class="f1" x="149" y="207" width="52" height="24" rx="4" fill-opacity="0.8"/><text class="t tc" x="175" y="224">R3</text>
<rect class="f2" x="219" y="207" width="52" height="24" rx="4" fill-opacity="0.8"/><text class="t tc" x="245" y="224">R4</text>
<rect class="f2" x="330" y="165" width="114" height="70" fill-opacity="0.15"/>
<text class="tb tc" x="387" y="205">R1</text>
<rect class="f1" x="330" y="25" width="114" height="140" fill-opacity="0.15"/>
<text class="tb tc" x="387" y="100">R2</text>
<rect class="f1" x="444" y="95" width="114" height="140" fill-opacity="0.15"/>
<text class="tb tc" x="501" y="170">R3</text>
<rect class="f2" x="444" y="25" width="114" height="70" fill-opacity="0.15"/>
<text class="tb tc" x="501" y="65">R4</text>
<circle class="f2" cx="357" cy="214" r="4"/>
<circle class="f2" cx="391" cy="190" r="4"/>
<circle class="f2" cx="421" cy="218" r="4"/>
<circle class="f2" cx="482" cy="67" r="4"/>
<circle class="f2" cx="531" cy="46" r="4"/>
<circle class="f2" cx="509" cy="81" r="4"/>
<circle class="f2" cx="364" cy="182" r="4"/>
<circle class="f1" cx="360" cy="126" r="4"/>
<circle class="f1" cx="402" cy="74" r="4"/>
<circle class="f1" cx="425" cy="137" r="4"/>
<circle class="f1" cx="376" cy="53" r="4"/>
<circle class="f1" cx="474" cy="193" r="4"/>
<circle class="f1" cx="524" cy="144" r="4"/>
<circle class="f1" cx="497" cy="120" r="4"/>
<circle class="f1" cx="539" cy="210" r="4"/>
<circle class="f1" cx="414" cy="98" r="4"/>
<line class="c3 thick" x1="444" y1="235" x2="444" y2="25"/>
<line class="c3" x1="330" y1="165" x2="444" y2="165"/>
<line class="c3" x1="444" y1="95" x2="558" y2="95"/>
<line class="ax" x1="330" y1="235" x2="558" y2="235"/><line class="ax" x1="330" y1="235" x2="330" y2="25"/>
<text class="ts tc" x="330" y="249">0</text>
<text class="ts" x="318" y="169">2</text>
<text class="ts tc" x="444" y="249">3</text>
<text class="ts" x="318" y="99">4</text>
<text class="ts tc" x="558" y="249">6</text>
<text class="ts" x="318" y="29">6</text>
<text class="ts" x="544" y="263">x₁</text><text class="ts" x="316" y="13">x₂</text>
</svg>
<figcaption>Hình 1. Một cây độ sâu 2 (trái) và cách nó chia không gian (phải). Phép kiểm tra ở gốc x₁ &lt; 3 là đường thẳng đứng đậm; sau đó mỗi nút con chia nửa của mình tại một độ cao x₂ khác nhau. Bốn lá, bốn hình chữ nhật, mỗi hình một giá trị dự đoán hằng số (cam hoặc xanh dương). Mọi đường biên đều song song với một trục.</figcaption>
</figure>

Vì mỗi phép tách chỉ hỏi "$$x_j$$ có nhỏ hơn $$s$$ không?", cây không cần chuẩn hóa thang đo đặc trưng: mọi phép biến đổi đơn điệu của một đặc trưng (lấy log, chuẩn hóa, đổi sang thứ hạng) đều cho ra cùng một cây. Cây kết hợp tự nhiên các đặc trưng số và đặc trưng phân loại, và một cây nhỏ thì con người có thể đọc và kiểm tra được. Cái giá của những nhát cắt song song với trục: một đường biên chéo như $$x_1 = x_2$$ phải được xấp xỉ bằng một hình bậc thang gồm nhiều hình chữ nhật nhỏ.

## Chọn phép tách {#choosing-a-split}

Tìm cây tốt nhất với một kích thước cho trước là bài toán không khả thi về mặt tính toán (nó là NP-khó), nên cây được xây dựng theo kiểu **tham lam (greedy)**: tại mỗi nút, thử mọi đặc trưng $$j$$ và mọi ngưỡng $$s$$, rồi giữ lại phép tách (split) khiến hai nút con **thuần nhất** nhất có thể. Với một đặc trưng số, chỉ các điểm giữa của những giá trị liên tiếp sau khi sắp xếp là đáng xét, nên sau khi sắp xếp, cả $$n - 1$$ ngưỡng ứng viên có thể được chấm điểm trong một lượt duyệt.

Độ thuần nhất được đo bằng một hàm **độ hỗn tạp (impurity)** của các tỉ lệ lớp $$p_1, \dots, p_K$$ trong một nút:

- **Gini impurity**: $$G = \sum_k p_k (1 - p_k) = 1 - \sum_k p_k^2$$, là xác suất để hai mẫu rút ngẫu nhiên từ nút đó thuộc hai lớp khác nhau.
- **[[Entropy]]**: $$H = -\sum_k p_k \log_2 p_k$$, tính bằng bit.

Cả hai đều bằng 0 với một nút thuần nhất và lớn nhất khi các lớp trộn đều nhau (với hai lớp: $$G = 0.5$$, $$H = 1$$ bit). Một phép tách đưa $$n_L$$ trong số $$n$$ mẫu của nút sang trái và $$n_R$$ mẫu sang phải, và chất lượng của phép tách là **mức giảm độ hỗn tạp**

$$
\Delta = I(\text{parent}) - \frac{n_L}{n}\, I(\text{left}) - \frac{n_R}{n}\, I(\text{right}),
$$

với $$I$$ là $$G$$ hoặc $$H$$ (parent, left, right là nút cha, nút con trái và nút con phải). Các nút con được đánh trọng số theo kích thước, nên việc tách riêng một mẫu ra khỏi một nút lớn, hỗn tạp hầu như không mang lại lợi ích gì. Khi dùng entropy, $$\Delta$$ là **độ lợi thông tin (information gain)**: [[Mutual Information|thông tin tương hỗ]] giữa phép tách và nhãn, tức số bit mà câu trả lời cho bạn biết về lớp.

### Độ lợi thông tin trên tám mẫu {#information-gain-on-eight-examples}

Một nút chứa 8 mẫu, 4 dương và 4 âm, nên $$G = 0.5$$ và $$H = 1$$ bit. Có hai phép tách ứng viên:

- **Phép tách A** đưa (3+, 1−) sang trái và (1+, 3−) sang phải.
- **Phép tách B** đưa (4+, 2−) sang trái và (0+, 2−) sang phải.

Phép tách A. Mỗi nút con có tỉ lệ $$(0.75, 0.25)$$:

$$
G = 1 - 0.75^2 - 0.25^2 = 0.375, \qquad H = -0.75 \log_2 0.75 - 0.25 \log_2 0.25 = 0.811 .
$$

Cả hai nút con có trọng số $$4/8$$, nên $$\Delta_G = 0.5 - 0.375 = 0.125$$ và độ lợi thông tin là $$1 - 0.811 = 0.189$$ bit.

Phép tách B. Nút con trái có tỉ lệ $$(2/3, 1/3)$$: $$G = 1 - 4/9 - 1/9 = 0.444$$ và $$H = 0.918$$ bit. Nút con phải thuần nhất: $$G = H = 0$$. Với trọng số $$6/8$$ và $$2/8$$:

$$
\Delta_G = 0.5 - \tfrac{6}{8} \times 0.444 = 0.167, \qquad \text{gain} = 1 - \tfrac{6}{8} \times 0.918 = 0.311 \text{ bits}.
$$

Phép tách B thắng theo cả hai tiêu chí. Trong thực tế, Gini và entropy gần như luôn chọn cùng một phép tách; Gini là mặc định trong nhiều thư viện vì không cần tính logarit.

### Sao không đếm số lỗi cho đơn giản? {#why-not-just-count-mistakes}

Thước đo độ hỗn tạp hiển nhiên nhất là **tỉ lệ phân loại sai** $$1 - \max_k p_k$$, tức tỉ lệ các mẫu không thuộc lớp đa số của nút. Với ví dụ trên, nó thất bại: phép tách A phân loại sai $$1 + 1 = 2$$ trên 8 mẫu, phép tách B sai $$2 + 0 = 2$$ trên 8 mẫu, cùng là 0.25, và nút cha sai 4 trên 8, nên hai phép tách cho cùng một mức giảm. Thế nhưng phép tách B rõ ràng hữu ích hơn: nó tạo ra một lá thuần nhất và chỉ còn lại một nút cần tách tiếp.

Nó thậm chí có thể không thấy tiến bộ nào. Lấy một nút có 8 mẫu dương và 2 mẫu âm, và một phép tách đưa (4+, 0−) sang trái và (4+, 2−) sang phải. Nút con trái thuần nhất, đó là tiến bộ thật. Nhưng cả hai nút con vẫn dự đoán dương, nên trước và sau khi tách vẫn sai đúng 2 mẫu đó:

| Độ hỗn tạp | Nút cha | Trái, trọng số 4/10 | Phải, trọng số 6/10 | Mức giảm |
| --- | --- | --- | --- | --- |
| Phân loại sai | 0.2 | 0 | 0.333 | $$0.2 - 0.6 \times 0.333 = 0$$ |
| Gini | 0.32 | 0 | 0.444 | $$0.32 - 0.6 \times 0.444 = 0.053$$ |

Sự khác biệt đến từ hình dạng của mỗi hàm khi vẽ nó theo tỉ lệ mẫu dương. Tỉ lệ của nút cha, ở đây là 0.8, là trung bình có trọng số của tỉ lệ ở hai nút con, 1 và 0.667.

- Tỉ lệ phân loại sai là một đường thẳng ở mỗi phía của 0.5. Nếu cả hai nút con nằm cùng một phía, lấy trung bình hai điểm của một đường thẳng cho một điểm trên chính đường đó, nên độ hỗn tạp trung bình bằng độ hỗn tạp của nút cha và mức giảm là 0.
- Gini và entropy là những đường cong uốn xuống ở mọi nơi (*lõm ngặt*). Lấy trung bình hai điểm khác nhau của một đường cong như vậy luôn cho một điểm nằm dưới đường cong; điều này gọi là bất đẳng thức Jensen. Vì vậy bất kỳ phép tách nào làm thay đổi tỉ lệ lớp đều làm giảm độ hỗn tạp có trọng số, và những phép tách đẩy tỉ lệ về gần 0 hoặc 1 được thưởng nhiều nhất.

### Cây hồi quy {#regression-trees}

Với biến mục tiêu là số thực, lá dự đoán giá trị trung bình $$\bar y$$ của các mẫu trong nó, và độ hỗn tạp là tổng bình phương sai số quanh giá trị đó, $$\sum_{i \in \text{node}} (y_i - \bar y)^2$$. Phép tách tốt nhất là phép tách làm giảm nhiều nhất tổng bình phương sai số của hai nút con: một [[Loss Functions|loss bình phương]] được cực tiểu hóa theo từng phép tách một.

Mỗi lá dự đoán một hằng số, nên cây hồi quy là một hàm bậc thang. Ra ngoài miền giá trị của đầu vào huấn luyện, nó giữ nguyên giá trị của lá ngoài cùng, dù xu hướng có rõ đến đâu. Khác với [[Linear Regression]], cây không ngoại suy được, và các rừng cùng boosted tree ở phần dưới cũng vậy.

## Cây sâu thì overfit {#deep-trees-overfit}

Cứ tiếp tục tách thì cuối cùng mỗi lá chỉ còn một mẫu (hoặc các mẫu giống hệt nhau): lỗi huấn luyện bằng 0. Một cây như vậy đã học thuộc cả nhiễu. Nó cũng không ổn định: thay đổi vài điểm huấn luyện là phép tách ở gốc có thể đổi, kéo theo mọi thứ bên dưới. Theo ngôn ngữ của bài [[Overfitting and Generalization]], cây sâu có độ chệch thấp và phương sai rất cao.

Có ba cách kiểm soát tiêu chuẩn, mỗi cách là một siêu tham số được chọn trên dữ liệu validation ([[Train, Validation and Test Sets]]):

- **Độ sâu tối đa**: một cây có độ sâu $$D$$ có nhiều nhất $$2^D$$ lá.
- **Kích thước lá tối thiểu**: từ chối những phép tách để lại ít hơn, chẳng hạn, 5 mẫu trong một nút con.
- **Cost-complexity pruning** (cắt tỉa theo chi phí–độ phức tạp): xây một cây lớn $$T_0$$, rồi chọn cây con $$T$$ cực tiểu hóa

$$
C_\alpha(T) = \sum_{m=1}^{\lvert T \rvert} n_m\, I(R_m) + \alpha \lvert T \rvert ,
$$

trong đó $$\lvert T \rvert$$ là số lá và $$n_m$$ là số mẫu trong lá $$m$$. Số hạng thứ nhất là phần lỗi còn lại, và số hạng thứ hai tính một cái giá $$\alpha$$ cho mỗi lá.

Ví dụ, so sánh một cây có 10 lá và số hạng thứ nhất bằng 4 với một cây đã cắt tỉa có 3 lá và số hạng thứ nhất bằng 9. Với $$\alpha = 0.5$$, chi phí của chúng là $$4 + 5 = 9$$ và $$9 + 1.5 = 10.5$$, nên cây lớn thắng. Với $$\alpha = 1$$, chi phí là $$4 + 10 = 14$$ và $$9 + 3 = 12$$, nên cây nhỏ thắng.

Đây lại là [[Regularization]]: một loss huấn luyện cộng với một hình phạt theo kích thước, và $$\alpha$$ cân bằng giữa hai phần. Khi $$\alpha$$ tăng, cây con tốt nhất nhỏ dần qua một dãy các lần cắt tỉa lồng nhau, và cross-validation sẽ chọn $$\alpha$$.

Xây cây thật sâu rồi mới cắt tỉa hiệu quả hơn là dừng sớm, vì một phép tách trông vô dụng khi đứng riêng lại có thể mở đường cho một phép tách rất hữu ích bên dưới nó (mẫu XOR là ví dụ kinh điển: riêng từng đặc trưng không tách được các lớp, nhưng cả hai cùng nhau thì được).

## Bagging và random forest {#bagging-and-random-forests}

Vì một cây sâu đơn lẻ có độ chệch thấp và phương sai cao, hãy lấy trung bình nhiều cây. Nếu có $$B$$ tập huấn luyện độc lập, lấy trung bình $$B$$ cây sẽ giữ nguyên độ chệch và chia phương sai cho $$B$$. Ta chỉ có một tập huấn luyện, nên **bagging** (bootstrap aggregating) giả lập các tập còn lại: rút $$B$$ **mẫu bootstrap** (bootstrap sample), mỗi mẫu bootstrap gồm $$n$$ điểm được rút có hoàn lại từ $$n$$ mẫu huấn luyện; xây một cây sâu, không cắt tỉa, trên mỗi mẫu; dự đoán bằng cách lấy trung bình (hồi quy) hoặc bỏ phiếu (phân loại).

### Vì sao tương quan giữa các cây hạn chế lợi ích {#why-correlation-limits-the-gain}

Các cây bootstrap không độc lập với nhau: chúng được huấn luyện trên dữ liệu chồng lấn nhau và có xu hướng chọn cùng những đặc trưng mạnh ở trên cùng. Giả sử dự đoán của mỗi cây tại một điểm có phương sai $$\sigma^2$$ và mỗi cặp cây có hệ số tương quan $$\rho$$. Phương sai của trung bình $$\bar f = \frac{1}{B} \sum_b f_b$$ là

$$
\operatorname{Var}[\bar f] = \frac{1}{B^2} \Big( \sum_b \operatorname{Var}[f_b] + \sum_{b \ne b'} \operatorname{Cov}[f_b, f_{b'}] \Big)
$$

$$
= \frac{1}{B^2} \big( B \sigma^2 + B(B - 1) \rho \sigma^2 \big)
$$

$$
= \rho\, \sigma^2 + \frac{1 - \rho}{B}\, \sigma^2 .
$$

Số hạng thứ hai biến mất khi $$B$$ tăng; số hạng thứ nhất thì không. Với $$\rho = 0.6$$, dù có vô số cây thì phương sai cũng chỉ giảm xuống $$0.6\,\sigma^2$$; với $$\rho = 0.3$$ là $$0.3\,\sigma^2$$. Thêm cây không bao giờ có hại (nó không gây overfitting) nhưng lợi ích nhanh chóng chững lại. Muốn đi xa hơn, phải giảm $$\rho$$.

**Random forest (rừng ngẫu nhiên)** giảm nó bằng cách đưa thêm yếu tố ngẫu nhiên vào mỗi phép tách: tại mỗi nút, chỉ được xét một tập con ngẫu nhiên gồm $$m$$ trong số $$d$$ đặc trưng. Giá trị mặc định thường dùng là $$m \approx \sqrt d$$ cho phân loại và $$m \approx d/3$$ cho hồi quy. Khi đó, một đặc trưng áp đảo không thể đứng đầu mọi cây nữa, nên các cây khác nhau nhiều hơn và sai số của chúng triệt tiêu nhau một phần. Từng cây tệ đi một chút, nhưng trung bình lại tốt hơn. Hãy kiểm tra giá trị mặc định trong thư viện bạn dùng: `RandomForestRegressor` của scikit-learn xét cả $$d$$ đặc trưng, tức là bagging thuần túy, trừ khi bạn đặt `max_features`.

Hình 2 đặt một cây nông, một cây phát triển hết cỡ và một rừng cạnh nhau trên dữ liệu thật: phân biệt ba loài chim cánh cụt dựa trên hai số đo của mỏ.

<figure class="nb-fig">
<img src="/assets/img/notebook/decision-trees-penguins.png" alt="Bốn panel về 342 con chim cánh cụt Palmer, vẽ theo chiều dài mỏ (trục x) và độ dày mỏ (trục y), tô màu theo loài: Adelie (cam), Chinstrap (hồng), Gentoo (xanh lá). a: một cây độ sâu 2 cắt mặt phẳng thành bốn hình chữ nhật song song với trục, ba vùng loài, với accuracy huấn luyện 0.94. b: một cây phát triển hết cỡ với 21 lá tạo ra những dải dọc mỏng và các vết khía nhỏ quanh từng điểm riêng lẻ, accuracy huấn luyện 1.00. c: một random forest gồm 300 cây có đường biên dạng bậc thang bám sát ranh giới giữa các lớp hơn, accuracy huấn luyện 1.00. d: accuracy theo độ sâu tối đa của cây từ 1 đến 12; accuracy huấn luyện (xanh dương) tăng lên 1.00, accuracy trên dữ liệu giữ lại (đỏ) chững lại quanh 0.95 từ độ sâu 4 trở đi, và một đường nét đứt đánh dấu accuracy trên dữ liệu giữ lại của rừng là 0.96, cao hơn mọi cây đơn lẻ." loading="lazy">
<figcaption>Hình 2. Các cây và một rừng phân loại 342 con chim cánh cụt theo chiều dài và độ dày mỏ. (a) Một cây độ sâu 2: bốn hình chữ nhật, đã đúng 94%. (b) Một cây phát triển hết cỡ: đúng 100% trên dữ liệu huấn luyện, với những dải mỏng chỉ tồn tại để bắt một hai điểm. (c) Một random forest gồm 300 cây: đường biên của nó là trung bình của nhiều hình bậc thang. (d) Khi độ sâu tăng, accuracy huấn luyện tiếp tục tăng, còn accuracy trên dữ liệu giữ lại chững ở khoảng 0.95; rừng đạt 0.958. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Gorman, Williams và Fraser (2014), chim cánh cụt quần đảo Palmer, CC0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

### Lỗi out-of-bag {#out-of-bag-error}

Mỗi mẫu bootstrap bỏ sót một mẫu huấn luyện cụ thể với xác suất $$(1 - 1/n)^n \approx e^{-1} \approx 0.368$$. Vì vậy mỗi mẫu bị loại khỏi khoảng một phần ba số cây, và những cây đó có thể dự đoán nó như thể nó là dữ liệu validation. Lấy trung bình các dự đoán **out-of-bag** này trên mọi mẫu cho ta một ước lượng lỗi trên tập test mà không tốn thêm chi phí, cũng không cần một tập validation riêng.

## Boosting {#boosting}

Bagging xây song song nhiều cây lớn độc lập rồi lấy trung bình để giảm phương sai. **Boosting** xây các cây nhỏ *nối tiếp nhau*, mỗi cây sửa lỗi của tổ hợp hiện có, để giảm độ chệch.

Bắt đầu từ một hằng số, $$F_0(x) = \bar y$$. Ở vòng $$m$$, khớp một cây hồi quy nhỏ $$h_m$$ (độ sâu chẳng hạn từ 1 đến 6) với các **phần dư (residual)** hiện tại $$r_i = y_i - F_{m-1}(x_i)$$, rồi cộng cây đó vào sau khi nhân với một hệ số nhỏ:

$$
F_m(x) = F_{m-1}(x) + \nu\, h_m(x),
$$

với một **learning rate** (hệ số co, shrinkage) $$\nu$$ như 0.1. Nhiều bước nhỏ tổng quát hóa tốt hơn vài bước lớn, đổi lại cần nhiều vòng hơn; số vòng được chọn bằng early stopping trên dữ liệu validation.

### Tính tay: một bước boosting {#a-boosting-step-by-hand}

Bốn điểm $$x = 1, 2, 3, 4$$ với giá trị mục tiêu $$y = (1, 2, 6, 7)$$. Bắt đầu với giá trị trung bình, $$F_0 = 4$$; MSE là $$(9 + 4 + 4 + 9)/4 = 6.5$$.

1. Phần dư: $$r = (-3, -2, 2, 3)$$.
2. Khớp một stump (cây độ sâu 1) với các phần dư. Phép tách tốt nhất nằm giữa $$x = 2$$ và $$x = 3$$, với giá trị trung bình ở hai lá là $$-2.5$$ và $$2.5$$.
3. Cập nhật với $$\nu = 0.5$$: $$F_1 = 4 + 0.5 \times (-2.5, -2.5, 2.5, 2.5) = (2.75, 2.75, 5.25, 5.25)$$.
4. Phần dư mới $$(-1.75, -0.75, 0.75, 1.75)$$, MSE $$= 1.81$$. Stump tiếp theo sẽ lại tách các phần dư này.

### Gradient descent trong không gian hàm {#gradient-descent-in-function-space}

Vì sao lại khớp phần dư? Vì phần dư cho biết phải dịch mỗi giá trị dự đoán về phía nào để giảm loss. Lấy điểm đầu tiên ở trên: giá trị mục tiêu là 1 và dự đoán là 4. Với loss bình phương $$L = \frac12 (y_i - F(x_i))^2$$, đạo hàm của loss theo giá trị dự đoán là $$4 - 1 = 3$$, nên tăng dự đoán thì loss tăng. Số đối của đạo hàm đó là $$-3$$, đúng bằng phần dư. Tổng quát:

$$
-\frac{\partial L}{\partial F(x_i)} = y_i - F(x_i) = r_i .
$$

[[Gradient Descent]], được trình bày ở một chương sau, giảm loss bằng cách đi từng bước nhỏ theo gradient âm. Boosting cũng làm như vậy, với $$n$$ giá trị dự đoán đóng vai trò các tham số. Mỗi vòng có ba phần:

1. Tính gradient âm tại mọi điểm huấn luyện. Nó cho biết mỗi giá trị dự đoán nên dịch thế nào.
2. Khớp một cây $$h_m$$ với các con số này. Cần đến cây vì bước đi phải là một hàm xác định ở mọi nơi, chứ không chỉ tại các điểm huấn luyện: $$h_m$$ là xấp xỉ tốt nhất có dạng cây của gradient âm.
3. Cộng thêm $$\nu$$ lần cây đó, tức một bước cỡ $$\nu$$ theo hướng ấy.

**Gradient boosting** áp dụng các bước này cho mọi loss khả vi. Với loss logistic, "phần dư" trở thành $$y_i - \hat p_i$$, nhãn trừ xác suất dự đoán, đúng là tín hiệu lỗi của [[Logistic Regression]]. AdaBoost, thuật toán boosting thành công đầu tiên, hóa ra cũng chính là cơ chế này với loss mũ (exponential loss).

Các thư viện hiện đại (XGBoost, LightGBM, CatBoost) bổ sung bước bậc hai (Newton), một hình phạt L2 trên giá trị của các lá, lấy mẫu con theo hàng và theo đặc trưng, và cách tìm phép tách nhanh dựa trên histogram. Trên dữ liệu dạng bảng với các đặc trưng không đồng nhất (hồ sơ kinh doanh, biến lâm sàng, số liệu tổng hợp từ cảm biến), gradient-boosted tree vẫn thuộc nhóm phương pháp mạnh và đáng tin cậy nhất, thường ngang hoặc hơn [[Neural Networks]]; còn mạng nơ-ron thắng trên ảnh, âm thanh và văn bản, nơi đầu vào thô đồng nhất và cấu trúc cần được học ra.

Đối thủ mạnh nhất của chúng mới xuất hiện gần đây. Các **mô hình nền tảng cho dữ liệu dạng bảng** (tabular foundation model) như [TabPFN](https://arxiv.org/abs/2207.01848) là những transformer được pretrain trên các bảng dữ liệu tổng hợp. Chúng đọc toàn bộ tập huấn luyện làm ngữ cảnh rồi dự đoán các hàng của tập test trong một lượt forward, không cần khớp tham số ([[In-Context Learning]]). Trên 142 tập dữ liệu của một benchmark năm 2026, [BeyondArena](https://arxiv.org/abs/2606.30410), các mô hình mở thuộc loại này dẫn đầu trên các bảng nhỏ và vẫn cạnh tranh được tới khoảng 100,000 hàng huấn luyện. Boosted tree và mạng nơ-ron đã được tinh chỉnh vẫn thắng trên các bảng lớn hơn, và trên dữ liệu theo nhóm, nơi các hàng của tập test đến từ những nhóm (khách hàng, máy móc, địa điểm) chưa từng xuất hiện trong lúc huấn luyện. Thứ hạng này thay đổi nhanh: tháng 12 năm 2026, một mô hình mới hơn có trọng số mở (chỉ cho mục đích phi thương mại), [Causilo 1.5](https://arxiv.org/abs/2612.08668), báo cáo rằng nó dẫn đầu cả trên dữ liệu theo nhóm, nhưng vẫn chưa dẫn đầu trên các bảng có hơn 100,000 hàng huấn luyện.

## Đọc hiểu một rừng {#reading-a-forest}

Một rừng 500 cây thì không còn đọc được nữa. Có hai cách tóm tắt thông dụng. **Độ quan trọng dựa trên độ hỗn tạp (impurity-based importance)**: với mỗi đặc trưng, cộng mức giảm độ hỗn tạp của mọi phép tách có dùng đặc trưng đó; cách này có sẵn, không tốn thêm chi phí, nhưng thiên vị các đặc trưng có nhiều giá trị khác nhau, vì chúng cho nhiều ngưỡng ứng viên hơn. **Permutation importance** (độ quan trọng hoán vị): xáo trộn cột của một đặc trưng trong dữ liệu validation rồi đo điểm số giảm bao nhiêu; cách này chậm hơn và trung thực hơn, nhưng nó chia công lao giữa các đặc trưng tương quan với nhau, vì mô hình có thể dựa vào đặc trưng tương quan còn lại thay thế.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một nút chứa 5 mẫu dương và 5 mẫu âm. Một phép tách đưa (4+, 1−) sang trái và (1+, 4−) sang phải. Hãy tính mức giảm độ hỗn tạp Gini.</summary>

Nút cha có $$G = 0.5$$. Mỗi nút con có tỉ lệ $$(0.8, 0.2)$$, nên $$G = 1 - 0.64 - 0.04 = 0.32$$. Cả hai nút con đều có trọng số $$5/10$$, nên độ hỗn tạp có trọng số của các nút con là 0.32 và $$\Delta_G = 0.5 - 0.32 = 0.18$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Dự đoán của mỗi cây có phương sai $$\sigma^2$$ và hai cây bất kỳ có hệ số tương quan $$\rho = 0.5$$. Phương sai của trung bình 10 cây là bao nhiêu, và của vô số cây? Random forest xử lý chuyện này thế nào?</summary>

$$\rho\sigma^2 + (1 - \rho)\sigma^2/B$$ cho $$0.5\sigma^2 + 0.05\sigma^2 = 0.55\,\sigma^2$$ khi $$B = 10$$, và giới hạn chỉ là $$0.5\,\sigma^2$$. Thêm cây không vượt qua được số hạng tương quan, nên random forest giảm $$\rho$$ bằng cách cho mỗi phép tách chỉ xét một tập con ngẫu nhiên của các đặc trưng (xem [Vì sao tương quan giữa các cây hạn chế lợi ích](#why-correlation-limits-the-gain)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trước khi huấn luyện một cây quyết định, có nên chuẩn hóa các đặc trưng hay lấy log một đặc trưng bị lệch không?</summary>

Không có gì khác biệt. Một phép tách chỉ hỏi $$x_j$$ có nhỏ hơn một ngưỡng hay không, và mọi phép biến đổi tăng của một đặc trưng đều giữ nguyên thứ tự các giá trị, nên ra đúng các phân hoạch đó và đúng cây đó. Việc co giãn thang đo quan trọng với các mô hình dựa trên khoảng cách hay gradient, không phải với cây.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Thêm cây có làm một random forest bị overfit không? Còn thêm vòng cho gradient boosting thì sao?</summary>

Thêm cây vào rừng không bao giờ có hại; trung bình chỉ đơn giản là ngừng cải thiện. Boosting thì khác: mỗi vòng khớp sâu thêm vào phần dư hiện tại, nên với đủ nhiều vòng nó sẽ khớp cả nhiễu, và số vòng phải được chọn bằng early stopping trên dữ liệu validation.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong gradient boosting cho phân loại nhị phân với loss logistic, mỗi cây mới khớp với giá trị mục tiêu nào?</summary>

Gradient âm của loss theo các giá trị dự đoán hiện tại, mà với loss logistic là $$y_i - \hat p_i$$, nhãn trừ xác suất dự đoán. Với loss bình phương, cùng công thức đó cho ra các phần dư thông thường (xem [Gradient descent trong không gian hàm](#gradient-descent-in-function-space)).

</details>

## Tìm hiểu thêm {#learn-more}

- [An Introduction to Statistical Learning](https://www.statlearning.com/), chương 8 "Tree-Based Methods" (cây, bagging, random forest, boosting).
- [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/), chương 10 "Boosting and Additive Trees" và chương 15 "Random Forests".
- [CS229 supervised learning cheatsheet](https://stanford.edu/~shervine/teaching/cs-229/cheatsheet-supervised-learning): phần về các phương pháp dựa trên cây và phương pháp tổ hợp (ensemble).

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Các cây và một rừng phân loại 342 con chim cánh cụt theo chiều dài và độ dày mỏ.

(a) Một cây độ sâu 2: bốn hình chữ nhật, đã đúng 94% trên dữ liệu huấn luyện.

(b) Khi phát triển đến lúc mọi lá đều thuần nhất, cây đạt accuracy huấn luyện 100% với 21 lá, trong đó nhiều lá là những dải mỏng chỉ tồn tại để bắt một hai điểm.

(c) Một random forest gồm 300 cây bootstrap (với hai đặc trưng, mỗi phép tách chỉ được xét một đặc trưng, chọn ngẫu nhiên): nó cũng khớp hoàn hảo dữ liệu huấn luyện, nhưng đường biên của nó là trung bình của nhiều hình bậc thang khác nhau.

(d) Accuracy theo độ sâu tối đa, ước lượng bằng 5-fold cross-validation lặp lại 10 lần. Accuracy huấn luyện tiếp tục tăng lên 1.00 trong khi accuracy trên dữ liệu giữ lại chững ở khoảng 0.95 (0.947 ở độ sâu 6, 0.946 khi phát triển hết cỡ); rừng đạt 0.958, tốt hơn mọi cây đơn lẻ.

</div>
