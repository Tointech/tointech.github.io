---
title: Decision Trees and Ensembles
subtitle: "Cây quyết định và mô hình tổ hợp"
updated: 2027-01-02
order: 6
tags: [supervised]
aliases: [Decision Trees, Random Forests]
---

> **Vì sao quan trọng?** Decision tree (cây quyết định) dự đoán bằng cách hỏi vài câu có/không đơn giản, nên con người có thể đọc và kiểm tra một cây nhỏ. Đầu vào của nó có thể trộn lẫn các con số và các loại (category), và không cần chuẩn hóa thang đo. Một cây đơn lẻ thường không chính xác lắm, nhưng nhiều cây cùng nhau thì có. Khi được xây nối tiếp nhau, cây sau sửa lỗi của các cây trước (gradient boosting), chúng thuộc nhóm mô hình chính xác nhất cho dữ liệu dạng bảng có hàng và cột. Khi được xây riêng rẽ rồi lấy trung bình (random forest), chúng cho kết quả ban đầu tốt mà ít phải tinh chỉnh.

**Cần biết trước:** [[Entropy]] · [[Overfitting and Generalization]] · [[Loss Functions]]<br>**Đọc tiếp:** [[Gradient Descent]] · [[Neural Networks]]
{: .nb-path}

## Trò chơi hai mươi câu hỏi với dữ liệu đầu vào {#twenty-questions-about-the-input}

Một bác sĩ phân loại bệnh nhân cấp cứu sẽ hỏi vài câu có/không: "Nhiệt độ có trên 38 °C không? Nếu có, bệnh nhân có trên 65 tuổi không?" Mỗi câu trả lời thu hẹp các khả năng, cho đến khi quyết định trở nên rõ ràng. Một **decision tree** (cây quyết định) học một chuỗi câu hỏi như thế từ dữ liệu.

Mỗi câu hỏi là một **nút** (node) của cây. Nó so sánh một đặc trưng $$x_j$$ của đầu vào với một ngưỡng $$s$$: "$$x_j < s$$ không?", chẳng hạn "tuổi có dưới 65 không?". Câu trả lời dẫn theo một nhánh tới nút tiếp theo, hoặc tới một điểm cuối, gọi là **lá** (leaf). Để dự đoán cho một đầu vào mới, bắt đầu từ nút trên cùng, gọi là **gốc** (root), rồi đi theo các câu trả lời xuống tới một lá. Trong lúc huấn luyện, mọi mẫu huấn luyện cũng đã rơi vào một lá nào đó. Dự đoán là điều mà các mẫu trong lá này cho biết:

- Để dự đoán một lớp (phân loại), lấy lớp mà đa số các mẫu đó thuộc về. Tỉ lệ của mỗi lớp cũng là ước lượng cho xác suất của nó: 9 bệnh nhân bị bệnh trong 10 người ở lá cho 0.9.
- Để dự đoán một con số (hồi quy), lấy trung bình các giá trị đã biết của chúng.

Với hai đặc trưng, ta vẽ được điều này. Mỗi đầu vào là một điểm trên mặt phẳng, và câu hỏi "$$x_1 < 3$$ không?" cắt mặt phẳng bằng một đường thẳng đứng, còn câu hỏi về $$x_2$$ cắt bằng một đường nằm ngang. Mỗi câu hỏi tiếp theo lại cắt một trong các mảnh đó. Vì vậy cây chia mặt phẳng thành các hình chữ nhật $$R_1, \dots, R_M$$, mỗi lá một hình, và cho cùng một câu trả lời ở mọi chỗ trong một hình chữ nhật. Viết thành công thức:

$$
f(x) = \sum_{m=1}^{M} c_m \,[x \in R_m].
$$

Ở đây $$M$$ là số lá và $$c_m$$ là dự đoán của lá $$m$$. Ngoặc vuông $$[x \in R_m]$$ bằng 1 nếu $$x$$ nằm trong hình chữ nhật $$R_m$$ và bằng 0 nếu không. Vì $$x$$ nằm trong đúng một hình chữ nhật, chỉ có $$c_m$$ của lá đó còn lại trong tổng.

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
<figcaption>Hình 1. Một cây độ sâu 2 (trái), tức là hỏi hai câu trên mỗi đường đi, và các hình chữ nhật mà nó tạo ra (phải). Phép kiểm tra ở gốc x₁ &lt; 3 là đường thẳng đứng đậm; sau đó mỗi nút con chia nửa của mình tại một độ cao x₂ khác nhau. Bốn lá, bốn hình chữ nhật, mỗi hình một giá trị dự đoán hằng số (cam hoặc xanh dương). Mọi đường biên đều song song với một trục.</figcaption>
</figure>

Một câu hỏi chỉ hỏi $$x_j$$ có nhỏ hơn $$s$$ hay không, nên chỉ thứ tự của các giá trị là quan trọng, không phải độ lớn của chúng. Đó là lý do cây không cần chuẩn hóa thang đo đặc trưng. Đo tuổi bằng tháng thay vì năm, hay lấy log của thu nhập, vẫn giữ nguyên thứ tự, và cây tìm ra đúng các nhóm mẫu huấn luyện đó. Các loại (category) cũng dùng được, với những câu hỏi như "nhóm máu có phải A hoặc B không?".

Những nhát cắt song song với trục cũng có cái giá của chúng. Nếu ranh giới thật giữa hai lớp là đường chéo, chẳng hạn $$x_1 = x_2$$, thì không nhát cắt nào đi theo nó được. Cây phải bắt chước nó bằng một hình bậc thang gồm nhiều hình chữ nhật nhỏ.

## Chọn phép tách {#choosing-a-split}

Máy tính chọn các câu hỏi như thế nào? So sánh mọi cây có thể có sẽ mất quá nhiều thời gian, vì số lượng cây bùng nổ theo kích thước dữ liệu (bài toán này là NP-khó: chưa ai biết một phương pháp chính xác nào mà nhanh). Vì vậy cây được xây theo kiểu **tham lam** (greedy), mỗi lần một câu hỏi. Tại mỗi nút, thử mọi đặc trưng $$j$$ và mọi ngưỡng $$s$$, rồi giữ lại câu hỏi, gọi là một **phép tách** (split), trông tốt nhất ngay lúc đó. Về sau nó không bao giờ được thay đổi.

Với một đặc trưng có giá trị số, chỉ cần thử ít ngưỡng. Nếu các tuổi trong một nút sau khi sắp xếp là 30, 40 và 60, mọi ngưỡng nằm giữa 40 và 60 đều tạo ra cùng hai nhóm, nên chỉ cần điểm giữa 50. Với $$n$$ mẫu trong nút, có nhiều nhất $$n - 1$$ điểm giữa như vậy.

Một phép tách là tốt nếu nó tách được các lớp, sao cho mỗi nút trong hai nút mới, gọi là **nút con**, chứa chủ yếu một lớp. Một nút chỉ có một lớp gọi là **thuần nhất** (pure). Mức độ trộn lẫn của một nút được đo bằng **độ hỗn tạp** (impurity). Gọi $$p_1, \dots, p_K$$ là tỉ lệ của $$K$$ lớp trong nút. Có hai thước đo thông dụng:

- **Gini impurity**: $$G = \sum_k p_k (1 - p_k) = 1 - \sum_k p_k^2$$. Rút ngẫu nhiên một mẫu từ nút, trả lại, rồi rút lần nữa. $$G$$ là xác suất để hai mẫu đó thuộc hai lớp khác nhau.
- **[[Entropy]]**: $$H = -\sum_k p_k \log_2 p_k$$, tính bằng bit. Đó là số câu hỏi có/không trung bình cần có để biết được lớp của một mẫu ngẫu nhiên.

Cả hai đều bằng 0 với một nút thuần nhất. Chúng lớn nhất khi các lớp trộn đều nhau: với hai lớp có tỉ lệ 0.5 và 0.5, $$G = 1 - 0.25 - 0.25 = 0.5$$ và $$H = 1$$ bit.

Bây giờ so sánh nút trước khi tách, gọi là **nút cha**, với hai nút con của nó. Trong số $$n$$ mẫu của nó, $$n_L$$ mẫu sang trái và $$n_R$$ mẫu sang phải. Gọi $$I$$ là độ hỗn tạp đã chọn, $$G$$ hoặc $$H$$. Chất lượng của phép tách là **mức giảm độ hỗn tạp**: độ hỗn tạp của nút cha trừ đi độ hỗn tạp trung bình của các nút con, trong đó mỗi nút con được tính theo tỉ lệ mẫu của nó:

$$
\Delta = I(\text{parent}) - \frac{n_L}{n}\, I(\text{left}) - \frac{n_R}{n}\, I(\text{right}).
$$

(parent, left, right là nút cha, nút con trái và nút con phải). Do có trọng số, việc tách riêng một mẫu ra khỏi một nút gồm 1,000 mẫu lẫn lộn hầu như không mang lại lợi ích gì: nút con thuần nhất chỉ được tính $$1/1000$$. Khi $$I$$ là entropy, $$\Delta$$ được gọi là **độ lợi thông tin** (information gain). Đó là số bit mà câu trả lời cho bạn biết về lớp ([[Mutual Information|thông tin tương hỗ]] giữa hai bên).

### Độ lợi thông tin trên tám mẫu {#information-gain-on-eight-examples}

Một nút chứa 8 mẫu, 4 dương và 4 âm, nên $$G = 0.5$$ và $$H = 1$$ bit. Có hai phép tách ứng viên:

- **Phép tách A** đưa (3+, 1−) sang trái và (1+, 3−) sang phải, tức là 3 mẫu dương và 1 mẫu âm sang trái, 1 mẫu dương và 3 mẫu âm sang phải.
- **Phép tách B** đưa (4+, 2−) sang trái và (0+, 2−) sang phải.

**Phép tách A.** Mỗi nút con có một lớp chiếm tỉ lệ $$3/4 = 0.75$$ và lớp kia chiếm 0.25. Lớp nào chiếm phần lớn hơn không ảnh hưởng đến độ hỗn tạp:

$$
G = 1 - 0.75^2 - 0.25^2 = 0.375, \qquad H = -0.75 \log_2 0.75 - 0.25 \log_2 0.25 = 0.811 .
$$

Cả hai nút con đều chứa 4 trong 8 mẫu và có cùng độ hỗn tạp, nên trung bình của chúng là 0.375 với Gini và 0.811 với entropy. Mức giảm Gini là $$\Delta_G = 0.5 - 0.375 = 0.125$$, và độ lợi thông tin là $$1 - 0.811 = 0.189$$ bit.

**Phép tách B.** Nút con trái chứa 6 mẫu, 4 dương và 2 âm, nên các tỉ lệ là $$(2/3, 1/3)$$: $$G = 1 - 4/9 - 1/9 = 0.444$$ và $$H = 0.918$$ bit. Nút con phải thuần nhất: $$G = H = 0$$. Với trọng số $$6/8$$ và $$2/8$$:

$$
\Delta_G = 0.5 - \tfrac{6}{8} \times 0.444 = 0.167, \qquad \text{gain} = 1 - \tfrac{6}{8} \times 0.918 = 0.311 \text{ bits}.
$$

Phép tách B cho mức giảm lớn hơn theo cả hai thước đo, nên cây hỏi câu B. Trong thực tế, Gini và entropy chọn cùng một phép tách trong hầu hết các trường hợp. Nhiều thư viện dùng Gini làm mặc định vì nó không cần tính logarit và tính nhanh hơn một chút.

### Sao không đếm số lỗi cho đơn giản? {#why-not-just-count-mistakes}

Một thước đo đơn giản hơn là **tỉ lệ phân loại sai**: dự đoán lớp phổ biến nhất của nút rồi đếm tỉ lệ mẫu không thuộc lớp đó, $$1 - \max_k p_k$$. Với ví dụ trên, nó không phân biệt được hai phép tách. Nút cha sai 4 trên 8 mẫu. Phép tách A sai 1 mẫu ở mỗi nút con, tổng cộng 2 trên 8. Phép tách B sai 2 mẫu âm ở nút con trái và không sai mẫu nào ở bên phải, cũng là 2 trên 8. Nhưng phép tách B hữu ích hơn. Nút con phải của nó đã xong, chỉ nút bên trái cần hỏi thêm, trong khi phép tách A để lại hai nút con lẫn lộn.

Tỉ lệ phân loại sai thậm chí có thể không cho thấy tiến bộ nào. Lấy một nút có 8 mẫu dương và 2 mẫu âm, và một phép tách đưa (4+, 0−) sang trái và (4+, 2−) sang phải. Nút con trái thuần nhất, đó là tiến bộ thật. Nhưng cả hai nút con vẫn dự đoán dương, nên trước và sau khi tách vẫn sai đúng 2 mẫu đó. Trong bảng, nút con phải sai 2 trên 6 mẫu, tức 0.333, và Gini impurity của nó là $$1 - (4/6)^2 - (2/6)^2 = 0.444$$. Gini impurity của nút cha là $$1 - 0.8^2 - 0.2^2 = 0.32$$:

| Độ hỗn tạp | Nút cha | Trái, trọng số 4/10 | Phải, trọng số 6/10 | Mức giảm |
| --- | --- | --- | --- | --- |
| Phân loại sai | 0.2 | 0 | 0.333 | $$0.2 - 0.6 \times 0.333 = 0$$ |
| Gini | 0.32 | 0 | 0.444 | $$0.32 - 0.6 \times 0.444 = 0.053$$ |

Sự khác biệt đến từ hình dạng của mỗi hàm khi vẽ nó theo tỉ lệ mẫu dương trong một nút. Tỉ lệ của nút cha, ở đây là 0.8, là trung bình có trọng số của tỉ lệ ở hai nút con, 1 và 0.667: $$0.4 \times 1 + 0.6 \times 0.667 = 0.8$$.

- Tỉ lệ phân loại sai là một đường thẳng ở mỗi phía của 0.5. Nếu cả hai nút con nằm cùng một phía, lấy trung bình hai điểm của một đường thẳng cho một điểm trên chính đường đó, nên độ hỗn tạp trung bình bằng độ hỗn tạp của nút cha và mức giảm là 0.
- Gini và entropy là những đường cong uốn xuống ở mọi nơi (*lõm ngặt*). Lấy trung bình hai điểm khác nhau của một đường cong như vậy luôn cho một điểm nằm dưới đường cong; điều này gọi là bất đẳng thức Jensen. Vì vậy bất kỳ phép tách nào cho hai nút con có tỉ lệ khác nhau đều làm giảm độ hỗn tạp trung bình. Mức giảm lớn nhất khi tỉ lệ ở hai nút con bị đẩy ra xa nhau, về phía 0 và 1.

### Cây hồi quy {#regression-trees}

Khi giá trị mục tiêu là một con số, chẳng hạn giá tiền, lá dự đoán trung bình $$\bar y$$ của các giá trị mục tiêu $$y_i$$ trong nó. Độ hỗn tạp là tổng bình phương khoảng cách tới trung bình này, $$\sum_{i \in \text{node}} (y_i - \bar y)^2$$. Một nút có các giá trị 1, 2, 6, 7 có trung bình 4 và độ hỗn tạp $$9 + 4 + 4 + 9 = 26$$. Tách nó thành (1, 2) và (6, 7), với trung bình 1.5 và 6.5, chỉ còn lại $$0.5 + 0.5 = 1$$. Cây chọn phép tách để lại tổng nhỏ nhất. Vậy nó cực tiểu hóa [[Loss Functions|loss bình phương]], mỗi lần một phép tách.

Bên trong một lá, dự đoán là hằng số, nên đồ thị của một cây hồi quy trông như bậc thang. Vượt quá đầu vào huấn luyện lớn nhất, nó giữ nguyên giá trị của lá cuối cùng, ngay cả khi dữ liệu tăng đều đặn đến tận điểm đó. Một cây được huấn luyện trên các căn hộ tối đa 100 m² sẽ cho căn hộ 200 m² mức giá của những căn lớn nhất mà nó biết. Một đường thẳng từ [[Linear Regression]] thì sẽ kéo dài xu hướng. Random forest và boosted tree ở phần dưới cũng có giới hạn này, vì chúng được tạo từ những cây như vậy.

## Cây sâu thì overfit {#deep-trees-overfit}

Nếu cứ tiếp tục tách, cuối cùng mỗi lá chỉ còn một mẫu, hoặc vài mẫu có cùng nhãn. Khi đó cây không mắc lỗi nào trên dữ liệu huấn luyện. Nhưng nó cũng đã học thuộc cả nhiễu, chẳng hạn các nhãn sai hay những số đo ngẫu nhiên, và nó mắc lỗi trên dữ liệu mới. Đó là overfitting. Một cây như vậy cũng không ổn định: thay đổi vài điểm huấn luyện là câu hỏi ở gốc có thể đổi, kéo theo mọi thứ bên dưới. Theo ngôn ngữ của bài [[Overfitting and Generalization]], cây sâu có **độ chệch** thấp (tính trung bình trên nhiều tập huấn luyện, nó gần với sự thật) nhưng **phương sai** cao (nó thay đổi nhiều từ tập huấn luyện này sang tập khác).

Có ba thiết lập giới hạn kích thước của cây. Giá trị của chúng được chọn bằng cách so sánh kết quả trên dữ liệu validation, tức những mẫu không dùng để xây cây ([[Train, Validation and Test Sets]]):

- **Độ sâu tối đa**: một cây có độ sâu $$D$$ có nhiều nhất $$2^D$$ lá.
- **Kích thước lá tối thiểu**: từ chối những phép tách để lại ít hơn, chẳng hạn, 5 mẫu trong một nút con.
- **Cost-complexity pruning** (cắt tỉa theo chi phí và độ phức tạp): trước hết xây một cây lớn. Sau đó cắt bớt các nhánh (**cắt tỉa**, pruning), để một nút cùng cả nhánh của nó trở thành một lá. Trong tất cả các cây $$T$$ tạo ra được theo cách này, chọn cây cực tiểu hóa

$$
C_\alpha(T) = \sum_{m=1}^{\lvert T \rvert} n_m\, I(R_m) + \alpha \lvert T \rvert ,
$$

trong đó $$\lvert T \rvert$$ là số lá, $$n_m$$ là số mẫu huấn luyện trong lá $$m$$, và $$I(R_m)$$ là độ hỗn tạp của lá đó. Số hạng thứ nhất là độ hỗn tạp còn lại trong tất cả các lá cộng lại. Số hạng thứ hai tính một cái giá $$\alpha$$ (alpha), do ta chọn, cho mỗi lá.

Ví dụ, so sánh một cây có 10 lá và số hạng thứ nhất bằng 4 với một cây đã cắt tỉa có 3 lá và số hạng thứ nhất bằng 9. Với $$\alpha = 0.5$$, chi phí của chúng là $$4 + 5 = 9$$ và $$9 + 1.5 = 10.5$$, nên cây lớn thắng. Với $$\alpha = 1$$, chi phí là $$4 + 10 = 14$$ và $$9 + 3 = 12$$, nên cây nhỏ thắng.

Đây là ý tưởng của [[Regularization]]: cực tiểu hóa loss huấn luyện cộng với một khoản phạt theo kích thước mô hình. Khi $$\alpha$$ tăng, ngày càng nhiều nhánh bị cắt. Giá trị $$\alpha$$ tốt nhất được chọn bằng cross-validation, tức là đo lỗi trên từng phần dữ liệu lần lượt được để riêng.

Vì sao không dừng sớm luôn cho đơn giản? Vì một phép tách trông vô dụng có thể làm cho phép tách tiếp theo rất hữu ích. Giả sử một điểm là dương khi đúng một trong hai công tắc đang bật (mẫu XOR). Hỏi về công tắc thứ nhất thì cả hai nút con vẫn nửa dương nửa âm, nên độ hỗn tạp không giảm chút nào. Nhưng chỉ thêm một câu hỏi nữa, về công tắc thứ hai, là mọi lá đều thuần nhất. Một cây dừng lại ở phép tách vô dụng đầu tiên sẽ không bao giờ đến được đó.

## Bagging và random forest {#bagging-and-random-forests}

Một cây sâu đơn lẻ thì đúng về trung bình nhưng dao động nhiều. Lấy trung bình sẽ loại bớt dao động. Nếu ta có $$B$$ tập huấn luyện độc lập và xây một cây trên mỗi tập, trung bình của $$B$$ cây sẽ có cùng độ chệch nhưng chỉ còn $$1/B$$ phương sai. Ta chỉ có một tập huấn luyện, nên **bagging** (viết tắt của bootstrap aggregating) bắt chước các tập còn lại:

1. Tạo $$B$$ **mẫu bootstrap** (bootstrap sample). Mỗi mẫu bootstrap được tạo bằng cách rút ngẫu nhiên $$n$$ mẫu từ $$n$$ mẫu huấn luyện, mỗi lần rút xong lại trả về. Khi đó có mẫu xuất hiện hai lần trở lên, có mẫu không xuất hiện lần nào.
2. Xây một cây sâu, không cắt tỉa, trên mỗi mẫu bootstrap.
3. Để dự đoán, lấy trung bình của mọi cây (hồi quy) hoặc lớp được nhiều cây bỏ phiếu nhất (phân loại).

### Vì sao tương quan giữa các cây hạn chế lợi ích {#why-correlation-limits-the-gain}

Các cây trong bagging không độc lập với nhau. Chúng được xây trên dữ liệu chồng lấn nhau và có xu hướng chọn cùng những đặc trưng mạnh ở gần gốc, nên chúng thường mắc cùng những lỗi, và lấy trung bình không loại được một lỗi chung. Ta tính được phần bị mất này. Gọi $$f_b$$ là dự đoán của cây $$b$$ tại một điểm nào đó. Giả sử mỗi $$f_b$$ có phương sai $$\sigma^2$$ và mỗi cặp cây có hệ số tương quan $$\rho$$ (rho): 0 nghĩa là không liên quan, 1 nghĩa là luôn dịch chuyển cùng nhau. Khi đó hiệp phương sai của một cặp là $$\rho\sigma^2$$. Phương sai của một tổng bằng tổng mọi phương sai và mọi hiệp phương sai của các cặp, mà có $$B$$ cây và $$B(B-1)$$ cặp có thứ tự. Vậy trung bình $$\bar f = \frac{1}{B} \sum_b f_b$$ có phương sai

$$
\operatorname{Var}[\bar f] = \frac{1}{B^2} \Big( \sum_b \operatorname{Var}[f_b] + \sum_{b \ne b'} \operatorname{Cov}[f_b, f_{b'}] \Big)
$$

$$
= \frac{1}{B^2} \big( B \sigma^2 + B(B - 1) \rho \sigma^2 \big)
$$

$$
= \rho\, \sigma^2 + \frac{1 - \rho}{B}\, \sigma^2 .
$$

Số hạng thứ hai tiến về 0 khi $$B$$ tăng, nhưng số hạng thứ nhất thì không. Lấy $$\rho = 0.6$$. Với $$B = 100$$ cây, phương sai là $$0.6\,\sigma^2 + 0.004\,\sigma^2$$, và vô số cây cũng chỉ đưa nó xuống $$0.6\,\sigma^2$$. Với $$\rho = 0.3$$, giới hạn là $$0.3\,\sigma^2$$. Vậy thêm cây không gây overfitting, nhưng sau khoảng một trăm cây đầu tiên thì ít thay đổi. Muốn phương sai thấp hơn, $$\rho$$ phải thấp hơn: các cây phải khác nhau nhiều hơn.

**Random forest** (rừng ngẫu nhiên) làm chúng khác nhau bằng cách thêm yếu tố ngẫu nhiên vào mọi phép tách. Tại mỗi nút, chỉ $$m$$ trong số $$d$$ đặc trưng, được rút ngẫu nhiên, được phép dùng cho câu hỏi. Các lựa chọn thông dụng là $$m \approx \sqrt d$$ cho phân loại và $$m \approx d/3$$ cho hồi quy; với $$d = 100$$ đặc trưng, đó là 10 và 33. Không có quy tắc này, đặc trưng mạnh nhất sẽ nằm ở gốc của hầu hết các cây. Giờ nó thường không có sẵn, và các đặc trưng khác có lượt của mình. Từng cây tệ đi một chút, nhưng các cây có ít lỗi chung hơn, và trung bình thường tốt hơn. Hãy kiểm tra giá trị mặc định trong thư viện bạn dùng: `RandomForestRegressor` của scikit-learn cho phép cả $$d$$ đặc trưng ở mọi phép tách, tức là bagging thuần túy, trừ khi bạn đặt `max_features`.

Hình 2 đặt một cây nông, một cây phát triển hết cỡ và một rừng cạnh nhau trên dữ liệu thật: phân biệt ba loài chim cánh cụt dựa trên hai số đo của mỏ.

<figure class="nb-fig">
<img src="/assets/img/notebook/decision-trees-penguins.png" alt="Bốn ô hình về 342 con chim cánh cụt Palmer, vẽ theo chiều dài mỏ (trục x) và độ dày mỏ (trục y), tô màu theo loài: Adelie (cam), Chinstrap (hồng), Gentoo (xanh lá). a: một cây độ sâu 2 cắt mặt phẳng thành bốn hình chữ nhật song song với trục, ba vùng loài, với accuracy huấn luyện 0.94. b: một cây phát triển hết cỡ với 21 lá tạo ra những dải dọc mỏng và các vết khía nhỏ quanh từng điểm riêng lẻ, accuracy huấn luyện 1.00. c: một random forest gồm 300 cây có đường biên dạng bậc thang bám sát ranh giới giữa các lớp hơn, accuracy huấn luyện 1.00. d: accuracy theo độ sâu tối đa của cây từ 1 đến 12; accuracy huấn luyện (xanh dương) tăng lên 1.00, accuracy trên dữ liệu giữ lại (đỏ) chững lại quanh 0.95 từ độ sâu 4 trở đi, và một đường nét đứt đánh dấu accuracy trên dữ liệu giữ lại của rừng là 0.96, cao hơn mọi cây đơn lẻ." loading="lazy">
<figcaption>Hình 2. Các cây và một rừng phân loại 342 con chim cánh cụt theo chiều dài và độ dày mỏ. (a) Một cây độ sâu 2: bốn hình chữ nhật, đã đúng 94%. (b) Một cây phát triển hết cỡ: đúng 100% trên dữ liệu huấn luyện, với những dải mỏng chỉ tồn tại để bắt một hai điểm. (c) Một random forest gồm 300 cây: đường biên của nó là trung bình của nhiều hình bậc thang. (d) Accuracy là tỉ lệ chim được phân loại đúng. Khi độ sâu tăng, nó tiếp tục tăng trên dữ liệu huấn luyện, nhưng trên những con chim không dùng để huấn luyện thì nó chững ở khoảng 0.95; ở đó rừng đạt 0.958. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Gorman, Williams và Fraser (2014), chim cánh cụt quần đảo Palmer, CC0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

### Lỗi out-of-bag {#out-of-bag-error}

Bagging còn cho ta một phép kiểm tra miễn phí. Trong một lần rút ngẫu nhiên, một mẫu cụ thể bị bỏ sót với xác suất $$1 - 1/n$$. Một mẫu bootstrap gồm $$n$$ lần rút độc lập, nên nó bỏ sót mẫu đó ở mọi lần với xác suất $$(1 - 1/n)^n$$. Khi $$n$$ lớn, số này gần bằng $$e^{-1} \approx 0.368$$. Vậy mỗi mẫu vắng mặt trong dữ liệu của hơn một phần ba số cây. Những cây này chưa từng thấy nó, nên lá phiếu của chúng về nó là một phép kiểm tra công bằng. Đó gọi là dự đoán **out-of-bag** của mẫu. Tỉ lệ lỗi của các dự đoán này trên mọi mẫu ước lượng lỗi trên dữ liệu mới, mà không cần để riêng một tập validation.

## Boosting {#boosting}

Bagging xây các cây lớn riêng rẽ rồi lấy trung bình, làm giảm phương sai. **Boosting** xây các cây nhỏ *nối tiếp nhau*. Một cây nhỏ đứng riêng thì quá đơn giản (độ chệch cao), nhưng mỗi cây mới sửa những lỗi mà tổng của các cây trước vẫn còn mắc, nên độ chệch giảm dần từng bước.

Bắt đầu với cùng một dự đoán cho mọi đầu vào, là trung bình các giá trị mục tiêu: $$F_0(x) = \bar y$$. Ở đây $$F_m$$ là toàn bộ mô hình sau $$m$$ vòng. Ở vòng $$m$$, tính cho mỗi mẫu huấn luyện phần còn thiếu, tức **phần dư** (residual) $$r_i = y_i - F_{m-1}(x_i)$$. Huấn luyện một cây hồi quy nhỏ $$h_m$$, có độ sâu từ 1 đến 6, để dự đoán các phần dư này. Rồi cộng một bản thu nhỏ của nó vào mô hình:

$$
F_m(x) = F_{m-1}(x) + \nu\, h_m(x).
$$

Hệ số $$\nu$$ (nu), chẳng hạn 0.1, gọi là **learning rate**. Với $$\nu$$ nhỏ, mỗi cây chỉ sửa một phần lỗi, nên không cây nào có ảnh hưởng quá lớn. Cách này thường cho lỗi trên dữ liệu mới thấp hơn so với cộng nguyên cả cây, nhưng cần nhiều vòng hơn. Khi có quá nhiều vòng, mô hình bắt đầu khớp cả nhiễu. Vì vậy hãy đo lỗi trên dữ liệu validation sau mỗi vòng, và dừng khi nó không giảm nữa (**early stopping**, dừng sớm).

### Tính tay: một bước boosting {#a-boosting-step-by-hand}

Lấy bốn điểm huấn luyện có đầu vào $$x = 1, 2, 3, 4$$ và giá trị mục tiêu $$y = (1, 2, 6, 7)$$. Bắt đầu với trung bình các giá trị mục tiêu cho cả bốn điểm, $$F_0 = (1 + 2 + 6 + 7)/4 = 4$$.

1. Các phần dư, tức mục tiêu trừ 4, là $$r = (-3, -2, 2, 3)$$. Bình phương của chúng cho sai số bình phương trung bình (MSE) là $$(9 + 4 + 4 + 9)/4 = 6.5$$.
2. Khớp một **stump**, tức cây chỉ có một câu hỏi, với các phần dư. Phép tách tốt nhất nằm giữa $$x = 2$$ và $$x = 3$$, vì nó tách các phần dư âm khỏi các phần dư dương. Hai lá dự đoán các trung bình $$(-3 - 2)/2 = -2.5$$ và $$(2 + 3)/2 = 2.5$$.
3. Cộng một nửa stump đó ($$\nu = 0.5$$). Dự đoán cho bốn điểm trở thành $$F_1 = 4 + 0.5 \times (-2.5, -2.5, 2.5, 2.5) = (2.75, 2.75, 5.25, 5.25)$$.
4. Các phần dư mới là $$(1 - 2.75,\ 2 - 2.75,\ 6 - 5.25,\ 7 - 5.25) = (-1.75, -0.75, 0.75, 1.75)$$, và MSE đã giảm từ 6.5 xuống 1.81. Stump tiếp theo được khớp với các phần dư mới này.

### Gradient descent trong không gian hàm {#gradient-descent-in-function-space}

Vì sao lại khớp phần dư? Vì phần dư cho biết phải dịch mỗi giá trị dự đoán về phía nào để giảm loss. Lấy điểm đầu tiên ở trên: giá trị mục tiêu là 1 và dự đoán là 4. Với loss bình phương $$L = \frac12 (y_i - F(x_i))^2$$, đạo hàm của loss theo giá trị dự đoán là $$4 - 1 = 3$$, nên tăng dự đoán thì loss tăng. Số đối của đạo hàm đó là $$-3$$: hãy dịch dự đoán xuống. Đây đúng bằng phần dư $$1 - 4$$. Tổng quát:

$$
-\frac{\partial L}{\partial F(x_i)} = y_i - F(x_i) = r_i .
$$

[[Gradient Descent]], được trình bày ở một chương sau, giảm loss bằng cách đi từng bước nhỏ theo gradient âm. Boosting cũng làm như vậy, với $$n$$ giá trị dự đoán đóng vai trò các tham số. Mỗi vòng có ba phần:

1. Tính gradient âm tại mọi điểm huấn luyện. Nó cho biết mỗi giá trị dự đoán nên dịch thế nào.
2. Khớp một cây $$h_m$$ với các con số này. Cần đến cây vì bước đi phải là một hàm xác định ở mọi nơi, chứ không chỉ tại các điểm huấn luyện: $$h_m$$ là xấp xỉ tốt nhất có dạng cây của gradient âm.
3. Cộng thêm $$\nu$$ lần cây đó, tức một bước cỡ $$\nu$$ theo hướng ấy.

**Gradient boosting** áp dụng các bước này cho mọi loss có đạo hàm. Để dự đoán có hay không, mô hình cho ra một điểm số, sigmoid biến nó thành xác suất $$\hat p_i$$, và loss là loss logistic (cross-entropy). Khi đó các con số cần khớp trở thành $$y_i - \hat p_i$$, nhãn trừ xác suất dự đoán, cũng chính là sai số điều khiển [[Logistic Regression]]. AdaBoost, thuật toán boosting đầu tiên thành công rộng rãi, hóa ra cũng là quy trình này với một loss khác, loss mũ (exponential loss) $$e^{-y F(x)}$$ với nhãn ±1.

Các thư viện được dùng rộng rãi là XGBoost, LightGBM và CatBoost. Chúng cải tiến quy trình cơ bản theo vài cách:

- Chúng dùng cả đạo hàm bậc hai của loss để chọn giá trị tốt hơn cho các lá (như trong phương pháp Newton).
- Chúng thêm một khoản phạt cho các giá trị lá lớn, để một lá có ít mẫu không thể làm dự đoán thay đổi nhiều.
- Chúng xây mỗi cây trên một phần ngẫu nhiên của các hàng và các đặc trưng, như trong random forest.
- Chúng gom các giá trị của một đặc trưng vào vài trăm khoảng (bin) và chỉ thử ranh giới giữa các khoảng làm ngưỡng, nhờ vậy tiết kiệm thời gian.

Trong nhiều bảng dữ liệu, mỗi cột có ý nghĩa và đơn vị riêng, chẳng hạn tuổi, mã bưu chính và lần mua gần nhất. Trên dữ liệu như vậy, gradient-boosted tree thuộc nhóm phương pháp chính xác nhất, thường ngang hoặc hơn [[Neural Networks]]. Mạng nơ-ron thắng trên ảnh, âm thanh và văn bản. Ở đó mọi đầu vào cùng một loại (điểm ảnh, mẫu âm thanh, từ), và các đặc trưng hữu ích phải được học từ sự kết hợp của rất nhiều đầu vào.

Một loại mô hình mới hơn giờ đang cạnh tranh với boosted tree trên dữ liệu bảng. Các **mô hình nền tảng cho dữ liệu dạng bảng** (tabular foundation model) như [TabPFN](https://arxiv.org/abs/2207.01848) là những mạng nơ-ron (transformer) được huấn luyện trước trên rất nhiều bảng được sinh ra nhân tạo. Với một bảng mới, chúng nhận tất cả các hàng huấn luyện làm đầu vào, cùng với các hàng cần dự đoán, rồi cho ra thẳng các dự đoán. Không cần huấn luyện trên bảng mới ([[In-Context Learning]]). [BeyondArena](https://arxiv.org/abs/2606.30410), một benchmark năm 2026, so sánh các phương pháp trên 142 tập dữ liệu. Các mô hình thuộc loại này có trọng số được công bố miễn phí dẫn đầu trên các bảng nhỏ và vẫn cạnh tranh được tới khoảng 100,000 hàng huấn luyện. Boosted tree và mạng nơ-ron đã được tinh chỉnh vẫn thắng trên các bảng lớn hơn, và trên dữ liệu theo nhóm, nơi các hàng của tập test đến từ những nhóm (khách hàng, máy móc, địa điểm) chưa từng xuất hiện trong lúc huấn luyện. Thứ hạng này thay đổi nhanh: tháng 12 năm 2026, một mô hình mới hơn có trọng số mở (chỉ cho mục đích phi thương mại), [Causilo 1.5](https://arxiv.org/abs/2612.08668), báo cáo rằng nó dẫn đầu cả trên dữ liệu theo nhóm, nhưng vẫn chưa dẫn đầu trên các bảng có hơn 100,000 hàng huấn luyện.

## Đọc hiểu một rừng {#reading-a-forest}

Không ai đọc nổi một rừng 500 cây. Có hai con số thông dụng tóm tắt những đặc trưng nào quan trọng với nó:

- **Độ quan trọng dựa trên độ hỗn tạp** (impurity-based importance): với mỗi đặc trưng, cộng mức giảm độ hỗn tạp của mọi phép tách có dùng đặc trưng đó. Cách này không tốn thêm gì, vì các mức giảm này đã được tính trong lúc huấn luyện. Nhưng nó thiên vị các đặc trưng có nhiều giá trị khác nhau. Chúng cho nhiều ngưỡng để thử, và do ngẫu nhiên thường có một ngưỡng trông tốt trên dữ liệu huấn luyện.
- **Permutation importance** (độ quan trọng hoán vị) làm việc trên dữ liệu validation. Xáo trộn các giá trị của một đặc trưng giữa các hàng, để chúng không còn thuộc đúng mẫu của mình, rồi đo accuracy giảm bao nhiêu. Cách này mất nhiều thời gian hơn, nhưng nó đo tác động trên dữ liệu không dùng để huấn luyện. Nó cũng có điểm yếu: nếu hai đặc trưng mang gần như cùng một thông tin, xáo trộn một cái ít làm thay đổi kết quả vì mô hình vẫn còn cái kia, và cả hai đều trông như không quan trọng.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một nút chứa 5 mẫu dương và 5 mẫu âm. Một phép tách đưa (4+, 1−) sang trái và (1+, 4−) sang phải. Hãy tính mức giảm độ hỗn tạp Gini.</summary>

Nút cha có tỉ lệ $$(0.5, 0.5)$$, nên $$G = 1 - 0.25 - 0.25 = 0.5$$. Mỗi nút con chứa 5 mẫu, 4 mẫu của lớp này và 1 mẫu của lớp kia, nên tỉ lệ là $$(0.8, 0.2)$$ và $$G = 1 - 0.64 - 0.04 = 0.32$$. Hai nút con có cùng kích thước và cùng độ hỗn tạp, nên trung bình của chúng là 0.32, và mức giảm là $$\Delta_G = 0.5 - 0.32 = 0.18$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Dự đoán của mỗi cây có phương sai $$\sigma^2$$ và hai cây bất kỳ có hệ số tương quan $$\rho = 0.5$$. Phương sai của trung bình 10 cây là bao nhiêu, và của vô số cây? Random forest xử lý chuyện này thế nào?</summary>

Phương sai của trung bình $$B$$ cây là $$\rho\sigma^2 + (1 - \rho)\sigma^2/B$$. Với $$B = 10$$, nó bằng $$0.5\sigma^2 + 0.5\sigma^2/10 = 0.55\,\sigma^2$$. Với vô số cây, số hạng thứ hai biến mất và còn lại $$0.5\,\sigma^2$$. Thêm cây không làm giảm được số hạng thứ nhất, nên random forest giảm $$\rho$$ bằng cách cho mỗi phép tách chỉ xét một tập con ngẫu nhiên của các đặc trưng (xem [Vì sao tương quan giữa các cây hạn chế lợi ích](#why-correlation-limits-the-gain)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trước khi huấn luyện một cây quyết định, có nên chuẩn hóa các đặc trưng hay lấy log một đặc trưng bị lệch không?</summary>

Không có gì khác biệt. Một phép tách chỉ hỏi $$x_j$$ có nhỏ hơn một ngưỡng hay không, và việc chuẩn hóa hay lấy log giữ nguyên thứ tự các giá trị. Vì vậy cây tạo được đúng các nhóm mẫu huấn luyện như trước, và nó chọn cùng những phép tách. Việc co giãn thang đo thì quan trọng với các mô hình tính khoảng cách, như [[k-Nearest Neighbors]], hoặc được huấn luyện bằng các bước gradient.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Thêm cây có làm một random forest bị overfit không? Còn thêm vòng cho gradient boosting thì sao?</summary>

Thêm cây vào rừng không làm nó overfit. Các cây được xây độc lập với nhau, nên có thêm cây chỉ làm trung bình ổn định hơn, và sau một lúc nó không thay đổi nữa. Boosting thì khác. Mỗi cây mới được huấn luyện trên phần lỗi còn lại, và sau đủ nhiều vòng, phần còn lại chủ yếu là nhiễu, rồi các cây tiếp theo học cả nhiễu đó. Vì vậy hãy đo lỗi trên dữ liệu validation sau mỗi vòng và dừng khi nó không giảm nữa.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong gradient boosting cho phân loại nhị phân với loss logistic, mỗi cây mới khớp với giá trị mục tiêu nào?</summary>

Với mỗi mẫu huấn luyện, đó là nhãn trừ xác suất dự đoán, $$y_i - \hat p_i$$. Nếu nhãn là 1 và mô hình nói 0.3, cây mới được yêu cầu cho ra 0.7 ở đó. Đây là số đối của đạo hàm của loss logistic theo điểm số của mô hình, cho biết điểm số nên dịch thế nào để loss giảm. Với loss bình phương, cùng quy tắc đó cho ra các phần dư thông thường (xem [Gradient descent trong không gian hàm](#gradient-descent-in-function-space)).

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

(d) Accuracy theo độ sâu tối đa, ước lượng bằng 5-fold cross-validation (chia dữ liệu thành 5 phần rồi dự đoán mỗi phần bằng một mô hình huấn luyện trên bốn phần còn lại), lặp lại 10 lần với các cách chia ngẫu nhiên khác nhau. Accuracy huấn luyện tiếp tục tăng lên 1.00 trong khi accuracy trên dữ liệu giữ lại chững ở khoảng 0.95 (0.947 ở độ sâu 6, 0.946 khi phát triển hết cỡ); rừng đạt 0.958, tốt hơn mọi cây đơn lẻ.

</div>
