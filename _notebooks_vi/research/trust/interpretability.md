---
title: Interpretability
subtitle: "Khả năng diễn giải mô hình"
updated: 2027-01-02
subcategory: trust
order: 1
tags: [data-reliability, interpretability]
aliases: [Saliency Maps, Explainability, Probing]
---

> **Vì sao quan trọng?** Điểm số trên tập test cho biết mô hình đúng thường xuyên đến mức nào, nhưng không cho biết vì sao nó đúng. Các phương pháp diễn giải (interpretability) cố gắng trả lời câu hỏi "vì sao": những pixel nào quyết định dự đoán này, một lớp ẩn mã hóa điều gì, cơ chế bên trong nào tính ra câu trả lời. Trong thực tế, công dụng quý nhất của chúng là phát hiện một mô hình đúng vì lý do sai, chẳng hạn một bộ phân loại động vật nhận ra chó sói nhờ lớp tuyết phía sau, hay một bộ phân loại ảnh X-quang đọc ký hiệu chữ của bệnh viện ở góc ảnh. Chúng cũng rất dễ bị đọc quá đà: nhiều heatmap (ảnh tô màu theo mức quan trọng của từng phần) trông rất đẹp lại không vượt qua được những phép kiểm tra đơn giản, nên biết mỗi phương pháp cho thấy được gì và không cho thấy được gì cũng là một phần của kỹ năng.

**Cần biết trước:** [[Partial Derivatives and Gradients]] · [[Chain Rule]] · [[Convolutional Neural Networks]] · [[Attention]] · [[Multiple Instance Learning]] · [[Data Quality]] · [[Distribution Shift]]<br>**Đọc tiếp:** [[Practice]] · [[Mechanistic Interpretability]] · [[AI Safety and Alignment]]
{: .nb-path}

## Ba câu hỏi {#three-questions}

"Giải thích một mô hình" thực ra gồm ba câu hỏi khác nhau, mỗi câu cần công cụ riêng:

1. **Attribution (quy đóng góp).** Với đầu vào này, những phần nào của nó quan trọng cho đầu ra này? Câu hỏi này được trả lời bằng saliency map, integrated gradients, class activation map, và trong [[Multiple Instance Learning]] là heatmap attention trên các instance (các phần của một đầu vào, chẳng hạn các mảnh của một bức ảnh lớn).
2. **Biểu diễn (representation).** Một lớp mã hóa thông tin gì, và nó có mã hóa một khái niệm mà ta quan tâm hay không? Câu hỏi này được trả lời bằng probe (những bộ phân loại nhỏ huấn luyện trên đầu ra của lớp) và vector khái niệm (những hướng trong đầu ra đó, mỗi hướng đại diện cho một khái niệm).
3. **Cơ chế (mechanism).** Bên trong, mạng thực hiện thuật toán gì? Câu hỏi này thuộc về mechanistic interpretability (diễn giải cơ chế): tìm từng ý nghĩa riêng lẻ mà mạng dùng đến (đặc trưng), tìm các nhóm bộ phận cùng làm một việc (mạch, circuit), rồi kiểm chứng cả hai bằng cách thay đổi chúng và quan sát đầu ra (can thiệp nhân quả).

Càng xuống dưới danh sách, câu hỏi càng khó và câu trả lời càng đầy đủ. Có một thái độ hữu ích cho cả ba: mỗi lời diễn giải là một giả thuyết về mô hình, và cần được kiểm chứng như một giả thuyết.

## Dùng gradient làm attribution {#gradients-as-attributions}

### Trường hợp tuyến tính {#the-linear-case}

Hãy bắt đầu từ một mô hình có thể đọc trực tiếp. Điểm số tuyến tính nhân mỗi đặc trưng đầu vào $$x_i$$ với một trọng số $$w_i$$, cộng các kết quả lại, rồi cộng thêm một hằng số $$b$$. Lấy $$f(x) = 2x_1 - 3x_2 + 1$$ tại đầu vào $$x = (4, 1)$$. Đặc trưng 1 đóng góp $$2 \cdot 4 = 8$$, đặc trưng 2 đóng góp $$-3 \cdot 1 = -3$$, và điểm số là $$8 - 3 + 1 = 6$$.

Tổng quát, $$f(x) = w^\top x + b$$, đóng góp của đặc trưng $$i$$ là $$w_i x_i$$, và tổng các đóng góp bằng đúng $$f(x) - b$$, ở đây $$8 - 3 = 5 = 6 - 1$$. Từ đạo hàm của điểm số ta có hai cách attribution. **Gradient** $$\partial f / \partial x_i = w_i$$ cho biết đầu ra nhạy đến mức nào với đặc trưng $$i$$: ở đây là 2 và −3, tức điểm số tăng 2 khi $$x_1$$ tăng 1. **Gradient nhân đầu vào** (gradient times input) $$x_i\, \partial f / \partial x_i = w_i x_i$$ cho ra chính các đóng góp 8 và −3. Chúng cho biết đặc trưng $$i$$ làm điểm số thay đổi bao nhiêu so với một đầu vào mà đặc trưng đó bằng 0.

### Saliency map cho mạng sâu {#saliency-maps-for-deep-networks}

Một bộ phân loại ảnh dùng mạng sâu cho một điểm số $$f_c(x)$$ với mỗi lớp $$c$$, chẳng hạn "chó". Người ta thường lấy logit, tức điểm thô trước khi [[Softmax]] đổi các điểm thành xác suất. **Saliency map** là gradient $$\nabla_x f_c(x)$$, tức danh sách đạo hàm của điểm số này theo từng pixel. Một lượt [[Backpropagation|backpropagation]] là tính được nó, rồi người ta hiển thị giá trị tuyệt đối tại từng pixel. Ở gần $$x$$, mạng gần như là một điểm số tuyến tính có các đạo hàm này làm trọng số (một [[Taylor Series|khai triển Taylor]] bậc nhất). Vì vậy bản đồ cho thấy những pixel nào, khi thay đổi một chút, sẽ làm điểm số thay đổi nhiều nhất.

Cái nhìn cục bộ đó cũng chính là điểm yếu của nó. Gradient đo độ nhạy tại một điểm, chứ không đo đóng góp. Lấy điểm số $$f(x_1, x_2) = \min(1, x_1 + x_2)$$, tức số nhỏ hơn trong hai số 1 và $$x_1 + x_2$$. Nó tăng theo tổng rồi **bão hòa**, nghĩa là đứng yên ở 1 dù tổng có tăng thêm bao nhiêu. Tại đầu vào $$x = (1, 1)$$, tổng là 2 nên điểm số là 1. Cả hai đặc trưng đều góp phần tạo ra nó: tại $$x = (0, 0)$$ điểm số sẽ là 0. Nhưng nếu tăng $$x_1$$ từ 1 lên 1.1 thì tổng là 2.1, còn điểm số vẫn là 1. Ở đây hàm số phẳng, nên gradient bằng $$(0, 0)$$ và saliency map bảo rằng chẳng có gì quan trọng. Mạng sâu có nhiều đơn vị nằm trong vùng phẳng như vậy, chẳng hạn một [[Softmax|softmax]] có xác suất đã gần bằng 1, hay một ReLU nhận đầu vào âm nên cho ra 0. Vì thế gradient thô có thể bỏ sót những đặc trưng quan trọng. Nó cũng nhiễu: bản đồ trông như những chấm rải rác.

## Integrated gradients {#integrated-gradients}

### Định nghĩa {#definition}

Trong ví dụ trên, gradient tại $$x = (1, 1)$$ bằng 0 vì ở đó điểm số đã ngừng tăng. Nhưng trên đường đi từ $$(0, 0)$$ đến $$(1, 1)$$, điểm số có tăng. Vì vậy **integrated gradients** (Sundararajan và cộng sự, 2017) gom gradient trên cả quãng đường, theo ba bước:

1. Chọn một **baseline** $$x'$$, tức một đầu vào mang nghĩa "không có tín hiệu", ví dụ một ảnh đen. Trong ví dụ của ta, $$x' = (0, 0)$$.
2. Đi theo đường thẳng từ baseline đến đầu vào, và đo gradient tại mọi điểm trên đường.
3. Lấy trung bình các gradient đó, rồi nhân với quãng mà mỗi đặc trưng đã đi, $$x_i - x'_i$$.

Với đặc trưng 1 trong ví dụ, hãy theo dõi tổng $$x_1 + x_2$$ dọc đường đi. Nó bắt đầu từ 0, đạt 1 ở điểm chính giữa $$(0.5, 0.5)$$, và kết thúc ở 2. Vậy điểm số tăng ở nửa đầu, nơi gradient bằng 1, và đứng yên ở nửa sau, nơi gradient bằng 0. Trung bình là 0.5. Đặc trưng này đã đi một quãng $$1 - 0 = 1$$, nên attribution của nó là $$0.5 \times 1 = 0.5$$. Nếu chỉ lấy gradient tại điểm cuối thì ta được 0.

Để viết thành công thức, cho $$\alpha$$ chạy từ 0 (baseline) đến 1 (đầu vào). Điểm ứng với $$\alpha$$ là $$\gamma(\alpha) = x' + \alpha (x - x')$$, nên $$\gamma(0.5)$$ là điểm chính giữa. Trung bình trên cả quãng đường là một tích phân theo $$\alpha$$. (Tích phân là tổng trên những mẩu rất nhỏ của quãng đường; vì $$\alpha$$ chạy trên một đoạn dài 1 nên nó cũng chính là trung bình.)

$$
\mathrm{IG}_i(x) = (x_i - x'_i) \int_0^1 \frac{\partial f}{\partial x_i}\big(\gamma(\alpha)\big)\, d\alpha .
$$

Thừa số $$\partial f / \partial x_i (\gamma(\alpha))$$ là gradient theo đặc trưng $$i$$, đo tại điểm $$\gamma(\alpha)$$. Cả công thức là gradient nhân đầu vào với hai thay đổi: gradient được lấy trung bình dọc đường đi, và đầu vào được tính từ baseline.

### Tính đầy đủ {#completeness}

Tổng các attribution bằng đúng mức thay đổi của đầu ra:

$$
\sum_i \mathrm{IG}_i(x) = f(x) - f(x') .
$$

Trong ví dụ, hai attribution đều bằng 0.5, và $$0.5 + 0.5 = 1 = f(1, 1) - f(0, 0)$$. Tính chất này gọi là **tính đầy đủ (completeness)**: các attribution giải thích trọn vẹn chênh lệch giữa đầu vào và baseline. Với mô hình tuyến tính, gradient bằng $$w_i$$ tại mọi điểm trên đường, nên trung bình của nó cũng là $$w_i$$, và attribution là $$w_i (x_i - x'_i)$$, đúng bằng đóng góp thật.

<details class="nb-more" markdown="1">
<summary markdown="span">Chứng minh</summary>

Chỉ cần định lý cơ bản của giải tích cộng với [[Chain Rule|quy tắc chuỗi]]. Đặt $$g(\alpha) = f(\gamma(\alpha))$$. Khi đó

$$
f(x) - f(x') = g(1) - g(0) = \int_0^1 g'(\alpha)\, d\alpha ,
$$

vì tích phân của đạo hàm $$g'$$ chính là tổng mức thay đổi của $$g$$. Khi $$\alpha$$ thay đổi, mọi tọa độ $$\gamma_i$$ của điểm đều di chuyển, với tốc độ $$d\gamma_i / d\alpha = x_i - x'_i$$. Quy tắc chuỗi cộng tác động của chúng lên $$f$$:

$$
g'(\alpha) = \sum_i \frac{\partial f}{\partial x_i}\big(\gamma(\alpha)\big)\, (x_i - x'_i) .
$$

Thay biểu thức này vào tích phân. Tích phân của một tổng bằng tổng các tích phân, và hằng số $$x_i - x'_i$$ đưa được ra trước mỗi tích phân. Khi đó mỗi số hạng chính là công thức của $$\mathrm{IG}_i$$, nên kết quả là $$\sum_i \mathrm{IG}_i$$.

</details>

### Tính tay ví dụ bão hòa {#the-saturating-example-by-hand}

Quay lại $$f = \min(1, x_1 + x_2)$$ với $$x = (1, 1)$$ và baseline $$x' = (0, 0)$$. Dọc đường đi, $$\gamma(\alpha) = (\alpha, \alpha)$$ và $$x_1 + x_2 = 2\alpha$$. Hàm số còn tăng khi $$2\alpha < 1$$, nên $$\partial f / \partial x_1 = 1$$ với $$\alpha < 0.5$$ và bằng $$0$$ sau đó. Do đó

$$
\mathrm{IG}_1 = (1 - 0) \int_0^{0.5} 1\, d\alpha = 0.5 ,
$$

và theo tính đối xứng, $$\mathrm{IG}_2 = 0.5$$. Tổng của chúng bằng $$1 = f(x) - f(x')$$, đúng như tính đầy đủ yêu cầu, trong khi gradient thông thường tại $$x$$ cho ra $$(0, 0)$$.

<figure class="nb-fig">
<svg viewBox="0 0 560 250" width="560" role="img" aria-label="Integrated gradients cho f(x) = min(1, x1 + x2) dọc đường thẳng từ baseline 0 đến đầu vào (1, 1)">
<line class="ax" x1="40" y1="200" x2="240" y2="200"/>
<line class="ax" x1="40" y1="200" x2="40" y2="40"/>
<text class="ts tc" x="40.0" y="216">0</text>
<text class="ts" x="34" y="204.0" text-anchor="end">0</text>
<text class="ts tc" x="140.0" y="216">0.5</text>
<text class="ts" x="34" y="137.3" text-anchor="end">0.5</text>
<text class="ts tc" x="240.0" y="216">1</text>
<text class="ts" x="34" y="70.7" text-anchor="end">1</text>
<text class="t tc" x="140.0" y="234">vị trí α trên đường</text>
<text class="tb" x="20" y="22">f dọc đường đi: min(1, 2α)</text>
<path class="c1 thick" d="M40.0,200.0 L140.0,66.7 L240.0,66.7"/>
<circle class="f2" cx="240.0" cy="66.7" r="5"/>
<text class="ts" x="150.0" y="84.7">đầu vào: dốc 0</text>
<text class="ts" x="76.0" y="180.0">tăng = f(x) − f(0) = 1</text>
<line class="ax" x1="330" y1="200" x2="530" y2="200"/>
<line class="ax" x1="330" y1="200" x2="330" y2="40"/>
<text class="ts tc" x="330.0" y="216">0</text>
<text class="ts" x="324" y="204.0" text-anchor="end">0</text>
<text class="ts tc" x="430.0" y="216">0.5</text>
<text class="ts" x="324" y="137.3" text-anchor="end">0.5</text>
<text class="ts tc" x="530.0" y="216">1</text>
<text class="ts" x="324" y="70.7" text-anchor="end">1</text>
<text class="t tc" x="430.0" y="234">vị trí α trên đường</text>
<text class="tb" x="310" y="22">∂f/∂x₁ dọc đường đi</text>
<rect class="f3" fill-opacity="0.35" x="330.0" y="66.7" width="100.0" height="133.3"/>
<path class="c3 thick" d="M330.0,66.7 L430.0,66.7 L430.0,200.0 L530.0,200.0"/>
<text class="ts" x="346.0" y="133.3">d.tích 0.5 = IG₁</text>
<circle class="f2" cx="530.0" cy="200.0" r="5"/>
<text class="ts" x="526.0" y="188.0" text-anchor="end">tại đầu vào: 0</text>
</svg>
<figcaption>Hình 1. Trái: dọc đường thẳng từ baseline đến đầu vào, điểm số tăng thêm 1 rồi bão hòa, nên gradient ngay tại đầu vào bằng 0. Phải: integrated gradients cộng dồn đạo hàm riêng dọc cả đường đi; phần diện tích tô màu 0.5 là attribution cho x₁, và hai attribution cộng lại bằng đúng tổng mức tăng.</figcaption>
</figure>

### Baseline và số bước {#baselines-and-steps}

Máy tính không thể đi qua mọi điểm trên đường. Nó tính gradient tại $$m$$ điểm cách đều nhau rồi lấy trung bình (một tổng Riemann), với $$m$$ vào khoảng 20 đến 300. Để biết $$m$$ đã đủ lớn chưa, hãy so $$\sum_i \mathrm{IG}_i$$ với $$f(x) - f(x')$$. Theo tính đầy đủ, hai số này phải bằng nhau, nên nếu chúng lệch nhau thì $$m$$ còn quá nhỏ.

Baseline làm thay đổi kết quả, nên hãy chọn nó một cách có chủ đích. Với baseline là ảnh đen, một pixel đen có $$x_i - x'_i = 0$$, nên attribution của nó bằng 0 dù gradient là bao nhiêu. Vì thế những cấu trúc tối như bộ lông đen hay con ngươi nhận attribution nhỏ ngay cả khi mô hình dựa vào chúng. Các lựa chọn khác là một bản làm mờ của đầu vào, những ảnh có giá trị pixel ngẫu nhiên (tính bản đồ cho vài ảnh như vậy rồi lấy trung bình), hoặc một nền trơn đặc trưng cho lĩnh vực (trang giấy trắng cho tài liệu, bầu trời trống cho ảnh chụp từ trên không). Baseline khác nhau trả lời những câu hỏi khác nhau ("so với cái gì?"), nên luôn ghi rõ bản đồ được tính với baseline nào.

### Làm mượt và class activation map {#smoothing-and-class-activation-maps}

Hai phương pháp phổ biến khác kém chặt chẽ hơn về lý thuyết nhưng cho bản đồ ổn định hơn.

**SmoothGrad** thêm một chút nhiễu ngẫu nhiên vào ảnh, tính bản đồ gradient, lặp lại nhiều lần rồi lấy trung bình các bản đồ. Mỗi bản sao là $$x + \epsilon$$, trong đó $$\epsilon \sim \mathcal{N}(0, \sigma^2 I)$$ nghĩa là mỗi pixel nhận một số ngẫu nhiên riêng, rút từ một [[Gaussian Distribution|phân phối Gauss]] có trung bình 0 và độ lệch chuẩn $$\sigma$$. Những chấm rải rác trong bản đồ gradient thô rơi vào chỗ khác nhau ở mỗi lần, nên phép lấy trung bình xóa bớt nhiều chấm.

**Class activation map** làm việc ở lớp tích chập cuối cùng của một [[Convolutional Neural Networks|CNN]] thay vì ở các pixel. Lớp này có nhiều kênh. Kênh $$k$$ là một lưới số nhỏ $$A^k$$, gọi là **feature map**, và số ở vị trí $$(i, j)$$ cho biết kênh hoạt động mạnh đến đâu ở phần ảnh đó. Có kênh ủng hộ một lớp, có kênh chống lại lớp đó. Vì vậy ta cho mỗi kênh một trọng số ứng với lớp đang xét, rồi cộng các lưới đã nhân trọng số. Tổng này cho thấy bằng chứng nằm ở đâu.

Dưới đây là ví dụ với hai kênh và hai chỗ trong ảnh (số liệu giả định):

| Chỗ | Kênh 1, trọng số 2 | Kênh 2, trọng số −1 | Tổng có trọng số |
| --- | --- | --- | --- |
| cái đầu | 3 | 1 | $$2 \cdot 3 - 1 \cdot 1 = 5$$ |
| bãi cỏ | 0 | 4 | $$2 \cdot 0 - 1 \cdot 4 = -4$$ |

Cái đầu ủng hộ lớp này, còn bãi cỏ thì chống lại. Việc còn lại là tìm các trọng số, và có hai phương pháp làm việc này theo hai cách khác nhau.

**Class activation map** (CAM) đơn giản ra đời trước. Nó không cần gradient, nhưng chỉ dùng được cho những mạng lấy trung bình các feature map cuối rồi áp một lớp tuyến tính, như ResNet. Lớp tuyến tính cuối đó nhân trung bình của kênh $$k$$ với một trọng số $$w_k^c$$ rồi cộng lại thành điểm của lớp $$c$$. Vậy $$w_k^c$$ đã cho biết sẵn kênh ủng hộ lớp này mạnh đến đâu. CAM dùng chính nó làm trọng số, và bản đồ là $$\sum_k w_k^c A^k$$.

**Grad-CAM** (Selvaraju và cộng sự) không cần lớp cuối như vậy. Nó hỏi điểm số lớp $$f_c$$ sẽ tăng bao nhiêu nếu kênh hoạt động mạnh hơn một chút. Đó là một gradient, và trung bình của nó trên $$Z$$ vị trí của lưới chính là trọng số:

$$
\alpha_k^c = \frac{1}{Z} \sum_{i, j} \frac{\partial f_c}{\partial A^k_{ij}} .
$$

Bản đồ cho lớp $$c$$ là $$L^c = \mathrm{ReLU}\big(\sum_k \alpha_k^c A^k\big)$$, được phóng lên bằng kích thước ảnh. Hàm ReLU đổi các tổng âm thành 0, nên chỉ còn lại bằng chứng ủng hộ lớp đó: trong ví dụ trên, cái đầu giữ nguyên 5 còn bãi cỏ nhận 0. Bản đồ này thô, vì mỗi ô của feature map chỉ có một giá trị, chẳng hạn 7 × 7 giá trị cho cả bức ảnh. Đổi lại, nó khác nhau giữa các lớp và ít nhiễu hơn nhiều so với bản đồ gradient theo pixel. Nó rất phổ biến trong ảnh y tế.

Với những mạng dùng được CAM, hai phương pháp cho cùng một bản đồ, chỉ khác một hệ số không đổi và hàm ReLU. Lý do nằm ở phép lấy trung bình cuối mạng: mỗi vị trí trong $$Z$$ vị trí đi vào điểm số với trọng số $$w_k^c / Z$$, nên gradient ở đâu cũng bằng $$w_k^c / Z$$ và $$\alpha_k^c = w_k^c / Z$$.

<figure class="nb-fig">
<img src="/assets/img/notebook/interpretability-cam.png" alt="Ba phiên bản của một bức ảnh. Trái: một chú chó con và một chú mèo con trên cỏ. Giữa: bản đồ cho Labrador sáng ở đầu chó. Phải: bản đồ cho mèo vằn sáng ở chú mèo và ở thảm cỏ bên phải nó." width="640" loading="lazy">
<figcaption>Hình 2. Một bức ảnh, một mạng, hai câu hỏi. Giữa: bằng chứng cho "chó Labrador" nằm ở đâu? Phải: cho "mèo vằn"? Mạng cho "chó Labrador" xác suất 74% và "mèo vằn" 0.1%. Dù vậy, bản đồ bên phải vẫn sáng ở chú mèo, tức là mạng cũng tìm thấy bằng chứng cho con mèo. Bản đồ đó tràn ra thảm cỏ. Nó chỉ có 7 × 7 ô cho cả bức ảnh, nên không thể bám theo đường viền của con vật. Tính riêng cho notebook này với ResNet-50.
<span class="nb-credit">Nguồn: ảnh gốc từ Olah và cộng sự (2017), <a href="https://distill.pub/2017/feature-visualization/">Feature Visualization</a>, Distill. CC BY 4.0.</span></figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="cam" data-config='{}'></div>
<figcaption>Thử xem: kéo thanh về 1 rồi cộng thêm các kênh từng bước một, kênh quan trọng nhất trước. Chỉ vài kênh đã tìm ra cái đầu. Các cột cho thấy điểm của lớp cộng được đến lúc đó, tức trung bình của bản đồ trên 49 ô. Điểm này tăng tới 17.5 rồi giảm về 11.5, là điểm cuối cùng mạng cho lớp này, vì hơn một nửa trong số 2,048 kênh lên tiếng <em>chống lại</em> Labrador. Sau đó chuyển sang con mèo.</figcaption>
</figure>

## Kiểm tra độ tin cậy của saliency map {#sanity-checks-for-saliency}

Một heatmap làm nổi bật con chó trông rất thuyết phục. Nhưng một phương pháp vẫn có thể tạo ra những bản đồ trông hợp lý mà không hề phụ thuộc vào những gì mô hình đã học. Adebayo và cộng sự (2018) đề xuất hai phép kiểm tra mà mọi phương pháp attribution đều nên vượt qua:

- **Ngẫu nhiên hóa mô hình.** Thay các trọng số đã huấn luyện bằng trọng số ngẫu nhiên, từng lớp một, bắt đầu từ lớp sát đầu ra, rồi tính lại các bản đồ. Nếu bản đồ hầu như không đổi, nó không giải thích mô hình đã huấn luyện; nó chỉ phản ánh ảnh đầu vào (cạnh, độ tương phản) hoặc kiến trúc mạng.
- **Ngẫu nhiên hóa dữ liệu.** Huấn luyện cùng kiến trúc đó trên những ảnh có nhãn bị xáo trộn ngẫu nhiên. Khi đó nhãn không còn liên quan gì đến nội dung ảnh, nên mạng chỉ có thể học thuộc từng nhãn một. Các bản đồ lúc này phải khác với bản đồ của mô hình huấn luyện trên nhãn thật.

Gradient thông thường và Grad-CAM vượt qua các phép kiểm tra này. Một số phương pháp được ưa chuộng thời đó thì không. Một trong số đó là **guided backpropagation**, một biến thể của gradient, đổi mọi giá trị âm thành 0 tại mỗi ReLU trên đường truyền ngược. Nó cho ra bản đồ gần như y hệt với một mạng ngẫu nhiên. Bản đồ của nó chủ yếu vẽ lại các cạnh trong ảnh, vốn có sẵn ở đó dù mạng đã học được gì.

Hình 3 minh họa phép kiểm tra ngẫu nhiên hóa mô hình trên một ảnh thật.

<figure class="nb-fig">
<img src="/assets/img/notebook/interpretability-sanity-checks.jpg" alt="Một lưới saliency map cho ảnh chụp một con chim nhỏ màu xám đậu trên cành. Các hàng là tám phương pháp: Gradient, SmoothGrad, Gradient nhân đầu vào, Guided Back-propagation, GradCAM, Guided GradCAM, Integrated Gradients và Integrated Gradients kết hợp SmoothGrad. Các cột đi từ lời giải thích gốc qua 17 giai đoạn, trong đó các lớp của mạng lần lượt bị ngẫu nhiên hóa, từ lớp logit xuống đến lớp tích chập đầu tiên. Các hàng Guided Back-propagation và Guided GradCAM vẫn hiện rõ đường viền con chim ở phần lớn các cột. Hàng Gradient chỉ là những chấm rải rác với kiểu phân bố thay đổi liên tục, còn đốm GradCAM gọn trên con chim biến thành một mảng không rõ hình từ cột thứ ba trở đi. Ở hàng Integrated Gradients, con chim là một hình bóng nhạt giữa các chấm, mờ đi từ cột thứ ba đến cột thứ năm rồi lại nhìn ra được cho đến cột cuối." width="680" loading="lazy">
<figcaption>Hình 3. Ngẫu nhiên hóa mô hình trên Inception v3, một mạng tích chập phân loại ảnh. Mỗi hàng là một phương pháp. Đi sang phải, trọng số được thay bằng số ngẫu nhiên, lần lượt từng khối lớp, từ lớp cho ra logit xuống đến lớp tích chập đầu tiên. Bản đồ Grad-CAM vẫn giữ được đốm sáng khi chỉ lớp logit bị ngẫu nhiên hóa và vỡ ra ngay ở khối kế tiếp (tên là mixed_7c), còn bản đồ gradient tiếp tục thay đổi khi thêm nhiều lớp bị ngẫu nhiên hóa, nên cả hai đều phụ thuộc vào những gì mạng đã học. Guided backpropagation và guided Grad-CAM (tích của nó với bản đồ Grad-CAM) vẫn vẽ ra đường viền con chim khi gần như toàn bộ mạng đã ngẫu nhiên: chúng phản ánh bức ảnh, chứ không phải mô hình.
<span class="nb-credit">Nguồn: Adebayo và cộng sự (2018), <a href="https://arxiv.org/abs/1810.03292">Sanity Checks for Saliency Maps</a>, Fig. 2.</span></figcaption>
</figure>

Integrated gradients nằm giữa hai nhóm phương pháp này. Trong Hình 3, ở hàng của phương pháp này ta vẫn nhận ra con chim khi phần lớn mạng đã ngẫu nhiên. Lý do là thừa số $$x_i - x'_i$$ trong công thức. Nó nhân gradient trung bình với đầu vào, nên các hình khối trong ảnh vẫn hiện ra ngay cả khi gradient là ngẫu nhiên.

Bản thân các attribution thì có thay đổi: dấu của chúng bị xáo trộn. Một ví dụ nhỏ cho thấy vì sao ta dễ bỏ sót điều này. Lấy ba pixel có attribution là +2, −1, +3 ở mạng đã huấn luyện và −2, +1, +3 sau khi ngẫu nhiên hóa (số liệu giả định). Một bản đồ chỉ vẽ độ lớn của mỗi số trông giống hệt nhau ở cả hai lần, 2, 1, 3, dù hai trong ba pixel giờ đã nói điều ngược lại.

Vì vậy hãy so sánh những bản đồ này bằng một con số có tính đến dấu, đừng bằng mắt. Một con số như vậy là tương quan thứ hạng. Nó sắp xếp các pixel theo attribution trong cả hai bản đồ rồi so sánh hai thứ tự: 1 nghĩa là cùng thứ tự, 0 nghĩa là không liên quan. Khi tính cả dấu, nó giảm về 0 gần như ngay khi các lớp gần đầu ra bị ngẫu nhiên hóa. Một thước đo bỏ qua dấu cũng bị đánh lừa giống như mắt. Độ tương đồng cấu trúc (SSIM), vốn bằng 1 với hai ảnh giống hệt nhau, vẫn ở gần 0.8 khi so sánh các bản đồ lấy giá trị tuyệt đối.

Vượt qua các phép kiểm tra này là cần thiết, nhưng chưa đủ. Một bản đồ có thể phụ thuộc vào mạng đã huấn luyện mà vẫn chỉ vào sai pixel. Vì vậy ta còn muốn đo **độ trung thực (faithfulness)**: những pixel mà phương pháp xếp hạng cao nhất có thật sự quyết định điểm số không?

- **Deletion curve** (đường cong xóa). Xóa dần các pixel (hoặc các mảng ảnh) được xếp hạng cao nhất, chẳng hạn bằng cách tô xám, rồi theo dõi điểm của lớp. Nếu bản đồ trung thực, điểm số giảm chỉ sau vài lần xóa. Chiều ngược lại, thêm chúng vào từng bước, cho insertion curve (đường cong chèn).
- **ROAR** (remove and retrain, xóa rồi huấn luyện lại). Một ảnh bị xóa vài vùng trông không tự nhiên, và điểm số có thể giảm chỉ vì lý do đó. Vì vậy ROAR xóa các đặc trưng xếp hạng cao nhất khỏi ảnh, huấn luyện lại mô hình trên các ảnh ấy, rồi kiểm tra xem accuracy có giảm nhiều hơn so với khi xóa các đặc trưng ngẫu nhiên hay không.

## Bản đồ attention không phải là lời giải thích {#attention-maps-are-not-explanations}

Người ta rất dễ đọc trọng số attention như một lời giải thích: chúng dương, có tổng bằng một, và đằng nào mô hình cũng tính chúng. Có một trường hợp cách đọc này đúng. Trong học đa thể hiện (multiple instance learning, MIL) dựa trên attention, một ảnh lớn được cắt thành nhiều mảnh, gọi là các instance. Sau đó chỉ một lớp attention cộng các vector của chúng, mỗi vector nhân với trọng số của nó, thành một vector cho cả ảnh. Trọng số $$a_k$$ đúng là tỷ phần của instance $$k$$ trong tổng đó, nên heatmap của các trọng số có giá trị thông tin ([[Multiple Instance Learning]] bàn về những điều cần thận trọng). Nhưng trong một [[Transformer]] sâu, cách đọc này không còn đứng vững, vì nhiều lý do:

- **Token đã bị trộn.** Sau lớp đầu tiên, vị trí $$j$$ không còn chỉ chứa token $$j$$; [[Attention|attention]] đã cộng thêm thông tin từ các vị trí khác vào đó. Vì vậy một trọng số trên vị trí $$j$$ ở lớp 10 là trọng số trên một hỗn hợp của nhiều token.
- **Giá trị (value) cũng quan trọng.** Đầu ra ở vị trí $$i$$ là $$\sum_j \alpha_{ij} v_j$$: mỗi vector value $$v_j$$ nhân với trọng số attention $$\alpha_{ij}$$ của nó, rồi cộng lại. Phần đóng góp của một vị trí phụ thuộc vào cả hai. Trọng số 0.9 trên một vector value dài 0.1 đóng góp một vector dài 0.09, còn trọng số 0.1 trên một vector dài 5 đóng góp 0.5.
- **Nhiều head và nhiều lớp.** Một mô hình lớn có hàng chục head ở mỗi lớp, mỗi head có bản đồ attention riêng và làm việc riêng. Câu trả lời phụ thuộc vào tất cả chúng, và cả vào các MLP, tức những mạng feed-forward nhỏ nằm sau mỗi lớp attention, vốn không hề có bản đồ attention.
- **Không duy nhất.** Jain và Wallace (2019) cho thấy với nhiều bộ phân loại văn bản, ta có thể tìm được những phân phối attention rất khác nhau mà vẫn cho cùng một dự đoán, và những từ có attention cao thường không phải là những từ có gradient cao. (Wiegreffe và Pinter phản biện rằng điều này còn tùy mô hình và bài toán, nên cách tóm tắt an toàn là "không nhất thiết là lời giải thích".)

<figure class="nb-fig">
<img src="/assets/img/notebook/interpretability-attention-not-explanation.png" alt="Cùng một bài đánh giá phim tiêu cực được hiển thị hai lần với attention được tô sáng. Bên trái, attention gốc: tô đậm nhất ở từ waste, nhạt hơn ở asking. Bên phải, attention đối kháng: tô sáng lại nằm ở myself và was. Ở cả hai, đầu ra f của mô hình là 0.01." width="560" loading="lazy">
<figcaption>Hình 4. Hai phân phối attention trên cùng một bài đánh giá, một do mô hình học được (trái) và một do các tác giả cố ý tìm ra: khác càng nhiều càng tốt nhưng vẫn cho cùng đầu ra (phải). Đầu ra của mô hình là 0.01 trong cả hai trường hợp, trên thang từ 0 (đánh giá tiêu cực) đến 1 (tích cực), dù attention học được chỉ vào "waste" còn attention được xây dựng chỉ vào "myself" và "was". Một bản đồ attention có thể bị tráo đổi thoải mái như vậy mà không làm đầu ra thay đổi thì tự nó không thể nói vì sao đầu ra lại như thế.
<span class="nb-credit">Nguồn: Jain và Wallace (2019), <a href="https://arxiv.org/abs/1902.10186">Attention is not Explanation</a>, Fig. 1.</span></figcaption>
</figure>

**Attention rollout** (Abnar và Zuidema) xử lý được một phần chuyện trộn thông tin. Nó nhân lần lượt các ma trận attention của mọi lớp, để lần theo xem bao nhiêu phần của mỗi token đầu vào đi tới đầu ra. Kết nối residual còn truyền nguyên vẹn mỗi token lên lớp sau, nên trước đó người ta cộng ma trận đơn vị vào từng ma trận attention. Rollout vẫn chỉ là một cách ước chừng: nó bỏ qua các vector value và các MLP. Nếu bạn cần attribution, hãy dùng một phương pháp dựa trên gradient và kiểm chứng nó.

## Thăm dò biểu diễn bằng probe {#probing-representations}

Attribution nhìn vào đầu vào. **Probing** (thăm dò) nhìn vào các trạng thái ẩn. Hãy giữ cố định trọng số của mạng và chọn một thuộc tính, chẳng hạn chiếc máy ảnh đã chụp tấm ảnh. Cho những ảnh đã biết máy chụp chạy qua mạng và ghi lại activation $$h(x)$$ của một lớp, tức danh sách các số mà lớp đó cho ra với đầu vào $$x$$. Sau đó huấn luyện một bộ phân loại nhỏ, thường là tuyến tính, để dự đoán máy ảnh từ $$h(x)$$. Bộ phân loại này chính là **probe**. Nếu một probe tuyến tính đúng nhiều hơn hẳn so với đoán mò, thuộc tính đó **giải mã được bằng mô hình tuyến tính** (linearly decodable) từ lớp ấy. Người ta cũng hay thăm dò những thuộc tính khác như từ loại của một từ hay loại của một vật thể. Linear probing cũng là cách chuẩn để đánh giá các encoder [[Self-Supervised Learning|self-supervised]] ([[Contrastive Learning]]).

Có hai điều cần lưu ý để kết luận rút ra từ probe không bị sai lệch.

- **Probe có thể tự làm hết việc.** Một probe có nhiều tham số có thể học thuộc đầu vào nào đi với nhãn nào, nên accuracy cao có khi nói về probe nhiều hơn là về lớp đang xét. Hewitt và Liang (2019) đề xuất **control task** (nhiệm vụ đối chứng) để đo điều này. Gán cho mỗi từ một nhãn ngẫu nhiên, lần nào từ đó xuất hiện cũng dùng đúng nhãn ấy, rồi huấn luyện cùng probe đó trên các nhãn này. Các nhãn không mang ý nghĩa gì, nên probe chỉ có thể đoán đúng nhờ học thuộc. **Độ chọn lọc (selectivity)** là accuracy trên nhiệm vụ thật trừ đi accuracy trên nhiệm vụ đối chứng. Với 97% trên nhiệm vụ thật và 92% trên nhiệm vụ đối chứng (số liệu giả định), nó chỉ là 5 điểm, và con số 97% là bằng chứng yếu về lớp đó. Hãy ưu tiên probe tuyến tính, vì nó học thuộc được ít hơn, và báo cáo selectivity. Hoặc báo cáo accuracy của cùng probe đó trên một mạng có trọng số ngẫu nhiên.
- **Giải mã được không có nghĩa là được dùng.** Một thuộc tính có thể hiện diện trong một lớp mà mô hình không hề dựa vào nó. Một probe thường dự đoán được nguồn dữ liệu (máy ảnh nào, bệnh viện nào, trang web nào) từ embedding của ảnh; đó là một dấu hiệu cảnh báo đáng biết ([[Distribution Shift]]), nhưng nó không chứng minh rằng bộ phân loại dùng thông tin về nguồn. Chỉ có **can thiệp** (intervention) mới cho thấy thông tin có được dùng hay không: thay đổi các activation sao cho không còn đọc được thuộc tính đó từ chúng, rồi kiểm tra xem dự đoán của mạng có thay đổi không. Một probe tuyến tính cho ta một hướng trong không gian activation. Trừ khỏi mỗi vector activation phần nằm dọc theo hướng này sẽ xóa thuộc tính đó; thao tác này gọi là chiếu bỏ hướng đó (project out).

### Khái niệm là những hướng {#concepts-as-directions}

Probe cho thấy một lớp của mạng có chứa một khái niệm. **TCAV** (Kim và cộng sự, 2018) hỏi câu tiếp theo: khái niệm đó đẩy đầu ra của mô hình lên hay xuống? Lấy khái niệm $$C$$ = "kết cấu sọc" và lớp $$k$$ = "ngựa vằn".

1. Thu thập những ảnh có sọc và những ảnh ngẫu nhiên không có sọc, rồi ghi lại activation của chúng ở một lớp, lớp $$l$$.
2. Huấn luyện một bộ phân loại tuyến tính để tách hai nhóm. Vector vuông góc với biên quyết định của nó chỉ từ "không sọc" sang "sọc". Đó là **vector kích hoạt khái niệm** (concept activation vector) $$v_C$$.
3. Lấy một ảnh ngựa vằn $$x$$ và hỏi: nếu vector activation $$h_l$$ của nó ở lớp này dịch một chút theo hướng $$v_C$$, điểm số lớp $$f_k$$ sẽ tăng hay giảm? Tích vô hướng của gradient với $$v_C$$ trả lời câu này. Đó là đạo hàm theo hướng trong [[Partial Derivatives and Gradients]]:

$$
S_{C, k}(x) = \nabla_{h_l} f_k(x)^\top v_C .
$$

Ở đây $$\nabla_{h_l} f_k(x)$$ là gradient của điểm ngựa vằn theo các activation. Giả sử lớp này chỉ có hai activation, gradient là $$(0.5, -0.2)$$ và $$v_C = (0.8, 0.6)$$ (số liệu giả định). Khi đó $$S = 0.5 \cdot 0.8 - 0.2 \cdot 0.6 = 0.28$$. Số này dương, nên với ảnh này, càng "sọc" thì điểm ngựa vằn càng cao.

**Điểm TCAV** là tỷ lệ các đầu vào thuộc lớp $$k$$ có $$S_{C, k}(x) > 0$$. Nếu 80 trong 100 ảnh ngựa vằn có $$S$$ dương thì điểm là 0.8. Hướng nào cũng cho ra một điểm nào đó, kể cả hướng vô nghĩa. Vì vậy người ta lặp lại các bước với nhiều tập ảnh ngẫu nhiên, và một khái niệm chỉ được tính khi điểm của nó khác rõ rệt so với điểm của những hướng chỉ huấn luyện từ ảnh ngẫu nhiên. Ưu điểm so với heatmap là lời giải thích dùng những khái niệm mà một chuyên gia sẽ gọi tên, chẳng hạn "có sọc", chứ không dùng pixel.

## Mechanistic interpretability {#mechanistic-interpretability}

Các phương pháp ở trên phần lớn xem mạng như một chiếc hộp: đầu vào nào quan trọng, đọc được gì từ một lớp. **Mechanistic interpretability** (diễn giải cơ chế) mở hộp ra và hỏi về thuật toán: có những bộ phận nào, mỗi bộ phận đại diện cho điều gì, và chúng làm việc với nhau ra sao. Chủ đề này có bài riêng, [[Mechanistic Interpretability]], với bản đồ activation của từng kênh, sparse autoencoder, circuit, và các giới hạn của chúng.

## Dùng diễn giải mà không tự lừa mình {#using-interpretability-without-fooling-yourself}

Trong thực tế, các phương pháp này có ích cho việc tìm lỗi của mô hình hơn là cho việc giải thích từng quyết định với người dùng. Dưới đây là một quy trình ngắn cho một bộ phân loại ảnh:

1. Tính attribution (IG hoặc Grad-CAM, hoặc heatmap attention với mô hình MIL) trên một mẫu gồm cả dự đoán đúng lẫn sai, lấy từ mọi nguồn dữ liệu.
2. Tìm những chỗ mô hình chú ý vào thứ không phải là vật thể: nền, watermark, chữ chèn lên ảnh, viền, vùng mờ, thước đo hay ký hiệu đánh dấu. Bất kỳ mẫu hình nào như vậy đều có thể là một lối tắt (shortcut), tức một dấu hiệu làm lộ nhãn trong tập dữ liệu này nhưng không còn đúng ngoài thực tế. Hãy điều tra nó bằng các phép kiểm tra metadata trong [[Data Quality]].
3. Với những mẫu hình quan trọng, hãy đo xem heatmap khớp đến đâu với những vùng chuyên gia đã đánh dấu (hộp hoặc mặt nạ), chẳng hạn bằng tỷ lệ phần heatmap nằm bên trong các vùng đó. Làm việc này trên cả một tập giữ riêng, thay vì nhìn bằng mắt trên vài ví dụ tự chọn.
4. Chạy phép kiểm tra ngẫu nhiên hóa một lần cho phương pháp bạn dùng.
5. Khi một giả thuyết xuất hiện ("mô hình dùng phần nền"), hãy kiểm chứng nó bằng can thiệp: che những vùng đó đi, hoặc loại bỏ hướng khái niệm, rồi đo mức thay đổi của dự đoán.

Và hãy phát biểu kết quả bằng ngôn ngữ của phương pháp: "những vùng này nhận attention cao" hay "hướng khái niệm này làm tăng điểm số", chứ không phải "mô hình quyết định bằng cách nhìn vào X".

Hãy thận trọng như vậy với cả lời tự giải thích của một mô hình ngôn ngữ: đó cũng chỉ là văn bản được sinh ra, không phải bản ghi lại phép tính bên trong ([[Reasoning and Chain-of-Thought]]). Chen và cộng sự (2025) cài gợi ý về đáp án vào prompt của hai mô hình suy luận rồi xem những trường hợp mà gợi ý đã làm đổi câu trả lời. Tính trung bình, phần suy luận được viết ra chỉ nhắc đến gợi ý trong 25% (Claude 3.7 Sonnet) và 39% (DeepSeek R1) số trường hợp đó.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Với điểm số tuyến tính $$f(x) = 2x_1 - 3x_2 + 1$$, hãy tính integrated gradients tại $$x = (1, 2)$$ với baseline $$x' = (0, 0)$$, rồi kiểm tra tính đầy đủ.</summary>

Với mô hình tuyến tính, $$\mathrm{IG}_i = w_i (x_i - x'_i)$$. Các trọng số là 2 và −3, còn baseline bằng 0, nên $$\mathrm{IG} = (2 \cdot 1, -3 \cdot 2) = (2, -6)$$. Tổng của chúng là $$-4$$. Điểm số là $$f(1, 2) = 2 - 6 + 1 = -3$$ tại đầu vào và $$f(0, 0) = 1$$ tại baseline, và ta cũng có $$-3 - 1 = -4$$ ([Tính đầy đủ](#completeness)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Các attribution integrated gradients của bạn cho một ảnh có tổng là 3.1, trong khi $$f(x) - f(x')$$ bằng 4.0. Nguyên nhân nhiều khả năng nhất là gì, và sửa thế nào?</summary>

Tổng Riemann dùng để xấp xỉ tích phân theo đường đi có quá ít điểm, nên bỏ sót một phần thay đổi dọc đường. Hãy tăng số bước $$m$$ (thường từ 20 đến 300) cho đến khi tổng các attribution gần bằng $$f(x) - f(x')$$ ([Baseline và số bước](#baselines-and-steps)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn khởi tạo lại các lớp trên cùng của một mạng đã huấn luyện rồi tính lại bản đồ của một phương pháp saliency, và thấy chúng gần như y hệt trước. Bạn kết luận gì?</summary>

Phương pháp này trượt phép kiểm tra ngẫu nhiên hóa mô hình: bản đồ của nó không phụ thuộc vào những gì mạng đã học, nên chỉ phản ánh bức ảnh (cạnh, độ tương phản) hoặc kiến trúc. Đừng dùng nó để giải thích mô hình này; gradient thông thường và Grad-CAM thì vượt qua được phép kiểm tra đó ([Kiểm tra độ tin cậy của saliency map](#sanity-checks-for-saliency)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một probe tuyến tính dự đoán được máy ảnh nào đã chụp mỗi tấm ảnh từ embedding của bộ phân loại, với accuracy 95%. Điều đó có chứng tỏ bộ phân loại dùng thông tin máy ảnh để dự đoán không?</summary>

Không: giải mã được không có nghĩa là được dùng. Đây là một dấu hiệu cảnh báo nên theo dõi tiếp. Muốn chứng minh là có dùng, phải can thiệp: trừ khỏi các activation phần nằm dọc theo hướng mà probe tìm ra, rồi xem dự đoán của bộ phân loại có thay đổi không ([Thăm dò biểu diễn bằng probe](#probing-representations)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao bản đồ attention của một transformer sâu không phải là lời giải thích đáng tin cho dự đoán của nó?</summary>

Sau lớp đầu tiên, mỗi vị trí đã chứa một hỗn hợp của nhiều token, nên trọng số trên vị trí $$j$$ không cho biết token $$j$$ quan trọng đến đâu. Đầu ra còn phụ thuộc vào các vector value chứ không chỉ vào trọng số; hàng chục head cùng các MLP chia nhau phép tính; và những kiểu attention rất khác nhau vẫn có thể cho cùng một dự đoán. Nếu cần attribution, hãy dùng một phương pháp dựa trên gradient và kiểm chứng nó.

</details>

## Tìm hiểu thêm {#learn-more}

- Sundararajan, Taly và Yan, [Axiomatic Attribution for Deep Networks](https://arxiv.org/abs/1703.01365): integrated gradients và tiên đề về tính đầy đủ.
- Adebayo và cộng sự, [Sanity Checks for Saliency Maps](https://arxiv.org/abs/1810.03292).
- Selvaraju và cộng sự, [Grad-CAM](https://arxiv.org/abs/1610.02391).
- Jain và Wallace, [Attention is not Explanation](https://arxiv.org/abs/1902.10186).
- Hewitt và Liang, [Designing and Interpreting Probes with Control Tasks](https://arxiv.org/abs/1909.03368).
- Kim và cộng sự, [Interpretability Beyond Feature Attribution: TCAV](https://arxiv.org/abs/1711.11279).
- Chen và cộng sự, [Reasoning Models Don't Always Say What They Think](https://arxiv.org/abs/2505.05410).
- Distill: [Feature Visualization](https://distill.pub/2017/feature-visualization/), [The Building Blocks of Interpretability](https://distill.pub/2018/building-blocks/) và [Zoom In: An Introduction to Circuits](https://distill.pub/2020/circuits/zoom-in/).
