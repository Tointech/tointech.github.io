---
title: Interpretability
subtitle: "Khả năng diễn giải mô hình"
updated: 2027-01-01
subcategory: trust
order: 1
tags: [data-reliability, interpretability]
aliases: [Saliency Maps, Explainability, Probing]
---

> **Vì sao quan trọng?** Điểm số trên tập test cho biết mô hình đúng thường xuyên đến mức nào, nhưng không cho biết vì sao nó đúng. Các phương pháp diễn giải (interpretability) cố gắng trả lời câu hỏi "vì sao": những pixel nào quyết định dự đoán này, một lớp ẩn mã hóa điều gì, cơ chế bên trong nào tính ra câu trả lời. Trong thực tế, công dụng quý nhất của chúng là phát hiện một mô hình đúng vì lý do sai, chẳng hạn một bộ phân loại động vật nhận ra chó sói nhờ lớp tuyết phía sau, hay một bộ phân loại ảnh X-quang đọc ký hiệu chữ của bệnh viện ở góc ảnh. Chúng cũng rất dễ bị đọc quá đà: nhiều heatmap trông rất đẹp lại không vượt qua được những phép kiểm tra đơn giản, nên biết mỗi phương pháp cho thấy được gì và không cho thấy được gì cũng là một phần của kỹ năng.

**Cần biết trước:** [[Partial Derivatives and Gradients]] · [[Chain Rule]] · [[Convolutional Neural Networks]] · [[Attention]] · [[Multiple Instance Learning]] · [[Data Quality]] · [[Distribution Shift]]<br>**Đọc tiếp:** [[Practice]]
{: .nb-path}

## Ba câu hỏi {#three-questions}

"Giải thích một mô hình" thực ra gồm ba câu hỏi khác nhau, mỗi câu cần công cụ riêng:

1. **Attribution (quy đóng góp).** Với đầu vào này, những phần nào của nó quan trọng cho đầu ra này? Câu hỏi này được trả lời bằng saliency map, integrated gradients, class activation map, và trong [[Multiple Instance Learning]] là heatmap attention trên các instance.
2. **Biểu diễn (representation).** Một lớp mã hóa thông tin gì, và nó có mã hóa một khái niệm mà ta quan tâm hay không? Câu hỏi này được trả lời bằng probe và vector khái niệm.
3. **Cơ chế (mechanism).** Bên trong, mạng thực hiện thuật toán gì? Câu hỏi này thuộc về mechanistic interpretability (diễn giải cơ chế): đặc trưng, mạch (circuit) và can thiệp nhân quả.

Càng xuống dưới danh sách, câu hỏi càng khó và câu trả lời càng đầy đủ. Có một thái độ hữu ích cho cả ba: mỗi lời diễn giải là một giả thuyết về mô hình, và cần được kiểm chứng như một giả thuyết.

## Dùng gradient làm attribution {#gradients-as-attributions}

### Trường hợp tuyến tính {#the-linear-case}

Hãy bắt đầu từ chỗ mọi thứ đều rõ ràng. Với một điểm số tuyến tính $$f(x) = w^\top x + b$$, đóng góp của đặc trưng $$i$$ là $$w_i x_i$$, và tổng các đóng góp bằng đúng $$f(x) - b$$. Có hai cách attribution tự nhiên cho ra kết quả này. **Gradient** $$\partial f / \partial x_i = w_i$$ cho biết đầu ra nhạy đến mức nào với đặc trưng $$i$$; **gradient nhân đầu vào** (gradient times input) $$x_i\, \partial f / \partial x_i = w_i x_i$$ cho biết đặc trưng $$i$$ thực sự đóng góp bao nhiêu, so với một đầu vào bằng 0.

### Saliency map cho mạng sâu {#saliency-maps-for-deep-networks}

Với một mạng sâu có điểm số lớp $$f_c(x)$$ (thường là logit, trước [[Softmax]]), **saliency map** là gradient $$\nabla_x f_c(x)$$, tính bằng một lượt [[Backpropagation|backpropagation]], rồi hiển thị bằng giá trị tuyệt đối tại từng pixel. Nó là xấp xỉ tuyến tính của mạng quanh $$x$$, tức một [[Taylor Series|khai triển Taylor]] bậc nhất: những pixel nào, khi bị đẩy nhẹ, sẽ làm điểm số thay đổi nhiều nhất.

Cái nhìn cục bộ đó cũng chính là điểm yếu của nó. Gradient đo độ nhạy tại một điểm, chứ không đo đóng góp. Lấy điểm số $$f(x_1, x_2) = \min(1, x_1 + x_2)$$, một đơn vị giống ReLU bão hòa ở mức 1, tại đầu vào $$x = (1, 1)$$. Điểm số bằng 1, và cả hai đặc trưng đều góp phần tạo ra nó: tại $$x = (0, 0)$$ điểm số sẽ là 0. Nhưng tại $$x$$ hàm số phẳng, nên gradient bằng $$(0, 0)$$ và saliency map bảo rằng chẳng có gì quan trọng. Mạng sâu đầy những đơn vị bão hòa (một [[Softmax|softmax]] rất tự tin, các ReLU bị tắt), nên gradient thô thường nhiễu và hay bỏ sót những đặc trưng quan trọng.

## Integrated gradients {#integrated-gradients}

### Định nghĩa {#definition}

Trong ví dụ trên, gradient tại $$x = (1, 1)$$ bằng 0 vì ở đó điểm số đã ngừng tăng. Nhưng trên đường đi từ $$(0, 0)$$ đến $$(1, 1)$$, điểm số có tăng. Vì vậy **integrated gradients** (Sundararajan và cộng sự, 2017) gom gradient trên cả quãng đường, theo ba bước:

1. Chọn một **baseline** $$x'$$, tức một đầu vào mang nghĩa "không có tín hiệu", ví dụ một ảnh đen. Trong ví dụ của ta, $$x' = (0, 0)$$.
2. Đi theo đường thẳng từ baseline đến đầu vào, và đo gradient tại mọi điểm trên đường.
3. Lấy trung bình các gradient đó, rồi nhân với quãng mà mỗi đặc trưng đã đi, $$x_i - x'_i$$.

Với đặc trưng 1 trong ví dụ, gradient bằng 1 ở nửa đầu quãng đường, khi điểm số đang tăng, và bằng 0 ở nửa sau. Trung bình là 0.5. Đặc trưng này đã đi một quãng $$1 - 0 = 1$$, nên attribution của nó là $$0.5 \times 1 = 0.5$$. Nếu chỉ lấy gradient tại điểm cuối thì ta được 0.

Để viết thành công thức, cho $$\alpha$$ chạy từ 0 (baseline) đến 1 (đầu vào). Điểm ứng với $$\alpha$$ là $$\gamma(\alpha) = x' + \alpha (x - x')$$, và trung bình trên cả quãng đường là một tích phân theo $$\alpha$$:

$$
\mathrm{IG}_i(x) = (x_i - x'_i) \int_0^1 \frac{\partial f}{\partial x_i}\big(\gamma(\alpha)\big)\, d\alpha .
$$

Đây là gradient nhân đầu vào với hai thay đổi: gradient được lấy trung bình dọc đường đi, và đầu vào được tính từ baseline.

### Tính đầy đủ {#completeness}

Tổng các attribution bằng đúng mức thay đổi của đầu ra:

$$
\sum_i \mathrm{IG}_i(x) = f(x) - f(x') .
$$

Tính đầy đủ (completeness) nghĩa là attribution giải thích trọn vẹn dự đoán, không thừa cũng không thiếu. Với mô hình tuyến tính, nó rút gọn thành $$w_i (x_i - x'_i)$$, đúng bằng đóng góp thật.

<details class="nb-more" markdown="1">
<summary markdown="span">Chứng minh</summary>

Chỉ cần định lý cơ bản của giải tích cộng với [[Chain Rule|quy tắc chuỗi]]. Đặt $$g(\alpha) = f(\gamma(\alpha))$$. Khi đó

$$
f(x) - f(x') = g(1) - g(0) = \int_0^1 g'(\alpha)\, d\alpha ,
$$

và theo quy tắc chuỗi, vì $$d\gamma_i / d\alpha = x_i - x'_i$$,

$$
g'(\alpha) = \sum_i \frac{\partial f}{\partial x_i}\big(\gamma(\alpha)\big)\, (x_i - x'_i) .
$$

Đưa dấu tổng ra ngoài tích phân, ta được đúng $$\sum_i \mathrm{IG}_i$$.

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

Trong thực tế, tích phân được tính bằng một tổng Riemann trên $$m$$ điểm dọc đường đi, với $$m$$ vào khoảng 20 đến 300; kiểm tra xem $$\sum_i \mathrm{IG}_i$$ có gần với $$f(x) - f(x')$$ hay không sẽ cho biết $$m$$ đã đủ lớn chưa. Baseline là một lựa chọn mô hình hóa thực sự, chứ không phải chi tiết vặt. Một ảnh đen ngầm nói rằng "pixel đen không mang thông tin", nên những cấu trúc tối như bộ lông đen hay con ngươi sẽ nhận attribution nhỏ chỉ vì chúng gần với baseline. Các lựa chọn khác là một bản làm mờ của đầu vào, nhiễu đều lấy trung bình qua nhiều lần rút mẫu, hoặc một nền trơn đặc trưng cho lĩnh vực (trang giấy trắng cho tài liệu, bầu trời trống cho ảnh chụp từ trên không). Baseline khác nhau trả lời những câu hỏi khác nhau ("so với cái gì?"), và câu trả lời cần được ghi rõ đi kèm bản đồ.

### Làm mượt và class activation map {#smoothing-and-class-activation-maps}

Hai phương pháp phổ biến khác kém chặt chẽ hơn về lý thuyết nhưng cho bản đồ ổn định hơn.

**SmoothGrad** lấy trung bình gradient trên nhiều bản sao có nhiễu $$x + \epsilon$$, $$\epsilon \sim \mathcal{N}(0, \sigma^2 I)$$, nhờ đó loại bỏ phần lớn nhiễu tần số cao trong bản đồ gradient thô.

**Class activation map** làm việc ở lớp tích chập cuối cùng của một [[Convolutional Neural Networks|CNN]] thay vì ở các pixel. Lớp này có nhiều kênh. Kênh $$k$$ là một lưới số nhỏ $$A^k$$, gọi là **feature map**, và số ở vị trí $$(i, j)$$ cho biết kênh hoạt động mạnh đến đâu ở phần ảnh đó. Có kênh ủng hộ một lớp, có kênh chống lại lớp đó. Vì vậy ta cho mỗi kênh một trọng số ứng với lớp đang xét, rồi cộng các lưới đã nhân trọng số. Tổng này cho thấy bằng chứng nằm ở đâu.

Dưới đây là ví dụ với hai kênh và hai chỗ trong ảnh (số liệu giả định):

| Chỗ | Kênh 1, trọng số 2 | Kênh 2, trọng số −1 | Tổng có trọng số |
| --- | --- | --- | --- |
| cái đầu | 3 | 1 | $$2 \cdot 3 - 1 \cdot 1 = 5$$ |
| bãi cỏ | 0 | 4 | $$2 \cdot 0 - 1 \cdot 4 = -4$$ |

Cái đầu ủng hộ lớp này, còn bãi cỏ thì chống lại. Việc còn lại là tìm các trọng số, và có hai phương pháp làm việc này theo hai cách khác nhau.

**Class activation map** (CAM) đơn giản ra đời trước. Nó không cần gradient, nhưng chỉ dùng được cho những mạng lấy trung bình các feature map cuối rồi áp một lớp tuyến tính, như ResNet. Khi đó trọng số của một kênh với lớp $$c$$ chính là trọng số $$w_k^c$$ của nó trong lớp tuyến tính này, và bản đồ là $$\sum_k w_k^c A^k$$.

**Grad-CAM** (Selvaraju và cộng sự) không cần lớp cuối như vậy. Nó hỏi điểm số lớp $$f_c$$ sẽ tăng bao nhiêu nếu kênh hoạt động mạnh hơn một chút. Đó là một gradient, và trung bình của nó trên $$Z$$ vị trí của lưới chính là trọng số:

$$
\alpha_k^c = \frac{1}{Z} \sum_{i, j} \frac{\partial f_c}{\partial A^k_{ij}} .
$$

Bản đồ là $$L^c = \mathrm{ReLU}\big(\sum_k \alpha_k^c A^k\big)$$, được phóng lên bằng kích thước ảnh. Hàm ReLU đổi các tổng âm thành 0, nên chỉ còn lại bằng chứng ủng hộ lớp đó: trong ví dụ trên, cái đầu giữ nguyên 5 còn bãi cỏ nhận 0. Bản đồ này thô (mỗi ô của feature map chỉ có một giá trị) nhưng riêng cho từng lớp và ít nhiễu hơn nhiều so với gradient theo pixel, nên nó rất phổ biến trong ảnh y tế.

Với những mạng dùng được CAM, hai phương pháp cho cùng một bản đồ, chỉ khác một hệ số không đổi và hàm ReLU.

## Kiểm tra độ tin cậy của saliency map {#sanity-checks-for-saliency}

Một heatmap làm nổi bật con chó trông rất thuyết phục. Nhưng một phương pháp vẫn có thể tạo ra những bản đồ trông hợp lý mà không hề phụ thuộc vào những gì mô hình đã học. Adebayo và cộng sự (2018) đề xuất hai phép kiểm tra mà mọi phương pháp attribution đều nên vượt qua:

- **Ngẫu nhiên hóa mô hình.** Khởi tạo lại trọng số của mạng, từng lớp một từ trên xuống, rồi tính lại các bản đồ. Nếu bản đồ hầu như không đổi, nó không giải thích mô hình đã huấn luyện; nó chỉ phản ánh ảnh đầu vào (cạnh, độ tương phản) hoặc kiến trúc mạng.
- **Ngẫu nhiên hóa dữ liệu.** Huấn luyện cùng kiến trúc đó trên nhãn bị xáo trộn ngẫu nhiên, buộc mô hình phải học thuộc lòng. Các bản đồ lúc này phải khác với bản đồ của mô hình huấn luyện trên nhãn thật.

Gradient thông thường và Grad-CAM vượt qua các phép kiểm tra này; một số phương pháp được ưa chuộng thời đó, như guided backpropagation, cho ra bản đồ gần như y hệt với một mạng ngẫu nhiên và hoạt động giống một bộ dò cạnh hơn.

Hình 2 minh họa phép kiểm tra ngẫu nhiên hóa mô hình trên một ảnh thật.

<figure class="nb-fig">
<img src="/assets/img/notebook/interpretability-sanity-checks.jpg" alt="Một lưới saliency map cho ảnh chụp một con chim nhỏ màu xám đậu trên cành. Các hàng là tám phương pháp: Gradient, SmoothGrad, Gradient nhân đầu vào, Guided Back-propagation, GradCAM, Guided GradCAM, Integrated Gradients và Integrated Gradients kết hợp SmoothGrad. Các cột đi từ lời giải thích gốc qua 17 giai đoạn, trong đó các lớp của mạng lần lượt bị ngẫu nhiên hóa, từ lớp logit xuống đến lớp tích chập đầu tiên. Các hàng Guided Back-propagation và Guided GradCAM vẫn hiện rõ đường viền con chim ở phần lớn các cột. Hàng Gradient chỉ là những chấm rải rác với kiểu phân bố thay đổi liên tục, còn đốm GradCAM gọn trên con chim biến thành một mảng không rõ hình từ cột thứ ba trở đi. Ở hàng Integrated Gradients, con chim là một hình bóng nhạt giữa các chấm, mờ đi từ cột thứ ba đến cột thứ năm rồi lại nhìn ra được cho đến cột cuối." width="680" loading="lazy">
<figcaption>Hình 2. Ngẫu nhiên hóa lần lượt (cascading randomization) trên Inception v3: đi sang phải, trọng số được khởi tạo lại từng khối một, từ lớp logit xuống đến lớp tích chập đầu tiên. Bản đồ Grad-CAM vẫn giữ được đốm sáng khi chỉ lớp logit bị ngẫu nhiên hóa và vỡ ra ngay ở khối kế tiếp (mixed_7c), còn bản đồ gradient tiếp tục thay đổi khi thêm nhiều lớp bị ngẫu nhiên hóa, nên cả hai đều phụ thuộc vào những gì mạng đã học. Guided backpropagation và guided Grad-CAM vẫn vẽ ra đường viền con chim khi gần như toàn bộ mạng đã ngẫu nhiên: chúng phản ánh bức ảnh, chứ không phải mô hình.
<span class="nb-credit">Nguồn: Adebayo và cộng sự (2018), <a href="https://arxiv.org/abs/1810.03292">Sanity Checks for Saliency Maps</a>, Fig. 2.</span></figcaption>
</figure>

Integrated gradients nằm giữa hai nhóm phương pháp này. Trong Hình 2, ở hàng của phương pháp này ta vẫn nhận ra con chim khi phần lớn mạng đã ngẫu nhiên. Lý do là bản đồ được nhân với đầu vào, nên cấu trúc của đầu vào hiện ra qua đó.

Bản thân các attribution thì có thay đổi: dấu của chúng bị xáo trộn. Một ví dụ nhỏ cho thấy vì sao ta dễ bỏ sót điều này. Lấy ba pixel có attribution là +2, −1, +3, rồi sau đó là −2, +1, +3. Một bản đồ chỉ vẽ độ lớn của mỗi số trông giống hệt nhau ở cả hai lần, 2, 1, 3, dù hai trong ba pixel giờ đã nói điều ngược lại.

Vì vậy hãy so sánh những bản đồ này bằng một con số có tính đến dấu, đừng bằng mắt. Tương quan thứ hạng với bản đồ gốc, tính cả dấu, giảm về 0 gần như ngay khi các lớp trên cùng bị ngẫu nhiên hóa. Một thước đo bỏ qua dấu cũng bị đánh lừa giống như mắt: độ tương đồng cấu trúc (SSIM) của các bản đồ lấy giá trị tuyệt đối vẫn ở gần 0.8.

Vượt qua các phép kiểm tra này là cần thiết, nhưng chưa đủ. Một bản đồ có thể phụ thuộc vào mạng đã huấn luyện mà vẫn chỉ vào sai pixel. Vì vậy ta còn muốn đo **độ trung thực (faithfulness)**: những pixel mà phương pháp xếp hạng cao nhất có thật sự quyết định điểm số không?

- **Deletion curve** (đường cong xóa). Xóa dần các pixel (hoặc các mảng ảnh) được xếp hạng cao nhất rồi theo dõi điểm số. Một bản đồ trung thực làm điểm số giảm nhanh. Chiều ngược lại, thêm chúng vào từng bước, cho insertion curve (đường cong chèn).
- **ROAR** (remove and retrain, xóa rồi huấn luyện lại). Một ảnh bị xóa vài vùng trông không tự nhiên, và điểm số có thể giảm chỉ vì lý do đó. Vì vậy ROAR xóa các đặc trưng xếp hạng cao nhất khỏi ảnh, huấn luyện lại mô hình trên các ảnh ấy, rồi kiểm tra xem accuracy có giảm nhiều hơn so với khi xóa các đặc trưng ngẫu nhiên hay không.

## Bản đồ attention không phải là lời giải thích {#attention-maps-are-not-explanations}

Người ta rất dễ đọc trọng số attention như một lời giải thích: chúng dương, có tổng bằng một, và tính ra miễn phí. Với một lớp attention pooling đơn lẻ, như trong MIL dựa trên attention, trọng số $$a_k$$ đúng là tỷ phần của instance $$k$$ trong vector đã gộp, và heatmap của nó có giá trị thông tin ([[Multiple Instance Learning]] bàn về những điều cần thận trọng). Nhưng trong một [[Transformer]] sâu, cách đọc này không còn đứng vững, vì nhiều lý do:

- **Token đã bị trộn.** Sau lớp đầu tiên, vị trí $$j$$ không còn chỉ chứa token $$j$$; [[Attention|attention]] và luồng residual đã trộn thông tin từ các vị trí khác vào. Một trọng số trên vị trí $$j$$ ở lớp 10 là trọng số trên một hỗn hợp.
- **Giá trị (value) cũng quan trọng.** Đầu ra là $$\sum_j \alpha_{ij} v_j$$. Một trọng số lớn đặt lên một vector value có chuẩn rất nhỏ thì đóng góp ít; một trọng số nhỏ đặt lên một vector lớn lại có thể áp đảo.
- **Nhiều head và nhiều lớp.** Mỗi lớp có hàng chục head làm những việc khác nhau, và phép tính của mô hình đi qua tất cả chúng cùng với các MLP.
- **Không duy nhất.** Jain và Wallace (2019) cho thấy với nhiều bộ phân loại văn bản, ta có thể tìm được những phân phối attention rất khác nhau mà vẫn cho cùng một dự đoán, và attention thường tương quan kém với độ quan trọng tính theo gradient. (Wiegreffe và Pinter phản biện rằng điều này còn tùy bối cảnh, nên cách tóm tắt an toàn là "không nhất thiết là lời giải thích".)

<figure class="nb-fig">
<img src="/assets/img/notebook/interpretability-attention-not-explanation.png" alt="Cùng một bài đánh giá phim tiêu cực được hiển thị hai lần với attention được tô sáng. Bên trái, attention gốc: tô đậm nhất ở từ waste, nhạt hơn ở asking. Bên phải, attention đối kháng: tô sáng lại nằm ở myself và was. Ở cả hai, đầu ra f của mô hình là 0.01." width="560" loading="lazy">
<figcaption>Hình 3. Hai phân phối attention trên cùng một bài đánh giá, một do mô hình học được (trái) và một được xây dựng theo kiểu đối kháng (phải). Dự đoán của mô hình là 0.01 (tiêu cực) trong cả hai trường hợp, dù attention học được chỉ vào "waste" còn attention được xây dựng chỉ vào "myself" và "was". Một bản đồ attention có thể bị tráo đổi thoải mái như vậy mà không làm đầu ra thay đổi thì tự nó không thể nói vì sao đầu ra lại như thế.
<span class="nb-credit">Nguồn: Jain và Wallace (2019), <a href="https://arxiv.org/abs/1902.10186">Attention is not Explanation</a>, Fig. 1.</span></figcaption>
</figure>

**Attention rollout** (Abnar và Zuidema) phần nào xử lý chuyện trộn thông tin bằng cách nhân các ma trận attention của các lớp liên tiếp, có cộng thêm ma trận đơn vị cho đường residual, để lần theo lượng thông tin từ mỗi token đầu vào chảy đến đầu ra. Đây vẫn chỉ là một heuristic: nếu bạn cần attribution, hãy dùng một phương pháp dựa trên gradient và kiểm chứng nó.

## Thăm dò biểu diễn bằng probe {#probing-representations}

Attribution nhìn vào đầu vào. **Probing** (thăm dò) nhìn vào các trạng thái ẩn. Hãy đóng băng mạng, thu thập activation $$h(x)$$ của một lớp trên một tập dữ liệu có gán nhãn cho một thuộc tính nào đó (từ loại, loại vật thể, chiếc máy ảnh đã chụp tấm ảnh), rồi huấn luyện một bộ phân loại nhỏ, thường là tuyến tính, để dự đoán thuộc tính đó từ $$h(x)$$. Accuracy cao nghĩa là thuộc tính đó **giải mã được bằng mô hình tuyến tính** (linearly decodable) từ lớp ấy. Linear probing cũng là cách chuẩn để đánh giá các encoder [[Self-Supervised Learning|self-supervised]] ([[Contrastive Learning]]).

Có hai điều cần lưu ý để kết luận rút ra từ probe không bị sai lệch.

- **Probe có thể tự làm hết việc.** Một probe phi tuyến mạnh có thể học được nhiệm vụ từ gần như bất kỳ biểu diễn giàu thông tin nào. Hewitt và Liang (2019) đề xuất **control task** (nhiệm vụ đối chứng): gán cho mỗi loại đầu vào một nhãn ngẫu nhiên rồi xem cùng probe đó học được tốt đến đâu. **Độ chọn lọc (selectivity)**, tức accuracy của probe trên nhiệm vụ thật trừ đi accuracy trên nhiệm vụ đối chứng, tách bạch điều biểu diễn thực sự mã hóa với điều probe tự học thuộc. Hãy ưu tiên probe tuyến tính và báo cáo selectivity hoặc một baseline với mạng ngẫu nhiên.
- **Giải mã được không có nghĩa là được dùng.** Một thuộc tính có thể hiện diện trong một lớp mà mô hình không hề dựa vào nó. Một probe thường dự đoán được nguồn dữ liệu (máy ảnh nào, bệnh viện nào, trang web nào) từ embedding của ảnh; đó là một dấu hiệu cảnh báo đáng biết ([[Distribution Shift]]), nhưng nó không chứng minh rằng bộ phân loại dùng thông tin về nguồn. Chỉ có **can thiệp** (intervention) mới cho thấy thông tin có được dùng hay không: loại bỏ hướng mà probe tìm ra khỏi các activation (chiếu nó ra ngoài) rồi kiểm tra xem dự đoán ở phía sau có thay đổi không.

### Khái niệm là những hướng {#concepts-as-directions}

Probe cho thấy một lớp của mạng có chứa một khái niệm. **TCAV** (Kim và cộng sự, 2018) hỏi câu tiếp theo: khái niệm đó đẩy đầu ra của mô hình lên hay xuống? Lấy khái niệm $$C$$ = "kết cấu sọc" và lớp $$k$$ = "ngựa vằn".

1. Thu thập các ảnh ví dụ cho khái niệm cùng các phản ví dụ ngẫu nhiên, và ghi lại activation của chúng ở lớp $$l$$.
2. Huấn luyện một bộ phân loại tuyến tính để tách hai nhóm. Vector vuông góc với biên quyết định của nó chỉ từ "không sọc" sang "sọc". Đó là **vector kích hoạt khái niệm** (concept activation vector) $$v_C$$.
3. Lấy một ảnh $$x$$ thuộc lớp đang xét và hỏi: nếu activation $$h_l$$ của nó dịch một chút theo hướng $$v_C$$, điểm số lớp $$f_k$$ sẽ tăng hay giảm? Tích vô hướng của gradient với $$v_C$$ trả lời câu này. Đó là đạo hàm theo hướng trong [[Partial Derivatives and Gradients]]:

$$
S_{C, k}(x) = \nabla_{h_l} f_k(x)^\top v_C .
$$

Nếu chỉ có hai activation, gradient $$(0.5, -0.2)$$ và $$v_C = (0.8, 0.6)$$ cho $$S = 0.5 \cdot 0.8 - 0.2 \cdot 0.6 = 0.28$$. Số này dương, nên với ảnh này, càng "sọc" thì điểm ngựa vằn càng cao.

**Điểm TCAV** là tỷ lệ các đầu vào thuộc lớp $$k$$ có $$S_{C, k}(x) > 0$$. Lặp lại với nhiều tập phản ví dụ ngẫu nhiên khác nhau sẽ cho ta một kiểm định ý nghĩa thống kê. Điểm hấp dẫn của cách này là lời giải thích được nói bằng ngôn ngữ của người dùng (những khái niệm mà một chuyên gia trong lĩnh vực sẽ gọi tên), chứ không phải bằng pixel.

## Diễn giải cơ chế {#mechanistic-interpretability}

Mechanistic interpretability (diễn giải cơ chế) nhắm tới việc tìm ra chính thuật toán, tức là dịch ngược mạng giống như dịch ngược một chương trình đã biên dịch. Phần lớn lĩnh vực này dựa trên vài ý tưởng chính.

**Đặc trưng là những hướng.** Giả thuyết đang được dùng là mạng biểu diễn các thuộc tính có ý nghĩa dưới dạng các hướng trong không gian activation (gọi là **giả thuyết biểu diễn tuyến tính**, linear representation hypothesis), và activation của một lớp xấp xỉ một tổng thưa của các hướng đặc trưng đang hoạt động.

**Chồng chập (superposition).** Một lớp có độ rộng $$d$$ dường như biểu diễn được nhiều đặc trưng hơn số chiều của nó. Điều này khả thi vì trong không gian nhiều chiều có số lượng hướng gần trực giao lớn theo hàm mũ: hai vector đơn vị ngẫu nhiên trong $$d = 512$$ chiều có độ tương đồng cosine với độ lệch chuẩn $$1/\sqrt{512} \approx 0.044$$. Nếu các đặc trưng thưa (mỗi lúc chỉ có ít đặc trưng hoạt động), việc xếp chúng vào các hướng gần trực giao chỉ gây ra rất ít nhiễu lẫn nhau (Elhage và cộng sự, "Toy Models of Superposition"). Cái giá phải trả là từng nơ-ron trở nên **đa nghĩa (polysemantic)**: một nơ-ron phản ứng với nhiều đặc trưng không liên quan đến nhau, nên xem xét từng nơ-ron riêng lẻ sẽ dễ gây hiểu lầm.

<figure class="nb-fig">
<img src="/assets/img/notebook/interpretability-polysemantic-neuron.jpg" alt="Ba ảnh vuông trực quan hóa đặc trưng, được tạo ra để kích thích một nơ-ron: ảnh thứ nhất đầy mặt mèo, ảnh thứ hai cho thấy thân xe cong và cửa kính của ô tô nhìn từ phía trước, ảnh thứ ba cho thấy chân và thân mèo đầy lông." width="640" loading="lazy">
<figcaption>Hình 4. Một nơ-ron đa nghĩa (đơn vị 4e:55 của InceptionV1). Mỗi ảnh được tổng hợp để kích thích mạnh nơ-ron này, và nơ-ron phản ứng với mặt mèo, đầu xe ô tô và chân mèo: ba đặc trưng không liên quan cùng chia nhau một nơ-ron, đúng như hiện tượng chồng chập dự đoán.
<span class="nb-credit">Nguồn: Olah và cộng sự (2020), <a href="https://distill.pub/2020/circuits/zoom-in/">Zoom In: An Introduction to Circuits</a>, Distill. CC BY 4.0.</span></figcaption>
</figure>

**Sparse autoencoder** (autoencoder thưa) giúp tách các đặc trưng ra khỏi trạng thái chồng chập. Huấn luyện một autoencoder trên activation của một lớp $$h \in \mathbb{R}^d$$, với một lớp ẩn rộng hơn nhiều, kích thước $$m \gg d$$, và một số hạng phạt độ thưa:

$$
f = \mathrm{ReLU}\big(W_e h + b_e\big), \qquad \hat h = W_d f + b_d ,
$$

$$
\mathcal{L} = \lVert h - \hat h \rVert_2^2 + \lambda \lVert f \rVert_1 .
$$

Các cột của $$W_d$$ được giữ ở chuẩn bằng 1; nếu không, mô hình có thể lách số hạng phạt bằng cách thu nhỏ $$f$$ và phóng to $$W_d$$. (Một số phiên bản mới hơn chỉ giữ lại $$k$$ phần tử lớn nhất của $$f$$ thay vì dùng số hạng phạt; Gao và cộng sự, 2024.) Mỗi cột của $$W_d$$ là một hướng đặc trưng ứng viên, còn $$f$$ cho biết đặc trưng nào đang hoạt động. Khi áp dụng cho mô hình ngôn ngữ (công trình "Towards Monosemanticity" của Anthropic và các nghiên cứu tiếp theo), nhiều đặc trưng học được dễ diễn giải hơn hẳn so với từng nơ-ron: mỗi đặc trưng phản ứng với một khái niệm duy nhất, dễ nhận ra, và việc tăng hay giảm một đặc trưng sẽ làm hành vi của mô hình thay đổi tương ứng.

**Mạch và patching.** Một **mạch (circuit)** là một đồ thị con gồm các đặc trưng và trọng số cùng thực hiện một hành vi; ví dụ kinh điển trong transformer là **induction head**, một cặp attention head hoàn thành một mẫu lặp lại "A B ... A" bằng "B". Nó giải thích phần lớn [[In-Context Learning|in-context learning]] ở các mô hình nhỏ; ở các mô hình lớn hơn, hiệu năng few-shot phụ thuộc chủ yếu vào những head khác, những head mã hóa chính nhiệm vụ cần làm (Yin và Steinhardt, 2025). Mạch được tìm ra và kiểm chứng bằng các can thiệp nhân quả: **activation patching** chạy mô hình trên một đầu vào sạch và một đầu vào bị làm hỏng, chép activation của một thành phần từ lần chạy sạch sang lần chạy bị hỏng, rồi đo xem hành vi đúng được khôi phục bao nhiêu. Thành phần nào mà khi patch vào khôi phục được câu trả lời thì có liên quan nhân quả.

Hướng nghiên cứu này phát triển mạnh nhất với mô hình ngôn ngữ và vẫn còn non trẻ: các đặc trưng mà sparse autoencoder tìm ra chưa giải thích được toàn bộ phép tính của mô hình, và các mạch hoàn chỉnh mới chỉ được biết cho những hành vi hẹp. **Attribution graph** (Lindsey và cộng sự, 2025) cho thấy đặc trưng nào tác động lên đặc trưng nào, xét từng prompt một, trong một mô hình ngôn ngữ đang được dùng thực tế; các tác giả cho biết họ rút ra được hiểu biết thỏa đáng với khoảng một phần tư số prompt đã thử. Còn nếu bạn chỉ cần một bộ phát hiện cho một thuộc tính nào đó, hãy bắt đầu bằng một linear probe thông thường: khi Kantamneni và cộng sự (2025) so sánh hai cách, đặc trưng của sparse autoencoder không tốt hơn một cách nhất quán.

## Dùng diễn giải mà không tự lừa mình {#using-interpretability-without-fooling-yourself}

Trong thực tế, các phương pháp này phát huy giá trị như công cụ debug nhiều hơn là như lời giải thích cho người dùng cuối. Dưới đây là một quy trình ngắn cho một bộ phân loại ảnh:

1. Tính attribution (IG hoặc Grad-CAM, hoặc heatmap attention với mô hình MIL) trên một mẫu gồm cả dự đoán đúng lẫn sai, lấy từ mọi nguồn dữ liệu.
2. Tìm những chỗ mô hình chú ý vào thứ không phải là vật thể: nền, watermark, chữ chèn lên ảnh, viền, vùng mờ, thước đo hay ký hiệu đánh dấu. Bất kỳ mẫu hình nào như vậy đều là một lối tắt (shortcut) cần điều tra bằng các phép kiểm tra metadata trong [[Data Quality]].
3. Với những mẫu hình quan trọng, so sánh heatmap một cách định lượng với chú thích của chuyên gia (hộp hoặc mặt nạ) trên một tập giữ riêng, thay vì nhìn bằng mắt trên vài ví dụ tự chọn.
4. Chạy phép kiểm tra ngẫu nhiên hóa một lần cho phương pháp bạn dùng.
5. Khi một giả thuyết xuất hiện ("mô hình dùng phần nền"), hãy kiểm chứng nó bằng can thiệp: che những vùng đó đi, hoặc loại bỏ hướng khái niệm, rồi đo mức thay đổi của dự đoán.

Và hãy phát biểu kết quả bằng ngôn ngữ của phương pháp: "những vùng này nhận attention cao" hay "hướng khái niệm này làm tăng điểm số", chứ không phải "mô hình quyết định bằng cách nhìn vào X".

Hãy thận trọng như vậy với cả lời tự giải thích của một mô hình ngôn ngữ: đó là đầu ra, không phải bản ghi lại phép tính bên trong ([[Reasoning and Chain-of-Thought]]). Khi Chen và cộng sự (2025) cài gợi ý vào prompt, các mô hình suy luận có dùng gợi ý, tính trung bình, chỉ nói ra điều đó trong 25% (Claude 3.7 Sonnet) và 39% (DeepSeek R1) số trường hợp.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Với điểm số tuyến tính $$f(x) = 2x_1 - 3x_2 + 1$$, hãy tính integrated gradients tại $$x = (1, 2)$$ với baseline $$x' = (0, 0)$$, rồi kiểm tra tính đầy đủ.</summary>

Với mô hình tuyến tính, $$\mathrm{IG}_i = w_i (x_i - x'_i)$$, nên $$\mathrm{IG} = (2 \cdot 1, -3 \cdot 2) = (2, -6)$$. Tổng của chúng là $$-4$$, và đúng là $$f(x) - f(x') = (2 - 6 + 1) - 1 = -4$$ ([Tính đầy đủ](#completeness)).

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

Không: giải mã được không có nghĩa là được dùng. Đây là một dấu hiệu cảnh báo nên theo dõi tiếp. Muốn chứng minh là có dùng, phải can thiệp: chiếu hướng ứng với máy ảnh ra khỏi các activation rồi xem dự đoán của bộ phân loại có thay đổi không ([Thăm dò biểu diễn bằng probe](#probing-representations)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao bản đồ attention của một transformer sâu không phải là lời giải thích đáng tin cho dự đoán của nó?</summary>

Sau lớp đầu tiên, mỗi vị trí đã chứa một hỗn hợp của nhiều token, nên trọng số trên vị trí $$j$$ là trọng số trên một hỗn hợp. Đầu ra còn phụ thuộc vào các vector value chứ không chỉ vào trọng số; hàng chục head cùng các MLP chia nhau phép tính; và những kiểu attention rất khác nhau vẫn có thể cho cùng một dự đoán. Nếu cần attribution, hãy dùng một phương pháp dựa trên gradient và kiểm chứng nó.

</details>

## Tìm hiểu thêm {#learn-more}

- Sundararajan, Taly và Yan, [Axiomatic Attribution for Deep Networks](https://arxiv.org/abs/1703.01365): integrated gradients và tiên đề về tính đầy đủ.
- Adebayo và cộng sự, [Sanity Checks for Saliency Maps](https://arxiv.org/abs/1810.03292).
- Selvaraju và cộng sự, [Grad-CAM](https://arxiv.org/abs/1610.02391).
- Jain và Wallace, [Attention is not Explanation](https://arxiv.org/abs/1902.10186).
- Hewitt và Liang, [Designing and Interpreting Probes with Control Tasks](https://arxiv.org/abs/1909.03368).
- Kim và cộng sự, [Interpretability Beyond Feature Attribution: TCAV](https://arxiv.org/abs/1711.11279).
- Elhage và cộng sự, [Toy Models of Superposition](https://arxiv.org/abs/2209.10652).
- Bricken và cộng sự, [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features), và Kantamneni và cộng sự, [Are Sparse Autoencoders Useful?](https://arxiv.org/abs/2502.16681): sparse autoencoder tìm được gì, và một phép so sánh với các baseline đơn giản.
- Lindsey và cộng sự, [On the Biology of a Large Language Model](https://transformer-circuits.pub/2025/attribution-graphs/biology.html): attribution graph trong thực tế, có một phần nói về giới hạn của chúng.
- Chen và cộng sự, [Reasoning Models Don't Always Say What They Think](https://arxiv.org/abs/2505.05410).
- Distill: [Feature Visualization](https://distill.pub/2017/feature-visualization/), [The Building Blocks of Interpretability](https://distill.pub/2018/building-blocks/) và [Zoom In: An Introduction to Circuits](https://distill.pub/2020/circuits/zoom-in/).
