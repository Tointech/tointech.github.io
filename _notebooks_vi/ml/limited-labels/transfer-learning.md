---
title: Transfer Learning
subtitle: "Học chuyển giao"
updated: 2027-01-01
order: 1
tags: [limited-labels, transfer]
aliases: [Fine-Tuning Pretrained Models, Linear Probing, Feature Extraction, Domain Adaptation Basics, Pretrained Models]
---
> **Vì sao quan trọng?** Hầu như không ai huấn luyện một mô hình thị giác hay ngôn ngữ từ trọng số ngẫu nhiên cho một bài toán chỉ có vài nghìn nhãn. Người ta bắt đầu từ một mạng đã được pretrain trên một tập dữ liệu lớn rồi điều chỉnh nó cho bài toán mới: hoặc đóng băng mạng và học một bộ phân loại trên các đặc trưng của nó, hoặc fine-tune một phần hay toàn bộ trọng số. Làm tốt việc này chủ yếu là chọn đúng vài thứ (đóng băng phần nào, dùng learning rate bao nhiêu, giữ đầu vào nhất quán với lúc pretrain ra sao). Làm sai thì có thể mất nhiều accuracy hơn bất kỳ thay đổi kiến trúc nào.

**Cần biết trước:** [[Overfitting and Generalization]] · [[Regularization]] · [[Initialization and Normalization]] · [[Vision Transformer]] · [[Contrastive Learning]] · [[Pretraining and Scaling Laws]] · [[Fine-Tuning and LoRA]]<br>**Đọc tiếp:** [[Self-Supervised Learning]] · [[Semi-Supervised Learning]] · [[Active Learning]] · [[Distribution Shift]] · [[Multiple Instance Learning]] · [[Object Detection]] · [[Image Segmentation]]
{: .nb-path}

## Dùng lại những gì một bài toán khác đã học {#reusing-what-another-task-learned}
Giả sử bạn cần xếp 3,000 ảnh sản phẩm đã gán nhãn vào 20 danh mục, hoặc phân loại tin nhắn khách hàng theo ý định từ 5,000 ví dụ có nhãn. Một ViT-B/16 có khoảng 86 triệu tham số. Nếu huấn luyện từ đầu trên 3,000 ảnh, nó sẽ học thuộc lòng chúng và tổng quát hóa kém ([[Overfitting and Generalization]]). Thế nhưng cùng mạng đó, nếu đã được pretrain trên hàng triệu ảnh thông thường, thì đã biết cách nhận ra cạnh, kết cấu bề mặt, các bộ phận của vật thể và đặc trưng của cả vật thể. Bài toán đích chỉ cần một cách *kết hợp* mới của các đặc trưng này, chứ không cần đặc trưng mới.

**Transfer learning** (học chuyển giao) biến ý tưởng này thành một khung làm việc rõ ràng. Một bài toán *nguồn* (source) có nhiều dữ liệu (phân loại có giám sát trên một tập dữ liệu lớn, [[Self-Supervised Learning|self-supervised learning]] kiểu [[Contrastive Learning|contrastive]] hoặc dự đoán phần bị che, dự đoán token tiếp theo cho [[Language Models]]) cho ra bộ tham số $$\phi_0$$. Bài toán *đích* (target) có một tập nhỏ có nhãn $$\{(x_i, y_i)\}_{i=1}^{n}$$. Ta viết mô hình gồm một backbone $$g_\phi$$ biến đầu vào thành một vector đặc trưng $$z = g_\phi(x) \in \mathbb{R}^{d}$$, theo sau là một head $$h_W(z) = W z + b$$ cho ra các logit đưa vào [[Softmax]]. Head của bài toán nguồn không dùng được (các lớp của nó không khớp), nên bài toán đích cần một head mới. Câu hỏi là nên làm gì với $$\phi$$.

## Vì sao đặc trưng đã pretrain chuyển giao được {#why-pretrained-features-transfer}

### Lớp đầu tổng quát, lớp cuối chuyên biệt {#general-early-specific-late}
Lớp đầu tiên của hầu hết mọi mạng xử lý ảnh, khi huấn luyện trên ảnh tự nhiên, đều học ra những bộ lọc giống nhau: cạnh theo các hướng, đốm màu, các mẫu giống bộ lọc Gabor. Chúng xuất hiện bất kể tập dữ liệu và hàm mất mát là gì, nên chúng mang tính *tổng quát*. Các lớp cuối thì buộc phải *chuyên biệt*: chúng tách đúng các lớp của bài toán nguồn.

Yosinski, Clune, Bengio và Lipson (2014) đã đo xem sự chuyển tiếp này xảy ra ở đâu. Họ chia các lớp của ImageNet thành hai nửa A và B, huấn luyện một CNN trên mỗi nửa, rồi dựng các mạng cho bài toán B có $$n$$ lớp đầu sao chép từ mạng A, phần còn lại huấn luyện lại. Các kết quả chính, với mạng 8 lớp đó:

- Khi các lớp sao chép bị **đóng băng**, kết quả trên B gần như không đổi nếu chỉ chép một hai lớp đầu, và giảm dần khi chép thêm nhiều lớp: đặc trưng càng sâu càng gắn chặt với A.
- Một phần sự sụt giảm ở các lớp giữa không do tính chuyên biệt mà do **đồng thích nghi mong manh (fragile co-adaptation)**: ngay cả khi đóng băng $$n$$ lớp đầu của chính mạng đã huấn luyện trên B rồi huấn luyện lại phần còn lại, kết quả vẫn giảm nếu điểm cắt nằm ở giữa. Lý do là các lớp kề nhau đã được tinh chỉnh để khớp với nhau, và nửa trên không học lại được phần việc của mình ở chỗ nối.
- Chuyển giao kém hơn khi A và B ít giống nhau (chia thành lớp vật thể nhân tạo và lớp vật thể tự nhiên).
- Khi các lớp sao chép được **fine-tune** thay vì đóng băng, mạng chuyển giao tổng quát hóa *tốt hơn* một chút so với mạng chỉ huấn luyện trên B, dù B có rất nhiều dữ liệu.

Bức tranh cần nhớ: các lớp đầu dùng lại được cho nhiều việc, các lớp sau càng lúc càng gắn với bài toán nguồn, và fine-tune lấy lại được phần lớn những gì bị mất khi đóng băng. Tính chuyên biệt bắt đầu ở lớp nào thì còn tùy kiến trúc, mục tiêu pretrain và khoảng cách giữa hai bài toán.

<figure class="nb-fig">
<img src="/assets/img/notebook/transfer-learning-yosinski-layers.svg" alt="Accuracy top-1, từ 0.54 đến 0.65, theo lớp n nơi mạng bị cắt và huấn luyện lại, từ 0 đến 7. Một đường ngang màu đen ở khoảng 0.625 là mạng gốc huấn luyện trên B. Đường tự chuyển giao có đóng băng (xanh đậm) chùng xuống khoảng 0.59 tại n = 5 rồi hồi lại ở n = 7, vùng tô ghi 'kết quả giảm do đồng thích nghi mong manh'. Đường chuyển giao từ A có đóng băng (đỏ) giảm đều xuống khoảng 0.54 tại n = 7, phần giảm thêm được tô và ghi 'kết quả giảm do tính chuyên biệt của biểu diễn'. Đường tự chuyển giao có fine-tune (xanh nhạt) nằm sát đường gốc ('fine-tune khôi phục các tương tác đồng thích nghi'), và đường chuyển giao có fine-tune (đỏ nhạt) nằm trên đường gốc ở khoảng 0.64 ('chuyển giao + fine-tune cải thiện tổng quát hóa')." width="600" loading="lazy">
<figcaption>Hình 1. Thí nghiệm của Yosinski và cộng sự: accuracy trên bài toán B khi chép n lớp đầu (từ một mạng huấn luyện trên chính B, màu xanh, hoặc trên bài toán A không trùng lớp, màu đỏ) rồi huấn luyện lại phần còn lại. Đường đậm giữ các lớp sao chép đóng băng, đường nhạt fine-tune chúng. Chỗ trũng của đường xanh ở các lớp giữa là do đồng thích nghi, phần giảm thêm của đường đỏ ở các lớp sâu là do tính chuyên biệt, còn chuyển giao từ A có fine-tune luôn nằm trên đường gốc ở mọi n.
<span class="nb-credit">Nguồn: Yosinski et al. (2014), <a href="https://arxiv.org/abs/1411.1792">How transferable are features in deep neural networks?</a>, Fig. 2 (bottom).</span></figcaption>
</figure>

### Điều gì làm một backbone chuyển giao tốt {#what-makes-a-backbone-good-to-transfer}
Đặc trưng chuyển giao tốt khi dữ liệu nguồn bao phủ được những biến thiên mà bài toán đích cần. Mô hình được pretrain trên dữ liệu nhiều hơn và đa dạng hơn thì chuyển giao tốt hơn, và mô hình lớn hơn thường cũng vậy. Kornblith, Shlens và Le (2019) so sánh 16 bộ phân loại ImageNet trên 12 tập dữ liệu đích và thấy rằng accuracy trên ImageNet dự đoán rất sát accuracy khi chuyển giao, cả với đặc trưng đóng băng (tương quan 0.99) lẫn sau khi fine-tune (0.96). Tuy vậy, với đặc trưng đóng băng, mối liên hệ này phụ thuộc vào cách huấn luyện: nhiều kỹ thuật chính quy hóa phổ biến làm accuracy trên ImageNet tăng nhẹ nhưng khiến đặc trưng chuyển giao kém hơn hẳn. Pretrain self-supervised và pretrain trên cặp ảnh–văn bản ([[CLIP]]) không ràng buộc đặc trưng vào một tập nhãn cố định, nên thường là điểm xuất phát tốt hơn khi các lớp đích khác xa các lớp nguồn.

## Đóng băng phần nào, huấn luyện phần nào {#what-to-freeze-and-what-to-train}
Hình 2 cho thấy các lựa chọn phổ biến cho một mạng gồm một lớp embedding, một chồng các block và một head.

<figure class="nb-fig">
<svg viewBox="0 0 600 320" width="600" role="img" aria-label="Những phần nào của một mạng đã pretrain được huấn luyện hay đóng băng trong từng cách chuyển giao">
<text class="ts tc" x="209" y="30">embedding</text>
<text class="ts tc" x="293" y="30">block đầu</text>
<text class="ts tc" x="377" y="30">block giữa</text>
<text class="ts tc" x="461" y="30">block cuối</text>
<text class="ts tc" x="545" y="30">head</text>
<text class="t" x="10" y="61">Linear probe</text>
<rect class="fm" x="170" y="44" width="78" height="26"/>
<rect class="fm" x="254" y="44" width="78" height="26"/>
<rect class="fm" x="338" y="44" width="78" height="26"/>
<rect class="fm" x="422" y="44" width="78" height="26"/>
<rect class="f2" x="506" y="44" width="78" height="26" fill-opacity="0.75"/>
<text class="t" x="10" y="95">Fine-tune một phần</text>
<rect class="fm" x="170" y="78" width="78" height="26"/>
<rect class="fm" x="254" y="78" width="78" height="26"/>
<rect class="f1" x="338" y="78" width="78" height="26" fill-opacity="0.75"/>
<rect class="f1" x="422" y="78" width="78" height="26" fill-opacity="0.75"/>
<rect class="f2" x="506" y="78" width="78" height="26" fill-opacity="0.75"/>
<text class="t" x="10" y="129">Fine-tune toàn bộ</text>
<rect class="f1" x="170" y="112" width="78" height="26" fill-opacity="0.75"/>
<rect class="f1" x="254" y="112" width="78" height="26" fill-opacity="0.75"/>
<rect class="f1" x="338" y="112" width="78" height="26" fill-opacity="0.75"/>
<rect class="f1" x="422" y="112" width="78" height="26" fill-opacity="0.75"/>
<rect class="f2" x="506" y="112" width="78" height="26" fill-opacity="0.75"/>
<text class="t" x="10" y="163">Full FT + LLRD</text>
<rect class="f1" x="170" y="146" width="78" height="26" fill-opacity="0.2"/>
<rect class="f1" x="254" y="146" width="78" height="26" fill-opacity="0.4"/>
<rect class="f1" x="338" y="146" width="78" height="26" fill-opacity="0.55"/>
<rect class="f1" x="422" y="146" width="78" height="26" fill-opacity="0.75"/>
<rect class="f2" x="506" y="146" width="78" height="26" fill-opacity="0.75"/>
<text class="t" x="10" y="197">LP-FT, bước 1</text>
<rect class="fm" x="170" y="180" width="78" height="26"/>
<rect class="fm" x="254" y="180" width="78" height="26"/>
<rect class="fm" x="338" y="180" width="78" height="26"/>
<rect class="fm" x="422" y="180" width="78" height="26"/>
<rect class="f2" x="506" y="180" width="78" height="26" fill-opacity="0.75"/>
<text class="t" x="10" y="231">LP-FT, bước 2</text>
<rect class="f1" x="170" y="214" width="78" height="26" fill-opacity="0.75"/>
<rect class="f1" x="254" y="214" width="78" height="26" fill-opacity="0.75"/>
<rect class="f1" x="338" y="214" width="78" height="26" fill-opacity="0.75"/>
<rect class="f1" x="422" y="214" width="78" height="26" fill-opacity="0.75"/>
<rect class="f1" x="506" y="214" width="78" height="26" fill-opacity="0.75"/>
<text class="t" x="10" y="265">LoRA / adapter</text>
<rect class="fm" x="170" y="248" width="78" height="26"/>
<rect class="f3" x="232" y="253" width="10" height="16" fill-opacity="0.85"/>
<rect class="fm" x="254" y="248" width="78" height="26"/>
<rect class="f3" x="316" y="253" width="10" height="16" fill-opacity="0.85"/>
<rect class="fm" x="338" y="248" width="78" height="26"/>
<rect class="f3" x="400" y="253" width="10" height="16" fill-opacity="0.85"/>
<rect class="fm" x="422" y="248" width="78" height="26"/>
<rect class="f3" x="484" y="253" width="10" height="16" fill-opacity="0.85"/>
<rect class="f2" x="506" y="248" width="78" height="26" fill-opacity="0.75"/>
<rect class="fm" x="10" y="296" width="14" height="14"/>
<text class="ts" x="29" y="307">đóng băng</text>
<rect class="f1" x="84.2" y="296" width="14" height="14" fill-opacity="0.75"/>
<text class="ts" x="103.2" y="307">huấn luyện</text>
<rect class="f1" x="164.60000000000002" y="296" width="14" height="14" fill-opacity="0.3"/>
<text class="ts" x="183.60000000000002" y="307">huấn luyện, LR nhỏ hơn</text>
<rect class="f2" x="319.40000000000003" y="296" width="14" height="14" fill-opacity="0.75"/>
<text class="ts" x="338.40000000000003" y="307">head mới</text>
<rect class="f3" x="406.0" y="296" width="14" height="14" fill-opacity="0.85"/>
<text class="ts" x="425.0" y="307">adapter nhỏ được huấn luyện</text>
</svg>
<figcaption>Hình 2. Các cách chuyển giao, từ rẻ nhất (trên cùng) đến linh hoạt nhất. Với một tập nhãn mới, head luôn là head mới. LLRD (layer-wise learning-rate decay) là giảm learning rate theo lớp: các lớp càng gần đầu vào thì learning rate càng nhỏ. LP-FT huấn luyện head trước trong khi đóng băng backbone, sau đó fine-tune toàn bộ, bắt đầu từ head đã học đó.</figcaption>
</figure>

### Trích xuất đặc trưng và linear probing {#feature-extraction-and-linear-probing}
Đóng băng $$\phi = \phi_0$$, tính $$z_i = g_{\phi_0}(x_i)$$ một lần cho mỗi ví dụ huấn luyện, rồi học một bộ phân loại tuyến tính trên các đặc trưng đã lưu sẵn:

$$
\min_{W, b} \; \frac{1}{n} \sum_{i=1}^{n} -\log \mathrm{softmax}(W z_i + b)_{y_i} \;+\; \frac{\lambda}{2} \lVert W \rVert_F^2 .
$$

Đây chính là [[Logistic Regression]] đa lớp trên đầu vào cố định: bài toán lồi, chạy nhanh, chỉ có một siêu tham số $$\lambda$$ cần chỉnh trên tập validation. Khi dùng cách này để *đo* chất lượng của biểu diễn, người ta gọi nó là **linear probe**. Một bộ phân loại [[k-Nearest Neighbors]] trên cùng các đặc trưng là lựa chọn thay thế phổ biến, không cần huấn luyện gì cả. Linear probing không điều chỉnh được đặc trưng, nên nó hụt hơi khi bài toán đích phụ thuộc vào những chi tiết mà đặc trưng đã pretrain bỏ qua (phân biệt tinh giữa các lớp trông rất giống nhau, một loại ảnh chụp khác hẳn). Điểm mạnh của nó: ít nguy cơ overfitting, chỉ tốn vài phút tính toán, và backbone được giữ nguyên.

### Fine-tune toàn bộ {#full-fine-tuning}
Khởi tạo $$\phi = \phi_0$$, khởi tạo $$W$$ ngẫu nhiên (hoặc bằng 0), rồi huấn luyện toàn bộ trên loss của bài toán đích với learning rate nhỏ. Khi có từ vài nghìn ví dụ trở lên và miền dữ liệu đích không quá gần miền nguồn, fine-tune toàn bộ thường là cách cho accuracy cao nhất. Cái giá là mỗi bước cần một lượt backward đầy đủ, và mỗi bài toán cần lưu một bản sao đầy đủ của trọng số.

### Fine-tune một phần {#partial-fine-tuning}
Đóng băng $$k$$ block đầu và huấn luyện phần còn lại. Cách này đi theo đúng bức tranh từ tổng quát đến chuyên biệt: giữ nguyên các lớp tổng quát, điều chỉnh các lớp chuyên biệt. Nó tiết kiệm bộ nhớ (phần bị đóng băng không cần gradient hay trạng thái optimizer, và không cần lưu activation bên dưới lớp thấp nhất được huấn luyện) và giảm overfitting. Rất ít dữ liệu thì đóng băng nhiều hơn; nhiều dữ liệu hơn hoặc miền đích ở xa thì đóng băng ít hơn. Một phiên bản mềm hơn của cùng ý tưởng là giảm learning rate theo lớp, được mô tả trong công thức thực hành bên dưới.

### LP-FT {#lp-ft}
Fine-tune toàn bộ bắt đầu với một backbone tốt và một head ngẫu nhiên. Kumar, Raghunathan, Jones, Ma và Liang (2022) nhận thấy cách này thường thắng linear probing trên phân phối đích, nhưng có thể *thua* linear probing trên các phân phối test đã bị dịch chuyển. Nguyên nhân là backbone bị thay đổi trong lúc head còn tệ, và nó chỉ thay đổi đối với kiểu đầu vào có trong tập huấn luyện.

**Một ví dụ rất nhỏ.** Đầu vào gồm hai số, $$x = (x_1, x_2)$$. Backbone tính một đặc trưng, $$b_1 x_1 + b_2 x_2$$, rồi head nhân nó với $$v$$. Đáp án đúng luôn là $$2(x_1 + x_2)$$. Pretrain đã tìm ra $$b_1 = b_2 = 1$$, nên đặc trưng vốn đã đúng và chỉ còn thiếu head $$v = 2$$. Giả sử mọi đầu vào huấn luyện đều là $$(1, 0)$$, với đáp án 2, còn một đầu vào test bị dịch chuyển là $$(0, 1)$$, đáp án cũng là 2. Cho head bắt đầu ở $$v = 0.5$$ và huấn luyện với các bước rất nhỏ:

| Cách làm | $$v$$ | $$b_1$$ | $$b_2$$ | dự đoán trên $$(1, 0)$$ | dự đoán trên $$(0, 1)$$ |
|---|---|---|---|---|---|
| linear probe (chỉ huấn luyện $$v$$) | 2 | 1 | 1 | 2 | 2 |
| fine-tune toàn bộ (huấn luyện tất cả) | 1.29 | 1.55 | 1 | 2.00 | 1.29 |

Cả hai cách đều khớp đầu vào huấn luyện. Fine-tune đạt được điều đó bằng cách thay đổi $$v$$ và $$b_1$$ cùng lúc. Nó không hề thay đổi $$b_2$$, vì $$x_2$$ luôn bằng 0 khi huấn luyện. Giờ head khớp với $$b_1$$ mới nhưng không còn khớp với $$b_2$$ cũ, nên đầu vào bị dịch chuyển nhận đáp án sai.

**Trường hợp tổng quát.** Lấy một backbone tuyến tính $$g_B(x) = Bx$$ với $$B \in \mathbb{R}^{k \times d}$$ và một head $$v \in \mathbb{R}^{k}$$. Dự đoán là $$f(x) = v^\top B x$$, huấn luyện với loss bình phương $$L = \frac{1}{2}\sum_i (v^\top B x_i - y_i)^2$$. Gradient theo $$B$$ là

$$
\nabla_B L = \sum_{i=1}^{n} (v^\top B x_i - y_i)\, v\, x_i^\top .
$$

Mỗi số hạng đều chứa một đầu vào huấn luyện $$x_i^\top$$. Vì vậy mỗi lần cập nhật chỉ thay đổi tác động của $$B$$ lên các đầu vào huấn luyện và các tổ hợp của chúng, tức tập các hướng gọi là không gian sinh $$S$$ của chúng ([[Span, Basis and Rank]]). Với một hướng $$u$$ trực giao với $$S$$, ta có $$\nabla_B L \, u = 0$$, và $$Bu$$ giữ nguyên giá trị đã pretrain, giống như $$b_2$$ ở trên. Quá trình huấn luyện khi đó diễn ra như trong ví dụ:

1. Head khởi đầu ngẫu nhiên nên các sai số $$v^\top B x_i - y_i$$ lớn, và $$B$$ thay đổi nhiều, nhưng chỉ dọc theo $$S$$.
2. Head và các đặc trưng bên trong $$S$$ thích nghi với nhau cho tới khi khớp dữ liệu huấn luyện.
3. Một đầu vào test bị dịch chuyển có một phần nằm ngoài $$S$$. Phần đó đi qua những đặc trưng chưa từng được cập nhật, rồi qua một head đã khớp với những đặc trưng *đã thay đổi*. Đặc trưng trong và ngoài $$S$$ không còn khớp nhau: đặc trưng đã pretrain bị **méo (distorted)**.

**Cách khắc phục.** Nếu head bắt đầu gần giá trị tốt nhất của nó đối với đặc trưng đã pretrain, sai số ngay từ đầu đã nhỏ và $$B$$ thay đổi ít hơn. Đó là **LP-FT**: trước tiên huấn luyện một linear probe với backbone đóng băng, sau đó fine-tune toàn bộ bắt đầu từ head đó, thường với learning rate nhỏ. Trong ví dụ trên, probe đã cho $$v = 2$$, sai số bằng 0, và fine-tune không thay đổi gì nữa.

Trong thí nghiệm của họ, tính trung bình, LP-FT tốt hơn cả hai cách kia, cả trong lẫn ngoài phân phối (Hình 3). Phân tích này dành cho mạng tuyến tính; với mạng sâu, nó là một quy tắc kinh nghiệm có nhiều bằng chứng ủng hộ, và LP-FT đủ rẻ để thử như một lựa chọn mặc định.

<figure class="nb-fig">
<img src="/assets/img/notebook/transfer-learning-lp-ft-accuracy.png" alt="Phía trên: các sơ đồ mạng nhỏ cho bước pretrain, (a) fine-tune với head khởi tạo ngẫu nhiên và backpropagation qua mọi lớp, (b) linear probing với đặc trưng đóng băng và backpropagation dừng ở head, và (c) LP-FT, trong đó head của probe được dùng để khởi tạo một lần fine-tune toàn bộ. Phía dưới: bảng accuracy trung bình trên 10 dịch chuyển phân phối. Trong phân phối: fine-tune 85.1%, linear probing 82.9%, LP-FT 85.7%. Ngoài phân phối: fine-tune 59.3%, linear probing 66.2%, LP-FT 68.9%." width="620" loading="lazy">
<figcaption>Hình 3. Ba cách huấn luyện một head mới trên đặc trưng đã pretrain, và accuracy trung bình của chúng trên 10 benchmark có dịch chuyển phân phối. Fine-tune từ head ngẫu nhiên thắng trong phân phối (85.1% so với 82.9%) nhưng thua ngoài phân phối (59.3% so với 66.2%), đúng như lập luận về sự méo đặc trưng dự đoán; LP-FT, bắt đầu fine-tune từ probe đã huấn luyện, tốt nhất ở cả hai hàng.
<span class="nb-credit">Nguồn: Kumar et al. (2022), <a href="https://arxiv.org/abs/2202.10054">Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

### Fine-tune tiết kiệm tham số {#parameter-efficient-fine-tuning}
Một cách trung gian là đóng băng backbone nhưng thêm vào bên trong nó một số ít tham số có thể huấn luyện: cập nhật hạng thấp (LoRA), adapter, prompt token hoặc prefix token. Các cách này đạt accuracy gần với fine-tune toàn bộ mà chỉ huấn luyện một phần nhỏ số tham số, và mỗi bài toán chỉ cần lưu một file nhỏ. Chi tiết, kể cả lý do vì sao hạng thấp là đủ và cách tính bộ nhớ, có trong bài [[Fine-Tuning and LoRA]].

## Linear probe so với fine-tune toàn bộ một ViT-B/16, bằng con số {#linear-probe-versus-full-fine-tune-of-a-vit-b16-in-numbers}
Lấy một ViT-B/16 (khoảng 86M tham số, độ rộng $$d = 768$$, 12 block) và một bài toán đích có $$n = 10{,}000$$ ảnh thuộc 10 lớp, kích thước 224×224 pixel. Mỗi ảnh thành $$14 \times 14 = 196$$ patch cộng thêm một token [CLS], tức $$T = 197$$ token ([[Vision Transformer]]).

**Chi phí forward cho mỗi ảnh.** Một FLOP là một phép cộng hoặc nhân hai số; một GFLOP là một tỉ phép như vậy. Các phép nhân ma trận tốn khoảng 2 FLOP cho mỗi tham số trên mỗi token ([[FLOPs and Memory of a Transformer]]); phần tính điểm attention và tổng có trọng số cộng thêm khoảng $$4 T^2 d$$ cho mỗi lớp:

$$
2 \times 86 \times 10^{6} \times 197 \approx 33.9 \text{ GFLOPs}, \qquad 12 \times 4 \times 197^2 \times 768 \approx 1.4 \text{ GFLOPs},
$$

tổng cộng khoảng 35 GFLOP cho một lượt forward.

**Linear probe.** Mỗi ảnh cần một lượt forward để lưu đặc trưng: $$10^4 \times 35 \times 10^9 \approx 3.5 \times 10^{14}$$ FLOP. Head có $$768 \times 10 + 10 = 7{,}690$$ tham số, và chi phí huấn luyện nó trên đặc trưng đã lưu là không đáng kể. Bộ nhớ chỉ cần chứa trọng số ở chế độ suy luận (khoảng 172 MB ở bf16, một định dạng số dùng 2 byte cho mỗi số).

**Fine-tune toàn bộ trong 20 epoch.** Một bước huấn luyện tốn khoảng 3 lượt forward (lượt backward tốn khoảng gấp đôi forward). Tổng cộng: $$10^4 \times 20 \times 3 \times 35 \times 10^9 \approx 2.1 \times 10^{16}$$ FLOP, gấp 60 lần linear probe. Trên một A100 (một GPU cho trung tâm dữ liệu, làm được tối đa khoảng 312 nghìn tỉ FLOP mỗi giây ở bf16), giả sử hiệu suất sử dụng 40%, việc này mất chừng 3 phút, so với vài giây để trích xuất đặc trưng. Khác biệt lớn hơn nằm ở bộ nhớ: với [[Mixed-Precision Training]] và [[Adam]], mỗi tham số tốn khoảng 16 byte, nên 86M tham số cần khoảng 1.4 GB cho trọng số, gradient và trạng thái optimizer, chưa kể activation của mọi lớp cho mọi ảnh trong batch.

**Số tham số trên mỗi ví dụ.** Fine-tune toàn bộ cập nhật 8,600 tham số cho mỗi ví dụ huấn luyện; probe thì chưa tới một. Đó là lý do probe hiếm khi overfitting, và cũng là lý do fine-tune trên dữ liệu nhỏ cần sự cẩn thận được mô tả ở phần sau. (Có một điểm trừ: lưu sẵn đặc trưng thì không dùng được tăng cường dữ liệu (data augmentation), trong khi fine-tune thì dùng được.)

Ở quy mô này cả hai cách đều rẻ. Phép so sánh trở nên quan trọng khi backbone có từ 1B tham số trở lên, khi có nhiều bài toán, hoặc khi bạn phải thử nhiều backbone ứng viên.

## Công thức thực hành cho fine-tune {#a-recipe-for-fine-tuning}

### Learning rate cho backbone {#learning-rates-for-the-backbone}
Trọng số đã pretrain vốn đã tốt; một learning rate hợp với huấn luyện từ đầu sẽ phá hỏng chúng chỉ trong vài trăm bước đầu tiên. Learning rate khi fine-tune thường nhỏ hơn lúc pretrain từ 10 đến 100 lần, và head mới thường được dùng learning rate lớn hơn backbone, vì nó bắt đầu từ con số không.

**Giảm learning rate theo lớp (layer-wise learning-rate decay, LLRD)** chia mức này thành nhiều bậc. Với $$L$$ block đánh số từ phía đầu vào, block $$l$$ nhận

$$
\eta_l = \eta \, \gamma^{\,L - l}, \qquad 0 < \gamma < 1 ,
$$

nghĩa là block trên cùng học với $$\eta$$, và mỗi block bên dưới nhỏ hơn block trên nó một hệ số $$\gamma$$. Với một ViT 12 block và $$\gamma = 0.75$$, block ở giữa (dưới đỉnh 6 block) nhận $$0.75^6 \approx 0.18\,\eta$$ và lớp embedding (dưới đỉnh 12 block) nhận $$0.75^{12} \approx 0.03\,\eta$$; với $$\gamma = 0.65$$ các con số này là $$0.075\,\eta$$ và $$0.006\,\eta$$. Giá trị khoảng 0.65 đến 0.75 là phổ biến khi fine-tune các ViT pretrain self-supervised. LLRD là phiên bản liên tục của "đóng băng các lớp đầu": lớp tổng quát thay đổi ít, lớp chuyên biệt thay đổi nhiều hơn. Hãy chỉnh $$\eta$$ và $$\gamma$$ trên tập validation ([[Hyperparameter Tuning]]).

### Warmup {#warmup}
Ở bước 0, head còn ngẫu nhiên nên gradient của nó lớn và nhiễu; ước lượng moment bậc hai của [[Adam]] cũng chỉ dựa trên rất ít bước. Một đoạn warmup tuyến tính ngắn (vài phần trăm thời gian huấn luyện) giúp những cập nhật đầu tiên này không làm hỏng backbone. LP-FT cũng giải quyết phần lớn vấn đề này nhờ bắt đầu từ một head đã huấn luyện.

### BatchNorm với batch nhỏ {#batchnorm-with-small-batches}
Các lớp [[Batch Normalization]] mang theo trung bình và phương sai tích lũy (running statistics) được ước lượng lúc pretrain với batch lớn. Fine-tune với batch 8 gặp hai vấn đề: thống kê batch tính từ 8 ví dụ rất nhiễu, và các trung bình tích lũy bị ghi đè bằng ước lượng từ một tập nhỏ, có thể không đại diện. Các cách khắc phục thường gặp:

- Để các lớp BatchNorm ở **chế độ eval** trong lúc fine-tune: dùng thống kê đã lưu từ lúc pretrain, có thể vẫn huấn luyện hệ số co giãn và dịch chuyển (affine). Đây là lựa chọn thông thường khi batch nhỏ và khi ảnh đích giống ảnh nguồn.
- Chỉ để chế độ train khi batch đủ lớn (vài chục ví dụ trở lên) và thống kê của dữ liệu đích thật sự khác, để việc ước lượng thống kê mới là đáng làm.
- Cộng dồn gradient (gradient accumulation) không giúp được: nó làm batch hiệu dụng của gradient lớn hơn, nhưng BatchNorm vẫn nhìn từng micro-batch riêng lẻ.

Layer normalization, loại mà Transformer dùng, chuẩn hóa từng ví dụ riêng và không có thống kê tích lũy, nên không gặp những vấn đề này.

### Đầu vào phải giống đầu vào lúc pretrain {#inputs-must-look-like-pretraining-inputs}
Đặc trưng chỉ có giá trị với đầu vào được xử lý đúng như lúc pretrain. Hãy dùng cùng cách chuẩn hóa theo từng kênh (một backbone chuẩn hóa theo ImageNet mà nhận pixel chưa chuẩn hóa trong $$[0, 1]$$ sẽ gặp đầu vào có thống kê nó chưa từng thấy), cùng thứ tự kênh màu (RGB hay BGR), cùng tokenizer với văn bản ([[Tokenization]]), và độ phân giải tương tự.

Dù vậy, thay đổi độ phân giải vẫn là chuyện thường gặp: fine-tune ở độ phân giải cao hơn thường có lợi. Một CNN nhận được ảnh với mọi kích thước. Một ViT thì giữ nguyên kích thước patch, nên lưới token thay đổi: ở 384×384 với patch 16 pixel, lưới có $$24 \times 24 = 576$$ patch thay vì $$14 \times 14 = 196$$. Mỗi position embedding đã học gắn với một ô của lưới ([[Positional Encoding]]), nên lưới $$14 \times 14$$ các embedding được sắp lại thành một ảnh và co giãn thành $$24 \times 24$$ bằng nội suy 2D (thường là bicubic); embedding của [CLS] giữ nguyên. Sau đó mô hình cần được fine-tune thêm một chút ở độ phân giải mới, với số token gấp khoảng $$577/197 \approx 2.9$$ lần và chi phí attention gấp $$8.6$$ lần.

### Catastrophic forgetting và chính quy hóa về phía trọng số đã pretrain {#catastrophic-forgetting-and-regularizing-toward-the-pretrained-weights}
Fine-tune trên một bài toán hẹp có thể xóa đi chính thứ làm cho backbone tổng quát: accuracy trên bài toán nguồn và độ bền vững trước dịch chuyển đều giảm khi trọng số trôi đi xa. Hiện tượng này gọi là **catastrophic forgetting** (quên thảm khốc). Nó quan trọng khi mô hình còn phải hoạt động tốt ngoài phạm vi dữ liệu fine-tune. Ba cách khắc phục rẻ:

- **Ít bước hơn, bước nhỏ hơn**: learning rate thấp hơn, LLRD, dừng sớm (early stopping), đóng băng một phần, các phương pháp tiết kiệm tham số.
- **L2-SP** (Li, Grandvalet và Davoine, 2018): thay weight decay thông thường, vốn kéo trọng số về 0, bằng một lực kéo về điểm xuất phát,

$$
\mathcal{L}(\phi, W) = \mathcal{L}_{\text{task}}(\phi, W) + \frac{\alpha}{2} \lVert \phi - \phi_0 \rVert^2 + \frac{\beta}{2} \lVert W \rVert^2 .
$$

Weight decay về 0 ([[Regularization]]) chủ động phá hủy thông tin đã pretrain; số hạng L2-SP chỉ cản trọng số đi xa khỏi nó. Head mới, vốn không có giá trị pretrain, vẫn dùng weight decay thông thường.
- **Nội suy trọng số**: lấy trung bình trọng số đã pretrain và trọng số đã fine-tune, $$\phi_\lambda = (1 - \lambda)\phi_0 + \lambda \phi_{\text{ft}}$$, rồi chọn $$\lambda$$ trên dữ liệu validation. Wortsman và cộng sự (2022, WiSE-FT) cho thấy với các mô hình zero-shot như CLIP, cách này có thể tăng độ bền vững trước dịch chuyển mà chỉ mất rất ít trên phân phối đích.

## Cần bao nhiêu dữ liệu, và khi nào không nên chuyển giao {#how-much-data-you-need-and-when-not-to-transfer}

### Đường cong học {#learning-curves}
Hãy vẽ accuracy trên bài toán đích theo số ví dụ có nhãn cho ba chiến lược (đây là một bức tranh minh họa, thường gặp chứ không phải lúc nào cũng đúng):

- Với vài chục đến vài trăm ví dụ mỗi lớp, **linear probe** rất khó bị đánh bại. Fine-tune có quá nhiều tham số tự do so với lượng tín hiệu, còn huấn luyện từ đầu thì thất bại.
- Với vài nghìn ví dụ, **fine-tune toàn bộ hoặc một phần** thường vượt qua probe, và vượt càng nhiều khi miền đích càng xa miền nguồn.
- Với tập dữ liệu đích rất lớn, khoảng cách giữa fine-tune và **huấn luyện từ đầu** thu hẹp lại. He, Girshick và Dollár (2019) đã huấn luyện các bộ phát hiện vật thể trên COCO (khoảng 118 nghìn ảnh) từ đầu và, khi có đủ số vòng lặp huấn luyện cùng một cách chuẩn hóa chạy được với batch nhỏ, đã bắt kịp các mô hình pretrain trên ImageNet; pretrain chủ yếu giúp hội tụ nhanh hơn. Kết quả ngang nhau này vẫn giữ được khi chỉ còn 10,000 ảnh huấn luyện, nhưng không còn đúng ở mức 3,500 ảnh: huấn luyện từ đầu chỉ đạt 9.3 AP, so với 16.0 AP khi có pretrain.

<figure class="nb-fig">
<img src="/assets/img/notebook/transfer-learning-pretraining-vs-scratch.svg" alt="AP bounding-box trên COCO, từ 0 đến 45, theo số vòng lặp huấn luyện, từ 0 đến 5.4 nhân 10 mũ 5, cho Mask R-CNN với backbone ResNet-50 FPN và GroupNorm, khởi tạo ngẫu nhiên (tím) và pretrain trên ImageNet (xám), với nhiều lịch learning rate khác nhau. Mỗi lịch có một bước nhảy AP tại chỗ learning rate giảm. Một đường dọc gần 1.8 nhân 10 mũ 5 đánh dấu lịch fine-tune thông thường, tại đó mô hình pretrain đạt khoảng 40 AP còn khởi tạo ngẫu nhiên khoảng 37. Với lịch dài hơn, khởi tạo ngẫu nhiên đạt khoảng 41 AP, bằng mô hình pretrain." width="480" loading="lazy">
<figcaption>Hình 4. Accuracy phát hiện vật thể trên toàn bộ tập huấn luyện COCO của một bộ phát hiện khởi tạo ngẫu nhiên (tím) và một bộ phát hiện pretrain trên ImageNet (xám), với các lịch learning rate dài dần; AP nhảy lên tại chỗ learning rate được giảm. Ở lịch fine-tune thông thường (đường dọc), pretrain dẫn trước rõ ràng; với số vòng lặp gấp khoảng ba lần, huấn luyện từ đầu bắt kịp.
<span class="nb-credit">Nguồn: He, Girshick &amp; Dollár (2019), <a href="https://arxiv.org/abs/1811.08883">Rethinking ImageNet Pre-training</a>, Fig. 1.</span></figcaption>
</figure>

Như vậy pretrain có giá trị nhất đúng vào lúc nhãn khan hiếm, và ít giá trị nhất khi tập dữ liệu đích lớn và bạn đủ sức huấn luyện lâu.

### Khi nào huấn luyện từ đầu thắng {#when-training-from-scratch-wins}
- Đầu vào không giống bất cứ thứ gì có lúc pretrain: spectrogram, các dải phổ của ảnh vệ tinh đa phổ, chuỗi thời gian từ cảm biến, độ phân giải khác hẳn. Khi đó các đặc trưng "tổng quát" ở lớp đầu có thể không còn áp dụng được.
- Tập dữ liệu đích đủ lớn để dữ liệu tự dạy ra đặc trưng.
- Ràng buộc kiến trúc loại trừ các backbone sẵn có (một mô hình tí hon cho vi điều khiển, số kênh đầu vào bất thường). Ngay cả khi đó, [[Knowledge Distillation]] từ một mô hình lớn đã pretrain vẫn có thể chuyển kiến thức của nó sang một mô hình nhỏ.

### Negative transfer {#negative-transfer}
Chuyển giao có thể gây hại: một mô hình đã pretrain có thể cho kết quả kém hơn một mô hình huấn luyện từ đầu trên cùng dữ liệu đích. Hiện tượng này gọi là **negative transfer** (chuyển giao âm). Nó xảy ra khi nguồn và đích khác nhau đến mức đặc trưng đã pretrain đẩy quá trình tối ưu theo một hướng vô ích, hoặc khi dữ liệu nguồn mang một độ chệch (một đặc trưng đi tắt, một tương quan giả) mà mô hình đích thừa hưởng. Khi hai miền khác nhau nhiều, hãy luôn so với một baseline huấn luyện từ đầu, và đánh giá trên dữ liệu phản ánh đúng lúc triển khai thực tế.

## Chọn một mô hình đã pretrain {#choosing-a-pretrained-model}
- **Cùng miền hay tổng quát.** Một backbone được pretrain trên dữ liệu thuộc miền đích (ảnh viễn thám, văn bản khoa học, mã nguồn) thường thắng một backbone tổng quát cùng kích thước, vì đặc trưng của nó đã mã hóa đúng những biến thiên cần thiết. Nhưng một backbone tổng quát lớn hơn nhiều hoặc được huấn luyện trên nhiều dữ liệu hơn nhiều vẫn có thể thắng. Câu trả lời đáng tin duy nhất là so sánh trên tập validation của chính bạn.
- **Kích thước.** Backbone lớn hơn thường chuyển giao tốt hơn và cần ít nhãn hơn để đạt cùng accuracy, nhưng tốn hơn khi fine-tune và khi phục vụ (serving). Nếu ngân sách triển khai đã cố định, hãy so sánh ở đúng ngân sách đó, hoặc fine-tune một mô hình lớn rồi distill nó sang một mô hình nhỏ hơn (knowledge distillation).
- **Mục tiêu pretrain.** Đặc trưng từ pretrain có giám sát gắn chặt với nhãn nguồn; đặc trưng self-supervised và ảnh–văn bản ([[CLIP]]) tổng quát hơn. Đặc trưng từ masked image modelling thường cần fine-tune mới phát huy hết sức, còn đặc trưng contrastive và ảnh–văn bản thường mạnh hơn khi dùng linear probe.
- **Sàng lọc nhiều ứng viên.** Linear probe (hoặc kNN trên đặc trưng đóng băng) là cách rẻ để xếp hạng các backbone ứng viên, nhưng thứ hạng khi fine-tune toàn bộ có thể khác. Hãy lọc danh sách ngắn bằng probe, rồi fine-tune hai ba ứng viên đứng đầu. Báo cáo phép so sánh với nhiều seed lặp lại ([[Experiments and Statistics]]).
- **Các chi tiết thực tế.** Độ phân giải và số kênh đầu vào, các hằng số chuẩn hóa, giấy phép (licence), và liệu dữ liệu pretrain có thể trùng với tập test của bạn hay không (một dạng rò rỉ dữ liệu; [[Data Quality]]).

## Liên hệ với domain adaptation và foundation model {#relation-to-domain-adaptation-and-foundation-models}
Transfer learning giả định có dữ liệu đích được gán nhãn. **Domain adaptation** (thích nghi miền) là bối cảnh liên quan, trong đó bài toán giữ nguyên nhưng phân phối đầu vào thay đổi, và miền đích có ít hoặc không có nhãn: một mô hình huấn luyện trên ảnh từ một máy ảnh phải chạy được trên ảnh từ máy khác, một mô hình phân tích cảm xúc huấn luyện trên đánh giá sản phẩm phải chạy được trên đánh giá phim. Các phương pháp của nó (importance weighting, căn chỉnh phân phối đặc trưng, test-time adaptation) được trình bày trong bài [[Distribution Shift]]. Trong thực tế, hai hướng này kết hợp với nhau: pretrain rộng, fine-tune trên miền nguồn có nhãn, rồi thích nghi sang miền đích bằng dữ liệu không nhãn của nó, thường dùng [[Semi-Supervised Learning]].

Các mô hình pretrain rất lớn, thường gọi là **foundation model** (mô hình nền tảng), đẩy chuyển giao đến giới hạn. [[CLIP]] phân loại được vào những lớp mới mà không cần huấn luyện gì trên bài toán đích (zero-shot), bằng cách biến tên lớp thành trọng số của bộ phân loại; thêm một linear probe hoặc fine-tune lên trên thường cải thiện thêm. [[Language Models]] được điều chỉnh bằng prompt ([[In-Context Learning and Prompting]]), fine-tune tiết kiệm tham số, hoặc fine-tune toàn bộ, theo thứ tự chi phí tăng dần và mức độ thay đổi hành vi tăng dần. Nấc thang vẫn giống như ở Hình 2: bắt đầu với lựa chọn rẻ nhất có khả năng hiệu quả (zero-shot, rồi linear probe), và chỉ đi xuống nấc tiếp theo khi accuracy trên tập validation cho thấy cần thiết.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Với layer-wise learning-rate decay $$\gamma = 0.7$$ và learning rate $$\eta$$ ở block trên cùng, các block nằm dưới block trên cùng một, hai và bốn bậc nhận learning rate bao nhiêu?</summary>

Block $$l$$ nhận $$\eta\,\gamma^{L-l}$$, nên block dưới một bậc nhận $$0.7\,\eta$$, dưới hai bậc nhận $$0.7^2 \eta = 0.49\,\eta$$, và dưới bốn bậc nhận $$0.7^4 \eta \approx 0.24\,\eta$$. Các lớp đầu, mang tính tổng quát, thay đổi ít; các lớp cuối, chuyên biệt, thay đổi nhiều hơn (xem [Learning rate](#learning-rates-for-the-backbone)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao fine-tune toàn bộ từ một head khởi tạo ngẫu nhiên có thể kém bền vững trước distribution shift hơn linear probe, và LP-FT thay đổi điều gì?</summary>

Head ngẫu nhiên làm phần dư lúc đầu rất lớn, nên backbone thay đổi nhiều, nhưng chỉ theo những hướng nằm trong không gian sinh (span) của các đầu vào huấn luyện. Đặc trưng ngoài không gian đó giữ nguyên giá trị đã pretrain trong khi head được khớp với các đặc trưng đã bị đổi, nên đầu vào bị dịch chuyển gặp phải những đặc trưng không nhất quán. LP-FT huấn luyện head trước trên đặc trưng đóng băng, nên fine-tune bắt đầu với phần dư nhỏ và ít làm méo đặc trưng hơn (xem [LP-FT](#lp-ft)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn fine-tune một ResNet có BatchNorm với batch size 8, và cộng dồn gradient qua 8 bước để có batch hiệu dụng 64. Làm vậy có giải quyết được vấn đề của BatchNorm không?</summary>

Không. Cộng dồn gradient làm batch lớn hơn với gradient, nhưng mỗi lớp BatchNorm vẫn tính thống kê trên từng micro-batch 8 ví dụ. Cách thường dùng là để BatchNorm ở chế độ eval và dùng thống kê đã lưu từ lúc pretrain (xem [BatchNorm với batch nhỏ](#batchnorm-with-small-batches)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một ViT-B/16 pretrain ở 224 x 224 được fine-tune ở 448 x 448. Lúc này nó xử lý bao nhiêu token, và cần làm gì với position embedding?</summary>

Lưới có $$448/16 = 28$$ patch mỗi cạnh, tức $$28^2 = 784$$ patch cộng [CLS], là 785 token thay vì 197: khoảng gấp 4 lần số token và gấp 16 lần chi phí attention. Lưới $$14 \times 14$$ position embedding đã học được sắp lại thành một ảnh rồi nội suy lên $$28 \times 28$$, embedding của [CLS] giữ nguyên, và mô hình được fine-tune ở độ phân giải mới (xem [Đầu vào phải giống đầu vào lúc pretrain](#inputs-must-look-like-pretraining-inputs)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn có khoảng 30 ảnh có nhãn cho mỗi lớp và một backbone pretrain mạnh. Nên thử cách nào trước, và vì sao?</summary>

Linear probe trên đặc trưng đóng băng. Với vài chục ví dụ mỗi lớp, fine-tune hàng triệu tham số sẽ overfit chút tín hiệu ít ỏi đó, còn probe chỉ khớp vài nghìn trọng số nên hiếm khi overfit. Chỉ chuyển sang fine-tune một phần hoặc toàn bộ khi accuracy trên tập validation cho thấy đặc trưng cần được điều chỉnh (xem [Đường cong học](#learning-curves)).

</details>

## Tìm hiểu thêm {#learn-more}
- [CS231n, Transfer Learning](https://cs231n.github.io/transfer-learning/): bài giảng ngắn về trích xuất đặc trưng so với fine-tune, và nên dùng cách nào tùy theo kích thước tập dữ liệu và mức độ giống nhau.
- [Yosinski et al., How transferable are features in deep neural networks?](https://arxiv.org/abs/1411.1792): các thí nghiệm chuyển giao từng lớp trên hai nửa của ImageNet.
- [Kumar et al., Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution](https://arxiv.org/abs/2202.10054): lập luận về sự méo đặc trưng và LP-FT.
- [He, Girshick and Dollár, Rethinking ImageNet Pre-training](https://arxiv.org/abs/1811.08883): khi nào huấn luyện từ đầu bắt kịp.
- [Dive into Deep Learning](https://d2l.ai/): mục "Fine-Tuning" trong chương Computer Vision, có kèm code.
- Li, Grandvalet và Davoine, "Explicit Inductive Bias for Transfer Learning with Convolutional Networks" (L2-SP), và Kornblith, Shlens và Le, "Do Better ImageNet Models Transfer Better?".
