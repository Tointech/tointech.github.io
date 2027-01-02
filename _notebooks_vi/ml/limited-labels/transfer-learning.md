---
title: Transfer Learning
subtitle: "Học chuyển giao"
updated: 2027-01-02
order: 1
tags: [limited-labels, transfer]
aliases: [Fine-Tuning Pretrained Models, Linear Probing, Feature Extraction, Domain Adaptation Basics, Pretrained Models]
---
> **Vì sao quan trọng?** Hầu như không ai huấn luyện một mô hình thị giác hay ngôn ngữ từ trọng số ngẫu nhiên cho một bài toán chỉ có vài nghìn nhãn. Người ta bắt đầu từ một mạng đã **pretrain**, tức đã được huấn luyện trước trên một tập dữ liệu lớn, rồi điều chỉnh nó cho bài toán mới. Hoặc họ giữ nguyên trọng số của mạng (**đóng băng** nó) và học một bộ phân loại nhỏ trên các đặc trưng mà mạng tính ra, hoặc họ huấn luyện tiếp một phần hay toàn bộ trọng số trên bài toán mới (**fine-tune**). Kết quả phụ thuộc chủ yếu vào vài lựa chọn: đóng băng phần nào, dùng learning rate bao nhiêu, và chuẩn bị đầu vào sao cho giống lúc pretrain. Chọn sai có thể phá hỏng chính những đặc trưng khiến mạng đã pretrain đáng dùng.

**Cần biết trước:** [[Overfitting and Generalization]] · [[Regularization]] · [[Initialization and Normalization]] · [[Vision Transformer]] · [[Contrastive Learning]] · [[Pretraining and Scaling Laws]] · [[Fine-Tuning and LoRA]]<br>**Đọc tiếp:** [[Self-Supervised Learning]] · [[Semi-Supervised Learning]] · [[Active Learning]] · [[Distribution Shift]] · [[Multiple Instance Learning]] · [[Object Detection]] · [[Image Segmentation]]
{: .nb-path}

## Dùng lại những gì một bài toán khác đã học {#reusing-what-another-task-learned}
Giả sử bạn cần xếp 3,000 ảnh sản phẩm đã gán nhãn vào 20 danh mục, hoặc phân loại tin nhắn khách hàng theo ý định từ 5,000 ví dụ có nhãn. Một mô hình ảnh thông dụng là ViT-B/16, tức một [[Vision Transformer]] cỡ "base", cắt ảnh thành các patch 16×16 pixel. Nó có khoảng 86 triệu tham số. Nếu huấn luyện **từ đầu**, tức từ trọng số ngẫu nhiên, trên 3,000 ảnh, thì mỗi ảnh ứng với gần 29,000 tham số. Nó sẽ học thuộc lòng các ảnh đó và làm kém trên ảnh mới ([[Overfitting and Generalization]]). Thế nhưng cùng mạng đó, nếu đã được pretrain trên hàng triệu ảnh thông thường, thì đã biết cách nhận ra cạnh, kết cấu bề mặt, các bộ phận của vật thể và đặc trưng của cả vật thể. Để phân biệt giày với đèn, bài toán phân loại sản phẩm chủ yếu cần một cách *kết hợp* mới của các đặc trưng này, chứ không cần đặc trưng mới.

Dùng lại một mạng theo cách này gọi là **transfer learning** (học chuyển giao). Ở đây có hai bài toán:

- Bài toán **nguồn** (source) có nhiều dữ liệu. Nó có thể là phân loại có nhãn, hoặc một bài toán không cần người gán nhãn ([[Self-Supervised Learning|self-supervised learning]]): ghép hai góc nhìn của cùng một ảnh (học [[Contrastive Learning|contrastive]]), dự đoán phần bị che của đầu vào, hoặc dự đoán token tiếp theo như [[Language Models]] vẫn làm.
- Bài toán **đích** (target) là bài toán bạn quan tâm. Nó có một tập nhỏ gồm $$n$$ ví dụ có nhãn, $$\{(x_i, y_i)\}_{i=1}^{n}$$, trong đó $$x_i$$ là một đầu vào và $$y_i$$ là nhãn của nó.

Mô hình có hai phần. **Backbone** $$g_\phi$$, với tham số $$\phi$$, biến đầu vào $$x$$ thành một vector đặc trưng $$z = g_\phi(x)$$ gồm $$d$$ con số ($$d = 768$$ với ViT-B/16). **Head** $$h_W(z) = W z + b$$ là một lớp tuyến tính, với ma trận trọng số $$W$$ và vector bias $$b$$. Nó cho mỗi lớp một điểm số (logit), và [[Softmax]] biến các điểm số thành xác suất. Huấn luyện trên bài toán nguồn cho ra tham số backbone $$\phi_0$$. Head của bài toán nguồn không dùng lại được, vì nó chấm điểm các lớp của bài toán nguồn chứ không phải 20 danh mục của bạn. Vì vậy bài toán đích cần một head mới, và câu hỏi còn lại là làm gì với $$\phi$$: giữ nguyên ở $$\phi_0$$, hay huấn luyện tiếp.

## Vì sao đặc trưng đã pretrain chuyển giao được {#why-pretrained-features-transfer}

### Lớp đầu tổng quát, lớp cuối chuyên biệt {#general-early-specific-late}
Lớp đầu tiên của hầu hết mọi mạng xử lý ảnh, khi huấn luyện trên ảnh tự nhiên, đều học ra những bộ lọc giống nhau: cạnh theo các hướng, đốm màu, và những mảng nhỏ gồm các sọc song song (gọi là mẫu Gabor). Chúng xuất hiện với những tập dữ liệu và hàm mất mát rất khác nhau, nên chúng mang tính *tổng quát*. Các lớp cuối thì buộc phải *chuyên biệt*, vì việc của chúng là tách đúng các lớp đối tượng của bài toán nguồn.

Yosinski, Clune, Bengio và Lipson (2014) đã đo xem sự chuyển tiếp này xảy ra ở đâu. ImageNet là một bộ ảnh có nhãn thuộc 1,000 lớp đối tượng. Họ chia các lớp đối tượng này thành hai nửa A và B, rồi huấn luyện trên mỗi nửa một CNN gồm 8 lớp. Sau đó họ dựng các mạng mới cho bài toán B: $$n$$ lớp đầu sao chép từ mạng A, còn các lớp phía trên bắt đầu từ trọng số ngẫu nhiên và được huấn luyện trên B. (Ở đây $$n$$ đếm số lớp của mạng, không phải số ví dụ.) Các kết quả chính:

- Khi các lớp sao chép bị **đóng băng**, accuracy trên B gần như không đổi nếu chỉ chép một hai lớp đầu, và giảm dần khi chép thêm nhiều lớp. Vậy đặc trưng ở lớp càng sâu thì càng gắn chặt với A.
- Một phần sự sụt giảm ở các lớp giữa có nguyên nhân khác. Các tác giả còn chép $$n$$ lớp đầu của một mạng đã huấn luyện trên chính B, đóng băng chúng rồi huấn luyện lại phần còn lại trên B. Các lớp này không có gì gắn với A, vậy mà accuracy vẫn giảm nếu điểm cắt nằm ở giữa. Lý do là các lớp kề nhau đã được huấn luyện cùng nhau và phụ thuộc vào nhau, nên các lớp mới phía trên không học lại được phần việc của mình khi các lớp dưới bị giữ cố định. Các tác giả gọi hiện tượng này là **đồng thích nghi mong manh (fragile co-adaptation)**.
- Accuracy giảm nhiều hơn khi A và B ít giống nhau. Trong thí nghiệm này, một nửa gồm các lớp vật thể nhân tạo, nửa kia gồm các lớp vật thể tự nhiên.
- Khi các lớp sao chép được **fine-tune** thay vì đóng băng, mạng chuyển giao *chính xác hơn* một chút trên ảnh mới so với mạng chỉ huấn luyện trên B (khoảng 0.64 so với 0.625 trong Hình 1), dù B có rất nhiều dữ liệu.

Tóm lại, các lớp đầu dùng lại được cho nhiều bài toán, các lớp sau càng lúc càng gắn với bài toán nguồn, và trong thí nghiệm này fine-tune lấy lại được mọi thứ đã mất khi đóng băng. Đặc trưng trở nên chuyên biệt từ lớp nào thì còn tùy kiến trúc, hàm mất mát dùng khi pretrain và mức độ khác nhau giữa hai bài toán.

<figure class="nb-fig">
<img src="/assets/img/notebook/transfer-learning-yosinski-layers.svg" alt="Accuracy top-1, từ 0.54 đến 0.65, theo lớp n nơi mạng bị cắt và huấn luyện lại, từ 0 đến 7. Một đường ngang màu đen ở khoảng 0.625 là mạng gốc huấn luyện trên B. Đường tự chuyển giao có đóng băng (xanh đậm) chùng xuống khoảng 0.59 tại n = 5 rồi hồi lại ở n = 7, vùng tô ghi 'kết quả giảm do đồng thích nghi mong manh'. Đường chuyển giao từ A có đóng băng (đỏ) giảm đều xuống khoảng 0.54 tại n = 7, phần giảm thêm được tô và ghi 'kết quả giảm do tính chuyên biệt của biểu diễn'. Đường tự chuyển giao có fine-tune (xanh nhạt) nằm sát đường gốc ('fine-tune khôi phục các tương tác đồng thích nghi'), và đường chuyển giao có fine-tune (đỏ nhạt) nằm trên đường gốc ở khoảng 0.64 ('chuyển giao + fine-tune cải thiện tổng quát hóa')." width="600" loading="lazy">
<figcaption>Hình 1. Thí nghiệm của Yosinski và cộng sự: accuracy trên bài toán B khi chép n lớp đầu (từ một mạng huấn luyện trên chính B, màu xanh, hoặc trên bài toán A không có lớp đối tượng nào chung với B, màu đỏ) rồi huấn luyện lại phần còn lại. Đường đen là một mạng huấn luyện trên B theo cách thông thường. Đường đậm giữ các lớp sao chép đóng băng, đường nhạt fine-tune chúng. Chỗ trũng của đường xanh ở các lớp giữa là do đồng thích nghi, phần giảm thêm của đường đỏ ở các lớp sâu là do tính chuyên biệt, còn chuyển giao từ A có fine-tune luôn nằm trên đường đen ở mọi n.
<span class="nb-credit">Nguồn: Yosinski et al. (2014), <a href="https://arxiv.org/abs/1411.1792">How transferable are features in deep neural networks?</a>, Fig. 2 (bottom).</span></figcaption>
</figure>

### Điều gì làm một backbone chuyển giao tốt {#what-makes-a-backbone-good-to-transfer}
Đặc trưng chuyển giao tốt khi dữ liệu nguồn đã chứa sẵn những khác biệt quan trọng với bài toán đích. Một mạng chưa bao giờ phải phân biệt các kiểu bề mặt thì ít có lý do để tính đặc trưng về bề mặt. Vì vậy, pretrain trên một tập dữ liệu lớn hơn và đa dạng hơn thường cho accuracy cao hơn trên bài toán đích. Mô hình lớn hơn thường cũng vậy. Kornblith, Shlens và Le (2019) so sánh 16 bộ phân loại ImageNet trên 12 tập dữ liệu đích và thấy rằng mạng càng chính xác trên ImageNet thì càng chính xác trên các tập dữ liệu đích. Hệ số tương quan (bằng 1 nghĩa là quan hệ thẳng hoàn hảo) là 0.99 với đặc trưng đóng băng và 0.96 sau khi fine-tune. Với đặc trưng đóng băng, điều này chỉ đúng khi các mạng được huấn luyện theo cùng một cách. Nhiều kỹ thuật chính quy hóa phổ biến làm accuracy trên ImageNet tăng nhẹ nhưng khiến đặc trưng đóng băng kém chính xác hơn hẳn trên các tập dữ liệu khác. Có hai kiểu pretrain không dùng một danh sách lớp cố định nào: self-supervised learning, và huấn luyện trên các cặp ảnh và chú thích ([[CLIP]]). Đặc trưng của chúng không bị định hình bởi một tập lớp cụ thể, nên thường là điểm xuất phát tốt hơn khi các lớp đích khác xa các lớp của ImageNet.

## Đóng băng phần nào, huấn luyện phần nào {#what-to-freeze-and-what-to-train}
Hình 2 cho thấy các lựa chọn phổ biến cho một Transformer, gồm một lớp embedding (biến đầu vào thành các vector), một chồng các block (12 block trong ViT-B/16) và một head. Các block "đầu" là những block gần đầu vào. Từng lựa chọn được giải thích bên dưới.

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
<figcaption>Hình 2. Các cách chuyển giao; linear probe ở trên cùng là cách rẻ nhất. Với một tập nhãn mới, head luôn là head mới. FT là viết tắt của fine-tuning, LP là viết tắt của linear probing. LLRD (layer-wise learning-rate decay) là giảm learning rate theo lớp: các lớp càng gần đầu vào thì learning rate càng nhỏ. LP-FT huấn luyện head trước trong khi đóng băng backbone, sau đó fine-tune toàn bộ, bắt đầu từ head đã học đó. LoRA và adapter thêm những phần nhỏ huấn luyện được vào một backbone đóng băng.</figcaption>
</figure>

### Trích xuất đặc trưng và linear probing {#feature-extraction-and-linear-probing}
Giữ backbone ở $$\phi = \phi_0$$, tính đặc trưng $$z_i = g_{\phi_0}(x_i)$$ một lần cho mỗi ví dụ huấn luyện rồi lưu lại. Sau đó học một bộ phân loại tuyến tính trên các đặc trưng đã lưu:

$$
\min_{W, b} \; \frac{1}{n} \sum_{i=1}^{n} -\log \mathrm{softmax}(W z_i + b)_{y_i} \;+\; \frac{\lambda}{2} \lVert W \rVert_F^2 .
$$

Phần thứ nhất là loss cross-entropy trung bình. $$\mathrm{softmax}(W z_i + b)_{y_i}$$ là xác suất mà head dành cho lớp đúng $$y_i$$, nên loss nhỏ khi xác suất này gần 1. Phần thứ hai là weight decay ([[Regularization]]): $$\lVert W \rVert_F^2$$ là tổng bình phương mọi phần tử của $$W$$, còn $$\lambda$$ quy định trọng số lớn bị phạt nặng đến đâu.

Đây chính là [[Logistic Regression]] với nhiều lớp, trên những đầu vào không bao giờ thay đổi. Loss này lồi nên không có cực tiểu địa phương xấu nào để mắc kẹt, và thứ duy nhất cần chỉnh kỹ trên tập validation là $$\lambda$$. Bộ phân loại này được gọi là **linear probe**, nhất là khi dùng để *đo* xem đặc trưng tốt đến đâu. Một cách đo phổ biến khác là bộ phân loại [[k-Nearest Neighbors]] trên cùng các đặc trưng, không cần huấn luyện gì cả.

Linear probing không thay đổi được đặc trưng. Vì vậy accuracy của nó bị giới hạn khi bài toán đích phụ thuộc vào những chi tiết mà đặc trưng đã pretrain bỏ qua. Điều này có thể xảy ra khi các lớp trông rất giống nhau, chẳng hạn hai loài chim sẻ, hoặc khi ảnh thuộc một loại khác, chẳng hạn ảnh nhiệt với một backbone huấn luyện trên ảnh chụp thông thường. Điểm mạnh của nó là hiếm khi overfit, mỗi ví dụ chỉ cần đi qua backbone một lần, và một backbone giữ nguyên có thể phục vụ nhiều bài toán.

### Fine-tune toàn bộ {#full-fine-tuning}
Cho backbone bắt đầu ở $$\phi = \phi_0$$ và head $$W$$ ở giá trị ngẫu nhiên (hoặc bằng 0), rồi huấn luyện toàn bộ trên loss của bài toán đích với learning rate nhỏ. Khi có từ vài nghìn ví dụ trở lên và đầu vào đích khác rõ rệt so với đầu vào nguồn, fine-tune toàn bộ thường là cách cho accuracy cao nhất. Nó tốn hơn linear probe: mỗi bước huấn luyện phải tính gradient cho cả mạng, và mỗi bài toán cần lưu riêng một bản sao đầy đủ của trọng số.

### Fine-tune một phần {#partial-fine-tuning}
Đóng băng $$k$$ block đầu và huấn luyện phần còn lại. Cách này đi theo đúng bức tranh từ tổng quát đến chuyên biệt: giữ nguyên các lớp tổng quát, điều chỉnh các lớp chuyên biệt. Ít trọng số được huấn luyện hơn cũng có nghĩa là ít overfitting hơn. Cách này còn tiết kiệm bộ nhớ: phần bị đóng băng không cần gradient hay trạng thái optimizer (các trung bình tích lũy mà [[Adam]] giữ cho mỗi trọng số được huấn luyện), và không cần lưu các kết quả trung gian (activation) bên dưới lớp thấp nhất được huấn luyện. Khi có rất ít dữ liệu, hãy đóng băng nhiều block hơn. Khi có nhiều dữ liệu hơn, hoặc đầu vào đích trông rất khác nguồn, hãy đóng băng ít hơn. Một phiên bản mềm hơn của cùng ý tưởng là giảm learning rate theo lớp, được mô tả trong công thức thực hành bên dưới.

### LP-FT {#lp-ft}
LP-FT nghĩa là "linear probing rồi fine-tuning". Nó khắc phục một điểm yếu của fine-tune toàn bộ, vốn bắt đầu với một backbone tốt nhưng một head ngẫu nhiên. Kumar, Raghunathan, Jones, Ma và Liang (2022) nhận thấy fine-tune toàn bộ thường thắng linear probing trên dữ liệu test cùng kiểu với dữ liệu huấn luyện (**trong phân phối**). Trên dữ liệu test thuộc kiểu khác (**ngoài phân phối**), chẳng hạn tranh phác họa khi ảnh huấn luyện là ảnh chụp, nó có thể *thua* linear probing. Nguyên nhân là backbone bị thay đổi trong lúc head còn tệ, và nó chỉ thay đổi đối với kiểu đầu vào có trong tập huấn luyện.

**Một ví dụ rất nhỏ.** Đầu vào gồm hai số, $$x = (x_1, x_2)$$. Backbone tính một đặc trưng, $$b_1 x_1 + b_2 x_2$$, rồi head nhân nó với $$v$$. Đáp án đúng luôn là $$2(x_1 + x_2)$$. Pretrain đã tìm ra $$b_1 = b_2 = 1$$, nên đặc trưng vốn đã đúng và chỉ còn thiếu head $$v = 2$$. Giả sử mọi đầu vào huấn luyện đều là $$(1, 0)$$, với đáp án 2, còn một đầu vào test bị dịch chuyển là $$(0, 1)$$, đáp án cũng là 2. Trên đầu vào huấn luyện, đặc trưng là $$b_1 \cdot 1 + b_2 \cdot 0 = b_1$$, nên dự đoán là $$v\,b_1$$. Cho head bắt đầu ở $$v = 0.5$$. Dự đoán là $$0.5 \cdot 1 = 0.5$$, quá thấp. Giờ ta giảm sai số bình phương bằng gradient descent với các bước rất nhỏ cho tới khi nó bằng 0:

| Cách làm | $$v$$ | $$b_1$$ | $$b_2$$ | dự đoán trên $$(1, 0)$$ | dự đoán trên $$(0, 1)$$ |
|---|---|---|---|---|---|
| linear probe (chỉ huấn luyện $$v$$) | 2 | 1 | 1 | 2 | 2 |
| fine-tune toàn bộ (huấn luyện tất cả) | 1.29 | 1.55 | 1 | 2.00 | 1.29 |

Cả hai cách đều khớp đầu vào huấn luyện. Fine-tune đạt được điều đó bằng cách tăng $$v$$ và $$b_1$$ cùng lúc cho tới khi $$1.29 \cdot 1.55 \approx 2$$. Nó không hề thay đổi $$b_2$$, vì $$x_2$$ luôn bằng 0 khi huấn luyện nên $$b_2$$ không ảnh hưởng gì đến sai số. Trên đầu vào bị dịch chuyển $$(0, 1)$$, đặc trưng là $$b_2 = 1$$, và dự đoán là $$1.29 \cdot 1 = 1.29$$ thay vì 2. Head khớp với $$b_1$$ mới nhưng không còn khớp với $$b_2$$ cũ.

**Trường hợp tổng quát.** Giờ cho đầu vào $$x$$ gồm $$d$$ con số, và backbone tính $$k$$ đặc trưng, mỗi đặc trưng là một tổng có trọng số của các con số đó. Trong ví dụ trên, $$d = 2$$ và $$k = 1$$. Viết dưới dạng ma trận, backbone là $$g_B(x) = Bx$$ với $$B \in \mathbb{R}^{k \times d}$$. Head $$v \in \mathbb{R}^{k}$$ có một trọng số cho mỗi đặc trưng, nên dự đoán là $$f(x) = v^\top B x$$. Với loss bình phương $$L = \frac{1}{2}\sum_i (v^\top B x_i - y_i)^2$$, gradient theo $$B$$ là

$$
\nabla_B L = \sum_{i=1}^{n} (v^\top B x_i - y_i)\, v\, x_i^\top .
$$

Mỗi số hạng là sai số trên một ví dụ (một con số), nhân với $$v$$, nhân với đầu vào huấn luyện $$x_i^\top$$. Vì vậy mỗi lần cập nhật chỉ thay đổi tác động của $$B$$ lên các đầu vào huấn luyện và các tổ hợp tuyến tính của chúng, một tập gọi là không gian sinh $$S$$ của chúng ([[Span, Basis and Rank]]). Lấy một hướng $$u$$ vuông góc với mọi đầu vào huấn luyện, tức $$x_i^\top u = 0$$ với mọi $$i$$. Khi đó mọi số hạng của $$\nabla_B L \, u$$ đều bằng 0, và $$Bu$$ giữ nguyên giá trị đã pretrain. Trong ví dụ, $$S$$ là hướng $$(1, 0)$$, $$u$$ là $$(0, 1)$$, và $$Bu$$ chính là $$b_2$$. Quá trình huấn luyện cũng gồm ba bước như ở đó:

1. Head khởi đầu ngẫu nhiên nên các sai số $$v^\top B x_i - y_i$$ lớn. Sai số lớn cho gradient lớn, nên $$B$$ thay đổi nhiều, nhưng chỉ ở tác động của nó lên $$S$$.
2. Head và các đặc trưng bên trong $$S$$ thích nghi với nhau cho tới khi khớp dữ liệu huấn luyện.
3. Một đầu vào test bị dịch chuyển có một phần nằm ngoài $$S$$. Phần đó đi qua những đặc trưng chưa từng được cập nhật, rồi qua một head đã khớp với những đặc trưng *đã thay đổi*. Đặc trưng trong và ngoài $$S$$ không còn khớp nhau: đặc trưng đã pretrain bị **méo (distorted)**.

**Cách khắc phục.** Nếu head bắt đầu gần giá trị tốt nhất của nó đối với đặc trưng đã pretrain, sai số ngay từ đầu đã nhỏ và $$B$$ thay đổi ít hơn. Đó là **LP-FT**: trước tiên huấn luyện một linear probe với backbone đóng băng, sau đó fine-tune toàn bộ bắt đầu từ head đó, thường với learning rate nhỏ. Trong ví dụ trên, probe đã cho $$v = 2$$, sai số bằng 0, và fine-tune không thay đổi gì nữa. Vì vậy đầu vào bị dịch chuyển vẫn nhận đáp án đúng là 2.

Trong thí nghiệm của Kumar và cộng sự, tính trung bình, LP-FT tốt hơn cả linear probing lẫn fine-tune toàn bộ, cả trong lẫn ngoài phân phối (Hình 3). Lập luận ở trên chỉ được chứng minh cho mạng tuyến tính như mạng này. Với mạng sâu, bằng chứng là từ thực nghiệm. Vì bước linear probe thêm vào tốn rất ít so với chính việc fine-tune, LP-FT là một lựa chọn mặc định hợp lý.

<figure class="nb-fig">
<img src="/assets/img/notebook/transfer-learning-lp-ft-accuracy.png" alt="Phía trên: các sơ đồ mạng nhỏ cho bước pretrain, (a) fine-tune với head khởi tạo ngẫu nhiên và backpropagation qua mọi lớp, (b) linear probing với đặc trưng đóng băng và backpropagation dừng ở head, và (c) LP-FT, trong đó head của probe được dùng để khởi tạo một lần fine-tune toàn bộ. Phía dưới: bảng accuracy trung bình trên 10 dịch chuyển phân phối. Trong phân phối: fine-tune 85.1%, linear probing 82.9%, LP-FT 85.7%. Ngoài phân phối: fine-tune 59.3%, linear probing 66.2%, LP-FT 68.9%." width="620" loading="lazy">
<figcaption>Hình 3. Ba cách huấn luyện một head mới trên đặc trưng đã pretrain, và accuracy trung bình của chúng trên 10 benchmark có dịch chuyển phân phối. Fine-tune từ head ngẫu nhiên thắng trong phân phối (85.1% so với 82.9%) nhưng thua ngoài phân phối (59.3% so với 66.2%), đúng như lập luận về sự méo đặc trưng dự đoán; LP-FT, bắt đầu fine-tune từ probe đã huấn luyện, tốt nhất ở cả hai hàng.
<span class="nb-credit">Nguồn: Kumar et al. (2022), <a href="https://arxiv.org/abs/2202.10054">Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

### Fine-tune tiết kiệm tham số {#parameter-efficient-fine-tuning}
Một cách trung gian là giữ trọng số đã pretrain đóng băng nhưng thêm vào mạng một số ít tham số huấn luyện được:

- **LoRA** cộng vào mỗi ma trận trọng số được chọn tích của hai ma trận mỏng, và chỉ huấn luyện hai ma trận đó.
- **Adapter** là những lớp nhỏ chèn thêm vào giữa các lớp đóng băng.
- **Prompt token hoặc prefix token** là những vector thêm vào, được học khi huấn luyện, đặt trước đầu vào.

Các cách này thường đạt accuracy gần với fine-tune toàn bộ mà chỉ huấn luyện một phần nhỏ số tham số, và mỗi bài toán chỉ cần lưu phần nhỏ đó. Bài [[Fine-Tuning and LoRA]] trình bày chi tiết, kể cả lý do vì sao những ma trận mỏng như vậy là đủ và tiết kiệm được bao nhiêu bộ nhớ.

## Linear probe so với fine-tune toàn bộ một ViT-B/16, bằng con số {#linear-probe-versus-full-fine-tune-of-a-vit-b16-in-numbers}
Lấy một ViT-B/16 (khoảng 86M tham số, độ rộng $$d = 768$$, 12 block) và một bài toán đích có $$n = 10{,}000$$ ảnh thuộc 10 lớp, kích thước 224×224 pixel. Với patch 16×16 pixel, mỗi cạnh có $$224/16 = 14$$ patch, tức $$14 \times 14 = 196$$ patch. Một token thêm vào, gọi là [CLS], gom thông tin về cả ảnh. Tổng cộng là $$T = 197$$ token ([[Vision Transformer]]).

**Chi phí forward cho mỗi ảnh.** Một FLOP là một phép cộng hoặc nhân hai số; một GFLOP là một tỉ phép như vậy. Khi nhân một token với các ma trận trọng số, mỗi tham số được dùng trong một phép nhân và một phép cộng, nên tốn khoảng 2 FLOP cho mỗi tham số trên mỗi token. Attention còn so mỗi token với mọi token khác. Mỗi điểm số trong $$T^2$$ điểm này tốn khoảng $$2d$$ FLOP, và việc cộng các value với trọng số là các điểm đó cũng tốn chừng ấy, tổng cộng $$4 T^2 d$$ cho mỗi block ([[FLOPs and Memory of a Transformer]]). Với 86M tham số, 197 token và 12 block:

$$
2 \times 86 \times 10^{6} \times 197 \approx 33.9 \text{ GFLOPs}, \qquad 12 \times 4 \times 197^2 \times 768 \approx 1.4 \text{ GFLOPs},
$$

tổng cộng khoảng 35 GFLOP cho một lượt forward.

**Linear probe.** Mỗi ảnh trong 10,000 ảnh cần một lượt forward để tính đặc trưng: $$10^4 \times 35 \times 10^9 = 3.5 \times 10^{14}$$ FLOP. Head có $$768 \times 10$$ trọng số và 10 bias, tổng cộng $$7{,}690$$ tham số. Huấn luyện nó trên đặc trưng đã lưu gần như không tốn gì so với phần trên. Bộ nhớ chỉ phải chứa gần như riêng trọng số: 86M con số ở bf16, một định dạng dùng 2 byte cho mỗi số, chiếm khoảng 172 MB.

**Fine-tune toàn bộ trong 20 epoch.** Một bước huấn luyện tốn khoảng 3 lượt forward (lượt backward tốn khoảng gấp đôi forward). Một epoch là một lượt đi qua cả 10,000 ảnh. Tổng cộng: $$10^4 \times 20 \times 3 \times 35 \times 10^9 = 2.1 \times 10^{16}$$ FLOP, gấp $$20 \times 3 = 60$$ lần linear probe. Một A100, loại GPU cho trung tâm dữ liệu, làm được tối đa khoảng 312 nghìn tỉ FLOP mỗi giây ở bf16. Giả sử nó đạt 40% mức đó, khoảng 125 nghìn tỉ. Khi đó fine-tune mất $$2.1 \times 10^{16} / (1.25 \times 10^{14}) \approx 170$$ giây, chừng 3 phút, còn tính đặc trưng cho probe mất khoảng 3 giây. Bộ nhớ cũng khác nhau nhiều. Với [[Mixed-Precision Training]] và [[Adam]], trọng số, gradient và trạng thái optimizer chiếm khoảng 16 byte cho mỗi tham số, nên 86M tham số cần khoảng 1.4 GB. Ngoài ra còn có activation của mọi lớp cho mọi ảnh trong batch.

**Số tham số trên mỗi ví dụ.** Fine-tune toàn bộ huấn luyện $$86{,}000{,}000 / 10{,}000 = 8{,}600$$ tham số cho mỗi ví dụ huấn luyện; probe chỉ huấn luyện $$7{,}690 / 10{,}000 \approx 0.77$$. Đó là lý do probe hiếm khi overfit, và cũng là lý do fine-tune trên dữ liệu nhỏ cần sự cẩn thận được mô tả ở phần sau. Ở đây probe có một nhược điểm. Lưu đặc trưng một lần nghĩa là mỗi ảnh luôn được nhìn ở đúng một dạng, nên không dùng được cắt ngẫu nhiên, lật ảnh và các kiểu tăng cường dữ liệu (data augmentation) khác. Fine-tune thì dùng được.

Ở quy mô này cả hai cách đều rẻ. Phép so sánh trở nên quan trọng khi backbone có từ một tỉ tham số trở lên, khi có nhiều bài toán, hoặc khi bạn phải thử nhiều backbone ứng viên.

## Công thức thực hành cho fine-tune {#a-recipe-for-fine-tuning}

### Learning rate cho backbone {#learning-rates-for-the-backbone}
Trọng số đã pretrain vốn đã tốt; một learning rate hợp với huấn luyện từ đầu có bước đi lớn đến mức sẽ nhanh chóng ghi đè lên chúng. Learning rate khi fine-tune thường nhỏ hơn lúc pretrain từ 10 đến 100 lần, và head mới thường được dùng learning rate lớn hơn backbone, vì nó bắt đầu từ con số không.

**Giảm learning rate theo lớp (layer-wise learning-rate decay, LLRD)** đi xa hơn và cho mỗi block một learning rate riêng, block càng gần đầu vào thì learning rate càng nhỏ. Gọi learning rate của block trên cùng là $$\eta$$, đánh số $$L$$ block từ phía đầu vào, và chọn một hệ số giảm $$\gamma$$ giữa 0 và 1. Block $$l$$ nằm dưới block trên cùng $$L - l$$ bậc và nhận

$$
\eta_l = \eta \, \gamma^{\,L - l}, \qquad 0 < \gamma < 1 ,
$$

nghĩa là cứ đi xuống một block thì learning rate lại được nhân với $$\gamma$$ một lần. Với một ViT 12 block và $$\gamma = 0.75$$, block ở giữa (dưới đỉnh 6 block) nhận $$0.75^6 \approx 0.18\,\eta$$ và lớp embedding (dưới đỉnh 12 block) nhận $$0.75^{12} \approx 0.03\,\eta$$; với $$\gamma = 0.65$$ các con số này là $$0.075\,\eta$$ và $$0.006\,\eta$$. Giá trị khoảng 0.65 đến 0.75 là phổ biến khi fine-tune các ViT pretrain self-supervised. LLRD là phiên bản từ từ của "đóng băng các lớp đầu": các lớp tổng quát gần đầu vào thay đổi ít, các lớp chuyên biệt gần đầu ra thay đổi nhiều hơn. Hãy chỉnh $$\eta$$ và $$\gamma$$ trên tập validation ([[Hyperparameter Tuning]]).

### Warmup {#warmup}
Ở bước đầu tiên, head còn ngẫu nhiên nên sai số và gradient đều lớn. Ngoài ra, [[Adam]] chia mỗi bước cho một ước lượng tích lũy về độ lớn thường gặp của gradient, và lúc đầu ước lượng này chỉ dựa trên rất ít bước nên không đáng tin. **Warmup** nghĩa là tăng learning rate theo đường thẳng từ gần 0 lên giá trị đầy đủ trong vài phần trăm đầu của quá trình huấn luyện. Nhờ đó, những cập nhật đầu tiên không đáng tin ấy quá nhỏ để làm hỏng backbone. LP-FT cũng giải quyết phần lớn vấn đề này nhờ bắt đầu từ một head đã huấn luyện.

### BatchNorm với batch nhỏ {#batchnorm-with-small-batches}
Các lớp [[Batch Normalization]] dịch chuyển và co giãn mỗi đặc trưng bằng một trung bình và một phương sai. Khi huấn luyện, chúng được tính từ batch hiện tại. Lớp này còn giữ các giá trị tích lũy của chúng (running statistics) để dùng lúc test. Trong một mạng đã pretrain, các giá trị tích lũy này đến từ lúc pretrain, thường với batch lớn. Fine-tune với batch 8 gặp hai vấn đề. Trung bình trên 8 ví dụ thay đổi nhiều từ batch này sang batch khác, và các giá trị đã lưu dần bị ghi đè bằng những ước lượng kém này. Nên làm gì:

- Để các lớp BatchNorm ở **chế độ eval** trong lúc fine-tune. Khi đó chúng dùng các giá trị đã lưu từ lúc pretrain và không thay đổi các giá trị này. Hệ số co giãn và dịch chuyển mà chính lớp đó học thì vẫn có thể huấn luyện. Đây là lựa chọn thông thường khi batch nhỏ và khi ảnh đích giống ảnh nguồn.
- Chỉ để chế độ train khi batch đủ lớn (vài chục ví dụ trở lên) và trung bình, phương sai của dữ liệu đích thật sự khác các giá trị đã lưu, để việc ước lượng lại là đáng làm.
- Đừng trông vào việc cộng dồn gradient (gradient accumulation), tức cộng gradient của nhiều batch nhỏ (micro-batch) trước mỗi lần cập nhật trọng số. Nó cho gradient của một batch lớn hơn, nhưng BatchNorm vẫn tính trung bình và phương sai trên từng micro-batch riêng lẻ.

Layer normalization, loại mà Transformer dùng, chuẩn hóa từng ví dụ riêng và không giữ giá trị tích lũy nào, nên không gặp cả hai vấn đề này.

### Đầu vào phải giống đầu vào lúc pretrain {#inputs-must-look-like-pretraining-inputs}
Trọng số đã pretrain được khớp với những đầu vào chuẩn bị theo một cách nhất định, nên đầu vào của bài toán đích cũng phải được chuẩn bị đúng cách đó:

- **Cùng cách chuẩn hóa.** Các mô hình ảnh thường trừ mỗi kênh màu đi một trung bình cố định rồi chia cho một độ lệch chuẩn cố định. Một backbone huấn luyện trên các giá trị như vậy mà lại nhận pixel thô trong khoảng 0 đến 1 sẽ gặp những con số nằm trong một khoảng nó chưa từng thấy.
- **Cùng thứ tự kênh màu.** Có thư viện lưu theo thứ tự đỏ, lục, lam (RGB), có thư viện lưu lam, lục, đỏ (BGR). Nhầm lẫn không gây ra lỗi nào, chỉ làm đặc trưng kém đi.
- **Cùng tokenizer** với văn bản, vì mô hình đã học một vector cho mỗi số hiệu token ([[Tokenization]]).
- **Độ phân giải tương tự**, để vật thể xuất hiện ở cỡ gần với cỡ mà các bộ lọc đã quen.

Dù vậy, người ta vẫn thường fine-tune ở độ phân giải cao hơn lúc pretrain, vì khi đó các chi tiết nhỏ hiện rõ hơn và accuracy thường tăng. Một CNN nhận được ảnh với mọi kích thước. Một ViT thì giữ nguyên kích thước patch, nên lưới token thay đổi: ở 384×384 với patch 16 pixel, lưới có $$24 \times 24 = 576$$ patch thay vì $$14 \times 14 = 196$$. Một ViT học cho mỗi ô của lưới một position embedding, tức một vector nói rằng "tôi ở đây" ([[Positional Encoding]]), và giờ số ô nhiều hơn số embedding. Cách giải quyết là coi lưới $$14 \times 14$$ các embedding như một ảnh nhỏ và phóng nó lên $$24 \times 24$$, giống như phóng to một bức ảnh: mỗi giá trị mới được tính từ các giá trị cũ quanh nó (thường bằng nội suy bicubic). Token [CLS] không có chỗ trong lưới nên giữ nguyên embedding của nó. Sau đó mô hình cần được fine-tune thêm một chút ở độ phân giải mới. Tính cả [CLS] thì có 577 token thay vì 197, gấp khoảng $$577/197 \approx 2.9$$ lần. Chi phí so mọi cặp token trong attention tăng theo bình phương, tức $$2.9^2 \approx 8.6$$ lần.

### Catastrophic forgetting và chính quy hóa về phía trọng số đã pretrain {#catastrophic-forgetting-and-regularizing-toward-the-pretrained-weights}
Khi fine-tune đưa trọng số đi xa khỏi giá trị đã pretrain, mô hình có thể kém đi trên bài toán nguồn và trên những đầu vào không giống dữ liệu fine-tune. Hiện tượng này gọi là **catastrophic forgetting** (quên thảm khốc). Nó không quan trọng nếu mô hình chỉ gặp những đầu vào giống dữ liệu fine-tune. Nó quan trọng nếu mô hình còn phải xử lý những đầu vào khác. Ba cách khắc phục rẻ:

- **Ít bước hơn, bước nhỏ hơn**: learning rate thấp hơn, LLRD, dừng sớm (early stopping), đóng băng một phần và các phương pháp tiết kiệm tham số đều giữ trọng số gần điểm xuất phát hơn.
- **L2-SP** (Li, Grandvalet và Davoine, 2018; SP là viết tắt của "starting point", điểm xuất phát): weight decay thông thường kéo trọng số về 0. Với backbone, hãy thay nó bằng một lực kéo về trọng số đã pretrain $$\phi_0$$. Loss cần cực tiểu hóa khi đó là

$$
\mathcal{L}(\phi, W) = \mathcal{L}_{\text{task}}(\phi, W) + \frac{\alpha}{2} \lVert \phi - \phi_0 \rVert^2 + \frac{\beta}{2} \lVert W \rVert^2 .
$$

$$\mathcal{L}_{\text{task}}$$ là loss thông thường trên các ví dụ đích, còn $$\alpha$$ và $$\beta$$ quy định độ mạnh của hai số hạng phạt. Số hạng phạt thứ nhất bằng 0 tại $$\phi = \phi_0$$ và tăng theo khoảng cách tới đó. Weight decay thông thường ([[Regularization]]) sẽ làm trọng số đã pretrain co lại ngay cả ở những chỗ mà bài toán không có lý do gì để thay đổi chúng. Head mới không có giá trị pretrain, nên vẫn dùng weight decay thông thường.
- **Nội suy trọng số**: lấy trung bình trọng số đã pretrain và trọng số đã fine-tune, $$\phi_\lambda = (1 - \lambda)\phi_0 + \lambda \phi_{\text{ft}}$$, rồi chọn $$\lambda$$ trên dữ liệu validation. Ở đây $$\lambda$$ là tỉ lệ pha trộn, không phải độ mạnh của weight decay dùng ở trên: $$\lambda = 0$$ cho trọng số đã pretrain, $$\lambda = 1$$ cho trọng số đã fine-tune $$\phi_{\text{ft}}$$. Wortsman và cộng sự (2022) gọi phương pháp này là WiSE-FT. Họ thử nó trên các mô hình như [[CLIP]], vốn phân loại được ảnh trước khi fine-tune. Trọng số lấy trung bình có thể chính xác hơn trọng số đã fine-tune trên dữ liệu test bị dịch chuyển, mà chỉ mất rất ít trên dữ liệu test giống dữ liệu huấn luyện.

## Cần bao nhiêu dữ liệu, và khi nào không nên chuyển giao {#how-much-data-you-need-and-when-not-to-transfer}

### Đường cong học {#learning-curves}
Một **đường cong học** (learning curve) cho thấy accuracy trên bài toán đích khi số ví dụ có nhãn tăng dần. Hãy so sánh ba chiến lược: linear probe, fine-tune và huấn luyện từ đầu. Cách nào thắng thì còn tùy lượng dữ liệu. Các khoảng dưới đây là thường gặp, không phải ranh giới chính xác:

- Với vài chục đến vài trăm ví dụ mỗi lớp, **linear probe** rất khó bị đánh bại. Fine-tune huấn luyện quá nhiều tham số so với số ví dụ ít ỏi đó nên overfit. Huấn luyện từ đầu còn tệ hơn, vì chính các đặc trưng cũng phải học từ số ví dụ ít ỏi ấy.
- Với vài nghìn ví dụ mỗi lớp, **fine-tune toàn bộ hoặc một phần** thường vượt qua probe. Mức vượt càng lớn khi đầu vào đích càng khác đầu vào nguồn, vì khi đó đặc trưng đóng băng càng kém phù hợp.
- Với tập dữ liệu đích rất lớn, khoảng cách giữa fine-tune và **huấn luyện từ đầu** thu hẹp lại. He, Girshick và Dollár (2019) đã cho thấy điều này với phát hiện vật thể, tức bài toán tìm mọi vật thể trong ảnh và vẽ một khung quanh mỗi vật. Họ dùng COCO, một tập ảnh đời thường với khoảng 118,000 ảnh huấn luyện. Các bộ phát hiện huấn luyện từ đầu bắt kịp các bộ pretrain trên ImageNet, với hai điều kiện: đủ số bước huấn luyện, và một lớp chuẩn hóa chạy được với batch nhỏ. Pretrain chủ yếu giúp huấn luyện nhanh hơn. Kết quả ngang nhau này vẫn giữ được khi chỉ còn 10,000 ảnh huấn luyện, nhưng không còn đúng với 3,500 ảnh. Khi đó huấn luyện từ đầu chỉ đạt AP 9.3, so với 16.0 khi có pretrain. AP (average precision) là điểm số thông dụng cho bộ phát hiện vật thể; nó đi từ 0 đến 100 và càng cao càng tốt ([[Object Detection]]).

<figure class="nb-fig">
<img src="/assets/img/notebook/transfer-learning-pretraining-vs-scratch.svg" alt="AP bounding-box trên COCO, từ 0 đến 45, theo số vòng lặp huấn luyện, từ 0 đến 5.4 nhân 10 mũ 5, cho Mask R-CNN với backbone ResNet-50 FPN và GroupNorm, khởi tạo ngẫu nhiên (tím) và pretrain trên ImageNet (xám), với nhiều lịch learning rate khác nhau. Mỗi lịch có một bước nhảy AP tại chỗ learning rate giảm. Một đường dọc gần 1.8 nhân 10 mũ 5 đánh dấu lịch fine-tune thông thường, tại đó mô hình pretrain đạt khoảng 40 AP còn khởi tạo ngẫu nhiên khoảng 37. Với lịch dài hơn, khởi tạo ngẫu nhiên đạt khoảng 41 AP, bằng mô hình pretrain." width="480" loading="lazy">
<figcaption>Hình 4. Độ chính xác phát hiện vật thể (AP, trục dọc) trong lúc huấn luyện trên toàn bộ tập huấn luyện COCO của một bộ phát hiện khởi tạo ngẫu nhiên (tím) và một bộ phát hiện pretrain trên ImageNet (xám), với các lịch learning rate dài dần; AP nhảy lên tại chỗ learning rate được giảm. Ở lịch fine-tune thông thường (đường dọc), pretrain dẫn trước, khoảng 40 AP so với 37; với số vòng lặp gấp khoảng ba lần, huấn luyện từ đầu bắt kịp.
<span class="nb-credit">Nguồn: He, Girshick &amp; Dollár (2019), <a href="https://arxiv.org/abs/1811.08883">Rethinking ImageNet Pre-training</a>, Fig. 1.</span></figcaption>
</figure>

Như vậy pretrain có giá trị nhất đúng vào lúc nhãn khan hiếm, và ít giá trị nhất khi tập dữ liệu đích lớn và bạn đủ sức huấn luyện lâu.

### Khi nào huấn luyện từ đầu thắng {#when-training-from-scratch-wins}
- Đầu vào không giống bất cứ thứ gì có lúc pretrain. Ví dụ là spectrogram (ảnh cho thấy các tần số của âm thanh theo thời gian), ảnh vệ tinh có dải hồng ngoại và các dải khác ngoài đỏ, lục, lam, hay số đo của cảm biến theo thời gian. Khi đó ngay cả các đặc trưng "tổng quát" ở lớp đầu, như cạnh và đốm màu, cũng có thể ít có ích.
- Tập dữ liệu đích đủ lớn để dữ liệu tự dạy ra đặc trưng.
- Không có backbone đã pretrain nào đáp ứng ràng buộc của bạn, chẳng hạn vì mô hình phải thật nhỏ để chạy trên vi điều khiển. Ngay cả khi đó vẫn còn một cách khác để tận dụng pretrain: [[Knowledge Distillation]] huấn luyện mô hình nhỏ bắt chước đầu ra của một mô hình lớn đã pretrain.

### Negative transfer {#negative-transfer}
Chuyển giao có thể gây hại: một mô hình đã pretrain có thể cho kết quả kém hơn một mô hình huấn luyện từ đầu trên cùng dữ liệu đích. Hiện tượng này gọi là **negative transfer** (chuyển giao âm). Một nguyên nhân là nguồn và đích khác nhau đến mức trọng số đã pretrain là điểm xuất phát tệ hơn cả trọng số ngẫu nhiên. Một nguyên nhân khác là dữ liệu nguồn đã dạy cho mô hình một lối tắt sai lệch, và mô hình đích thừa hưởng nó. Chẳng hạn, nếu bò trong các ảnh nguồn hầu như luôn đứng trên cỏ, mô hình có thể đã học cách nhận ra cỏ thay vì bò. Khi hai loại dữ liệu khác nhau nhiều, hãy huấn luyện thêm một mô hình từ đầu để so sánh, và test trên dữ liệu giống dữ liệu mà mô hình sẽ gặp khi sử dụng.

## Chọn một mô hình đã pretrain {#choosing-a-pretrained-model}
- **Cùng miền hay tổng quát.** Một backbone được pretrain trên dữ liệu thuộc miền đích (ảnh viễn thám, văn bản khoa học, mã nguồn) thường thắng một backbone tổng quát cùng kích thước, vì nó đã học cách tính những đặc trưng quan trọng với loại dữ liệu đó. Nhưng một backbone tổng quát lớn hơn nhiều hoặc được huấn luyện trên nhiều dữ liệu hơn nhiều vẫn có thể thắng. Câu trả lời đáng tin duy nhất là so sánh trên tập validation của chính bạn.
- **Kích thước.** Backbone lớn hơn thường chuyển giao tốt hơn và cần ít nhãn hơn để đạt cùng accuracy, nhưng tốn hơn khi fine-tune và khi chạy về sau. Nếu mô hình đem dùng phải đạt một giới hạn về kích thước hoặc tốc độ, hãy chỉ so sánh các backbone đáp ứng giới hạn đó, hoặc fine-tune một mô hình lớn rồi huấn luyện một mô hình nhỏ bắt chước nó (knowledge distillation).
- **Mục tiêu pretrain.** Đặc trưng từ pretrain có giám sát gắn chặt với nhãn nguồn; đặc trưng self-supervised và ảnh–văn bản ([[CLIP]]) tổng quát hơn. Các backbone self-supervised cũng khác nhau. Những backbone được huấn luyện bằng cách điền lại các patch ảnh bị che (masked image modelling) thường chỉ đạt accuracy cao sau khi fine-tune, còn backbone contrastive và ảnh–văn bản thường tốt hơn khi dùng linear probe. Bài [[Self-Supervised Learning]] giải thích vì sao.
- **Sàng lọc nhiều ứng viên.** Linear probe (hoặc kNN trên đặc trưng đóng băng) là cách rẻ để xếp hạng các backbone ứng viên, nhưng thứ hạng khi fine-tune toàn bộ có thể khác. Hãy lọc danh sách ngắn bằng probe, rồi fine-tune hai ba ứng viên đứng đầu. Lặp lại mỗi lần chạy với vài seed ngẫu nhiên, vì chênh lệch giữa hai backbone có thể nhỏ hơn chênh lệch giữa hai lần chạy của cùng một backbone ([[Experiments and Statistics]]).
- **Trước khi quyết định.** Hãy kiểm tra độ phân giải và số kênh đầu vào, các hằng số chuẩn hóa, và giấy phép (licence) có cho phép cách dùng của bạn hay không. Cũng cần kiểm tra xem dữ liệu pretrain có thể chứa các ví dụ test của bạn không. Khi đó mô hình đã thấy chúng từ trước, và điểm test sẽ cao hơn thực tế ([[Data Quality]]).

## Liên hệ với domain adaptation và foundation model {#relation-to-domain-adaptation-and-foundation-models}
Transfer learning giả định có dữ liệu đích được gán nhãn. **Domain adaptation** (thích nghi miền) là bối cảnh liên quan, trong đó bài toán giữ nguyên nhưng phân phối đầu vào thay đổi, và miền đích có ít hoặc không có nhãn: một mô hình huấn luyện trên ảnh từ một máy ảnh phải chạy được trên ảnh từ máy khác, một mô hình phân tích cảm xúc huấn luyện trên đánh giá sản phẩm phải chạy được trên đánh giá phim. Các phương pháp của nó gồm cho trọng số lớn hơn với những ví dụ nguồn trông giống ví dụ đích, làm cho đặc trưng của hai miền giống nhau, và điều chỉnh mô hình ngay trong lúc sử dụng. Chúng được trình bày trong bài [[Distribution Shift]]. Có thể kết hợp hai hướng này. Lấy một backbone pretrain trên dữ liệu đa dạng, fine-tune nó trên ảnh có nhãn từ máy ảnh thứ nhất, rồi thích nghi nó bằng ảnh không nhãn từ máy thứ hai, thường bằng các phương pháp của [[Semi-Supervised Learning]].

Các mô hình pretrain rất lớn được dùng làm điểm xuất phát cho nhiều bài toán thường gọi là **foundation model** (mô hình nền tảng). Một số mô hình không cần huấn luyện gì trên bài toán đích, cách dùng này gọi là **zero-shot**. Chẳng hạn, [[CLIP]] biến mỗi tên lớp thành một vector rồi chọn lớp có vector giống vector của ảnh nhất. Thêm một linear probe hoặc fine-tune trên dữ liệu đích có nhãn thường cho kết quả tốt hơn nữa. [[Language Models]] được điều chỉnh bằng cách viết chỉ dẫn và ví dụ vào đầu vào ([[In-Context Learning and Prompting]]), bằng fine-tune tiết kiệm tham số, hoặc bằng fine-tune toàn bộ. Theo thứ tự này, cả chi phí lẫn mức thay đổi hành vi có thể đạt được đều tăng dần. Lời khuyên cho mọi mô hình loại này là như nhau: bắt đầu với lựa chọn rẻ nhất có khả năng hiệu quả (zero-shot, rồi linear probe), và chỉ thử cách đắt hơn khi accuracy trên tập validation chưa đủ tốt.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Với layer-wise learning-rate decay $$\gamma = 0.7$$ và learning rate $$\eta$$ ở block trên cùng, các block nằm dưới block trên cùng một, hai và bốn bậc nhận learning rate bao nhiêu?</summary>

Cứ xuống một bậc thì learning rate được nhân với $$\gamma = 0.7$$ một lần, nên block dưới một bậc nhận $$0.7\,\eta$$, dưới hai bậc nhận $$0.7^2 \eta = 0.49\,\eta$$, và dưới bốn bậc nhận $$0.7^4 \eta \approx 0.24\,\eta$$. Các lớp đầu, mang tính tổng quát, thay đổi ít; các lớp cuối, chuyên biệt, thay đổi nhiều hơn (xem [Learning rate](#learning-rates-for-the-backbone)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao fine-tune toàn bộ từ một head khởi tạo ngẫu nhiên có thể kém bền vững trước distribution shift hơn linear probe, và LP-FT thay đổi điều gì?</summary>

Head ngẫu nhiên gây ra sai số lớn lúc đầu, nên backbone thay đổi nhiều, nhưng chỉ ở những đặc trưng mà các đầu vào huấn luyện dùng đến. Các đặc trưng khác giữ nguyên giá trị đã pretrain, trong khi head được khớp với những đặc trưng đã bị đổi. Một đầu vào bị dịch chuyển dùng đến một số đặc trưng khác đó, chúng không còn khớp với head, nên dự đoán bị sai. LP-FT huấn luyện head trước trên đặc trưng đóng băng, nên fine-tune bắt đầu với sai số nhỏ và thay đổi đặc trưng ít hơn (xem [LP-FT](#lp-ft)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn fine-tune một ResNet có BatchNorm với batch size 8, và cộng dồn gradient qua 8 bước để có batch hiệu dụng 64. Làm vậy có giải quyết được vấn đề của BatchNorm không?</summary>

Không. Mỗi lần cập nhật trọng số giờ dùng gradient của $$8 \times 8 = 64$$ ví dụ, nhưng mỗi lớp BatchNorm vẫn tính trung bình và phương sai trên từng batch nhỏ 8 ví dụ một. Cách thường dùng là để BatchNorm ở chế độ eval và dùng thống kê đã lưu từ lúc pretrain (xem [BatchNorm với batch nhỏ](#batchnorm-with-small-batches)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một ViT-B/16 pretrain ở 224 x 224 được fine-tune ở 448 x 448. Lúc này nó xử lý bao nhiêu token, và cần làm gì với position embedding?</summary>

Lưới có $$448/16 = 28$$ patch mỗi cạnh, tức $$28^2 = 784$$ patch cộng [CLS], là 785 token thay vì 197: khoảng gấp 4 lần số token và gấp $$4^2 = 16$$ lần chi phí so mọi cặp token trong attention. Lưới $$14 \times 14$$ position embedding đã học được coi như một ảnh nhỏ rồi phóng lên $$28 \times 28$$ bằng nội suy, embedding của [CLS] giữ nguyên, và mô hình được fine-tune ở độ phân giải mới (xem [Đầu vào phải giống đầu vào lúc pretrain](#inputs-must-look-like-pretraining-inputs)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn có khoảng 30 ảnh có nhãn cho mỗi lớp và một backbone pretrain mạnh. Nên thử cách nào trước, và vì sao?</summary>

Linear probe trên đặc trưng đóng băng. Với vài chục ví dụ mỗi lớp, fine-tune hàng triệu tham số sẽ overfit, còn probe chỉ huấn luyện 769 con số cho mỗi lớp (768 trọng số và một bias với ViT-B/16) nên hiếm khi overfit. Sau đó hãy thử fine-tune một phần hoặc toàn bộ, và chỉ giữ cách đó nếu accuracy trên tập validation cao hơn (xem [Đường cong học](#learning-curves)).

</details>

## Tìm hiểu thêm {#learn-more}
- [CS231n, Transfer Learning](https://cs231n.github.io/transfer-learning/): bài giảng ngắn về trích xuất đặc trưng so với fine-tune, và nên dùng cách nào tùy theo kích thước tập dữ liệu và mức độ giống nhau.
- [Yosinski et al., How transferable are features in deep neural networks?](https://arxiv.org/abs/1411.1792): các thí nghiệm chuyển giao từng lớp trên hai nửa của ImageNet.
- [Kumar et al., Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution](https://arxiv.org/abs/2202.10054): lập luận về sự méo đặc trưng và LP-FT.
- [He, Girshick and Dollár, Rethinking ImageNet Pre-training](https://arxiv.org/abs/1811.08883): khi nào huấn luyện từ đầu bắt kịp.
- [Dive into Deep Learning](https://d2l.ai/): mục "Fine-Tuning" trong chương Computer Vision, có kèm code.
- Li, Grandvalet và Davoine, "Explicit Inductive Bias for Transfer Learning with Convolutional Networks" (L2-SP), và Kornblith, Shlens và Le, "Do Better ImageNet Models Transfer Better?".
