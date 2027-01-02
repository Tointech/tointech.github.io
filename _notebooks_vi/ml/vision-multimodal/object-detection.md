---
title: Object Detection
subtitle: "Phát hiện đối tượng"
updated: 2027-01-02
order: 5
tags: [vision, detection]
aliases: [Detection, Faster R-CNN, YOLO, DETR, Non-Maximum Suppression, NMS, mAP, Intersection over Union, IoU]
---
> **Vì sao quan trọng?** Một bộ phân loại cho biết trong ảnh có *cái gì*; một bộ phát hiện (detector) cho biết có gì, ở *đâu*, và *bao nhiêu*: từng chiếc xe, từng người đi bộ, từng cột đèn giao thông trong một cảnh đường phố, mỗi thứ một khung (box) riêng. Nhờ đó một chương trình có thể hành động dựa trên những gì nó thấy trong ảnh, từ đếm xe trong ảnh vệ tinh đến lái ô tô. Bài này giải thích detector tìm đối tượng ra sao, làm thế nào để không báo cùng một đối tượng hai lần, và kết quả của chúng được chấm điểm thế nào.

**Cần biết trước:** [[Convolutional Neural Networks]] · [[Transfer Learning]] · [[Loss Functions]] · [[Evaluation Metrics]] · [[Transformer]] · [[Attention]]<br>**Đọc tiếp:** [[Image Segmentation]] · [[Vision-Language Models]] · [[Data Quality]]
{: .nb-path}

## Detector trả về những gì {#what-a-detector-outputs}
Một bộ phân loại ảnh gán cho mỗi ảnh một nhãn. Một detector cho ra một **danh sách** các phát hiện, và danh sách có thể dài ngắn tùy ý. Mỗi phát hiện có ba phần:

$$
(\, b,\ c,\ s \,), \qquad b = (x_1, y_1, x_2, y_2), \quad c \in \{1, \dots, K\}, \quad s \in [0, 1] .
$$

- $$b$$ là một khung (box), ở đây cho bởi góc trên bên trái $$(x_1, y_1)$$ và góc dưới bên phải $$(x_2, y_2)$$, tính bằng pixel. Trong ảnh, $$x$$ tính từ mép trái và $$y$$ tính từ mép trên, nên $$y$$ tăng dần xuống dưới.
- $$c$$ là lớp, một trong $$K$$ lớp có thể có, ví dụ "car" (ô tô).
- $$s$$ là một điểm số từ 0 đến 1, cho biết detector chắc chắn đến đâu.

Ví dụ, $$((10, 10, 50, 40),\ \text{car},\ 0.95)$$ báo có một ô tô trong khung rộng 40 pixel và cao 30 pixel. Với ảnh một con đường vắng, danh sách phải rỗng, còn với ảnh một ngã tư đông đúc, nó có thể có năm mươi phần tử.

Bài toán này khó hơn phân loại ở ba điểm. Số lượng đầu ra không biết trước. Đối tượng có đủ mọi kích thước, từ một chiếc xe chiếm trọn bức ảnh đến một người đi bộ cao 20 pixel. Và detector phải làm hai kiểu dự đoán cùng lúc: chọn một lớp, và dự đoán bốn con số cho khung (hồi quy).

Có nhiều cách viết một khung bằng bốn con số: hai góc $$(x_1, y_1, x_2, y_2)$$; góc trên bên trái cộng chiều rộng và chiều cao $$(x, y, w, h)$$, như trong các file nhãn của COCO, một tập dữ liệu phát hiện được dùng rộng rãi với 80 lớp vật thể đời thường; hoặc tâm cộng chiều rộng và chiều cao $$(c_x, c_y, w, h)$$. Các con số có thể là pixel, hoặc là tỉ lệ so với kích thước ảnh, từ 0 đến 1. Nhầm lẫn giữa các cách này là bug rất phổ biến trong code phát hiện đối tượng (xem [Những lỗi thường gặp](#pitfalls)).

## Intersection over union {#intersection-over-union}
Một khung dự đoán hầu như không bao giờ khớp chính xác với khung thật của đối tượng. Để nói nó đã đủ gần hay chưa, ta cần một thước đo độ chồng lấn giữa hai khung. Thước đo chuẩn là **intersection over union** (IoU, còn gọi là chỉ số Jaccard): diện tích phần chung chia cho diện tích của toàn bộ vùng mà hai khung phủ cộng lại. Dưới đây, $$A \cap B$$ là phần chung (phần giao), $$A \cup B$$ là mọi chỗ được ít nhất một khung phủ (phần hợp), và các gạch đứng nghĩa là "diện tích của". Phần hợp bằng tổng hai diện tích trừ đi phần chung, vì nếu không thì phần chung bị tính hai lần:

$$
\mathrm{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|} = \frac{|A \cap B|}{|A| + |B| - |A \cap B|} .
$$

IoU bằng 1 khi hai khung trùng nhau và bằng 0 khi chúng không chồng lên nhau. Nó đánh giá sai số tương đối so với kích thước của khung. Nếu một khung dự đoán có đúng kích thước nhưng lệch sang phải 10 pixel, IoU là $$10/30 = 0.33$$ với một đối tượng rộng 20 pixel và $$190/210 = 0.90$$ với một đối tượng rộng 200 pixel.

**Tính tay.** Lấy $$A = (0, 0, 4, 4)$$, một hình vuông cạnh 4, và một bản sao dịch sang phải nửa chiều rộng, $$B = (2, 0, 6, 4)$$. Phần chung cũng là một khung. Cạnh trái của nó là số lớn hơn trong hai cạnh trái, $$\max(0, 2) = 2$$, và cạnh phải là số nhỏ hơn trong hai cạnh phải, $$\min(4, 6) = 4$$, nên nó rộng 2. Theo chiều cao, cả hai khung chạy từ 0 đến 4, nên nó cao 4. Phần giao là $$2 \times 4 = 8$$ và phần hợp là $$16 + 16 - 8 = 24$$, nên $$\mathrm{IoU} = 8/24 = 0.33$$. Một khung dự đoán thường được tính là trúng khi IoU từ 0.5 trở lên, nên khung này, lệch nửa chiều rộng, là trượt.

Tổng quát, với hai khung có các góc $$(x_1, y_1, x_2, y_2)$$ và $$(x_1', y_1', x_2', y_2')$$, phần chung có chiều rộng $$\max(0, \min(x_2, x_2') - \max(x_1, x_1'))$$. Phép max bên ngoài cho ra 0 khi hai khung không chồng nhau. Chiều cao được tính tương tự từ các giá trị $$y$$.

**Dùng làm loss.** Ta cũng có thể huấn luyện detector để giảm $$1 - \mathrm{IoU}$$. Nhưng chừng nào hai khung chưa chồng nhau, IoU vẫn bằng 0 dù chúng ở đâu, nên gradient bằng 0 và quá trình huấn luyện không biết phải dời khung theo hướng nào. **Generalized IoU** (GIoU) sửa điều này. Vẽ khung nhỏ nhất $$C$$ chứa cả hai khung, rồi lấy IoU trừ đi tỉ lệ diện tích của phần trong $$C$$ mà không khung nào phủ, viết là $$C \setminus (A \cup B)$$:

$$
\mathrm{GIoU} = \mathrm{IoU} - \frac{\lvert C \setminus (A \cup B) \rvert}{\lvert C \rvert} .
$$

Lấy hai khung $$(0, 0, 2, 2)$$ và $$(3, 0, 5, 2)$$, giữa chúng có khoảng hở 1. IoU của chúng bằng 0. Khung $$C$$ chạy từ 0 đến 5 và có diện tích $$5 \times 2 = 10$$. Hai khung phủ $$4 + 4 = 8$$ trong đó, nên còn thừa 2 và $$\mathrm{GIoU} = 0 - 2/10 = -0.2$$. Đưa hai khung lại gần nhau làm $$C$$ nhỏ đi và GIoU tăng lên, ngay cả trước khi chúng chạm nhau.

<figure class="nb-fig">
<svg viewBox="0 0 640 260" width="640" role="img" aria-label="Hình a: hai khung 4 nhân 4 là A và B chồng lên nhau một nửa chiều rộng, phần chung được tô màu; IoU bằng 8 chia 24, tức 0.33. Hình b: non-maximum suppression; trước, bốn khung ô tô A, B, C, D kèm điểm, ba khung gần như chồng khít lên nhau; sau, chỉ còn A và C.">
<text class="tb" x="20" y="28">a</text><text class="t" x="36" y="28">IoU của hai khung 4×4</text>
<rect class="f3" x="100" y="60" width="60" height="120" fill-opacity="0.35"/>
<rect class="c1 thick" x="40" y="60" width="120" height="120"/>
<rect class="c2 thick" x="100" y="60" width="120" height="120"/>
<text class="t tc" x="70" y="125">A</text><text class="t tc" x="190" y="125">B</text>
<text class="ts tc" x="130" y="125">A∩B</text>
<text class="ts" x="40" y="204">giao = 2 × 4 = 8</text>
<text class="ts" x="40" y="220">hợp = 16 + 16 − 8 = 24</text>
<text class="t" x="40" y="240">IoU = 8 / 24 = 0.33</text>
<text class="tb" x="270" y="28">b</text><text class="t" x="286" y="28">Non-maximum suppression, ngưỡng 0.5</text>
<text class="ts tc" x="356" y="56">trước</text><text class="ts tc" x="546" y="56">sau</text>
<line class="grid" x1="450" y1="48" x2="450" y2="240"/>
<rect class="c2 dash" x="288" y="70" width="68" height="60"/>
<rect class="c2" x="284" y="78" width="80" height="60"/>
<rect class="c3 thick" x="352" y="82" width="80" height="60"/>
<rect class="c1 thick" x="280" y="74" width="80" height="60"/>
<text class="ts" x="268" y="84">A</text><text class="ts" x="320" y="66">D</text><text class="ts" x="366" y="152">B</text><text class="ts tc" x="410" y="116">C</text>
<text class="ts" x="270" y="176">A 0.95  cao nhất: giữ</text>
<text class="ts" x="270" y="192">B 0.90  IoU với A 0.80: bỏ</text>
<text class="ts" x="270" y="208">C 0.80  IoU với A 0.05: giữ</text>
<text class="ts" x="270" y="224">D 0.60  IoU với A 0.75: bỏ</text>
<rect class="c1 thick" x="470" y="74" width="80" height="60"/>
<rect class="c3 thick" x="542" y="82" width="80" height="60"/>
<text class="ts tc" x="510" y="108">A</text><text class="ts tc" x="595" y="116">C</text>
<text class="ts tc" x="546" y="176">hai xe, mỗi xe một khung</text>
</svg>
<figcaption>Hình 1. (a) IoU của một khung và bản sao của nó dịch đi nửa chiều rộng: chỉ 0.33. (b) Non-maximum suppression, bước loại bỏ các phát hiện trùng, trên bốn khung "car" kèm điểm số. A có điểm cao nhất nên được giữ. B và D chồng lên A với IoU trên 0.5, nên được coi là cùng một chiếc xe và bị bỏ. C chồng lên A rất ít (IoU 0.05). Nó thuộc về chiếc xe bên cạnh và được giữ. Mục [non-maximum suppression](#non-maximum-suppression) tính các con số này.</figcaption>
</figure>

## Từ phân loại đến phát hiện {#from-classification-to-detection}
Cách làm hiển nhiên nhất là chạy một bộ phân loại trên thật nhiều cửa sổ: trượt một khung với nhiều kích thước và hình dạng khắp bức ảnh, phân loại từng vùng cắt là "car", "person", ..., hay "background", rồi giữ lại những vùng chắc chắn. Cách này chạy được, nhưng mỗi ảnh có hàng trăm nghìn cửa sổ, và chạy CNN trên từng cái thì quá chậm. Các detector làm cuộc tìm kiếm này theo những cách rẻ hơn.

Hầu hết chạy một CNN hoặc một [[Vision Transformer]], gọi là **backbone**, một lần trên cả bức ảnh. Đầu ra của nó là một **feature map**, một lưới thô có một vector ở mỗi vị trí, mô tả phần ảnh quanh vị trí đó. Có hai họ:

- Detector **hai giai đoạn** (two-stage) trước hết tìm vài trăm đến vài nghìn vùng có lẽ chứa *một* đối tượng nào đó. Sau đó chúng phân loại từng vùng và chỉnh lại khung của nó.
- Detector **một giai đoạn** (one-stage) dự đoán lớp và khung trực tiếp tại mọi vị trí của feature map, chỉ trong một lượt.

Vẽ khung tốn công hơn nhiều so với gán một nhãn cho mỗi ảnh, nên tập dữ liệu phát hiện nhỏ hơn tập phân loại. Vì vậy backbone thường được pretrain cho phân loại ảnh, hoặc gần đây hơn là pretrain không cần nhãn ([[Self-Supervised Learning]]), rồi được huấn luyện tiếp cho phát hiện ([[Transfer Learning]]).

## Detector hai giai đoạn {#two-stage-detectors}
Ba bài báo, bài sau nhanh hơn bài trước, dẫn đến thiết kế vẫn được dùng ngày nay.

1. **R-CNN** (2014) lấy khoảng 2,000 vùng ứng viên, gọi là các vùng đề xuất (proposal), từ một thuật toán cũ hơn không dùng mạng nơ-ron (selective search gom các pixel cạnh nhau có màu và kết cấu tương tự). Nó cắt từng vùng ra, đổi về một kích thước cố định, chạy CNN trên đó rồi phân loại kết quả. Nó chạy CNN 2,000 lần cho mỗi ảnh, mất hàng chục giây.
2. **Fast R-CNN** (2015) chạy CNN *một lần* trên cả bức ảnh. Với mỗi vùng đề xuất, nó cắt hình chữ nhật tương ứng ra khỏi feature map. Các hình chữ nhật này có kích thước khác nhau, nên **RoI pooling** (RoI là "region of interest", vùng quan tâm) chia mỗi hình thành lưới 7×7 và giữ giá trị lớn nhất trong từng ô. Sau đó một mạng nhỏ, gọi là head, cho ra lớp và khung đã chỉnh lại. Lúc này phần lớn thời gian nằm ở việc tìm các vùng đề xuất.
3. **Faster R-CNN** (2015) tìm các vùng đề xuất cũng bằng một mạng nơ-ron nhỏ, gọi là **region proposal network** (RPN, mạng đề xuất vùng), đọc cùng feature map đó. Cả detector giờ là một mạng duy nhất. Với backbone VGG-16, một CNN có 16 lớp, nó xử lý khoảng 5 ảnh mỗi giây trên GPU. Bài báo huấn luyện luân phiên hai phần; các thư viện hiện nay huấn luyện chúng cùng lúc bằng cách cộng các loss của chúng lại.

<figure class="nb-fig">
<img src="/assets/img/notebook/object-detection-faster-rcnn.png" alt="Sơ đồ xếp từ dưới lên trên: một ảnh đầu vào chụp con đường có người đi xe đạp, một khối ghi conv layers, một feature map màu đen, một mũi tên tới một tấm màu trắng ghi proposals có ba hình chữ nhật (Region Proposal Network), rồi các mũi tên từ cả proposals lẫn feature map tới một map đen thứ hai ghi RoI pooling với cùng các hình chữ nhật đó, trên cùng là một mũi tên ghi classifier." width="380" loading="lazy">
<figcaption>Hình 2. Faster R-CNN, từ dưới lên trên. Các lớp tích chập biến ảnh thành feature map. Region proposal network đọc chúng và đề xuất các khung. RoI pooling cắt từng vùng đề xuất ra khỏi cùng feature map đó. Trên cùng, một bộ phân loại gán lớp cho mỗi vùng và chỉnh lại khung của nó.
<span class="nb-credit">Nguồn: Ren, He, Girshick and Sun (2015), <a href="https://arxiv.org/abs/1506.01497">Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks</a>, NeurIPS 2015, Fig. 2.</span></figcaption>
</figure>

### Anchor và region proposal network {#anchors-and-the-region-proposal-network}
Một mạng có số đầu ra cố định, nhưng một bức ảnh có thể chứa bao nhiêu đối tượng cũng được, ở bất cứ đâu. **Anchor** giải quyết việc này. Đó là các khung tham chiếu có kích thước và hình dạng cố định, đặt sẵn tại mọi vị trí của feature map trước khi nhìn vào ảnh. Mỗi anchor là một ô có vị trí và hình dạng biết trước, và mạng trả lời hai câu hỏi về nó: ô này có chứa đối tượng không, và phải dời và đổi kích thước khung thế nào cho khớp?

**Có bao nhiêu ô.** RPN trượt một phép tích chập 3×3 nhỏ trên feature map của backbone. Tại mỗi vị trí, nó xét $$k$$ anchor có tâm ở đó. Trong bài báo, đó là 3 kích thước (diện tích khung $$128^2$$, $$256^2$$ và $$512^2$$ pixel) nhân 3 hình dạng (rộng so với cao là 1:1, 1:2 và 2:1), nên $$k = 9$$. Feature map có một vị trí cho mỗi 16 pixel của ảnh; khoảng cách này gọi là **stride** của nó. Với ảnh 1000×600 pixel, map có khoảng 60×40 vị trí, vì $$1000/16 \approx 62$$ và $$600/16 \approx 38$$. Như vậy có chừng $$60 \cdot 40 \cdot 9 \approx 20{,}000$$ anchor. Với mỗi anchor, RPN cho ra một điểm số cho câu hỏi "đối tượng hay nền?" và bốn con số, gọi là độ lệch (offset), cho biết phải đổi anchor thế nào để thành khung của đối tượng.

**Ô nào chứa đối tượng.** Nhãn huấn luyện đến từ IoU với các khung thật, tức các khung do người gán nhãn vẽ:

- Một anchor là **dương** nếu IoU của nó với một khung thật nào đó trên 0.7, hoặc nếu nó là anchor tốt nhất cho khung đó.
- Nó là **âm** nếu IoU với mọi khung đều dưới 0.3.
- Trong các trường hợp còn lại, nó không được dùng khi huấn luyện, vì không rõ câu trả lời nào mới đúng.

**Các độ lệch nói gì.** Lấy một anchor có tâm $$(100, 100)$$ và kích thước $$128 \times 128$$, và một ô tô có tâm $$(110, 92)$$ và kích thước $$160 \times 128$$. Khung phải dời 10 pixel sang phải và 8 pixel lên trên (lên trên là số âm, vì $$y$$ tăng dần xuống dưới), và rộng gấp $$160/128 = 1.25$$ lần. Dời 10 pixel là nhiều với một anchor nhỏ nhưng ít với một anchor lớn, nên các độ dời được chia cho kích thước của anchor: $$10/128 = 0.078$$ và $$-8/128 = -0.0625$$. Với kích thước, mạng dự đoán logarit tự nhiên của tỉ số: $$\log 1.25 = 0.223$$ cho chiều rộng và $$\log 1 = 0$$ cho chiều cao, vốn giữ nguyên. Nhờ logarit, 0 nghĩa là "không đổi", và dù mạng dự đoán số nào, chiều rộng vẫn dương khi ta đổi ngược lại bằng $$e^{t}$$.

Tổng quát, với tâm anchor $$(x_a, y_a)$$ và kích thước $$(w_a, h_a)$$, mục tiêu cho một khung thật $$(x, y, w, h)$$ (tâm và kích thước) là

$$
t_x = \frac{x - x_a}{w_a}, \qquad t_y = \frac{y - y_a}{h_a}, \qquad t_w = \log \frac{w}{w_a}, \qquad t_h = \log \frac{h}{h_a} .
$$

Vì mỗi độ dời và kích thước được đo tương đối so với anchor, các con số này nằm trong khoảng giá trị gần như nhau với vật nhỏ và vật lớn, nên mạng có thể học chúng cùng nhau.

Nhiều vùng đề xuất phủ cùng một đối tượng. Lúc test, non-maximum suppression, [giải thích ở phần dưới](#non-maximum-suppression), giảm chúng còn khoảng 300. Giai đoạn hai gán cho mỗi vùng một trong $$K$$ lớp hoặc "background" (nền), và dự đoán lại bốn độ lệch để chỉnh khung. Cả hai giai đoạn được huấn luyện bằng cùng một kiểu loss, một phần cho lớp và một phần cho khung:

$$
\mathcal{L} = \mathcal{L}_{\text{cls}}(p, c^\ast) + \lambda\, [c^\ast \ge 1]\, \mathcal{L}_{\text{box}}(t, t^\ast) .
$$

Ở đây $$p$$ chứa các xác suất lớp được dự đoán và $$c^\ast$$ là lớp đúng, với 0 là nền. $$t$$ là bốn độ lệch được dự đoán và $$t^\ast$$ là bốn độ lệch đúng. Dấu ngoặc $$[c^\ast \ge 1]$$ bằng 1 nếu có đối tượng và bằng 0 nếu không, vì nền không có khung nào để so. Số $$\lambda$$ quyết định phần khung được tính nặng đến đâu.

$$\mathcal{L}_{\text{cls}}$$ là [[Cross-Entropy and KL Divergence|cross-entropy]]. $$\mathcal{L}_{\text{box}}$$ là loss **smooth L1**, cộng lại trên cả bốn độ lệch. Với sai số $$x = t - t^\ast$$, nó bằng $$0.5\,x^2$$ khi $$\lvert x \rvert < 1$$ và $$\lvert x \rvert - 0.5$$ trong trường hợp còn lại. Vì vậy một sai số bằng 10 tốn 9.5, trong khi bản bình phương $$0.5\,x^2$$ sẽ cho 50, nên vài khung sai nặng không lấn át tất cả các khung khác (xem [[Loss Functions]]).

Một feature map không hợp với mọi kích thước đối tượng. Các lớp sâu của backbone biết rõ nhất trong ảnh có *cái gì*, nhưng map của chúng thô, và một vật nhỏ có thể lọt vào giữa hai vị trí. **Feature pyramid network** (FPN) kết hợp cả hai: nó phóng to các map sâu, thô rồi cộng vào các map mịn hơn của những lớp trước đó. Khi đó vật nhỏ được phát hiện trên các map mịn và vật lớn trên các map thô.

## Detector một giai đoạn {#one-stage-detectors}
Một detector một giai đoạn không có bước đề xuất riêng. Nó hoạt động như một RPN cho ngay câu trả lời cuối: tại mỗi vị trí của feature map, với mỗi anchor ở đó, nó dự đoán $$K$$ điểm lớp và bốn độ lệch.

- **YOLO** (2016, "You Only Look Once") chia ảnh thành lưới 7×7. Mỗi ô dự đoán 2 khung, mỗi khung gồm bốn tọa độ và một độ tin cậy, cùng xác suất của 20 lớp (các lớp của PASCAL VOC, một tập dữ liệu phát hiện cũ hơn). Như vậy mỗi ô có $$2 \cdot 5 + 20 = 30$$ con số, tức đầu ra có kích thước $$7 \times 7 \times 30$$. YOLO xử lý 45 ảnh mỗi giây, so với khoảng 5 của Faster R-CNN. Nhưng khung của nó kém chính xác hơn, và nó bỏ sót những vật nhỏ ở sát nhau, như chim trong một đàn, vì mỗi ô chỉ có hai khung và một lớp. Các phiên bản sau thêm anchor và dùng feature map ở nhiều độ phân giải.
- **SSD** (2016, "Single Shot Detector") dự đoán từ các anchor trên nhiều feature map, từ mịn đến thô. Vật nhỏ được tìm trên các map mịn còn vật lớn trên các map thô.

Trong vài năm, detector một giai đoạn nhanh hơn nhưng kém chính xác hơn. Bài báo **RetinaNet** (2017) tìm ra lý do ở sự mất cân bằng giữa các lớp. Một detector như vậy chấm điểm khoảng 100,000 anchor mỗi ảnh, và gần như tất cả là nền dễ nhận ra. Loss của một anchor nền rất nhỏ, nhưng chúng quá nhiều. Giả sử với mỗi anchor trong 100,000 anchor nền, detector cho câu trả lời đúng xác suất 0.99. Mỗi anchor có cross-entropy $$-\log 0.99 \approx 0.01005$$, cộng lại khoảng 1,005. Mười anchor trên đối tượng thật mà detector sai nặng, chỉ cho lớp đúng xác suất 0.1, có $$-\log 0.1 \approx 2.3$$ mỗi anchor, cộng lại là 23. Vậy việc huấn luyện chủ yếu xoay quanh phần nền, thứ mà detector vốn đã xử lý tốt.

**Focal loss** làm cho các mẫu dễ được tính ít hơn. Gọi $$p_t$$ là xác suất mà detector dành cho câu trả lời đúng. Cross-entropy $$-\log p_t$$ được nhân với $$(1 - p_t)^\gamma$$, vốn gần 0 khi $$p_t$$ gần 1. Số $$\gamma$$ quyết định hiệu ứng này mạnh đến đâu, còn $$\alpha_t$$ là một trọng số cố định, bằng $$\alpha$$ với anchor trên đối tượng và $$1 - \alpha$$ với nền:

$$
\mathrm{FL}(p_t) = -\alpha_t\, (1 - p_t)^{\gamma} \log p_t, \qquad \gamma = 2,\ \alpha = 0.25 \text{ in the paper.}
$$

Với $$\gamma = 2$$, các anchor nền dễ ($$p_t = 0.99$$) có loss bị nhân với $$(1 - 0.99)^2 = 0.01^2 = 10^{-4}$$, nên tổng của chúng giảm từ 1,005 xuống 0.1. Mười anchor khó ($$p_t = 0.1$$) bị nhân với $$0.9^2 = 0.81$$ và cộng lại vẫn khoảng 19. (Ở đây bỏ qua trọng số $$\alpha_t$$.) Với loss này, RetinaNet, một detector một giai đoạn, chính xác ngang các detector hai giai đoạn cùng thời. [[Data Quality]] bàn về focal loss cho dữ liệu mất cân bằng nói chung.

### Có anchor hay không {#anchors-or-no-anchors}
Với anchor, ta phải chọn kích thước, hình dạng của chúng và các ngưỡng IoU, và những lựa chọn này phải hợp với tập dữ liệu. Anchor có kích thước dành cho ô tô sẽ bỏ sót những vật rất mảnh hoặc rất nhỏ. Detector **anchor-free** dự đoán khung từ các điểm thay vì từ anchor. FCOS dự đoán, tại mỗi vị trí của feature map nằm trong một đối tượng, khoảng cách $$(l, t, r, b)$$ từ đó tới cạnh trái, trên, phải và dưới của khung. CenterNet dự đoán cho mỗi vị trí khả năng nó là tâm của một đối tượng. Tại những vị trí có giá trị cao nhất, nó dự đoán thêm chiều rộng và chiều cao. Nhiều detector một giai đoạn gần đây, kể cả các phiên bản YOLO mới, là anchor-free.

## Non-maximum suppression {#non-maximum-suppression}
Một detector dự đoán tại mọi vị trí thường báo cùng một đối tượng nhiều lần. Nhiều anchor cạnh nhau cùng chồng lên một chiếc xe, và tất cả đều được huấn luyện để nói "car". **Non-maximum suppression** (NMS) loại bỏ các bản trùng này. Riêng với từng lớp:

1. Sắp xếp các phát hiện theo điểm.
2. Lấy khung có điểm cao nhất và giữ nó.
3. Xóa mọi khung còn lại có IoU với nó vượt quá một ngưỡng (thường từ 0.5 đến 0.7).
4. Lặp lại từ bước 2 với những gì còn lại.

**Tính tay.** Lấy bốn khung "car" của Hình 1b, cho bởi các góc $$(x_1, y_1, x_2, y_2)$$ tính bằng pixel: A $$(10, 10, 50, 40)$$ điểm 0.95; B $$(12, 12, 52, 42)$$ điểm 0.90; C $$(46, 14, 86, 44)$$ điểm 0.80; D $$(14, 8, 48, 38)$$ điểm 0.60. Ngưỡng là 0.5.

1. A có điểm cao nhất, nên giữ lại. Diện tích của nó là $$40 \times 30 = 1{,}200$$. B và C có cùng diện tích đó.
2. So B với A. Chúng có chung khung từ $$(12, 12)$$ đến $$(50, 40)$$, diện tích $$38 \times 28 = 1{,}064$$. Phần hợp là $$1{,}200 + 1{,}200 - 1{,}064 = 1{,}336$$ và IoU là $$1{,}064/1{,}336 = 0.80$$. Số này trên 0.5, nên bỏ B.
3. So C với A. Chúng có chung $$4 \times 26 = 104$$. Phần hợp là $$1{,}200 + 1{,}200 - 104 = 2{,}296$$ và IoU là $$0.05$$, nên C ở lại.
4. So D với A. D có diện tích $$34 \times 30 = 1{,}020$$, và chúng có chung $$34 \times 28 = 952$$. Phần hợp là $$1{,}200 + 1{,}020 - 952 = 1{,}268$$ và IoU là $$0.75$$, nên bỏ D.
5. Chỉ còn lại C. Giờ nó là khung có điểm cao nhất, nên giữ lại. Kết quả là A và C, mỗi xe một khung.

Ngưỡng được chọn bằng tay, và không giá trị nào đúng cho mọi cảnh. Trong đám đông, hai người thật có thể chồng lên nhau với IoU 0.6. Với ngưỡng 0.5, một người bị xóa vì bị coi là bản trùng. Với ngưỡng cao hơn, cả hai ở lại, nhưng nhiều bản trùng thật trên các đối tượng khác cũng ở lại. **Soft-NMS** hạ điểm của các khung chồng lấn thay vì xóa chúng, nên người thứ hai trong đám đông vẫn có thể được báo, với điểm thấp hơn.

## DETR {#detr}
**DETR** (DEtection TRansformer, 2020) không cần anchor lẫn NMS. Nó luôn đưa ra 100 dự đoán, và được huấn luyện sao cho mỗi đối tượng được dự đoán đúng một lần.

Một backbone CNN cho ra feature map. Các vị trí của map được xếp thành một chuỗi vector, mỗi vector được cộng thêm mã hóa vị trí của nó, rồi một [[Transformer]] encoder xử lý chúng. Sau đó một decoder nhận $$N = 100$$ vector học được gọi là **object query**. Nhờ [[Attention]], mỗi query đọc các đặc trưng ảnh và đọc cả các query khác, rồi trở thành một dự đoán: một khung và một lớp, hoặc lớp đặc biệt "no object" (không có đối tượng), viết là $$\varnothing$$. Vì các query nhìn thấy nhau, một query có thể nhường một đối tượng cho query khác đã nhận nó.

<figure class="nb-fig">
<img src="/assets/img/notebook/object-detection-detr.png" alt="Từ trái sang phải: một khối backbone trong đó CNN tạo ra một tập đặc trưng ảnh, được cộng với positional encoding; một transformer encoder biến một hàng token đặc trưng thành một hàng khác; một transformer decoder nhận bốn object query có màu khác nhau và attend tới đầu ra của encoder; bốn mạng feed-forward làm prediction head, cho ra lớp và khung với hai query và no object với hai query còn lại; một bức ảnh hai con mòng biển trên mỏm đá, với một khung đỏ và một khung vàng." width="680" loading="lazy">
<figcaption>Hình 3. DETR, vẽ với bốn object query. Đặc trưng của CNN, cộng thêm mã hóa vị trí (positional encoding), đi qua một transformer encoder. Decoder biến mỗi object query học được thành một dự đoán, hoặc là một lớp kèm khung, hoặc là "no object". Ở đây hai query tìm ra hai con mòng biển, hai query còn lại dự đoán "no object".
<span class="nb-credit">Nguồn: Carion et al. (2020), <a href="https://arxiv.org/abs/2005.12872">End-to-End Object Detection with Transformers</a>, ECCV 2020, Fig. 2.</span></figcaption>
</figure>

**Vấn đề khi huấn luyện.** 100 dự đoán không theo thứ tự nào, vậy mỗi dự đoán nên được so với khung thật nào? Với mỗi ảnh, DETR quyết định lại điều này bằng cách ghép các dự đoán với các đối tượng theo cặp một-một. Cách làm này gọi là **bipartite matching** (ghép cặp hai phía).

**Chi phí của một cặp.** Với mỗi dự đoán $$i$$ và đối tượng thật $$j$$, DETR tính một chi phí ghép. Chi phí này thấp khi dự đoán dành xác suất cao cho lớp của đối tượng và khung của nó gần khung của đối tượng. Độ gần được đo bằng hiệu tuyệt đối của bốn số mô tả khung (khoảng cách L1) và bằng GIoU ở trên. Đây là các chi phí tự đặt ra cho ba dự đoán và hai đối tượng:

$$
C = \begin{pmatrix} 0.1 & 0.3 \\ 0.2 & 0.9 \\ 0.8 & 0.7 \end{pmatrix} \quad (\text{rows: predictions } 1, 2, 3;\ \text{columns: objects } 1, 2).
$$

**Chọn các cặp.**

- *Tham lam (greedy):* lấy ô rẻ nhất trước, dự đoán 1 → đối tượng 1 (0.1). Lựa chọn tốt nhất còn lại cho đối tượng 2 là dự đoán 3 (0.7). Tổng là 0.8.
- *Tốt nhất về tổng thể:* dự đoán 2 → đối tượng 1 và dự đoán 1 → đối tượng 2. Tổng là $$0.2 + 0.3 = 0.5$$.

Lấy cặp rẻ nhất trước có thể chặn mất một lời giải tốt hơn về tổng thể. **Thuật toán Hungarian** tìm các cặp có tổng chi phí nhỏ nhất mà không cần thử hết mọi cách ghép.

**Loss.** Các dự đoán không được ghép, ở đây là dự đoán 3, được huấn luyện về "no object". Các cặp đã ghép nhận một loss cho lớp và một loss cho khung, như ở các detector trên. Vì mỗi đối tượng chỉ được ghép với đúng một dự đoán, dự đoán thứ hai của cùng đối tượng đó luôn không được ghép. Nó bị phạt cho tới khi học được cách nói "no object", và đó là lý do DETR không cần NMS.

Với backbone ResNet-50 (một CNN có 50 lớp), DETR ngang bằng một Faster R-CNN đã được tinh chỉnh kỹ trên COCO. Cả hai đạt khoảng 42 AP, một điểm số từ 0 đến 100 được giải thích ở [mục sau](#mean-average-precision). Nhưng DETR cần khoảng 500 lượt đi qua dữ liệu huấn luyện (epoch) và yếu hơn với vật nhỏ. Trong Deformable DETR, một mô hình kế tiếp, mỗi query chỉ attend tới vài điểm của ảnh thay vì mọi vị trí, và việc huấn luyện cần ít epoch hơn nhiều. Các detector kiểu DETR nay thuộc nhóm chính xác nhất. Phép ghép một-một cũng được dùng trong một số detector một giai đoạn. YOLOv10 (2024) và YOLO26 (2026) có hai phần đầu ra khi huấn luyện: phần quen thuộc, ghép nhiều dự đoán với mỗi đối tượng, và một phần ghép đúng một dự đoán với mỗi đối tượng. Chỉ dùng phần thứ hai, chúng chạy được mà không cần NMS, đổi lại độ chính xác thấp hơn một chút.

## Mean average precision {#mean-average-precision}
Để chấm điểm một detector, các phát hiện của nó được so với các khung thật, tức các khung do người gán nhãn vẽ:

- Một phát hiện là **true positive** (TP) nếu IoU của nó với một khung thật cùng lớp đạt một ngưỡng, ví dụ 0.5, và chưa có phát hiện nào điểm cao hơn được ghép với khung đó.
- Ngược lại, nó là **false positive** (FP). Phát hiện thứ hai của cùng một đối tượng cũng thuộc loại này.
- Một khung thật không được phát hiện nào ghép với là **false negative**.

True negative sẽ là một chỗ không có đối tượng và detector cũng không báo gì, tức là nó làm đúng. Có vô số chỗ như vậy, nên chúng không được đếm, và những thước đo cần đến chúng, như accuracy (tỉ lệ câu trả lời đúng), không dùng được. Bài toán phát hiện dùng precision và recall ([[Evaluation Metrics]]).

Khi sử dụng, detector chỉ báo những phát hiện có điểm trên một ngưỡng nào đó. Với ngưỡng thấp, nó tìm được nhiều đối tượng hơn nhưng cũng mắc nhiều lỗi hơn. Để đánh giá nó ở mọi ngưỡng cùng lúc, lấy một lớp, sắp xếp mọi phát hiện của lớp đó trong tập test theo điểm, rồi đi dần xuống danh sách. Mỗi bước giống như hạ ngưỡng xuống một chút. Sau mỗi phát hiện, tính hai con số:

- **precision**: tỉ lệ các phát hiện tới lúc đó là đúng;
- **recall**: tỉ lệ đối tượng thật đã được tìm thấy tới lúc đó.

**Tính tay.** Giả sử một lớp có 3 đối tượng thật trong tập test và detector đưa ra 5 phát hiện. Sắp theo điểm, chúng là TP, TP, FP, TP, FP. Chẳng hạn ở thứ hạng 4, có 3 trong 4 phát hiện tới lúc đó là đúng (precision 3/4), và cả 3 đối tượng đã được tìm thấy (recall 3/3):

| thứ hạng | điểm | khớp | precision | recall |
|---|---|---|---|---|
| 1 | 0.92 | TP | 1/1 = 1.00 | 1/3 = 0.33 |
| 2 | 0.85 | TP | 2/2 = 1.00 | 2/3 = 0.67 |
| 3 | 0.70 | FP | 2/3 = 0.67 | 0.67 |
| 4 | 0.55 | TP | 3/4 = 0.75 | 3/3 = 1.00 |
| 5 | 0.30 | FP | 3/5 = 0.60 | 1.00 |

Vẽ precision theo recall cho ta đường precision–recall (Hình 4). Nó tụt xuống ở false positive tại thứ hạng 3 rồi tăng lại ở thứ hạng 4. Để bỏ những chỗ tụt như vậy, thay mỗi giá trị precision bằng precision cao nhất đạt được ở cùng mức recall hoặc mức cao hơn. Việc này gọi là nội suy. Ở đây giá trị 0.67 tại thứ hạng 3 thành 0.75, nên precision nội suy bằng 1 cho tới recall 2/3 và bằng 0.75 từ đó tới 1.

Diện tích dưới đường cong nội suy này là **average precision** (AP) của lớp đó. Nó gồm ba bậc, mỗi bậc rộng 1/3:

$$
\mathrm{AP} = \tfrac{1}{3} \cdot 1 + \tfrac{1}{3} \cdot 1 + \tfrac{1}{3} \cdot 0.75 = 0.917 .
$$

Lấy trung bình AP qua mọi lớp được **mean average precision**, mAP.

<figure class="nb-fig">
<svg viewBox="0 0 640 250" width="640" role="img" aria-label="Đồ thị precision-recall cho ví dụ tính tay. Các điểm thô tại recall 0.33, 0.67, 0.67, 1 và 1 với precision 1, 1, 0.67, 0.75 và 0.6 được nối bằng một đường gấp khúc mảnh; đường nội suy là một bậc thang đậm ở precision 1 tới recall 0.67 và 0.75 tới recall 1, phần diện tích bên dưới được tô màu và ghi AP = 0.917.">
<path class="f1" d="M60,30 H220 V75 H300 V210 H60 Z" fill-opacity="0.15"/>
<line class="grid" x1="60" y1="30" x2="300" y2="30"/><line class="grid" x1="60" y1="120" x2="300" y2="120"/>
<line class="grid" x1="140" y1="30" x2="140" y2="210"/><line class="grid" x1="220" y1="30" x2="220" y2="210"/><line class="grid" x1="300" y1="30" x2="300" y2="210"/>
<path class="ax" d="M60,26 V210 H304"/>
<text class="ts tc" x="60" y="226">0</text><text class="ts tc" x="140" y="226">1/3</text><text class="ts tc" x="220" y="226">2/3</text><text class="ts tc" x="300" y="226">1</text>
<text class="ts tc" x="180" y="244">recall</text>
<text class="ts" x="50" y="34" text-anchor="end">1</text><text class="ts" x="50" y="124" text-anchor="end">0.5</text><text class="ts" x="50" y="214" text-anchor="end">0</text>
<text class="ts" x="20" y="16">precision</text>
<path class="cm thin" d="M140,30 L220,30 L220,90 L300,75 L300,102"/>
<path class="c1 thick" d="M60,30 H220 V75 H300"/>
<circle class="f2" cx="140" cy="30" r="4"/><circle class="f2" cx="220" cy="30" r="4"/><circle class="f2" cx="220" cy="90" r="4"/><circle class="f2" cx="300" cy="75" r="4"/><circle class="f2" cx="300" cy="102" r="4"/>
<text class="t tc" x="160" y="150">AP = 0.917</text>
<text class="ts" x="230" y="104">hạng 3</text>
<text class="ts" x="340" y="46">chấm cam: precision và recall sau mỗi</text>
<text class="ts" x="340" y="61">phát hiện, theo thứ tự điểm (TP, TP, FP, TP, FP)</text>
<text class="ts" x="340" y="91">bậc thang xanh: precision nội suy, precision</text>
<text class="ts" x="340" y="106">tốt nhất tại recall này hoặc cao hơn</text>
<text class="ts" x="340" y="136">vùng tô màu: average precision</text>
<text class="ts" x="340" y="151">= 1/3 · 1 + 1/3 · 1 + 1/3 · 0.75</text>
</svg>
<figcaption>Hình 4. Đường precision–recall của ví dụ tính tay. False positive ở thứ hạng 3 làm đường thô tụt xuống 0.67. Phép nội suy nâng chỗ tụt này lên 0.75, mức precision đạt được ở thứ hạng 4, khi mọi đối tượng đã được tìm thấy. AP là diện tích dưới các bậc thang màu xanh.</figcaption>
</figure>

Kết quả phụ thuộc vào việc IoU từ bao nhiêu thì một phát hiện được tính là đúng. Có hai quy ước phổ biến, đặt tên theo các tập dữ liệu đã đưa ra chúng:

- **PASCAL VOC: AP@0.5.** Chỉ có một ngưỡng IoU, 0.5, nên một khung nằm đại khái đúng chỗ là được tính. (Benchmark năm 2007 không lấy toàn bộ diện tích mà lấy trung bình precision tại 11 mức recall, 0, 0.1, ..., 1. Các năm sau dùng toàn bộ diện tích.)
- **COCO: AP@[.5:.95].** AP được tính mười lần, với các ngưỡng IoU 0.50, 0.55, ..., 0.95, rồi lấy trung bình, sau đó lấy trung bình qua 80 lớp. COCO gọi con số này đơn giản là "AP". Ở các ngưỡng cao, chỉ những khung rất chính xác mới được tính. COCO còn báo cáo kết quả tại riêng ngưỡng 0.5 và 0.75 (AP50 và AP75), và các giá trị riêng cho vật nhỏ, vừa và lớn (diện tích dưới $$32^2$$ pixel, giữa $$32^2$$ và $$96^2$$, trên $$96^2$$). Mỗi ảnh chỉ xét tối đa 100 phát hiện.

Ví dụ, cùng một detector có thể đạt 0.60 theo AP@0.5 và 0.40 theo AP của COCO, nên luôn nói rõ một con số thuộc loại nào. Các giá trị này cũng hay được viết nhân với 100, nên 0.40 và 40 AP là như nhau. So một AP@0.5 của bài báo này với một AP của COCO ở bài báo khác là lỗi hay gặp.

## Phát hiện open-vocabulary {#open-vocabulary-detection}
Mọi detector cho tới đây chỉ biết một danh sách cố định gồm $$K$$ lớp; thêm một lớp mới nghĩa là phải gán nhãn thêm khung và huấn luyện tiếp. Một detector **open-vocabulary** (từ vựng mở) thì nhận tên các lớp dưới dạng văn bản ngay lúc chạy. Một text encoder biến mỗi tên thành một vector. Detector tính một vector cho mỗi khung, và khung được chấm điểm với từng tên theo mức giống nhau giữa hai vector. [[CLIP]] phân loại cả bức ảnh theo cách này; ở đây ý tưởng đó được áp dụng cho từng khung. OWL-ViT (2022) bắt đầu từ một mô hình ảnh–văn bản được huấn luyện giống CLIP, để ảnh và văn bản khớp nhau có vector giống nhau. Grounding DINO (2023) đưa văn bản vào một detector kiểu DETR. (Tên của nó lấy từ một biến thể DETR gọi là DINO, không phải phương pháp tự giám sát (self-supervised) cùng tên.) Nó đạt 52.5 AP trên COCO dù không được huấn luyện trên COCO.

Các mô hình này hữu ích nhất khi chưa có nhãn: bạn gõ tên lớp, nhận về các khung, rồi sửa lại thay vì tự vẽ tất cả. Nhưng chúng chủ yếu mạnh với các vật thông thường. [Roboflow100-VL](https://arxiv.org/abs/2505.20612) là một bộ sưu tập 100 tập dữ liệu với nhiều lớp lạ. Ở đó Grounding DINO đạt 16 mAP khi chỉ được cho tên lớp, còn mô hình YOLO nhỏ nhất, huấn luyện trên các khung của từng tập, đạt 55. Vậy khi danh sách lớp đã cố định và đã có khung gán nhãn, hãy huấn luyện một detector trên các khung đó.

## Những lỗi thường gặp {#pitfalls}
- **Định dạng khung.** Code có thể cần hai góc hoặc một góc cộng chiều rộng và chiều cao, tâm hoặc góc, pixel hoặc tỉ lệ so với ảnh, $$(x, y)$$ hoặc $$(\text{row}, \text{col})$$. Nếu hai phần của chương trình không thống nhất, mAP sẽ gần bằng không, hoặc tệ hơn, sai mà trông vẫn hợp lý. Hãy vẽ vài khung dự đoán và khung thật lên ảnh trước khi tin bất kỳ con số nào.
- **Phép tăng cường dữ liệu (augmentation) phải biến đổi cả khung.** Nếu một ảnh bị lật, cắt hay đổi kích thước để huấn luyện, các khung của nó phải được biến đổi theo cùng cách. Nếu không, nhãn sẽ sai mà không có thông báo lỗi nào. Một khung bị cắt ngang phải được thu gọn về phần còn nhìn thấy hoặc bỏ đi.
- **Vật nhỏ.** Trong một feature map cứ 16 hay 32 pixel có một vị trí, một vật 20 pixel chỉ phủ một hai vị trí. Hãy dùng ảnh đầu vào lớn hơn hoặc một feature pyramid, hoặc cắt ảnh lớn thành các ô. Ảnh hàng không và ảnh vệ tinh thường cần chia ô. Khi đó một vật nằm ở biên giữa hai ô chồng nhau sẽ được tìm thấy hai lần, nên hãy chạy NMS trên phát hiện của tất cả các ô gộp lại.
- **Anchor không hợp với dữ liệu.** Kích thước và hình dạng mặc định trong hầu hết thư viện được chọn cho ảnh đời thường như của COCO. Những vật rất mảnh (cột điện, dòng chữ) hay rất nhỏ (xe cộ trong ảnh vệ tinh) có thể chồng lên mọi anchor quá ít để được tính là khớp tốt, và detector học chúng rất kém.
- **Ngưỡng NMS.** Giá trị quá cao để sót bản trùng, giá trị quá thấp xóa mất những vật thật đứng cạnh nhau. Hãy chọn nó trên các ảnh validation đông đúc như những ảnh mà bạn sẽ dùng detector.
- **mAP không chọn giúp bạn ngưỡng điểm.** Nó gộp kết quả ở mọi ngưỡng, kể cả những phát hiện có điểm rất thấp. Khi sử dụng, hệ thống cần một ngưỡng duy nhất. Hãy chọn nó trên dữ liệu validation theo mức precision hay recall bạn cần.
- **Nhãn khác nhau giữa những người gán.** Người này vẽ khung quanh một chiếc xe bị che một nửa, người kia thì không, và có người vẽ khung khít hơn người khác. Khi đó, ở các ngưỡng IoU cao của COCO, ngay cả một detector hoàn hảo cũng mất điểm. [[Data Quality]] bàn về lỗi trong nhãn nói chung.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Tính IoU của $$A = (0, 0, 4, 4)$$ và $$B = (1, 1, 5, 5)$$. $$B$$ có được tính là trúng ở ngưỡng 0.5 không?</summary>

Hai khung có chung vùng từ $$(1, 1)$$ đến $$(4, 4)$$, diện tích $$3 \times 3 = 9$$. Mỗi khung có diện tích $$4 \times 4 = 16$$, nên phần hợp là $$16 + 16 - 9 = 23$$ và $$\mathrm{IoU} = 9/23 = 0.39$$. Số này dưới 0.5, nên $$B$$ không trúng, dù nó chỉ lệch một phần tư cạnh theo mỗi chiều.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong ví dụ NMS, điều gì thay đổi nếu ngưỡng IoU là 0.78 thay vì 0.5?</summary>

B có IoU 0.80 với A, vẫn trên 0.78, nên bị bỏ. D có IoU 0.75 với A, giờ dưới ngưỡng, nên còn lại; sau đó nó được so với C, khung mà nó hầu như không chồng lên (IoU 0.02), và được giữ. Kết quả là A, C và D: chiếc xe bên trái bị phát hiện hai lần, và bản trùng D trở thành một false positive khi tính mAP.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao detector một giai đoạn thua detector hai giai đoạn cho tới khi có focal loss, và focal loss thay đổi điều gì?</summary>

Một detector một giai đoạn chấm điểm khoảng 100,000 anchor mỗi ảnh, và gần như tất cả là nền dễ nhận ra. Mỗi anchor nền có loss cross-entropy nhỏ, nhưng cộng lại chúng lớn hơn loss của số ít đối tượng, nên việc huấn luyện chủ yếu xoay quanh những mẫu mà detector đã làm đúng. Ở detector hai giai đoạn, giai đoạn đề xuất đã loại bỏ phần lớn nền trước khi bộ phân loại chạy. Focal loss nhân mỗi loss với $$(1 - p_t)^\gamma$$, trong đó $$p_t$$ là xác suất dành cho câu trả lời đúng. Với $$\gamma = 2$$ và $$p_t = 0.99$$, hệ số này là $$0.01^2 = 10^{-4}$$, nên các mẫu dễ gần như không còn được tính và các mẫu khó quyết định những gì được học.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">DETR không dùng NMS. Điều gì trong quá trình huấn luyện ngăn nó dự đoán cùng một đối tượng hai lần?</summary>

Phép ghép một-một. Với mỗi ảnh huấn luyện, thuật toán Hungarian ghép mỗi đối tượng thật với đúng một dự đoán. Dự đoán thứ hai của cùng đối tượng không được ghép và được huấn luyện về "no object", nên bản trùng bị phạt trực tiếp. Các object query tránh được bản trùng vì chúng attend tới nhau và có thể tính đến những gì các query khác dự đoán.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một bài báo báo cáo 0.62 mAP cho detector X; một bài khác báo cáo 0.45 AP trên COCO cho detector Y. X có tốt hơn không?</summary>

Không thể biết. 0.62 có thể là AP@0.5 (kiểu PASCAL), còn AP của COCO lấy trung bình qua các ngưỡng IoU từ 0.5 đến 0.95 và luôn thấp hơn với cùng một detector. Tập dữ liệu cũng có thể khác nhau. Chỉ so các con số được tính với cùng thước đo, cùng ngưỡng IoU và cùng tập test.

</details>

## Tìm hiểu thêm {#learn-more}
- [Ren et al., Faster R-CNN](https://arxiv.org/abs/1506.01497): region proposal network, anchor và bốn độ lệch của khung được dùng trong bài này.
- [Redmon et al., You Only Look Once](https://arxiv.org/abs/1506.02640): YOLO đầu tiên, một bài viết ngắn gọn, dễ đọc về phát hiện một giai đoạn.
- [Lin et al., Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002): RetinaNet và lập luận về mất cân bằng lớp.
- [Carion et al., End-to-End Object Detection with Transformers](https://arxiv.org/abs/2005.12872): DETR, dự đoán tập hợp và ghép cặp Hungarian.
- [Liu et al., Grounding DINO](https://arxiv.org/abs/2303.05499): một detector kiểu DETR nhận tên lớp hoặc cụm từ dưới dạng văn bản.
- [COCO detection evaluation](https://cocodataset.org/#detection-eval): định nghĩa chính thức của AP, AP50, AP75 và cách chia theo vật nhỏ/vừa/lớn.
