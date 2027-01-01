---
title: Object Detection
subtitle: "Phát hiện đối tượng"
updated: 2027-01-01
order: 5
tags: [vision, detection]
aliases: [Detection, Faster R-CNN, YOLO, DETR, Non-Maximum Suppression, NMS, mAP, Intersection over Union, IoU]
---
> **Vì sao quan trọng?** Một bộ phân loại cho biết trong ảnh có *cái gì*; một bộ phát hiện (detector) cho biết có gì, ở *đâu*, và *bao nhiêu*: từng chiếc xe, từng người đi bộ, từng cột đèn giao thông trong một cảnh đường phố, mỗi thứ một khung (box) riêng. Nhờ đó thị giác máy tính trở thành thứ mà một chương trình có thể hành động dựa vào, từ đếm xe trong ảnh vệ tinh đến lái ô tô. Bài toán phát hiện cũng mang đến những ý tưởng xuất hiện khắp nơi trong thị giác máy tính: anchor, intersection over union, non-maximum suppression, dự đoán tập hợp (set prediction) và mean average precision.

**Cần biết trước:** [[Convolutional Neural Networks]] · [[Transfer Learning]] · [[Loss Functions]] · [[Evaluation Metrics]] · [[Transformer]] · [[Attention]]<br>**Đọc tiếp:** [[Image Segmentation]] · [[Vision-Language Models]] · [[Data Quality]]
{: .nb-path}

## Detector trả về những gì {#what-a-detector-outputs}
Một bộ phân loại ảnh ánh xạ một ảnh thành một nhãn. Một detector ánh xạ một ảnh thành một **danh sách có độ dài thay đổi** gồm các phát hiện, mỗi phát hiện là một bộ ba

$$
(\, b,\ c,\ s \,), \qquad b = (x_1, y_1, x_2, y_2), \quad c \in \{1, \dots, K\}, \quad s \in [0, 1] ,
$$

gồm một khung $$b$$ (ở đây là góc trên bên trái và góc dưới bên phải, tính bằng pixel), một lớp $$c$$ trong số $$K$$ lớp, và một điểm tin cậy $$s$$. Ảnh một con đường vắng cho danh sách rỗng; một ngã tư đông đúc cho năm mươi phần tử.

Bài toán này khó hơn phân loại ở ba điểm: số lượng đầu ra không cố định, đối tượng xuất hiện ở mọi kích thước (một chiếc xe chiếm cả khung hình, một người đi bộ cao 20 pixel), và đầu ra trộn lẫn phân loại (lớp nào) với hồi quy (bốn tọa độ).

Khung được viết theo nhiều quy ước: hai góc $$(x_1, y_1, x_2, y_2)$$, góc cộng kích thước $$(x, y, w, h)$$ như trong các file nhãn của COCO, hoặc tâm cộng kích thước $$(c_x, c_y, w, h)$$, tính bằng pixel hoặc chuẩn hóa về $$[0, 1]$$. Nhầm lẫn giữa chúng là bug phổ biến nhất trong code phát hiện đối tượng (xem [Những lỗi thường gặp](#pitfalls)).

## Intersection over union {#intersection-over-union}
Để nói một khung dự đoán có "trúng" một đối tượng hay không, ta cần một thước đo độ chồng lấn giữa hai khung. Thước đo chuẩn là **intersection over union** (IoU, còn gọi là chỉ số Jaccard): diện tích phần chung chia cho diện tích mà hai khung phủ cộng lại.

$$
\mathrm{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|} = \frac{|A \cap B|}{|A| + |B| - |A \cap B|} .
$$

IoU bằng 1 khi hai khung trùng nhau và bằng 0 khi chúng rời nhau, và nó không phụ thuộc kích thước ảnh: lệch 10 pixel là rất nhiều với một khung nhỏ nhưng chẳng đáng kể với một khung lớn. Với các khung song song với trục, phần giao cũng là một khung, có chiều rộng $$\max(0, \min(x_2, x_2') - \max(x_1, x_1'))$$, chiều cao tính tương tự.

**Tính tay.** Lấy $$A = (0, 0, 4, 4)$$ và dịch một bản sao sang phải nửa chiều rộng: $$B = (2, 0, 6, 4)$$. Phần giao là $$2 \times 4 = 8$$, phần hợp là $$16 + 16 - 8 = 24$$, nên $$\mathrm{IoU} = 8/24 = 0.33$$. Một khung lệch nửa chiều rộng chỉ được một phần ba, dưới ngưỡng "trúng" thường dùng là 0.5. IoU là một thước đo khắt khe.

IoU cũng được dùng làm loss, $$1 - \mathrm{IoU}$$, nhưng nó không cho gradient khi hai khung không chồng nhau. **Generalized IoU** sửa điều đó bằng cách trừ đi phần của khung bao nhỏ nhất $$C$$ mà không khung nào phủ: $$\mathrm{GIoU} = \mathrm{IoU} - \lvert C \setminus (A \cup B) \rvert / \lvert C \rvert$$. Với $$(0, 0, 2, 2)$$ và $$(3, 0, 5, 2)$$, IoU bằng 0, $$C$$ là $$5 \times 2 = 10$$ và phần hợp là 8, nên $$\mathrm{GIoU} = -0.2$$; đưa hai khung lại gần nhau sẽ làm nó tăng ngay cả trước khi chúng chạm nhau.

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
<figcaption>Hình 1. (a) IoU của một khung và bản sao của nó dịch đi nửa chiều rộng: chỉ 0.33. (b) Non-maximum suppression trên bốn phát hiện "car". A có điểm cao nhất nên được giữ; B và D chồng lên A với IoU trên 0.5 nên bị bỏ; C thuộc về chiếc xe bên cạnh (IoU 0.05 với A) nên còn lại. Các con số được tính chi tiết trong phần về NMS.</figcaption>
</figure>

## Từ phân loại đến phát hiện {#from-classification-to-detection}
Cách làm hiển nhiên nhất là chạy một bộ phân loại trên thật nhiều cửa sổ: trượt một khung với nhiều kích thước và hình dạng khắp bức ảnh, phân loại từng vùng cắt là "car", "person", ..., hay "background", rồi giữ lại những vùng chắc chắn. Cách này chạy được, nhưng mỗi ảnh có hàng trăm nghìn cửa sổ. Mọi detector hiện đại đều là một cách làm cuộc tìm kiếm này cho rẻ, và chúng chia thành hai họ.

- Detector **hai giai đoạn** (two-stage) trước hết đề xuất vài trăm đến vài nghìn vùng ứng viên có lẽ chứa *một* đối tượng nào đó, rồi phân loại và tinh chỉnh từng vùng.
- Detector **một giai đoạn** (one-stage) dự đoán lớp và khung trực tiếp tại mọi vị trí của một feature map, chỉ trong một lượt.

Cả hai đều bắt đầu từ một **backbone** CNN (hoặc [[Vision Transformer]]) đã pretrain cho phân loại ảnh, hoặc gần đây hơn là pretrain không cần nhãn ([[Self-Supervised Learning]]), rồi fine-tune cho phát hiện; tập dữ liệu phát hiện nhỏ hơn nhiều so với tập phân loại, nên [[Transfer Learning]] là lựa chọn mặc định.

## Detector hai giai đoạn {#two-stage-detectors}
Dòng R-CNN cho thấy thiết kế hội tụ qua ba bước.

1. **R-CNN** (2014) lấy khoảng 2,000 vùng đề xuất từ một thuật toán cổ điển (selective search), co giãn mỗi vùng cắt về một kích thước cố định, chạy CNN trên từng vùng một, rồi phân loại các đặc trưng. Chính xác so với thời đó, nhưng mỗi vùng đề xuất cần một lượt CNN nên mất hàng chục giây cho một ảnh.
2. **Fast R-CNN** (2015) chạy CNN *một lần* trên cả bức ảnh và cắt từng vùng đề xuất ra khỏi feature map dùng chung bằng **RoI pooling**, phép max-pool một hình chữ nhật bất kỳ của feature map về một lưới cố định (7×7) để một head nhỏ phân loại và hồi quy ra khung chính xác hơn. Lúc này bước đề xuất cổ điển lại thành nút thắt cổ chai.
3. **Faster R-CNN** (2015) thay bước đó bằng một **region proposal network** (RPN, mạng đề xuất vùng) được học, dùng chung đặc trưng với backbone. Cả detector giờ là một mạng duy nhất, chạy khoảng 5 khung hình mỗi giây trên GPU với backbone VGG-16. Bài báo huấn luyện luân phiên hai phần; các thư viện hiện nay huấn luyện chúng cùng lúc, bằng cách cộng các loss của chúng lại.

<figure class="nb-fig">
<img src="/assets/img/notebook/object-detection-faster-rcnn.png" alt="Sơ đồ xếp từ dưới lên trên: một ảnh đầu vào chụp con đường có người đi xe đạp, một khối ghi conv layers, một feature map màu đen, một mũi tên tới một tấm màu trắng ghi proposals có ba hình chữ nhật (Region Proposal Network), rồi các mũi tên từ cả proposals lẫn feature map tới một map đen thứ hai ghi RoI pooling với cùng các hình chữ nhật đó, trên cùng là một mũi tên ghi classifier." width="380" loading="lazy">
<figcaption>Hình 2. Faster R-CNN. Các lớp tích chập dùng chung biến ảnh thành feature map; region proposal network đọc chúng và đề xuất các khung; RoI pooling cắt từng vùng đề xuất ra khỏi cùng feature map đó; một bộ phân loại gán nhãn cho từng vùng và tinh chỉnh khung của nó.
<span class="nb-credit">Nguồn: Ren, He, Girshick and Sun (2015), <a href="https://arxiv.org/abs/1506.01497">Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks</a>, NeurIPS 2015, Fig. 2.</span></figcaption>
</figure>

### Anchor và region proposal network {#anchors-and-the-region-proposal-network}
Một mạng có số đầu ra cố định, nhưng một bức ảnh có thể chứa bao nhiêu đối tượng cũng được, ở bất cứ đâu. **Anchor** giải quyết việc này. Đó là các khung tham chiếu có kích thước và hình dạng cố định, đặt sẵn tại mọi vị trí của feature map trước khi nhìn vào ảnh. Mỗi anchor là một ô có vị trí và hình dạng biết trước, và mạng trả lời hai câu hỏi về nó: ô này có chứa đối tượng không, và phải dời và đổi kích thước khung thế nào cho khớp?

**Có bao nhiêu ô.** RPN trượt một phép tích chập 3×3 nhỏ trên feature map của backbone. Tại mỗi vị trí, nó xét $$k$$ anchor có tâm ở đó. Trong bài báo, đó là 3 tỉ lệ kích thước (diện tích khung $$128^2$$, $$256^2$$, $$512^2$$ pixel) nhân 3 tỉ lệ khung hình (1:1, 1:2, 2:1), nên $$k = 9$$. Với ảnh 1000×600, feature map stride 16, tức cứ 16 pixel có một vị trí, có kích thước khoảng 60×40. Như vậy có chừng $$60 \cdot 40 \cdot 9 \approx 20{,}000$$ anchor. Với mỗi anchor, RPN cho ra một điểm objectness ("đối tượng hay nền?") và bốn độ lệch.

**Ô nào chứa đối tượng.** Nhãn huấn luyện đến từ IoU với các khung thật, tức các khung do người gán nhãn vẽ:

- Một anchor là **dương** nếu IoU của nó với một khung thật nào đó trên 0.7, hoặc nếu nó là anchor tốt nhất cho khung đó.
- Nó là **âm** nếu IoU với mọi khung đều dưới 0.3.
- Nó bị bỏ qua trong các trường hợp còn lại.

**Các độ lệch nói gì.** Lấy một anchor có tâm $$(100, 100)$$ và kích thước $$128 \times 128$$, và một ô tô có tâm $$(110, 92)$$ và kích thước $$160 \times 128$$. Khung phải dời 10 pixel sang phải, 8 pixel lên trên, và rộng ra 1.25 lần. Dời 10 pixel là nhiều với một anchor nhỏ nhưng ít với một anchor lớn, nên các độ dời được chia cho kích thước của anchor: $$10/128 = 0.078$$ và $$-8/128 = -0.0625$$. Với kích thước, mạng dự đoán logarit của tỉ số: $$\log 1.25 = 0.223$$ cho chiều rộng và $$\log 1 = 0$$ cho chiều cao.

Tổng quát, với tâm anchor $$(x_a, y_a)$$ và kích thước $$(w_a, h_a)$$, mục tiêu cho một khung thật $$(x, y, w, h)$$ (tâm và kích thước) là

$$
t_x = \frac{x - x_a}{w_a}, \qquad t_y = \frac{y - y_a}{h_a}, \qquad t_w = \log \frac{w}{w_a}, \qquad t_h = \log \frac{h}{h_a} .
$$

Chúng là các số nhỏ, gần không, bất kể ảnh lớn hay nhỏ, và những mục tiêu như vậy dễ học cho một head hồi quy.

Các vùng đề xuất của RPN được lọc bằng non-maximum suppression (ở dưới) còn khoảng 300 lúc test; giai đoạn hai sau đó phân loại từng vùng vào $$K$$ lớp cộng nền và hồi quy ra khung cuối cùng. Cả hai giai đoạn dùng cùng một kiểu loss, một số hạng phân loại cộng một số hạng khung chỉ tính cho các khung tiền cảnh:

$$
\mathcal{L} = \mathcal{L}_{\text{cls}}(p, c^\ast) + \lambda\, [c^\ast \ge 1]\, \mathcal{L}_{\text{box}}(t, t^\ast) ,
$$

với [[Cross-Entropy and KL Divergence|cross-entropy]] cho $$\mathcal{L}_{\text{cls}}$$ và loss **smooth L1** ($$0.5\,x^2$$ khi $$\lvert x \rvert < 1$$, $$\lvert x \rvert - 0.5$$ trong trường hợp còn lại) trên từng độ lệch cho $$\mathcal{L}_{\text{box}}$$: bậc hai gần không, tuyến tính khi sai số lớn, để vài khung tệ không lấn át tất cả (xem [[Loss Functions]]).

Đối tượng có kích thước rất khác nhau được xử lý bằng **feature pyramid network** (FPN): các feature map sâu, thô nhưng giàu ngữ nghĩa của backbone được phóng to rồi cộng vào các map nông hơn, mịn hơn, và mỗi đối tượng được phát hiện ở tầng có độ phân giải hợp với nó.

## Detector một giai đoạn {#one-stage-detectors}
Một detector một giai đoạn bỏ bước đề xuất và lấy chính dự đoán dày đặc kiểu RPN làm câu trả lời cuối: tại mỗi vị trí trên feature map và mỗi anchor, dự đoán $$K$$ điểm lớp và bốn độ lệch.

- **YOLO** (2016, "You Only Look Once") chia ảnh thành lưới 7×7; mỗi ô dự đoán 2 khung kèm độ tin cậy và một phân phối trên 20 lớp của PASCAL, tức một tensor đầu ra $$7 \times 7 \times 30$$. Nó chạy 45 khung hình mỗi giây, nhanh hơn Faster R-CNN rất nhiều, nhưng định vị kém chính xác hơn và bỏ sót các vật nhỏ đứng thành nhóm, vì mỗi ô chỉ chứa được vài khung. Các phiên bản sau thêm anchor, đặc trưng đa tỉ lệ và nhiều mẹo huấn luyện.
- **SSD** (2016) dự đoán từ các anchor ("default box") trên nhiều feature map có độ phân giải giảm dần, nên vật nhỏ được tìm trên map mịn còn vật lớn trên map thô.

Trong vài năm, detector một giai đoạn nhanh hơn nhưng kém chính xác hơn. Lý do, được bài báo **RetinaNet** (2017) chỉ ra, là mất cân bằng lớp. Một detector dày đặc chấm điểm cỡ 100,000 anchor mỗi ảnh, và tất cả trừ một nhúm là nền dễ. Mỗi mẫu âm dễ đóng góp một loss nhỏ, nhưng cộng lại chúng nhấn chìm gradient. **Focal loss** nhân cross-entropy với $$(1 - p_t)^\gamma$$, trong đó $$p_t$$ là xác suất dành cho lớp đúng:

$$
\mathrm{FL}(p_t) = -\alpha_t\, (1 - p_t)^{\gamma} \log p_t, \qquad \gamma = 2,\ \alpha = 0.25 \text{ in the paper.}
$$

Một anchor nền dễ với $$p_t = 0.99$$ có loss bị nhân với $$0.01^2 = 10^{-4}$$; một anchor khó với $$p_t = 0.5$$ chỉ bị nhân với $$0.25$$. Nhờ đó, một detector một giai đoạn đã bắt kịp độ chính xác của detector hai giai đoạn. [[Data Quality]] bàn về focal loss như một công cụ chung cho dữ liệu mất cân bằng.

### Có anchor hay không {#anchors-or-no-anchors}
Anchor kéo theo các siêu tham số (tỉ lệ kích thước, tỉ lệ khung hình, ngưỡng IoU) phải hợp với tập dữ liệu: anchor đặt cho ô tô sẽ bỏ sót những vật rất mảnh hoặc rất nhỏ. Detector **anchor-free** dự đoán khung từ các điểm thay vì từ anchor. FCOS dự đoán, tại mỗi vị trí trên feature map nằm trong một đối tượng, khoảng cách $$(l, t, r, b)$$ tới bốn cạnh của khung; CenterNet dự đoán một heatmap tâm đối tượng cộng chiều rộng và chiều cao tại mỗi đỉnh. Nhiều detector một giai đoạn gần đây, kể cả các phiên bản YOLO mới, là anchor-free.

## Non-maximum suppression {#non-maximum-suppression}
Detector dày đặc kích hoạt nhiều lần trên cùng một đối tượng: các anchor lân cận đều chồng lên chiếc xe, và tất cả đều học cách nói "car". **Non-maximum suppression** (NMS) loại bỏ các bản trùng này, riêng cho từng lớp:

1. Sắp xếp các phát hiện theo điểm.
2. Lấy khung có điểm cao nhất và giữ nó.
3. Xóa mọi khung còn lại có IoU với nó vượt quá một ngưỡng (thường từ 0.5 đến 0.7).
4. Lặp lại từ bước 2 với những gì còn lại.

**Tính tay.** Bốn phát hiện "car", tính bằng pixel: A $$(10, 10, 50, 40)$$ điểm 0.95; B $$(12, 12, 52, 42)$$ điểm 0.90; C $$(46, 14, 86, 44)$$ điểm 0.80; D $$(14, 8, 48, 38)$$ điểm 0.60, với ngưỡng 0.5 (Hình 1b).

1. A có điểm cao nhất: giữ. Diện tích của nó là $$40 \times 30 = 1{,}200$$.
2. B so với A: giao $$38 \times 28 = 1{,}064$$, hợp $$1{,}200 + 1{,}200 - 1{,}064 = 1{,}336$$, IoU $$0.80$$. Bỏ.
3. C so với A: giao $$4 \times 26 = 104$$, hợp $$2{,}296$$, IoU $$0.05$$. Giữ lại.
4. D so với A: D có diện tích $$34 \times 30 = 1{,}020$$; giao $$34 \times 28 = 952$$, hợp $$1{,}200 + 1{,}020 - 952 = 1{,}268$$, IoU $$0.75$$. Bỏ.
5. Trong số còn lại chỉ có C: giữ. Kết quả: A và C, mỗi xe một khung.

NMS là một quy tắc viết tay, không được học, và ngưỡng của nó là một sự đánh đổi. Trong đám đông, hai người thật chồng lên nhau với IoU 0.6 sẽ bị gộp thành một phát hiện ở ngưỡng 0.5; tăng ngưỡng lên thì các bản trùng trên những đối tượng đứng riêng lại sống sót. **Soft-NMS** hạ điểm của các khung chồng lấn thay vì xóa chúng, giúp ích trong cảnh đông đúc.

## DETR {#detr}
**DETR** (DEtection TRansformer, 2020) bỏ cả anchor lẫn NMS bằng cách coi phát hiện là dự đoán một *tập hợp*. Một backbone CNN tạo ra feature map; map này được duỗi thành một chuỗi, gắn positional encoding, rồi đi qua một [[Transformer]] encoder. Sau đó một decoder nhận $$N = 100$$ vector học được gọi là **object query**; nhờ [[Attention]] tới đặc trưng ảnh và tới nhau, mỗi query biến thành một dự đoán: một lớp (kể cả lớp đặc biệt "no object" $$\varnothing$$) và một khung. Vì các query attend tới nhau, chúng học cách chia các đối tượng cho nhau, nên hiếm khi hai query dự đoán cùng một đối tượng và không cần NMS.

<figure class="nb-fig">
<img src="/assets/img/notebook/object-detection-detr.png" alt="Từ trái sang phải: một khối backbone trong đó CNN tạo ra một tập đặc trưng ảnh, được cộng với positional encoding; một transformer encoder biến một hàng token đặc trưng thành một hàng khác; một transformer decoder nhận bốn object query có màu khác nhau và attend tới đầu ra của encoder; bốn mạng feed-forward làm prediction head, cho ra lớp và khung với hai query và no object với hai query còn lại; một bức ảnh hai con mòng biển trên mỏm đá, với một khung đỏ và một khung vàng." width="680" loading="lazy">
<figcaption>Hình 3. DETR. Đặc trưng của CNN cộng positional encoding đi qua một transformer encoder; decoder biến một tập cố định các object query học được thành các dự đoán, mỗi dự đoán hoặc là một lớp kèm khung, hoặc là "no object". Ở đây hai trong bốn query tìm ra hai con mòng biển, hai query còn lại dự đoán no object.
<span class="nb-credit">Nguồn: Carion et al. (2020), <a href="https://arxiv.org/abs/2005.12872">End-to-End Object Detection with Transformers</a>, ECCV 2020, Fig. 2.</span></figcaption>
</figure>

**Vấn đề khi huấn luyện.** 100 dự đoán không theo thứ tự nào, vậy mỗi dự đoán nên được so với khung thật nào? Với mỗi ảnh, DETR quyết định lại điều này bằng cách ghép các dự đoán với các đối tượng theo cặp một-một. Cách làm này gọi là **bipartite matching** (ghép cặp hai phía).

**Chi phí của một cặp.** Với mỗi dự đoán $$i$$ và đối tượng thật $$j$$, DETR tính một chi phí ghép. Chi phí này thấp khi dự đoán cho xác suất cao vào lớp của đối tượng và khung của nó ở gần (một khoảng cách L1 cộng một số hạng GIoU). Ba dự đoán và hai đối tượng có thể cho

$$
C = \begin{pmatrix} 0.1 & 0.3 \\ 0.2 & 0.9 \\ 0.8 & 0.7 \end{pmatrix} \quad (\text{rows: predictions } 1, 2, 3;\ \text{columns: objects } 1, 2).
$$

**Chọn các cặp.**

- *Tham lam (greedy):* lấy ô rẻ nhất trước, dự đoán 1 → đối tượng 1 (0.1). Lựa chọn tốt nhất còn lại cho đối tượng 2 là dự đoán 3 (0.7). Tổng là 0.8.
- *Tốt nhất về tổng thể:* dự đoán 2 → đối tượng 1 và dự đoán 1 → đối tượng 2. Tổng là $$0.2 + 0.3 = 0.5$$.

Ghép tham lam có thể chốt một cặp rẻ mà chặn mất một phép gán tổng thể tốt hơn. **Thuật toán Hungarian** tìm phép gán $$\hat\sigma$$ có tổng chi phí nhỏ nhất mà không cần thử hết mọi cách.

**Loss.** Các dự đoán không được ghép, ở đây là dự đoán 3, được huấn luyện về "no object". Các cặp đã ghép nhận loss phân loại cộng loss khung thông thường. Vì mỗi đối tượng chỉ được ghép với đúng một dự đoán, dự đoán thứ hai của cùng đối tượng đó luôn không được ghép. Nó bị phạt cho tới khi học được cách nói "no object", và đó là lý do DETR không cần NMS.

Với backbone ResNet-50, DETR ngang bằng một Faster R-CNN đã được tinh chỉnh kỹ trên COCO (khoảng 42 AP) với một pipeline đơn giản hơn nhiều, nhưng cần khoảng 500 epoch huấn luyện và yếu hơn với vật nhỏ. Các hậu duệ như Deformable DETR, chỉ attend tới vài điểm lấy mẫu quanh mỗi query, hội tụ nhanh hơn nhiều, và các detector kiểu DETR nay thuộc nhóm chính xác nhất. Phép ghép một-một cũng đã đi vào các detector dày đặc: YOLOv10 (2024) và YOLO26 (2026) huấn luyện thêm một head ghép mỗi đối tượng với đúng một dự đoán, bên cạnh head quen thuộc ghép mỗi đối tượng với nhiều dự đoán, nên chúng có thể chạy không cần NMS, đổi lại độ chính xác giảm nhẹ.

## Mean average precision {#mean-average-precision}
Một phát hiện được tính là **true positive** nếu IoU của nó với một khung thật cùng lớp đạt ngưỡng và khung đó chưa bị một phát hiện điểm cao hơn nhận trước; ngược lại nó là **false positive** (một bản trùng của đối tượng đã được tìm thấy là false positive). Các khung thật không bao giờ được ghép là **false negative**. Không có true negative nào để đếm, nên accuracy và đường ROC không có nghĩa ở đây; bài toán phát hiện dùng precision và recall ([[Evaluation Metrics]]).

Một detector với ngưỡng điểm thấp tìm được nhiều đối tượng hơn nhưng cũng mắc nhiều lỗi hơn. Để đánh giá nó ở mọi ngưỡng cùng lúc, lấy một lớp, sắp xếp mọi phát hiện của lớp đó trên tập test theo điểm, rồi đi dần xuống danh sách. Sau mỗi phát hiện, tính hai con số:

- **precision**: tỉ lệ các phát hiện tới lúc đó là đúng;
- **recall**: tỉ lệ đối tượng thật đã được tìm thấy tới lúc đó.

**Tính tay.** Một lớp, 3 đối tượng thật, 5 phát hiện sắp theo điểm: TP, TP, FP, TP, FP.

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
<figcaption>Hình 4. Đường precision–recall của ví dụ tính tay (tính toán). False positive ở thứ hạng 3 làm đường thô bị lõm xuống; phép nội suy nâng chỗ lõm lên 0.75, mức precision đạt được về sau ở recall đầy đủ. AP là diện tích dưới đường bậc thang.</figcaption>
</figure>

Có hai quy ước chiếm ưu thế:

- **PASCAL VOC: AP@0.5.** Một ngưỡng IoU duy nhất, 0.5 (benchmark năm 2007 lấy mẫu đường cong tại 11 mức recall; các năm sau dùng toàn bộ diện tích). Một khung nằm đại khái đúng chỗ là được tính.
- **COCO: AP@[.5:.95].** AP được tính tại mười ngưỡng IoU, 0.50, 0.55, ..., 0.95, rồi lấy trung bình, sau đó lấy trung bình qua 80 lớp (COCO gọi con số này đơn giản là "AP"). Một khung phải thật khít mới được điểm cao ở các ngưỡng cao. COCO cũng báo cáo AP50, AP75 và AP cho vật nhỏ, vừa và lớn (diện tích dưới $$32^2$$ pixel, giữa $$32^2$$ và $$96^2$$, trên $$96^2$$), với tối đa 100 phát hiện mỗi ảnh.

Cùng một detector có thể đạt 0.60 theo AP@0.5 và 0.40 theo AP của COCO, nên luôn nói rõ một con số thuộc loại nào. So một AP@0.5 của bài báo này với một AP của COCO ở bài báo khác là lỗi hay gặp.

## Phát hiện open-vocabulary {#open-vocabulary-detection}
Mọi detector cho tới đây chỉ biết một danh sách cố định gồm $$K$$ lớp; thêm một lớp mới nghĩa là phải gán nhãn thêm khung và huấn luyện tiếp. Một detector **open-vocabulary** (từ vựng mở) thì nhận tên các lớp dưới dạng văn bản ngay lúc chạy. Trọng số của bộ phân loại $$K$$ lớp được thay bằng embedding văn bản của các tên đó, nên mỗi khung được chấm điểm theo mức độ khớp giữa đặc trưng của nó và từng tên: chính là bộ phân loại zero-shot của [[CLIP]], áp dụng cho từng khung thay vì cả bức ảnh. OWL-ViT (2022) làm điều này với một mô hình ảnh–văn bản được pretrain theo kiểu contrastive, giống CLIP. Grounding DINO (2023) đưa văn bản vào một detector kiểu DETR (chữ DINO ở đây là một biến thể của DETR, không phải phương pháp self-supervised cùng tên) và đạt 52.5 AP trên COCO mà không dùng dữ liệu huấn luyện nào của COCO.

Các mô hình này hữu ích nhất khi chưa có nhãn: gõ tên lớp, nhận về các khung, rồi sửa khung thay vì vẽ từ đầu. Tuy vậy, chúng chủ yếu mạnh với các vật thông thường. Trên [Roboflow100-VL](https://arxiv.org/abs/2505.20612), gồm 100 tập dữ liệu với nhiều lớp lạ, Grounding DINO đạt 16 mAP khi chỉ được cho tên lớp, còn YOLO cỡ nhỏ nhất, huấn luyện trên các khung của từng tập, đạt 55. Khi danh sách lớp đã cố định và đã có khung gán nhãn, hãy huấn luyện trên các khung đó.

## Những lỗi thường gặp {#pitfalls}
- **Định dạng khung.** Hai góc hay chiều rộng–chiều cao, tâm hay góc, pixel hay chuẩn hóa, $$(x, y)$$ hay $$(\text{row}, \text{col})$$: một chỗ lệch cho mAP gần bằng không, hoặc tệ hơn, một con số trông hợp lý nhưng sai. Hãy vẽ vài khung dự đoán và khung thật lên ảnh trước khi tin bất kỳ con số nào.
- **Phép tăng cường dữ liệu phải dịch chuyển cả khung.** Lật, cắt hay đổi kích thước ảnh mà không áp cùng phép biến đổi cho các khung của nó sẽ âm thầm làm hỏng nhãn; khung bị cắt ngang phải được cắt gọn hoặc bỏ đi.
- **Vật nhỏ.** Ở stride 16 hay 32, một vật 20 pixel chỉ phủ một hai ô của feature map. Hãy dùng độ phân giải đầu vào cao hơn, một feature pyramid, hoặc chia ảnh lớn thành các ô (ảnh hàng không và ảnh vệ tinh thường cần chia ô, kèm NMS qua đường biên giữa các ô).
- **Anchor không hợp với dữ liệu.** Kích thước và tỉ lệ anchor mặc định đến từ COCO; những vật rất mảnh (cột điện, dòng chữ) hay rất nhỏ (xe cộ trong ảnh vệ tinh) có thể không khớp anchor nào trên ngưỡng dương và không bao giờ được học.
- **Ngưỡng NMS** đánh đổi giữa bản trùng và hàng xóm bị gộp; hãy tinh chỉnh nó trên dữ liệu validation cho các cảnh đông đúc.
- **mAP không phải là một thiết lập triển khai.** mAP tích phân qua mọi ngưỡng điểm, dùng cả những phát hiện có điểm rất thấp. Một hệ thống triển khai cần một ngưỡng điểm duy nhất, chọn trên dữ liệu validation theo mức precision hay recall mà ứng dụng cần.
- **Tính nhất quán của nhãn.** Một chiếc xe bị che một nửa có được gán khung không, và khung được vẽ khít đến đâu, mỗi người gán nhãn làm một khác; ở các ngưỡng IoU khắt khe của COCO, nhiễu này giới hạn mức AP có thể đạt. [[Data Quality]] bàn về nhiễu nhãn nói chung.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Tính IoU của $$A = (0, 0, 4, 4)$$ và $$B = (1, 1, 5, 5)$$. $$B$$ có được tính là trúng ở ngưỡng 0.5 không?</summary>

Phần giao là $$(1, 1, 4, 4)$$, diện tích $$3 \times 3 = 9$$. Phần hợp là $$16 + 16 - 9 = 23$$, nên $$\mathrm{IoU} = 9/23 = 0.39$$. Dưới 0.5, nên không trúng, dù $$B$$ chỉ lệch một đơn vị theo mỗi chiều.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong ví dụ NMS, điều gì thay đổi nếu ngưỡng IoU là 0.78 thay vì 0.5?</summary>

B có IoU 0.80 với A, vẫn trên 0.78, nên bị bỏ. D có IoU 0.75 với A, giờ dưới ngưỡng, nên còn lại; sau đó nó được so với C (IoU 0.02) và được giữ. Kết quả là A, C và D: chiếc xe bên trái bị phát hiện hai lần, và bản trùng D trở thành một false positive khi tính mAP.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao detector một giai đoạn thua detector hai giai đoạn cho tới khi có focal loss, và focal loss thay đổi điều gì?</summary>

Một detector dày đặc chấm điểm cỡ 100,000 anchor mỗi ảnh, gần như tất cả là nền dễ. Rất nhiều loss cross-entropy nhỏ của chúng lấn át gradient, nên quá trình huấn luyện dồn công sức vào những mẫu nó đã làm đúng. Detector hai giai đoạn tránh được điều này vì giai đoạn đề xuất đã loại bỏ phần lớn nền từ trước. Focal loss nhân mỗi số hạng với $$(1 - p_t)^\gamma$$, thu nhỏ loss của các mẫu đã phân loại tốt (nhân $$10^{-4}$$ tại $$p_t = 0.99$$ với $$\gamma = 2$$), nên các mẫu khó dẫn dắt việc học.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">DETR không dùng NMS. Điều gì trong quá trình huấn luyện ngăn nó dự đoán cùng một đối tượng hai lần?</summary>

Phép ghép Hungarian một-một. Mỗi đối tượng thật được ghép với đúng một dự đoán; dự đoán thứ hai của cùng đối tượng không được ghép và bị huấn luyện về "no object", nên bản trùng bị phạt trực tiếp. Self-attention giữa các object query cho phép chúng phối hợp xem query nào nhận đối tượng nào.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một bài báo báo cáo 0.62 mAP cho detector X; một bài khác báo cáo 0.45 AP trên COCO cho detector Y. X có tốt hơn không?</summary>

Không thể biết. 0.62 có thể là AP@0.5 (kiểu PASCAL), còn AP của COCO lấy trung bình qua các ngưỡng IoU từ 0.5 đến 0.95 và luôn thấp hơn với cùng một detector. Tập dữ liệu cũng có thể khác nhau. Chỉ so các con số được tính với cùng thước đo, cùng ngưỡng IoU và cùng tập test.

</details>

## Tìm hiểu thêm {#learn-more}
- [Ren et al., Faster R-CNN](https://arxiv.org/abs/1506.01497): region proposal network, anchor và cách tham số hóa khung được dùng trong bài này.
- [Redmon et al., You Only Look Once](https://arxiv.org/abs/1506.02640): YOLO đầu tiên, một trình bày ngắn gọn, dễ đọc về phát hiện một giai đoạn.
- [Lin et al., Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002): RetinaNet và lập luận về mất cân bằng lớp.
- [Carion et al., End-to-End Object Detection with Transformers](https://arxiv.org/abs/2005.12872): DETR, dự đoán tập hợp và ghép cặp Hungarian.
- [Liu et al., Grounding DINO](https://arxiv.org/abs/2303.05499): một detector kiểu DETR nhận tên lớp hoặc cụm từ dưới dạng văn bản.
- [COCO detection evaluation](https://cocodataset.org/#detection-eval): định nghĩa chính thức của AP, AP50, AP75 và cách chia theo vật nhỏ/vừa/lớn.
