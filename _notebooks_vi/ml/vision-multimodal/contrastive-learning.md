---
title: Contrastive Learning
subtitle: "Học tương phản"
updated: 2027-01-01
order: 2
tags: [self-supervised, representation-learning]
aliases: [InfoNCE, SimCLR]
parents: [Loss Functions]
---
> **Vì sao quan trọng?** Nhãn rất đắt (một chuyên gia có thể mất vài phút cho mỗi ảnh), còn ảnh chưa gán nhãn thì gần như miễn phí. Contrastive learning (học tương phản) huấn luyện một encoder mà không cần nhãn nào: làm cho hai view của cùng một ảnh nằm gần nhau trong không gian embedding, còn view của các ảnh khác nhau thì nằm xa nhau. Loss đứng sau nó, InfoNCE, thực chất chỉ là softmax cross-entropy trên các độ tương đồng, và chính loss này huấn luyện [[CLIP]], các dense retriever và nhiều encoder ảnh self-supervised.

**Cần biết trước:** [[Loss Functions]] · [[Cosine Similarity]] · [[Softmax]] · [[Cross-Entropy and KL Divergence]] · [[Embeddings]] · [[Mutual Information]] · [[Vision Transformer]]<br>**Đọc tiếp:** [[CLIP]] · [[Vision-Language Models]] · [[Self-Supervised Learning]] · [[Multiple Instance Learning]] · [[Retrieval-Augmented Generation]] · [[Collective Communication]]
{: .nb-path}

## Mẫu dương và mẫu âm {#positives-and-negatives}
Hãy đưa cho ai đó xem hai bức ảnh: một con chó được cắt sát, và cũng con chó đó nhưng chụp xa hơn, màu sắc bị lệch đi. Họ nói ngay "cùng một con chó", vì họ bỏ qua cách cắt và màu sắc, chỉ nhìn vào điều quan trọng. Contrastive learning biến việc này thành một trò chơi cho mạng nơ-ron: trong một batch gồm các ảnh đã qua augmentation (các phép biến đổi ngẫu nhiên như cắt, đổi màu), **với mỗi view, hãy tìm ra view cùng cặp với nó trong số tất cả các view còn lại**. Muốn thắng, encoder phải giữ lại những gì vẫn còn sau augmentation (hình dạng, kết cấu bề mặt, vật đó là gì) và bỏ đi những gì không còn (vị trí cắt chính xác, ám màu).

View cùng cặp đó là **mẫu dương (positive)**; mọi ảnh khác trong batch là **mẫu âm (negative)**. Nếu chỉ kéo các mẫu dương lại gần nhau, mọi thứ sẽ sụp về một điểm duy nhất; chính các mẫu âm giữ cho không gian embedding được trải rộng ra.

## InfoNCE là bài toán phân loại bằng softmax {#infonce-is-softmax-classification}
Một encoder $$f$$ (ResNet hoặc [[ViT]]) cho ra biểu diễn $$h = f(x)$$; một projection head nhỏ dạng MLP $$g$$ cho ra $$z = g(h)$$, được chuẩn hóa về độ dài bằng 1. Độ tương đồng dùng ở đây là cosine similarity, $$\mathrm{sim}(u, v) = u^\top v / (\lVert u \rVert \lVert v \rVert)$$.

**InfoNCE như một bài toán phân loại.** Lấy một mẫu neo (anchor) $$q$$, mẫu dương của nó $$k^+$$ và $$K$$ mẫu âm $$k_1, \dots, k_K$$. Biến các độ tương đồng thành logit bằng một **nhiệt độ (temperature)** $$\tau$$, $$s_k = \mathrm{sim}(q, k)/\tau$$, rồi hỏi: "trong $$K+1$$ ứng viên, đâu là mẫu dương?" Đó là một bài toán phân loại $$(K+1)$$ lớp, nên ta dùng [[Softmax]] cộng với [[Cross-Entropy]], với mẫu dương là lớp đúng:

$$
\mathcal{L}_{\text{InfoNCE}} = -\log \frac{\exp(\mathrm{sim}(q, k^+)/\tau)}{\exp(\mathrm{sim}(q, k^+)/\tau) + \sum_{i=1}^{K} \exp(\mathrm{sim}(q, k_i)/\tau)} .
$$

Gradient của nó chính là gradient quen thuộc của softmax, "dự đoán trừ giá trị đúng", chia cho $$\tau$$:

$$
\frac{\partial \mathcal{L}}{\partial\, \mathrm{sim}(q, k)} = \frac{p_k - \mathbb{1}[k = k^+]}{\tau}, \qquad p_k = \mathrm{softmax}(s)_k .
$$

Vậy mỗi mẫu âm bị đẩy ra xa theo tỉ lệ với phần xác suất mà nó "giành" được: **mẫu âm khó (hard negative)**, tức giống nhưng sai, nhận phần lớn gradient.

## Tính tay một batch ba ảnh {#a-three-image-batch-by-hand}
Ba ảnh (chó, mèo, hổ), mỗi ảnh hai view. Hàng là view 1, cột là view 2; đường chéo chứa các mẫu dương. Các cosine similarity:

$$
S = \begin{pmatrix} 0.9 & 0.2 & 0.1 \\ 0.3 & 0.8 & 0.4 \\ 0.0 & 0.5 & 0.7 \end{pmatrix}, \qquad \tau = 0.5 \;\Rightarrow\; S/\tau = \begin{pmatrix} 1.8 & 0.4 & 0.2 \\ 0.6 & 1.6 & 0.8 \\ 0.0 & 1.0 & 1.4 \end{pmatrix} .
$$

(Để đơn giản, mẫu âm ở đây chỉ là view 2 của các ảnh khác, giống như trong [[CLIP]]; SimCLR đầy đủ còn dùng cả các mẫu âm cùng view.)

1. **Lấy mũ từng hàng.** chó: $$(6.050, 1.492, 1.221)$$, tổng 8.763. mèo: $$(1.822, 4.953, 2.226)$$, tổng 9.001. hổ: $$(1.000, 2.718, 4.055)$$, tổng 7.774.
2. **Softmax.** chó: $$(0.690, 0.170, 0.139)$$; mèo: $$(0.202, 0.550, 0.247)$$; hổ: $$(0.129, 0.350, 0.522)$$.
3. **Loss của mỗi hàng** $$= -\log p_{\text{positive}}$$: chó $$-\log 0.690 = 0.371$$, mèo $$0.597$$, hổ $$0.651$$. Trung bình $$\mathcal{L} = 0.540$$, thấp hơn hẳn mức đoán ngẫu nhiên $$\log 3 = 1.099$$.
4. **Gradient của hàng mèo** theo các độ tương đồng của nó, $$(p - e_{\text{cat}})/\tau = (0.405, -0.899, 0.495)$$: tăng ô mèo–mèo, và đẩy mạnh nhất vào view của hổ (0.495), mẫu âm dễ nhầm nhất.

## Nhiệt độ {#temperature}
Cosine nằm giữa −1 và 1, mà softmax cần những khoảng cách lớn hơn thế mới tự tin được. Lấy trường hợp tốt nhất có thể: mẫu dương có cosine 1 và cả 255 mẫu âm có cosine 0. Không có nhiệt độ ($$\tau = 1$$), mẫu dương nhận

$$
p^+ = \frac{e^{1}}{e^{1} + 255 \cdot e^{0}} = 0.01 .
$$

Encoder đã làm đúng mọi thứ mà loss vẫn lớn. Nếu trước đó chia các cosine cho $$\tau = 0.1$$, các logit thành 10 và 0, và mẫu dương nhận $$p^+ = 0.99$$.

**$$\tau$$ nhỏ còn quyết định mẫu nào bị đẩy.** Nó làm softmax nhọn hơn, nên gradient dồn vào các mẫu âm khó nhất. Trong ví dụ trên, cùng ma trận $$S$$ nhưng với $$\tau = 0.1$$ cho loss từng hàng là $$(0.001, 0.025, 0.128)$$, trung bình 0.051: chỉ còn hàng hổ, nơi view của mèo đạt 0.5, là còn đóng góp đáng kể. Với $$\tau = 1$$, trung bình là 0.776 và ngay cả hàng chó vốn dễ vẫn còn loss 0.666.

**Nhỏ quá cũng không tốt.** Huấn luyện mất ổn định và đẩy những ảnh thật sự giống nhau ra quá xa. SimCLR thấy các giá trị khoảng 0.1 đến 0.5 cho kết quả tốt; [[CLIP]] thì học luôn $$\tau$$.

<figure class="nb-fig">
<div class="nb-widget" data-widget="contrastive" data-config='{"rows":["dog","cat","tiger"],"cols":["dog","cat","tiger"],"sim":[[0.9,0.2,0.1],[0.3,0.8,0.4],[0.0,0.5,0.7]],"temperature":0.5,"title_rows":"view 1","title_cols":"view 2"}'></div>
<figcaption>Thử xem: ví dụ tính tay ở trên dưới dạng widget. Kéo nhiệt độ từ 0.5 xuống 0.1 và quan sát hàng chó và hàng mèo gần như thành one-hot, trong khi hàng hổ, với mẫu âm khó của nó, giữ phần lớn loss.</figcaption>
</figure>

## InfoNCE là cận dưới của thông tin tương hỗ {#infonce-bounds-mutual-information}
Cái tên có hai phần. **NCE** là noise-contrastive estimation, một cách cũ hơn để khớp mô hình: huấn luyện nó phân biệt dữ liệu thật với các mẫu nhiễu. Ở đây các mẫu âm đóng vai nhiễu. **Info** là thông tin tương hỗ ([[Mutual Information]]), đo xem biết một view thì cho ta biết bao nhiêu về view kia. Loss thấp bảo đảm rằng hai view có chung ít nhất một lượng thông tin nhất định.

Lấy một anchor có 255 mẫu âm. Một encoder chưa biết gì cho cả 256 ứng viên cùng một độ tương đồng, và loss của nó là $$\log 256 = 5.55$$. (Khi dùng logarit tự nhiên, đơn vị gọi là nat.) Giả sử huấn luyện đưa loss xuống 2.0. Giờ encoder tìm ra cặp tốt hơn nhiều so với đoán mò, và điều này chỉ có thể xảy ra nếu hai view mang thông tin chung. Van den Oord và cộng sự đã chỉ ra lượng thông tin tối thiểu đó: ít nhất bằng mức giảm của loss, ở đây là $$5.55 - 2.0 = 3.55$$ nat. Tổng quát, với $$K$$ mẫu âm,

$$
I(q; k^+) \ge \log(K+1) - \mathcal{L}_{\text{InfoNCE}} .
$$

Vậy cực tiểu hóa loss sẽ nâng một cận dưới của thông tin tương hỗ giữa hai view. Loss không thể xuống dưới 0, nên cận này không bao giờ vượt quá $$\log(K+1)$$; càng nhiều mẫu âm thì cận này có thể càng cao.

## Vì sao nhiều mẫu âm lại có ích {#why-more-negatives-help}
Có hai lý do.

**Nhiệm vụ khó hơn và dạy được nhiều hơn.** Tìm ra cặp trong 256 ứng viên dễ hơn trong 16,383 ứng viên, con số ứng với batch 8192 ảnh của SimCLR ($$K = 2N - 2 = 16{,}382$$ mẫu âm). Loss ở mức ngẫu nhiên $$\log(K+1)$$, cũng là trần của cận thông tin tương hỗ, tăng từ 5.55 nat lên 9.70 nat.

**Mẫu âm khó thì hiếm.** Gradient chủ yếu đến từ những mẫu âm trông giống anchor. Giả sử cứ 1,000 ảnh mới có 1 ảnh thật sự dễ gây nhầm với một anchor cho trước. Khi đó một batch có 255 mẫu âm trung bình chỉ chứa 0.26 ảnh như vậy, nên phần lớn anchor không có ảnh nào. Một batch có 16,382 mẫu âm chứa khoảng 16 ảnh. Batch nhỏ gần như toàn mẫu âm dễ, với gradient gần bằng không.

Cái giá phải trả là bộ nhớ: activation của encoder cho cả batch phải được giữ lại để chạy lượt backward. Đó là lý do MoCo ([bên dưới](#methods-after-simclr)) giữ một hàng đợi các embedding cũ thay vì dùng batch lớn.

<figure class="nb-fig">
<img src="/assets/img/notebook/contrastive-learning-batch-size.png" alt="Biểu đồ cột nhóm thể hiện độ chính xác top-1 (50 đến 70 phần trăm) theo số epoch huấn luyện từ 100 đến 1000, mỗi nhóm có sáu cột ứng với kích thước batch từ 256 đến 8192. Ở 100 epoch, độ chính xác tăng từ khoảng 57.5 với batch 256 lên khoảng 64.8 với batch 8192; ở 1000 epoch, mọi kích thước batch đều nằm trong khoảng 67 đến 69." width="560" loading="lazy">
<figcaption>Hình 1. Kích thước batch trong SimCLR: độ chính xác top-1 khi đánh giá tuyến tính (linear evaluation) trên ImageNet (ResNet-50) với batch từ 256 đến 8192 và từ 100 đến 1000 epoch huấn luyện. Batch lớn hơn, tức nhiều mẫu âm hơn cho mỗi anchor, có ích nhất khi huấn luyện ngắn (khoảng 57.5% so với 64.8% ở 100 epoch); khi huấn luyện lâu hơn, khoảng cách thu hẹp lại, vì nhiều epoch hơn cũng cho mỗi ảnh gặp nhiều mẫu âm hơn.
<span class="nb-credit">Nguồn: Chen et al. (2020), <a href="https://arxiv.org/abs/2002.05709">A Simple Framework for Contrastive Learning of Visual Representations</a>, Fig. 9.</span></figcaption>
</figure>

Một hệ quả: đừng so sánh loss giữa các kích thước batch hay các nhiệt độ khác nhau. Mức ngẫu nhiên $$\log(K+1)$$ thay đổi theo $$K$$; thay vào đó, hãy so sánh độ chính xác của linear probe.

Khi huấn luyện batch lớn trên nhiều GPU, ta phải gom embedding từ mọi thiết bị để mỗi anchor thấy được tất cả các mẫu âm ([[Collective Communication]]).

## Công thức của SimCLR {#the-simclr-recipe}
**NT-Xent.** Trong SimCLR, một batch $$N$$ ảnh cho ra $$2N$$ view đã augmentation. Với một cặp dương $$(i, j)$$, toàn bộ $$2N - 2$$ view còn lại là mẫu âm:

$$
\ell_{i,j} = -\log \frac{\exp(\mathrm{sim}(z_i, z_j)/\tau)}{\sum_{k=1}^{2N} \mathbb{1}[k \ne i]\, \exp(\mathrm{sim}(z_i, z_k)/\tau)}, \qquad \mathcal{L} = \frac{1}{2N} \sum_{\text{pairs}} \big(\ell_{i,j} + \ell_{j,i}\big) .
$$

<figure class="nb-fig">
<svg viewBox="0 0 620 220" width="620" role="img" aria-label="SimCLR: một ảnh, hai phép augmentation ngẫu nhiên, encoder f và projection g dùng chung, hai đầu ra được kéo lại gần nhau">
<rect class="fm" x="20" y="90" width="60" height="40"/><text class="t tc" x="50" y="115">x</text>
<line class="ax" x1="80" y1="100" x2="128" y2="55"/><path class="ax" d="M120,56 L128,55 L125,63"/>
<line class="ax" x1="80" y1="120" x2="128" y2="165"/><path class="ax" d="M125,157 L128,165 L120,164"/>
<text class="ts" x="76" y="70">t ~ T</text><text class="ts" x="76" y="160">t′ ~ T</text>
<rect class="cm" x="132" y="35" width="70" height="40"/><text class="t tc" x="167" y="60">view x̃ᵢ</text>
<rect class="cm" x="132" y="145" width="70" height="40"/><text class="t tc" x="167" y="170">view x̃ⱼ</text>
<line class="ax" x1="202" y1="55" x2="234" y2="55"/><path class="ax" d="M227,51 L234,55 L227,59"/>
<line class="ax" x1="202" y1="165" x2="234" y2="165"/><path class="ax" d="M227,161 L234,165 L227,169"/>
<rect class="fm" x="238" y="35" width="70" height="40"/><text class="t tc" x="273" y="60">f (enc.)</text>
<rect class="fm" x="238" y="145" width="70" height="40"/><text class="t tc" x="273" y="170">f (enc.)</text>
<text class="ts tc" x="273" y="113">chung trọng số</text>
<line class="ax" x1="308" y1="55" x2="350" y2="55"/><path class="ax" d="M343,51 L350,55 L343,59"/><text class="ts tc" x="328" y="48">hᵢ</text>
<line class="ax" x1="308" y1="165" x2="350" y2="165"/><path class="ax" d="M343,161 L350,165 L343,169"/><text class="ts tc" x="328" y="158">hⱼ</text>
<rect class="fm" x="354" y="35" width="70" height="40"/><text class="t tc" x="389" y="60">g (head)</text>
<rect class="fm" x="354" y="145" width="70" height="40"/><text class="t tc" x="389" y="170">g (head)</text>
<line class="ax" x1="424" y1="55" x2="456" y2="55"/><path class="ax" d="M449,51 L456,55 L449,59"/>
<line class="ax" x1="424" y1="165" x2="456" y2="165"/><path class="ax" d="M449,161 L456,165 L449,169"/>
<circle class="f1" cx="466" cy="55" r="6"/><text class="t" x="478" y="60">zᵢ</text>
<circle class="f1" cx="466" cy="165" r="6"/><text class="t" x="478" y="170">zⱼ</text>
<line class="c3 thick" x1="466" y1="66" x2="466" y2="154"/>
<path class="c3 thick" d="M461,74 L466,66 L471,74 M461,146 L466,154 L471,146"/>
<text class="ts" x="478" y="104">kéo lại gần</text><text class="ts" x="478" y="119">(cặp dương)</text>
<text class="ts" x="20" y="210">Mọi view khác trong batch là mẫu âm: đẩy zᵢ ra xa 2N − 2 điểm đó.</text>
</svg>
<figcaption>Hình 2. Công thức của SimCLR. Hai phép augmentation ngẫu nhiên của cùng một ảnh đi qua cùng một encoder f và cùng một projection head g; loss kéo hai đầu ra lại gần nhau và đẩy chúng ra xa mọi view khác trong batch. Sau khi huấn luyện, g bị bỏ đi và h = f(x) là biểu diễn được dùng.</figcaption>
</figure>

**Điều gì làm SimCLR hiệu quả.** (1) Augmentation mạnh: cắt ngẫu nhiên rồi đổi kích thước kèm lật ảnh, làm nhiễu màu (colour jitter), chuyển ngẫu nhiên sang ảnh xám, làm mờ Gauss; cặp quan trọng nhất là *cắt cộng với làm méo màu*, vì nếu không làm méo màu thì chỉ cần so histogram màu là đã ghép được các view. (2) Projection head phi tuyến: loss được áp lên $$z$$, nhưng $$h$$ (trước head) mới là biểu diễn tốt hơn cho các tác vụ phía sau, nên head bị bỏ đi. (3) Nhiều mẫu âm: batch hàng nghìn ảnh (tới 8192 trong bài báo). Chất lượng được đo bằng một **linear probe**: đóng băng $$f$$, chỉ huấn luyện một bộ phân loại tuyến tính đặt bên trên.

<figure class="nb-fig">
<img src="/assets/img/notebook/contrastive-learning-augmentations.jpg" alt="Mười phiên bản của một bức ảnh chú chó trên bãi cỏ: (a) ảnh gốc, (b) cắt và đổi kích thước, (c) cắt, đổi kích thước và lật, (d) bỏ màu thành ảnh xám, (e) nhiễu màu, (f) xoay, (g) cutout bằng một ô vuông xám, (h) nhiễu Gauss, (i) làm mờ Gauss, (j) lọc cạnh Sobel." width="640" loading="lazy">
<figcaption>Hình 3. Các phép augmentation được khảo sát cho SimCLR, áp lên cùng một ảnh. Hai lần rút ngẫu nhiên từ một họ phép biến đổi như vậy cho ra hai view của một cặp dương, mà encoder phải ánh xạ về gần nhau; vì vậy những gì augmentation làm thay đổi (vị trí, tỉ lệ, màu sắc) chính là những gì biểu diễn học cách bỏ qua. Công thức cuối cùng chỉ dùng cắt kèm lật và đổi kích thước, làm méo màu và làm mờ.
<span class="nb-credit">Nguồn: Chen et al. (2020), <a href="https://arxiv.org/abs/2002.05709">A Simple Framework for Contrastive Learning of Visual Representations</a>, Fig. 4. Ảnh gốc của Von.grzanka, CC BY.</span></figcaption>
</figure>

Vậy đừng dùng đầu ra của projection cho các tác vụ phía sau: $$z$$ được tinh chỉnh để bất biến với augmentation nên đã mất bớt thông tin; hãy dùng $$h$$.

## Lối tắt và mẫu âm giả {#shortcuts-and-false-negatives}
- **Mẫu âm giả (false negative).** Hai ảnh khác nhau của cùng một lớp (hoặc hai khung hình gần như giống hệt nhau trong một video) vẫn bị coi là mẫu âm và bị đẩy ra xa nhau; điều này hay gặp ở dữ liệu có nhiều mẫu trông na ná nhau, như khung hình video, ảnh vệ tinh hay ảnh y khoa.
- **Lối tắt (shortcut).** Nếu có một dấu hiệu rẻ tiền đủ để nhận ra view cùng cặp (histogram màu, watermark của máy ảnh, thống kê batch norm bị rò rỉ trong cùng một thiết bị), mạng sẽ học dấu hiệu đó thay vì nội dung. Vì lý do này, SimCLR dùng làm méo màu và batch norm được đồng bộ giữa các thiết bị.

## Các phương pháp sau SimCLR {#methods-after-simclr}
Các họ phương pháp khác giữ nguyên ý tưởng nhưng thay đổi cách lấy mẫu âm. MoCo giữ một hàng đợi (queue) các embedding cũ, sinh ra từ một encoder được cập nhật chậm, thay vì dùng một batch khổng lồ. BYOL và DINO bỏ hẳn mẫu âm: một mạng student (mạng trò) học cách khớp với đầu ra của một teacher (mạng thầy), vốn là trung bình trượt thay đổi chậm của chính student. Chỉ riêng teacher thay đổi chậm thì chưa ngăn được sụp đổ (collapse). BYOL còn cần thêm một predictor nhỏ ở phía student, còn DINO căn giữa và làm sắc đầu ra của teacher ([[Self-Supervised Learning]] giải thích vì sao). DINOv2 (2023) và DINOv3 (2025), những lựa chọn phổ biến hiện nay khi cần một encoder ảnh đóng băng, phát triển từ họ cuối cùng này.

<figure class="nb-fig">
<img src="/assets/img/notebook/contrastive-learning-moco.svg" alt="Sơ đồ: x-query đi qua một encoder để thành q; các key x0, x1, x2 và nhiều key khác đi qua một momentum encoder để thành k0, k1, k2 được giữ trong một hàng đợi; q và các key gặp nhau ở một phép tính độ tương đồng đưa vào contrastive loss." width="320" loading="lazy">
<figcaption>Hình 4. MoCo. Query (một view của một ảnh) đi qua encoder đang được huấn luyện. Các key, gồm mẫu dương cùng cặp với nó và rất nhiều mẫu âm, đến từ một momentum encoder, tức một trung bình trượt cập nhật chậm của query encoder và không nhận gradient; các key được giữ trong một hàng đợi trải dài qua nhiều batch trước đó. Hàng đợi cho ta nhiều mẫu âm mà không cần batch khổng lồ, còn encoder cập nhật chậm giữ cho các key trong hàng đợi vẫn so sánh được với nhau.
<span class="nb-credit">Nguồn: He et al. (2019), <a href="https://arxiv.org/abs/1911.05722">Momentum Contrast for Unsupervised Visual Representation Learning</a>, Fig. 1.</span></figcaption>
</figure>

## Encoder contrastive ở các bài sau {#contrastive-encoders-in-later-chapters}
- [[CLIP]] là InfoNCE trong đó hai "view" là một bức ảnh và chú thích của nó, áp dụng theo cả hai chiều.
- [[Vision-Language Models]] thường bắt đầu từ một encoder ảnh được huấn luyện bằng contrastive learning.
- [[Multiple Instance Learning]] cần một embedding cho mỗi instance; khi các instance là các mảnh (patch) của những ảnh rất lớn, các encoder self-supervised được huấn luyện trên hàng triệu patch chưa gán nhãn cùng lĩnh vực (bằng contrastive learning hoặc teacher–student) thường cho kết quả tốt hơn đặc trưng ImageNet.
- Các retriever trong [[Retrieval-Augmented Generation]] được huấn luyện theo cùng cách: một câu hỏi và đoạn văn liên quan là cặp dương, các đoạn văn khác trong batch là mẫu âm.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một anchor có cosine 0.8 với mẫu dương của nó, và 0.4, 0.0 với hai mẫu âm. Với $$\tau = 0.5$$, loss InfoNCE của nó bằng bao nhiêu, và mẫu âm nào bị đẩy mạnh hơn?</summary>

Các logit là $$(1.6, 0.8, 0.0)$$, tổng các lũy thừa là $$4.953 + 2.226 + 1.000 = 8.179$$. Vậy $$p^+ = 0.606$$ và $$\mathcal{L} = -\log 0.606 = 0.50$$. Hai mẫu âm nhận xác suất 0.272 và 0.122, nên mẫu âm có cosine 0.4 bị đẩy mạnh gấp hơn hai lần (gradient $$0.544$$ so với $$0.245$$).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao một phương pháp contrastive không thể chỉ kéo hai view của mỗi ảnh lại gần nhau mà bỏ qua các mẫu âm?</summary>

Vì khi đó encoder có thể ánh xạ mọi ảnh về cùng một điểm: mọi cặp dương đều khớp hoàn hảo, còn biểu diễn thì không mang thông tin gì. Chính các mẫu âm ở mẫu số của InfoNCE giữ các ảnh khác nhau ở xa nhau và giữ cho không gian embedding được trải rộng. Các phương pháp không dùng mẫu âm phải có cơ chế khác để tránh sự sụp đổ này: một teacher thay đổi chậm đi kèm một predictor ở phía student (BYOL), hoặc đi kèm việc căn giữa và làm sắc đầu ra của teacher (DINO).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Lần chạy A, với 255 mẫu âm cho mỗi anchor, kết thúc ở loss 2.0; lần chạy B, với 16,382 mẫu âm, kết thúc ở 3.0. Encoder của A có tốt hơn không?</summary>

Nhìn loss thì không biết được. Mức ngẫu nhiên $$\log(K+1)$$ là 5.55 nats với A và 9.70 nats với B, nên B đang giải một bài khó hơn. Hãy so sánh hai encoder bằng linear probe trên một tác vụ có nhãn (xem [Vì sao nhiều mẫu âm lại có ích](#why-more-negatives-help)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Sau khi huấn luyện SimCLR, bạn nên đưa vector nào vào bộ phân loại phía sau: đầu ra projection $$z$$ hay đầu ra encoder $$h$$?</summary>

$$h = f(x)$$. Loss khiến $$z$$ bất biến với augmentation, nên nó đã bỏ đi những thông tin (như màu sắc hay hướng) mà tác vụ phía sau có thể cần; projection head $$g$$ bị bỏ đi sau khi huấn luyện.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn huấn luyện SimCLR chỉ với phép cắt ngẫu nhiên làm augmentation. Encoder dễ tìm ra lối tắt nào?</summary>

Hai mảnh cắt từ cùng một bức ảnh có chung phân phối màu, nên encoder có thể tìm view cùng cặp bằng cách so histogram màu thay vì học hình dạng và vật thể. Đó là lý do SimCLR luôn đi kèm phép cắt với làm méo màu (xem [Lối tắt và mẫu âm giả](#shortcuts-and-false-negatives)).

</details>

## Tìm hiểu thêm {#learn-more}
- [Chen et al., A Simple Framework for Contrastive Learning (SimCLR)](https://arxiv.org/abs/2002.05709): Hình 2 và Mục 2.1 trình bày khung phương pháp và NT-Xent; các thí nghiệm ablation về augmentation và projection head là phần hay nhất.
- [Lilian Weng, Lil'Log](https://lilianweng.github.io/posts/2021-05-31-contrastive/): bài "Contrastive Representation Learning" tổng quan các loss (triplet, NCE, InfoNCE) và các phương pháp (SimCLR, MoCo, BYOL, CLIP).
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): Quyển 1, chương về học với ít mẫu có nhãn (self-supervised learning và contrastive learning).
- [CS231n](https://cs231n.github.io/): bài giảng về self-supervised learning (pretext task, các phương pháp contrastive).
