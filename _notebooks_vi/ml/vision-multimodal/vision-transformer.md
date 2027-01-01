---
title: Vision Transformer
updated: 2027-01-01
order: 1
tags: [vision, transformers]
aliases: [ViT]
---
> **Vì sao quan trọng?** Suốt một thập kỷ, thị giác máy tính gần như đồng nghĩa với [[Convolutional Neural Networks|CNN]]. Vision Transformer cho thấy bạn có thể cắt một bức ảnh thành các mảnh nhỏ (patch), coi mỗi patch như một từ, rồi đưa chuỗi đó vào một [[Transformer]] gần như không sửa đổi gì. Với đủ dữ liệu, nó ngang bằng hoặc vượt CNN, và vì ảnh giờ trông giống một chuỗi token, cùng một bộ máy đó vận hành [[CLIP]], [[Vision-Language Models]] và các patch encoder dùng trong [[Multiple Instance Learning]].

**Cần biết trước:** [[Transformer]] · [[Attention]] · [[Embeddings]] · [[Positional Encoding]] · [[Convolutional Neural Networks]] · [[Matrices]]<br>**Đọc tiếp:** [[Contrastive Learning]] · [[CLIP]] · [[Vision-Language Models]] · [[Multiple Instance Learning]] · [[FLOPs and Memory of a Transformer]] · [[Transfer Learning]] · [[Object Detection]] · [[Image Segmentation]]
{: .nb-path}

## Bức ảnh như một câu văn ghép từ các patch {#an-image-as-a-sentence-of-patches}
Transformer nhận vào một chuỗi vector. Với một câu văn thì dễ: mỗi token một vector. Còn một bức ảnh là một lưới pixel, và nếu mỗi pixel là một token thì quá nhiều: ảnh 224×224 có 50,176 pixel, mà chi phí attention lại tăng theo bình phương độ dài chuỗi.

Mẹo của ViT là **chia** bức ảnh thành các ô như tranh ghép mosaic. Cắt ảnh thành các ô vuông 16×16, duỗi mỗi ô thành một vector dài, rồi ánh xạ tuyến tính vector đó sang độ rộng của mô hình. Một ảnh 224×224 trở thành một "câu" gồm (224/16)² = 196 "từ hình ảnh". Cộng vào mỗi từ một vector vị trí học được để mô hình biết patch đó đến từ đâu, đặt thêm ở đầu một token học được ([CLS]) mà trạng thái cuối cùng của nó tóm tắt cả bức ảnh, rồi chạy một Transformer encoder tiêu chuẩn. Đó là tất cả các phần của mô hình.

<figure class="nb-fig">
<svg viewBox="0 0 620 230" width="620" role="img" aria-label="Pipeline của ViT: ảnh được cắt thành 9 patch, mỗi patch được chiếu thành một token, token CLS được đặt ở đầu, cộng thêm position embedding, đi qua Transformer encoder, head đặt trên đầu ra CLS">
<rect class="fm" x="20" y="50" width="90" height="90"/>
<path class="cm" d="M20,50 H110 V140 H20 Z M50,50 V140 M80,50 V140 M20,80 H110 M20,110 H110"/>
<text class="ts tc" x="35" y="69">1</text><text class="ts tc" x="65" y="69">2</text><text class="ts tc" x="95" y="69">3</text>
<text class="ts tc" x="35" y="99">4</text><text class="ts tc" x="65" y="99">5</text><text class="ts tc" x="95" y="99">6</text>
<text class="ts tc" x="35" y="129">7</text><text class="ts tc" x="65" y="129">8</text><text class="ts tc" x="95" y="129">9</text>
<text class="ts tc" x="65" y="160">ảnh, các patch P×P</text>
<line class="ax" x1="118" y1="95" x2="150" y2="95"/><path class="ax" d="M143,91 L150,95 L143,99"/>
<text class="ts" x="160" y="40">duỗi phẳng + chiếu tuyến tính E (dùng chung)</text>
<rect class="f2" x="160" y="78" width="24" height="34"/><text class="ts tc" x="172" y="70">cls</text>
<rect class="fm" x="188" y="78" width="248" height="34"/>
<path class="cm" d="M188,78 H436 V112 H188 Z M216,78 V112 M244,78 V112 M272,78 V112 M300,78 V112 M328,78 V112 M356,78 V112 M384,78 V112 M412,78 V112"/>
<text class="ts tc" x="200" y="99">1</text><text class="ts tc" x="228" y="99">2</text><text class="ts tc" x="256" y="99">3</text><text class="ts tc" x="284" y="99">4</text><text class="ts tc" x="312" y="99">5</text><text class="ts tc" x="340" y="99">6</text><text class="ts tc" x="368" y="99">7</text><text class="ts tc" x="396" y="99">8</text><text class="ts tc" x="424" y="99">9</text>
<text class="t tc" x="298" y="131">+</text>
<rect class="f3" x="160" y="138" width="276" height="12" fill-opacity="0.45"/>
<text class="ts tc" x="298" y="168">+ position embedding học được (mỗi ô một cái)</text>
<text class="ts tc" x="298" y="186">chuỗi N + 1 token, mỗi token rộng D</text>
<line class="ax" x1="442" y1="95" x2="470" y2="95"/><path class="ax" d="M463,91 L470,95 L463,99"/>
<rect class="fm" x="476" y="50" width="130" height="90"/>
<rect class="cm" x="476" y="50" width="130" height="90"/>
<text class="t tc" x="541" y="86">Transformer</text>
<text class="t tc" x="541" y="104">encoder × L</text>
<text class="ts tc" x="541" y="124">attention + MLP</text>
<line class="ax" x1="541" y1="140" x2="541" y2="168"/><path class="ax" d="M537,161 L541,168 L545,161"/>
<rect class="cm" x="476" y="172" width="130" height="40"/>
<text class="ts tc" x="541" y="189">head đặt trên [CLS]</text>
<text class="ts tc" x="541" y="204">→ logit các lớp</text>
</svg>
<figcaption>Hình 1. Toàn bộ ViT. Mỗi patch trở thành một token qua cùng một ánh xạ tuyến tính E; một token [CLS] học được (màu cam) được đặt ở đầu; position embedding (màu xanh lá) được cộng vào; một Transformer encoder tiêu chuẩn trộn tất cả các token; đầu ra tại [CLS] được đem đi phân loại.</figcaption>
</figure>

## Cắt patch và embedding {#patchify-and-embed}
Một ảnh $$x \in \mathbb{R}^{H \times W \times C}$$ được chia thành $$N$$ patch không chồng lấn, kích thước $$P \times P$$, mỗi patch được duỗi phẳng thành $$x_p^i \in \mathbb{R}^{P^2 C}$$:

$$
N = \frac{H W}{P^2}, \qquad \text{e.g. } \frac{224 \cdot 224}{16^2} = 14^2 = 196 \text{ patches, each of length } 16 \cdot 16 \cdot 3 = 768 .
$$

Một ma trận dùng chung $$E \in \mathbb{R}^{(P^2 C) \times D}$$ ánh xạ mỗi patch thành một token $$D$$ chiều. Một vector học được $$x_{\text{cls}}$$ được đặt ở đầu, và position embedding học được $$E_{\text{pos}} \in \mathbb{R}^{(N+1) \times D}$$ được cộng vào:

$$
z_0 = \big[\, x_{\text{cls}};\ x_p^1 E;\ x_p^2 E;\ \dots;\ x_p^N E \,\big] + E_{\text{pos}} .
$$

**Tính tay việc cắt patch cho một ảnh 4×4.** Một ảnh xám 4×4 với giá trị pixel từ 1 đến 16 (theo từng hàng) và $$P = 2$$ cho $$N = 16/4 = 4$$ patch, đọc theo thứ tự quét hàng (raster):

$$
\begin{pmatrix} 1 & 2 & 3 & 4 \\ 5 & 6 & 7 & 8 \\ 9 & 10 & 11 & 12 \\ 13 & 14 & 15 & 16 \end{pmatrix} \;\to\; x_p^1 = (1, 2, 5, 6),\ x_p^2 = (3, 4, 7, 8),\ x_p^3 = (9, 10, 13, 14),\ x_p^4 = (11, 12, 15, 16) .
$$

Lấy $$D = 2$$ và một phép chiếu mà cột thứ nhất lấy trung bình của patch, còn cột thứ hai đo "phải trừ trái":

$$
E = \begin{pmatrix} 0.25 & -0.5 \\ 0.25 & 0.5 \\ 0.25 & -0.5 \\ 0.25 & 0.5 \end{pmatrix}, \qquad x_p^1 E = (0.25 \cdot 14,\ 0.5 \cdot (2 - 1 + 6 - 5)) = (3.5,\ 1.0) .
$$

Bốn token là $$(3.5, 1)$$, $$(5.5, 1)$$, $$(11.5, 1)$$, $$(13.5, 1)$$: độ sáng khác nhau, còn độ dốc theo chiều ngang thì ở đâu cũng như nhau. Trong thực tế, $$E$$ được học, và các cột của nó cuối cùng trông giống các bộ lọc cạnh và bộ lọc màu, y như lớp đầu tiên của một CNN.

## Patch embedding là một phép tích chập có stride {#the-patch-embedding-is-a-strided-convolution}
Duỗi phẳng rồi nhân ma trận chính xác là thứ mà một phép tích chập với kích thước kernel $$P$$ và **stride** $$P$$ tính ra, và trong thực tế người ta cài đặt nó đúng như vậy. Xét một phép tích chập với $$C$$ kênh đầu vào và $$D$$ kênh đầu ra (bộ lọc), mỗi bộ lọc kích thước $$P \times P \times C$$:

- Tại một vị trí, mỗi bộ lọc lấy tích vô hướng với cửa sổ $$P \times P \times C$$ nằm bên dưới nó: $$P^2 C$$ phép nhân–cộng, cho ra một con số. Với $$D$$ bộ lọc ta có $$D$$ con số, giống hệt $$x_p^i E$$ khi cột $$j$$ của $$E$$ là bộ lọc $$j$$ được duỗi thành vector.
- Với stride $$P$$, bộ lọc mỗi lần nhảy qua trọn một patch, nên các cửa sổ lát kín bức ảnh mà không chồng lên nhau: đúng $$N$$ patch.
- Đầu ra là một lưới $$(H/P) \times (W/P) \times D$$; đọc nó theo từng hàng sẽ cho $$N$$ token.

Vậy số tham số là như nhau theo cả hai cách, $$P^2 C D$$ cộng thêm $$D$$ bias. Do đó ViT là một "CNN" chỉ có đúng một lớp tích chập với stride bằng kích thước kernel; mọi thứ phía sau là attention. Hãy để ý điều lớp này *không* làm: nó không bao giờ nhìn qua ranh giới giữa các patch, nên mọi tương tác giữa các patch kề nhau đều phải do attention học lấy.

## Một Transformer encoder tiêu chuẩn {#a-standard-transformer-encoder}
$$L$$ khối Transformer kiểu pre-norm (multi-head self-attention, rồi đến một MLP, mỗi phần có một kết nối tắt (residual connection) và layer norm):

$$
z'_\ell = \mathrm{MSA}(\mathrm{LN}(z_{\ell-1})) + z_{\ell-1}, \qquad z_\ell = \mathrm{MLP}(\mathrm{LN}(z'_\ell)) + z'_\ell, \qquad \ell = 1, \dots, L .
$$

## Token CLS hay mean pooling {#cls-token-or-mean-pooling}
Encoder cho ra $$N + 1$$ vector, nhưng bộ phân loại chỉ cần một. Có hai cách để có nó:

- **Token [CLS]** (mượn từ BERT). Token thêm vào này không tự mang nội dung ảnh nào. Ở mọi lớp nó attend vào tất cả các patch, nên nó có thể đóng vai một "ô tóm tắt" học được. Trạng thái cuối cùng của nó, $$y = \mathrm{LN}(z_L^0)$$, đi qua một head nhỏ (một lớp tuyến tính khi fine-tuning) để cho ra logit các lớp, đưa vào [[Softmax]].
- **Mean pooling** (global average pooling, như ở cuối ResNet). Bỏ [CLS] và lấy trung bình $$N$$ đầu ra của các patch: $$y = \mathrm{LN}\big(\tfrac{1}{N} \sum_{i=1}^{N} z_L^i\big)$$. Mọi patch đóng góp như nhau, và không cần thêm token nào.

Bài báo ViT thấy hai cách tốt ngang nhau, miễn là learning rate được chỉnh riêng cho từng cách. Cách thứ ba, attention pooling, học một vector query attend lên các đầu ra patch, tức một trung bình có trọng số với trọng số học được. Với các tác vụ cần biết *ở đâu* chứ không chỉ *là gì* (phân vùng, phát hiện vật thể, [[Vision-Language Models]]), người ta không pooling: giữ lại toàn bộ đầu ra của các patch.

## Kích thước mô hình và số token {#model-sizes-and-token-counts}
ViT-B/16 nghĩa là "mô hình Base, patch 16×16": $$L = 12$$, $$D = 768$$, 12 head, khoảng 86M tham số. ViT-L/16 có $$L = 24$$, $$D = 1024$$, khoảng 307M. Các biến thể "/14" (ViT-L/14 trong [[CLIP]]) dùng patch 14×14, nên 224 pixel cho 16² = 256 token.

Cụ thể, với ViT-B/16 ở độ phân giải 224×224:

1. Số token: $$(224/16)^2 = 196$$ patch, cộng [CLS] = 197.
2. Mỗi patch có $$16 \cdot 16 \cdot 3 = 768$$ con số; $$E$$ ánh xạ 768 → 768, nên có $$768 \cdot 768 + 768 = 590{,}592$$ tham số (tính cả bias).
3. Position embedding: $$197 \cdot 768 = 151{,}296$$ tham số.
4. Điểm attention cho mỗi head ở mỗi lớp: $$197^2 \approx 38{,}800$$ phần tử.
5. Nếu dùng patch kích thước 8: $$28^2 = 784$$ token, chi phí attention gấp $$(784/196)^2 = 16$$ lần. Patch kích thước 32: 49 token, chỉ còn 1/16 chi phí.

## Kích thước patch quyết định chi phí {#how-patch-size-sets-the-cost}
Patch hẹp đi một nửa cho cái nhìn chi tiết hơn về bức ảnh. Cái giá là bao nhiêu? Lấy ViT-B trên ảnh 224 pixel và chuyển từ patch 16 pixel sang patch 8 pixel:

- **Số token.** Lưới tăng từ 14×14 lên 28×28, nên số patch tăng 4 lần: 784 thay vì 196.
- **Attention** so mỗi token với mọi token khác. Số token tăng 4 lần thì số cặp tăng $$4^2 = 16$$ lần, nên **giảm kích thước patch đi một nửa thì chi phí attention tăng 16 lần**.
- **Các phép chiếu và MLP** xử lý riêng từng token, nên chi phí của chúng chỉ tăng 4 lần.
- **Số tham số** gần như không đổi, vì cùng một bộ trọng số được áp dụng cho mọi token.

Viết bằng ký hiệu, với $$N$$ token có độ rộng $$D$$, attention tốn $$O(N^2 D)$$ cho mỗi lớp và phần còn lại tốn $$O(N D^2)$$. Số token $$N$$ tăng theo $$1/P^2$$ khi kích thước patch $$P$$ giảm.

**Cả mô hình chỉ tốn gấp khoảng 4.5 lần**, không phải 16, vì ở các kích thước này attention là phần nhỏ hơn. Tính theo số phép nhân-cộng (một phép nhân và một phép cộng), mỗi lớp tốn $$2 N^2 D$$ cho hai phép nhân ma trận của attention và $$12 N D^2$$ cho các phép chiếu và MLP. Với 12 lớp, tính bằng tỉ phép nhân-cộng:

| mô hình | phép nhân của attention | phép chiếu và MLP | tổng |
|---|---|---|---|
| ViT-B/16 | 0.7 | 16.7 | 17.4 |
| ViT-B/8 | 11.4 | 66.7 | 78.0 |

Attention chiếm 4% tổng chi phí với patch 16 và 15% với patch 8. Nó chỉ vượt phần còn lại từ $$N = 6D$$ trở lên, tức 4,608 token với $$D = 768$$. [[FLOPs and Memory of a Transformer]] trình bày cách đếm này từng bước.

Vậy kích thước patch, chứ không phải số tham số, là yếu tố chính quyết định lượng tính toán của một ViT.

<figure class="nb-fig">
<div class="nb-widget" data-widget="patches" data-config='{"image":224,"patch":16,"options":[8,14,16,32]}'></div>
<figcaption>Thử xem: giảm kích thước patch từ 16 xuống 8. Số token tăng từ 196 lên 784 (4 lần) và chi phí attention tăng 16 lần. Sau đó tăng kích thước ảnh để thấy vì sao đầu vào độ phân giải cao lại đắt.</figcaption>
</figure>

## Đổi độ phân giải sau khi pretrain {#changing-resolution-after-pre-training}
Mô hình thường được pretrain ở 224×224 rồi fine-tune ở độ phân giải cao hơn với cùng kích thước patch. Ở 384×384 với $$P = 16$$: $$24^2 = 576$$ token, chi phí attention khoảng $$8.6\times$$ so với ở 224. Lưới 14×14 các position embedding đã học không còn khớp với lưới 24×24, nên nó được đổi kích thước bằng nội suy 2 chiều.

<figure class="nb-fig">
<img src="/assets/img/notebook/vision-transformer-position-embedding-similarity.png" alt="Một lưới 7 x 7 gồm các bản đồ nhiệt nhỏ, tiêu đề Position embedding similarity, đánh chỉ số theo hàng patch đầu vào (1 đến 7) và cột (1 đến 7). Mỗi bản đồ nhỏ thể hiện cosine similarity, từ −1 (xanh đậm) đến 1 (vàng), giữa position embedding của một patch và của mọi patch; nó sáng nhất tại chính vị trí của patch đó và dọc theo hàng và cột của nó." width="380" loading="lazy">
<figcaption>Hình 2. Position embedding học được của một ViT-L/32 chứa gì: ô (r, c) thể hiện cosine similarity giữa embedding của patch ở hàng r, cột c và embedding của cả 49 patch. Các patch ở gần nhau, và các patch cùng hàng hoặc cùng cột, có embedding giống nhau, tức là bảng embedding đã tự học được lưới 2 chiều từ dữ liệu; chính cấu trúc trơn này giúp việc đổi kích thước bằng nội suy hoạt động được.
<span class="nb-credit">Nguồn: Dosovitskiy et al. (2020), <a href="https://arxiv.org/abs/2010.11929">An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale</a>, Fig. 7 (centre).</span></figcaption>
</figure>

Bỏ qua bước này sẽ âm thầm làm hỏng một mô hình đã pretrain (hoặc làm chương trình crash vì không khớp kích thước tensor).

Tiền xử lý cũng cần cẩn thận như vậy: mỗi checkpoint cần đúng cách resize, crop và chuẩn hóa đã dùng khi huấn luyện nó; đưa vào pixel thô trong khoảng [0, 255] hoặc dùng sai mean/std sẽ lặng lẽ làm xấu đặc trưng.

Nhiều ViT mới không cần đổi kích thước position embedding như vậy, vì chúng bỏ hẳn bảng embedding học được và dùng rotary embedding (RoPE, xem [[Positional Encoding]]) theo hai chiều. Ở mỗi lớp attention, một nửa số cặp tọa độ của mỗi query và key được xoay một góc do hàng của patch quyết định, nửa còn lại một góc do cột quyết định. Các góc này được tính ra chứ không tra bảng, nên lưới kích thước nào cũng dùng được. DINOv3 (2025) được xây dựng theo cách này.

## Vì sao ViT cần nhiều dữ liệu hơn {#why-vits-need-more-data}
Một bộ lọc CNN học được cách phát hiện một cạnh ở góc trên bên trái thì cũng phát hiện được cạnh đó ở mọi nơi, vì cùng một bộ trọng số trượt khắp bức ảnh. Một ví dụ dạy được cho mọi vị trí. ViT không có sự trợ giúp này. Nó phải tự khám phá từ các ví dụ rằng các pixel gần nhau quan trọng hơn các pixel xa nhau, và rằng một con mèo ở góc ảnh vẫn là con mèo.

Những giả định mà một kiến trúc cài sẵn trước khi thấy dữ liệu gọi là *thiên kiến quy nạp* (inductive bias). CNN có hai giả định mạnh:

- **Tính cục bộ (locality)**: một bộ lọc chỉ nhìn một vùng lân cận nhỏ.
- **Tính đẳng biến với phép tịnh tiến (translation equivariance)**: cùng một bộ lọc được dùng ở mọi nơi, nên khi một vật di chuyển, các đặc trưng của nó di chuyển theo.

ViT gần như không có giả định nào. Ngay từ lớp 1, mọi patch đều có thể attend vào mọi patch khác, và bố cục 2 chiều chỉ được gợi ý qua các position embedding học được. Vì vậy nó biểu diễn được nhiều hàm hơn CNN, trong đó có nhiều hàm sai, và cần nhiều dữ liệu hơn để xác định đúng hàm cần học. Nói theo [[Bias-Variance Tradeoff]], nó có độ chệch thấp hơn nhưng phương sai cao hơn.

Với đủ dữ liệu, ViT thật sự tự học được các tính chất này, như bài báo cho thấy. Position embedding học được cuối cùng mã hóa hàng và cột (các patch gần nhau có embedding giống nhau). Ở các lớp đầu, một số head chỉ attend cục bộ, giống như phép tích chập, trong khi các head khác đã attend khắp cả bức ảnh.

Trong bài báo gốc, khi chỉ huấn luyện trên ImageNet (1.3M ảnh), ViT thua các ResNet tương đương; khi được pretrain trên hàng trăm triệu ảnh, nó vượt lên. Các công trình về sau đã thu hẹp phần lớn khoảng cách trên dữ liệu nhỏ nhờ augmentation và chính quy hóa (regularization) mạnh, hoặc nhờ pretrain self-supervised ([[Contrastive Learning]]).

<figure class="nb-fig">
<img src="/assets/img/notebook/vision-transformer-data-scaling.svg" alt="Biểu đồ phân tán độ chính xác top-1 trên ImageNet (70 đến 90 phần trăm) theo tập dữ liệu pretrain: ImageNet, ImageNet-21k và JFT-300M. Một dải xám thể hiện khoảng của các BiT ResNet, từ khoảng 77 đến 81 trên ImageNet lên khoảng 79 đến 88 trên JFT-300M. Các mô hình ViT ở năm kích thước là các hình tròn: trên ImageNet hầu hết nằm dưới dải, trên ImageNet-21k các mô hình lớn nhất chạm đỉnh dải, và trên JFT-300M ViT-H/14 nằm phía trên dải ở khoảng 88." width="480" loading="lazy">
<figcaption>Hình 3. Độ chính xác trên ImageNet sau khi pretrain trên các tập dữ liệu ngày càng lớn (ImageNet, 1.3M ảnh; ImageNet-21k, 14M; JFT-300M, 300M) rồi fine-tune trên ImageNet; dải xám bao các BiT ResNet. Khi chỉ pretrain trên ImageNet, các ViT lớn nằm dưới các ResNet; với ImageNet-21k chúng đuổi kịp; với JFT-300M, ViT lớn nhất vươn lên dẫn đầu.
<span class="nb-credit">Nguồn: Dosovitskiy et al. (2020), <a href="https://arxiv.org/abs/2010.11929">An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale</a>, Fig. 3.</span></figcaption>
</figure>

Quy tắc thực tế: với tập dữ liệu nhỏ, đừng huấn luyện ViT từ đầu. Không có các giả định sẵn có như CNN, nó sẽ bị overfitting; hãy bắt đầu từ một checkpoint đã pretrain, hoặc dùng CNN.

## ViT làm backbone cho các bài sau {#the-vit-as-a-backbone-for-later-chapters}
- [[CLIP]] dùng một ViT (ví dụ ViT-B/32, ViT-L/14) làm nhánh xử lý ảnh; đầu ra [CLS] (hoặc đầu ra đã pooling) chính là embedding của ảnh.
- [[Vision-Language Models]] giữ *toàn bộ* đầu ra của các patch, chiếu chúng, rồi đưa vào một mô hình ngôn ngữ dưới dạng "visual token"; số token tính ở trên chính là ngân sách ngữ cảnh của chúng.
- [[Contrastive Learning]] và các phương pháp self-supervised khác pretrain ViT mà không cần nhãn; các foundation model chuyên ngành (cho ảnh vệ tinh, ảnh y khoa và các loại ảnh khác) thường là ViT được pretrain theo cách này trên hàng triệu ảnh chưa gán nhãn.
- [[Multiple Instance Learning]] có thể chạy một ViT trên từng ô 224×224 của một ảnh gigapixel rồi tổng hợp embedding của các ô, vì toàn bộ bức ảnh sẽ là hàng triệu token.
- [[FLOPs and Memory of a Transformer]] và [[FlashAttention]] áp dụng nguyên vẹn: ViT chỉ là một Transformer với chuỗi ngắn, độ dài cố định.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một ViT nhận ảnh RGB 32×32 với kích thước patch $$P = 8$$ và độ rộng $$D = 256$$. Có bao nhiêu token đi vào encoder, và phép chiếu patch $$E$$ có bao nhiêu tham số (tính cả bias)?</summary>

$$N = (32/8)^2 = 16$$ patch, thêm [CLS] là 17 token. Mỗi patch có $$8 \cdot 8 \cdot 3 = 192$$ số, nên $$E$$ có $$192 \cdot 256 + 256 = 49{,}408$$ tham số.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao một ViT huấn luyện từ đầu chỉ trên ImageNet lại thua một ResNet tương đương, nhưng vượt lên sau khi được pretrain trên hàng trăm triệu ảnh?</summary>

CNN có sẵn tính cục bộ và tính đẳng biến với phép tịnh tiến, nên một ví dụ về cạnh dạy được cho mọi vị trí. ViT gần như không có inductive bias nào như vậy: nó phải học từ dữ liệu rằng các patch gần nhau quan trọng hơn, và vị trí không làm thay đổi bản chất của vật thể. Lớp giả thuyết rộng hơn của nó có độ chệch thấp hơn nhưng phương sai cao hơn, và chỉ phát huy khi có đủ dữ liệu (xem [Vì sao ViT cần nhiều dữ liệu hơn](#why-vits-need-more-data)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Chuyển từ patch 16×16 sang 8×8 làm lưới token mịn gấp đôi theo mỗi chiều. Chi phí attention có tăng gấp đôi không?</summary>

Không. Số token tăng $$2^2 = 4$$ lần (từ 196 lên 784 ở ảnh 224 pixel), mà chi phí attention tăng theo bình phương số token, nên nó tăng $$4^2 = 16$$ lần. Các MLP và phép chiếu, vốn tuyến tính theo $$N$$, chỉ tăng 4 lần; ở các kích thước này chúng vẫn chiếm phần lớn, nên cả một ViT-B chỉ tốn gấp khoảng 4.5 lần.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn fine-tune một ViT-B/16 đã pretrain ở 224×224 trên ảnh 448×448. Điều gì thay đổi, và bạn phải làm gì với mô hình?</summary>

Lưới patch tăng từ 14×14 lên 28×28, nên có 784 token patch thay vì 196 và attention tốn gấp $$(784/196)^2 = 16$$ lần. Bảng position embedding đã học chỉ phủ lưới 14×14, nên phải nội suy 2D nó lên 28×28; bỏ qua bước này thì mô hình hỏng âm thầm hoặc báo lỗi lệch kích thước (xem [Đổi độ phân giải sau khi pretrain](#changing-resolution-after-pre-training)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một nhóm có 5,000 ảnh có nhãn và định huấn luyện ViT-B/16 từ đầu. Bạn khuyên gì?</summary>

Đừng làm vậy. Với ít dữ liệu như thế và không có các giả định sẵn có của CNN, ViT sẽ overfitting. Hãy bắt đầu từ một checkpoint đã pretrain (có giám sát hoặc self-supervised) rồi fine-tune, hoặc dùng một CNN; xem [[Transfer Learning]].

</details>

## Tìm hiểu thêm {#learn-more}
- [Dosovitskiy et al., An Image is Worth 16x16 Words (ViT)](https://arxiv.org/abs/2010.11929): Hình 1 và Mục 3.1 cho mô hình và các phương trình; các thí nghiệm về kích thước dữ liệu pretrain cho câu chuyện inductive bias.
- [Dive into Deep Learning](https://d2l.ai/): mục "Vision Transformer (ViT)" trong chương Transformers cài đặt patch embedding và một ViT từ đầu.
- [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/): chương 12 (Transformers), phần về Transformer cho ảnh.
- [CS231n](https://cs231n.github.io/): các bài giảng về attention và Transformer cho thị giác; phần ghi chú về CNN là baseline để so sánh.
