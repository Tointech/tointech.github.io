---
title: Vision Transformer
updated: 2027-01-02
order: 1
tags: [vision, transformers]
aliases: [ViT]
---
> **Vì sao quan trọng?** Trong phần lớn những năm 2010, mô hình xử lý ảnh là các [[Convolutional Neural Networks|CNN]], tức mạng trượt những bộ lọc nhỏ học được trên khắp bức ảnh. Vision Transformer (ViT, 2020) cho thấy bạn có thể cắt một bức ảnh thành các ô vuông nhỏ, gọi là patch, coi mỗi patch như một từ, rồi đưa chuỗi đó vào một [[Transformer]] gần như không sửa đổi gì. Sau khi được pretrain trên hàng chục đến hàng trăm triệu ảnh, nó ngang bằng hoặc vượt CNN. Ảnh và văn bản giờ có thể đi qua cùng một loại mạng, nên các mô hình kết hợp cả hai, như [[CLIP]] và [[Vision-Language Models]], dùng ViT cho phần ảnh. Nhiều phương pháp cắt ảnh rất lớn thành từng mảnh, như trong [[Multiple Instance Learning]], cũng vậy.

**Cần biết trước:** [[Transformer]] · [[Attention]] · [[Embeddings]] · [[Positional Encoding]] · [[Convolutional Neural Networks]] · [[Matrices]]<br>**Đọc tiếp:** [[Contrastive Learning]] · [[CLIP]] · [[Vision-Language Models]] · [[Multiple Instance Learning]] · [[FLOPs and Memory of a Transformer]] · [[Transfer Learning]] · [[Object Detection]] · [[Image Segmentation]]
{: .nb-path}

## Bức ảnh như một câu văn ghép từ các patch {#an-image-as-a-sentence-of-patches}
Transformer nhận vào một chuỗi vector. Văn bản được cắt thành các token, tức từ hoặc mẩu của từ, và mỗi token thành một vector. Còn một bức ảnh là một lưới pixel. Nếu mỗi pixel là một token thì chuỗi sẽ rất dài: ảnh 224×224 pixel, một kích thước đầu vào phổ biến, có 224 · 224 = 50,176 pixel. Attention so mọi token với mọi token, nên nó sẽ phải tính 50,176², tức khoảng 2.5 tỉ, điểm số cho mỗi head ở mỗi lớp.

ViT rút ngắn chuỗi bằng cách lấy các ô vuông pixel làm token. Nó gồm năm bước:

1. Cắt ảnh thành các ô vuông 16×16 pixel, gọi là các **patch**. Một cạnh 224 pixel chứa 224/16 = 14 ô, nên bức ảnh trở thành một "câu" gồm 14 · 14 = 196 patch.
2. Viết các giá trị pixel của mỗi patch nối tiếp nhau thành một vector dài (gọi là **duỗi phẳng**, flatten), rồi nhân vector đó với một ma trận học được. Kết quả là một vector có đúng số thành phần mà Transformer cần cho mỗi token, gọi là **độ rộng** của mô hình.
3. Đặt thêm một token ở đầu chuỗi. Nó được gọi là [CLS], viết tắt của "classification" (phân loại), và ban đầu là một vector gồm các số học được, giống nhau với mọi ảnh. Đầu ra của nó sẽ đại diện cho cả bức ảnh.
4. Cộng vào mỗi token một vector vị trí học được. Bản thân attention không biết thứ tự các token, nên thiếu bước này mô hình sẽ không biết patch đến từ đâu.
5. Chạy một Transformer encoder tiêu chuẩn, trong đó mỗi token có thể attend vào mọi token khác.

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
<figcaption>Hình 1. Toàn bộ ViT, chỉ vẽ 9 patch. Mỗi patch được nhân với cùng một ma trận học được E và trở thành một token. Một token [CLS] học được (màu cam) được đặt ở đầu, rồi các vector vị trí học được (màu xanh lá), còn gọi là position embedding, được cộng vào. Một Transformer encoder tiêu chuẩn gồm L lớp trộn thông tin của tất cả các token. Một lớp nhỏ cuối cùng, gọi là head, biến đầu ra tại [CLS] thành một điểm số cho mỗi lớp cần phân loại.</figcaption>
</figure>

## Cắt patch và embedding {#patchify-and-embed}
Một ảnh $$x \in \mathbb{R}^{H \times W \times C}$$ là một lưới số có chiều cao $$H$$, chiều rộng $$W$$ và $$C$$ **kênh** (channel). Ảnh màu có $$C = 3$$ kênh, tức giá trị đỏ, lục và lam của mỗi pixel. Bức ảnh được chia thành $$N$$ patch không chồng lên nhau, mỗi patch $$P \times P$$ pixel. Patch thứ $$i$$, sau khi duỗi phẳng, được viết là $$x_p^i \in \mathbb{R}^{P^2 C}$$ (chữ $$p$$ là viết tắt của "patch", còn $$i$$ là số thứ tự, không phải lũy thừa). Nó có $$P^2$$ pixel, mỗi pixel $$C$$ giá trị. Với ảnh màu 224×224 và $$P = 16$$:

$$
N = \frac{H W}{P^2}, \qquad \text{e.g. } \frac{224 \cdot 224}{16^2} = 14^2 = 196 \text{ patches, each of length } 16 \cdot 16 \cdot 3 = 768 .
$$

Vậy có 196 patch, và mỗi patch là một vector dài 768 số. Gọi $$D$$ là độ rộng của mô hình. Một ma trận học được $$E \in \mathbb{R}^{(P^2 C) \times D}$$, dùng chung cho mọi patch, biến mỗi patch thành một token có $$D$$ thành phần. Ở đây patch được viết thành hàng, nên token là hàng $$x_p^i E$$. Vector [CLS] học được $$x_{\text{cls}}$$ đứng ở đầu, thành ra có $$N + 1$$ token, và ma trận $$E_{\text{pos}} \in \mathbb{R}^{(N+1) \times D}$$ cộng vào mỗi token một position embedding học được:

$$
z_0 = \big[\, x_{\text{cls}};\ x_p^1 E;\ x_p^2 E;\ \dots;\ x_p^N E \,\big] + E_{\text{pos}} .
$$

Dấu chấm phẩy nghĩa là "xếp chồng lên nhau theo hàng". Vậy $$z_0$$ là một bảng có $$N + 1$$ hàng, mỗi token một hàng, và $$D$$ cột. Nó là đầu vào của lớp 1 trong encoder.

**Tính tay việc cắt patch cho một ảnh 4×4.** Lấy một ảnh xám tí hon, nên $$C = 1$$, gồm 4×4 pixel có giá trị từ 1 đến 16, theo từng hàng. Với $$P = 2$$, mỗi patch có 4 pixel, nên có $$N = 16/4 = 4$$ patch. Chúng được đánh số như chữ trên trang giấy, từ trái sang phải rồi xuống dòng, và các pixel trong mỗi patch cũng được đọc theo thứ tự đó:

$$
\begin{pmatrix} 1 & 2 & 3 & 4 \\ 5 & 6 & 7 & 8 \\ 9 & 10 & 11 & 12 \\ 13 & 14 & 15 & 16 \end{pmatrix} \;\to\; x_p^1 = (1, 2, 5, 6),\ x_p^2 = (3, 4, 7, 8),\ x_p^3 = (9, 10, 13, 14),\ x_p^4 = (11, 12, 15, 16) .
$$

Giờ ta biến mỗi patch thành một token có $$D = 2$$ thành phần. Trong mô hình thật, $$E$$ được học; ở đây ta tự chọn nó để đọc được kết quả. Cột thứ nhất của $$E$$ tính trung bình của bốn pixel. Cột thứ hai tính "phải trừ trái": trong mỗi hàng của patch (có hai hàng pixel), lấy pixel bên phải trừ pixel bên trái, rồi lấy trung bình của hai hiệu. Với patch thứ nhất, $$x_p^1 = (1, 2, 5, 6)$$:

$$
E = \begin{pmatrix} 0.25 & -0.5 \\ 0.25 & 0.5 \\ 0.25 & -0.5 \\ 0.25 & 0.5 \end{pmatrix}, \qquad x_p^1 E = (0.25 \cdot (1 + 2 + 5 + 6),\ 0.5 \cdot (2 - 1 + 6 - 5)) = (3.5,\ 1.0) .
$$

Tính tương tự cho các patch còn lại, ta được các trung bình $$22/4 = 5.5$$, $$46/4 = 11.5$$ và $$54/4 = 13.5$$. Thành phần thứ hai luôn là 1, vì trong ảnh này mỗi pixel lớn hơn pixel bên trái nó đúng 1. Vậy bốn token là $$(3.5, 1)$$, $$(5.5, 1)$$, $$(11.5, 1)$$ và $$(13.5, 1)$$. Thành phần thứ nhất cho biết patch sáng đến đâu, thành phần thứ hai cho biết độ sáng tăng nhanh thế nào từ trái sang phải.

Trong một ViT thật, các cột học được của $$E$$ cuối cùng trông giống các bộ lọc ở lớp đầu tiên của một CNN: nhiều cột phản ứng với cạnh hoặc với những màu nhất định.

## Patch embedding là một phép tích chập có stride {#the-patch-embedding-is-a-strided-convolution}
Trong code, patch embedding thường được viết dưới dạng một phép tích chập. Tích chập trượt các bộ lọc nhỏ trên bức ảnh. **Kích thước kernel** của nó là độ dài cạnh của một bộ lọc, còn **stride** là số pixel mà bộ lọc dịch đi giữa hai vị trí. Với kích thước kernel $$P$$ và stride $$P$$, phép tích chập tính ra đúng các token ở mục trước. Để thấy vì sao, xét $$D$$ bộ lọc, mỗi bộ lọc có kích thước $$P \times P \times C$$:

- Tại một vị trí, bộ lọc nhân $$P^2 C$$ con số nằm dưới nó với $$P^2 C$$ trọng số của chính nó rồi cộng các kết quả lại. Đó là một tích vô hướng, và nó cho ra một con số. $$D$$ bộ lọc cho ra $$D$$ con số. Đây chính là các thành phần của token $$x_p^i E$$, nếu cột $$j$$ của $$E$$ chứa các trọng số của bộ lọc $$j$$.
- Với stride $$P$$, bộ lọc mỗi lần dịch trọn một patch, nên các vị trí của nó phủ kín bức ảnh mà không chồng lên nhau. Chúng chính là $$N$$ patch.
- Đầu ra là một lưới có $$H/P$$ hàng và $$W/P$$ cột, với $$D$$ con số trong mỗi ô. Đọc các ô theo từng hàng ta được $$N$$ token.

Hai cách viết có cùng số tham số: $$P^2 C D$$ trọng số, cộng thêm một bias (hằng số cộng vào) cho mỗi đầu ra trong $$D$$ đầu ra. Vậy một ViT có một lớp tích chập, và mọi thứ sau lớp đó là Transformer. Lớp này không bao giờ nhìn qua ranh giới của một patch. Những gì liên quan đến hai patch kề nhau, chẳng hạn một cạnh chạy từ patch này sang patch kia, phải do attention tìm ra ở phía sau.

## Một Transformer encoder tiêu chuẩn {#a-standard-transformer-encoder}
Các token $$z_0$$ giờ đi qua $$L$$ khối Transformer. Khối thứ $$\ell$$ nhận các token $$z_{\ell-1}$$ từ khối trước nó và gồm hai bước. Đầu tiên, multi-head self-attention (MSA) cho các token trao đổi thông tin với nhau. Sau đó một MLP, tức một mạng nhỏ gồm hai lớp tuyến tính với một hàm kích hoạt ở giữa, xử lý riêng từng token. Cả hai bước đều chỉnh lại thang đo của đầu vào bằng [[Layer Normalization|layer norm]] (LN) trước tiên, vì vậy khối này được gọi là **pre-norm**, và cả hai đều cộng kết quả vào những gì đã đi vào (kết nối tắt, residual connection):

$$
z'_\ell = \mathrm{MSA}(\mathrm{LN}(z_{\ell-1})) + z_{\ell-1}, \qquad z_\ell = \mathrm{MLP}(\mathrm{LN}(z'_\ell)) + z'_\ell, \qquad \ell = 1, \dots, L .
$$

## Token CLS hay mean pooling {#cls-token-or-mean-pooling}
Encoder cho ra $$N + 1$$ vector, mỗi token một vector, nhưng bộ phân loại cần một vector cho cả bức ảnh. Ta viết $$z_L^0$$ cho đầu ra của khối cuối cùng tại token [CLS], và $$z_L^i$$ cho đầu ra của nó tại patch $$i$$. Có hai cách phổ biến để có vector ảnh $$y$$:

- **Token [CLS].** Ý tưởng này đến từ mô hình ngôn ngữ BERT. Ban đầu token [CLS] không mang thông tin nào về bức ảnh. Ở mỗi lớp nó attend vào tất cả các patch và thu thập những gì nó cần, nên đầu ra của nó có thể dùng làm bản tóm tắt: $$y = \mathrm{LN}(z_L^0)$$. Một lớp tuyến tính, gọi là **head**, sau đó biến $$y$$ thành một điểm số (logit) cho mỗi lớp cần phân loại, và [[Softmax]] biến các điểm số thành xác suất.
- **Mean pooling.** Bỏ [CLS] và lấy trung bình $$N$$ đầu ra của các patch: $$y = \mathrm{LN}\big(\tfrac{1}{N} \sum_{i=1}^{N} z_L^i\big)$$. Mọi patch được tính như nhau, và không cần thêm token nào. ResNet, một họ CNN được dùng rộng rãi, cũng kết thúc bằng phép lấy trung bình kiểu này.

Bài báo ViT thấy hai cách đạt độ chính xác gần như nhau, nhưng mỗi cách cần một learning rate riêng. Cách thứ ba là **attention pooling**: một vector query học được attend vào các đầu ra patch, nên patch nào khớp với nó hơn thì được tính nhiều hơn trong trung bình. Một số tác vụ cần biết vật *ở đâu* chứ không chỉ *là gì*, ví dụ [[Object Detection]], vẽ một khung quanh mỗi vật thể, hay [[Image Segmentation]], gán nhãn cho từng pixel. Chúng dùng toàn bộ đầu ra của các patch mà không pooling, và hầu hết [[Vision-Language Models]] cũng vậy.

## Kích thước mô hình và số token {#model-sizes-and-token-counts}
Tên của một ViT cho biết cỡ mô hình và kích thước patch. ViT-B/16 là mô hình "Base" với patch 16×16. Nó có $$L = 12$$ lớp, độ rộng $$D = 768$$, 12 attention head và khoảng 86 triệu tham số. ViT-L/16, mô hình "Large", có $$L = 24$$, $$D = 1024$$ và khoảng 307 triệu tham số. ViT-L/14, dùng trong [[CLIP]], có patch 14×14, nên một cạnh 224 pixel chứa 224/14 = 16 patch và bức ảnh cho 16² = 256 token patch.

Đây là các con số của ViT-B/16 với ảnh màu 224×224:

1. **Số token:** $$(224/16)^2 = 196$$ patch, cộng [CLS], là 197.
2. **Phép chiếu patch:** mỗi patch có $$16 \cdot 16 \cdot 3 = 768$$ con số, và $$E$$ biến chúng thành một token có độ rộng $$D = 768$$. (Hai con số bằng nhau chỉ là sự trùng hợp ở các kích thước này.) Vậy $$E$$ có $$768 \cdot 768 = 589{,}824$$ trọng số và 768 bias, tổng cộng $$590{,}592$$ tham số.
3. **Position embedding:** một vector 768 số cho mỗi token trong 197 token, tức $$197 \cdot 768 = 151{,}296$$ tham số.
4. **Điểm attention:** ở mỗi lớp, mỗi head so mọi token với mọi token, nên có $$197^2 \approx 38{,}800$$ điểm số.
5. **Các kích thước patch khác:** patch 8×8 cho $$28^2 = 784$$ token patch, nhiều gấp 4 lần, và số điểm attention gấp $$(784/196)^2 = 16$$ lần. Với patch 32×32, có $$7^2 = 49$$ token patch và số điểm chỉ còn 1/16.

## Kích thước patch quyết định chi phí {#how-patch-size-sets-the-cost}
Patch có cạnh nhỏ đi một nửa cho thấy bức ảnh chi tiết hơn. Cái giá phải trả là bao nhiêu? Lấy ViT-B trên ảnh 224 pixel và chuyển từ patch 16 pixel sang patch 8 pixel:

- **Số token.** Lưới tăng từ 14×14 lên 28×28, nên số patch tăng 4 lần: 784 thay vì 196.
- **Attention** so mỗi token với mọi token khác. Số token tăng 4 lần thì số cặp tăng $$4^2 = 16$$ lần, nên **giảm kích thước patch đi một nửa thì chi phí attention tăng 16 lần**.
- **Các phép chiếu và MLP** xử lý riêng từng token, nên chi phí của chúng chỉ tăng 4 lần. Các phép chiếu là những ma trận trong lớp attention biến mỗi token thành query, key và value, cùng với ma trận tạo ra đầu ra của lớp.
- **Số tham số** gần như không đổi, vì cùng một bộ trọng số được áp dụng cho mọi token. Chỉ có $$E$$ nhỏ đi và bảng position embedding dài thêm.

**Cả mô hình chỉ tốn gấp khoảng 4.5 lần**, không phải 16, vì ở các kích thước này attention là phần nhỏ hơn. Để thấy điều đó, ta đếm số phép nhân-cộng (một phép nhân và một phép cộng) của một lớp với $$N$$ token có độ rộng $$D$$:

- **Attention: $$2 N^2 D$$.** Có hai phép nhân ma trận. Chấm điểm mọi query với mọi key cần $$N^2$$ tích vô hướng. Lấy trung bình các value theo những điểm số này lại tốn thêm đúng chừng đó. Tính gộp mọi head, mỗi phép tốn $$N^2 D$$.
- **Các phép chiếu: $$4 N D^2$$.** Các ma trận query, key, value và đầu ra, mỗi ma trận có $$D^2$$ trọng số, được dùng một lần cho mỗi token.
- **MLP: $$8 N D^2$$.** Trong ViT, nó mở rộng mỗi token từ $$D$$ lên $$4D$$ thành phần rồi thu lại, bằng hai ma trận, mỗi ma trận $$4 D^2$$ trọng số.

Hai phần cuối cộng lại thành $$12 N D^2$$. Với ViT-B, $$D = 768$$ và có 12 lớp. Với $$N = 197$$ token (196 patch và [CLS]), attention tốn $$12 \cdot 2 \cdot 197^2 \cdot 768 \approx 0.7$$ tỉ phép nhân-cộng, còn phần còn lại tốn $$12 \cdot 12 \cdot 197 \cdot 768^2 \approx 16.7$$ tỉ. Hàng thứ hai của bảng dùng $$N = 785$$. Mọi con số tính bằng tỉ:

| mô hình | phép nhân của attention | phép chiếu và MLP | tổng |
|---|---|---|---|
| ViT-B/16 | 0.7 | 16.7 | 17.4 |
| ViT-B/8 | 11.4 | 66.7 | 78.0 |

Attention chiếm 4% tổng chi phí với patch 16 và 15% với patch 8. Hai phần bằng nhau khi $$2 N^2 D = 12 N D^2$$, tức là khi $$N = 6D$$. Với $$D = 768$$, đó là 4,608 token, và chỉ khi vượt quá mức này attention mới tốn nhiều hơn. [[FLOPs and Memory of a Transformer]] trình bày cách đếm này từng bước.

ViT-B/16 và ViT-B/8 có số tham số gần như bằng nhau, vậy mà mô hình sau tốn gấp 4.5 lần mô hình trước. Vì thế, khi ước lượng chi phí chạy một ViT, hãy nhìn cả kích thước patch và kích thước ảnh, không chỉ số tham số.

<figure class="nb-fig">
<div class="nb-widget" data-widget="patches" data-config='{"image":224,"patch":16,"options":[8,14,16,32]}'></div>
<figcaption>Thử xem: giảm kích thước patch từ 16 xuống 8. Số token tăng từ 196 lên 784 (4 lần) và chi phí attention tăng 16 lần. Sau đó tăng kích thước ảnh: tăng gấp đôi cạnh ảnh có cùng tác động lên số token như giảm một nửa kích thước patch.</figcaption>
</figure>

## Đổi độ phân giải sau khi pretrain {#changing-resolution-after-pre-training}
Một ViT thường được pretrain (huấn luyện trước trên một tập dữ liệu lớn, tổng quát) ở 224×224 rồi fine-tune (huấn luyện tiếp cho tác vụ cần làm) trên ảnh lớn hơn, chẳng hạn 384×384, vốn cho thấy nhiều chi tiết hơn. Kích thước patch giữ nguyên nên số patch tăng lên. Với $$P = 16$$, có $$(384/16)^2 = 24^2 = 576$$ patch thay vì 196, và attention tốn gấp $$(576/196)^2 \approx 8.6$$ lần.

Có một vấn đề nảy sinh. Mô hình đã học position embedding cho lưới 14×14 patch, còn giờ nó cần chúng cho lưới 24×24. Cách giải quyết thông thường là **nội suy** (interpolation): đặt lưới 14×14 lên lưới lớn hơn rồi tính mỗi embedding mới bằng trung bình có trọng số của các embedding cũ quanh vị trí đó. Đây cũng chính là phép tính dùng khi phóng to một bức ảnh.

<figure class="nb-fig">
<img src="/assets/img/notebook/vision-transformer-position-embedding-similarity.png" alt="Một lưới 7 x 7 gồm các bản đồ nhiệt nhỏ, tiêu đề Position embedding similarity, đánh chỉ số theo hàng patch đầu vào (1 đến 7) và cột (1 đến 7). Mỗi bản đồ nhỏ thể hiện cosine similarity, từ −1 (xanh đậm) đến 1 (vàng), giữa position embedding của một patch và của mọi patch; nó sáng nhất tại chính vị trí của patch đó và dọc theo hàng và cột của nó." width="380" loading="lazy">
<figcaption>Hình 2. Position embedding học được của một ViT-L/32 chứa gì. Với patch 32 pixel, bức ảnh có lưới 7×7 gồm 49 patch, và hình có một bản đồ nhỏ cho mỗi patch. Bản đồ ở hàng r, cột c so position embedding của patch đó với position embedding của cả 49 patch bằng cosine similarity (1, màu vàng, nghĩa là cùng hướng). Các patch ở gần nhau, và các patch cùng hàng hoặc cùng cột, có embedding giống nhau. Không ai cho mô hình biết về hàng và cột; nó tự học được từ các bức ảnh. Nội suy dùng được vì các embedding cạnh nhau thì giống nhau, nên trung bình của chúng là một embedding hợp lý cho vị trí nằm giữa.
<span class="nb-credit">Nguồn: Dosovitskiy et al. (2020), <a href="https://arxiv.org/abs/2010.11929">An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale</a>, Fig. 7 (centre).</span></figcaption>
</figure>

Nếu bạn quên bước này, việc nạp trọng số đã lưu thường dừng lại và báo lỗi, vì một bảng 197 hàng không khớp với mô hình cần 577 hàng. Nhưng có những đoạn code nạp lại bỏ qua các trọng số không khớp. Khi đó position embedding vẫn là số ngẫu nhiên, và mô hình kém đi mà không có thông báo lỗi nào.

**Tiền xử lý** cũng có thể sai mà không báo lỗi. Một mô hình đã lưu (checkpoint) cần ảnh được chuẩn bị đúng như khi huấn luyện nó: đổi kích thước và cắt về cùng cỡ, rồi chuẩn hóa, tức là trừ mỗi giá trị pixel đi một giá trị trung bình cố định rồi chia cho một độ lệch chuẩn cố định. Nếu bạn đưa vào pixel thô từ 0 đến 255, hoặc dùng trung bình và độ lệch chuẩn của mô hình khác, nó vẫn cho ra kết quả, nhưng là kết quả kém hơn.

Nhiều ViT mới không cần đổi kích thước position embedding, vì chúng không có bảng học được. Chúng dùng rotary embedding (RoPE, xem [[Positional Encoding]]), cách mã hóa vị trí bằng việc xoay từng cặp thành phần của mỗi query và key một góc phụ thuộc vào vị trí. Trong phiên bản cho ảnh, một nửa số cặp được xoay một góc phụ thuộc vào hàng của patch, nửa còn lại một góc phụ thuộc vào cột. Các góc này tính được từ công thức, nên dùng được cho lưới có kích thước bất kỳ. DINOv3, một họ encoder ảnh ra mắt năm 2025, được xây dựng theo cách này.

## Vì sao ViT cần nhiều dữ liệu hơn {#why-vits-need-more-data}
Một bộ lọc CNN học được cách phát hiện một cạnh ở góc trên bên trái thì cũng phát hiện được cạnh đó ở mọi nơi, vì cùng một bộ trọng số trượt khắp bức ảnh. Một ví dụ dạy được cho mọi vị trí. ViT không có sự trợ giúp này. Nó phải tự khám phá từ các ví dụ rằng các pixel gần nhau quan trọng hơn các pixel xa nhau, và rằng một con mèo ở góc ảnh vẫn là con mèo.

Những giả định mà một kiến trúc cài sẵn trước khi thấy dữ liệu gọi là *thiên kiến quy nạp* (inductive bias). CNN có hai giả định mạnh:

- **Tính cục bộ (locality)**: một bộ lọc chỉ nhìn một vùng lân cận nhỏ.
- **Tính đẳng biến với phép tịnh tiến (translation equivariance)**: cùng một bộ lọc được dùng ở mọi nơi, nên khi một vật di chuyển, các đặc trưng của nó di chuyển theo.

ViT gần như không có giả định nào. Ngay từ lớp 1, mọi patch đều có thể attend vào mọi patch khác, và bố cục 2 chiều chỉ được gợi ý qua các position embedding học được. Vì vậy nó có thể học nhiều kiểu quan hệ giữa đầu vào và đầu ra hơn hẳn CNN. Nhiều quan hệ trong số đó khớp với ảnh huấn luyện mà vẫn sai trên ảnh mới, và chỉ có thêm dữ liệu mới loại được chúng. Nói theo [[Bias-Variance Tradeoff]], ViT có độ chệch thấp hơn (nó khớp được nhiều dạng quy luật hơn) nhưng phương sai cao hơn (những gì nó học được phụ thuộc nhiều hơn vào việc tình cờ gặp những ảnh huấn luyện nào).

Với đủ dữ liệu, ViT tự học được những gì gần giống các tính chất này. Bài báo ViT cho thấy hai dấu hiệu. Position embedding học được mã hóa hàng và cột (Hình 2). Và ở những lớp đầu, một số attention head chủ yếu nhìn các patch ở gần, như phép tích chập, trong khi các head khác đã nhìn khắp cả bức ảnh.

Bao nhiêu dữ liệu là đủ? Trước hết bài báo chỉ huấn luyện trên ImageNet, một tập gồm 1.3 triệu bức ảnh thuộc 1,000 lớp. Khi không có chính quy hóa (regularization) mạnh, các ViT đạt độ chính xác thấp hơn các ResNet cùng cỡ vài điểm phần trăm. Sau khi pretrain trên 300 triệu ảnh, chúng vượt lên (Hình 3). Các công trình về sau cải thiện đáng kể ViT trên tập dữ liệu nhỏ theo hai cách. Một là augmentation mạnh (huấn luyện trên các phiên bản được cắt, đổi màu và trộn ngẫu nhiên của mỗi ảnh) cùng với các kỹ thuật chính quy hóa khác. Hai là pretrain không cần nhãn, chẳng hạn bằng [[Contrastive Learning]].

<figure class="nb-fig">
<img src="/assets/img/notebook/vision-transformer-data-scaling.svg" alt="Biểu đồ phân tán độ chính xác top-1 trên ImageNet (70 đến 90 phần trăm) theo tập dữ liệu pretrain: ImageNet, ImageNet-21k và JFT-300M. Một dải xám thể hiện khoảng của các BiT ResNet, từ khoảng 77 đến 81 trên ImageNet lên khoảng 79 đến 88 trên JFT-300M. Các mô hình ViT ở năm kích thước là các hình tròn: trên ImageNet hầu hết nằm dưới dải, trên ImageNet-21k các mô hình lớn nhất chạm đỉnh dải, và trên JFT-300M ViT-H/14 nằm phía trên dải ở khoảng 88." width="480" loading="lazy">
<figcaption>Hình 3. Độ chính xác trên ImageNet sau khi pretrain trên ba tập dữ liệu rồi fine-tune trên ImageNet. Từ trái sang phải, tập dữ liệu lớn dần: ImageNet với 1.3 triệu ảnh, ImageNet-21k với 14 triệu, và JFT-300M, một tập dữ liệu nội bộ của Google, với 300 triệu. Mỗi hình tròn là một ViT. Dải xám bao kết quả của BiT ("Big Transfer"), một họ ResNet được pretrain trên cùng các tập đó. Khi chỉ dùng ImageNet, các ViT lớn nằm dưới các ResNet. Với ImageNet-21k chúng đuổi kịp. Với JFT-300M, ViT lớn nhất đạt kết quả cao nhất.
<span class="nb-credit">Nguồn: Dosovitskiy et al. (2020), <a href="https://arxiv.org/abs/2010.11929">An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale</a>, Fig. 3.</span></figcaption>
</figure>

Trong thực tế, nếu bạn có vài nghìn hay vài chục nghìn ảnh có nhãn, đừng huấn luyện ViT từ đầu, tức là từ trọng số ngẫu nhiên. Nó không có giả định cài sẵn nào dẫn đường, nên dễ bị overfitting: nó học thuộc ảnh huấn luyện và làm kém trên ảnh mới. Hãy bắt đầu từ một checkpoint đã pretrain rồi fine-tune, hoặc dùng CNN.

## ViT làm backbone cho các bài sau {#the-vit-as-a-backbone-for-later-chapters}
**Backbone** là một mạng biến đầu vào thành các vector hữu ích, để các phần khác của hệ thống xây lên trên đó.

- [[CLIP]] huấn luyện một mạng cho ảnh và một mạng cho văn bản sao cho một bức ảnh và chú thích của nó có vector giống nhau. Mạng xử lý ảnh thường là một ViT, như ViT-B/32 hay ViT-L/14, và đầu ra [CLS], nhân thêm với một ma trận học được nữa, là vector của bức ảnh.
- [[Vision-Language Models]] đưa *toàn bộ* đầu ra patch của một ViT vào một mô hình ngôn ngữ, như thể chúng là các từ. Khi đó mỗi patch chiếm một chỗ trong đầu vào có giới hạn của mô hình ngôn ngữ, nên số token tính ở trên cũng quan trọng ở đó.
- [[Contrastive Learning]] và các phương pháp tự giám sát (self-supervised) khác pretrain ViT mà không cần nhãn. Các mô hình dành cho một loại ảnh, như ảnh vệ tinh hay ảnh y khoa, thường là ViT được pretrain theo cách này trên hàng triệu ảnh chưa gán nhãn.
- [[Multiple Instance Learning]] xử lý những ảnh quá lớn đối với một ViT. Một ảnh có một tỉ pixel sẽ cho khoảng 4 triệu patch 16×16. Ảnh như vậy được cắt thành các ô, chẳng hạn 224×224 pixel. Một ViT biến mỗi ô thành một vector, rồi một mô hình thứ hai kết hợp các vector đó.
- [[FLOPs and Memory of a Transformer]] đếm chi phí của Transformer nói chung, còn [[FlashAttention]] là cách tính attention nhanh hơn trên GPU. Cả hai áp dụng cho ViT mà không cần thay đổi gì, vì sau patch embedding nó là một Transformer tiêu chuẩn.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một ViT nhận ảnh RGB 32×32 với kích thước patch $$P = 8$$ và độ rộng $$D = 256$$. Có bao nhiêu token đi vào encoder, và phép chiếu patch $$E$$ có bao nhiêu tham số (tính cả bias)?</summary>

$$N = (32/8)^2 = 16$$ patch, thêm [CLS] là 17 token. Mỗi patch có $$8 \cdot 8 \cdot 3 = 192$$ số (ảnh RGB có 3 kênh: đỏ, lục và lam), và $$E$$ biến chúng thành 256 số. Vậy $$E$$ có $$192 \cdot 256$$ trọng số và 256 bias, tổng cộng $$192 \cdot 256 + 256 = 49{,}408$$ tham số.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao một ViT huấn luyện từ đầu chỉ trên ImageNet lại thua một ResNet tương đương, nhưng vượt lên sau khi được pretrain trên hàng trăm triệu ảnh?</summary>

CNN có sẵn tính cục bộ và tính đẳng biến với phép tịnh tiến, nên một ví dụ về cạnh dạy được cho mọi vị trí. ViT gần như không có thiên kiến quy nạp (inductive bias) nào như vậy: nó phải học từ dữ liệu rằng các patch gần nhau quan trọng hơn, và vị trí không làm thay đổi bản chất của vật thể. Nó khớp được nhiều dạng quy luật hơn CNN, kể cả những quy luật sai, và chỉ một tập dữ liệu lớn mới loại được những quy luật sai đó (xem [Vì sao ViT cần nhiều dữ liệu hơn](#why-vits-need-more-data)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Chuyển từ patch 16×16 sang 8×8 làm lưới token mịn gấp đôi theo mỗi chiều. Chi phí attention có tăng gấp đôi không?</summary>

Không. Số token tăng $$2^2 = 4$$ lần (từ 196 lên 784 ở ảnh 224 pixel), mà chi phí attention tăng theo bình phương số token, nên nó tăng $$4^2 = 16$$ lần. Các MLP và phép chiếu xử lý riêng từng token, nên chi phí của chúng chỉ tăng 4 lần. Ở các kích thước này chúng chiếm phần lớn chi phí (96% với patch 16), nên cả một ViT-B chỉ tốn gấp khoảng 4.5 lần.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn fine-tune một ViT-B/16 đã pretrain ở 224×224 trên ảnh 448×448. Điều gì thay đổi, và bạn phải làm gì với mô hình?</summary>

Với patch 16 pixel, lưới patch tăng từ 14×14 lên 28×28, vì 448/16 = 28. Vậy có 784 token patch thay vì 196, và attention tốn gấp $$(784/196)^2 = 16$$ lần. Bảng position embedding đã học chỉ phủ lưới 14×14, nên phải nội suy nó lên 28×28. Thiếu bước này, việc nạp trọng số sẽ báo lỗi, hoặc position embedding vẫn là số ngẫu nhiên (xem [Đổi độ phân giải sau khi pretrain](#changing-resolution-after-pre-training)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một nhóm có 5,000 ảnh có nhãn và định huấn luyện ViT-B/16 từ đầu. Bạn khuyên gì?</summary>

Đừng làm vậy. Trong bài báo gốc, ngay cả ImageNet với 1.3 triệu ảnh cũng quá nhỏ để ViT theo kịp ResNet, mà 5,000 ảnh còn ít hơn thế 260 lần. ViT rất dễ bị overfitting. Hãy bắt đầu từ một checkpoint đã pretrain trên một tập dữ liệu lớn, có hoặc không có nhãn, rồi fine-tune nó trên 5,000 ảnh, hoặc dùng một CNN. [[Transfer Learning]] giải thích cách làm.

</details>

## Tìm hiểu thêm {#learn-more}
- [Dosovitskiy et al., An Image is Worth 16x16 Words (ViT)](https://arxiv.org/abs/2010.11929): Hình 1 và Mục 3.1 cho mô hình và các phương trình; các thí nghiệm về kích thước dữ liệu pretrain cho thấy ViT cần bao nhiêu dữ liệu để vượt CNN.
- [Dive into Deep Learning](https://d2l.ai/): mục "Vision Transformer (ViT)" trong chương Transformers cài đặt patch embedding và một ViT từ đầu.
- [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/): chương 12 (Transformers), phần về Transformer cho ảnh.
- [CS231n](https://cs231n.github.io/): các bài giảng về attention và Transformer cho thị giác; phần ghi chú về CNN là baseline để so sánh.
