---
title: Image Segmentation
subtitle: "Phân vùng ảnh"
updated: 2027-01-02
order: 6
tags: [vision, segmentation]
aliases: [Segmentation, Semantic Segmentation, Instance Segmentation, Panoptic Segmentation, U-Net, Mask R-CNN, Segment Anything, SAM, mIoU]
---
> **Vì sao quan trọng?** Một khung bao quanh con đường chẳng nói được bao nhiêu về việc con đường thật sự nằm ở đâu. Phân vùng (segmentation) gán nhãn cho từng pixel: pixel này là đường, pixel kia là vỉa hè, những pixel này thuộc chiếc xe thứ hai. Xe tự lái cần biết vùng có thể chạy được, người làm bản đồ cần đường viền các tòa nhà từ ảnh vệ tinh, phần mềm chỉnh ảnh cần tách một người ra khỏi nền. Các mạng được xây cho bài toán này còn được dùng ở nơi khác. Một trong số đó, U-Net, đã trở thành mạng nằm bên trong nhiều mô hình sinh ảnh ([[Diffusion Models]]).

**Cần biết trước:** [[Convolutional Neural Networks]] · [[Object Detection]] · [[Cross-Entropy and KL Divergence]] · [[Evaluation Metrics]] · [[Residual Connections]] · [[Transfer Learning]]<br>**Đọc tiếp:** [[Diffusion Models]] · [[Autoencoders and VAEs]] · [[Vision Transformer]] · [[Vision-Language Models]]
{: .nb-path}

## Ba kiểu phân vùng {#three-kinds-of-segmentation}
Phân vùng gán nhãn cho pixel thay vì cho cả bức ảnh. Ba phiên bản của bài toán khác nhau ở chỗ nhãn nói lên điều gì.

- **Semantic segmentation** (phân vùng ngữ nghĩa) gán cho mỗi pixel một lớp: đường, trời, ô tô, người. Hai chiếc xe đứng cạnh nhau thành một vùng "car" duy nhất; mô hình không nói có bao nhiêu chiếc.
- **Instance segmentation** (phân vùng thực thể) tìm từng đối tượng đếm được và cho mỗi đối tượng một **mask** riêng, tức một map cho biết từng pixel có thuộc đối tượng này hay không: xe 1, xe 2, người 1. Các pixel không thuộc đối tượng nào (đường, trời) không có nhãn.
- **Panoptic segmentation** kết hợp cả hai. Mỗi pixel có một lớp. Pixel của những **thing**, tức đối tượng đếm được (ô tô, người), có thêm một mã số cho biết chúng thuộc đối tượng nào. Những **stuff**, như đường, trời và cỏ, không đếm được và chỉ có lớp.

<figure class="nb-fig">
<svg viewBox="0 0 640 220" width="640" role="img" aria-label="Cùng một cảnh đường phố đơn giản được gán nhãn theo ba cách. Semantic: trời, đường, cả hai xe cùng một màu, một người. Instance: chỉ hai xe và người, mỗi thứ một màu riêng; trời và đường không có nhãn. Panoptic: trời và đường có nhãn, hai xe và người mỗi thứ có mã riêng.">
<text class="tb" x="20" y="20">a</text><text class="t" x="34" y="20">semantic</text>
<text class="tb" x="230" y="20">b</text><text class="t" x="244" y="20">instance</text>
<text class="tb" x="440" y="20">c</text><text class="t" x="454" y="20">panoptic</text>
<rect class="f1" x="20" y="30" width="180" height="50" fill-opacity="0.25"/>
<rect class="fm" x="20" y="80" width="180" height="70"/>
<rect class="f2" x="40" y="95" width="60" height="35"/><rect class="f2" x="85" y="102" width="60" height="38"/>
<rect class="f3" x="165" y="80" width="12" height="55"/>
<rect class="cm thin" x="20" y="30" width="180" height="120"/>
<text class="ts tc" x="110" y="58">trời</text><text class="ts tc" x="60" y="146">đường</text>
<text class="ts tc" x="92" y="124">xe</text><text class="ts tc" x="171" y="76">người</text>
<rect class="f2" x="250" y="95" width="60" height="35"/><rect class="f1" x="295" y="102" width="60" height="38" fill-opacity="0.8"/>
<rect class="f3" x="375" y="80" width="12" height="55"/>
<rect class="cm thin" x="230" y="30" width="180" height="120"/>
<text class="ts tc" x="270" y="116">xe 1</text><text class="ts tc" x="325" y="125">xe 2</text><text class="ts tc" x="381" y="76">người 1</text>
<rect class="f1" x="440" y="30" width="180" height="50" fill-opacity="0.25"/>
<rect class="fm" x="440" y="80" width="180" height="70"/>
<rect class="f2" x="460" y="95" width="60" height="35"/><rect class="f2" x="505" y="102" width="60" height="38" fill-opacity="0.5"/>
<path class="cm" d="M505,102 V140 H565 V102 Z"/>
<rect class="f3" x="585" y="80" width="12" height="55"/>
<rect class="cm thin" x="440" y="30" width="180" height="120"/>
<text class="ts tc" x="530" y="58">trời</text><text class="ts tc" x="480" y="146">đường</text>
<text class="ts tc" x="480" y="116">xe 1</text><text class="ts tc" x="535" y="125">xe 2</text><text class="ts tc" x="591" y="76">người 1</text>
<text class="ts tc" x="110" y="172">mỗi pixel một lớp;</text><text class="ts tc" x="110" y="187">hai xe nhập làm một</text>
<text class="ts tc" x="320" y="172">mỗi đối tượng một mask;</text><text class="ts tc" x="320" y="187">trời và đường không nhãn</text>
<text class="ts tc" x="530" y="172">mọi pixel có lớp,</text><text class="ts tc" x="530" y="187">thêm mã cho mỗi thing</text>
</svg>
<figcaption>Hình 1. Một cảnh đường phố, ba bài toán. (a) Semantic segmentation gán cho mọi pixel một lớp, nên hai chiếc xe chồng lên nhau thành một vùng "car". (b) Instance segmentation tách riêng hai xe nhưng bỏ qua nền. (c) Panoptic segmentation làm cả hai: các lớp stuff (trời, đường) và các thing có mã riêng.</figcaption>
</figure>

Các phần tiếp theo xây dựng một mạng cho semantic segmentation, bài toán đơn giản nhất trong ba loại. Instance segmentation thường được xây trên một detector và được trình bày sau đó (xem [Instance segmentation với Mask R-CNN](#instance-segmentation-with-mask-r-cnn)).

## Phân loại từng pixel bằng mạng tích chập hoàn toàn {#per-pixel-classification-with-a-fully-convolutional-network}
Semantic segmentation là phân loại ảnh thực hiện tại từng pixel. Một bộ phân loại ảnh cho ra $$K$$ điểm số, mỗi lớp một điểm. Với một ảnh $$H \times W$$ pixel, một mạng phân vùng cho ra $$K$$ điểm số tại mỗi pixel, viết là $$\hat Y \in \mathbb{R}^{H \times W \times K}$$. Tại mỗi pixel, một [[Softmax]] biến các điểm số thành xác suất, và pixel nhận lớp có xác suất cao nhất.

Một CNN được xây để phân loại không làm được việc này ngay. Nó kết thúc bằng các lớp dense, vốn cần đầu vào có kích thước cố định và trộn mọi vị trí lại với nhau, nên đầu ra nói "ô tô" mà không nói ở đâu. **Fully convolutional network** (FCN, mạng tích chập hoàn toàn, 2015) chỉ ra cách lấy một map từ một bộ phân loại như vậy mà không đổi trọng số của nó.

1. **Xem lớp dense đầu tiên.** Giả sử đầu vào của nó là một feature map có $$7 \times 7$$ vị trí và $$C$$ kênh. Mỗi đơn vị của lớp lấy tổng có trọng số của toàn bộ $$7 \cdot 7 \cdot C$$ con số.
2. **Coi nó như một bộ lọc.** Một bộ lọc tích chập $$7 \times 7$$ cũng lấy đúng tổng có trọng số đó trên cửa sổ $$7 \times 7$$ nằm dưới nó. Trên một map $$7 \times 7$$ chỉ có một cửa sổ, nên hai cách cho cùng kết quả.
3. **Dùng ảnh lớn hơn.** Giờ feature map lớn hơn $$7 \times 7$$. Lớp dense không còn vừa nữa, nhưng bộ lọc thì trượt trên map và cho một kết quả tại mỗi vị trí.
4. **Làm tương tự với các lớp dense phía sau.** Chúng chỉ nhìn các đầu ra tại một vị trí, nên trở thành tích chập $$1 \times 1$$.

Giờ mạng nhận được ảnh có kích thước khác nhau và cho ra một *lưới* điểm lớp thay vì một vector, tức một bản phân vùng thô. Vì trọng số giữ nguyên, một mạng đã được huấn luyện để phân loại hàng triệu bức ảnh có nhãn của ImageNet có thể làm điểm xuất phát cho phân vùng ([[Transfer Learning]]).

Vấn đề là lưới này quá thô. Trong nhiều CNN, feature map cuối cùng có một vị trí cho mỗi 32 pixel theo mỗi chiều (stride 32). Khi đó một ảnh đường phố $$512 \times 1024$$ pixel chỉ cho $$16 \times 32$$ vị trí, vì $$512/32 = 16$$ và $$1024/32 = 32$$. Mỗi vị trí đại diện cho một hình vuông $$32 \times 32$$ pixel. Khi phóng lưới này lên bằng cả bức ảnh, các cạnh bị nhòe và những vật mảnh như cột điện biến mất. FCN cải thiện điều này bằng cách tính thêm điểm lớp từ các feature map sớm hơn, mịn hơn (stride 16 và 8) rồi cộng chúng vào trong lúc phóng to. Hầu hết các mạng phân vùng về sau cũng kết hợp hai thứ: các map thô biết trong một vùng có cái gì, và các map mịn biết các cạnh của nó nằm ở đâu.

## U-Net {#u-net}
Các lớp sâu biết *cái gì* có trong một vùng nhưng không còn biết chính xác nó ở đâu; các lớp đầu thấy chính xác các cạnh nhưng không biết chúng thuộc về cái gì. Một mạng **encoder–decoder** dùng cả hai.

- **Encoder** là một CNN giống các mạng dùng để phân loại. Nó làm việc theo từng tầng. Mỗi tầng giảm một nửa chiều cao và chiều rộng của map và tăng số kênh. Cuối cùng là một map nhỏ, gọi là bottleneck, có các vector mô tả trong mỗi vùng có gì.
- **Decoder** đi theo chiều ngược lại. Mỗi tầng của nó tăng gấp đôi chiều cao và chiều rộng, cho tới khi map có lại kích thước của đầu vào.
- **Skip connection** chép feature map của mỗi tầng encoder sang tầng decoder có cùng kích thước. Chúng cung cấp cho decoder các cạnh chính xác, vốn đã mất ở bottleneck.

Mạng nổi tiếng nhất thuộc loại này là **U-Net** (2015). Nó được thiết kế cho ảnh hiển vi trong sinh học, nơi chỉ có ít ảnh gán nhãn (một tập huấn luyện trong bài báo có 30 ảnh), và nay được dùng để phân vùng trong nhiều lĩnh vực. Skip connection của nó **nối** (concatenate) hai map: nếu map của decoder và map của encoder có 64 kênh mỗi cái, chúng được ghép thành một map 128 kênh, và các phép tích chập tiếp theo học cách kết hợp chúng. [[Residual Connections|Kết nối tắt]] của ResNet làm việc khác. Chúng *cộng* đầu vào của một lớp vào đầu ra của nó, để mạng sâu dễ huấn luyện hơn.

<figure class="nb-fig">
<img src="/assets/img/notebook/image-segmentation-unet.png" alt="Sơ đồ mạng hình chữ U. Các thanh màu xanh dương là feature map, ghi số kênh (1, 64, 128, 256, 512, 1024) và kích thước không gian (từ 572 nhân 572 xuống 28 nhân 28). Bên trái đi xuống theo các mũi tên đỏ max pool, bên phải đi lên theo các mũi tên xanh lá up-convolution, và các mũi tên xám dài copy and crop nối mỗi tầng bên trái với tầng bên phải ở cùng độ cao. Chú giải: conv 3x3 ReLU, copy and crop, max pool 2x2, up-conv 2x2, conv 1x1." width="640" loading="lazy">
<figcaption>Hình 2. U-Net. Số phía trên mỗi thanh là số kênh. Trong encoder (bên trái), mỗi tầng áp hai phép tích chập 3×3, sau đó max pooling 2×2 giảm một nửa chiều cao và chiều rộng, và tầng kế tiếp tăng gấp đôi số kênh. Trong decoder (bên phải), up-convolution 2×2, được giải thích ở phần sau, tăng gấp đôi kích thước, rồi map encoder của cùng tầng được nối vào (mũi tên xám). Bản gốc không có padding, nên mỗi phép tích chập 3×3 làm map nhỏ đi 2 pixel theo mỗi chiều, và map encoder phải được cắt bớt cho vừa. Ngày nay phần lớn các bản cài đặt dùng padding, nên đầu vào và đầu ra cùng kích thước. Một phép tích chập 1×1 cuối cùng cho ra các điểm lớp của từng pixel.
<span class="nb-credit">Nguồn: Ronneberger, Fischer and Brox (2015), <a href="https://arxiv.org/abs/1505.04597">U-Net: Convolutional Networks for Biomedical Image Segmentation</a>, MICCAI 2015, Fig. 1.</span></figcaption>
</figure>

Kích thước bị giảm một nửa bốn lần. Với padding, một đầu vào $$256 \times 256$$ giảm còn 128, 64, 32 và cuối cùng là $$16 \times 16$$ ở bottleneck, rồi decoder đi ngược lại qua $$32, 64, 128$$ tới $$256 \times 256$$. Chiều cao và chiều rộng của đầu vào phải chia hết cho $$2^4 = 16$$. Nếu không, một kích thước nào đó sẽ bị làm tròn xuống trên đường đi, và map của decoder không còn cùng kích thước với map encoder mà nó cần nối vào.

Nhiều mô hình phân vùng mới hơn giữ hình dạng này nhưng dùng một ResNet hay [[Vision Transformer]] đã pretrain làm encoder, với một decoder nhỏ. Một họ khác, DeepLab, tránh làm map nhỏ đến vậy ngay từ đầu (xem [Dilated convolution](#dilated-convolutions)).

## Phóng to và transposed convolution {#upsampling-and-the-transposed-convolution}
Decoder cần làm các map *lớn hơn*. Có hai lựa chọn phổ biến.

**Nội suy rồi tích chập.** Trước hết phóng to map theo một quy tắc cố định. Nội suy nearest-neighbour gán cho mỗi vị trí mới giá trị của vị trí cũ gần nhất; nội suy bilinear lấy trung bình có trọng số của bốn vị trí gần nhất. Cả hai đều không có trọng số cần học. Sau đó một phép tích chập thường với trọng số được học cải thiện kết quả.

**Transposed convolution** (còn gọi là "up-convolution", hoặc "deconvolution", một tên dễ gây hiểu nhầm vì nó không đảo ngược phép tích chập). Phép này phóng to map bằng trọng số được học. Mỗi giá trị đầu vào được nhân với toàn bộ kernel, và kết quả được đặt lên đầu ra như một con dấu. Với giá trị đầu vào kế tiếp, con dấu dịch thêm $$s$$ vị trí đầu ra; $$s$$ là stride. Chỗ nào các con dấu chồng lên nhau thì các giá trị được cộng lại.

**Tính tay.** Lấy đầu vào 1 chiều $$x = (1, 2)$$, kernel $$w = (1, 2, 1)$$ và stride $$s = 2$$ (Hình 3).

1. Đầu vào thứ nhất đóng dấu $$1 \cdot w = (1, 2, 1)$$ tại các vị trí 0 đến 2.
2. Đầu vào thứ hai đóng dấu $$2 \cdot w = (2, 4, 2)$$ xa hơn hai bước, tại các vị trí 2 đến 4.
3. Vị trí 2 nhận giá trị từ cả hai. Cộng lại được

$$
y = (1,\ 2,\ 1 + 2,\ 4,\ 2) = (1,\ 2,\ 3,\ 4,\ 2) .
$$

Hai đầu vào đã thành năm đầu ra. [[Backpropagation]] thực hiện đúng phép tính này khi truyền gradient ngược qua một phép tích chập có stride 2 ([[Convolutional Neural Networks]] có chứng minh). Ở đây nó được dùng trong lượt tính xuôi.

**Kích thước đầu ra.** Với $$n$$ đầu vào, con dấu cuối cùng bắt đầu sau con dấu đầu tiên $$(n - 1)\, s$$ vị trí và dài $$k$$, trong đó $$k$$ là kích thước kernel. Padding $$p$$ cắt bỏ $$p$$ vị trí ở mỗi đầu. Vậy độ dài đầu ra theo một trục là

$$
n_{\text{out}} = (n - 1)\, s - 2p + k .
$$

Trong ví dụ, $$n = 2$$, $$s = 2$$, $$k = 3$$ và $$p = 0$$, nên $$(2 - 1) \cdot 2 - 0 + 3 = 5$$. Một phép tích chập thường với cùng $$k$$, $$s$$ và $$p$$ đi ngược từ $$n_{\text{out}}$$ về $$n$$ vị trí, theo công thức kích thước $$n = \lfloor (n_{\text{out}} + 2p - k)/s \rfloor + 1$$; ở đây $$\lfloor (5 - 3)/2 \rfloor + 1 = 2$$. Hai thiết lập phổ biến làm kích thước tăng đúng gấp đôi:

- $$k = 2, s = 2, p = 0$$ cho $$(n - 1) \cdot 2 + 2 = 2n$$.
- $$k = 4, s = 2, p = 1$$ cho $$(n - 1) \cdot 2 - 2 + 4 = 2n$$.

Với một map $$16 \times 16$$, cả hai đều cho $$32 \times 32$$.

<figure class="nb-fig">
<svg viewBox="0 0 640 230" width="640" role="img" aria-label="Transposed convolution một chiều. Các ô đầu vào 1 và 2. Ô thứ nhất đóng dấu kernel nhân 1, giá trị 1, 2, 1, tại vị trí đầu ra 0 đến 2; ô thứ hai đóng dấu kernel nhân 2, giá trị 2, 4, 2, tại vị trí 2 đến 4. Tổng là 1, 2, 3, 4, 2; vị trí 2 nhận hai lần đóng góp.">
<text class="t" x="20" y="30">đầu vào x</text>
<rect class="fm" x="40" y="44" width="40" height="34"/><rect class="fm" x="80" y="44" width="40" height="34"/>
<rect class="cm thin" x="40" y="44" width="80" height="34"/><line class="cm thin" x1="80" y1="44" x2="80" y2="78"/>
<text class="t tc" x="60" y="66">1</text><text class="t tc" x="100" y="66">2</text>
<text class="ts" x="20" y="196">kernel w = (1, 2, 1)</text>
<text class="ts" x="20" y="212">stride 2</text>
<path class="ax" d="M60,78 V86 Q60,111 200,111 H212"/><path class="ax" d="M205,107 L212,111 L205,115"/>
<path class="ax" d="M100,78 V96 Q100,151 200,151 H212"/><path class="ax" d="M205,147 L212,151 L205,155"/>
<text class="ts tc" x="250" y="40">0</text><text class="ts tc" x="290" y="40">1</text><text class="ts tc" x="330" y="40">2</text><text class="ts tc" x="370" y="40">3</text><text class="ts tc" x="410" y="40">4</text>
<text class="ts" x="220" y="56">vị trí đầu ra</text>
<rect class="f1" x="230" y="94" width="120" height="34" fill-opacity="0.2"/>
<path class="c1 thin" d="M230,94 H350 V128 H230 Z M270,94 V128 M310,94 V128"/>
<text class="t tc" x="250" y="116">1</text><text class="t tc" x="290" y="116">2</text><text class="t tc" x="330" y="116">1</text>
<rect class="f2" x="310" y="134" width="120" height="34" fill-opacity="0.2"/>
<path class="c2 thin" d="M310,134 H430 V168 H310 Z M350,134 V168 M390,134 V168"/>
<text class="t tc" x="330" y="156">2</text><text class="t tc" x="370" y="156">4</text><text class="t tc" x="410" y="156">2</text>
<text class="ts" x="440" y="116">1 · w</text><text class="ts" x="440" y="156">2 · w</text>
<rect class="f3" x="310" y="184" width="40" height="34" fill-opacity="0.35"/>
<path class="cm" d="M230,184 H430 V218 H230 Z M270,184 V218 M310,184 V218 M350,184 V218 M390,184 V218"/>
<text class="tb tc" x="250" y="206">1</text><text class="tb tc" x="290" y="206">2</text><text class="tb tc" x="330" y="206">3</text><text class="tb tc" x="370" y="206">4</text><text class="tb tc" x="410" y="206">2</text>
<text class="ts" x="440" y="206">tổng y</text>
<text class="ts" x="500" y="190">vị trí 2 nhận</text><text class="ts" x="500" y="205">hai con dấu, các</text><text class="ts" x="500" y="220">vị trí khác một</text>
</svg>
<figcaption>Hình 3. Ví dụ vừa tính ở trên: một transposed convolution với kernel (1, 2, 1) và stride 2. Mỗi giá trị đầu vào được nhân với kernel, và con dấu thứ hai được đặt sau con dấu đầu hai vị trí đầu ra. Chỗ chúng chồng lên nhau, các giá trị được cộng lại. Kích thước kernel (3) không phải bội của stride (2), nên vị trí 2 nhận hai con dấu còn các vị trí khác chỉ một. Sự chồng lấn không đều này gây ra hiện tượng bàn cờ (checkerboard artifact) được mô tả bên dưới.</figcaption>
</figure>

Khi $$k$$ không phải bội của $$s$$, như ở đây, một số vị trí đầu ra nhận nhiều con dấu hơn những vị trí khác. Trong một bức ảnh, điều này xảy ra theo cả hai chiều và có thể để lại một họa tiết đều đặn gồm các ô sáng và tối, gọi là **checkerboard artifact** (hiện tượng bàn cờ), thấy rõ trong nhiều ảnh sinh ra thời kỳ đầu. Nếu $$k$$ chia hết cho $$s$$ (như $$k = 4, s = 2$$, hoặc $$k = s = 2$$), mọi vị trí không nằm sát biên đều nhận cùng số con dấu. Họa tiết vẫn có thể xuất hiện nếu các trọng số học được của kernel không đều, nhưng nhẹ hơn. Nội suy rồi tích chập không dùng con dấu nào và là lựa chọn an toàn hơn.

## Dilated convolution {#dilated-convolutions}
Thay vì phóng to một map nhỏ, ta có thể tránh làm nó nhỏ đến vậy. Nếu bỏ hai lần giảm một nửa cuối cùng của một CNN, map cuối của nó có stride 8 thay vì 32. Nhưng khi đó mỗi bộ lọc 3×3 ở các lớp cuối chỉ thấy một phần nhỏ hơn của ảnh, mà vùng xung quanh thường giúp nhận ra một pixel thuộc về cái gì. Một phép tích chập **dilated** (còn gọi là atrous, tích chập giãn) giúp bộ lọc nhìn xa hơn mà không thêm trọng số. Nó chừa khoảng trống, để các trọng số cạnh nhau của kernel được áp vào những vị trí cách nhau $$d$$. Với $$d = 1$$, đó là tích chập thường. Với $$d = 2$$, một hàng 3 trọng số đọc các vị trí 0, 2 và 4, nên trải trên 5 vị trí. Tổng quát, một kernel kích thước $$k$$ có $$k - 1$$ bước giữa các trọng số, và mỗi bước thêm $$d - 1$$ vị trí bị bỏ qua, nên theo một trục nó trải trên

$$
k_{\text{eff}} = k + (k - 1)(d - 1)
$$

vị trí. Kernel 3×3 với $$d = 2$$ phủ 5×5, còn với $$d = 4$$ nó phủ $$3 + 2 \cdot 3 = 9$$, tức 9×9, vẫn chỉ với 9 trọng số.

Giờ xếp chồng ba lớp 3×3 có stride 1 và độ giãn 1, 2 và 4. Mỗi lớp mở rộng receptive field, phần đầu vào mà một đầu ra phụ thuộc vào, thêm $$2d$$. Nó tăng từ 3 lên $$3 + 4 = 7$$ rồi lên $$7 + 8 = 15$$, trong khi map giữ nguyên kích thước. Ba lớp thường chỉ đạt tới 7. Các mô hình DeepLab được xây dựng trên ý tưởng này. Chúng còn áp nhiều phép tích chập giãn với các $$d$$ khác nhau lên cùng một map, để nhìn cả vùng xung quanh nhỏ lẫn lớn cùng lúc (atrous spatial pyramid pooling). Cái giá là bộ nhớ và tính toán: một map stride 8 có số vị trí gấp $$4 \cdot 4 = 16$$ lần một map stride 32.

## Instance segmentation với Mask R-CNN {#instance-segmentation-with-mask-r-cnn}
Semantic segmentation không tách được hai chiếc xe chạm nhau, vì pixel của cả hai đều mang nhãn "car". Instance segmentation thường bắt đầu từ một [[Object Detection|detector]], vốn đã đặt mỗi đối tượng vào một khung riêng, rồi quyết định những pixel nào trong khung thuộc về đối tượng. **Mask R-CNN** (2017) làm như vậy. Nó là detector Faster R-CNN, vốn đề xuất các vùng rồi dự đoán lớp và khung cho từng vùng, và có thêm một đầu ra. Với mỗi vùng, một mạng tích chập hoàn toàn nhỏ dự đoán thêm một mask gồm $$28 \times 28$$ giá trị. Mask được đổi kích thước cho bằng khung và đặt vào đúng vị trí của khung trong ảnh.

<figure class="nb-fig">
<img src="/assets/img/notebook/image-segmentation-mask-rcnn.png" alt="Sơ đồ pipeline. Một bức ảnh trẻ em chơi bóng đá, có khung quanh một cầu thủ, đi vào một khối feature map lớn; một vùng dạng lưới trong khối đó được RoIAlign trích ra thành một khối nhỏ hơn, rồi rẽ nhánh tới đầu ra lớp và khung, và qua hai lớp conv tới một mask; bên phải là chính bức ảnh đó, mỗi cầu thủ và quả bóng được phủ một mask màu khác nhau." width="640" loading="lazy">
<figcaption>Hình 4. Mask R-CNN. Đặc trưng của mỗi vùng đề xuất được đọc từ feature map bằng RoIAlign, giải thích bên dưới. Một nhánh dự đoán lớp và chỉnh lại khung, như trong Faster R-CNN. Nhánh thứ hai, một mạng tích chập nhỏ, dự đoán mask của đối tượng. Kết quả, ở bên phải, là mỗi đối tượng được phát hiện có một mask, kể cả quả bóng.
<span class="nb-credit">Nguồn: He, Gkioxari, Dollár and Girshick (2017), <a href="https://arxiv.org/abs/1703.06870">Mask R-CNN</a>, ICCV 2017, Fig. 1.</span></figcaption>
</figure>

Hai chi tiết quan trọng để có mask tốt.

- **RoIAlign.** Faster R-CNN cắt một vùng ra khỏi feature map bằng RoI pooling, vốn làm tròn các cạnh của vùng về những vị trí nguyên của map. Việc này làm một cạnh lệch tới nửa vị trí. Với stride 16, đó là 8 pixel trong ảnh. Lệch như vậy vẫn nhận ra được lớp của đối tượng, nhưng một mask lệch 8 pixel thì sai thấy rõ. RoIAlign không làm tròn. Khi cần một giá trị nằm giữa các vị trí, nó tính bằng nội suy bilinear.
- **Lớp và mask được dự đoán riêng.** Nhánh mask dự đoán một mask cho mỗi lớp, với một sigmoid tại mỗi pixel ("thuộc đối tượng hay không?"). Khi huấn luyện, loss, một binary cross-entropy, chỉ xét mask của lớp đúng của đối tượng. Nhờ vậy nhánh mask chỉ cần nói đối tượng nằm ở đâu, còn nhánh lớp nói nó là gì.

Một số mô hình panoptic kết hợp một nhánh semantic cho stuff với một nhánh instance cho thing. Các mô hình mới hơn, như Mask2Former, hoạt động giống [[Object Detection|DETR]], mô hình biến mỗi vector trong một số lượng cố định các vector học được (query) thành một dự đoán. Ở đây mỗi query cho ra một lớp và một mask, và mask đó có thể là thing hoặc stuff. Bản thân DETR cũng có một phiên bản panoptic.

## Hàm mất mát và mất cân bằng lớp {#losses-and-class-imbalance}
Loss chuẩn là [[Cross-Entropy and KL Divergence|cross-entropy]] tại từng pixel, lấy trung bình trên $$HW$$ pixel của ảnh:

$$
\mathcal{L}_{\text{CE}} = -\frac{1}{HW} \sum_{i=1}^{HW} \log \hat p_{i, y_i} ,
$$

trong đó $$y_i$$ là lớp đúng của pixel $$i$$ và $$\hat p_{i, y_i}$$ là xác suất mạng dành cho lớp đó. Những vùng không ai gán nhãn, hoặc không rõ thuộc lớp nào, nhận một nhãn đặc biệt gọi là **ignore**, thường là số 255. Chúng không được tính vào tổng cũng như vào số pixel.

Mọi pixel được tính như nhau, nên các lớp phủ nhiều pixel quyết định phần lớn loss. Trong một cảnh đường phố, đường, tòa nhà và trời phủ phần lớn pixel, còn cột điện, biển báo và xe đạp chỉ vài phần trăm. Một mô hình làm đúng phần đường và làm sai phần cột vẫn có thể có loss thấp. Có hai cách chữa phổ biến:

- **Trọng số lớp.** Nhân loss của mỗi pixel với một trọng số $$w_{y_i}$$ lớn hơn cho các lớp hiếm, chẳng hạn 1 chia cho tỉ lệ pixel thuộc lớp này. Khi đó một lớp chiếm 50% số pixel có trọng số $$1/0.5 = 2$$, còn một lớp chiếm 1% có trọng số $$1/0.01 = 100$$. Vì các trọng số như vậy có thể trở nên quá lớn, người ta thường dùng một bản nhẹ hơn, như căn bậc hai.
- **Dice loss.** Nó đo trực tiếp vùng dự đoán và vùng thật chồng lên nhau tốt đến đâu. Với một lớp, gọi $$p_i$$ là xác suất dự đoán rằng pixel $$i$$ thuộc lớp đó, và $$g_i$$ bằng 1 nếu nó thật sự thuộc lớp đó, bằng 0 nếu không. Khi đó

$$
\mathcal{L}_{\text{Dice}} = 1 - \frac{2 \sum_i p_i g_i}{\sum_i p_i + \sum_i g_i} .
$$

Tổng $$\sum_i p_i g_i$$ cộng các xác suất nằm trong vùng thật. Phân số bằng 1, và loss bằng 0, khi dự đoán hoàn hảo. Phân số này không phụ thuộc lớp có bao nhiêu pixel, nên sau khi lấy trung bình qua các lớp, một lớp có 100 pixel được tính ngang với một lớp có 100,000 pixel. Trong thực tế người ta cộng một hằng số nhỏ vào cả tử và mẫu, để một ảnh không có lớp này không dẫn đến phép chia cho không.

**Tính tay.** Lấy bốn pixel, trong đó hai pixel đầu thuộc lớp: $$g = (1, 1, 0, 0)$$. Mạng dự đoán $$p = (0.9, 0.8, 0.2, 0.1)$$. Khi đó $$\sum p_i g_i = 0.9 + 0.8 = 1.7$$, $$\sum p_i = 2.0$$ và $$\sum g_i = 2$$. Phân số là $$2 \cdot 1.7 / (2.0 + 2) = 3.4 / 4 = 0.85$$ và loss là $$0.15$$.

Khi một lớp chỉ phủ rất ít pixel, một pixel duy nhất cũng làm phân số thay đổi nhiều, nên gradient của Dice loss nhảy mạnh từ batch này sang batch khác. Vì vậy nhiều người cộng cross-entropy và Dice loss lại với nhau. Focal loss trong [[Object Detection]], loss giảm trọng số của những pixel mạng đã làm đúng, là lựa chọn thứ ba.

## Pixel accuracy, IoU và Dice {#pixel-accuracy-iou-and-dice}
**Pixel accuracy** là tỉ lệ pixel nhận đúng nhãn. Giống như accuracy trong mọi bài toán có những lớp lớn hơn hẳn các lớp khác, nó do các lớp lớn quyết định ([[Evaluation Metrics]]). Thước đo chuẩn là **IoU** (intersection over union) của từng lớp. Như với khung, nó chia diện tích phần chung cho diện tích của toàn bộ vùng mà cả hai phủ cộng lại, nhưng ở đây hai diện tích là các pixel được dự đoán thuộc lớp và các pixel thật sự thuộc lớp:

$$
\mathrm{IoU}_c = \frac{TP_c}{TP_c + FP_c + FN_c}, \qquad \mathrm{mIoU} = \frac{1}{K} \sum_{c=1}^{K} \mathrm{IoU}_c ,
$$

trong đó $$TP_c$$ đếm các pixel được gán đúng lớp $$c$$, $$FP_c$$ các pixel bị gán nhầm thành $$c$$ và $$FN_c$$ các pixel thuộc lớp $$c$$ nhưng bị gán thành lớp khác. **Mean IoU** (mIoU) là trung bình qua $$K$$ lớp, nên một lớp nhỏ được tính ngang với lớp đường.

**Hệ số Dice** của một lớp là $$2\,TP / (2\,TP + FP + FN)$$. Nó là điểm F1 tính trên pixel, và chính là phân số trong Dice loss khi mọi $$p_i$$ bằng 0 hoặc 1. Có thể tính nó từ IoU bằng $$\mathrm{Dice} = 2\,\mathrm{IoU} / (1 + \mathrm{IoU})$$. Khi IoU tăng thì Dice cũng tăng, nên với một lớp, cả hai xếp các mô hình theo cùng thứ tự. Dice là con số lớn hơn, trừ tại 0 và 1, nơi chúng bằng nhau.

**Tính tay.** Một mảnh ảnh có $$10 \times 10 = 100$$ pixel gồm 96 pixel nền và 4 pixel của một cột điện mảnh.

1. Mô hình A gán mọi pixel là nền. Nó đúng 96 trên 100 pixel, tức pixel accuracy $$96/100 = 96\%$$. Nó không tìm được pixel nào của cột, nên IoU của cột là $$0$$. Với nền, $$TP = 96$$, $$FP = 4$$ và $$FN = 0$$, nên IoU là $$96/100 = 0.96$$. mIoU là $$(0 + 0.96)/2 = 0.48$$.
2. Mô hình B gán 6 pixel là cột. Trong đó 3 pixel đúng, 3 pixel sai, và nó bỏ sót 1 pixel của cột. Với cột, $$TP = 3$$, $$FP = 3$$ và $$FN = 1$$, nên IoU là $$3/(3 + 3 + 1) = 3/7 = 0.43$$ và Dice là $$6/10 = 0.60$$. Với nền, $$TP = 96 - 3 = 93$$, $$FP = 1$$ (pixel cột bị bỏ sót) và $$FN = 3$$, nên IoU là $$93/97 = 0.96$$. mIoU là $$(0.43 + 0.96)/2 = 0.69$$, còn pixel accuracy là $$(3 + 93)/100 = 96\%$$.

Hai mô hình có cùng pixel accuracy. mIoU cho thấy B tìm được phần lớn cái cột còn A không tìm được gì. Công thức liên hệ Dice và IoU cho cùng giá trị Dice với mô hình B: $$2 \cdot 0.429 / 1.429 = 0.60$$.

**Khi so sánh các con số, hãy xem IoU được lấy trung bình thế nào.** Các benchmark như Cityscapes (cảnh đường phố) và PASCAL VOC (ảnh đời thường) cộng dồn $$TP$$, $$FP$$ và $$FN$$ của từng lớp trên *toàn bộ* tập test rồi tính IoU một lần. Tính IoU cho từng ảnh rồi lấy trung bình sẽ cho một con số khác. Cách này còn có một lỗ hổng: nếu một lớp không xuất hiện trong ảnh lẫn trong dự đoán, IoU của nó ở đó là $$0/0$$.

**Panoptic segmentation có chỉ số riêng**, vì có hai điều quan trọng: từng đối tượng có được tìm thấy không, và đường viền của nó khớp đến đâu. **Panoptic quality** (PQ) làm việc với các vùng (segment), trong đó một vùng là toàn bộ pixel của một đối tượng hoặc của một loại stuff. Trước hết nó ghép cặp các vùng dự đoán và vùng thật cùng lớp có IoU trên 0.5. Ở đây $$TP$$ đếm số cặp, $$FP$$ đếm các vùng dự đoán không có cặp và $$FN$$ đếm các vùng thật không có cặp:

$$
\mathrm{PQ} = \frac{\sum_{\text{TP}} \mathrm{IoU}}{\lvert TP \rvert + \tfrac{1}{2} \lvert FP \rvert + \tfrac{1}{2} \lvert FN \rvert} .
$$

Tử số cộng IoU của các cặp. Ở mẫu số, một vùng thừa hoặc một vùng bị bỏ sót được tính một nửa, như trong điểm F1. Giả sử một bức ảnh có 3 ô tô. Mô hình tìm được hai chiếc, với IoU 0.8 và 0.6, bỏ sót chiếc thứ ba, và dự đoán thêm một chiếc không có thật. Vậy có 2 cặp, 1 vùng thừa và 1 vùng bị bỏ sót, và $$\mathrm{PQ} = (0.8 + 0.6) / (2 + 0.5 + 0.5) = 1.4/3 = 0.47$$. Đường viền kém chính xác hơn làm tử số giảm; đối tượng bị bỏ sót hoặc bịa ra làm mẫu số tăng. PQ được tính cho từng lớp rồi lấy trung bình.

## Segment Anything {#segment-anything}
Mọi mô hình ở trên chỉ phân vùng một danh sách lớp cố định mà nó đã được huấn luyện. **Segment Anything** (SAM, 2023) thì phân vùng bất cứ thứ gì người dùng chỉ vào. Thứ người dùng đưa cho nó, như một cú nhấp chuột, một khung hay một mask thô, gọi là **prompt**. SAM có ba phần:

- một [[Vision Transformer]] lớn biến ảnh thành các đặc trưng. Đây là phần chậm, nhưng nó chỉ chạy một lần cho mỗi ảnh.
- một prompt encoder nhỏ biến prompt thành các vector.
- một mask decoder nhỏ kết hợp hai thứ đó bằng [[Attention]] và cho ra mask trong chưa tới một giây. Nhờ vậy người dùng có thể nhấp nhiều lần trên cùng một ảnh và thấy mask thay đổi.

Một cú nhấp chuột có thể mang nhiều nghĩa: cái bánh xe, chiếc xe, hay chiếc xe cùng rơ-moóc của nó. Vì vậy SAM cho ra ba mask, và kèm theo mỗi mask, nó tự ước lượng mask đó khớp đến đâu (một IoU dự đoán).

SAM được huấn luyện trên SA-1B, một tập dữ liệu gồm 11 triệu ảnh với 1.1 tỉ mask. Con người không thể vẽ tay nhiều như vậy. Ban đầu, người gán nhãn sửa các mask do một bản SAM sớm gợi ý, rồi SAM được huấn luyện lại trên kết quả đó, lặp lại nhiều lần. Cuối cùng, mô hình tự tạo mask mà không cần người giúp, và tập dữ liệu được công bố chỉ gồm các mask này. Nó phân vùng được những loại đối tượng chưa từng được huấn luyện, trong ảnh đời thường, ảnh chụp từ drone hay tranh vẽ, mà không cần fine-tune. Nhưng nó chỉ cho ra mask, không cho ra tên của đối tượng. Để có tên, trước đây người ta thường kết hợp nó với một mô hình khác, chẳng hạn một [[Object Detection#Open-vocabulary detection|detector open-vocabulary]], vốn tìm khung cho các tên lớp được cho bằng văn bản; các khung đó được dùng làm prompt cho SAM. SAM 2 (2024) làm việc được cả với video: người dùng đánh dấu một đối tượng trong một khung hình, và mô hình theo dõi nó qua các khung hình khác.

SAM 3 (2025) còn có thể được hỏi bằng tên. Prompt của nó có thể là một cụm danh từ ngắn như "yellow school bus", hoặc một khung quanh một ví dụ. Nó trả về mask cho mọi đối tượng khớp trong một ảnh hay một video ngắn, và trong video nó vẫn nhận ra từng đối tượng khi chuyển từ khung hình này sang khung hình khác. Bên trong có một detector kiểu DETR, nhận prompt và tìm các đối tượng, cùng một tracker được xây giống SAM 2, theo dõi chúng. Vì vậy không còn cần một detector riêng. Cụm từ phải đơn giản. Với một mô tả cần suy luận, như "người không cầm ô", một [[Vision-Language Models|vision-language model]] trước hết phải xác định mô tả đó nói về cái gì.

## Những lỗi thường gặp {#pitfalls}
- **Đổi kích thước map nhãn.** Một map nhãn lưu số của một lớp tại mỗi pixel. Hãy đổi kích thước nó bằng nội suy nearest-neighbour, vốn chỉ chép lại các số có sẵn. Nội suy bilinear lấy trung bình: ở chính giữa lớp 3 và lớp 7, nó ghi 5, một lớp không hề có ở đó.
- **Biến đổi ảnh và mask cùng nhau.** Nếu một ảnh huấn luyện bị lật, cắt, xoay hay co giãn, mask của nó phải được biến đổi theo đúng cách đó. Thay đổi màu chỉ áp cho ảnh.
- **Nhãn ignore.** Một số tập dữ liệu gọi chúng là "void". Hãy đảm bảo cả loss lẫn thước đo đều bỏ qua các pixel này. Nếu "void" bị tính như một lớp, mIoU không còn so sánh được với các con số đã công bố.
- **Vật mảnh.** Trong một map stride 32, một cột điện rộng 10 pixel còn hẹp hơn một vị trí. Nếu các vật mảnh quan trọng, hãy dùng skip connection, một mạng có stride 8, hoặc ảnh đầu vào lớn hơn.
- **Ảnh lớn.** Ảnh vệ tinh và ảnh hàng không thường quá lớn để đưa vào bộ nhớ GPU cùng một lúc. Hãy cắt chúng thành các ô chồng lấn, dự đoán từng ô, rồi ghép kết quả lại. Ở chỗ các ô chồng nhau, hãy giữ dự đoán từ phần giữa của ô, vì ở gần mép ô mô hình không thấy những gì nằm bên ngoài.
- **Mép không rõ ràng.** Người gán nhãn bất đồng nhiều nhất ở mép đối tượng, nên một khác biệt nhỏ về mIoU giữa hai mô hình có thể đến từ nhãn. Nếu mép chính xác là quan trọng, hãy dùng thêm một thước đo chỉ xét các pixel gần mép.
- **Số của lớp khác nhau.** Lớp 3 trong tập dữ liệu này không phải lớp 3 trong tập khác, và một mô hình đã pretrain có thể dùng một danh sách khác nữa. Trước khi huấn luyện hay đánh giá, hãy ghi rõ số nào ứng với số nào và chuyển đổi chúng.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một transposed convolution với kernel 3, stride 2 và padding 1 được áp lên một map $$32 \times 32$$. Đầu ra có kích thước bao nhiêu, và làm sao để được đúng $$64 \times 64$$?</summary>

Với $$n = 32$$, $$s = 2$$, $$p = 1$$ và $$k = 3$$, công thức cho $$n_{\text{out}} = (32 - 1) \cdot 2 - 2 + 3 = 63$$, tức $$63 \times 63$$. Một cách để đạt 64 là một thiết lập mà các thư viện deep learning gọi là `output_padding`: với giá trị 1, nó làm đầu ra dài thêm một vị trí. Cách khác là dùng kernel 4 với stride 2 và padding 1, cho $$31 \cdot 2 - 2 + 4 = 64$$. Cách này còn tránh được chồng lấn không đều, vì 4 là bội của 2.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình cảnh đường phố có pixel accuracy 98% nhưng mIoU chỉ 0.45. Làm sao cả hai cùng đúng?</summary>

Hầu hết pixel thuộc về vài lớp lớn (đường, tòa nhà, trời), và mô hình làm đúng các lớp đó, nên pixel accuracy cao. mIoU lấy trung bình IoU qua các lớp, nên các lớp nhỏ như cột điện, biển báo và xe đạp được tính ngang với lớp đường. Nếu mô hình phân vùng chúng kém, IoU thấp của chúng kéo giá trị trung bình xuống. Ví dụ tính tay trong phần [Pixel accuracy, IoU và Dice](#pixel-accuracy-iou-and-dice) cho thấy đúng hiệu ứng này.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một lớp có IoU 0.5. Hệ số Dice của nó là bao nhiêu? Còn với IoU 0.8?</summary>

$$\mathrm{Dice} = 2\,\mathrm{IoU}/(1 + \mathrm{IoU})$$: $$1/1.5 = 0.67$$ với IoU 0.5, và $$1.6/1.8 = 0.89$$ với IoU 0.8. Dice luôn lớn hơn hoặc bằng IoU, và hai giá trị chỉ bằng nhau tại 0 và 1.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao skip của U-Net nối đặc trưng encoder thay vì cộng chúng, như kết nối tắt của ResNet?</summary>

Hai thứ có nhiệm vụ khác nhau. Một kết nối tắt cộng đầu vào của một lớp vào đầu ra của nó để mạng sâu dễ huấn luyện hơn; lớp đó chỉ cần học một thay đổi so với đầu vào. Một skip của U-Net ghép hai loại thông tin khác nhau: map của encoder có các cạnh và vị trí chính xác, còn map của decoder cho biết trong mỗi vùng có gì. Phép nối giữ lại cả hai tập kênh, và các phép tích chập tiếp theo học cách kết hợp chúng. Phép cộng sẽ trộn chúng thành một tập theo một quy tắc cố định.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn đổi kích thước mask huấn luyện bằng nội suy bilinear để tiết kiệm bộ nhớ. Điều gì sẽ sai?</summary>

Các số trong mask là tên của lớp, không phải đại lượng như độ sáng, nên trung bình của chúng không có ý nghĩa. Nội suy bilinear lấy trung bình các giá trị cạnh nhau. Vì vậy dọc đường biên giữa lớp 3 và lớp 7, một số pixel thành 5, tức một lớp khác, hoặc một số như 4.2, không phải lớp nào cả. Mô hình học nhãn sai ở các mép. Hãy dùng nội suy nearest-neighbour cho mask.

</details>

## Tìm hiểu thêm {#learn-more}
- [Long, Shelhamer and Darrell, Fully Convolutional Networks for Semantic Segmentation](https://arxiv.org/abs/1411.4038): biến một bộ phân loại thành bộ dự đoán từng pixel, với skip từ các lớp mịn hơn.
- [Ronneberger, Fischer and Brox, U-Net](https://arxiv.org/abs/1505.04597): encoder–decoder với skip nối kênh.
- [He et al., Mask R-CNN](https://arxiv.org/abs/1703.06870): instance segmentation xây trên Faster R-CNN, với RoIAlign.
- [Odena, Dumoulin and Olah, Deconvolution and Checkerboard Artifacts](https://distill.pub/2016/deconv-checkerboard/): giải thích có minh họa về chồng lấn không đều trong transposed convolution.
- [Kirillov et al., Segment Anything](https://arxiv.org/abs/2304.02643): phân vùng theo prompt và tập dữ liệu SA-1B.
- [Carion et al., SAM 3: Segment Anything with Concepts](https://arxiv.org/abs/2511.16719): tìm, phân vùng và theo dõi mọi đối tượng khớp với một cụm từ hay một ví dụ.
