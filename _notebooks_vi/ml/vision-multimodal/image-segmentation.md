---
title: Image Segmentation
subtitle: "Phân vùng ảnh"
updated: 2027-01-01
order: 6
tags: [vision, segmentation]
aliases: [Segmentation, Semantic Segmentation, Instance Segmentation, Panoptic Segmentation, U-Net, Mask R-CNN, Segment Anything, SAM, mIoU]
---
> **Vì sao quan trọng?** Một khung bao quanh con đường chẳng nói được bao nhiêu về việc con đường thật sự nằm ở đâu. Phân vùng (segmentation) gán nhãn cho từng pixel: pixel này là đường, pixel kia là vỉa hè, những pixel này thuộc chiếc xe thứ hai. Xe tự lái cần biết vùng có thể chạy được, người làm bản đồ cần đường viền các tòa nhà từ ảnh vệ tinh, phần mềm chỉnh ảnh cần tách một người ra khỏi nền. Những công cụ mà bài toán này đưa ra, mạng encoder–decoder với skip connection, transposed convolution và các thước đo chồng lấn như IoU và Dice, được dùng rộng rãi ngoài phân vùng, chẳng hạn trong các bộ khử nhiễu U-Net của [[Diffusion Models]].

**Cần biết trước:** [[Convolutional Neural Networks]] · [[Object Detection]] · [[Cross-Entropy and KL Divergence]] · [[Evaluation Metrics]] · [[Residual Connections]] · [[Transfer Learning]]<br>**Đọc tiếp:** [[Diffusion Models]] · [[Autoencoders and VAEs]] · [[Vision Transformer]] · [[Vision-Language Models]]
{: .nb-path}

## Ba kiểu phân vùng {#three-kinds-of-segmentation}
Phân vùng gán nhãn cho pixel thay vì cho cả bức ảnh. Ba phiên bản của bài toán khác nhau ở chỗ nhãn nói lên điều gì.

- **Semantic segmentation** (phân vùng ngữ nghĩa) gán cho mỗi pixel một lớp: đường, trời, ô tô, người. Hai chiếc xe đứng cạnh nhau thành một vùng "car" duy nhất; mô hình không nói có bao nhiêu chiếc.
- **Instance segmentation** (phân vùng thực thể) tìm từng đối tượng đếm được và cho mỗi đối tượng một mask riêng: xe 1, xe 2, người 1. Các pixel không thuộc đối tượng nào (đường, trời) không có nhãn.
- **Panoptic segmentation** kết hợp cả hai: mỗi pixel có một lớp, và pixel của những **thing** đếm được (ô tô, người) có thêm mã thực thể, còn những **stuff** không có hình dạng rõ ràng (đường, trời, cỏ) chỉ có lớp.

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

Semantic segmentation dễ thiết lập nhất và là thứ các phần tiếp theo sẽ xây dựng. Instance segmentation thường được xây trên một detector, nên được trình bày sau (xem [Instance segmentation với Mask R-CNN](#instance-segmentation-with-mask-r-cnn)).

## Phân loại từng pixel bằng mạng tích chập hoàn toàn {#per-pixel-classification-with-a-fully-convolutional-network}
Semantic segmentation là phân loại ảnh thực hiện tại từng pixel. Nếu một bộ phân loại ảnh cho ra $$K$$ điểm lớp, thì một mạng phân vùng cho ra một map $$K$$ kênh có cùng chiều cao và chiều rộng với ảnh, $$\hat Y \in \mathbb{R}^{H \times W \times K}$$, mỗi pixel một [[Softmax]]. Map nhãn dự đoán là argmax theo kênh tại từng pixel.

Một CNN phân loại không làm được việc này ngay. Nó kết thúc bằng các lớp dense, vốn cần kích thước đầu vào cố định và trộn mọi vị trí lại với nhau, nên đầu ra nói "ô tô" mà không nói ở đâu. **Fully convolutional network** (FCN, mạng tích chập hoàn toàn, 2015) chỉ ra cách lấy một map từ một bộ phân loại như vậy mà không đổi trọng số của nó.

1. **Xem lớp dense đầu tiên.** Đầu vào của nó là một feature map kích thước $$7 \times 7 \times C$$, và mỗi đơn vị của nó lấy tổng có trọng số của toàn bộ $$7 \cdot 7 \cdot C$$ con số.
2. **Coi nó như một bộ lọc.** Một bộ lọc tích chập $$7 \times 7$$ cũng lấy đúng tổng có trọng số đó trên cửa sổ $$7 \times 7$$ nằm dưới nó. Trên một map $$7 \times 7$$ chỉ có một cửa sổ, nên hai cách cho cùng kết quả.
3. **Dùng ảnh lớn hơn.** Giờ feature map lớn hơn $$7 \times 7$$. Lớp dense không còn vừa nữa, nhưng bộ lọc thì trượt trên map và cho một kết quả tại mỗi vị trí.
4. **Làm tương tự với các lớp dense phía sau.** Chúng chỉ nhìn các đầu ra tại một vị trí, nên trở thành tích chập $$1 \times 1$$.

Giờ mạng nhận ảnh kích thước bất kỳ và cho ra một *lưới* điểm lớp thay vì một vector: một bản phân vùng thô. Trọng số phân loại đã pretrain được giữ nguyên, nên [[Transfer Learning]] từ ImageNet lập tức hữu ích cho phân vùng.

Vướng mắc nằm ở độ phân giải. Một backbone điển hình giảm kích thước 32 lần, nên một ảnh đường phố $$512 \times 1024$$ cho một map điểm $$16 \times 32$$, mỗi ô phủ $$32 \times 32$$ pixel. Phóng nó lên kích thước đầy đủ cho ra những vệt mờ không có cạnh sắc và mất hết các vật mảnh. FCN cải thiện điều này bằng cách cộng thêm map điểm từ các lớp sớm hơn, mịn hơn (stride 16 và 8) trước khi phóng to. Ý tưởng đó, kết hợp "cái gì" thô với "ở đâu" mịn, được dùng trong hầu hết các kiến trúc phân vùng về sau.

## U-Net {#u-net}
Các lớp sâu biết *cái gì* có trong một vùng nhưng đã mất vị trí chính xác; các lớp đầu biết chính xác các cạnh nhưng không biết chúng thuộc về cái gì. Một mạng **encoder–decoder** dùng cả hai.

- **Encoder** là một CNN kiểu phân loại: tích chập và giảm kích thước, mỗi tầng giảm một nửa độ phân giải và tăng số kênh, kết thúc ở một map nhỏ nhưng giàu ngữ nghĩa.
- **Decoder** đối xứng với nó: các tầng phóng to, mỗi tầng gấp đôi độ phân giải cho tới kích thước đầu vào.
- **Skip connection** mang feature map của mỗi tầng encoder sang tầng decoder có cùng độ phân giải, để decoder khôi phục được những đường biên sắc nét mà bottleneck đã làm nhòe.

**U-Net** (2015) là dạng chuẩn; nó được thiết kế cho ảnh hiển vi y sinh, nơi tập huấn luyện rất nhỏ, và đã trở thành kiến trúc phân vùng mặc định trong mọi lĩnh vực. Skip của nó **nối** (concatenate) đặc trưng encoder với đặc trưng decoder đã phóng to theo trục kênh, sau đó là các phép tích chập học cách kết hợp chúng. Điều này khác với [[Residual Connections|kết nối tắt]] của ResNet, vốn *cộng* đầu vào của một lớp vào đầu ra của nó để dễ tối ưu; skip của U-Net tồn tại để mang chi tiết không gian trở lại.

<figure class="nb-fig">
<img src="/assets/img/notebook/image-segmentation-unet.png" alt="Sơ đồ mạng hình chữ U. Các thanh màu xanh dương là feature map, ghi số kênh (1, 64, 128, 256, 512, 1024) và kích thước không gian (từ 572 nhân 572 xuống 28 nhân 28). Bên trái đi xuống theo các mũi tên đỏ max pool, bên phải đi lên theo các mũi tên xanh lá up-convolution, và các mũi tên xám dài copy and crop nối mỗi tầng bên trái với tầng bên phải ở cùng độ cao. Chú giải: conv 3x3 ReLU, copy and crop, max pool 2x2, up-conv 2x2, conv 1x1." width="640" loading="lazy">
<figcaption>Hình 2. U-Net. Nhánh co (bên trái) áp hai phép tích chập 3×3 mỗi tầng và giảm một nửa độ phân giải bằng max pooling 2×2 trong khi gấp đôi số kênh; nhánh giãn (bên phải) phóng to bằng up-convolution 2×2 và nối với map encoder cùng độ phân giải (mũi tên xám). Các map bị cắt bớt vì bản gốc dùng tích chập không padding; ngày nay phần lớn các bản cài đặt có padding, nên đầu vào và đầu ra cùng kích thước. Một phép tích chập 1×1 cuối cùng cho ra điểm lớp tại mỗi pixel.
<span class="nb-credit">Nguồn: Ronneberger, Fischer and Brox (2015), <a href="https://arxiv.org/abs/1505.04597">U-Net: Convolutional Networks for Biomedical Image Segmentation</a>, MICCAI 2015, Fig. 1.</span></figcaption>
</figure>

Với tích chập có padding và bốn lần giảm kích thước 2×, một đầu vào $$256 \times 256$$ xuống tới bottleneck $$16 \times 16$$ rồi được phóng to trở lại qua $$32, 64, 128$$ tới $$256 \times 256$$. Kích thước đầu vào phải chia hết cho $$2^4 = 16$$, nếu không các map skip và các map đã phóng to sẽ không khớp nhau.

Các mô hình phân vùng hiện đại giữ nguyên hình dạng này với các thành phần mạnh hơn: một encoder ResNet hay [[Vision Transformer]] pretrain trên tập dữ liệu lớn, và một decoder nhẹ. Các mô hình kiểu DeepLab đi một con đường khác để giữ độ phân giải, được mô tả ngay sau đây.

## Phóng to và transposed convolution {#upsampling-and-the-transposed-convolution}
Decoder cần làm các map *lớn hơn*. Có hai lựa chọn phổ biến.

**Nội suy rồi tích chập.** Đổi kích thước bằng nội suy nearest-neighbour hoặc bilinear (không có tham số), rồi áp một phép tích chập thường để tinh chỉnh.

**Transposed convolution** (đôi khi bị gọi nhầm là "deconvolution"). Đây là phép phóng to có trọng số được học. Mỗi giá trị đầu vào nhân với toàn bộ kernel và "đóng dấu" kết quả lên đầu ra. Con dấu dịch đi $$s$$ vị trí đầu ra cho mỗi vị trí đầu vào, và chỗ nào các con dấu chồng lên nhau thì cộng lại.

**Tính tay.** Lấy đầu vào 1 chiều $$x = (1, 2)$$, kernel $$w = (1, 2, 1)$$ và stride $$s = 2$$ (Hình 3).

1. Đầu vào thứ nhất đóng dấu $$1 \cdot w = (1, 2, 1)$$ tại các vị trí 0 đến 2.
2. Đầu vào thứ hai đóng dấu $$2 \cdot w = (2, 4, 2)$$ xa hơn hai bước, tại các vị trí 2 đến 4.
3. Vị trí 2 nhận giá trị từ cả hai. Cộng lại được

$$
y = (1,\ 2,\ 1 + 2,\ 4,\ 2) = (1,\ 2,\ 3,\ 4,\ 2) .
$$

Hai đầu vào đã thành năm đầu ra. Đây chính là phép toán mà [[Backpropagation]] dùng để truyền gradient ngược qua một phép tích chập có stride, nhưng chạy theo chiều xuôi ([[Convolutional Neural Networks]] có chứng minh).

**Kích thước đầu ra.** Với $$n$$ đầu vào, con dấu cuối cùng bắt đầu sau con dấu đầu tiên $$(n - 1)\, s$$ vị trí và dài $$k$$, trong đó $$k$$ là kích thước kernel. Padding $$p$$ cắt bỏ $$p$$ vị trí ở mỗi đầu. Vậy độ dài đầu ra theo một trục là

$$
n_{\text{out}} = (n - 1)\, s - 2p + k .
$$

Trong ví dụ, $$(2 - 1) \cdot 2 - 0 + 3 = 5$$. Đây là nghịch đảo của công thức tích chập $$n = \lfloor (n_{\text{out}} + 2p - k)/s \rfloor + 1$$. Hai thiết lập chuẩn làm kích thước tăng gấp đôi:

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
<figcaption>Hình 3. Một transposed convolution với kernel (1, 2, 1) và stride 2, tính bằng tay. Mỗi giá trị đầu vào nhân với kernel và đặt nó xa hơn hai vị trí đầu ra so với lần trước; các con dấu chồng nhau thì cộng lại. Vì kích thước kernel (3) không phải bội của stride (2), vị trí 2 nhận hai lần đóng góp còn các vị trí bên cạnh chỉ một: sự chồng lấn không đều gây ra hiện tượng bàn cờ (checkerboard artifact).</figcaption>
</figure>

Khi $$k$$ không phải bội của $$s$$, như ở đây, một số vị trí đầu ra nhận nhiều con dấu hơn những vị trí khác. Trong không gian 2 chiều, sự chồng lấn không đều này tạo ra một họa tiết lưới đều đặn, gọi là **checkerboard artifact** (hiện tượng bàn cờ), thấy rõ trong nhiều ảnh sinh ra thời kỳ đầu. Chọn $$k$$ chia hết cho $$s$$ (như $$k = 4, s = 2$$, hoặc $$k = s = 2$$) sẽ loại bỏ sự chồng lấn không đều, dù kernel học được vẫn có thể tạo ra một họa tiết nhẹ hơn; nội suy rồi tích chập là lựa chọn an toàn hơn.

## Dilated convolution {#dilated-convolutions}
Một cách khác để giữ độ phân giải là giảm kích thước ít hơn. Bỏ các tầng giảm kích thước cuối của backbone giữ map ở stride 8 thay vì 32, nhưng khi đó mỗi bộ lọc 3×3 chỉ thấy một phần nhỏ hơn của ảnh. Một phép tích chập **dilated** (atrous, tích chập giãn) lấy lại ngữ cảnh bằng cách đặt các điểm của kernel cách nhau $$d$$ pixel. Một kernel kích thước $$k$$ với độ giãn $$d$$ phủ

$$
k_{\text{eff}} = k + (k - 1)(d - 1)
$$

pixel mà chỉ có $$k$$ trọng số: kernel 3×3 với $$d = 2$$ phủ 5×5, với $$d = 4$$ phủ 9×9. Xếp chồng các lớp 3×3 với độ giãn 1, 2, 4 và stride 1 làm receptive field tăng thành 3, 7, 15, theo cấp số nhân, mà không mất chút độ phân giải nào. Họ mô hình DeepLab được xây dựng trên ý tưởng này, thêm các nhánh song song với nhiều độ giãn khác nhau (atrous spatial pyramid pooling) để nhìn ngữ cảnh ở nhiều tỉ lệ. Cái giá là bộ nhớ: feature map độ phân giải cao ở các lớp sâu rất tốn kém.

## Instance segmentation với Mask R-CNN {#instance-segmentation-with-mask-r-cnn}
Semantic segmentation không tách được hai chiếc xe chạm nhau, vì pixel của cả hai đều nói "car". Instance segmentation thường bắt đầu từ một [[Object Detection|detector]], vốn đã tách các đối tượng thành từng khung, rồi phân vùng bên trong mỗi khung. **Mask R-CNN** (2017) làm đúng như vậy. Nó là Faster R-CNN có thêm head thứ ba: với mỗi vùng quan tâm, bên cạnh head lớp và head khung, một mạng tích chập hoàn toàn nhỏ dự đoán một mask $$28 \times 28$$, được co giãn theo khung rồi dán vào ảnh.

<figure class="nb-fig">
<img src="/assets/img/notebook/image-segmentation-mask-rcnn.png" alt="Sơ đồ pipeline. Một bức ảnh trẻ em chơi bóng đá, có khung quanh một cầu thủ, đi vào một khối feature map lớn; một vùng dạng lưới trong khối đó được RoIAlign trích ra thành một khối nhỏ hơn, rồi rẽ nhánh tới đầu ra lớp và khung, và qua hai lớp conv tới một mask; bên phải là chính bức ảnh đó, mỗi cầu thủ và quả bóng được phủ một mask màu khác nhau." width="640" loading="lazy">
<figcaption>Hình 4. Mask R-CNN. Mỗi vùng đề xuất được lấy mẫu từ feature map dùng chung bằng RoIAlign; một nhánh dự đoán lớp và tinh chỉnh khung, như trong Faster R-CNN, còn một nhánh tích chập nhỏ dự đoán mask của đối tượng. Kết quả: mỗi đối tượng được phát hiện có một mask, kể cả quả bóng.
<span class="nb-credit">Nguồn: He, Gkioxari, Dollár and Girshick (2017), <a href="https://arxiv.org/abs/1703.06870">Mask R-CNN</a>, ICCV 2017, Fig. 1.</span></figcaption>
</figure>

Hai chi tiết làm nên thành công của nó.

- **RoIAlign.** RoI pooling làm tròn tọa độ của vùng về lưới feature map, lệch tới nửa ô, tức 8 pixel ở stride 16: vô hại với nhãn lớp, nhưng tai hại với mask. RoIAlign giữ nguyên tọa độ chính xác và đọc đặc trưng bằng nội suy bilinear.
- **Tách mask khỏi lớp.** Head mask dự đoán một mask nhị phân cho mỗi lớp bằng sigmoid tại từng pixel, và loss (binary cross-entropy) chỉ dùng mask của lớp đúng của đối tượng. Các lớp không tranh giành pixel với nhau; head lớp quyết định đối tượng là gì, head mask chỉ quyết định nó nằm ở đâu.

Các mô hình panoptic kết hợp một nhánh semantic cho stuff với một nhánh instance cho thing, hoặc, trong các thiết kế mới hơn (Mask2Former, và DETR, vốn có một biến thể panoptic), dự đoán mỗi query học được một mask cho cả thing lẫn stuff, ghép với nhãn thật như trong [[Object Detection|DETR]].

## Hàm mất mát và mất cân bằng lớp {#losses-and-class-imbalance}
Loss chuẩn là [[Cross-Entropy and KL Divergence|cross-entropy]] tại từng pixel, lấy trung bình trên $$HW$$ pixel:

$$
\mathcal{L}_{\text{CE}} = -\frac{1}{HW} \sum_{i=1}^{HW} \log \hat p_{i, y_i} ,
$$

trong đó $$\hat p_{i, y_i}$$ là xác suất dự đoán cho lớp đúng của pixel $$i$$. Các pixel mang nhãn **ignore** (thường là 255, cho vùng không gán nhãn hoặc mơ hồ) bị loại khỏi tổng.

Mọi pixel được tính như nhau, nên các lớp lớn chiếm ưu thế. Trong một cảnh đường phố, đường, tòa nhà và trời phủ phần lớn pixel, còn cột điện, biển báo và xe đạp chỉ vài phần trăm; một mô hình có thể giảm loss rất nhiều bằng cách làm đúng phần đường và làm sai phần cột. Hai cách chữa phổ biến:

- **Trọng số lớp**: nhân loss của mỗi pixel với một trọng số $$w_{y_i}$$ lớn hơn cho các lớp hiếm, chẳng hạn tỉ lệ với nghịch đảo tần suất của lớp (thường được làm dịu đi, vì nghịch đảo tần suất thô có thể rất lớn).
- **Dice loss**, đo trực tiếp độ chồng lấn. Với xác suất dự đoán $$p_i$$ và nhãn nhị phân $$g_i$$ cho một lớp,

$$
\mathcal{L}_{\text{Dice}} = 1 - \frac{2 \sum_i p_i g_i}{\sum_i p_i + \sum_i g_i} .
$$

Nó là một tỉ số, nên một lớp phủ 100 pixel và một lớp phủ 100,000 pixel được tính ngang nhau khi lấy trung bình qua các lớp. Trong thực tế người ta cộng một hằng số nhỏ vào tử và mẫu để tránh chia cho không khi mask rỗng.

**Tính tay.** Bốn pixel, hai trong số đó thuộc lớp: $$g = (1, 1, 0, 0)$$, dự đoán $$p = (0.9, 0.8, 0.2, 0.1)$$. Khi đó $$\sum p_i g_i = 1.7$$, $$\sum p_i = 2.0$$, $$\sum g_i = 2$$, nên soft Dice là $$3.4 / 4 = 0.85$$ và loss là $$0.15$$.

Gradient của Dice nhiễu khi lớp chỉ phủ rất ít pixel, nên nhiều người dùng cross-entropy cộng Dice. Focal loss trong [[Object Detection]] là lựa chọn thứ ba.

## Pixel accuracy, IoU và Dice {#pixel-accuracy-iou-and-dice}
**Pixel accuracy**, tỉ lệ pixel được gán nhãn đúng, có cùng nhược điểm với accuracy trong mọi bài toán mất cân bằng ([[Evaluation Metrics]]): các lớp lớn quyết định nó. Thước đo chuẩn là **IoU** của từng lớp, cùng intersection over union như với khung nhưng trên tập pixel:

$$
\mathrm{IoU}_c = \frac{TP_c}{TP_c + FP_c + FN_c}, \qquad \mathrm{mIoU} = \frac{1}{K} \sum_{c=1}^{K} \mathrm{IoU}_c ,
$$

trong đó $$TP_c$$ đếm các pixel được gán đúng lớp $$c$$, $$FP_c$$ các pixel bị gán nhầm thành $$c$$ và $$FN_c$$ các pixel thuộc lớp $$c$$ nhưng bị gán thành lớp khác. **Mean IoU** (mIoU) lấy trung bình qua các lớp, nên một lớp nhỏ có trọng lượng ngang với lớp đường. **Hệ số Dice** (chính là F1 tính trên pixel) là $$2\,TP / (2\,TP + FP + FN)$$; nó liên hệ với IoU qua $$\mathrm{Dice} = 2\,\mathrm{IoU} / (1 + \mathrm{IoU})$$, nên trên một lớp hai thước đo luôn xếp hạng các mô hình giống nhau, với Dice là con số lớn hơn.

**Tính tay.** Một vùng cắt $$10 \times 10$$ có 100 pixel: 96 pixel nền và 4 pixel thuộc một cột điện mảnh.

1. Mô hình A gán mọi pixel là nền. Pixel accuracy $$96/100 = 96\%$$. IoU của cột $$= 0$$. IoU của nền $$= 96/100 = 0.96$$. mIoU $$= (0 + 0.96)/2 = 0.48$$.
2. Mô hình B gán 6 pixel là cột, đúng 3 pixel; nó bỏ sót 1 pixel của cột. Cột: $$TP = 3$$, $$FP = 3$$, $$FN = 1$$, IoU $$= 3/7 = 0.43$$, Dice $$= 6/10 = 0.60$$. Nền: $$TP = 93$$, $$FP = 1$$, $$FN = 3$$, IoU $$= 93/97 = 0.96$$. mIoU $$= (0.43 + 0.96)/2 = 0.69$$. Pixel accuracy $$= (3 + 93)/100 = 96\%$$.

Pixel accuracy không phân biệt được hai mô hình; mIoU cho thấy B tìm được phần lớn cái cột còn A không tìm được gì. Kiểm tra lại liên hệ Dice: $$2 \cdot 0.429 / 1.429 = 0.60$$.

**Khi so sánh các con số, hãy xem IoU được lấy trung bình thế nào.** Các benchmark như Cityscapes và PASCAL VOC cộng dồn $$TP$$, $$FP$$ và $$FN$$ của từng lớp trên *toàn bộ* tập test rồi tính IoU một lần. Lấy trung bình IoU của từng ảnh sẽ cho một con số khác, và IoU theo ảnh không xác định với một lớp vắng mặt cả trong ảnh lẫn trong dự đoán.

**Panoptic segmentation có chỉ số riêng**, vì nó phải đánh giá cả việc các vùng được khoanh tốt đến đâu lẫn việc từng đối tượng có được tìm thấy không. **Panoptic quality** (PQ) trước hết ghép các vùng dự đoán với các vùng thật có IoU trên 0.5. Ở đây $$TP$$, $$FP$$ và $$FN$$ đếm các vùng được ghép, vùng thừa và vùng bị bỏ sót, không phải pixel:

$$
\mathrm{PQ} = \frac{\sum_{\text{TP}} \mathrm{IoU}}{\lvert TP \rvert + \tfrac{1}{2} \lvert FP \rvert + \tfrac{1}{2} \lvert FN \rvert} .
$$

Giả sử một bức ảnh có 3 ô tô. Mô hình ghép được hai chiếc, với IoU 0.8 và 0.6, bỏ sót chiếc thứ ba, và dự đoán thêm một chiếc không có thật. Khi đó $$\mathrm{PQ} = 1.4 / (2 + 0.5 + 0.5) = 0.47$$. Khoanh vùng kém hơn làm tử số giảm; đối tượng bị bỏ sót hoặc bịa ra làm mẫu số tăng.

## Segment Anything {#segment-anything}
Mọi mô hình ở trên chỉ phân vùng một danh sách lớp cố định mà nó đã được huấn luyện. **Segment Anything** (SAM, 2023) thì phân vùng bất cứ thứ gì người dùng chỉ vào. Nó có ba phần: một image encoder [[Vision Transformer]] lớn, chạy một lần cho mỗi ảnh; một prompt encoder cho điểm, khung hoặc một mask thô; và một mask decoder nhẹ kết hợp hai thứ đó bằng [[Attention]] và cho ra mask trong chưa tới một giây, để người dùng có thể nhấp chuột tương tác. Một cú nhấp chuột là mơ hồ (cái bánh xe, chiếc xe, hay chiếc xe cùng rơ-moóc của nó?), nên SAM cho ra ba mask ứng viên kèm IoU dự đoán cho mỗi mask.

SAM được huấn luyện trên SA-1B, 11 triệu ảnh với 1.1 tỉ mask, phần lớn do chính mô hình tạo ra trong một vòng lặp gán nhãn và huấn luyện lại. Nó phân vùng được những loại đối tượng chưa từng thấy có nhãn, trong ảnh đời thường, ảnh chụp từ drone hay tranh vẽ, mà không cần fine-tune. Nó không phân biệt lớp: nó cho ra mask, không cho ra tên, nên thường được ghép với một thứ cung cấp prompt và nhãn, chẳng hạn một [[Object Detection#Open-vocabulary detection|detector open-vocabulary]] có các khung dùng làm prompt. SAM 2 (2024) mở rộng cùng ý tưởng sang video, theo dõi một đối tượng được chỉ định qua các khung hình.

SAM 3 (2025) bổ sung phần còn thiếu. Prompt của nó có thể là một khái niệm: một cụm danh từ ngắn như "yellow school bus", hoặc một khung ví dụ. Nó trả về mask cho mọi đối tượng khớp với khái niệm đó trong một ảnh hay một video ngắn, và giữ đúng danh tính của từng đối tượng qua các khung hình. Bên trong, một detector kiểu DETR nhận prompt làm điều kiện để tìm các đối tượng, còn một tracker có kiến trúc của SAM 2 theo dõi chúng, nên detector và bộ phân vùng giờ là một mô hình duy nhất. Cụm từ phải đơn giản; một mô tả cần suy luận vẫn phải đi qua một [[Vision-Language Models|vision-language model]] trước.

## Những lỗi thường gặp {#pitfalls}
- **Đổi kích thước map nhãn.** Hãy đổi kích thước mask bằng nội suy nearest-neighbour. Nội suy bilinear giữa mã lớp 3 và 7 sinh ra 5, một lớp không hề có ở đó.
- **Tăng cường dữ liệu theo cặp.** Mọi phép biến đổi hình học (lật, cắt, xoay, co giãn) phải được áp giống hệt nhau cho ảnh và mask; thay đổi màu chỉ áp cho ảnh.
- **Nhãn ignore và pixel void.** Đảm bảo loss và thước đo đều bỏ qua chúng; tính "void" như một lớp sẽ làm mIoU cao hoặc thấp sai lệch.
- **Output stride so với vật mảnh.** Ở stride 32, một cột điện rộng 10 pixel còn nhỏ hơn một ô. Hãy dùng skip, thiết kế stride 8 hoặc độ phân giải đầu vào cao hơn nếu cấu trúc mảnh quan trọng.
- **Ảnh lớn.** Ảnh vệ tinh và ảnh hàng không lớn hơn nhiều so với bộ nhớ GPU cho phép; hãy chia chúng thành các ô chồng lấn rồi ghép lại, giữ phần giữa của dự đoán mỗi ô, nơi mô hình thấy đủ ngữ cảnh.
- **Nhiễu ở đường biên.** Người gán nhãn bất đồng nhiều nhất ở mép đối tượng, nên vài điểm mIoU có thể chỉ là nhiễu nhãn; các thước đo tập trung vào đường biên sẽ hữu ích khi mép quan trọng.
- **Lệch mã nhãn.** Các tập dữ liệu đánh số lớp khác nhau, và một số checkpoint pretrain được huấn luyện trên một danh sách lớp khác; hãy ánh xạ mã lớp một cách tường minh khi fine-tune hoặc đánh giá.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một transposed convolution với kernel 3, stride 2 và padding 1 được áp lên một map $$32 \times 32$$. Đầu ra có kích thước bao nhiêu, và làm sao để được đúng $$64 \times 64$$?</summary>

$$n_{\text{out}} = (32 - 1) \cdot 2 - 2 + 3 = 63$$, tức $$63 \times 63$$. Các framework thêm `output_padding` bằng 1 để đạt 64; hoặc dùng kernel 4, stride 2, padding 1, cho $$(31) \cdot 2 - 2 + 4 = 64$$ và, vì kernel là bội của stride, tránh được chồng lấn không đều.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình cảnh đường phố có pixel accuracy 98% nhưng mIoU chỉ 0.45. Làm sao cả hai cùng đúng?</summary>

Pixel accuracy bị chi phối bởi các lớp lớn (đường, tòa nhà, trời), mà mô hình làm đúng. mIoU lấy trung bình IoU qua các lớp, nên các lớp nhỏ như cột điện, biển báo và xe đạp có trọng lượng ngang với lớp đường; nếu mô hình phân vùng chúng kém, IoU thấp của chúng kéo giá trị trung bình xuống. Ví dụ tính tay trong phần [Pixel accuracy, IoU và Dice](#pixel-accuracy-iou-and-dice) cho thấy đúng hiệu ứng này.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một lớp có IoU 0.5. Hệ số Dice của nó là bao nhiêu? Còn với IoU 0.8?</summary>

$$\mathrm{Dice} = 2\,\mathrm{IoU}/(1 + \mathrm{IoU})$$: $$1/1.5 = 0.67$$ với IoU 0.5, và $$1.6/1.8 = 0.89$$ với IoU 0.8. Dice luôn lớn hơn hoặc bằng IoU, và hai giá trị chỉ bằng nhau tại 0 và 1.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao skip của U-Net nối đặc trưng encoder thay vì cộng chúng, như kết nối tắt của ResNet?</summary>

Hai thứ có nhiệm vụ khác nhau. Một kết nối tắt cộng đầu vào của một lớp vào đầu ra của nó để mạng sâu dễ tối ưu; đầu vào và đầu ra mang cùng ý nghĩa. Một skip của U-Net mang chi tiết không gian mịn (cạnh, vị trí chính xác) từ encoder vào một decoder có đặc trưng mang thông tin ngữ nghĩa thô. Nối giữ cả hai tập kênh nằm cạnh nhau và để các phép tích chập tiếp theo học cách kết hợp chúng.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn đổi kích thước mask huấn luyện bằng nội suy bilinear để tiết kiệm bộ nhớ. Điều gì sẽ sai?</summary>

Mask chứa mã lớp, không phải cường độ sáng. Nội suy giữa các mã lân cận sinh ra giá trị ở giữa, nên dọc mọi đường biên giữa lớp 3 và lớp 7 sẽ có pixel thành 5 (hoặc một số không nguyên), một lớp không có ở đó. Mô hình học nhãn sai ở mọi mép. Hãy dùng nearest-neighbour cho mask.

</details>

## Tìm hiểu thêm {#learn-more}
- [Long, Shelhamer and Darrell, Fully Convolutional Networks for Semantic Segmentation](https://arxiv.org/abs/1411.4038): biến một bộ phân loại thành bộ dự đoán từng pixel, với skip từ các lớp mịn hơn.
- [Ronneberger, Fischer and Brox, U-Net](https://arxiv.org/abs/1505.04597): encoder–decoder với skip nối kênh.
- [He et al., Mask R-CNN](https://arxiv.org/abs/1703.06870): instance segmentation xây trên Faster R-CNN, với RoIAlign.
- [Odena, Dumoulin and Olah, Deconvolution and Checkerboard Artifacts](https://distill.pub/2016/deconv-checkerboard/): giải thích có minh họa về chồng lấn không đều trong transposed convolution.
- [Kirillov et al., Segment Anything](https://arxiv.org/abs/2304.02643): phân vùng theo prompt và tập dữ liệu SA-1B.
- [Carion et al., SAM 3: Segment Anything with Concepts](https://arxiv.org/abs/2511.16719): tìm, phân vùng và theo dõi mọi đối tượng khớp với một cụm từ hay một ví dụ.
