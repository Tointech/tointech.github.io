---
title: Convolutional Neural Networks
subtitle: "Mạng nơ-ron tích chập"
updated: 2027-01-02
order: 1
tags: [deep-learning, vision]
aliases: [CNN]
---
> **Vì sao quan trọng?** Một bức ảnh có hàng trăm nghìn giá trị điểm ảnh, và một lớp kết nối đầy đủ (fully connected) đặt lên nó sẽ cần hàng trăm triệu trọng số. Lớp tích chập (convolutional layer) thì trượt một bộ lọc nhỏ, chẳng hạn một lưới 3×3 trọng số, trên khắp ảnh và dùng cùng những trọng số đó ở mọi vị trí. Cách làm này cài sẵn hai hiểu biết về ảnh: các điểm ảnh gần nhau thì liên quan đến nhau, và con mèo vẫn là con mèo dù nó nằm ở đâu trong ảnh. Mạng nơ-ron tích chập (convolutional neural network, CNN) là động lực chính của bước đột phá deep learning trong thị giác máy tính năm 2012 và đến nay vẫn là xương sống của nhiều mô hình ảnh, video và [[Diffusion Models|diffusion]].

**Cần biết trước:** [[Neural Networks]] · [[Backpropagation]] · [[Dot Product]] · [[Initialization and Normalization]] · [[Residual Connections]]<br>**Đọc tiếp:** [[Autoencoders and VAEs]] · [[Diffusion Models]] · [[Vision Transformer]] · [[Object Detection]] · [[Image Segmentation]] · [[Graph Neural Networks]]
{: .nb-path}

## Lớp dense hiểu sai điều gì về ảnh {#what-a-dense-layer-gets-wrong-about-images}
Ảnh RGB lưu ba con số cho mỗi điểm ảnh: lượng màu đỏ, xanh lá và xanh dương. Vì vậy một ảnh RGB 224×224 có $$224 \cdot 224 \cdot 3 = 150{,}528$$ giá trị đầu vào. Trong một lớp **kết nối đầy đủ** (fully connected), còn gọi là lớp **dense**, mỗi đơn vị có một trọng số cho từng đầu vào. Chỉ với 1,000 đơn vị ẩn, lớp này đã cần $$150{,}528 \times 1{,}000 \approx 150$$ triệu trọng số. Con số đó gấp khoảng sáu lần toàn bộ tham số của ResNet-50, một CNN 50 lớp được dùng rộng rãi với khoảng 25.6 triệu tham số. Tệ hơn nữa, các trọng số đó bỏ qua những gì ta đã biết về ảnh:

- **Tính cục bộ.** Cạnh (edge) là chỗ độ sáng thay đổi đột ngột, chẳng hạn đường viền của một cái cốc. Cạnh, góc và kết cấu được xác định bởi một điểm ảnh và các điểm lân cận của nó. Một nơ-ron phát hiện cạnh ở góc trên bên trái không cần quan tâm đến một điểm ảnh ở góc dưới bên phải, thế nhưng lớp dense vẫn cho nó một trọng số ứng với từng điểm ảnh.
- **Tịnh tiến.** Một bộ phát hiện cạnh hữu ích ở vị trí này thì cũng hữu ích như thế ở mọi vị trí khác. Lớp dense phải học lại nó riêng cho từng vị trí, từ những ví dụ tình cờ có cạnh nằm đúng chỗ đó.

Lớp tích chập cài sẵn cả hai điều này: mỗi đầu ra chỉ nhìn vào một cửa sổ nhỏ (tính cục bộ), và cùng một bộ trọng số được dùng ở mọi vị trí (**chia sẻ trọng số**, weight sharing). Một bộ lọc 3×3 trên ảnh RGB chỉ có $$3 \cdot 3 \cdot 3 = 27$$ trọng số. Vì có ít thứ phải học hơn nhiều, lớp này cũng cần ít ví dụ huấn luyện hơn. Hình 1 so sánh hai loại mạng trên cùng một bộ dữ liệu.

<figure class="nb-fig">
<img src="/assets/img/notebook/convolutional-networks-conv-vs-dense.png" alt="Hai đồ thị đường biểu diễn phần trăm lỗi theo bước huấn luyện, từ 0 đến 100,000. Bên trái, CNN với 2,050 tham số: lỗi huấn luyện giảm chậm về gần 0, lỗi test chững lại ở khoảng 14 phần trăm. Bên phải, mạng kết nối đầy đủ với 59,065 tham số: lỗi huấn luyện về 0 trong khoảng 20,000 bước, nhưng lỗi test đứng yên ở khoảng 40 phần trăm." width="640" loading="lazy">
<figcaption>Hình 1. Lỗi huấn luyện và lỗi test trên MNIST-1D (tín hiệu 1 chiều, 10 lớp) của (a) một CNN với 2,050 tham số và (b) một mạng kết nối đầy đủ có cùng số lớp ẩn và số đơn vị ẩn, với 59,065 tham số. Cả hai đều khớp hoàn hảo tập huấn luyện, nhưng CNN kết thúc ở mức lỗi test khoảng 14%, còn mạng dense khoảng 40%: trên những ví dụ không dùng để huấn luyện, mạng dense sai nhiều gần gấp ba lần, dù nó học từ cùng bộ dữ liệu. Tính cục bộ và chia sẻ trọng số tạo ra khác biệt đó.
<span class="nb-credit">Nguồn: Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 10.8 (bản in đã sửa). CC BY-NC-ND 4.0.</span></figcaption>
</figure>

## Phép tích chập {#the-convolution-operation}
Lấy một ảnh xám $$x$$, mỗi điểm ảnh có một con số: $$x_{i,j}$$ là độ sáng ở hàng $$i$$ và cột $$j$$, đều đếm từ 0. Lấy thêm một mảng trọng số nhỏ $$K$$ gồm $$k$$ hàng và $$k$$ cột, gọi là **kernel** hay **bộ lọc** (filter), và một bias $$b$$, tức một con số học được và được cộng vào mọi đầu ra. Đầu ra tại vị trí $$(i, j)$$ là

$$
y_{i,j} = \sum_{u=0}^{k-1} \sum_{v=0}^{k-1} K_{u,v} \, x_{i+u,\, j+v} + b .
$$

Nói cách khác: đặt kernel lên cửa sổ $$k \times k$$ có góc trên bên trái ở $$(i, j)$$. Hai chỉ số $$u$$ và $$v$$ chạy qua các hàng và các cột của kernel. Nhân các phần tử chồng lên nhau, cộng lại rồi cộng thêm bias. Nếu viết kernel và cửa sổ mỗi thứ thành một dãy dài $$k^2$$ con số, tổng này là [[Dot Product|tích vô hướng]] của chúng. Nó lớn khi cửa sổ có giá trị lớn ở đúng những chỗ kernel có trọng số lớn. Vì vậy mỗi điểm ảnh đầu ra đo **mức độ cửa sổ đó khớp với mẫu của kernel**. Trượt cửa sổ qua mọi vị trí sẽ cho ra một ảnh đầu ra, gọi là **bản đồ đặc trưng** (feature map).

Nói cho chặt chẽ, đây là *tương quan chéo* (cross-correlation): phép tích chập trong toán học phải lật kernel trước, tức là đảo ngược thứ tự các hàng và các cột của nó (trong công thức, $$x_{i-u,\, j-v}$$ thay cho $$x_{i+u,\, j+v}$$). Vì kernel được học, việc lật hay không chẳng ảnh hưởng gì (mạng sẽ chỉ học ra kernel đã lật), và mọi thư viện deep learning đều tính phiên bản không lật nhưng vẫn gọi nó là tích chập.

### Tính tay một bộ phát hiện cạnh {#an-edge-detector-by-hand}
**Trường hợp 1 chiều.** Tín hiệu $$x = (0, 0, 0, 1, 1, 1)$$ chuyển từ tối sang sáng. Trượt kernel $$K = (-1, 0, 1)$$ trên nó, với bias bằng 0. Đầu ra thứ $$i$$ là $$-1 \cdot x_i + 0 \cdot x_{i+1} + 1 \cdot x_{i+2}$$, tức là $$x_{i+2} - x_i$$. Kernel đặt vừa ở bốn vị trí:

- $$i = 0$$, cửa sổ $$(0, 0, 0)$$: $$-0 + 0 + 0 = 0$$
- $$i = 1$$, cửa sổ $$(0, 0, 1)$$: $$-0 + 0 + 1 = 1$$
- $$i = 2$$, cửa sổ $$(0, 1, 1)$$: $$-0 + 0 + 1 = 1$$
- $$i = 3$$, cửa sổ $$(1, 1, 1)$$: $$-1 + 0 + 1 = 0$$

Đầu ra $$(0, 1, 1, 0)$$ khác 0 đúng ở những chỗ cửa sổ chứa bước nhảy từ 0 lên 1. Kernel này đo xem tín hiệu thay đổi bao nhiêu sau hai bước, tương tự như đạo hàm đối với một đường cong trơn.

**Trường hợp 2 chiều.** Một ảnh 5×5 mà hàng nào cũng là $$(0, 0, 1, 1, 1)$$ có một cạnh dọc nằm giữa cột 1 và cột 2 (đếm từ 0). Dùng kernel 3×3 có mọi hàng bằng $$(-1, 0, 1)$$. Tại mỗi vị trí, đầu ra là tổng qua ba hàng của (cột phải trừ cột trái) trong cửa sổ. Cửa sổ bắt đầu ở cột 0 có cột 2 (giá trị 1) ở bên phải và cột 0 (giá trị 0) ở bên trái, nên cho $$3 \cdot (1 - 0) = 3$$. Bắt đầu ở cột 1, nó so cột 3 với cột 1: $$3 \cdot (1 - 0) = 3$$. Bắt đầu ở cột 2, nó so cột 4 với cột 2: $$3 \cdot (1 - 1) = 0$$. Đầu ra là một bản đồ 3×3 có mọi hàng là $$(3, 3, 0)$$: lớn ở chỗ cửa sổ vắt ngang qua cạnh, bằng 0 ở vùng phẳng. Ở một cạnh ngang, độ sáng thay đổi từ hàng này sang hàng khác, nhưng trong mỗi hàng, cột trái và cột phải bằng nhau, nên đầu ra bằng 0 ở mọi nơi. Vì vậy bộ lọc này là một **bộ phát hiện cạnh dọc**. Trong CNN, không ai chọn tay những kernel như thế. Quá trình huấn luyện tìm ra chúng, và Hình 2 bên dưới cho thấy các bộ phát hiện cạnh và màu mà một mạng đã học được.

<figure class="nb-fig">
<div class="nb-widget" data-widget="convolution" data-config='{"kernel":"edge-x","stride":1,"padding":0}'></div>
<figcaption>Thử xem: một kernel 3×3 trượt trên một ảnh 8×8; mỗi điểm ảnh đầu ra là tích vô hướng của kernel với một cửa sổ. Thiết lập sẵn cạnh-x là kernel Sobel, tức bộ phát hiện cạnh dọc trong ví dụ tính tay, với hàng giữa được nhân trọng số 2. Bấm Chạy hoặc di chuột lên đầu ra, đổi thiết lập sẵn, bấm vào các ô của kernel để sửa, và thay đổi stride (mỗi lần cửa sổ dịch bao nhiêu điểm ảnh) và padding (viền các số 0) để thấy kích thước đầu ra thay đổi ra sao. Ảnh 8×8 với kernel 3×3, không padding, stride 1 cho ra 6×6; công thức nằm ở một mục bên dưới.</figcaption>
</figure>

### Kênh vào, kênh ra {#channels-in-channels-out}
Đầu vào thực tế có nhiều con số ở mỗi vị trí. Mỗi con số thuộc về một **kênh** (channel). Ảnh RGB có 3 kênh, còn bên trong mạng thường có 64 hoặc 256 kênh, mỗi feature map là một kênh. Gọi $$C_{\text{in}}$$ là số kênh đầu vào. Khi đó một kernel có $$k \times k$$ trọng số riêng cho từng kênh đầu vào, nên kích thước của nó là $$k \times k \times C_{\text{in}}$$, và nó cũng lấy tổng qua các kênh:

$$
y_{o,i,j} = \sum_{c=1}^{C_{\text{in}}} \sum_{u,v} K_{o,c,u,v} \, x_{c,\, i+u,\, j+v} + b_o .
$$

Ở đây $$c$$ đánh số các kênh đầu vào, $$o$$ đánh số các kênh đầu ra, và $$b_o$$ là bias của kênh đầu ra $$o$$. Một lớp có $$C_{\text{out}}$$ kernel như vậy, mỗi kernel ứng với một kênh đầu ra, nên các trọng số của nó tạo thành một mảng (tensor) có kích thước $$C_{\text{out}} \times C_{\text{in}} \times k \times k$$. Mỗi kênh đầu ra là một bộ phát hiện được áp dụng ở mọi nơi; đầu ra là một chồng gồm $$C_{\text{out}}$$ feature map.

## Chia sẻ trọng số {#weight-sharing}
**Số tham số.** Một phép tích chập 3×3 từ $$C_{\text{in}}$$ sang $$C_{\text{out}}$$ kênh có

$$
9 \, C_{\text{in}} C_{\text{out}} + C_{\text{out}}
$$

tham số: $$3 \cdot 3 = 9$$ trọng số cho mỗi cặp gồm một kênh vào và một kênh ra, cộng với một bias cho mỗi kênh đầu ra. Con số này **không phụ thuộc vào kích thước ảnh**. Với 64 kênh vào và 128 kênh ra, nó là $$9 \cdot 64 \cdot 128 + 128 = 73{,}856$$. Cùng một lớp đó dùng được cho ảnh 32×32 lẫn ảnh 1024×1024.

**Tính đẳng biến với phép tịnh tiến** (translation equivariance). Khi vật thể trong ảnh di chuyển thì đầu ra thay đổi ra sao? Lấy bộ phát hiện cạnh 1 chiều ở trên, với đầu ra là $$x_{i+2} - x_i$$. Tín hiệu $$(0, 0, 0, 1, 1, 1)$$ cho đầu ra $$(0, 1, 1, 0)$$. Dịch tín hiệu sang phải một bước, $$(0, 0, 0, 0, 1, 1)$$, thì đầu ra thành $$(0 - 0,\ 0 - 0,\ 1 - 0,\ 1 - 0) = (0, 0, 1, 1)$$. Hai số 1 vẫn ở đó, chỉ lệch sang phải một bước.

Điều này đúng với mọi kernel. Dịch ảnh xuống $$a$$ điểm ảnh và sang phải $$b$$ điểm ảnh, rồi gọi ảnh đã dịch là $$x'$$. Điểm ảnh của nó tại $$(i, j)$$ chính là điểm trước đây nằm tại $$(i - a, j - b)$$, nên $$x'_{i,j} = x_{i-a,\, j-b}$$. Thay vào công thức tích chập, bỏ bias vì nó như nhau ở mọi nơi ($$b$$ ở đây là độ dịch, không phải bias), và gọi đầu ra mới là $$y'$$:

$$
y'_{i,j} = \sum_{u,v} K_{u,v} \, x'_{i+u,\, j+v} = \sum_{u,v} K_{u,v} \, x_{i-a+u,\, j-b+v} = y_{i-a,\, j-b} .
$$

Đầu ra dịch đi đúng một lượng như vậy: một con mèo dịch sang phải 10 điểm ảnh sẽ cho ra những feature map y hệt, cũng dịch sang phải 10 điểm ảnh. Đây là **tính đẳng biến** (equivariance: đầu ra biến đổi giống như đầu vào), chứ không phải tính bất biến (invariance: đầu ra giữ nguyên). Tính bất biến, thứ mà một bộ phân loại cần ("mèo" dù nằm ở đâu), chỉ có được về sau, nhờ những bước tóm tắt cả một vùng thành một con số (pooling và phép lấy trung bình toàn cục, giải thích bên dưới). Tính đẳng biến có hai giới hạn. Ở viền ảnh, một số điểm ảnh ra khỏi ảnh và những điểm mới đi vào, nên đầu ra ở đó thay đổi. Và nếu cửa sổ dịch mỗi lần $$s$$ điểm ảnh (stride bằng $$s$$, xem mục tiếp theo), chỉ những phép dịch là bội số của $$s$$ điểm ảnh mới được giữ nguyên vẹn. Với $$s = 2$$, dịch ảnh đi một điểm sẽ đặt những điểm ảnh khác vào dưới các cửa sổ, và đầu ra có thể thay đổi theo cách khác chứ không chỉ dịch đi.

<figure class="nb-fig">
<img src="/assets/img/notebook/convolutional-networks-alexnet-filters.jpg" alt="Lưới gồm 96 mảnh ảnh vuông nhỏ xếp thành sáu hàng. Ba hàng trên chủ yếu màu xám, với các sọc và cạnh trắng đen theo nhiều góc và khoảng cách khác nhau; ba hàng dưới là các đốm màu, các mẫu tương phản màu và vài ô bàn cờ." width="600" loading="lazy">
<figcaption>Hình 2. 96 kernel ở lớp đầu tiên của AlexNet, CNN đứng sau bước đột phá năm 2012, sau khi huấn luyện trên ImageNet, một bộ ảnh lớn được gán nhãn theo 1,000 lớp. Mỗi kernel có 11×11×3 trọng số. Số 3 ứng với đỏ, xanh lá và xanh dương, nên có thể hiển thị kernel như một ảnh màu nhỏ. Mỗi kernel được trượt trên toàn bộ ảnh, nên nó là một bộ phát hiện dùng ở mọi vị trí: phần lớn trở thành bộ phát hiện cạnh và sọc theo các góc khác nhau, với các sọc dày hoặc thưa hơn, số còn lại phát hiện các đốm màu và độ tương phản màu. (Nửa trên và nửa dưới được huấn luyện trên hai GPU khác nhau, và rốt cuộc mỗi nửa chuyên về một kiểu riêng.)
<span class="nb-credit">Nguồn: Krizhevsky, Sutskever and Hinton (2012), <a href="https://proceedings.neurips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html">ImageNet Classification with Deep Convolutional Neural Networks</a>, Fig. 3, qua <a href="https://cs231n.github.io/convolutional-networks/">CS231n</a>.</span></figcaption>
</figure>

**Phép tính thì không được chia sẻ.** Chia sẻ trọng số giúp tiết kiệm tham số chứ không tiết kiệm phép tính: kernel vẫn phải áp dụng ở mọi vị trí. Một lớp tốn khoảng

$$
2 \, k^2 \, C_{\text{in}} \, C_{\text{out}} \, H_{\text{out}} W_{\text{out}}
$$

FLOP (phép toán dấu phẩy động, tức từng phép cộng hoặc nhân), trong đó $$H_{\text{out}}$$ và $$W_{\text{out}}$$ là chiều cao và chiều rộng của đầu ra. Số 2 tính một phép nhân và một phép cộng cho mỗi trọng số tại mỗi vị trí đầu ra. Một phép tích chập 3×3 với 64 kênh vào và 64 kênh ra trên bản đồ 56×56 chỉ có $$9 \cdot 64 \cdot 64 = 36{,}864$$ trọng số. Mỗi trọng số được dùng ở cả $$56 \cdot 56 = 3{,}136$$ vị trí, nên lớp này tốn $$2 \cdot 9 \cdot 64 \cdot 64 \cdot 56 \cdot 56 \approx 231$$ triệu FLOP. Ngược lại, trong một lớp kết nối đầy đủ, mỗi trọng số chỉ được dùng một lần cho mỗi đầu vào. Tính toán nhiều với ít trọng số cũng hợp với GPU. GPU tính nhanh hơn tốc độ nó lấy số từ bộ nhớ, mà ở đây mỗi trọng số lấy ra được dùng hàng nghìn lần, nên GPU có thể chạy gần tốc độ tối đa ([[Arithmetic Intensity and the Roofline Model]]).

## Stride, padding và kích thước đầu ra {#stride-padding-and-output-size}
Có hai thiết lập quyết định kích thước đầu ra.

- **Padding** $$p$$ thêm $$p$$ hàng và cột số 0 quanh viền, để cửa sổ có thể đặt tâm ở các điểm ảnh sát biên.
- **Stride** $$s$$ dịch cửa sổ mỗi lần $$s$$ điểm ảnh thay vì 1. Nhờ vậy đầu ra nhỏ đi, gọi là **downsampling** (giảm kích thước): với $$s = 2$$, chiều cao và chiều rộng còn khoảng một nửa.

Để đếm số vị trí đầu ra dọc theo một trục dài $$n$$: chiều dài sau khi padding là $$n + 2p$$. Một cửa sổ kích thước $$k$$ có điểm bắt đầu ở các vị trí $$0, s, 2s, \dots$$, và nằm gọn trong trục miễn là điểm bắt đầu không vượt quá $$n + 2p - k$$. Số điểm bắt đầu như vậy là

$$
n_{\text{out}} = \left\lfloor \frac{n + 2p - k}{s} \right\rfloor + 1 .
$$

Cặp ngoặc $$\lfloor \cdot \rfloor$$ nghĩa là "làm tròn xuống thành số nguyên". Phân số cho biết có bao nhiêu lần dịch dài $$s$$ vừa chỗ, còn $$+1$$ là chính vị trí xuất phát.

Ví dụ:

- $$n = 8$$, $$k = 3$$, $$p = 0$$, $$s = 1$$: $$(8 - 3)/1 + 1 = 6$$ (mặc định của widget).
- **Padding "same"**, $$p = (k - 1)/2$$ với $$s = 1$$, giữ nguyên kích thước: $$n_{\text{out}} = (n + k - 1 - k) + 1 = n$$. Với kernel 3×3 thì $$p = 1$$.
- Lớp đầu tiên của ResNet, $$n = 224$$, $$k = 7$$, $$p = 3$$, $$s = 2$$: $$\lfloor (224 + 6 - 7)/2 \rfloor + 1 = \lfloor 111.5 \rfloor + 1 = 112$$.

## Pooling và vùng tiếp nhận {#pooling-and-the-receptive-field}
**Pooling** tóm tắt mỗi cửa sổ nhỏ bằng một hàm cố định, thường gặp nhất là hàm lấy giá trị lớn nhất (max). Max pool 2×2 với stride 2 giảm chiều cao và chiều rộng đi một nửa, giữ lại phản hồi mạnh nhất trong mỗi cửa sổ. Nó không có tham số nào, và những dịch chuyển nhỏ bên trong một cửa sổ không làm thay đổi đầu ra của cửa sổ đó: nếu một cạnh được phát hiện lệch sang trái một điểm ảnh nhưng vẫn trong cùng cửa sổ, giá trị lớn nhất vẫn như cũ. Nhiều CNN hiện đại giảm kích thước bằng tích chập có stride thay vì pooling, nên trọng số của bước này được học. Chúng kết thúc bằng **global average pooling**, thay toàn bộ bản đồ của mỗi kênh bằng giá trị trung bình của nó, tức một con số cho mỗi kênh. Sau đó bộ phân loại, một lớp dense cuối cùng cho một điểm số với mỗi lớp (class), làm việc trên các giá trị trung bình này.

**Vùng tiếp nhận** (receptive field) của một đơn vị, tức một con số trong feature map, là vùng đầu vào có thể ảnh hưởng đến nó. Một lớp 3×3 nhìn thấy 3×3 điểm ảnh. Một đơn vị của lớp 3×3 thứ hai đặt lên trên nhìn thấy 3×3 đơn vị của lớp thứ nhất. Đơn vị ở giữa phủ 3 điểm ảnh theo chiều ngang, còn các đơn vị bên cạnh vươn thêm một điểm ảnh về mỗi phía, nên vùng tiếp nhận là 5×5. Mỗi lớp 3×3 tiếp theo lại thêm 2 điểm ảnh vào bề rộng.

**Giảm kích thước làm nó lớn nhanh hơn.** Sau một lớp pool có stride 2, hai đơn vị liền kề cách nhau 2 điểm ảnh đầu vào. Lớp 3×3 tiếp theo vẫn chỉ vươn một đơn vị về mỗi phía, nhưng giờ khoảng đó là 2 điểm ảnh, nên nó thêm 4 điểm ảnh thay vì 2. Sau lớp pool thứ hai, các đơn vị cách nhau 4 điểm ảnh, và một lớp 3×3 thêm 8. Đây là phép đếm cho một chồng bảy lớp, bắt đầu từ một điểm ảnh duy nhất. Một kernel rộng $$k$$ trải qua $$k - 1$$ khoảng, nên mỗi lớp thêm $$k - 1$$ lần khoảng cách ở cột thứ hai:

| Lớp | Khoảng cách giữa các đầu vào của nó, tính bằng điểm ảnh | Bề rộng nó thêm | Vùng tiếp nhận |
|---|---|---|---|
| conv 3×3 | 1 | 2 | 3 |
| conv 3×3 | 1 | 2 | 5 |
| pool 2×2 | 1 | 1 | 6 |
| conv 3×3 | 2 | 4 | 10 |
| conv 3×3 | 2 | 4 | 14 |
| pool 2×2 | 2 | 2 | 16 |
| conv 3×3 | 4 | 8 | 24 |

Khoảng cách đó là tích các stride của mọi lớp trước đó, chẳng hạn $$2 \cdot 2 = 4$$ sau hai lớp pool. Để viết thành công thức, ta đánh số các lớp $$\ell = 1, 2, \dots$$ và gọi $$k_\ell$$ là kích thước kernel của lớp $$\ell$$. Gọi $$r_\ell$$ là vùng tiếp nhận của nó và $$j_\ell$$ là tích các stride của các lớp $$1, \dots, \ell$$. Khi đó

$$
r_\ell = r_{\ell-1} + (k_\ell - 1) \, j_{\ell-1}, \qquad r_0 = 1, \quad j_0 = 1 .
$$

Với hàng cuối của bảng, công thức cho $$16 + (3 - 1) \cdot 4 = 24$$.

Nhờ vậy các lớp sâu nhìn thấy những vùng lớn và có thể phản ứng với cả một vật thể, còn các lớp đầu chỉ thấy cạnh. Thứ bậc cạnh → kết cấu → bộ phận → vật thể này hiện rõ khi ta trực quan hóa những gì làm các nơ-ron trong một CNN đã huấn luyện phản ứng mạnh.

<figure class="nb-fig">
<img src="/assets/img/notebook/convolutional-networks-receptive-field.png" alt="Bốn sơ đồ của một mạng 1 chiều vẽ bằng các cột hình tròn: một cột đầu vào gồm 11 đơn vị và các lớp ẩn, mỗi lớp có vài kênh. Các hình nêm màu xám cho thấy những đầu vào nào ảnh hưởng đến các đơn vị được tô sáng. (a) Lớp ẩn thứ nhất: 3 đầu vào. (b) Lớp ẩn thứ hai: 5 đầu vào. (c) Lớp ẩn thứ ba, với stride 2: 7 đầu vào. (d) Lớp ẩn thứ tư: toàn bộ đầu vào." width="520" loading="lazy">
<figcaption>Hình 3. Vùng tiếp nhận lớn dần trong một mạng 1 chiều với kernel kích thước 3 (mỗi cột hình tròn là một kênh; màu xám cho thấy những gì ảnh hưởng đến các đơn vị được tô sáng). (a) Các đơn vị của lớp ẩn thứ nhất thấy 3 đầu vào, và (b) của lớp thứ hai thấy 5. (c) Lớp thứ ba với stride 2 nới rộng lên 7. (d) Các đầu vào của lớp thứ tư giờ cách nhau 2, nên mỗi bước trong hai bước của nó thêm 2, tổng cộng 4, và một đơn vị phủ toàn bộ 11 phần tử đầu vào, đúng như công thức ở trên dự đoán.
<span class="nb-credit">Nguồn: Prince (2023), <a href="https://udlbook.github.io/udlbook/">Understanding Deep Learning</a>, Fig. 10.6. CC BY-NC-ND 4.0.</span></figcaption>
</figure>

**Điều mà công thức chưa nói.** Công thức cho biết vùng *có thể* ảnh hưởng đến một đơn vị, chứ không cho biết mỗi điểm ảnh tác động nhiều hay ít. Một điểm ảnh gần tâm đi tới đơn vị đó qua các lớp theo nhiều đường hơn hẳn một điểm ở rìa. Hãy đếm số đường trong trường hợp 1 chiều, với các lớp có kernel rộng 3. Một lớp nối một đơn vị với 3 đầu vào của nó theo 1, 1 và 1 đường. Với hai lớp, 5 đầu vào được nối theo 1, 2, 3, 2 và 1 đường, vì mỗi số là tổng của tối đa ba số cạnh nhau ở bước trước. Với ba lớp, 7 đầu vào được nối theo 1, 3, 6, 7, 6, 3 và 1 đường. Mức ảnh hưởng giảm dần từ tâm ra rìa, gần giống hình chuông Gauss, nên **vùng tiếp nhận hiệu dụng** (effective receptive field) chỉ là một phần của vùng tiếp nhận lý thuyết (Luo và cộng sự, 2016), và một đơn vị cần thấy cả một vật thể phải có vùng tiếp nhận lý thuyết lớn hơn hẳn vật thể đó. Ngoài việc giảm kích thước, có thể nới rộng vùng tiếp nhận bằng tích chập **dilated** (tích chập giãn), trong đó các trọng số của kernel được đặt cách nhau $$d$$ điểm ảnh ([[Image Segmentation]]). Với $$d = 2$$, một kernel có 3 trọng số mỗi hàng phủ 5 điểm ảnh.

**Vì sao xếp chồng các lớp 3×3.** Hai lớp 3×3 có vùng tiếp nhận 5×5, giống một lớp 5×5, nhưng chỉ cần $$2 \cdot 9 = 18$$ thay vì $$5 \cdot 5 = 25$$ trọng số cho mỗi cặp gồm một kênh vào và một kênh ra. Chúng còn có thêm một hàm kích hoạt nằm giữa hai lớp. Ba lớp 3×3 nhìn xa bằng một lớp 7×7, với $$3 \cdot 9 = 27$$ thay vì 49 trọng số. Nhận xét này đến từ VGG, một CNN năm 2014. Đó là lý do các CNN ra đời sau đó, như ResNet và U-Net (đều có trong bảng bên dưới), kết hợp các điểm ảnh lân cận gần như chỉ bằng kernel 3×3. Kernel lớn quay trở lại cùng với tích chập depthwise, giải thích bên dưới. Ở đó mỗi kênh chỉ có một kernel $$k \times k$$ của riêng nó, nên $$k$$ lớn vẫn không quá tốn kém. ConvNeXt, một CNN năm 2022, dùng 7×7.

## Backpropagation qua phép tích chập {#backpropagation-through-a-convolution}
Phép tích chập chỉ gồm nhân và cộng, nên có thể áp dụng trực tiếp các quy tắc của [[Backpropagation]]. Đây là trường hợp nhỏ nhất mà vẫn thấy rõ: một đầu vào 1 chiều $$(x_0, x_1, x_2)$$ và một kernel $$(K_0, K_1)$$ cho hai đầu ra,

$$
y_0 = K_0 x_0 + K_1 x_1 , \qquad y_1 = K_0 x_1 + K_1 x_2 .
$$

Cho $$x = (1, 2, 3)$$, và gọi $$L$$ là hàm mất mát. Giả sử các lớp phía trên đã truyền ngược về hai gradient $$\partial L / \partial y_0 = 1$$ và $$\partial L / \partial y_1 = 0.5$$.

- Trọng số $$K_0$$ được dùng ở cả hai đầu ra, nên hai phần đóng góp của nó cộng lại: $$1 \cdot x_0 + 0.5 \cdot x_1 = 1 + 1 = 2$$. Tương tự, $$K_1$$ nhận $$1 \cdot x_1 + 0.5 \cdot x_2 = 2 + 1.5 = 3.5$$.
- Đầu vào $$x_1$$ cũng được dùng ở cả hai đầu ra, một lần với $$K_1$$ và một lần với $$K_0$$. Gradient của nó là $$1 \cdot K_1 + 0.5 \cdot K_0$$. Ở đây các trọng số kernel xuất hiện theo thứ tự đảo ngược.

Hai quy luật này cũng đúng trong 2 chiều, khi phép tích chập cũng là phép nhân với một ma trận. Với ví dụ nhỏ ở trên, không có bias, ma trận đó là

$$
\begin{pmatrix} y_0 \\ y_1 \end{pmatrix} = \begin{pmatrix} K_0 & K_1 & 0 \\ 0 & K_0 & K_1 \end{pmatrix} \begin{pmatrix} x_0 \\ x_1 \\ x_2 \end{pmatrix} .
$$

Cùng những trọng số ấy lặp lại dọc theo các đường chéo, các phần tử còn lại bằng 0. Với một bức ảnh, ma trận lớn hơn nhiều, và gần như mọi phần tử của nó bằng 0.

- **Gradient theo kernel.** Trọng số $$K_{u,v}$$ được dùng ở mọi vị trí đầu ra, nên gradient của nó là tổng theo các vị trí: $$\partial L / \partial K_{u,v} = \sum_{i,j} (\partial L / \partial y_{i,j}) \, x_{i+u,\, j+v}$$. Bản thân đó cũng là một phép tương quan, giữa đầu vào và gradient đầu ra. Chia sẻ trọng số có nghĩa là mọi vị trí đều góp phần huấn luyện cùng một bộ phát hiện.
- **Gradient theo đầu vào.** Mỗi điểm ảnh đầu vào đi vào mọi đầu ra có cửa sổ phủ lên nó, nên gradient của nó là phép tương quan giữa gradient đầu ra và kernel *đã lật*: phép nhân với ma trận chuyển vị của ma trận ở trên. Cũng phép toán này có thể dùng làm một lớp theo chiều xuôi, khi đó gọi là **tích chập chuyển vị** (transposed convolution). Mỗi giá trị đầu vào đặt vào đầu ra một bản sao của kernel, đã nhân với giá trị đó. Các bản sao nằm cách nhau $$s$$ điểm ảnh và được cộng lại ở chỗ chồng lên nhau. Với $$s = 2$$, đầu ra cao và rộng gấp khoảng hai lần đầu vào, gọi là **upsampling** (tăng kích thước). Những mạng phải tạo ra một bức ảnh dùng nó để đi từ một bản đồ nhỏ trở về kích thước đầy đủ ([[Autoencoders and VAEs]], U-Net).

## Lược sử qua năm kiến trúc {#a-short-history-in-five-architectures}
Phần lớn các ý tưởng ở trên đã có từ cuối thập niên 1990; thứ thay đổi về sau là lượng dữ liệu, tốc độ của GPU và một vài mẹo huấn luyện. Ba mẹo trong số đó xuất hiện trong bảng. Dropout tắt ngẫu nhiên một số đơn vị trong lúc huấn luyện ([[Regularization]]). Tăng cường dữ liệu (data augmentation) là huấn luyện trên các bản đã biến đổi của ảnh, chẳng hạn ảnh lật gương. BatchNorm đưa các giá trị bên trong mạng về một khoảng chuẩn ([[Initialization and Normalization]]). Các cột mốc, với "conv" là lớp tích chập và "pool" là lớp pooling:

| mô hình | năm | đóng góp mới |
|---|---|---|
| LeNet-5 | 1998 | conv, pool, conv, pool, các lớp dense; đọc chữ số viết tay trên séc; khoảng 60k tham số |
| AlexNet | 2012 | cùng ý tưởng đó ở quy mô lớn trên hai GPU, với [[ReLU]], dropout và tăng cường dữ liệu; khoảng 60M tham số |
| VGG | 2014 | chỉ dùng tích chập 3×3, 16 đến 19 lớp; VGG-16 có khoảng 138M tham số, phần lớn nằm ở các lớp dense |
| ResNet | 2015 | [[Residual Connections]] và BatchNorm; 18 đến 152 lớp (ResNet-50: khoảng 25.6M tham số) |
| U-Net | 2015 | một phần thu nhỏ các bản đồ và một phần phóng to chúng trở lại, với các kết nối giữa những bản đồ cùng kích thước; gán một lớp (class) cho từng điểm ảnh (segmentation) |

AlexNet thắng cuộc thi ImageNet năm 2012 với lỗi top-5 là 15.3%, so với 26.2% của đội về nhì. Lỗi top-5 tính một ảnh là sai khi lớp đúng không nằm trong năm dự đoán cao nhất của mô hình. Kết quả này thường được xem là điểm khởi đầu của kỷ nguyên deep learning trong thị giác máy tính. ResNet-50 có số lớp nhiều hơn gấp ba lần VGG-16 nhưng chưa đến một phần năm số tham số, chủ yếu vì nó dùng global average pooling thay cho những lớp dense khổng lồ.

U-Net (Hình 4) có hai nửa. Nửa thứ nhất, **encoder**, giảm kích thước để mỗi đơn vị nhìn thấy một phần lớn hơn của ảnh. Nửa thứ hai, **decoder**, tăng kích thước trở lại thành bản đồ đầy đủ. Giảm kích thước làm mất chi tiết nhỏ, nên các skip connection chép feature map của encoder sang decoder. Chính hình dạng này đã trở thành mạng tiêu chuẩn trong [[Diffusion Models]], loại mô hình sinh ảnh bằng cách khử nhiễu từng bước.

<figure class="nb-fig">
<img src="/assets/img/notebook/convolutional-networks-unet.png" alt="Sơ đồ mạng hình chữ U. Các thanh màu xanh dương là feature map, ghi số kênh (1, 64, 128, 256, 512, 1024) và kích thước không gian (từ 572 x 572 xuống 28 x 28). Nhánh trái đi xuống bằng các mũi tên max-pool màu đỏ, nhánh phải đi lên bằng các mũi tên up-convolution màu xanh lá, và các mũi tên dài màu xám copy and crop nối mỗi tầng bên trái với tầng bên phải cùng độ cao. Chú thích: conv 3x3 ReLU, copy and crop, max pool 2x2, up-conv 2x2, conv 1x1." width="640" loading="lazy">
<figcaption>Hình 4. Kiến trúc U-Net. Mỗi ô màu xanh dương là một feature map, với số kênh ghi ở trên và kích thước không gian ghi ở góc dưới bên trái. Nhánh thu hẹp (bên trái) giảm một nửa độ phân giải bằng max pooling 2×2 và tăng gấp đôi số kênh; nhánh mở rộng (bên phải) tăng kích thước bằng up-convolution 2×2 rồi xếp thêm feature map của encoder ở cùng tầng vào feature map của mình, thành các kênh bổ sung (mũi tên xám). Feature map đó phải được cắt bớt trước, vì bản gốc dùng tích chập không padding, khiến mỗi lớp 3×3 làm bản đồ nhỏ đi 2 điểm ảnh cả về chiều cao lẫn chiều rộng. Một lớp tích chập 1×1 cuối cùng cho ra điểm số của từng lớp (class) tại mọi điểm ảnh.
<span class="nb-credit">Nguồn: Ronneberger, Fischer and Brox (2015), <a href="https://arxiv.org/abs/1505.04597">U-Net: Convolutional Networks for Biomedical Image Segmentation</a>, Fig. 1.</span></figcaption>
</figure>

Có hai khối cơ bản ra đời sau cũng nên biết. **Tích chập 1×1** trộn các kênh tại mỗi điểm ảnh mà không nhìn sang lân cận: nó là một lớp dense áp dụng ở mọi vị trí, dùng để thay đổi số kênh với chỉ một trọng số cho mỗi cặp kênh. ResNet-50 dùng nó để đi từ 256 kênh xuống 64 trước mỗi phép tích chập 3×3 rồi tăng trở lại sau đó ([[Residual Connections]]).

Tích chập **depthwise separable** thay một phép tích chập $$k \times k$$ bằng hai bước rẻ hơn. Trước hết, mỗi kênh được lọc bằng một kernel $$k \times k$$ của riêng nó, không nhìn sang các kênh khác. Riêng bước này gọi là tích chập **depthwise**. Sau đó một phép tích chập 1×1 trộn các kênh. Hãy so sánh số trọng số với kernel 3×3 và 256 kênh vào, 256 kênh ra. Tích chập thông thường có $$9 \cdot 256 \cdot 256 = 589{,}824$$. Hai bước kia có $$9 \cdot 256 + 256 \cdot 256 = 67{,}840$$, ít hơn 8.7 lần. Khi có nhiều kênh hơn, tỉ lệ này tiến gần đến $$k^2 = 9$$. Các mạng cho điện thoại được xây từ khối này.

## CNN và Vision Transformer {#cnns-and-the-vision-transformer}
Tính cục bộ và chia sẻ trọng số là những **thiên kiến quy nạp** (inductive bias) mạnh: các giả định được cài sẵn vào kiến trúc. Chúng có ích nhất khi có ít ví dụ huấn luyện, vì mô hình không phải học từ ví dụ rằng cùng một bộ phát hiện cạnh áp dụng được ở mọi nơi. [[Vision Transformer]] bỏ đi phần lớn các giả định này: nó cắt ảnh thành các mảnh vuông (patch) và biến mỗi patch thành một vector. (Bản thân bước này là một phép tích chập có kích thước kernel và stride đều bằng kích thước patch.) Sau đó [[Attention]], một ghi chú về sau trong chương này, cho phép mỗi patch lấy thông tin từ mọi patch khác, ngay từ lớp đầu tiên.

Loại nào tốt hơn tùy vào lượng dữ liệu. Trong các thí nghiệm của Vision Transformer (ViT) gốc, các ViT lớn kém hơn CNN khi được huấn luyện ban đầu trên 1.3 triệu ảnh của ImageNet, ngang ngửa với 14 triệu ảnh, và ViT lớn nhất tốt hơn với 300 triệu ảnh.

CNN cũng đã tiếp thu ý tưởng từ Transformer. Chẳng hạn ConvNeXt dùng kernel lớn hơn và LayerNorm, và đạt độ chính xác tương đương. Tích chập cũng được dùng bên trong nhiều mô hình có attention: U-Net của các mô hình diffusion, các mạng nén và khôi phục ảnh trong [[Autoencoders and VAEs|VAE cho ảnh]], và các lớp đầu của một số mô hình thị giác khác.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một đầu vào 32×32 đi qua phép tích chập 5×5 với padding 2 và stride 2. Đầu ra có chiều cao và chiều rộng bao nhiêu?</summary>

Với $$n = 32$$, $$k = 5$$, $$p = 2$$ và $$s = 2$$, $$n_{\text{out}} = \lfloor (32 + 2 \cdot 2 - 5)/2 \rfloor + 1 = \lfloor 15.5 \rfloor + 1 = 16$$, nên đầu ra có kích thước 16×16.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">"Chia sẻ trọng số làm tích chập rẻ." Hãy kiểm tra câu này với phép tích chập 3×3 từ 32 sang 32 kênh trên bản đồ 28×28, dùng padding giữ nguyên kích thước.</summary>

Lớp này chỉ có $$9 \cdot 32 \cdot 32 = 9{,}216$$ trọng số, nhưng mỗi trọng số được dùng ở cả $$28 \cdot 28 = 784$$ vị trí, nên lớp tốn $$2 \cdot 9{,}216 \cdot 784 \approx 14.5$$ triệu FLOP. Chia sẻ trọng số tiết kiệm tham số, không tiết kiệm tính toán.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một CNN được huấn luyện trên ảnh 224×224. Có thể chạy nguyên nó trên ảnh 448×448 không?</summary>

Với các lớp tích chập thì được: tham số của chúng không phụ thuộc kích thước ảnh, chúng chỉ cho ra feature map lớn hơn. Cả mạng có chạy được hay không tùy vào các lớp phía sau. Nếu có global average pooling, bộ phân loại luôn nhận một con số cho mỗi kênh, dù bản đồ lớn hay nhỏ, nên mạng chạy được ngay. Còn một lớp dense trên feature map đã duỗi phẳng thì cần kích thước cố định và sẽ hỏng.

</details>

## Tìm hiểu thêm {#learn-more}
- [CS231n course notes](https://cs231n.github.io/): "Convolutional Neural Networks: Architectures, Convolution / Pooling Layers".
- [Deep Learning book](https://www.deeplearningbook.org/): chương 9 (Convolutional Networks).
- [Understanding Deep Learning](https://udlbook.github.io/udlbook/): chương 10 (Convolutional networks) và chương 11 (Residual networks).
- Luo và cộng sự, [Understanding the Effective Receptive Field in Deep Convolutional Neural Networks](https://arxiv.org/abs/1701.04128): vì sao một đơn vị thực sự thấy ít hơn nhiều so với công thức.
