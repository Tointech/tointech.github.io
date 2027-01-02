---
title: State-Space Models
subtitle: "Mô hình không gian trạng thái"
updated: 2027-01-02
order: 8
tags: [architectures, sequences]
aliases: [SSM, Mamba, Linear Recurrence]
---
> **Vì sao quan trọng?** Một [[Transformer]] xử lý được mọi vị trí của văn bản cùng lúc khi huấn luyện. Nhưng với văn bản dài gấp đôi, attention cần số phép tính gấp bốn, và khi mô hình viết, [[KV Cache]] của nó (các key và value đã lưu của mọi token trước đó) lớn thêm theo từng token. Còn một [[RNN]] mang một trạng thái có kích thước cố định, nhưng phải được huấn luyện từng bước nối tiếp nhau. State-space model (SSM, mô hình không gian trạng thái) là một mạng hồi quy trong đó trạng thái mới là một hàm *tuyến tính* của trạng thái cũ. Chỉ cần vậy là huấn luyện song song được, và khi viết nó vẫn chỉ cần một trạng thái có kích thước cố định. Mamba để cho token hiện tại quyết định giữ lại bao nhiêu phần của trạng thái (tính "chọn lọc", selective), nhờ đó các mô hình này xử lý ngôn ngữ tốt xấp xỉ attention. Nhiều mô hình gần đây cho văn bản dài kết hợp các lớp SSM với các lớp attention.

**Cần biết trước:** [[Recurrent Neural Networks]] · [[Convolutional Neural Networks]] · [[Attention]] · [[Eigenvalues and Eigenvectors]] · [[Taylor Series]]<br>**Đọc tiếp:** [[Long Context]] · [[KV Cache]] · [[Language Models]] · [[Kernels and Compilers]]
{: .nb-path}

## Một phép hồi quy huấn luyện song song được {#a-recurrence-that-trains-in-parallel}
Bài [[Recurrent Neural Networks]] kết thúc bằng một sự đánh đổi. Một RNN tính trạng thái $$h_t$$ từ trạng thái trước đó và đầu vào hiện tại $$x_t$$, $$h_t = \tanh(W h_{t-1} + U x_t)$$, với các ma trận học được $$W$$ và $$U$$. Sinh văn bản thì rẻ (trạng thái kích thước cố định, khối lượng tính toán mỗi token không đổi), nhưng huấn luyện trên một chuỗi dài $$L$$ cần $$L$$ bước tuần tự, vì hàm tanh không cho phép tính $$h_t$$ trước $$h_{t-1}$$. Attention thì ngược lại: mọi vị trí huấn luyện cùng lúc, nhưng mỗi token được sinh ra phải đọc một cache chứa tất cả các token trước đó.

Giờ hãy bỏ hàm phi tuyến khỏi phép hồi quy. Lấy trạng thái là một số và hai số cố định $$a$$, $$b$$ làm trọng số, $$h_t = a \, h_{t-1} + b \, x_t$$ với $$h_0 = 0$$, rồi viết ra ba bước:

$$
h_1 = b x_1 , \qquad h_2 = a b x_1 + b x_2 , \qquad h_3 = a^2 b x_1 + a b x_2 + b x_3 .
$$

Mỗi trạng thái là một tổng có trọng số của các đầu vào cho đến lúc đó, và các trọng số $$b, ab, a^2 b, \dots$$ đã biết trước. Vì vậy có thể tính thẳng $$h_3$$ từ các đầu vào mà không phải chờ $$h_2$$. Chẳng hạn với $$a = 0.5$$ và $$b = 1$$ thì $$h_3 = 0.25 \, x_1 + 0.5 \, x_2 + x_3$$. Nếu mỗi bước bị bọc trong một hàm tanh, $$h_3$$ sẽ chứa tanh của tanh của $$x_1$$, và không thể tách thành một tổng như vậy.

Khi trạng thái là vector, các số trở thành ma trận. Phép hồi quy tuyến tính $$h_t = \bar{A} h_{t-1} + \bar{B} x_t$$ trải ra thành $$h_t = \sum_{j} \bar{A}^{\,j} \bar{B} x_{t-j}$$. Ở đây $$j$$ đếm đầu vào nằm lùi lại bao nhiêu bước, còn các dấu gạch ngang chỉ để phân biệt những ma trận này với $$A$$ và $$B$$ ở phần sau. Trọng số $$\bar{A}^{\,j} \bar{B}$$ phụ thuộc vào khoảng cách $$j$$ chứ không phụ thuộc vào vị trí $$t$$. Một tổng như vậy là một phép tích chập, và có thể tính cho mọi $$t$$ cùng lúc.

Mô hình vẫn cần các hàm phi tuyến ở đâu đó, vì nhiều lớp tuyến tính xếp chồng lên nhau cũng chỉ là một lớp tuyến tính. Chúng được đặt trong các lớp nằm giữa các phép hồi quy, và trong Mamba, trong cách $$\bar{A}$$ và $$\bar{B}$$ được tính cho từng token. Các mô hình xây dựng quanh những phép hồi quy tuyến tính như vậy gọi là state-space model (SSM). Cái tên đến từ lý thuyết điều khiển và xử lý tín hiệu, nơi các phương trình này đã được dùng từ lâu.

## Không gian trạng thái thời gian liên tục {#continuous-time-state-spaces}
Ở dạng gốc, các mô hình này không đi từng bước. Thời gian $$t$$ là một số thực bất kỳ, như trong vật lý, còn đầu vào $$x(t)$$ và trạng thái $$h(t)$$ thay đổi liên tục. Hãy bắt đầu với một trạng thái chỉ là một số:

$$
h'(t) = a \, h(t) + b \, x(t) .
$$

Ở đây $$h'(t)$$, tức đạo hàm, là tốc độ thay đổi của trạng thái. Số $$a$$ là số âm, còn $$b$$ cho biết đầu vào tác động mạnh đến đâu. Hãy hình dung một bể nước bị rò: đầu vào $$x$$ đổ nước vào, còn số hạng $$a h$$ làm nước chảy ra, bể càng đầy thì chảy càng nhanh. (Tên kỹ thuật là *bộ tích phân rò rỉ*, leaky integrator.) Khi không có đầu vào, trạng thái suy giảm theo $$e^{a t}$$. Chẳng hạn với $$a = -0.5$$, sau 2 đơn vị thời gian chỉ còn lại $$e^{-1} \approx 37\%$$. Nói chung, sau khoảng thời gian $$1 / \lvert a \rvert$$ hệ số còn lại là $$e^{-1}$$. Vậy $$1 / \lvert a \rvert$$, ở đây là 2, cho biết trạng thái nhớ một đầu vào trong bao lâu.

Một số chỉ giữ được một bộ nhớ phai dần. Một **state-space model tuyến tính** giữ $$N$$ số, $$h(t) \in \mathbb{R}^N$$, và ánh xạ một tín hiệu đầu vào $$x(t)$$ thành một tín hiệu đầu ra $$y(t)$$:

$$
h'(t) = A \, h(t) + B \, x(t), \qquad y(t) = C \, h(t),
$$

với $$A \in \mathbb{R}^{N \times N}$$, $$B \in \mathbb{R}^{N \times 1}$$, $$C \in \mathbb{R}^{1 \times N}$$. Mỗi ma trận có một việc:

- $$A$$ cho biết bộ nhớ tự biến đổi thế nào.
- $$B$$ cho biết đầu vào ghi vào bộ nhớ ra sao.
- $$C$$ cho biết đầu ra đọc bộ nhớ ra sao.

(Các mô hình thường còn cộng thẳng một bội số của đầu vào $$x(t)$$ vào đầu ra. Số hạng này được bỏ qua ở đây.)

Các [[Eigenvalues and Eigenvectors|trị riêng]] của $$A$$ đóng vai trò của $$a$$. Mỗi trị riêng ứng với một hướng của trạng thái, và phần trạng thái theo hướng đó phai đi với tốc độ riêng. Vì vậy mô hình có nhiều bộ nhớ cùng lúc, cái ngắn, cái dài. Một trị riêng cũng có thể là số phức $$\alpha + i\omega$$. Phần thực $$\alpha$$ quyết định bộ nhớ phai nhanh đến đâu, còn $$\omega$$ làm nó dao động trong lúc phai. Các phần thực phải âm, như $$a$$ ở trên. Nếu không, trạng thái sẽ tăng không giới hạn thay vì phai dần.

Cho đến đây, đầu vào và đầu ra mỗi lúc chỉ là một số. Trong một mạng, mỗi token là một vector có $$D$$ phần tử, gọi là các kênh. Mô hình được áp dụng riêng cho từng kênh, và mỗi kênh có trạng thái riêng gồm $$N$$ số. Các lớp tuyến tính thông thường nằm xen giữa kết hợp các kênh với nhau. Tích chập tách theo chiều sâu (depthwise-separable) cũng chia công việc theo cách này ([[Convolutional Neural Networks]]).

## Rời rạc hóa {#discretization}
Các token đến lần lượt từng cái, không liên tục. Vì vậy phương trình vi phân ở trên (ODE, phương trình vi phân thường) phải được biến thành một phép hồi quy, tức một quy tắc cho biết trạng thái ở một bước sau đó. Chọn một **bước nhảy** $$\Delta > 0$$, khoảng thời gian trôi qua giữa hai token, và lại bắt đầu với một số duy nhất, với $$a = -1$$, $$b = 1$$ và $$\Delta = 0.5$$.

1. **Trạng thái cũ phai đi.** Qua một bước, nó bị nhân với $$e^{a \Delta} = e^{-0.5} \approx 0.61$$.
2. **Đầu vào mới được cộng vào.** Giả sử đầu vào không đổi trong mỗi bước (gọi là **zero-order hold**, giữ bậc không). Phần đầu vào đến sớm trong bước đã phai đi một chút khi bước kết thúc, còn phần đến muộn thì chưa. Cộng phần đóng góp của mọi thời điểm trong bước lại là một tích phân, và cho hệ số $$b \int_0^{\Delta} e^{a\tau} \, d\tau = \frac{e^{a\Delta} - 1}{a} \, b = 1 - e^{-0.5} \approx 0.39$$.

Phép hồi quy là $$h_k = 0.61 \, h_{k-1} + 0.39 \, x_k$$, trong đó $$k$$ đánh số các bước.

**Trường hợp tổng quát** đi theo đúng hai bước đó, với hàm mũ ma trận $$e^{A \Delta}$$ thay cho một số. Đó là chuỗi $$e^x = 1 + x + \tfrac12 x^2 + \dots$$ với một ma trận thay cho $$x$$ và ma trận đơn vị $$I$$ thay cho 1. ODE có nghiệm chính xác

$$
h(t + \Delta) = e^{A \Delta} h(t) + \int_0^{\Delta} e^{A (\Delta - s)} B \, x(t + s) \, ds .
$$

Số hạng thứ nhất là trạng thái cũ đã phai đi. Trong số hạng thứ hai, đầu vào đến ở thời điểm $$s$$ của bước còn khoảng thời gian $$\Delta - s$$ để phai. Với $$x$$ không đổi trong bước đó, có thể đưa $$B x$$ ra ngoài tích phân. Với phần còn lại, đổi biến $$\tau = \Delta - s$$:

$$
\int_0^{\Delta} e^{A (\Delta - s)} \, ds = \int_0^{\Delta} e^{A \tau} \, d\tau = A^{-1} \big( e^{A \Delta} - I \big) .
$$

Vậy mô hình rời rạc là

$$
h_k = \bar{A} \, h_{k-1} + \bar{B} \, x_k, \qquad \bar{A} = e^{\Delta A}, \qquad \bar{B} = (\Delta A)^{-1} \big( e^{\Delta A} - I \big) \, \Delta B ,
$$

với $$y_k = C h_k$$. (Các bản cài đặt thường đơn giản hóa ma trận đầu vào thành xấp xỉ bậc nhất $$\bar{B} \approx \Delta B$$, tức chỉ giữ số hạng đầu của chuỗi $$e^{\Delta A} - I = \Delta A + \tfrac12 (\Delta A)^2 + \dots$$, và chính xác khi $$\Delta A$$ nhỏ; xem [[Taylor Series]].)

**Sao không dùng Euler thông thường?** Một phương pháp đơn giản hơn, bước Euler xuôi, lấy tốc độ thay đổi ở đầu bước và giữ nguyên nó trong cả bước: $$h_k = h_{k-1} + \Delta (A h_{k-1} + B x_k)$$. Cách này cho $$\bar{A} = I + \Delta A$$. Với $$a = -1$$ và $$\Delta = 3$$, giá trị này là $$1 - 3 = -2$$. Khi không có đầu vào, trạng thái sẽ đi 1, −2, 4, −8 và cứ thế, dù nghiệm của ODE phai dần về 0. Zero-order hold cho $$e^{-3} \approx 0.05$$, phai dần đúng như mong muốn. Điều này đúng trong trường hợp tổng quát: nếu các trị riêng của $$A$$ có phần thực âm thì các trị riêng của $$e^{\Delta A}$$ có trị tuyệt đối nhỏ hơn 1 với *mọi* $$\Delta > 0$$, nên trạng thái không thể tăng không giới hạn.

**$$\Delta$$ là một thang thời gian.** Với $$a = -1$$ và $$\Delta = 0.01$$, $$\bar{a} = e^{-0.01} = 0.990$$, nên sau $$n$$ bước, ảnh hưởng của một đầu vào còn lại hệ số $$e^{-0.01 n}$$. Hệ số này bằng một nửa khi $$n = \ln 2 / 0.01 \approx 69$$ bước. Với $$\Delta = 1$$, $$\bar{a} = e^{-1} = 0.37$$, và chỉ sau 3 bước đã còn $$e^{-3} \approx 5\%$$. Vậy cùng một $$a$$ cho bộ nhớ dài, tính theo số token, khi $$\Delta$$ nhỏ, và bộ nhớ ngắn khi $$\Delta$$ lớn. Mamba sẽ chọn lại $$\Delta$$ cho từng token.

## Hai cách nhìn một mô hình {#two-views-of-one-model}
### Cách nhìn hồi quy {#the-recurrent-view}
Khi sinh văn bản, ta chạy phép hồi quy: mỗi token mới tốn một lần cập nhật trạng thái $$N$$ chiều cho mỗi kênh, bất kể chuỗi đã dài đến đâu. Đây là ưu điểm của RNN, được giữ nguyên vẹn. Trạng thái cần bộ nhớ cho $$N$$ số. Nếu $$\bar{A}$$ là ma trận đường chéo, như ở hầu hết các mô hình đang dùng hiện nay (xem S4 bên dưới), mỗi số này chỉ được nhân với hệ số riêng của nó, tốn $$O(N)$$ phép tính, tức một bội số của $$N$$. Một $$\bar{A}$$ đầy đủ có $$N^2$$ phần tử và sẽ tốn $$O(N^2)$$.

### Cách nhìn tích chập {#the-convolutional-view}
Khi huấn luyện, ta trải phép hồi quy ra từ $$h_0 = 0$$:

$$
h_1 = \bar{B} x_1, \qquad h_2 = \bar{A} \bar{B} x_1 + \bar{B} x_2, \qquad \dots, \qquad h_k = \sum_{j=0}^{k-1} \bar{A}^{\,j} \bar{B} \, x_{k-j} .
$$

Nhân với $$C$$,

$$
y_k = \sum_{j=0}^{k-1} K_j \, x_{k-j}, \qquad K = \big( C \bar{B},\ C \bar{A} \bar{B},\ C \bar{A}^2 \bar{B},\ \dots,\ C \bar{A}^{L-1} \bar{B} \big) .
$$

Đầu ra là một **phép tích chập** của đầu vào với một kernel $$K$$ gồm $$L$$ trọng số, dài bằng cả chuỗi. ([[Convolutional Neural Networks]] dùng kernel chỉ có vài trọng số.) Nó có tính nhân quả: $$y_k$$ chỉ dùng các đầu vào cho đến bước $$k$$. Một khi đã biết $$K$$, biến đổi Fourier nhanh (FFT), một thuật toán chuẩn cho các phép tích chập dài, tính mọi vị trí song song với khoảng $$L \log_2 L$$ bước tính thay vì $$L^2$$. Với $$L = 16{,}384$$, đó là khoảng 229,000 thay vì 268 triệu. Điều này chỉ làm được vì $$\bar{A}$$, $$\bar{B}$$, $$C$$ giống nhau ở mọi bước: mô hình là **tuyến tính bất biến theo thời gian** (linear time-invariant, LTI).

### Tính tay theo cả hai cách {#both-views-by-hand}
Một mô hình vô hướng với $$\bar{a} = 0.5$$, $$\bar{b} = 1$$, $$c = 1$$ và đầu vào $$x = (1, 0, 0, 2)$$.

- Hồi quy: $$h_1 = 1$$, $$h_2 = 0.5 \cdot 1 + 0 = 0.5$$, $$h_3 = 0.5 \cdot 0.5 + 0 = 0.25$$, $$h_4 = 0.5 \cdot 0.25 + 2 = 2.125$$. Vì $$c = 1$$ nên $$y_4 = h_4$$.
- Tích chập: các phần tử của kernel là $$K_j = c \, \bar{a}^{\,j} \, \bar{b} = 0.5^j$$, nên $$K = (1, 0.5, 0.25, 0.125)$$ và $$y_4 = K_0 x_4 + K_1 x_3 + K_2 x_2 + K_3 x_1 = 2 + 0 + 0 + 0.125 = 2.125$$.

Cùng những con số đó, tính từng bước một hoặc tính tất cả cùng lúc.

<figure class="nb-fig">
<svg viewBox="0 0 560 280" width="560" role="img" aria-label="Kernel tích chập của một SSM vô hướng, trọng số của đầu vào lùi j bước, với ba bước nhảy delta: delta nhỏ nhớ lâu, delta lớn quên nhanh">
<line class="ax" x1="60" y1="230" x2="400" y2="230"/><line class="ax" x1="60" y1="30" x2="60" y2="230"/>
<line class="grid" x1="60" y1="230.0" x2="400" y2="230.0"/><text class="ts" x="54" y="234.0" text-anchor="end">0</text>
<line class="grid" x1="60" y1="130.0" x2="400" y2="130.0"/><text class="ts" x="54" y="134.0" text-anchor="end">0.5</text>
<line class="grid" x1="60" y1="30.0" x2="400" y2="30.0"/><text class="ts" x="54" y="34.0" text-anchor="end">1</text>
<text class="ts tc" x="60.0" y="246">0</text>
<text class="ts tc" x="145.0" y="246">10</text>
<text class="ts tc" x="230.0" y="246">20</text>
<text class="ts tc" x="315.0" y="246">30</text>
<text class="ts tc" x="400.0" y="246">40</text>
<text class="ts tc" x="230.0" y="264">lùi j bước</text>
<text class="ts" x="60" y="18">trọng số của x(k−j):  āʲ = exp(−Δ j)   (a = −1)</text>
<path class="c1 thick" d="M60.0,30.0 L64.2,34.9 L68.5,39.8 L72.8,44.5 L77.0,49.0 L81.2,53.5 L85.5,57.9 L89.8,62.1 L94.0,66.3 L98.2,70.3 L102.5,74.2 L106.8,78.1 L111.0,81.8 L115.2,85.5 L119.5,89.1 L123.8,92.5 L128.0,95.9 L132.2,99.2 L136.5,102.5 L140.8,105.6 L145.0,108.7 L149.2,111.7 L153.5,114.6 L157.8,117.5 L162.0,120.2 L166.2,122.9 L170.5,125.6 L174.8,128.2 L179.0,130.7 L183.2,133.1 L187.5,135.5 L191.8,137.9 L196.0,140.1 L200.2,142.4 L204.5,144.5 L208.8,146.6 L213.0,148.7 L217.2,150.7 L221.5,152.7 L225.8,154.6 L230.0,156.4 L234.2,158.2 L238.5,160.0 L242.8,161.7 L247.0,163.4 L251.2,165.1 L255.5,166.7 L259.8,168.2 L264.0,169.8 L268.2,171.2 L272.5,172.7 L276.8,174.1 L281.0,175.5 L285.2,176.8 L289.5,178.2 L293.8,179.4 L298.0,180.7 L302.2,181.9 L306.5,183.1 L310.8,184.2 L315.0,185.4 L319.2,186.5 L323.5,187.6 L327.8,188.6 L332.0,189.6 L336.2,190.6 L340.5,191.6 L344.8,192.5 L349.0,193.5 L353.2,194.4 L357.5,195.2 L361.8,196.1 L366.0,196.9 L370.2,197.8 L374.5,198.6 L378.8,199.3 L383.0,200.1 L387.2,200.8 L391.5,201.5 L395.8,202.2 L400.0,202.9"/>
<path class="c3 thick" d="M60.0,30.0 L64.2,49.0 L68.5,66.3 L72.8,81.8 L77.0,95.9 L81.2,108.7 L85.5,120.2 L89.8,130.7 L94.0,140.1 L98.2,148.7 L102.5,156.4 L106.8,163.4 L111.0,169.8 L115.2,175.5 L119.5,180.7 L123.8,185.4 L128.0,189.6 L132.2,193.5 L136.5,196.9 L140.8,200.1 L145.0,202.9 L149.2,205.5 L153.5,207.8 L157.8,209.9 L162.0,211.9 L166.2,213.6 L170.5,215.1 L174.8,216.6 L179.0,217.8 L183.2,219.0 L187.5,220.0 L191.8,221.0 L196.0,221.8 L200.2,222.6 L204.5,223.3 L208.8,224.0 L213.0,224.5 L217.2,225.1 L221.5,225.5 L225.8,226.0 L230.0,226.3 L234.2,226.7 L238.5,227.0 L242.8,227.3 L247.0,227.5 L251.2,227.8 L255.5,228.0 L259.8,228.2 L264.0,228.4 L268.2,228.5 L272.5,228.7 L276.8,228.8 L281.0,228.9 L285.2,229.0 L289.5,229.1 L293.8,229.2 L298.0,229.3 L302.2,229.3 L306.5,229.4 L310.8,229.5 L315.0,229.5 L319.2,229.6 L323.5,229.6 L327.8,229.6 L332.0,229.7 L336.2,229.7 L340.5,229.7 L344.8,229.8 L349.0,229.8 L353.2,229.8 L357.5,229.8 L361.8,229.8 L366.0,229.9 L370.2,229.9 L374.5,229.9 L378.8,229.9 L383.0,229.9 L387.2,229.9 L391.5,229.9 L395.8,229.9 L400.0,229.9"/>
<path class="c2 thick" d="M60.0,30.0 L64.2,108.7 L68.5,156.4 L72.8,185.4 L77.0,202.9 L81.2,213.6 L85.5,220.0 L89.8,224.0 L94.0,226.3 L98.2,227.8 L102.5,228.7 L106.8,229.2 L111.0,229.5 L115.2,229.7 L119.5,229.8 L123.8,229.9 L128.0,229.9 L132.2,230.0 L136.5,230.0 L140.8,230.0 L145.0,230.0 L149.2,230.0 L153.5,230.0 L157.8,230.0 L162.0,230.0 L166.2,230.0 L170.5,230.0 L174.8,230.0 L179.0,230.0 L183.2,230.0 L187.5,230.0 L191.8,230.0 L196.0,230.0 L200.2,230.0 L204.5,230.0 L208.8,230.0 L213.0,230.0 L217.2,230.0 L221.5,230.0 L225.8,230.0 L230.0,230.0 L234.2,230.0 L238.5,230.0 L242.8,230.0 L247.0,230.0 L251.2,230.0 L255.5,230.0 L259.8,230.0 L264.0,230.0 L268.2,230.0 L272.5,230.0 L276.8,230.0 L281.0,230.0 L285.2,230.0 L289.5,230.0 L293.8,230.0 L298.0,230.0 L302.2,230.0 L306.5,230.0 L310.8,230.0 L315.0,230.0 L319.2,230.0 L323.5,230.0 L327.8,230.0 L332.0,230.0 L336.2,230.0 L340.5,230.0 L344.8,230.0 L349.0,230.0 L353.2,230.0 L357.5,230.0 L361.8,230.0 L366.0,230.0 L370.2,230.0 L374.5,230.0 L378.8,230.0 L383.0,230.0 L387.2,230.0 L391.5,230.0 L395.8,230.0 L400.0,230.0"/>
<line class="c1 thick" x1="416" y1="70" x2="436" y2="70"/><text class="ts" x="442" y="74">Δ = 0.05</text><text class="ts" x="442" y="86">1/Δ = 20 bước</text>
<line class="c3 thick" x1="416" y1="110" x2="436" y2="110"/><text class="ts" x="442" y="114">Δ = 0.2</text><text class="ts" x="442" y="126">1/Δ = 5 bước</text>
<line class="c2 thick" x1="416" y1="150" x2="436" y2="150"/><text class="ts" x="442" y="154">Δ = 1</text><text class="ts" x="442" y="166">1/Δ = 1 bước</text>
</svg>
<figcaption>Hình 1. Kernel của một SSM có trạng thái là một số, với a = −1, cho ba bước nhảy khác nhau. Độ cao của đường cong tại j là trọng số của đầu vào lùi lại j bước. Sau 1/Δ bước, trọng số giảm còn 37%. Với Δ = 0.05, việc này mất 20 bước, nên nhiều đầu vào trước đó vẫn có ảnh hưởng; với Δ = 1, nó chỉ mất một bước, nên gần như chỉ các đầu vào mới nhất có ảnh hưởng. Mamba tính Δ từ token, nên mô hình có thể chọn giữa các đường cong như vậy cho từng token.</figcaption>
</figure>
## S4 và bộ nhớ dài {#s4-and-long-memory}
Một SSM bắt đầu huấn luyện từ một $$A$$ ngẫu nhiên khó dùng được các đầu vào ở xa phía trước. Kernel của nó hoặc giảm gần về 0 chỉ sau vài bước, hoặc dao động lộn xộn khi các trị riêng của $$\bar{A}$$ có trị tuyệt đối gần 1. Tính $$K$$ cũng chậm: mỗi phần tử trong $$L$$ phần tử của nó cần thêm một lần nhân với ma trận $$\bar{A}$$ cỡ $$N \times N$$, tổng cộng là $$O(N^2 L)$$. Mô hình S4 (Gu, Goel và Ré, 2021) đã giải quyết cả hai vấn đề.

**Một $$A$$ có cơ sở lý thuyết.** Một công trình trước đó của Gu và cộng sự, tên là HiPPO, hỏi rằng $$A$$ nào cho phép $$N$$ số của trạng thái tóm tắt toàn bộ đầu vào trong quá khứ tốt nhất có thể. Hãy hình dung đầu vào trong quá khứ như một đường cong. Có thể xấp xỉ nó bằng tổng có trọng số của $$N$$ đường cong cố định, các đa thức Legendre, là một bộ đa thức chuẩn có bậc 0, 1, 2, v.v. Nếu mọi phần của quá khứ quan trọng như nhau, có một ma trận $$A$$ cụ thể mà với nó trạng thái luôn chứa các trọng số tốt nhất của tổng này. Bắt đầu huấn luyện từ $$A$$ đó cho một bộ nhớ mất chi tiết từ từ trên những khoảng rất dài, thay vì phai đi với một tốc độ cố định.

**Một $$A$$ có cấu trúc.** Ma trận đó không phải ma trận đường chéo. Nhưng nó là tổng của một ma trận chéo hóa được với các vector riêng vuông góc (ma trận chuẩn tắc, normal) và một ma trận có hạng thấp ([[Span, Basis and Rank]]), và S4 dùng điều này để tính kernel nhanh. Các nghiên cứu sau (S4D và các mô hình liên quan) nhận thấy một $$A$$ **đường chéo** với các trị riêng tương tự cho kết quả gần như tốt bằng. Với $$\bar{A} = \mathrm{diag}(\bar{a}_1, \dots, \bar{a}_N)$$, mỗi số trong $$N$$ số của trạng thái phai đi với hệ số riêng $$\bar{a}_n$$, được ghi với $$\bar{b}_n$$ riêng và được đọc với $$c_n$$ riêng. Khi đó kernel là tổng của $$N$$ số hạng đơn giản,

$$
K_j = \sum_{n=1}^{N} c_n \, \bar{b}_n \, \bar{a}_n^{\,j},
$$

với $$N$$ số hạng cho mỗi phần tử trong $$L$$ phần tử, nên tính nó tốn $$O(N L)$$. Gần như mọi SSM về sau đều dùng ma trận trạng thái đường chéo.

Long Range Arena là một bộ bài kiểm tra có đầu vào dài. Trong bài khó nhất, Path-X, mô hình nhận một ảnh 128 × 128 = 16,384 điểm ảnh, từng điểm ảnh một, và phải cho biết hai điểm được đánh dấu có nối với nhau bằng một đường hay không. S4 là mô hình đầu tiên làm tốt hơn đoán mò. Các Transformer thời đó thì không.

<figure class="nb-fig">
<img src="/assets/img/notebook/state-space-models-s4-overview.svg" alt="Ba ô. Trái, 'Continuous State Space': một sơ đồ khối từ u qua x với vòng phản hồi A đến y, một đường cong trơn, và các phương trình x-dot = Ax + Bu, y = Cx + Du. Giữa, 'Long-Range Dependencies': một đường cong với mũi tên nét đứt vươn xa về phía trước đó, và một ma trận tam giác dưới 3 x 3 A. Phải, 'Fast Discrete Representations': một chuỗi các hộp và một đường cong được lấy mẫu với phép hồi quy rời rạc, cùng các đường cong kernel dịch chuyển với y = K-bar tích chập với u." width="680" loading="lazy">
<figcaption>Hình 2. Ba thành phần của S4, theo ký hiệu của bài báo (đầu vào u, trạng thái x, đầu ra y; bài này ký hiệu trạng thái là h). Trái: một không gian trạng thái thời gian liên tục. Giữa: một ma trận trạng thái có cấu trúc A (HiPPO, vẽ phác dưới dạng ma trận tam giác dưới) cho phép trạng thái giữ lại thông tin từ rất xa trước đó. Phải: sau khi rời rạc hóa, cùng mô hình đó chạy được như một phép hồi quy trên các mẫu, hoặc như một phép tích chập duy nhất với kernel K̄.
<span class="nb-credit">Nguồn: Gu, Goel và Ré (2021), <a href="https://arxiv.org/abs/2111.00396">Efficiently Modeling Long Sequences with Structured State Spaces</a>, Fig. 1.</span></figcaption>
</figure>

## Mamba và tính chọn lọc {#mamba-and-selectivity}
Trong các mô hình tuyến tính bất biến theo thời gian (LTI) cho đến đây, kernel $$K$$ là như nhau với mọi văn bản. Trọng số của một đầu vào chỉ phụ thuộc vào việc nó nằm lùi lại bao xa, không phụ thuộc vào nội dung của nó. Mô hình không thể quyết định "token này chỉ là phần đệm, bỏ qua đi" hay "một tài liệu mới bắt đầu ở đây, hãy quên hết mọi thứ". Hai nhiệm vụ nhân tạo nhỏ cho thấy vấn đề này. Trong **sao chép có chọn lọc** (selective copying), vài token có màu nằm ở các vị trí ngẫu nhiên giữa nhiều ô trống, và mô hình phải lặp lại các token có màu. Trong nhiệm vụ **induction heads**, mô hình đã thấy "A B" trước đó, giờ thấy lại "A" và phải trả lời "B". Ở cả hai, cần giữ lại gì phụ thuộc vào nội dung của các token. Attention làm được, vì trọng số của nó được tính từ các token. Mô hình LTI thì không.

<figure class="nb-fig">
<img src="/assets/img/notebook/state-space-models-selective-copying.svg" alt="Ba nhiệm vụ tổng hợp được vẽ thành các hàng ô vuông màu. Copying: bốn token màu ở đầu đầu vào, rồi các ô trống, rồi các token đánh dấu màu đen; đầu ra lặp lại bốn màu ở cuối, và một hàng Solution cho thấy các độ trễ thời gian cố định là đủ. Selective copying: bốn token màu nằm rải rác ở các vị trí ngẫu nhiên giữa các ô trống. Induction heads: token đen xuất hiện sớm, theo sau là token xanh dương; khi token đen xuất hiện lại ở cuối, câu trả lời là xanh dương." width="680" loading="lazy">
<figcaption>Hình 3. Sao chép thông thường so với sao chép có chọn lọc. Trong sao chép thông thường (trái), các token cần nhớ luôn nằm ở cùng vị trí, nên một kernel cố định (bất biến theo thời gian) giải được bằng cách làm trễ mỗi đầu vào một khoảng không đổi, không cần nhìn vào nội dung. Trong sao chép có chọn lọc (trên, phải), các vị trí thay đổi, còn trong nhiệm vụ induction head (dưới, phải), câu trả lời là token đã đứng sau một lần xuất hiện trước đó của token hiện tại; cả hai đều cần một bộ nhớ biết dựa vào nội dung để quyết định giữ lại gì.
<span class="nb-credit">Nguồn: Gu và Dao (2023), <a href="https://arxiv.org/abs/2312.00752">Mamba: Linear-Time Sequence Modeling with Selective State Spaces</a>, Fig. 2. CC BY 4.0.</span></figcaption>
</figure>

**Mamba** (Gu và Dao, 2023) tính lại $$\Delta$$, $$B$$ và $$C$$ từ mỗi token. Với vector token $$x_t$$ có $$D$$ kênh:

$$
\Delta_t = \mathrm{softplus}\big( W_\Delta x_t + b_\Delta \big) \in \mathbb{R}^D, \qquad B_t = W_B \, x_t \in \mathbb{R}^N, \qquad C_t = W_C \, x_t \in \mathbb{R}^N .
$$

Ở đây $$W_\Delta$$, $$W_B$$, $$W_C$$ và $$b_\Delta$$ được học. Hàm $$\mathrm{softplus}(u) = \ln(1 + e^u)$$ làm cho mọi số đều dương, như một bước nhảy phải thế. Mỗi kênh có một bước nhảy, còn $$B_t$$ và $$C_t$$ được mọi kênh dùng chung. Ma trận $$A$$ cũng được học, là ma trận đường chéo với các phần tử âm, nhưng như nhau với mọi token. Khi đó mỗi kênh $$d$$ chạy

$$
h_t = e^{\Delta_{t,d} A} \, h_{t-1} + \Delta_{t,d} \, B_t \, x_{t,d}, \qquad y_{t,d} = C_t^\top h_t .
$$

Đây là phép hồi quy trước đó, với $$\bar{A} = e^{\Delta A}$$ chính xác và xấp xỉ $$\bar{B} \approx \Delta B$$.

### Tính chọn lọc chính là cơ chế cổng {#selection-is-gating}
Xét một trạng thái vô hướng với $$a = -1$$, $$b = 1$$ và số hạng đầu vào zero-order hold chính xác, $$\bar{b} = (e^{-\Delta} - 1)/(-1) = 1 - e^{-\Delta}$$. Trạng thái cũ được nhân với $$e^{-\Delta_t}$$ còn đầu vào được nhân với $$1 - e^{-\Delta_t}$$. Đặt $$z_t = 1 - e^{-\Delta_t}$$,

$$
h_t = (1 - z_t) \, h_{t-1} + z_t \, x_t .
$$

Trạng thái mới pha trộn trạng thái cũ với đầu vào mới, và $$z_t \in (0, 1)$$ quyết định tỉ lệ:

- $$\Delta_t$$ lớn cho $$z_t \approx 1$$: xóa trạng thái và tập trung vào token hiện tại.
- $$\Delta_t$$ nhỏ cho $$z_t \approx 0$$: bỏ qua token này và giữ lại bộ nhớ.

Vì $$\Delta_t$$ được tính từ token, mô hình chọn giữa các cách này theo từng token. Tương tự, $$B_t$$ quyết định từ token cái gì được ghi vào trạng thái, còn $$C_t$$ quyết định cái gì được đọc ra. Chúng có vai trò gần giống key và query trong attention, như phần về Mamba-2 sẽ cho thấy.

**Liên hệ với GRU.** GRU cũng trộn trạng thái cũ với nội dung mới theo tỉ lệ $$1 - z_t$$ và $$z_t$$, trong đó $$z_t$$ là cổng cập nhật (update gate) của nó ([[Recurrent Neural Networks]]). Ngay cả công thức của cổng cũng giống nhau. Gọi $$u_t$$ là con số bên trong softplus, khi đó $$\Delta_t = \ln(1 + e^{u_t})$$ và $$e^{-\Delta_t} = 1/(1 + e^{u_t})$$. Vậy

$$
z_t = 1 - e^{-\Delta_t} = 1 - \frac{1}{1 + e^{u_t}} = \sigma(u_t) ,
$$

một [[Sigmoid|hàm sigmoid]] của một hàm tuyến tính của token, như trong GRU. Khác biệt ở cổng là cổng của GRU còn đọc cả $$h_{t-1}$$. Ở đây thì không được, vì khi đó phép hồi quy không còn tuyến tính theo trạng thái và không thể huấn luyện song song.

Điều này có cái giá của nó. Các trọng số $$\bar{A}$$ và $$\bar{B}$$ giờ thay đổi ở mỗi bước, nên không còn một kernel $$K$$ chung cho mọi vị trí, và không dùng được phép tích chập nữa. Để huấn luyện, ta cần một cách khác để tính phép hồi quy song song.

## Phép quét song song {#the-parallel-scan}
Lấy lại ví dụ trước, $$h_t = 0.5 \, h_{t-1} + x_t$$ với $$x = (1, 0, 0, 2)$$. Trông như bước 4 phải chờ bước 3. Nhưng có thể gộp hai bước thành một trước khi biết bất kỳ trạng thái nào:

- Gộp bước 1 và 2: $$h_2 = 0.5 \, (0.5 \, h_0 + 1) + 0 = 0.25 \, h_0 + 0.5$$.
- Gộp bước 3 và 4: $$h_4 = 0.5 \, (0.5 \, h_2 + 0) + 2 = 0.25 \, h_2 + 2$$.

Hai bộ xử lý có thể làm hai phép gộp này cùng lúc. Gộp hai kết quả lại cho $$h_4 = 0.25 \, (0.25 \, h_0 + 0.5) + 2 = 0.0625 \, h_0 + 2.125$$, và với $$h_0 = 0$$ ta được đúng 2.125 như trước. Bốn bước chỉ cần hai vòng. Với 1,024 bước, mười vòng là đủ, vì mỗi vòng giảm số mảnh đi một nửa, và $$2^{10} = 1024$$.

**Tổng quát.** Với $$\bar{A}$$ đường chéo, phép hồi quy tách thành các phép hồi quy vô hướng độc lập có dạng

$$
h_t = a_t \, h_{t-1} + b_t ,
$$

với $$a_t$$ và $$b_t$$ đã biết trước cho mọi $$t$$ (chúng phụ thuộc vào đầu vào, không phụ thuộc vào $$h$$). Biểu diễn bước $$t$$ bằng cặp $$e_t = (a_t, b_t)$$, đại diện cho hàm "nhân với $$a_t$$ rồi cộng $$b_t$$", viết là $$h \mapsto a_t h + b_t$$. Áp dụng $$e_1$$ rồi đến $$e_2$$ cho

$$
h \mapsto a_2 (a_1 h + b_1) + b_2 = (a_1 a_2) \, h + (a_2 b_1 + b_2),
$$

nên ta định nghĩa phép kết hợp

$$
(a_1, b_1) \bullet (a_2, b_2) = (a_1 a_2,\ a_2 b_1 + b_2) .
$$

Bắt đầu từ $$h_0 = 0$$, trạng thái $$h_t$$ là thành phần thứ hai của $$e_1 \bullet e_2 \bullet \dots \bullet e_t$$. Phép toán $$\bullet$$ có tính kết hợp, nghĩa là đặt ngoặc thế nào cũng được: $$(e_1 \bullet e_2) \bullet e_3 = e_1 \bullet (e_2 \bullet e_3)$$, vì cả hai đều áp dụng cùng ba hàm đó lần lượt. Vì vậy có thể kết hợp các bước theo từng cặp, rồi kết hợp các cặp theo từng cặp, và cứ thế, như trong ví dụ.

Khi huấn luyện ta cần mọi trạng thái $$h_1, \dots, h_L$$, không chỉ trạng thái cuối. Nghĩa là cần mọi tích $$e_1$$, $$e_1 \bullet e_2$$, $$e_1 \bullet e_2 \bullet e_3$$, v.v., gọi là các tiền tố. Một **phép quét tiền tố song song** (parallel prefix scan), chẳng hạn thuật toán của Blelloch, tính tất cả chúng trong khoảng $$\log_2 L$$ vòng (nhân với một hằng số nhỏ), bằng cách dùng lại các cặp đã kết hợp. Tổng khối lượng tính toán vẫn chỉ tăng tỉ lệ với $$L$$. Phép quét là một khối xây dựng chuẩn của các chương trình song song.

**Ví dụ trên trong ký hiệu này.** Với $$e_t = (0.5, x_t)$$, tầng thứ nhất cho $$e_1 \bullet e_2 = (0.25,\ 0.5 \cdot 1 + 0) = (0.25, 0.5)$$ và $$e_3 \bullet e_4 = (0.25,\ 0.5 \cdot 0 + 2) = (0.25, 2)$$. Tầng thứ hai cho $$(0.25, 0.5) \bullet (0.25, 2) = (0.0625,\ 0.25 \cdot 0.5 + 2) = (0.0625, 2.125)$$, và thành phần thứ hai của nó là $$h_4$$.

### Giữ trạng thái trong SRAM {#keeping-the-state-in-sram}
GPU có một bộ nhớ chính lớn (HBM) và một bộ nhớ nhỏ hơn nhiều nhưng nhanh hơn nhiều nằm ngay trên chip (SRAM). Trạng thái của mọi vị trí gộp lại quá lớn so với bộ nhớ nhỏ. Với $$L = 2048$$ token, $$D = 4096$$ kênh và $$N = 16$$ chiều trạng thái mỗi kênh, các trạng thái $$h_t$$ ở mọi vị trí chứa $$2048 \cdot 4096 \cdot 16 \approx 1.3 \times 10^8$$ số. Với 4 byte mỗi số (fp32), đó là khoảng 537 MB cho mỗi lớp và mỗi chuỗi. Nếu ghi chúng ra HBM rồi đọc lại, GPU sẽ mất nhiều thời gian để di chuyển dữ liệu hơn là để tính toán ([[Memory Hierarchy and Bandwidth]]). Vì vậy chương trình GPU của Mamba làm từng phần một. Nó nạp một phần của $$\Delta$$, $$A$$, $$B$$, $$C$$ và $$x$$ vào SRAM, tính $$\bar{A}$$, $$\bar{B}$$ và phép quét ngay tại đó, rồi chỉ ghi các đầu ra $$y$$ trở lại HBM. Chúng có $$L \cdot D$$ số, ít hơn các trạng thái 16 lần. Khi lan truyền ngược, các trạng thái được tính lại thay vì được lưu. [[FlashAttention]] cũng làm vậy với ma trận lớn chứa các trọng số attention, thứ cũng không bao giờ được ghi ra bộ nhớ chính ([[Kernels and Compilers]]).

## Khối Mamba {#the-mamba-block}
Một lớp Mamba thay thế cả attention lẫn MLP của một khối Transformer, và cả mạng chỉ gồm các lớp như vậy nối tiếp nhau, mỗi lớp có chuẩn hóa và [[Residual Connections]]. Gọi số phần tử của vector token là $$d$$. Bên trong lớp, chúng được mở rộng gấp $$E = 2$$ lần, nên SSM làm việc với $$D = E d$$ kênh. Các bước là:

1. một phép chiếu tuyến tính từ $$d$$ ra hai nhánh, mỗi nhánh rộng $$E d$$;
2. trên nhánh chính, một phép tích chập nhân quả ngắn (độ rộng 4) dọc theo chuỗi, kết hợp mỗi token với ba token đứng trước nó, rồi một SiLU (một hàm trơn gần giống ReLU), rồi đến SSM có chọn lọc;
3. nhánh còn lại, sau khi qua một SiLU, được nhân theo từng phần tử với đầu ra của SSM (một cái cổng, giống như trong SwiGLU, xem [[Transformer]]);
4. một phép chiếu tuyến tính trở lại từ $$E d$$ về $$d$$.

Phép chiếu đầu biến $$d$$ số thành $$2 E d$$ số và có $$2 E d^2$$ tham số. Phép chiếu cuối đưa $$E d$$ số về $$d$$ số và có $$E d^2$$ tham số. Tổng cộng là $$3 E d^2 = 6 d^2$$ khi $$E = 2$$, nên hai lớp Mamba có số tham số bằng $$12 d^2$$ của một khối Transformer. Bản thân các tham số của SSM ($$A$$, $$W_\Delta$$, $$W_B$$, $$W_C$$) tương đối ít, vì $$N$$ nhỏ (16 trong mô hình gốc).

<figure class="nb-fig">
<img src="/assets/img/notebook/state-space-models-mamba-block.svg" alt="Ba sơ đồ khối kèm chú giải. H3: ba phép chiếu tuyến tính, một phép tích chập, một phép nhân, một SSM, một phép nhân nữa và một phép chiếu đầu ra. Gated MLP: hai phép chiếu mở rộng, một phép đi qua hàm phi tuyến sigma, nhân với nhau, rồi một phép chiếu thu hẹp. Mamba: hai phép chiếu mở rộng; nhánh chính đi qua một phép tích chập, một hàm phi tuyến sigma và một SSM, được nhân với nhánh còn lại sau sigma riêng của nhánh đó, rồi được chiếu trở lại." width="680" loading="lazy">
<figcaption>Hình 4. Khối Mamba (phải) kết hợp hai thiết kế có trước. H3 (trái) là một mô hình ngôn ngữ SSM trước đó, có khối gồm một SSM, một phép tích chập và hai phép nhân đóng vai trò cổng. Gated MLP (MLP có cổng, giữa) là loại được dùng trong Transformer. Mamba giữ hai phép chiếu mở rộng của gated MLP, đặt phép tích chập, một SiLU (σ) và SSM có chọn lọc lên nhánh chính, rồi dùng nhánh thứ hai làm cổng cho nó trước khi chiếu trở lại: chính là các bước 1 đến 4 ở trên.
<span class="nb-credit">Nguồn: Gu và Dao (2023), <a href="https://arxiv.org/abs/2312.00752">Mamba: Linear-Time Sequence Modeling with Selective State Spaces</a>, Fig. 3. CC BY 4.0.</span></figcaption>
</figure>

## Chi phí so với attention {#cost-compared-with-attention}
Tính cho mỗi lớp, với độ dài chuỗi $$L$$, độ rộng $$D$$ và kích thước trạng thái $$N$$ mỗi kênh, chi phí so sánh như sau.

| | attention | SSM có chọn lọc |
|---|---|---|
| tính toán khi huấn luyện | $$O(L^2 D)$$ | $$O(L D N)$$ |
| sinh văn bản, mỗi token | $$O(L D)$$ (đọc cache) | $$O(D N)$$ |
| bộ nhớ mang theo giữa các token | KV cache, $$2 L D$$ giá trị | trạng thái, $$D N$$ giá trị |

Lấy một văn bản 32K = 32,768 token với vector token gồm 4096 số. Một lớp attention lưu một key và một value cho mỗi token. Với 2 byte mỗi số (bf16), đó là $$2 \cdot 32{,}768 \cdot 4096 \cdot 2$$ byte = 512 MiB. (Các mô hình có nhiều head dùng chung key và value cần ít hơn.) Một lớp Mamba mở rộng gấp đôi thành $$D = 8192$$ kênh và giữ $$N = 16$$ số cho mỗi kênh. Với 4 byte mỗi số (fp32), đó là $$8192 \cdot 16 \cdot 4$$ byte = 512 KiB, ít hơn một nghìn lần, và không đổi dù văn bản dài đến đâu. Điều này làm cho SSM hấp dẫn với văn bản dài ([[Long Context]]) và với các máy chủ trả lời nhiều người dùng cùng lúc ([[Inference Serving]]).

### Điều mà một trạng thái cố định không làm được {#what-a-fixed-state-cannot-do}
Kích thước cố định của trạng thái cũng là điểm yếu của nó. Mọi thứ mô hình biết về quá khứ phải nằm gọn trong $$D N$$ con số. Attention có thể truy xuất chính xác bất kỳ token nào trước đó từ cache; còn SSM phải quyết định ngay lúc token đi qua xem cần giữ lại gì. Những nhiệm vụ đòi hỏi nhớ lại chính xác một nội dung tùy ý ở phía trước (tra một số điện thoại trong một danh sách dài nằm trong ngữ cảnh, chép lại một đoạn văn dài, trả lời câu hỏi về một chi tiết trong một tài liệu dài) thì attention có lợi thế. Trên những bài kiểm tra kiểu này, các mô hình ngôn ngữ chỉ gồm các lớp SSM làm kém hơn các Transformer cùng cỡ, ngay cả khi cả hai dự đoán từ tiếp theo của văn bản thông thường tốt như nhau. Đây là giới hạn về nguyên tắc chứ không chỉ trong thực tế. Một trạng thái 10 bit chỉ có $$2^{10} = 1024$$ giá trị có thể có. Trong hơn 1024 đoạn văn khác nhau, ít nhất hai đoạn sẽ để lại cùng một trạng thái, và mô hình không thể biết nó đã đọc đoạn nào. Vậy một trạng thái $$M$$ bit không thể phân biệt, chưa nói đến chép lại, nhiều hơn $$2^M$$ đoạn văn, trong khi một Transformer nhỏ gồm hai lớp có thể chép lại những chuỗi có độ dài tăng theo hàm mũ của kích thước mô hình (Jelassi và cộng sự, 2024).

## Mamba-2 và mối liên hệ với attention {#mamba-2-and-the-link-to-attention}
Mamba-2 (Dao và Gu, 2024) đơn giản hóa ma trận trạng thái thêm nữa. Cả $$N$$ số của trạng thái phai đi với cùng một hệ số $$a_t$$, một số giữa 0 và 1 được tính từ token: $$\bar{A}_t = a_t I$$. Các công thức sau đây là cho một kênh, nên $$x_t$$ là một số duy nhất. Trải $$h_t = a_t h_{t-1} + B_t x_t$$ ra từ $$h_0 = 0$$ ta được

$$
h_t = \sum_{j \le t} \Big( \prod_{k = j+1}^{t} a_k \Big) B_j \, x_j ,
$$

trong đó phép tích nhân các hệ số $$a_k$$ của mọi bước sau $$j$$ với nhau, vì đầu vào $$x_j$$ phai đi ở từng bước đó. Đọc ra bằng $$C_t$$ ta được

$$
y_t = \sum_{j \le t} \underbrace{\Big( \prod_{k = j+1}^{t} a_k \Big)}_{\text{decay } L_{tj}} \, \big( C_t^\top B_j \big) \, x_j .
$$

So sánh với [[Attention]] nhân quả, $$y_t = \sum_{j \le t} \alpha_{tj} v_j$$, trong đó $$\alpha_{tj}$$ là trọng số attention của token $$j$$ và $$v_j$$ là value của nó. Ở đây $$C_t$$ đóng vai query, $$B_j$$ đóng vai key, $$x_j$$ đóng vai value, và trọng số là tích vô hướng thuần túy $$C_t^\top B_j$$ nhân với một hệ số suy giảm $$L_{tj} \in (0, 1]$$, càng nhỏ khi $$j$$ càng nằm xa về trước, và không có softmax. Dưới dạng ma trận, $$y = (L \circ C B^\top) \, x$$. Ở đây ma trận $$L$$ chứa các hệ số suy giảm, với số 0 cho các token đứng sau, còn $$\circ$$ nhân hai ma trận theo từng phần tử. Attention không có softmax gọi là **attention tuyến tính** (linear attention), vì chi phí của nó tăng tuyến tính theo độ dài văn bản. Vậy SSM này là attention tuyến tính trong đó các token cũ phai dần, với mức độ được tính từ các token. Khi mọi $$a_t = 1$$, không có gì phai đi, và nó chính xác là attention tuyến tính nhân quả.

Vậy cùng một lớp có thể được tính theo hai cách, điều mà các tác giả gọi là "tính đối ngẫu" (duality). Cách thứ nhất tính toàn bộ ma trận trọng số, mỗi cặp token một trọng số, như attention. Khối lượng tính toán tăng theo bình phương độ dài. Cách thứ hai mang một trạng thái từ token này sang token kia, và khối lượng tính toán tăng tuyến tính. Mamba-2 dùng cả hai. Nó cắt văn bản thành các khúc, chẳng hạn 64 token. Bên trong một khúc nó dùng ma trận, vì GPU có các đơn vị đặc biệt, gọi là tensor core, nhân ma trận rất nhanh. Từ khúc này sang khúc kia nó chỉ truyền trạng thái. Cách này nhanh hơn phép quét của Mamba vài lần và cho phép dùng một trạng thái cỡ $$N$$ lớn hơn nhiều.

**Ghi đè thay vì cộng thêm.** Cách nhìn theo attention cũng làm lộ ra một điểm yếu của phép cập nhật này. Giả sử trạng thái đang lưu giá trị 5 ở key $$k = (1, 0)$$, và giờ mô hình ghi giá trị 2 vào cùng key đó. Phép cập nhật ở trên chỉ cộng thêm. Với $$a_t$$ gần 1, khi đó ở đó lưu khoảng $$5 + 2 = 7$$, không phải giá trị cũ cũng không phải giá trị mới. Để quên số 5, lớp này cần một $$a_t$$ nhỏ, và như vậy mọi thứ khác trong trạng thái cũng phai đi.

Để viết điều này thành công thức, hãy xếp trạng thái của mọi kênh thành các hàng của một ma trận $$S_t$$. Với key $$k_t$$, value $$v_t$$ và query $$q_t$$ giữ vai trò của $$B_t$$, $$x_t$$ và $$C_t$$, lớp này tính $$S_t = a_t \, S_{t-1} + v_t k_t^\top$$ rồi đọc $$S_t q_t$$. Đọc bằng query $$q = k_t$$ trả về thứ đã lưu ở key đó, vì $$v_t k_t^\top k_t = v_t$$ với key có độ dài 1. **Quy tắc delta** (delta rule) xóa thứ đang lưu ở key đó trước, rồi mới ghi:

$$
S_t = a_t \, S_{t-1} \big( I - \beta_t \, k_t k_t^\top \big) + \beta_t \, v_t k_t^\top , \qquad \beta_t \in (0, 1) .
$$

Số $$\beta_t$$ được tính từ token và cho biết giá trị cũ bị thay thế hoàn toàn đến mức nào. Lấy $$a_t = 1$$ và $$\beta_t = 0.99$$ trong ví dụ. Số 5 cũ chỉ còn lại phần $$1 - 0.99 = 0.01$$, và đọc lại bằng chính key đó cho $$0.01 \cdot 5 + 0.99 \cdot 2 = 2.03$$, gần đúng bằng giá trị mới. Những giá trị lưu ở các key vuông góc với $$k_t$$, chẳng hạn $$(0, 1)$$, không bị thay đổi bởi việc xóa này. Phép cập nhật vẫn tuyến tính theo $$S$$, nên vẫn huấn luyện song song được, theo từng khúc. Lớp này gọi là **Gated DeltaNet** (Yang, Kautz và Hatamizadeh, 2024); cổng ở đây là hệ số $$a_t$$.

## Mô hình lai {#hybrids}
Vì attention giỏi truy hồi chính xác còn các lớp SSM thì rẻ, nhiều mô hình gần đây trộn cả hai: phần lớn là các lớp SSM (hoặc các lớp hồi quy tuyến tính khác), cộng thêm vài lớp attention để tra cứu chính xác. Chẳng hạn Jamba (của công ty AI21, 2024) dùng một lớp attention cho mỗi bảy lớp Mamba, kèm theo các MLP dạng [[Mixture of Experts|MoE]]. Vài lớp attention đó vẫn giữ KV cache, nhưng cache cho một lớp trên tám nhỏ hơn tám lần so với một Transformer đầy đủ. Các mô hình lai khác ghép các lớp hồi quy tuyến tính với attention cửa sổ trượt (sliding-window attention), trong đó mỗi token chỉ chú ý đến một số lượng cố định các token gần nhất, nên cache ngừng lớn lên ở số lượng đó. Trong các mô hình về sau, cứ mỗi lớp attention lại có từ ba đến chín lớp hồi quy, là Mamba-2 hoặc thuộc loại dùng quy tắc delta. Nhiều nghiên cứu cho thấy chỉ cần một phần nhỏ các lớp attention là đủ để lấy lại phần lớn khả năng truy hồi, tức khả năng tra lại chi tiết ở phần trước của văn bản, mà SSM thuần túy thiếu. Wang và cộng sự (2025) huấn luyện 72 mô hình khác nhau về loại lớp hồi quy và về tỉ lệ các lớp attention. Mô hình dự đoán từ tiếp theo tốt đến đâu hầu như không phụ thuộc vào tỉ lệ này, nhưng khả năng truy hồi tăng khi có thêm attention. Khi các lớp hồi quy có cổng hoặc ghi đè được trạng thái, khả năng truy hồi đạt mức của Transformer với ba đến sáu lớp hồi quy cho mỗi lớp attention. Mô hình lai có thay thế được Transformer hay không vẫn là câu hỏi mở: các mô hình lớn khác cùng thời giữ attention ở mọi lớp và thay vào đó cho mỗi token chỉ chú ý đến một phần các token trước nó ([[Long Context]]).

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một SSM vô hướng có $$\bar a = 0.5$$, $$\bar b = 1$$, $$c = 1$$ và $$h_0 = 0$$. Với đầu vào $$x = (2, 0, 1)$$, hãy tính $$y_3$$ một lần bằng phép hồi quy và một lần bằng kernel tích chập.</summary>

Hồi quy: $$h_1 = 2$$, $$h_2 = 0.5 \cdot 2 + 0 = 1$$, $$h_3 = 0.5 \cdot 1 + 1 = 1.5$$, và $$y_3 = h_3$$ vì $$c = 1$$. Kernel: $$K_j = 0.5^j$$ cho $$K = (1, 0.5, 0.25)$$, nên $$y_3 = 1 \cdot 1 + 0.5 \cdot 0 + 0.25 \cdot 2 = 1.5$$. Cách nào cũng ra cùng một số.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">S4 huấn luyện bằng một phép tích chập FFT dài. Vì sao Mamba không làm như vậy được?</summary>

Phép tích chập cần một kernel cố định, và kernel đó chỉ tồn tại khi $$\bar A$$, $$\bar B$$ và $$C$$ giống nhau ở mọi bước. Mamba cho $$\Delta_t$$, $$B_t$$ và $$C_t$$ phụ thuộc vào token, nên kernel đổi ở mỗi bước. Thay vào đó, nó tính phép hồi quy song song bằng một phép quét tiền tố, kết hợp các bước kề nhau theo từng cặp và vẫn dùng được khi mỗi bước có trọng số riêng.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong trường hợp vô hướng có chọn lọc, $$h_t = (1 - z_t)\, h_{t-1} + z_t \, x_t$$ với $$z_t = 1 - e^{-\Delta_t}$$. Lớp này làm gì với một token có $$\Delta_t = 0.01$$, và với một token có $$\Delta_t = 5$$?</summary>

$$\Delta_t = 0.01$$ cho $$z_t \approx 0.01$$: token gần như bị bỏ qua và bộ nhớ được giữ nguyên. $$\Delta_t = 5$$ cho $$z_t = 1 - e^{-5} \approx 0.993$$: trạng thái bị xóa và gần như chỉ còn chứa token hiện tại. Tính chọn lọc chính là cơ chế cổng, giống như trong GRU.

</details>

## Tìm hiểu thêm {#learn-more}
- Gu, Goel và Ré, [Efficiently Modeling Long Sequences with Structured State Spaces](https://arxiv.org/abs/2111.00396) (S4): khởi tạo HiPPO, cách nhìn tích chập và cách tính kernel có cấu trúc.
- Gu và Dao, [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752): tính chọn lọc, phép quét tính đến phần cứng và khối Mamba.
- Dao và Gu, [Transformers are SSMs](https://arxiv.org/abs/2405.21060) (2024, bài báo Mamba-2): tính đối ngẫu với attention tuyến tính và thuật toán chia khúc.
- Yang, Kautz và Hatamizadeh, [Gated Delta Networks](https://arxiv.org/abs/2412.06464): quy tắc delta kết hợp với một cổng suy giảm, và cách huấn luyện nó song song.
- Jelassi và cộng sự, [Repeat After Me](https://arxiv.org/abs/2402.01032): vì sao một trạng thái kích thước cố định không chép lại được chuỗi dài, cả về lý thuyết lẫn thực nghiệm.
- Wang và cộng sự, [A Systematic Analysis of Hybrid Linear Attention](https://arxiv.org/abs/2507.06457): 72 mô hình thay đổi loại lớp hồi quy và tỉ lệ lớp attention.
- [CS149 Parallel Computing](https://gfxcourses.stanford.edu/cs149/): các thao tác song song dữ liệu cơ bản, bao gồm phép quét tiền tố song song; "Prefix Sums and Their Applications" của Blelloch là tài liệu tham khảo kinh điển.
