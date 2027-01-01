---
title: State-Space Models
subtitle: "Mô hình không gian trạng thái"
updated: 2027-01-01
order: 8
tags: [architectures, sequences]
aliases: [SSM, Mamba, Linear Recurrence]
---
> **Vì sao quan trọng?** Một [[Transformer]] huấn luyện song song được, nhưng chi phí tăng theo bình phương độ dài chuỗi và nó phải giữ một [[KV Cache]] lớn dần theo từng token; một [[RNN]] mang một trạng thái có kích thước cố định, nhưng phải huấn luyện từng bước một. State-space model (SSM, mô hình không gian trạng thái) là các RNN có phép hồi quy *tuyến tính*, nhờ đó chúng huấn luyện song song được (dưới dạng một phép tích chập hoặc một phép quét song song) mà vẫn sinh văn bản với một trạng thái có kích thước không đổi. Mamba làm cho cách trạng thái biến đổi phụ thuộc vào đầu vào (tính "chọn lọc", selective), giúp SSM cạnh tranh được với attention trong xử lý ngôn ngữ, và nhiều mô hình ngữ cảnh dài gần đây là dạng lai giữa SSM và attention.

**Cần biết trước:** [[Recurrent Neural Networks]] · [[Convolutional Neural Networks]] · [[Attention]] · [[Eigenvalues and Eigenvectors]] · [[Taylor Series]]<br>**Đọc tiếp:** [[Long Context]] · [[KV Cache]] · [[Language Models]] · [[Kernels and Compilers]]
{: .nb-path}

## Một phép hồi quy huấn luyện song song được {#a-recurrence-that-trains-in-parallel}
Bài [[Recurrent Neural Networks]] kết thúc bằng một sự đánh đổi. Một RNN cập nhật $$h_t = \tanh(W h_{t-1} + U x_t)$$: sinh văn bản thì rẻ (trạng thái kích thước cố định, khối lượng tính toán mỗi token không đổi), nhưng huấn luyện trên một chuỗi dài $$L$$ cần $$L$$ bước tuần tự, vì hàm tanh không cho phép tính $$h_t$$ trước $$h_{t-1}$$. Attention thì ngược lại: mọi vị trí huấn luyện cùng lúc, nhưng mỗi token được sinh ra phải đọc một cache chứa tất cả các token trước đó.

Giờ hãy bỏ hàm phi tuyến khỏi phép hồi quy. Lấy trạng thái là một số, $$h_t = a \, h_{t-1} + b \, x_t$$ với $$h_0 = 0$$, rồi viết ra ba bước:

$$
h_1 = b x_1 , \qquad h_2 = a b x_1 + b x_2 , \qquad h_3 = a^2 b x_1 + a b x_2 + b x_3 .
$$

Mỗi trạng thái là một tổng có trọng số của các đầu vào cho đến lúc đó, và các trọng số $$b, ab, a^2 b, \dots$$ đã biết trước. Vì vậy có thể tính thẳng $$h_3$$ từ các đầu vào mà không phải chờ $$h_2$$. Nếu mỗi bước bị bọc trong một hàm tanh thì không làm được như vậy.

Khi trạng thái là vector, các số trở thành ma trận. Phép hồi quy tuyến tính $$h_t = \bar{A} h_{t-1} + \bar{B} x_t$$ trải ra thành $$h_t = \sum_{j} \bar{A}^{\,j} \bar{B} x_{t-j}$$. Đây là một phép tích chập, và có thể tính cho mọi $$t$$ cùng lúc.

Mô hình vẫn cần phi tuyến ở đâu đó. Phần này được chuyển vào các lớp nằm giữa các phép hồi quy, và trong Mamba, vào cách $$\bar{A}$$ và $$\bar{B}$$ được chọn cho từng token. State-space model (SSM) là họ mô hình này, và chúng bắt nguồn từ một công cụ lâu đời của lý thuyết điều khiển và xử lý tín hiệu.

## Không gian trạng thái thời gian liên tục {#continuous-time-state-spaces}
Ở dạng gốc, các mô hình này chạy trong thời gian liên tục, như một hệ vật lý. Hãy bắt đầu với một trạng thái chỉ là một số $$h(t)$$:

$$
h'(t) = a \, h(t) + b \, x(t) .
$$

Ở đây $$h'(t)$$ là tốc độ thay đổi của trạng thái, và $$a$$ là số âm. Hãy hình dung một bể nước bị rò: đầu vào $$x$$ đổ nước vào, còn số hạng $$a h$$ làm nước chảy ra, bể càng đầy thì chảy càng nhanh. (Tên kỹ thuật là *bộ tích phân rò rỉ*, leaky integrator.) Khi không có đầu vào, trạng thái suy giảm theo $$e^{a t}$$. Chẳng hạn với $$a = -0.5$$, sau 2 đơn vị thời gian chỉ còn lại $$e^{-1} \approx 37\%$$. Vậy trạng thái nhớ đầu vào trong một khoảng thời gian cỡ $$1 / \lvert a \rvert$$.

Một số chỉ giữ được một bộ nhớ phai dần. Một **state-space model tuyến tính** giữ $$N$$ số, $$h(t) \in \mathbb{R}^N$$, và ánh xạ một tín hiệu đầu vào $$x(t)$$ thành một tín hiệu đầu ra $$y(t)$$:

$$
h'(t) = A \, h(t) + B \, x(t), \qquad y(t) = C \, h(t),
$$

với $$A \in \mathbb{R}^{N \times N}$$, $$B \in \mathbb{R}^{N \times 1}$$, $$C \in \mathbb{R}^{1 \times N}$$. Mỗi ma trận có một việc:

- $$A$$ cho biết bộ nhớ tự biến đổi thế nào.
- $$B$$ cho biết đầu vào ghi vào bộ nhớ ra sao.
- $$C$$ cho biết đầu ra đọc bộ nhớ ra sao.

(Các mô hình thường thêm một kết nối tắt trực tiếp từ đầu vào đến đầu ra, ở đây bỏ qua.)

Các [[Eigenvalues and Eigenvectors|trị riêng]] của $$A$$ đóng vai trò của $$a$$. Các trị riêng (phức) khác nhau cho cả một loạt bộ nhớ với các thang thời gian và tần số dao động khác nhau. Chúng phải có phần thực âm, như $$a$$ ở trên là số âm, để bộ nhớ phai dần thay vì bùng nổ.

Trong một mạng sâu, mô hình được áp dụng riêng cho từng kênh trong $$D$$ kênh của vector ẩn (mỗi kênh có một đầu vào và một đầu ra vô hướng, mỗi kênh có trạng thái $$N$$ chiều riêng), và các kênh được trộn với nhau bởi các lớp tuyến tính thông thường nằm xen giữa, giống như các phép tích chập theo chiều sâu (depthwise) được trộn bởi các phép tích chập theo điểm (pointwise).

## Rời rạc hóa {#discretization}
Token đến theo từng bước rời rạc, nên phương trình vi phân (ODE) phải được biến thành một phép hồi quy: một quy tắc cho biết trạng thái ở một bước sau đó. Chọn một **bước nhảy** $$\Delta > 0$$, và lại bắt đầu với một số duy nhất, với $$a = -1$$, $$b = 1$$ và $$\Delta = 0.5$$.

1. **Trạng thái cũ phai đi.** Qua một bước, nó bị nhân với $$e^{a \Delta} = e^{-0.5} \approx 0.61$$.
2. **Đầu vào mới được cộng vào.** Giả sử đầu vào không đổi trong mỗi bước (gọi là **zero-order hold**, giữ bậc không). Phần đầu vào đến sớm trong bước đã phai đi một chút khi bước kết thúc, còn phần đến muộn thì chưa. Cộng tất cả lại cho hệ số $$\frac{e^{a\Delta} - 1}{a} \, b = 1 - e^{-0.5} \approx 0.39$$.

Phép hồi quy là $$h_k = 0.61 \, h_{k-1} + 0.39 \, x_k$$.

**Trường hợp tổng quát** đi theo đúng hai bước đó, với hàm mũ ma trận $$e^{A \Delta}$$ (chuỗi của $$e^x$$ với một ma trận thay cho $$x$$) thay cho một số. ODE có nghiệm chính xác

$$
h(t + \Delta) = e^{A \Delta} h(t) + \int_0^{\Delta} e^{A (\Delta - s)} B \, x(t + s) \, ds .
$$

Với $$x$$ không đổi trong bước đó, đổi biến $$\tau = \Delta - s$$:

$$
\int_0^{\Delta} e^{A (\Delta - s)} \, ds = \int_0^{\Delta} e^{A \tau} \, d\tau = A^{-1} \big( e^{A \Delta} - I \big) .
$$

Vậy mô hình rời rạc là

$$
h_k = \bar{A} \, h_{k-1} + \bar{B} \, x_k, \qquad \bar{A} = e^{\Delta A}, \qquad \bar{B} = (\Delta A)^{-1} \big( e^{\Delta A} - I \big) \, \Delta B ,
$$

với $$y_k = C h_k$$. (Các bản cài đặt thường đơn giản hóa ma trận đầu vào thành xấp xỉ bậc nhất $$\bar{B} \approx \Delta B$$, đúng là thứ mà chuỗi $$e^{\Delta A} - I = \Delta A + \tfrac12 (\Delta A)^2 + \dots$$ cho ra khi giữ đến bậc nhất; xem [[Taylor Series]].)

**Sao không dùng Euler thông thường?** Bước Euler xuôi $$h_k = h_{k-1} + \Delta (A h_{k-1} + B x_k)$$ cho $$\bar{A} = I + \Delta A$$. Với $$a = -1$$ và $$\Delta = 3$$, giá trị này là $$-2$$, và phép hồi quy bùng nổ, dù ODE hoàn toàn ổn định. Zero-order hold cho $$e^{-3} \approx 0.05$$: hễ các trị riêng của $$A$$ có phần thực âm thì các trị riêng của $$e^{\Delta A}$$ có mô-đun nhỏ hơn 1 với *mọi* $$\Delta > 0$$. Tính ổn định được bảo đảm ngay từ cách xây dựng.

**$$\Delta$$ là một thang thời gian.** Với $$a = -1$$ và $$\Delta = 0.01$$, $$\bar{a} = e^{-0.01} = 0.990$$, nên ảnh hưởng của một đầu vào giảm một nửa sau mỗi $$\ln 2 / 0.01 \approx 69$$ bước. Với $$\Delta = 1$$, $$\bar{a} = 0.37$$ và bộ nhớ biến mất chỉ sau vài bước. Cùng một hệ liên tục: lấy mẫu dày thì nhớ lâu, lấy mẫu thưa thì quên nhanh. Mamba sẽ khai thác đúng cái núm điều chỉnh này.

## Hai cách nhìn một mô hình {#two-views-of-one-model}
### Cách nhìn hồi quy {#the-recurrent-view}
Khi sinh văn bản, ta chạy phép hồi quy: mỗi token mới tốn một lần cập nhật trạng thái $$N$$ chiều cho mỗi kênh, bất kể chuỗi đã dài đến đâu. Đây là ưu điểm của RNN, được giữ nguyên vẹn. Phép cập nhật này cần $$O(N)$$ bộ nhớ, và $$O(N)$$ tính toán khi $$\bar{A}$$ là ma trận đường chéo, điều đúng với hầu hết các mô hình đang dùng hiện nay (xem S4 bên dưới); nếu $$\bar{A}$$ là ma trận đầy đủ thì tốn $$O(N^2)$$.

### Cách nhìn tích chập {#the-convolutional-view}
Khi huấn luyện, ta trải phép hồi quy ra từ $$h_0 = 0$$:

$$
h_1 = \bar{B} x_1, \qquad h_2 = \bar{A} \bar{B} x_1 + \bar{B} x_2, \qquad \dots, \qquad h_k = \sum_{j=0}^{k-1} \bar{A}^{\,j} \bar{B} \, x_{k-j} .
$$

Nhân với $$C$$,

$$
y_k = \sum_{j=0}^{k-1} K_j \, x_{k-j}, \qquad K = \big( C \bar{B},\ C \bar{A} \bar{B},\ C \bar{A}^2 \bar{B},\ \dots,\ C \bar{A}^{L-1} \bar{B} \big) .
$$

Đầu ra là một **phép tích chập** nhân quả của đầu vào với một kernel $$K$$ dài bằng cả chuỗi ([[Convolutional Neural Networks]] dùng kernel ngắn; kernel này trải dài toàn bộ). Một khi đã tính được $$K$$, phép tích chập cho mọi vị trí chỉ tốn $$O(L \log L)$$ nhờ FFT, và hoàn toàn song song. Điều này chỉ làm được vì $$\bar{A}$$, $$\bar{B}$$, $$C$$ giống nhau ở mọi bước: mô hình là **tuyến tính bất biến theo thời gian** (linear time-invariant, LTI).

### Tính tay theo cả hai cách {#both-views-by-hand}
Một mô hình vô hướng với $$\bar{a} = 0.5$$, $$\bar{b} = 1$$, $$c = 1$$ và đầu vào $$x = (1, 0, 0, 2)$$.

- Hồi quy: $$h_1 = 1$$, $$h_2 = 0.5$$, $$h_3 = 0.25$$, $$h_4 = 0.5 \cdot 0.25 + 2 = 2.125$$.
- Tích chập: kernel $$K = (1, 0.5, 0.25, 0.125)$$, nên $$y_4 = K_0 x_4 + K_1 x_3 + K_2 x_2 + K_3 x_1 = 2 + 0 + 0 + 0.125 = 2.125$$.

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
<figcaption>Hình 1. Kernel tích chập của một SSM vô hướng với a = −1, cho ba bước nhảy khác nhau. Cùng một hệ liên tục quên đi trên thang thời gian 1/Δ bước: Δ nhỏ lấy trung bình trên một cửa sổ dài, Δ lớn gần như chỉ giữ lại đầu vào mới nhất. Mamba cho Δ phụ thuộc vào đầu vào, nên mô hình tự chọn cho từng token xem nên ở chế độ nào.</figcaption>
</figure>
## S4 và bộ nhớ dài {#s4-and-long-memory}
Một SSM khởi tạo ngẫu nhiên nhớ xa rất kém: kernel của nó hoặc tắt dần chỉ sau vài bước, hoặc (khi trị riêng gần đường tròn đơn vị) dao động lộn xộn. Tính $$K$$ theo cách trực tiếp cũng tốn $$O(N^2 L)$$. Mô hình S4 (Gu, Goel và Ré, 2021) đã giải quyết cả hai vấn đề.

**Một $$A$$ có cơ sở lý thuyết.** Lý thuyết HiPPO đặt câu hỏi: $$A$$ nào làm cho trạng thái $$h(t)$$ trở thành một bản tóm tắt nén tối ưu của toàn bộ lịch sử đầu vào? Với một cách chọn độ đo (measure) tự nhiên, câu trả lời là một ma trận cụ thể, mà với nó $$h(t)$$ chứa các hệ số của phép xấp xỉ tốt nhất đầu vào trong quá khứ bằng các đa thức Legendre. Khởi tạo $$A$$ theo cách này cho một bộ nhớ suy giảm từ từ trên những khoảng rất dài, thay vì rơi theo hàm mũ với một tốc độ cố định.

**Một $$A$$ có cấu trúc.** Ma trận đó không phải ma trận đường chéo, nhưng có thể viết thành một ma trận chuẩn tắc (normal) cộng một hiệu chỉnh hạng thấp, và S4 khai thác điều này để tính kernel nhanh. Các nghiên cứu sau (S4D và các mô hình liên quan) nhận thấy một $$A$$ **đường chéo** với phổ tương tự cho kết quả gần như tốt bằng. Với $$\bar{A} = \mathrm{diag}(\bar{a}_1, \dots, \bar{a}_N)$$, kernel trở thành tổng của các cấp số nhân,

$$
K_j = \sum_{n=1}^{N} c_n \, \bar{b}_n \, \bar{a}_n^{\,j},
$$

và chỉ tốn $$O(N L)$$ để dựng. Gần như mọi SSM về sau đều dùng ma trận trạng thái đường chéo.

S4 là mô hình đầu tiên làm tốt hơn đoán ngẫu nhiên trên Path-X, nhiệm vụ khó nhất của benchmark Long Range Arena: phân loại các ảnh 16,384 điểm ảnh được đưa vào từng điểm ảnh một, nơi các Transformer thời đó đều thất bại.

<figure class="nb-fig">
<img src="/assets/img/notebook/state-space-models-s4-overview.svg" alt="Ba ô. Trái, 'Continuous State Space': một sơ đồ khối từ u qua x với vòng phản hồi A đến y, một đường cong trơn, và các phương trình x-dot = Ax + Bu, y = Cx + Du. Giữa, 'Long-Range Dependencies': một đường cong với mũi tên nét đứt vươn xa về phía trước đó, và một ma trận tam giác dưới 3 x 3 A. Phải, 'Fast Discrete Representations': một chuỗi các hộp và một đường cong được lấy mẫu với phép hồi quy rời rạc, cùng các đường cong kernel dịch chuyển với y = K-bar tích chập với u." width="680" loading="lazy">
<figcaption>Hình 2. Ba thành phần của S4, theo ký hiệu của bài báo (đầu vào u, trạng thái x, đầu ra y; bài này ký hiệu trạng thái là h). Trái: một không gian trạng thái thời gian liên tục. Giữa: một ma trận trạng thái có cấu trúc A (HiPPO, vẽ phác dưới dạng ma trận tam giác dưới) cho phép trạng thái giữ lại thông tin từ rất xa trước đó. Phải: sau khi rời rạc hóa, cùng mô hình đó chạy được như một phép hồi quy trên các mẫu, hoặc như một phép tích chập duy nhất với kernel K̄.
<span class="nb-credit">Nguồn: Gu, Goel và Ré (2021), <a href="https://arxiv.org/abs/2111.00396">Efficiently Modeling Long Sequences with Structured State Spaces</a>, Fig. 1.</span></figcaption>
</figure>

## Mamba và tính chọn lọc {#mamba-and-selectivity}
Các mô hình LTI có một điểm mù. Kernel $$K$$ là cố định, nên mô hình đối xử với mọi đầu vào như nhau bất kể nội dung của nó. Nó không thể quyết định "token này chỉ là phần đệm, bỏ qua đi" hay "một tài liệu mới bắt đầu ở đây, hãy quên hết mọi thứ". Các nhiệm vụ tổng hợp cho thấy rõ khoảng cách này: **sao chép có chọn lọc** (selective copying: chép lại vài token được đánh dấu từ một chuỗi dài đầy nhiễu) và **induction head** (sau khi thấy "A B ... A", dự đoán "B") cần một bộ nhớ phụ thuộc vào nội dung, thứ mà attention có sẵn từ cách xây dựng còn SSM LTI thì không.

<figure class="nb-fig">
<img src="/assets/img/notebook/state-space-models-selective-copying.svg" alt="Ba nhiệm vụ tổng hợp được vẽ thành các hàng ô vuông màu. Copying: bốn token màu ở đầu đầu vào, rồi các ô trống, rồi các token đánh dấu màu đen; đầu ra lặp lại bốn màu ở cuối, và một hàng Solution cho thấy các độ trễ thời gian cố định là đủ. Selective copying: bốn token màu nằm rải rác ở các vị trí ngẫu nhiên giữa các ô trống. Induction heads: token đen xuất hiện sớm, theo sau là token xanh dương; khi token đen xuất hiện lại ở cuối, câu trả lời là xanh dương." width="680" loading="lazy">
<figcaption>Hình 3. Sao chép thông thường so với sao chép có chọn lọc. Trong sao chép thông thường (trái), các token cần nhớ luôn nằm ở cùng vị trí, nên một kernel cố định (bất biến theo thời gian) giải được bằng cách làm trễ mỗi đầu vào một khoảng không đổi, không cần nhìn vào nội dung. Trong sao chép có chọn lọc (trên, phải), các vị trí thay đổi, còn trong nhiệm vụ induction head (dưới, phải), câu trả lời là token đã đứng sau một lần xuất hiện trước đó của token hiện tại; cả hai đều cần một bộ nhớ biết dựa vào nội dung để quyết định giữ lại gì.
<span class="nb-credit">Nguồn: Gu và Dao (2023), <a href="https://arxiv.org/abs/2312.00752">Mamba: Linear-Time Sequence Modeling with Selective State Spaces</a>, Fig. 2. CC BY 4.0.</span></figcaption>
</figure>

**Mamba** (Gu và Dao, 2023) biến các tham số của SSM thành hàm của đầu vào hiện tại. Với token $$x_t \in \mathbb{R}^D$$:

$$
\Delta_t = \mathrm{softplus}\big( W_\Delta x_t + b_\Delta \big) \in \mathbb{R}^D, \qquad B_t = W_B \, x_t \in \mathbb{R}^N, \qquad C_t = W_C \, x_t \in \mathbb{R}^N,
$$

trong khi $$A$$ (đường chéo, được học, mang giá trị âm) vẫn không phụ thuộc vào đầu vào. Khi đó mỗi kênh $$d$$ chạy

$$
h_t = e^{\Delta_{t,d} A} \, h_{t-1} + \Delta_{t,d} \, B_t \, x_{t,d}, \qquad y_{t,d} = C_t^\top h_t .
$$

### Tính chọn lọc chính là cơ chế cổng {#selection-is-gating}
Xét một trạng thái vô hướng với $$a = -1$$, $$b = 1$$ và số hạng đầu vào zero-order hold chính xác, $$\bar{b} = (e^{-\Delta} - 1)/(-1) = 1 - e^{-\Delta}$$. Đặt $$z_t = 1 - e^{-\Delta_t}$$,

$$
h_t = (1 - z_t) \, h_{t-1} + z_t \, x_t .
$$

Trạng thái mới pha trộn trạng thái cũ với đầu vào mới, và $$z_t \in (0, 1)$$ quyết định tỉ lệ:

- $$\Delta_t$$ lớn cho $$z_t \approx 1$$: xóa trạng thái và tập trung vào token hiện tại.
- $$\Delta_t$$ nhỏ cho $$z_t \approx 0$$: bỏ qua token này và giữ lại bộ nhớ.

Vì $$\Delta_t$$ được tính từ token, mô hình chọn giữa các cách này theo từng token. Hình 1 cho thấy các chế độ của $$\Delta$$. $$B_t$$ và $$C_t$$ phụ thuộc đầu vào cho mô hình thêm khả năng quyết định, dựa trên nội dung, cái gì được ghi vào và cái gì được đọc ra, hơi giống key và query.

**Liên hệ với GRU.** Đây chính là dạng của cổng cập nhật (update gate) trong GRU ([[Recurrent Neural Networks]]). Với $$\Delta_t = \mathrm{softplus}(u_t) = \ln(1 + e^{u_t})$$, hai cổng thậm chí là cùng một hàm:

$$
z_t = 1 - e^{-\Delta_t} = 1 - \frac{1}{1 + e^{u_t}} = \sigma(u_t) ,
$$

một sigmoid của một hàm tuyến tính của token. Khác biệt duy nhất là cổng của GRU còn đọc cả $$h_{t-1}$$. Ở đây thì không được, vì khi đó phép hồi quy không còn tuyến tính theo trạng thái và không thể huấn luyện song song.

Cái giá phải trả: giờ kernel thay đổi ở mỗi bước, nên cách nhìn tích chập không còn dùng được. Để huấn luyện, ta cần một cách khác để tính phép hồi quy song song.

## Phép quét song song {#the-parallel-scan}
Lấy lại ví dụ trước, $$h_t = 0.5 \, h_{t-1} + x_t$$ với $$x = (1, 0, 0, 2)$$. Trông như bước 4 phải chờ bước 3. Nhưng có thể gộp hai bước thành một trước khi biết bất kỳ trạng thái nào:

- Gộp bước 1 và 2: $$h_2 = 0.5 \, (0.5 \, h_0 + 1) + 0 = 0.25 \, h_0 + 0.5$$.
- Gộp bước 3 và 4: $$h_4 = 0.5 \, (0.5 \, h_2 + 0) + 2 = 0.25 \, h_2 + 2$$.

Hai bộ xử lý có thể làm hai phép gộp này cùng lúc. Gộp hai kết quả lại cho $$h_4 = 0.25 \, (0.25 \, h_0 + 0.5) + 2 = 0.0625 \, h_0 + 2.125$$, và với $$h_0 = 0$$ ta được đúng 2.125 như trước. Bốn bước chỉ cần hai vòng. Với 1,024 bước, mười vòng là đủ, vì mỗi vòng giảm số mảnh đi một nửa.

**Tổng quát.** Với $$\bar{A}$$ đường chéo, phép hồi quy tách thành các phép hồi quy vô hướng độc lập có dạng

$$
h_t = a_t \, h_{t-1} + b_t ,
$$

với $$a_t$$ và $$b_t$$ đã biết trước cho mọi $$t$$ (chúng phụ thuộc vào đầu vào, không phụ thuộc vào $$h$$). Biểu diễn bước $$t$$ bằng cặp $$e_t = (a_t, b_t)$$, đại diện cho ánh xạ affine $$h \mapsto a_t h + b_t$$. Áp dụng $$e_1$$ rồi đến $$e_2$$ cho

$$
h \mapsto a_2 (a_1 h + b_1) + b_2 = (a_1 a_2) \, h + (a_2 b_1 + b_2),
$$

nên ta định nghĩa phép kết hợp

$$
(a_1, b_1) \bullet (a_2, b_2) = (a_1 a_2,\ a_2 b_1 + b_2) .
$$

Phép hợp hàm có tính kết hợp, nên $$\bullet$$ có tính kết hợp, và $$h_t$$ là thành phần thứ hai của $$e_1 \bullet e_2 \bullet \dots \bullet e_t$$ (bắt đầu từ $$h_0 = 0$$). Tính kết hợp nghĩa là có thể nhóm các tích theo dạng cây: kết hợp các phần tử kề nhau theo từng cặp, rồi các cặp của cặp, và cứ thế. Một **phép quét tiền tố song song** (parallel prefix scan, thuật toán của Blelloch) tính tất cả $$L$$ tiền tố với tổng khối lượng $$O(L)$$ trong $$O(\log L)$$ bước song song; đây là một trong những thao tác cơ bản của lập trình song song.

**Ví dụ trên trong ký hiệu này.** Với $$e_t = (0.5, x_t)$$, tầng thứ nhất cho $$e_1 \bullet e_2 = (0.25,\ 0.5 \cdot 1 + 0) = (0.25, 0.5)$$ và $$e_3 \bullet e_4 = (0.25,\ 0.5 \cdot 0 + 2) = (0.25, 2)$$. Tầng thứ hai cho $$(0.25, 0.5) \bullet (0.25, 2) = (0.0625,\ 0.25 \cdot 0.5 + 2) = (0.0625, 2.125)$$, và thành phần thứ hai của nó là $$h_4$$.

### Giữ trạng thái trong SRAM {#keeping-the-state-in-sram}
Trạng thái sau khi mở rộng rất lớn. Với $$L = 2048$$ token, $$D = 4096$$ kênh và $$N = 16$$ chiều trạng thái mỗi kênh, các trạng thái $$h_t$$ ở mọi vị trí chứa $$2048 \cdot 4096 \cdot 16 \approx 1.3 \times 10^8$$ số, khoảng 537 MB ở fp32, cho mỗi lớp và mỗi chuỗi. Ghi chúng ra HBM rồi đọc lại sẽ khiến lớp này bị giới hạn bởi bộ nhớ (memory-bound) ([[Memory Hierarchy and Bandwidth]]). Kernel của Mamba nạp $$\Delta$$, $$A$$, $$B$$, $$C$$ và $$x$$ vào SRAM trên chip, rời rạc hóa và quét ngay tại đó, rồi chỉ ghi ra các đầu ra $$y$$ (kích thước $$L \times D$$); backward pass tính lại các trạng thái thay vì lưu chúng. Đây cũng là ý tưởng của [[FlashAttention]]: kết quả trung gian lớn không bao giờ chạm tới bộ nhớ chính ([[Kernels and Compilers]]).

## Khối Mamba {#the-mamba-block}
Một lớp Mamba thay thế cả attention lẫn MLP của một khối Transformer, và cả mạng chỉ gồm các lớp như vậy xếp chồng lên nhau, cùng với chuẩn hóa và [[Residual Connections]]. Với độ rộng mô hình $$d$$ và hệ số mở rộng $$E = 2$$:

1. một phép chiếu tuyến tính từ $$d$$ ra hai nhánh, mỗi nhánh rộng $$E d$$;
2. trên nhánh chính, một phép tích chập nhân quả ngắn (độ rộng 4) dọc theo chuỗi, một SiLU, rồi đến SSM có chọn lọc;
3. nhánh còn lại, sau khi qua một SiLU, được nhân theo từng phần tử với đầu ra của SSM (một cái cổng, giống như trong SwiGLU, xem [[Transformer]]);
4. một phép chiếu tuyến tính trở lại từ $$E d$$ về $$d$$.

Hai phép chiếu chứa $$2 E d^2 + E d^2 = 6 d^2$$ tham số khi $$E = 2$$, nên hai lớp Mamba tương đương với $$12 d^2$$ của một khối Transformer. Bản thân các tham số của SSM ($$A$$, $$W_\Delta$$, $$W_B$$, $$W_C$$) tương đối ít, vì $$N$$ nhỏ (16 trong mô hình gốc).

<figure class="nb-fig">
<img src="/assets/img/notebook/state-space-models-mamba-block.svg" alt="Ba sơ đồ khối kèm chú giải. H3: ba phép chiếu tuyến tính, một phép tích chập, một phép nhân, một SSM, một phép nhân nữa và một phép chiếu đầu ra. Gated MLP: hai phép chiếu mở rộng, một phép đi qua hàm phi tuyến sigma, nhân với nhau, rồi một phép chiếu thu hẹp. Mamba: hai phép chiếu mở rộng; nhánh chính đi qua một phép tích chập, một hàm phi tuyến sigma và một SSM, được nhân với nhánh còn lại sau sigma riêng của nhánh đó, rồi được chiếu trở lại." width="680" loading="lazy">
<figcaption>Hình 4. Khối Mamba (phải) hợp nhất khối H3 (trái), vốn đặt một SSM giữa một phép tích chập và các cổng nhân, với gated MLP (MLP có cổng) của Transformer (giữa). Mamba giữ hai phép chiếu mở rộng của gated MLP, đặt phép tích chập, một SiLU (σ) và SSM có chọn lọc lên nhánh chính, rồi dùng nhánh thứ hai làm cổng cho nó trước khi chiếu trở lại: chính là các bước 1 đến 4 ở trên.
<span class="nb-credit">Nguồn: Gu và Dao (2023), <a href="https://arxiv.org/abs/2312.00752">Mamba: Linear-Time Sequence Modeling with Selective State Spaces</a>, Fig. 3. CC BY 4.0.</span></figcaption>
</figure>

## Chi phí so với attention {#cost-compared-with-attention}
Tính cho mỗi lớp, với độ dài chuỗi $$L$$, độ rộng $$D$$ và kích thước trạng thái $$N$$ mỗi kênh, chi phí so sánh như sau.

| | attention | SSM có chọn lọc |
|---|---|---|
| tính toán khi huấn luyện | $$O(L^2 D)$$ | $$O(L D N)$$ |
| sinh văn bản, mỗi token | $$O(L D)$$ (đọc cache) | $$O(D N)$$ |
| bộ nhớ mang theo giữa các token | KV cache, $$2 L D$$ giá trị | trạng thái, $$D N$$ giá trị |

Với ngữ cảnh 32K token và $$D = 4096$$ ở bf16, cache của một lớp attention (không dùng chung theo nhóm query) chiếm $$2 \cdot 32{,}768 \cdot 4096 \cdot 2$$ byte = 512 MiB cho mỗi chuỗi; một lớp Mamba với $$D = 8192$$ kênh bên trong và $$N = 16$$ chỉ mang $$8192 \cdot 16 \cdot 4$$ byte = 512 KiB ở fp32, ít hơn một nghìn lần, và không tăng theo độ dài ngữ cảnh. Đó là sức hấp dẫn của nó cho [[Long Context]] và cho việc phục vụ mô hình với thông lượng cao ([[Inference Serving]]).

### Điều mà một trạng thái cố định không làm được {#what-a-fixed-state-cannot-do}
Cũng chính điều đó là điểm yếu. Mọi thứ mô hình biết về quá khứ phải nằm gọn trong $$D N$$ con số. Attention có thể truy xuất chính xác bất kỳ token nào trước đó từ cache; còn SSM phải quyết định ngay lúc token đi qua xem cần giữ lại gì. Những nhiệm vụ đòi hỏi nhớ lại chính xác một nội dung tùy ý ở phía trước (tra một số điện thoại trong một danh sách dài nằm trong ngữ cảnh, chép lại một đoạn văn dài, trả lời câu hỏi về một chi tiết trong một tài liệu dài) thì attention có lợi thế, và các mô hình ngôn ngữ thuần SSM thua các Transformer cùng cỡ trên những bài đánh giá nặng về truy hồi như vậy, ngay cả khi perplexity của chúng ngang nhau. Đây là giới hạn về nguyên tắc chứ không chỉ trong thực tế. Một trạng thái gồm $$M$$ bit chỉ nhận được nhiều nhất $$2^M$$ giá trị, nên nó không thể phân biệt, chưa nói đến chép lại, nhiều hơn $$2^M$$ đoạn văn khác nhau, trong khi một Transformer nhỏ gồm hai lớp có thể chép lại những chuỗi có độ dài tăng theo hàm mũ của kích thước mô hình (Jelassi và cộng sự, 2024).

## Mamba-2 và mối liên hệ với attention {#mamba-2-and-the-link-to-attention}
Hãy giới hạn ma trận trạng thái thành một số vô hướng nhân với ma trận đơn vị, $$\bar{A}_t = a_t I$$, như cách Mamba-2 (Dao và Gu, 2024) làm. Trải $$h_t = a_t h_{t-1} + B_t x_t$$ ra từ $$h_0 = 0$$ ta được

$$
h_t = \sum_{j \le t} \Big( \prod_{k = j+1}^{t} a_k \Big) B_j \, x_j ,
$$

và đọc ra bằng $$C_t$$,

$$
y_t = \sum_{j \le t} \underbrace{\Big( \prod_{k = j+1}^{t} a_k \Big)}_{\text{decay } L_{tj}} \, \big( C_t^\top B_j \big) \, x_j .
$$

So sánh với [[Attention]] nhân quả, $$y_t = \sum_{j \le t} \alpha_{tj} v_j$$. Ở đây $$C_t$$ đóng vai query, $$B_j$$ đóng vai key, $$x_j$$ đóng vai value, và trọng số là tích vô hướng thuần túy $$C_t^\top B_j$$ nhân với một hệ số suy giảm $$L_{tj} \in (0, 1]$$, càng nhỏ khi $$j$$ càng nằm xa về trước, và không có softmax. Dưới dạng ma trận, $$y = (L \circ C B^\top) \, x$$, trong đó $$L$$ là một mask tam giác dưới chứa các hệ số suy giảm: một SSM có chọn lọc là một dạng **attention tuyến tính** (linear attention) với hệ số suy giảm nhân quả được học và phụ thuộc vào đầu vào. Khi mọi $$a_t = 1$$, nó chính xác là attention tuyến tính nhân quả.

"Tính đối ngẫu" (duality) này có hai công dụng. Về mặt khái niệm, nó cho thấy SSM và attention là hai cách tính toán với cùng một loại ma trận: attention dựng ra toàn bộ ma trận $$L \times L$$ (bậc hai, truy hồi chính xác), còn SSM giữ một trạng thái chạy dọc theo chuỗi (tuyến tính, có nén). Về mặt thực hành, Mamba-2 tính lớp này theo từng khúc: bên trong một khúc, chẳng hạn 64 token, nó dùng dạng ma trận bậc hai, chạy trên Tensor Core dưới dạng các phép nhân ma trận, còn giữa các khúc thì truyền trạng thái theo kiểu hồi quy. Cách này nhanh hơn phép quét của Mamba vài lần và cho phép dùng một trạng thái $$N$$ lớn hơn nhiều.

**Ghi đè thay vì cộng thêm.** Cách nhìn theo attention cũng làm lộ ra một điểm yếu của phép cập nhật này. Giả sử trạng thái đang lưu giá trị 5 ở key $$k = (1, 0)$$, và giờ mô hình ghi giá trị 2 vào cùng key đó. Phép cập nhật ở trên chỉ cộng thêm, nên ở đó lưu khoảng 7, không phải giá trị cũ cũng không phải giá trị mới. Cách duy nhất để quên số 5 là để mọi thứ trong trạng thái cùng suy giảm.

Để viết điều này thành công thức, hãy xếp trạng thái của mọi kênh thành một ma trận. Lớp này tính $$S_t = a_t \, S_{t-1} + v_t k_t^\top$$ rồi đọc $$S_t q_t$$, với key $$k_t$$, value $$v_t$$ và query $$q_t$$ giữ vai trò của $$B_t$$, $$x_t$$ và $$C_t$$. **Quy tắc delta** (delta rule) xóa thứ đang lưu ở key đó trước, rồi mới ghi:

$$
S_t = a_t \, S_{t-1} \big( I - \beta_t \, k_t k_t^\top \big) + \beta_t \, v_t k_t^\top , \qquad \beta_t \in (0, 1) .
$$

Với key có độ dài đơn vị và $$a_t$$, $$\beta_t$$ gần 1, đọc lại bằng chính key đó sẽ cho value mới, $$S_t k_t \approx v_t$$: khoảng 2 trong ví dụ trên. Những gì lưu ở các key trực giao thì được giữ nguyên. Phép cập nhật vẫn tuyến tính theo $$S$$, nên vẫn huấn luyện song song được, theo từng khúc. Lớp này là **Gated DeltaNet** (Yang, Kautz và Hatamizadeh, 2024).

## Mô hình lai {#hybrids}
Vì attention giỏi truy hồi chính xác còn các lớp SSM thì rẻ, nhiều mô hình gần đây trộn cả hai: phần lớn là các lớp SSM (hoặc các lớp hồi quy tuyến tính khác), cộng thêm vài lớp attention để tra cứu chính xác. Chẳng hạn Jamba (AI21, 2024) dùng một lớp attention cho mỗi bảy lớp Mamba, kèm theo các MLP dạng [[Mixture of Experts|MoE]]. Vài lớp attention đó vẫn giữ KV cache, nhưng cache cho một lớp trên tám nhỏ hơn tám lần so với một Transformer đầy đủ. Các mô hình lai khác ghép các lớp hồi quy tuyến tính với attention cửa sổ trượt (sliding-window attention), giới hạn cache trong một cửa sổ cố định. Trong các mô hình về sau, cứ mỗi lớp attention lại có từ ba đến chín lớp hồi quy, là Mamba-2 hoặc thuộc loại dùng quy tắc delta. Điều được quan sát nhất quán là chỉ cần một phần nhỏ attention đã lấy lại được phần lớn khả năng truy hồi mà SSM thuần túy bị mất. Trong một so sánh có kiểm soát, chất lượng mô hình hóa ngôn ngữ gần như không phụ thuộc vào tỉ lệ này, còn khả năng truy hồi thì tăng khi có thêm attention; với loại lớp hồi quy có cổng hoặc ghi đè được trạng thái, nó đạt mức của Transformer khi có từ ba đến sáu lớp hồi quy cho mỗi lớp attention (Wang và cộng sự, 2025). Mô hình lai có thay thế được Transformer hay không vẫn là câu hỏi mở: các mô hình lớn khác cùng thời giữ attention ở mọi lớp và làm cho nó thưa đi ([[Long Context]]).

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một SSM vô hướng có $$\bar a = 0.5$$, $$\bar b = 1$$, $$c = 1$$ và $$h_0 = 0$$. Với đầu vào $$x = (2, 0, 1)$$, hãy tính $$y_3$$ một lần bằng phép hồi quy và một lần bằng kernel tích chập.</summary>

Hồi quy: $$h_1 = 2$$, $$h_2 = 1$$, $$h_3 = 0.5 + 1 = 1.5$$. Kernel: $$K = (1, 0.5, 0.25)$$, nên $$y_3 = 1 \cdot 1 + 0.5 \cdot 0 + 0.25 \cdot 2 = 1.5$$. Cách nào cũng ra cùng một số.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">S4 huấn luyện bằng một phép tích chập FFT dài. Vì sao Mamba không làm như vậy được?</summary>

Phép tích chập cần một kernel cố định, và kernel đó chỉ tồn tại khi $$\bar A$$, $$\bar B$$ và $$C$$ giống nhau ở mọi bước. Mamba cho $$\Delta_t$$, $$B_t$$ và $$C_t$$ phụ thuộc vào token, nên kernel đổi ở mỗi bước. Thay vào đó, nó tính phép hồi quy song song bằng một phép quét có tính kết hợp.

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
