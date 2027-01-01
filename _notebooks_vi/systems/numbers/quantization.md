---
title: Quantization
subtitle: "Lượng tử hóa"
updated: 2027-01-01
order: 4
tags: [numerics, inference]
aliases: [int8, int4]
---
> **Vì sao quan trọng?** Khi một mô hình ngôn ngữ sinh văn bản từng token một, GPU dành phần lớn thời gian để *đọc trọng số từ bộ nhớ*, chứ không phải để nhân. Lưu trọng số bằng 8 hoặc 4 bit thay vì 16 bit sẽ giảm lượng dữ liệu phải đọc và dung lượng bộ nhớ đi 2–4 lần: một mô hình 70B giảm từ khoảng 140 GB ở bf16 xuống khoảng 36 GB ở 4 bit, đủ nhỏ để chạy trên một GPU 80 GB. Lượng tử hóa (quantization) chính là cách phần lớn các mô hình mở thực sự được phục vụ (serve) và chạy được trên laptop.

**Cần biết trước:** [[Floating-Point Numbers]] · [[Numerical Stability]] · [[Mixed-Precision Training]] · [[Language Models]]<br>**Đọc tiếp:** [[How a GPU Works]] · [[Memory Hierarchy and Bandwidth]] · [[Arithmetic Intensity and the Roofline Model]] · [[KV Cache]] · [[Inference Serving]]
{: .nb-path}

## Làm tròn theo một cây thước ít vạch {#rounding-onto-a-ruler-with-few-marks}
Lượng tử hóa là **làm tròn theo một cây thước ít vạch**. Thước int8 có 256 vạch, int4 chỉ có 16. Bạn chọn cách đặt thước (tỉ lệ của nó, và có thể thêm một độ lệch (offset)) sao cho nó phủ được các giá trị bạn quan tâm, rồi đưa mỗi số về vạch gần nhất. Thứ được lưu là số nguyên nhỏ đó, cộng với một hệ số tỉ lệ dùng chung cho cả tensor, cả hàng hoặc cả nhóm.

Trọng số của mạng nơ-ron phần lớn nhỏ và phân bố hình chuông, nên một cây thước đặt khéo sẽ mất rất ít thông tin. Kẻ thù là **giá trị ngoại lai (outlier)**: chỉ một giá trị rất lớn cũng kéo giãn cây thước đến mức mọi giá trị bình thường dồn vào cùng vài vạch (hãy thử công tắc outlier trong widget bên dưới).

## Scale và zero-point {#scale-and-zero-point}
Bắt đầu với trường hợp đơn giản nhất. Cho các vạch trên thước cách nhau $$s = 0.02$$, và lấy trọng số $$x = 0.513$$.

1. **Đếm số nấc.** $$0.513 / 0.02 = 25.65$$.
2. **Làm tròn.** Vạch gần nhất là vạch số 26. Số nguyên này, $$q = 26$$, là thứ được lưu.
3. **Đọc ngược lại.** $$\hat{x} = 0.02 \cdot 26 = 0.52$$, sai số 0.007.

Công thức tổng quát thêm hai điều. Một số nguyên $$b$$ bit có giá trị nhỏ nhất và lớn nhất, $$q_{\min}$$ và $$q_{\max}$$, nên mọi thứ vượt ra ngoài bị cắt (clamp) về giới hạn. Và khi các giá trị không nằm quanh 0, ta có thể dịch thước đi một số nguyên $$z$$, được giải thích [ở dưới](#asymmetric-quantization); với trọng số, nó thường bằng 0.

Vậy một số thực $$x$$ được ánh xạ thành một số nguyên $$b$$ bit $$q$$, dùng một **hệ số tỉ lệ (scale)** $$s > 0$$ (độ rộng, tính theo số thực, của một nấc trên thước) và một **zero-point** nguyên $$z$$ (số nguyên đại diện cho số thực 0):

$$
q = \mathrm{clamp}\!\left(\mathrm{round}\!\left(\frac{x}{s}\right) + z,\ q_{\min},\ q_{\max}\right), \qquad \hat{x} = s\,(q - z) .
$$

Tính ngược về $$\hat{x}$$ gọi là giải lượng tử (dequantize). Nó đảo lại phép dịch và phép chia. Chỉ có bước làm tròn và bước cắt là làm mất thông tin.

### Lượng tử hóa đối xứng (absmax) {#symmetric-absmax-quantization}
Nếu các giá trị xếp gần như cân đối quanh 0, như trọng số chẳng hạn, ta đặt $$z = 0$$ và làm cây thước đối xứng. Giá trị có độ lớn lớn nhất phải rơi vào mức cuối cùng $$2^{b-1} - 1$$, nên

$$
s = \frac{\max_i \lvert x_i \rvert}{2^{b-1} - 1} ,
$$

và int8 dùng các mức $$-127 \dots 127$$, int4 dùng $$-7 \dots 7$$. (Mức thừa ra $$-128$$ hay $$-8$$ được bỏ trống, để lưới đối xứng và 0 nằm đúng chính giữa.) Đây là cách làm trong ví dụ và trong widget bên dưới.

### Tính tay int8 absmax cho bốn trọng số {#int8-absmax-on-four-weights-by-hand}
Lấy bốn trọng số $$x = (0.513,\ -1.309,\ 0.047,\ 2.54)$$:

1. Hệ số tỉ lệ: $$s = 2.54 / 127 = 0.02$$.
2. Chia và làm tròn: $$x/s = (25.65,\ -65.45,\ 2.35,\ 127) \to q = (26,\ -65,\ 2,\ 127)$$, lưu dưới dạng int8.
3. Giải lượng tử: $$\hat{x} = s\,q = (0.52,\ -1.30,\ 0.04,\ 2.54)$$.
4. Sai số $$x - \hat{x} = (-0.007,\ -0.009,\ 0.007,\ 0)$$, tất cả đều nằm trong $$s/2 = 0.01$$.

<figure class="nb-fig">
<div class="nb-widget" data-widget="quantize" data-config='{"bits":4,"outlier":false}'></div>
<figcaption>Thử xem: một vector trọng số phân bố hình chuông được lượng tử hóa với tỉ lệ absmax đối xứng. Giảm số bit từ 8 xuống 2 và quan sát các mức thưa dần, sai số bình phương trung bình tăng lên: mỗi bit bớt đi làm số mức giảm khoảng một nửa. Sau đó bật outlier: hệ số tỉ lệ giãn ra để chứa nó, và các trọng số bình thường dồn hết vào vài mức quanh 0.</figcaption>
</figure>

### Lượng tử hóa bất đối xứng {#asymmetric-quantization}
Tỉ lệ đối xứng sẽ lãng phí các mức khi giá trị không cân đối quanh 0. Giả sử một tensor nằm trong khoảng $$[-0.3,\ 1.0]$$, như các activation phần lớn dương sau một hàm phi tuyến chẳng hạn. Absmax int8 cho $$s = 1.0/127 = 0.00787$$, và các giá trị chỉ dùng các mức từ $$-38$$ tới $$127$$: khoảng 35% cây thước không bao giờ được dùng đến.

Lượng tử hóa bất đối xứng thì khớp cây thước vào $$[x_{\min}, x_{\max}]$$. Với các mức không dấu $$0 \dots 2^b - 1$$:

$$
s = \frac{x_{\max} - x_{\min}}{2^b - 1}, \qquad z = \mathrm{round}\!\left(-\frac{x_{\min}}{s}\right) .
$$

Với ví dụ trên: $$s = 1.3/255 = 0.00510$$ (nấc mịn hơn 1.54 lần) và $$z = \mathrm{round}(58.85) = 59$$. Kiểm tra hai đầu: $$-0.3 \mapsto -59 + 59 = 0$$ và $$1.0 \mapsto 196 + 59 = 255$$.

Zero-point được cố ý chọn là một *số nguyên*: khi đó số thực 0 ánh xạ thành $$q = z$$ và quay lại đúng bằng 0. Số 0 xuất hiện ở khắp nơi (padding, đầu ra của ReLU, các vị trí bị mask), và chúng không được phép biến thành những giá trị nhỏ khác 0.

Cái giá phải trả là phải tính thêm. Trong một tích vô hướng, $$\sum_i s_w (q_{w,i} - z_w)\, s_x (q_{x,i} - z_x)$$ khai triển thành tích các số nguyên cộng thêm các số hạng chéo chứa $$z$$. Vì vậy trong thực tế, trọng số thường dùng dạng đối xứng và chỉ activation đôi khi mới có zero-point.

## Sai số lớn đến đâu? {#how-large-is-the-error}
Bên trong khoảng giá trị, phép làm tròn dời mỗi giá trị đi nhiều nhất nửa nấc: $$\lvert x - \hat{x} \rvert \le s/2$$. Nếu sai số làm tròn trải đều trên $$[-s/2, s/2]$$, bình phương trung bình của nó là

$$
\mathbb{E}\big[(x - \hat x)^2\big] = \frac{1}{s} \int_{-s/2}^{s/2} e^2 \, de = \frac{s^2}{12} .
$$

Mỗi bit thêm vào làm số mức tăng gấp đôi, $$s$$ giảm một nửa và sai số bình phương trung bình giảm 4 lần. Đi từ int8 xuống int4 làm nấc lớn lên $$127/7 \approx 18$$ lần, tức sai số bình phương trung bình lớn lên khoảng 330 lần. Còn các giá trị nằm ngoài khoảng thì bị cắt, và sai số của chúng có thể lớn hơn nhiều. Chọn khoảng giá trị là một sự đánh đổi giữa sai số làm tròn (khoảng rộng) và sai số cắt (khoảng hẹp); các phương pháp hiệu chuẩn (calibration) chọn khoảng này dựa trên dữ liệu mẫu.

Lưới số nguyên có các mức cách đều nhau. Lựa chọn khác là fp8 (E4M3) và [số dấu phẩy động 4 bit](#mxfp4-and-nvfp4): các mức của chúng cách nhau gần như theo thang log, giống mọi [[Floating-Point Numbers|số dấu phẩy động]], dày đặc gần 0, nơi phần lớn trọng số nằm, và thưa ở hai đuôi.

## Độ mịn {#granularity}
Nấc $$s$$ được quyết định bởi giá trị lớn nhất dùng chung nó, nên càng ít giá trị dùng chung một hệ số tỉ lệ thì nấc càng nhỏ. Nhưng càng nhiều hệ số tỉ lệ thì càng tốn bộ nhớ và phép tính. Các lựa chọn cho một ma trận trọng số $$W$$ với $$y_j = \sum_i W_{ji} x_i$$:

**Theo tensor (per-tensor):** một hệ số tỉ lệ cho cả ma trận. Rẻ nhất, kém chính xác nhất.

**Theo kênh đầu ra (per-output-channel):** một hệ số $$s_j$$ cho mỗi hàng. Cách này gần như miễn phí, vì hệ số tỉ lệ đưa được ra ngoài tổng:

$$
y_j \approx \sum_i s_j\, q_{ji}\, x_i = s_j \sum_i q_{ji}\, x_i .
$$

Tức là chỉ một phép nhân cho mỗi đầu ra, sau khi tính tích vô hướng. Một hệ số tỉ lệ cho mỗi kênh *đầu vào* thì không đưa ra ngoài được như vậy, vì mỗi số hạng trong tổng sẽ có hệ số riêng.

**Theo nhóm (per-group):** một hệ số tỉ lệ cho mỗi khối, ví dụ 128 trọng số liên tiếp trên một hàng. Hệ số tỉ lệ thay đổi ngay trong tổng, nên kernel phải nhân tổng riêng phần của từng nhóm với hệ số của nhóm đó (hoặc giải lượng tử trọng số sang bf16 trước). Đây là chuẩn cho 4 bit, vì ở 4 bit hệ số theo kênh làm mất quá nhiều. Một hệ số fp16 cho mỗi 128 trọng số tốn thêm $$16/128 = 0.125$$ bit cho mỗi trọng số.

### MXFP4 và NVFP4 {#mxfp4-and-nvfp4}
Nhóm nhỏ còn giúp dùng được cả *số dấu phẩy động* 4 bit. Với 1 bit dấu, 2 bit số mũ và 1 bit mantissa, chúng chỉ biểu diễn được các độ lớn 0, 0.5, 1, 1.5, 2, 3, 4 và 6, nên các giá trị được chia thành những khối nhỏ, mỗi khối có một hệ số tỉ lệ riêng. Có hai phiên bản đang được dùng: chuẩn mở [MXFP4](https://arxiv.org/abs/2310.10537) và [NVFP4](https://arxiv.org/abs/2509.25149) của NVIDIA:

| định dạng | số giá trị mỗi hệ số | hệ số tỉ lệ | bit mỗi giá trị |
|---|---|---|---|
| MXFP4 | 32 | một lũy thừa của 2 (8 bit) | $$4 + 8/32 = 4.25$$ |
| NVFP4 | 16 | fp8 E4M3, cộng một hệ số fp32 cho cả tensor | $$4 + 8/16 = 4.5$$ |

Lấy bốn trọng số ở trên, $$(0.513,\ -1.309,\ 0.047,\ 2.54)$$, làm một khối và làm tròn chúng về 4 bit theo ba cách (Hình 1):

- **int4** đưa trọng số lớn nhất về mức cuối cùng của nó, 7. Hệ số tỉ lệ là $$s = 2.54/7 = 0.363$$, và kết quả là $$(0.36,\ -1.45,\ 0,\ 2.54)$$.
- **NVFP4** đưa trọng số lớn nhất về 6, mức cao nhất của lưới. Hệ số tỉ lệ là $$s = 2.54/6 = 0.423$$ (chưa kể chính $$s$$ cũng được làm tròn sang fp8). Khi đó $$x/s = (1.21,\ -3.09,\ 0.11,\ 6)$$ được làm tròn thành $$(1,\ -3,\ 0,\ 6)$$, và $$\hat{x} = (0.42,\ -1.27,\ 0,\ 2.54)$$.
- **MXFP4** có cùng lưới đó nhưng chỉ chọn được hệ số tỉ lệ là một lũy thừa của 2, ở đây là $$s = 0.5$$. Kết quả là $$(0.5,\ -1.5,\ 0,\ 3)$$.

Lưới số dấu phẩy động mịn hơn ở các giá trị nhỏ và thô hơn ở các giá trị lớn. Trong NVFP4, ở một phần ba thấp nhất của thang, mỗi nấc bằng 8% giá trị lớn nhất, sau đó là 17%, rồi 33%. Một nấc int4 là 14% ở mọi nơi.

<figure class="nb-fig">
<svg viewBox="0 0 620 186" width="620" role="img" aria-label="Độ lớn của bốn trọng số, 0.047, 0.513, 1.309 và 2.54, được làm tròn trên ba cây thước. int4 có tám mức cách đều nhau từ 0 đến 2.54. MXFP4 có các mức 0, 0.25, 0.5, 0.75, 1, 1.5, 2 và 3. NVFP4 có các mức 0, 0.21, 0.42, 0.64, 0.85, 1.27, 1.69 và 2.54.">
<text class="tb" x="4" y="20">|x|</text>
<text class="t tc" x="119.3" y="20">0.047</text>
<text class="t tc" x="191.5" y="20">0.513</text>
<text class="t tc" x="314.9" y="20">1.309</text>
<text class="t tc" x="505.7" y="20">2.54</text>
<text class="tb" x="4" y="52">int4</text><text class="ts" x="4" y="67">s = 0.363</text>
<path class="cm thin dash" d="M119.3,28V61 M191.5,28V61 M314.9,28V61 M505.7,28V61"/>
<line class="ax" x1="112" y1="52" x2="505.7" y2="52"/>
<path class="ax" d="M112.0,45V59 M168.2,45V59 M224.5,45V59 M280.7,45V59 M337.0,45V59 M393.2,45V59 M449.5,45V59 M505.7,45V59"/>
<text class="ts tc" x="112.0" y="73">0</text>
<text class="ts tc" x="168.2" y="73">0.36</text>
<text class="ts tc" x="224.5" y="73">0.73</text>
<text class="ts tc" x="280.7" y="73">1.09</text>
<text class="ts tc" x="337.0" y="73">1.45</text>
<text class="ts tc" x="393.2" y="73">1.81</text>
<text class="ts tc" x="449.5" y="73">2.18</text>
<text class="ts tc" x="505.7" y="73">2.54</text>
<line class="c2 thick" x1="119.3" y1="52" x2="112.0" y2="52"/>
<circle class="f2" cx="112.0" cy="52" r="4.5"/>
<line class="c2 thick" x1="191.5" y1="52" x2="168.2" y2="52"/>
<circle class="f2" cx="168.2" cy="52" r="4.5"/>
<line class="c2 thick" x1="314.9" y1="52" x2="337.0" y2="52"/>
<circle class="f2" cx="337.0" cy="52" r="4.5"/>
<circle class="f2" cx="505.7" cy="52" r="4.5"/>
<text class="tb" x="4" y="106">MXFP4</text><text class="ts" x="4" y="121">s = 0.5</text>
<path class="cm thin dash" d="M119.3,82V115 M191.5,82V115 M314.9,82V115 M505.7,82V115"/>
<line class="ax" x1="112" y1="106" x2="577.0" y2="106"/>
<path class="ax" d="M112.0,99V113 M150.8,99V113 M189.5,99V113 M228.2,99V113 M267.0,99V113 M344.5,99V113 M422.0,99V113 M577.0,99V113"/>
<text class="ts tc" x="112.0" y="127">0</text>
<text class="ts tc" x="150.8" y="127">0.25</text>
<text class="ts tc" x="189.5" y="127">0.5</text>
<text class="ts tc" x="228.2" y="127">0.75</text>
<text class="ts tc" x="267.0" y="127">1</text>
<text class="ts tc" x="344.5" y="127">1.5</text>
<text class="ts tc" x="422.0" y="127">2</text>
<text class="ts tc" x="577.0" y="127">3</text>
<line class="c3 thick" x1="119.3" y1="106" x2="112.0" y2="106"/>
<circle class="f3" cx="112.0" cy="106" r="4.5"/>
<line class="c3 thick" x1="191.5" y1="106" x2="189.5" y2="106"/>
<circle class="f3" cx="189.5" cy="106" r="4.5"/>
<line class="c3 thick" x1="314.9" y1="106" x2="344.5" y2="106"/>
<circle class="f3" cx="344.5" cy="106" r="4.5"/>
<line class="c3 thick" x1="505.7" y1="106" x2="577.0" y2="106"/>
<circle class="f3" cx="577.0" cy="106" r="4.5"/>
<text class="tb" x="4" y="160">NVFP4</text><text class="ts" x="4" y="175">s = 0.423</text>
<path class="cm thin dash" d="M119.3,136V169 M191.5,136V169 M314.9,136V169 M505.7,136V169"/>
<line class="ax" x1="112" y1="160" x2="505.7" y2="160"/>
<path class="ax" d="M112.0,153V167 M144.8,153V167 M177.6,153V167 M210.4,153V167 M243.2,153V167 M308.9,153V167 M374.5,153V167 M505.7,153V167"/>
<text class="ts tc" x="112.0" y="181">0</text>
<text class="ts tc" x="144.8" y="181">0.21</text>
<text class="ts tc" x="177.6" y="181">0.42</text>
<text class="ts tc" x="210.4" y="181">0.64</text>
<text class="ts tc" x="243.2" y="181">0.85</text>
<text class="ts tc" x="308.9" y="181">1.27</text>
<text class="ts tc" x="374.5" y="181">1.69</text>
<text class="ts tc" x="505.7" y="181">2.54</text>
<line class="c1 thick" x1="119.3" y1="160" x2="112.0" y2="160"/>
<circle class="f1" cx="112.0" cy="160" r="4.5"/>
<line class="c1 thick" x1="191.5" y1="160" x2="177.6" y2="160"/>
<circle class="f1" cx="177.6" cy="160" r="4.5"/>
<line class="c1 thick" x1="314.9" y1="160" x2="308.9" y2="160"/>
<circle class="f1" cx="308.9" cy="160" r="4.5"/>
<circle class="f1" cx="505.7" cy="160" r="4.5"/>
</svg>
<figcaption>Hình 1. Bốn trọng số ở trên, đặt theo độ lớn (nét đứt), được làm tròn trên ba cây thước 4 bit. Chấm tròn là mức được chọn, vạch màu là sai số. Mỗi thước có tám mức, từ 0 đến giá trị lớn nhất của nó. int4 đặt các mức cách đều nhau; hai định dạng dấu phẩy động 4 bit dồn một nửa số mức vào phần tư thấp nhất. Hệ số tỉ lệ là lũy thừa của 2 khiến MXFP4 vượt quá trọng số lớn nhất (3 thay vì 2.54); NVFP4 chọn được hệ số mịn hơn nên khớp với giá trị đó.</figcaption>
</figure>

Các GPU Blackwell của NVIDIA nhân trực tiếp cả hai định dạng, nhanh gấp 4 đến 6 lần bf16, nên cả trọng số *lẫn* activation đều có thể ở 4 bit, khi phục vụ và [[Mixed-Precision Training#Going below bf16|cả khi huấn luyện]].

## Chỉ lượng tử hóa trọng số, hay cả trọng số lẫn activation {#weight-only-versus-weights-and-activations}
Có hai việc có thể làm mô hình chậm: đọc trọng số từ bộ nhớ, và thực hiện phép tính. Việc nào đang là giới hạn sẽ quyết định lượng tử hóa giúp được gì.

- **Bộ nhớ là giới hạn** khi một người dùng nhận văn bản từng token một. Mỗi token mới cần đọc toàn bộ trọng số một lần, nhưng tính rất ít với mỗi trọng số, nên GPU phần lớn thời gian chờ bộ nhớ.
- **Phép tính là giới hạn** khi đọc cả một prompt dài trong một lượt (gọi là *prefill*), hoặc khi phục vụ nhiều người dùng cùng lúc trong một batch lớn. Khi đó mỗi trọng số được dùng nhiều lần sau khi đã đọc.

[[Arithmetic Intensity and the Roofline Model|Mô hình roofline]] sẽ nói chính xác điều này ở phần sau.

**Chỉ trọng số (weight-only)** (ví dụ W4A16: trọng số int4, activation bf16). Trọng số được lưu ở 4 bit và giải lượng tử sang bf16 ngay trên chip, ngay trước phép matmul, và matmul chạy bằng bf16. Phần tính toán không được lợi gì, nhưng số byte phải đọc từ bộ nhớ chính của GPU (HBM) giảm 4 lần. Đó chính là điều giúp ích cho trường hợp thứ nhất, sinh từng token với batch nhỏ. Khi batch lớn, việc giải lượng tử trở thành gánh nặng thêm và lợi ích mờ dần.

**Cả trọng số lẫn activation** (W8A8, int8 hoặc fp8). Ở đây cả hai vế của phép nhân đều là số ít bit, nên chính phép tính trở nên rẻ hơn. Với hệ số tỉ lệ theo kênh $$s_j$$ cho trọng số và hệ số tỉ lệ theo token $$s_t$$ cho activation, cả hai hệ số đều đưa ra ngoài được:

$$
y_{tj} \approx s_t\, s_j \sum_i q_{ti}\, q_{ji} .
$$

Tổng ở đây là một tích vô hướng thuần số nguyên, cộng dồn bằng int32 trên các [[How a GPU Works#Tensor Cores|Tensor Core]] số nguyên, rồi nhân với hệ số tỉ lệ đúng một lần. Trên các GPU NVIDIA từ A100 đến B200, cách này chạy nhanh khoảng gấp đôi bf16, nên có lợi cho các công việc bị giới hạn bởi tính toán (compute-bound) như prefill và phục vụ với batch lớn. Các chip mới hơn dành tốc độ đó cho fp8: một GPU Rubin được công bố ở mức 17.5 PFLOP/s với fp8 và 4 với bf16, nhưng chỉ 0.25 với int8 ([thông số](https://www.nvidia.com/en-us/data-center/hgx/)). Phần khó là activation, vì có outlier (mục tiếp theo).

## Vì sao outlier gây hại, và cách khắc phục {#why-outliers-hurt-and-the-fixes}
Một outlier làm phình $$s$$ của mọi giá trị dùng chung hệ số tỉ lệ với nó. Thêm một outlier, $$25.4$$, vào bốn trọng số ở trên. Khi đó $$s = 25.4/127 = 0.2$$, $$q = (3,\ -7,\ 0,\ 13,\ 127)$$ và $$\hat{x} = (0.6,\ -1.4,\ 0,\ 2.6,\ 25.4)$$. Sai số tăng gấp mười (lên tới $$0.09$$), và trọng số nhỏ $$0.047$$ trở thành đúng bằng 0. Nếu dùng nhóm nhỏ hơn để outlier nằm riêng một nhóm, bốn trọng số còn lại vẫn giữ được nấc 0.02; các cách khắc phục khác ở bên dưới.

Các Transformer lớn gặp một phiên bản tệ hơn ở *activation*: khi vượt quá vài tỉ tham số, một số ít chiều ẩn mang giá trị lớn hơn hẳn mọi chiều khác, ở hầu hết các token và hầu hết các lớp (LLM.int8()). Khi đó, hệ số tỉ lệ int8 theo token phải phủ được vài kênh đó, và các kênh bình thường chỉ còn được vài mức.

Ảnh hưởng tới accuracy đến rất đột ngột (Hình 2). Lượng tử hóa 8 bit thông thường cho các mô hình OPT cho kết quả ngang 16 bit đến cỡ 2.7B tham số, rồi sụp đổ khi các chiều outlier xuất hiện ở cỡ 6.7B.

<figure class="nb-fig">
<img src="/assets/img/notebook/quantization-int8-accuracy-collapse.svg" alt="Biểu đồ đường của accuracy zero-shot trung bình theo kích thước mô hình OPT, từ 125M đến 175B tham số. Baseline 16 bit và LLM.int8() cùng tăng từ 0.45 lên khoảng 0.77. Baseline 8 bit đi theo chúng đến 2.7B, rồi tụt xuống 0.45 ở 6.7B và còn khoảng 0.32 từ 13B trở đi. Một vạch dọc ở 6.7B được ghi chú là sự xuất hiện của các đặc trưng outlier." width="540" loading="lazy">
<figcaption>Hình 2. Accuracy zero-shot trung bình của các mô hình OPT trên bốn benchmark, theo kích thước mô hình. Một phương pháp 8 bit tiêu chuẩn (cam) theo kịp 16 bit (xanh lá) với các mô hình nhỏ và sụp đổ từ 6.7B tham số, nơi các đặc trưng outlier xuất hiện; LLM.int8() (xanh dương), vốn giữ các chiều outlier ở fp16, nằm trên đường 16 bit ở mọi kích thước.
<span class="nb-credit">Nguồn: Dettmers et al. (2022), <a href="https://arxiv.org/abs/2208.07339">LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

Các cách khắc phục chính:

- **Tách riêng outlier.** LLM.int8() tính vài chiều outlier bằng fp16 và phần còn lại bằng int8.
- **Chuyển cái khó từ activation sang trọng số.** Lấy hai activation $$(1,\ 50)$$ và các trọng số của chúng $$(0.8,\ 0.02)$$. Tích là $$1 \cdot 0.8 + 50 \cdot 0.02 = 1.8$$. Giờ chia activation lớn cho 25 và nhân trọng số của nó với 25: $$(1,\ 2)$$ và $$(0.8,\ 0.5)$$ cũng cho $$0.8 + 1 = 1.8$$. Kết quả không đổi, còn outlier đã biến mất. Tổng quát, với mọi vector dương $$c$$, ta có chính xác $$XW = \big(X \operatorname{diag}(c)^{-1}\big)\big(\operatorname{diag}(c)\, W\big)$$: mỗi kênh của $$X$$ được chia cho $$c_i$$ và hàng tương ứng của $$W$$ được nhân với nó. Trọng số, với hệ số tỉ lệ theo kênh, hấp thụ phần này dễ dàng. Đây là ý tưởng của SmoothQuant.
- **Xoay.** Nhân với một ma trận trực giao $$R$$ và chuyển vị của nó, $$XW = (XR)(R^\top W)$$, sẽ trải một kênh lớn ra nhiều kênh, nên không còn giá trị đơn lẻ nào áp đảo. QuaRot dùng phép xoay ngẫu nhiên, còn SpinQuant học phép xoay.
- **Bù sai số làm tròn.** Với trọng số 4 bit, các phương pháp như GPTQ làm tròn trọng số từng cột một, và điều chỉnh các trọng số chưa làm tròn để triệt tiêu sai số mà mỗi lần làm tròn gây ra trên các activation hiệu chuẩn. AWQ thì phóng to vài kênh trọng số gặp activation lớn trước khi làm tròn.

Hình 3 minh họa cách khắc phục đầu tiên: LLM.int8() tách một phép nhân ma trận thành một phần int8 và một phần fp16 nhỏ.

<figure class="nb-fig">
<img src="/assets/img/notebook/quantization-llm-int8.svg" alt="Sơ đồ LLM.int8(). Một đầu vào fp16 X có hai cột outlier tô vàng và một ma trận trọng số W có hai hàng tương ứng tô vàng được tách thành hai nhánh. Nhánh trên, lượng tử hóa 8 bit theo vector, lấy các cột bình thường, tìm hằng số absmax cho mỗi hàng của X và mỗi cột của W, lượng tử hóa sang int8, thực hiện matmul int8 ra int32, rồi giải lượng tử. Nhánh dưới, phân tách 16 bit, lấy các cột outlier của X và các hàng của W rồi nhân chúng bằng fp16. Hai đầu ra fp16 được cộng lại." width="680" loading="lazy">
<figcaption>Hình 3. LLM.int8() trên một phép nhân ma trận nhỏ XW. Các cột của X chứa outlier (vàng, các giá trị như 45 và −83) và các hàng tương ứng của W được tách ra và nhân bằng fp16 (dưới). Các giá trị bình thường còn lại (xanh dương) được lượng tử hóa với một hệ số absmax cho mỗi hàng của X (C<sub>x</sub>) và mỗi cột của W (C<sub>w</sub>), nhân bằng int8 và cộng dồn bằng int32, rồi nhân với hệ số tỉ lệ C<sub>x</sub> ⊗ C<sub>w</sub> / 127² (trên). Tổng của hai phần là đầu ra; vì outlier chỉ nằm ở vài kênh, gần như toàn bộ công việc vẫn ở int8.
<span class="nb-credit">Nguồn: Dettmers et al. (2022), <a href="https://arxiv.org/abs/2208.07339">LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale</a>, Fig. 2. CC BY 4.0.</span></figcaption>
</figure>

## Một mô hình 7B ở 16, 8 và 4 bit {#a-7b-model-in-16-8-and-4-bits}
Bộ nhớ cho trọng số của một mô hình 7B tham số:

| định dạng | bit mỗi trọng số | trọng số |
|---|---|---|
| bf16 | 16 | 14 GB |
| int8 | 8 | 7 GB |
| int4, nhóm 128, hệ số fp16 | 4.125 | 3.6 GB |
| NVFP4 | 4.5 | 3.9 GB |

Với batch size 1, mỗi token sinh ra phải đọc mọi trọng số một lần. Trên A100 80GB với băng thông bộ nhớ khoảng 2.0 TB/s, việc đó tốn ít nhất $$14 \text{ GB} / 2.0 \text{ TB/s} = 7$$ ms mỗi token ở bf16, nhưng chỉ khoảng $$1.8$$ ms ở 4 bit, tức nhanh hơn tới ~4 lần, chưa kể [[KV Cache]].

Lượng tử hóa [[KV Cache]] (key và value ở int8 hoặc fp8) thu nhỏ thứ ngốn bộ nhớ lớn còn lại khi phục vụ với context dài.

## Lượng tử hóa sau huấn luyện hay huấn luyện có tính đến lượng tử hóa {#post-training-quantization-or-quantization-aware-training}
*Lượng tử hóa sau huấn luyện* (post-training quantization, PTQ) lượng tử hóa một mô hình đã huấn luyện xong, thường dùng một tập hiệu chuẩn nhỏ để chọn khoảng giá trị. Cách này rẻ và là cách phần lớn các LLM mở được lượng tử hóa. *Huấn luyện có tính đến lượng tử hóa* (quantization-aware training, QAT) mô phỏng phép làm tròn trong forward pass ngay trong lúc huấn luyện (gradient được cho đi thẳng qua phép làm tròn), nhờ đó mô hình học được những trọng số chịu được việc làm tròn. Cách này tốn thêm một lượt huấn luyện nhưng cho kết quả tốt hơn ở số bit rất thấp. Một số mô hình mở nay được phát hành sau khi đã huấn luyện theo cách này, với phần lớn trọng số ở 4 bit: gpt-oss dùng MXFP4, Kimi K2 Thinking dùng int4.

Dù dùng phương pháp nào, đừng chỉ đánh giá bằng perplexity. Perplexity chỉ thay đổi chút ít vẫn có thể che giấu những sụt giảm lớn hơn ở các tác vụ suy luận, toán hoặc context dài; hãy đánh giá trên chính những gì bạn quan tâm.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Lượng tử hóa các trọng số $$(0.23,\ -0.7,\ 0.06)$$ xuống int4 theo absmax đối xứng. Tính $$s$$, $$q$$ và $$\hat{x}$$.</summary>

int4 dùng các mức $$-7 \dots 7$$, nên $$s = 0.7 / 7 = 0.1$$. Khi đó $$x/s = (2.3,\ -7,\ 0.6)$$ được làm tròn thành $$q = (2,\ -7,\ 1)$$, và $$\hat{x} = (0.2,\ -0.7,\ 0.1)$$. Các sai số $$(0.03,\ 0,\ -0.04)$$ đều nằm trong $$s/2 = 0.05$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình 13B được lưu ở int4 với một scale fp16 cho mỗi 128 trọng số. Trọng số nặng bao nhiêu, và trần tốc độ token với batch size 1 trên A100 (2.0 TB/s) là bao nhiêu?</summary>

Với 4.125 bit mỗi trọng số, $$13 \times 10^9 \times 4.125 / 8 \approx 6.7$$ GB. Đọc chỗ đó một lần cho mỗi token mất khoảng $$6.7 / 2000$$ s $$\approx 3.4$$ ms, tức trần gần 300 token/s, so với khoảng 77 token/s của mô hình bf16 nặng 26 GB (chưa tính KV cache).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao dùng một scale cho mỗi kênh đầu ra (mỗi hàng của $$W$$) gần như không tốn gì trong phép nhân ma trận, còn một scale cho mỗi kênh đầu vào thì không như vậy?</summary>

Trong $$y_j = \sum_i W_{ji} x_i$$, mọi số hạng của tổng ứng với đầu ra $$j$$ đều dùng chung scale của hàng $$s_j$$, nên nó đưa được ra ngoài: chỉ một phép nhân sau tích vô hướng số nguyên. Scale theo kênh đầu vào thì khác nhau giữa các số hạng bên trong tổng, nên không đưa ra ngoài được, và mỗi tích sẽ phải nhân lại scale riêng ([Độ mịn](#granularity)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một nhóm lượng tử hóa mô hình theo W4A16 (trọng số int4, activation bf16) và mong prefill cùng phục vụ batch lớn sẽ nhanh lên khoảng 4 lần. Vì sao họ sẽ thất vọng?</summary>

Lượng tử hóa chỉ trọng số sẽ giải lượng tử trọng số về bf16 ngay trên chip rồi nhân ma trận bằng bf16, nên số FLOP không đổi; chỉ số byte đọc từ HBM là giảm. Điều đó có ích cho decode memory-bound ở batch nhỏ. Prefill và batch lớn thì compute-bound, ở đó bước giải lượng tử là việc thêm và lợi ích mờ dần; muốn tăng tốc chúng thì activation cũng phải ở độ chính xác thấp, ví dụ W8A8 trên Tensor Core số nguyên hoặc fp8 ([Chỉ lượng tử hóa trọng số, hay cả trọng số lẫn activation](#weight-only-versus-weights-and-activations)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">SmoothQuant chia một số kênh activation cho các hệ số lớn $$c_i$$ trước khi lượng tử hóa. Vì sao đầu ra của mô hình không đổi, và vì sao cách này giúp int8 dùng được?</summary>

Các hàng tương ứng của $$W$$ được nhân với đúng các $$c_i$$ đó, và $$XW = \big(X \operatorname{diag}(c)^{-1}\big)\big(\operatorname{diag}(c)\, W\big)$$ một cách chính xác. Các kênh outlier của activation nhỏ lại, nên scale theo token không còn phải giãn ra để phủ chúng, còn trọng số, được lượng tử hóa với scale theo kênh, dễ dàng gánh các giá trị lớn hơn.

</details>

## Tìm hiểu thêm {#learn-more}
- [LLM.int8() (Dettmers et al.)](https://arxiv.org/abs/2208.07339): giải thích rõ ràng lượng tử hóa absmax/zero-point, và vì sao các đặc trưng outlier làm hỏng int8 thông thường trong các Transformer lớn.
- [Efficiently Scaling Transformer Inference (Pope et al.)](https://arxiv.org/abs/2211.05102): vì sao suy luận bị giới hạn bởi bộ nhớ, và trọng số int8 thay đổi sự đánh đổi giữa độ trễ và chi phí như thế nào.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): chương về suy luận, với các phép tính cho bước giải mã bị giới hạn bởi bộ nhớ và tác dụng của trọng số nhỏ hơn.
