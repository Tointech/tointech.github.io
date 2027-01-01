---
title: Floating-Point Numbers
subtitle: "Số dấu phẩy động"
updated: 2027-01-01
order: 1
tags: [numerics, hardware]
aliases: [Floating Point, fp32, bf16, fp16]
---

> **Vì sao quan trọng?** Mọi trọng số, activation và gradient trong mạng nơ-ron đều là số dấu phẩy động (floating-point), và định dạng bạn chọn quyết định mô hình chiếm bao nhiêu bộ nhớ, GPU chạy nhanh đến đâu, và liệu quá trình huấn luyện có phân kỳ hay không. Hiểu fp32, fp16, bf16 và fp8 biểu diễn được gì và không biểu diễn được gì sẽ giải thích vì sao LLM được huấn luyện bằng bf16, vì sao fp16 cần loss scaling, và vì sao một số bước cập nhật nhỏ bị mất.

**Cần biết trước:** [[Neural Networks]] · [[Gradient Descent]] · [[Momentum and Adam]]<br>**Đọc tiếp:** [[Numerical Stability]] · [[Mixed-Precision Training]] · [[Quantization]] · [[Tensor Cores]]
{: .nb-path}

## Ký hiệu khoa học trong hệ cơ số 2 {#scientific-notation-in-base-2}

Một số float thực chất là **cách viết khoa học trong hệ cơ số 2, với số chữ số cố định**. Giống như $$6.25 = 6.25 \times 10^0$$, trong hệ nhị phân ta có $$6.25 = 110.01_2 = 1.1001_2 \times 2^2$$. Máy tính lưu ba thứ:

- **dấu** (+ hoặc −),
- **số mũ** (exponent, ở đây là 2): cho biết *dấu phẩy "trôi" đến đâu*, và quyết định **phạm vi** (một số có thể lớn hay nhỏ đến mức nào),
- **phần định trị** (mantissa, ở đây là $$1001$$, các chữ số sau chữ số 1 đứng đầu): các chữ số có nghĩa, quyết định **độ chính xác**.

Vì số chữ số có nghĩa là cố định, sai số *tương đối* của số float gần như không đổi: các số float dày đặc gần 0 và thưa dần khi số lớn lên. Giữa 1 và 2 có đúng bằng ấy số float như giữa 1024 và 2048.

## Dấu, số mũ và mantissa {#sign-exponent-and-mantissa}

Lấy lại $$6.25 = 1.1001_2 \times 2^2$$ và lưu nó bằng fp16, định dạng có 16 bit: 1 bit cho dấu, 5 bit cho số mũ và 10 bit cho mantissa.

1. **Dấu.** Số này dương nên bit dấu là 0. Bit 1 nghĩa là số âm.
2. **Số mũ.** Ở đây số mũ là 2, nhưng nhiều số khác cần số mũ âm, mà 5 bit chỉ lưu được các số nguyên từ 0 đến 31. Vì vậy định dạng cộng thêm một số cố định, gọi là **độ lệch (bias)**, trước khi lưu. Với fp16, độ lệch là 15, nên trường số mũ chứa $$2 + 15 = 17$$.
3. **Mantissa.** Mọi số nhị phân khác 0 đều bắt đầu bằng chữ số 1, nên chữ số 1 đứng đầu đó không cần lưu: nó là bit **ẩn** (implicit hay hidden bit). Ta chỉ lưu các chữ số sau dấu phẩy, thêm số 0 cho đủ 10 bit: $$1001000000_2 = 576$$. Tính theo phân số, chúng có giá trị $$576 / 2^{10} = 0.5625$$.

Đọc ngược lại, ta được $$(1 + 0.5625) \times 2^{17 - 15} = 6.25$$.

Công thức tổng quát làm đúng như vậy. Gọi $$s$$ là bit dấu, $$E$$ là $$k$$ bit số mũ đọc như một số nguyên, và $$f$$ là $$p$$ bit mantissa đọc như một số nguyên. Một số float **chuẩn** (normal) có giá trị

$$
x = (-1)^s \times \left(1 + \frac{f}{2^{p}}\right) \times 2^{E - \text{bias}}, \qquad \text{bias} = 2^{k-1} - 1 .
$$

Số chuẩn là loại thông thường; [số 0 và vài loại khác](#zero-subnormals-infinity-and-nan) có quy tắc riêng. Vì chữ số 1 đứng đầu không phải lưu, một số float có $$p+1$$ bit độ chính xác mà chỉ tốn $$p$$ bit.

<figure class="nb-fig">
<svg viewBox="0 0 630 335" width="630" role="img" aria-label="Bố cục bit của fp32, fp16, bf16 và hai định dạng fp8">
<text class="tb" x="4" y="40">fp32</text>
<rect class="f2" fill-opacity="0.35" x="60" y="24" width="16" height="22"/>
<text class="ts tc" x="68.0" y="59">1</text>
<rect class="f3" fill-opacity="0.35" x="76" y="24" width="128" height="22"/>
<text class="ts tc" x="140.0" y="59">mũ 8</text>
<rect class="f1" fill-opacity="0.35" x="204" y="24" width="368" height="22"/>
<text class="ts tc" x="388.0" y="59">mantissa 23</text>
<path class="ax thin" stroke-opacity="0.3" d="M76,24v22 M92,24v22 M108,24v22 M124,24v22 M140,24v22 M156,24v22 M172,24v22 M188,24v22 M204,24v22 M220,24v22 M236,24v22 M252,24v22 M268,24v22 M284,24v22 M300,24v22 M316,24v22 M332,24v22 M348,24v22 M364,24v22 M380,24v22 M396,24v22 M412,24v22 M428,24v22 M444,24v22 M460,24v22 M476,24v22 M492,24v22 M508,24v22 M524,24v22 M540,24v22 M556,24v22"/>
<rect class="ax" x="60" y="24" width="512" height="22"/>
<text class="ts" x="60" y="74">phạm vi ±3.4×10³⁸ · ε = 2⁻²³ ≈ 1.2×10⁻⁷ (~7 chữ số)</text>
<text class="tb" x="4" y="122">fp16</text>
<rect class="f2" fill-opacity="0.35" x="60" y="106" width="16" height="22"/>
<text class="ts tc" x="68.0" y="141">1</text>
<rect class="f3" fill-opacity="0.35" x="76" y="106" width="80" height="22"/>
<text class="ts tc" x="116.0" y="141">mũ 5</text>
<rect class="f1" fill-opacity="0.35" x="156" y="106" width="160" height="22"/>
<text class="ts tc" x="236.0" y="141">mantissa 10</text>
<path class="ax thin" stroke-opacity="0.3" d="M76,106v22 M92,106v22 M108,106v22 M124,106v22 M140,106v22 M156,106v22 M172,106v22 M188,106v22 M204,106v22 M220,106v22 M236,106v22 M252,106v22 M268,106v22 M284,106v22 M300,106v22"/>
<rect class="ax" x="60" y="106" width="256" height="22"/>
<text class="ts" x="328" y="122">phạm vi ±65,504 · ε = 2⁻¹⁰ ≈ 9.8×10⁻⁴ (~3 chữ số)</text>
<text class="tb" x="4" y="178">bf16</text>
<rect class="f2" fill-opacity="0.35" x="60" y="162" width="16" height="22"/>
<text class="ts tc" x="68.0" y="197">1</text>
<rect class="f3" fill-opacity="0.35" x="76" y="162" width="128" height="22"/>
<text class="ts tc" x="140.0" y="197">mũ 8</text>
<rect class="f1" fill-opacity="0.35" x="204" y="162" width="112" height="22"/>
<text class="ts tc" x="260.0" y="197">mantissa 7</text>
<path class="ax thin" stroke-opacity="0.3" d="M76,162v22 M92,162v22 M108,162v22 M124,162v22 M140,162v22 M156,162v22 M172,162v22 M188,162v22 M204,162v22 M220,162v22 M236,162v22 M252,162v22 M268,162v22 M284,162v22 M300,162v22"/>
<rect class="ax" x="60" y="162" width="256" height="22"/>
<text class="ts" x="328" y="178">phạm vi ±3.4×10³⁸ · ε = 2⁻⁷ ≈ 7.8×10⁻³ (~2 chữ số)</text>
<text class="tb" x="4" y="234">fp8</text>
<text class="ts" x="4" y="248">E4M3</text>
<rect class="f2" fill-opacity="0.35" x="60" y="218" width="16" height="22"/>
<text class="ts tc" x="68.0" y="253">1</text>
<rect class="f3" fill-opacity="0.35" x="76" y="218" width="64" height="22"/>
<text class="ts tc" x="108.0" y="253">mũ 4</text>
<rect class="f1" fill-opacity="0.35" x="140" y="218" width="48" height="22"/>
<text class="ts tc" x="164.0" y="253">3</text>
<path class="ax thin" stroke-opacity="0.3" d="M76,218v22 M92,218v22 M108,218v22 M124,218v22 M140,218v22 M156,218v22 M172,218v22"/>
<rect class="ax" x="60" y="218" width="128" height="22"/>
<text class="ts" x="200" y="234">phạm vi ±448 · ε = 2⁻³ = 0.125</text>
<text class="tb" x="4" y="290">fp8</text>
<text class="ts" x="4" y="304">E5M2</text>
<rect class="f2" fill-opacity="0.35" x="60" y="274" width="16" height="22"/>
<text class="ts tc" x="68.0" y="309">1</text>
<rect class="f3" fill-opacity="0.35" x="76" y="274" width="80" height="22"/>
<text class="ts tc" x="116.0" y="309">mũ 5</text>
<rect class="f1" fill-opacity="0.35" x="156" y="274" width="32" height="22"/>
<text class="ts tc" x="172.0" y="309">2</text>
<path class="ax thin" stroke-opacity="0.3" d="M76,274v22 M92,274v22 M108,274v22 M124,274v22 M140,274v22 M156,274v22 M172,274v22"/>
<rect class="ax" x="60" y="274" width="128" height="22"/>
<text class="ts" x="200" y="290">phạm vi ±57,344 · ε = 2⁻² = 0.25</text>
<rect class="f2" fill-opacity="0.35" x="60" y="4" width="10" height="10"/>
<text class="ts" x="74" y="13">dấu</text>
<rect class="f3" fill-opacity="0.35" x="110" y="4" width="10" height="10"/>
<text class="ts" x="124" y="13">số mũ (định phạm vi)</text>
<rect class="f1" fill-opacity="0.35" x="270" y="4" width="10" height="10"/>
<text class="ts" x="284" y="13">mantissa (định độ chính xác)</text>
</svg>
<figcaption>Hình 1. Bố cục bit, mỗi ô là một bit. bf16 giữ nguyên 8 bit số mũ của fp32 (nên có cùng phạm vi) nhưng chỉ có 7 bit mantissa; fp16 thì hy sinh phạm vi để lấy độ chính xác. fp8 có hai biến thể: E4M3 (chính xác hơn, dùng cho trọng số và activation) và E5M2 (phạm vi rộng hơn, dùng cho gradient).</figcaption>
</figure>

### Giải mã một số float từng bit {#decoding-a-float-bit-by-bit}

Lấy dãy bit fp16 `0 10010 1001000000` ($$k = 5$$, $$p = 10$$, bias $$= 2^4 - 1 = 15$$):

1. Bit dấu là 0: số dương.
2. Trường số mũ $$10010_2 = 18$$. Trừ đi bias: $$18 - 15 = 3$$.
3. Trường mantissa $$1001000000_2 = 576$$. Thêm lại bit 1 ẩn: $$1 + 576/1024 = 1.5625$$.
4. Nhân lại: $$x = +1.5625 \times 2^3 = 12.5$$.

Các bước này áp dụng cho mọi định dạng; chỉ có $$k$$, $$p$$ và bias thay đổi. bf16 đặc biệt ở một điểm: nó chính là **16 bit cao của một số fp32** (1 bit dấu, 8 bit số mũ, 7 bit mantissa đầu tiên). Ví dụ, π ở fp32 là `0x40490FDB` còn π ở bf16 là `0x4049`, giải mã ra 3.140625. Vì vậy chuyển fp32 sang bf16 chỉ đơn giản là làm tròn bỏ 16 bit thấp, và bf16 thừa hưởng nguyên vẹn phạm vi của fp32.

### Tính tay: mã hóa −6.25 {#encoding-625-by-hand}

Đi theo chiều ngược lại, ta viết độ lớn dưới dạng ký hiệu khoa học cơ số 2: $$6.25 = 1.5625 \times 2^2$$ và $$0.5625 = 0.1001_2$$. Vậy: bit dấu là 1; số mũ $$2 + 127 = 129 = 10000001_2$$; mantissa là $$1001$$ theo sau bởi 19 số 0. 32 bit thu được là `1 10000001 10010000000000000000000` = `0xC0C80000`.

<figure class="nb-fig">
<div class="nb-widget" data-widget="float-bits" data-config='{"format":"fp32","value":-6.25}'></div>
<figcaption>Thử xem: các bit của −6.25 ở fp32, đúng như đã tính ở trên. Gõ 0.1 để thấy sai số làm tròn được bàn ở phần sau, chuyển định dạng sang bf16 rồi gõ 257 hoặc 1.001, hoặc gõ 1e-8 ở fp16. Bấm vào bất kỳ bit nào để lật nó: các bit số mũ làm giá trị nhảy theo lũy thừa của 2, còn bit mantissa cuối cùng chỉ dịch giá trị đi đúng một khoảng cách giữa hai số float liền kề.</figcaption>
</figure>

### Vì sao số mũ có độ lệch (bias) {#why-the-exponent-is-biased}

Số mũ có thể âm, nhưng nó được lưu thành một trường không dấu cộng thêm một độ lệch (bias), thay vì dùng mã bù hai. Có hai lý do:

- Khi số mũ nằm ở các bit cao và được lưu theo cách này, số float dương nào lớn hơn thì cũng có dãy bit lớn hơn, nên phần cứng có thể so sánh float gần giống như so sánh số nguyên.
- Hai giá trị trường ở hai đầu được dành riêng (xem mục sau), và bias chia phần còn lại gần như đều nhau giữa số lớn và số nhỏ. Với fp16, $$E$$ chạy từ 1 đến 30, nên số mũ chạy từ $$1 - 15 = -14$$ đến $$30 - 15 = 15$$.

Từ đó ta có phạm vi. Giá trị fp16 lớn nhất dùng $$E = 30$$ và bật hết các bit mantissa:

$$
x_{\max} = (2 - 2^{-10}) \times 2^{15} = 65{,}504 ,
$$

nhỏ hơn một chút so với $$2^{\text{bias}+1} = 2^{16}$$. Giá trị chuẩn nhỏ nhất dùng $$E = 1$$ và $$f = 0$$: $$2^{1 - \text{bias}} = 2^{-14} \approx 6.1 \times 10^{-5}$$.

### Số 0, số dưới chuẩn, vô cực và NaN {#zero-subnormals-infinity-and-nan}

Công thức ở trên luôn đặt một chữ số 1 trước dấu phẩy, nên nó không bao giờ cho ra đúng số 0, và cũng không biểu diễn được vô cực. Vì vậy hai giá trị của trường số mũ được tách khỏi cách dùng thông thường và mang ý nghĩa riêng:

- **$$E$$ toàn bit 1** biểu diễn $$\pm\infty$$ (khi $$f = 0$$) và NaN (khi $$f \ne 0$$). Tràn số (overflow) cho ra `inf`; các kết quả không xác định như $$\infty - \infty$$ hay $$0/0$$ cho ra NaN.
- **$$E$$ toàn bit 0** biểu diễn số 0 (khi $$f = 0$$) và các **số dưới chuẩn** (subnormal, khi $$f \ne 0$$).

**Vì sao cần số dưới chuẩn.** Trong fp16, số chuẩn nhỏ nhất là $$2^{-14}$$, và số kế tiếp chỉ cao hơn nó $$2^{-24}$$. Nếu giữa 0 và $$2^{-14}$$ không có gì, bước nhảy xuống 0 sẽ lớn gấp nghìn lần các bước ngay phía trên. Khi đó hai số khác nhau ở gần $$2^{-14}$$ có thể có hiệu bị lưu thành 0.

**Chúng hoạt động thế nào.** Với số dưới chuẩn, bit ẩn là 0 thay vì 1, và số mũ bị giữ cố định ở giá trị nhỏ nhất:

$$
x = (-1)^s \times \frac{f}{2^{p}} \times 2^{1 - \text{bias}} .
$$

Cho $$f = 1, 2, 3, \ldots$$ ta được các giá trị cách đều nhau, lấp đầy khoảng trống phía trên 0. Chúng cách nhau $$2^{1-\text{bias}-p}$$, với fp16 là $$2^{-24} \approx 6.0 \times 10^{-8}$$.

**Cái giá phải trả.** Số dưới chuẩn có ít bit có nghĩa hơn (các số 0 đứng đầu trong $$f$$ làm phí độ chính xác), và một số chế độ phần cứng ép chúng về 0 để chạy nhanh hơn.

Các định dạng fp8 không theo hẳn những quy tắc này. E4M3 không có vô cực và chỉ có một dãy bit NaN cho mỗi dấu, nên nó dùng cả giá trị số mũ cao nhất cho các số bình thường. Giá trị lớn nhất của nó là $$1.75 \times 2^{8} = 448$$, chứ không phải $$(2 - 2^{-3}) \times 2^{7} = 240$$ như khi áp dụng quy tắc ở trên. E5M2 thì theo đúng quy ước IEEE: $$1.75 \times 2^{15} = 57{,}344$$.

**Phạm vi hẹp của fp16 trong thực tế.** $$300 \times 300 = 90{,}000 > 65{,}504$$ bị tràn thành `inf`. Ở đầu kia, số dưới chuẩn nhỏ nhất của fp16 là $$2^{-24} \approx 6.0 \times 10^{-8}$$, nên một gradient bằng $$10^{-8}$$, hay giá trị mặc định $$\epsilon = 10^{-8}$$ của Adam, đều bị làm tròn thành 0.

## Khoảng cách giữa các số float {#the-gap-between-floats}

Vì mantissa có số bit cố định, mỗi lũy thừa của 2 mở ra một khối mới có cùng số lượng giá trị cách đều nhau: khoảng cách **tuyệt đối** tăng gấp đôi sau mỗi lũy thừa của 2, còn khoảng cách **tương đối** giữ ở mức khoảng $$\varepsilon$$. Gần 0, các số dưới chuẩn thế chỗ và khoảng cách ngừng co lại.

<figure class="nb-fig">
<div class="nb-widget" data-widget="number-line" data-config='{"formats":["bf16","fp16"],"around":256}'></div>
<figcaption>Thử xem: mỗi vạch là một số mà định dạng lưu được, trong một cửa sổ quanh 256. Bên trái 256, bf16 có khoảng cách 1, bên phải là 2; fp16 có nhiều giá trị hơn 8 lần ở mọi nơi. Kéo độ lớn lên gần 65,504 thì fp16 hết phạm vi trong khi bf16 vẫn tiếp tục; kéo xuống dưới 2⁻¹⁴ thì khoảng cách của fp16 ngừng co lại (số dưới chuẩn). Chọn fp8 E5M2 và E4M3 quanh 1–8 để thấy các khối chỉ có 4 hoặc 8 giá trị.</figcaption>
</figure>

### Machine epsilon và sai số làm tròn {#machine-epsilon-and-the-rounding-error}

Khi lưu một số, ta dịch nó về số float gần nhất. Nó có thể bị dịch đi bao xa? Đây là bf16, với $$p = 7$$ bit mantissa, ở ba vị trí:

| Bắt đầu từ | Khoảng cách tới số float kế tiếp | Sai số làm tròn lớn nhất (nửa khoảng cách) | Sai số so với chính số đó |
| --- | --- | --- | --- |
| 1 | 1/128 ≈ 0.0078 | 0.0039 | 0.39% |
| 8 | 8/128 = 0.0625 | 0.031 | 0.39% |
| 1,024 | 1,024/128 = 8 | 4 | 0.39% |

Số càng lớn thì khoảng cách càng lớn, nên sai số tăng theo độ lớn của số. Nhưng tính theo tỉ lệ so với chính số đó thì sai số giữ nguyên.

**Tổng quát**, xét các số float nằm giữa $$2^e$$ và $$2^{e+1}$$, một đoạn gọi là "binade". Số mũ cố định và mantissa nhận đủ $$2^p$$ giá trị, nên có $$2^p$$ số float cách đều nhau với khoảng cách

$$
\text{gap} = \frac{2^{e+1} - 2^e}{2^p} = 2^{e} \cdot 2^{-p} .
$$

Với $$e = 0$$, đây là khoảng cách giữa 1 và số float kế tiếp, gọi là **machine epsilon** $$\varepsilon = 2^{-p}$$.

Làm tròn về số float gần nhất (cách mặc định; khi cách đều hai bên thì chọn số float có bit cuối bằng 0) dịch một số thực $$x$$ trong binade này đi tối đa nửa khoảng cách. Vì $$\lvert x \rvert \ge 2^e$$, sai số tương đối là

$$
\frac{\lvert x - \mathrm{fl}(x) \rvert}{\lvert x \rvert} \le \frac{2^{e} \cdot 2^{-p-1}}{2^e} = 2^{-p-1} = \frac{\varepsilon}{2} .
$$

Cận này không phụ thuộc vào $$e$$: mọi số float đều mang cùng một độ chính xác *tương đối*, bất kể lớn hay nhỏ. Từ đó có hai hệ quả, được dùng xuyên suốt chương này:

- Mỗi phép toán số học hoạt động như kết quả chính xác nhân với $$(1 + \delta)$$, với $$\lvert \delta \rvert \le \varepsilon/2$$. [[Numerical Stability]] dùng mô hình này để xem sai số tích lũy ra sao.
- $$1 + \delta$$ bị làm tròn về đúng 1 khi $$\delta < \varepsilon/2$$. Các bước cập nhật nhỏ hơn nhiều so với trọng số mà chúng được cộng vào sẽ biến mất (xem các mục sau).

$$p + 1$$ bit tương đương $$(p+1) \log_{10} 2$$ chữ số thập phân: khoảng 7.2 với fp32, 3.3 với fp16 và 2.4 với bf16.

### Những số không lưu được chính xác {#numbers-that-cannot-be-stored-exactly}

Trong hệ nhị phân, $$0.1 = 0.0001100110011\ldots_2$$ lặp lại mãi mãi, nên nó bị làm tròn: fp32 lưu $$0.100000001490116\ldots$$ còn fp64 lưu $$0.1000000000000000055511\ldots$$ Đó là lý do trong Python (fp64), `0.1 + 0.2` cho ra `0.30000000000000004` và `0.1 + 0.2 == 0.3` là `False`. Đừng bao giờ so sánh float bằng `==`; hãy so sánh với một dung sai, ví dụ $$\lvert a - b \rvert \le 10^{-6} \max(\lvert a \rvert, \lvert b \rvert)$$.

π cũng chẳng khá hơn: fp32 lưu $$3.1415927$$; fp16 và bf16 đều lưu $$3.140625$$. Số nguyên chỉ chính xác trong fp32 tới $$2^{24} = 16{,}777{,}216$$ (nên $$16{,}777{,}217$$ thành $$16{,}777{,}216$$), và trong bf16 chỉ tới 256 (nên 257 thành 256).

### Cập nhật bị mất và phép cộng không kết hợp {#lost-updates-and-non-associative-sums}

Một trọng số $$w = 1.0$$ nhận một bước cập nhật $$0.001$$. Ở bf16, khoảng cách ngay trên 1 là $$\varepsilon = 2^{-7} = 0.0078125$$, mà $$0.001 < \varepsilon/2 = 0.0039$$, nên $$1.0 + 0.001$$ bị làm tròn về đúng $$1.0$$: bước cập nhật biến mất. Ở fp32, cùng phép cộng đó cho $$1.001$$. Đây là lý do [[Mixed-Precision Training]] giữ một bản sao chính (master copy) của trọng số ở fp32.

Làm tròn sau mỗi phép toán còn phá vỡ các luật đại số. Phép cộng float không có tính kết hợp: ở fp32, $$(10^8 + 1) - 10^8 = 0$$ nhưng $$(10^8 - 10^8) + 1 = 1$$ (khoảng cách giữa các số float gần $$10^8$$ là 8). Vì vậy trên GPU, cộng dồn (reduction) theo thứ tự khác nhau sẽ cho kết quả hơi khác nhau giữa các lần chạy.

Hình 2 cho thấy các hiệu ứng làm tròn này cộng dồn lại thành gì sau rất nhiều phép toán.

<figure class="nb-fig">
<img src="/assets/img/notebook/floating-point-rounding-at-work.png" alt="Ba khung. a: đồ thị log-log của tổng khi cộng dồn 0.01, theo số lần cộng; tổng fp32 bám theo đường chính xác tới khoảng 10,000, tổng fp16 đi ngang ở 32 sau 2,798 lần cộng, tổng bf16 đi ngang ở 4 sau 350 lần cộng. b: sai số của tích vô hướng giữa các đầu vào bf16 theo độ dài từ 16 đến 16,384 trên trục log; với bộ tích lũy bf16 sai số tăng từ 0.5 lên 9 phần trăm, với fp16 từ 0.06 lên 1.1 phần trăm, với fp32 nằm trong khoảng 1e-8 đến 1.3e-6. c: loss huấn luyện vượt mức tối ưu trên thang log qua 3000 bước gradient của hồi quy tuyến tính trên dữ liệu chim cánh cụt; trọng số fp32 giảm xuống dưới 1e-8, tính toán bf16 với trọng số chính fp32 chững lại gần 2e-6, còn trọng số lưu ở bf16 ngừng cải thiện sau khoảng 200 bước ở mức 0.17." loading="lazy">
<figcaption>Hình 2. Tác động của làm tròn sau rất nhiều phép toán. (a) Cộng 0.01 hết lần này đến lần khác: bf16 mắc kẹt ở 4 và fp16 ở 32, nơi 0.01 nhỏ hơn một nửa khoảng cách giữa các số float; fp32 vẫn tiếp tục nhưng bị trôi. (b) Sai số của các tích vô hướng dài giữa các vector bf16, theo định dạng của tổng cộng dồn: tới 8.8% với bf16, gần như không có với fp32. (c) Huấn luyện với trọng số bf16 dừng quá sớm, vì các bước cập nhật nhỏ bị làm tròn mất; giữ một bản sao chính ở fp32 sẽ khắc phục được. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu (c): Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Chọn giữa phạm vi và độ chính xác {#choosing-between-range-and-precision}

Các định dạng dùng trong deep learning, đặt cạnh nhau:

| định dạng | số bit (dấu/mũ/mantissa) | giá trị lớn nhất | số chuẩn nhỏ nhất | $$\varepsilon$$ | bộ nhớ cho 7B tham số |
|---|---|---|---|---|---|
| fp32 | 1/8/23 | $$\approx 3.4 \times 10^{38}$$ | $$\approx 1.2 \times 10^{-38}$$ | $$2^{-23} \approx 1.2 \times 10^{-7}$$ | 28 GB |
| fp16 | 1/5/10 | 65,504 | $$\approx 6.1 \times 10^{-5}$$ | $$2^{-10} \approx 9.8 \times 10^{-4}$$ | 14 GB |
| bf16 | 1/8/7 | $$\approx 3.4 \times 10^{38}$$ | $$\approx 1.2 \times 10^{-38}$$ | $$2^{-7} \approx 7.8 \times 10^{-3}$$ | 14 GB |
| fp8 E4M3 | 1/4/3 | 448 | $$2^{-6}$$ | $$2^{-3}$$ | 7 GB |
| fp8 E5M2 | 1/5/2 | 57,344 | $$2^{-14}$$ | $$2^{-2}$$ | 7 GB |

Bảng này cho thấy sự đánh đổi. fp16 và bf16 đều có 16 bit, nhưng chia chúng theo cách khác nhau. Chuyển 3 bit từ mantissa sang số mũ (từ fp16 sang bf16) nâng giá trị lớn nhất từ 65,504 lên $$3.4 \times 10^{38}$$, đổi lại khoảng cách giữa các số thô hơn $$2^3 = 8$$ lần.

Với huấn luyện, đây là lựa chọn đúng. Activation và gradient trải dài qua nhiều bậc độ lớn, và chỉ một giá trị nằm ngoài phạm vi cũng thành `inf` hoặc 0, đủ để làm hỏng cả lượt huấn luyện. Ngược lại, độ chính xác thô chỉ thêm vào một lượng nhiễu làm tròn nhỏ hơn rất nhiều so với nhiễu của [[Stochastic Gradient Descent|stochastic gradient]]. Những chỗ mà độ chính xác thực sự quan trọng, tức các tổng dài và bước cập nhật trọng số, được giữ ở fp32 ([[Mixed-Precision Training]]).

Các GPU gần đây còn đi thêm một bước và nhân cả số dấu phẩy động 4 bit: 1 bit dấu, 2 bit số mũ và 1 bit mantissa, không dành mã nào cho vô cực hay NaN. Các độ lớn biểu diễn được chỉ gồm 0, 0.5, 1, 1.5, 2, 3, 4 và 6, nên những định dạng này cần một hệ số tỉ lệ riêng cho mỗi khối 16 hoặc 32 giá trị ([[Quantization#MXFP4 and NVFP4|MXFP4 và NVFP4]]).

## Các định dạng có ý nghĩa gì cho huấn luyện và phục vụ mô hình {#what-the-formats-mean-for-training-and-serving}

- [[Mixed-Precision Training]] tính toán ở bf16/fp16 nhưng giữ trọng số chính ở fp32 (xem phần cập nhật bị mất ở trên), và với fp16 thì nhân loss lên (loss scaling) để các gradient nhỏ không bị tràn dưới (underflow) (xem phạm vi của fp16 ở trên).
- [[Numerical Stability]]: $$e^{x}$$ đã tràn fp32 ngay khi $$x > 88.7$$, nên softmax và cross-entropy cần đến mẹo log-sum-exp.
- [[How a GPU Works#Tensor Cores|Tensor Core]] nhân các đầu vào bf16/fp16/fp8 nhưng cộng dồn tổng ở fp32, vì cộng hàng nghìn tích ở bf16 sẽ làm mất phần lớn chữ số.
- [[FLOPs and Memory of a Transformer]]: số byte mỗi tham số (4, 2 hoặc 1) trực tiếp quyết định một mô hình cần bao nhiêu GPU; trạng thái của [[Momentum and Adam|Adam]] thường được giữ ở fp32.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Mã hóa 0.75 ở bf16: cho biết bit dấu, trường số mũ, trường mantissa, và 16 bit viết ở hệ hex.</summary>

$$0.75 = 1.1_2 \times 2^{-1}$$, nên bit dấu là 0, trường số mũ là $$-1 + 127 = 126 = 01111110_2$$, còn mantissa là $$1000000$$ (số 1 đứng đầu được ẩn đi). Dãy bit `0 01111110 1000000` là `0x3F40`, cũng chính là nửa trên của `0x3F400000` ở fp32.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">fp16 có nhiều hơn bf16 ba bit mantissa. Vậy tại sao các mô hình lớn vẫn huấn luyện bằng bf16?</summary>

bf16 giữ 8 bit số mũ của fp32, nên giữ luôn phạm vi tới khoảng $$3.4 \times 10^{38}$$, trong khi fp16 tràn khi vượt 65,504 và không có số nào nằm giữa 0 và khoảng $$6 \times 10^{-8}$$. Trong huấn luyện, chỉ một giá trị ra ngoài phạm vi cũng thành `inf` hoặc 0 và có thể làm hỏng cả lượt chạy, còn sai số làm tròn thô hơn của bf16 thì nhỏ so với nhiễu của stochastic gradient ([Phạm vi hay độ chính xác](#choosing-between-range-and-precision)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Có người chạy toàn bộ bước cập nhật Adam ở fp16, kể cả mẫu số $$\sqrt{v} + \epsilon$$ với $$\epsilon = 10^{-8}$$ mặc định. Chuyện gì sẽ hỏng?</summary>

Số dưới chuẩn nhỏ nhất của fp16 là $$2^{-24} \approx 6 \times 10^{-8}$$, nên $$10^{-8}$$ bị làm tròn về 0 và $$\epsilon$$ không còn bảo vệ phép chia: chỗ nào $$v$$ tràn dưới về 0 thì bước cập nhật thành `inf` hoặc NaN. Các bình phương gradient nhỏ trong $$v$$ cũng tràn dưới vì cùng lý do. Đó là lý do trạng thái optimizer được giữ ở fp32.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Ở bf16, $$1.0 + 0.001$$ bị làm tròn về lại $$1.0$$. Vậy $$0.01 + 0.001$$ ở bf16 cho kết quả gì, và vì sao khác nhau?</summary>

Khoảng 0.011: $$0.01$$ nằm giữa $$2^{-7}$$ và $$2^{-6}$$, nơi khoảng cách giữa hai số liền nhau là $$2^{-7} \cdot 2^{-7} = 2^{-14} \approx 6.1 \times 10^{-5}$$, nên bước cập nhật $$0.001$$ rộng bằng nhiều khoảng cách và vẫn được giữ lại (chỉ bị làm tròn tối đa nửa khoảng cách). Độ chính xác là tương đối: một bước cập nhật bị mất khi nó nhỏ hơn khoảng $$\varepsilon/2 \approx 0.4\%$$ của số mà nó được cộng vào, chứ không phải khi nó nhỏ theo nghĩa tuyệt đối.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Hai lần chạy trên GPU với cùng seed và cùng dữ liệu cho giá trị loss khác nhau ở chữ số thứ sáu. Đó có phải là bug không?</summary>

Chưa chắc. Phép cộng số float không có tính kết hợp, và các phép rút gọn song song trên GPU có thể cộng cùng những con số theo thứ tự khác nhau giữa các lần chạy, nên kết quả lệch nhau do làm tròn ([Cập nhật bị mất và phép cộng không kết hợp](#lost-updates-and-non-associative-sums)). Muốn các lần chạy giống nhau đến từng bit thì cần kernel tất định (deterministic), thường phải trả giá bằng tốc độ.

</details>

## Tìm hiểu thêm {#learn-more}

- [Deep Learning book](https://www.deeplearningbook.org/), chương 4 (Numerical Computation): tràn số, tràn dưới và điều kiện của bài toán (conditioning) dưới góc nhìn ML.
- [Mixed Precision Training (Micikevicius et al.)](https://arxiv.org/abs/1710.03740): các mục về phạm vi của fp16, trọng số chính và loss scaling, kèm histogram của gradient.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): bài giảng về tính toán tài nguyên trình bày fp32/fp16/bf16/fp8 và chi phí bộ nhớ của chúng.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Tác động của làm tròn sau rất nhiều phép toán (tính toán).

(a) Cộng 0.01 vào một tổng cộng dồn và làm tròn sau mỗi lần cộng. bf16 dừng ở 4 sau 350 lần cộng: tại đó khoảng cách giữa các số float là 2⁻⁵ = 0.031, và 0.01 nhỏ hơn một nửa khoảng cách này, nên mọi lần cộng tiếp theo đều bị làm tròn mất. fp16 dừng ở 32 sau 2,798 lần cộng vì cùng lý do. fp32 vẫn tiếp tục nhưng bị trôi: sau 10⁶ lần cộng, nó giữ giá trị 9,865 thay vì 10,000.

(b) Tích vô hướng của các vector bf16 ngẫu nhiên, tính theo cách Tensor Core làm, với tổng cộng dồn được giữ ở bf16, fp16 hoặc fp32. Sai số, so với độ lớn điển hình của tổng, đạt 8.8% ở độ dài 16,384 với bộ tích lũy bf16, 1.1% với fp16 và 1.3 × 10⁻⁶ với fp32.

(c) Gradient descent (η = 0.01) cho bài toán hồi quy tuyến tính dự đoán khối lượng cơ thể từ ba số đo của 342 con chim cánh cụt. Khi trọng số được lưu ở bf16, các bước cập nhật nhỏ bị làm tròn mất: trọng số ngừng thay đổi sau khoảng 200 bước, trong khi loss vẫn cao hơn mức tối ưu 0.17 kg² (loss tối ưu là 0.15 kg², nên sai số đã tăng gấp đôi). Tính toán ở bf16 nhưng cộng các bước cập nhật vào một bản sao chính ở fp32, như trong huấn luyện mixed precision, chỉ chững lại ở mức cao hơn tối ưu khoảng 2 × 10⁻⁶ kg².

</div>
