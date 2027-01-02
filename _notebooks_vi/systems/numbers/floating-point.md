---
title: Floating-Point Numbers
subtitle: "Số dấu phẩy động"
updated: 2027-01-02
order: 1
tags: [numerics, hardware]
aliases: [Floating Point, fp32, bf16, fp16]
---

> **Vì sao quan trọng?** Mọi trọng số, activation và gradient trong mạng nơ-ron đều là số dấu phẩy động (floating-point), tức một số được lưu bằng một lượng **bit** (chữ số 0 hoặc 1) cố định. Tên định dạng cho biết số bit đó: fp32 dùng 32 bit, fp16 và bf16 dùng 16, fp8 dùng 8. Định dạng bạn chọn quyết định mô hình chiếm bao nhiêu bộ nhớ, GPU chạy nhanh đến đâu, và loss có tăng vọt giữa chừng khi huấn luyện hay không. Biết mỗi định dạng lưu được và không lưu được những số nào, bạn sẽ hiểu vì sao LLM được huấn luyện bằng bf16, vì sao fp16 cần loss scaling (nhân loss lên để các gradient nhỏ không bị mất), và vì sao một số bước cập nhật nhỏ biến mất.

**Cần biết trước:** [[Neural Networks]] · [[Gradient Descent]] · [[Momentum and Adam]]<br>**Đọc tiếp:** [[Numerical Stability]] · [[Mixed-Precision Training]] · [[Quantization]] · [[Tensor Cores]]
{: .nb-path}

## Ký hiệu khoa học trong hệ cơ số 2 {#scientific-notation-in-base-2}

Một số dấu phẩy động, gọi tắt là **float**, là **cách viết khoa học trong hệ cơ số 2, với số chữ số cố định**. Theo cách viết khoa học thông thường, 625 được viết là $$6.25 \times 10^2$$: một chữ số trước dấu phẩy, và một lũy thừa của 10. Hệ nhị phân làm y như vậy với các chữ số 0 và 1 và các lũy thừa của 2. Các chữ số trước dấu phẩy đếm số đơn vị, số lần 2, số lần 4, v.v., còn các chữ số sau dấu phẩy đếm phần hai, phần tư, phần tám, v.v. Vậy $$6.25 = 4 + 2 + \tfrac{1}{4} = 110.01_2$$, trong đó số 2 nhỏ cho biết đây là số nhị phân. Dời dấu phẩy sang trái hai vị trí là chia cho 4, và thừa số $$2^2$$ bù lại: $$110.01_2 = 1.1001_2 \times 2^2$$. Máy tính lưu ba thứ:

- **dấu** (+ hoặc −),
- **số mũ** (exponent, ở đây là 2): cho biết *dấu phẩy "trôi" đến đâu*, và quyết định **phạm vi** (một số có thể lớn hay nhỏ đến mức nào),
- **phần định trị** (mantissa, ở đây là $$1001$$, các chữ số sau chữ số 1 đứng đầu): các chữ số có nghĩa, quyết định **độ chính xác**.

Vì số chữ số là cố định, khoảng cách giữa hai số float liền nhau tăng theo độ lớn của số. Giữa 1 và 2 có đúng bằng ấy số float như giữa 1,024 và 2,048, dù đoạn thứ hai rộng gấp 1,024 lần, nên các số float ở đó cách nhau xa hơn 1,024 lần. Nếu so với chính con số đang xét thì khoảng cách gần như không đổi: sai số *tương đối* gần như là hằng số.

## Dấu, số mũ và mantissa {#sign-exponent-and-mantissa}

Lấy lại $$6.25 = 1.1001_2 \times 2^2$$ và lưu nó bằng fp16, định dạng có 16 bit: 1 bit cho dấu, 5 bit cho số mũ và 10 bit cho mantissa.

1. **Dấu.** Số này dương nên bit dấu là 0. Bit 1 nghĩa là số âm.
2. **Số mũ.** Ở đây số mũ là 2, nhưng nhiều số khác cần số mũ âm, mà 5 bit chỉ lưu được các số nguyên từ 0 đến 31. Vì vậy định dạng cộng thêm một số cố định, gọi là **độ lệch (bias)**, trước khi lưu. Với fp16, độ lệch là 15, nên trường số mũ chứa $$2 + 15 = 17$$.
3. **Mantissa.** Mọi số nhị phân khác 0 đều bắt đầu bằng chữ số 1, nên chữ số 1 đứng đầu đó không cần lưu: nó là bit **ẩn** (implicit hay hidden bit). Ta chỉ lưu các chữ số sau dấu phẩy, thêm số 0 cho đủ 10 bit: $$1001000000_2$$. Đọc như một số nguyên, đây là $$512 + 64 = 576$$. Nhưng 10 chữ số này nằm sau dấu phẩy, nên giá trị thật của chúng là $$576 / 2^{10} = 0.5625$$, tức $$\tfrac{1}{2} + \tfrac{1}{16}$$.

Đọc ngược lại, ta được $$(1 + 0.5625) \times 2^{17 - 15} = 6.25$$.

Công thức tổng quát làm đúng như vậy. fp16 có $$k = 5$$ bit số mũ và $$p = 10$$ bit mantissa; các định dạng khác có giá trị khác. Gọi $$s$$ là bit dấu, $$E$$ là $$k$$ bit số mũ đọc như một số nguyên, và $$f$$ là $$p$$ bit mantissa đọc như một số nguyên. Một số float **chuẩn** (normal) có giá trị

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
<figcaption>Hình 1. Bố cục bit, mỗi ô là một bit. "mũ 8" nghĩa là 8 bit số mũ. ε là khoảng cách từ 1 đến số float lớn hơn kế tiếp (<a href="#machine-epsilon-and-the-rounding-error">giải thích ở dưới</a>), còn "~7 chữ số" là cùng độ chính xác đó tính theo chữ số thập phân. bf16 giữ nguyên 8 bit số mũ của fp32 (nên có cùng phạm vi) nhưng chỉ có 7 bit mantissa; fp16 có phạm vi hẹp hơn nhưng chính xác hơn. fp8 có hai phiên bản, đặt tên theo số bit: E4M3 có 4 bit số mũ và 3 bit mantissa (chính xác hơn, dùng cho trọng số và activation), E5M2 có 5 và 2 (phạm vi rộng hơn, dùng cho gradient).</figcaption>
</figure>

### Giải mã một số float từng bit {#decoding-a-float-bit-by-bit}

Giả sử bạn thấy 16 bit sau trong bộ nhớ và biết đó là một số fp16: `0 10010 1001000000`. Dấu cách chỉ để tách ba phần. Với fp16, $$k = 5$$, $$p = 10$$ và bias là $$2^4 - 1 = 15$$.

1. Bit dấu là 0: số dương.
2. Trường số mũ $$10010_2 = 16 + 2 = 18$$. Trừ đi bias: $$18 - 15 = 3$$.
3. Trường mantissa $$1001000000_2 = 576$$. Thêm lại bit 1 ẩn: $$1 + 576/1024 = 1.5625$$.
4. Nhân lại: $$x = +1.5625 \times 2^3 = 12.5$$.

Các bước này áp dụng cho mọi định dạng; chỉ có $$k$$, $$p$$ và bias thay đổi. bf16 đặc biệt ở một điểm: nó chính là **16 bit cao của một số fp32** (1 bit dấu, 8 bit số mũ, 7 bit mantissa đầu tiên). Ví dụ, π ở fp32 là `0x40490FDB` còn ở bf16 là `0x4049`, giải mã ra 3.140625. Ký hiệu `0x` báo đây là **hệ thập lục phân** (hexadecimal, gọi tắt là hex), một cách viết gọn dãy bit: mỗi ký tự, từ 0 đến 9 hoặc A đến F, ứng với 4 bit. Để chuyển fp32 sang bf16, ta làm tròn bỏ 16 bit cuối, tất cả đều là bit mantissa. Trường số mũ không bị đụng đến, nên bf16 có cùng phạm vi với fp32.

### Tính tay: mã hóa −6.25 {#encoding-625-by-hand}

Giờ đi theo chiều ngược lại: lưu −6.25 ở fp32, định dạng có $$k = 8$$ bit số mũ và $$p = 23$$ bit mantissa. Trước hết viết 6.25, chưa kể dấu, theo ký hiệu khoa học cơ số 2: $$6.25 = 1.5625 \times 2^2$$, và $$0.5625 = 0.1001_2$$ như ở trên.

- **Dấu.** Số này âm nên bit dấu là 1.
- **Số mũ.** Bias của fp32 là $$2^7 - 1 = 127$$, nên trường số mũ chứa $$2 + 127 = 129 = 10000001_2$$.
- **Mantissa.** $$1001$$, theo sau là $$23 - 4 = 19$$ số 0.

32 bit thu được là `1 10000001 10010000000000000000000`. Cắt thành từng nhóm bốn bit, ta đọc được 1100 0000 1100 1000 rồi toàn số 0, tức `0xC0C80000` ở hệ hex (1100 là C, 1000 là 8).

<figure class="nb-fig">
<div class="nb-widget" data-widget="float-bits" data-config='{"format":"fp32","value":-6.25}'></div>
<figcaption>Thử xem: các bit của −6.25 ở fp32, đúng như đã tính ở trên. Gõ 0.1 để thấy số này không lưu được chính xác. Chuyển định dạng sang bf16 rồi gõ 257, nó được lưu thành 256, hoặc 1.001, nó được lưu thành 1. Gõ 1e-8 (cách viết 10⁻⁸ trong code) ở fp16 thì nó thành 0. Các mục dưới đây giải thích vì sao. Bấm vào bất kỳ bit nào để lật nó: các bit số mũ làm giá trị nhảy theo lũy thừa của 2, còn bit mantissa cuối cùng chỉ dịch giá trị đi đúng một khoảng cách giữa hai số float liền kề.</figcaption>
</figure>

### Vì sao số mũ có độ lệch (bias) {#why-the-exponent-is-biased}

Số mũ có thể âm, nhưng nó được lưu sau khi đã cộng bias, thành một số nguyên không bao giờ âm. Số nguyên thông thường trong máy tính dùng một cách khác để lưu số âm, gọi là mã bù hai (two's complement), trong đó −1 được lưu thành toàn bit 1. Float dùng bias vì hai lý do:

- Số mũ đứng trước mantissa, và số mũ lớn hơn cho trường có giá trị lớn hơn. Vì vậy trong hai số float dương, số lớn hơn cũng có dãy bit lớn hơn khi ta đọc cả dãy như một số nguyên. Nhờ đó phần cứng có thể so sánh float gần giống như so sánh số nguyên.
- Hai giá trị trường ở hai đầu được dành riêng (xem mục sau), và bias chia phần còn lại gần như đều nhau giữa số lớn và số nhỏ. Với fp16, $$E$$ chạy từ 1 đến 30, nên số mũ chạy từ $$1 - 15 = -14$$ đến $$30 - 15 = 15$$.

Từ đó ta có phạm vi. Giá trị fp16 lớn nhất dùng $$E = 30$$, nên lũy thừa là $$2^{15}$$, và cả 10 bit mantissa đều bằng 1, nên $$f = 1023$$ và thừa số đứng trước là $$1 + 1023/1024 = 2 - 2^{-10}$$:

$$
x_{\max} = (2 - 2^{-10}) \times 2^{15} = 65{,}504 ,
$$

nhỏ hơn một chút so với $$2^{\text{bias}+1} = 2^{16}$$. Giá trị chuẩn nhỏ nhất dùng $$E = 1$$ và $$f = 0$$: $$2^{1 - \text{bias}} = 2^{-14} \approx 6.1 \times 10^{-5}$$.

### Số 0, số dưới chuẩn, vô cực và NaN {#zero-subnormals-infinity-and-nan}

Công thức ở trên luôn đặt một chữ số 1 trước dấu phẩy, nên nó không bao giờ cho ra đúng số 0, và cũng không biểu diễn được vô cực. Vì vậy hai giá trị của trường số mũ được tách khỏi cách dùng thông thường và mang ý nghĩa riêng:

- **$$E$$ toàn bit 1** biểu diễn $$\pm\infty$$ (khi $$f = 0$$) và NaN, "not a number", tức không phải là số (khi $$f \ne 0$$). Một kết quả lớn hơn số float lớn nhất thì bị **tràn số** (overflow): nó được lưu thành vô cực, mà code in ra là `inf`. Các kết quả không có giá trị xác định, như $$\infty - \infty$$ hay $$0/0$$, được lưu thành NaN.
- **$$E$$ toàn bit 0** biểu diễn số 0 (khi $$f = 0$$) và các **số dưới chuẩn** (subnormal, khi $$f \ne 0$$).

**Vì sao cần số dưới chuẩn.** Trong fp16, số chuẩn nhỏ nhất là $$2^{-14}$$, và số kế tiếp chỉ cao hơn nó $$2^{-24}$$, vì bit cuối trong 10 bit mantissa có giá trị $$2^{-10} \cdot 2^{-14}$$. Nếu giữa 0 và $$2^{-14}$$ không có gì, bước nhảy xuống 0 sẽ lớn gấp $$2^{-14} / 2^{-24} = 1{,}024$$ lần các bước ngay phía trên. Khi đó hai số khác nhau có thể có hiệu bị lưu thành 0: $$1.25 \cdot 2^{-14}$$ và $$2^{-14}$$ cách nhau $$0.25 \cdot 2^{-14}$$, và hiệu này sẽ bị làm tròn thành 0.

**Chúng hoạt động thế nào.** Với số dưới chuẩn, bit ẩn là 0 thay vì 1, và số mũ bị giữ cố định ở giá trị nhỏ nhất:

$$
x = (-1)^s \times \frac{f}{2^{p}} \times 2^{1 - \text{bias}} .
$$

Cho $$f = 1, 2, 3, \ldots$$ ta được các giá trị cách đều nhau, lấp đầy khoảng trống phía trên 0. Chúng cách nhau $$2^{1-\text{bias}-p}$$, với fp16 là $$2^{-24} \approx 6.0 \times 10^{-8}$$.

**Cái giá phải trả.** Số dưới chuẩn kém chính xác hơn, vì các số 0 ở đầu $$f$$ không mang thông tin gì. Số nhỏ nhất, $$f = 0000000001_2$$, chỉ có một bit có nghĩa thay vì 11. Một số phần cứng còn có chế độ thay luôn số dưới chuẩn bằng 0 để chạy nhanh hơn.

Hai định dạng fp8 xử lý giá trị cao nhất của trường số mũ theo hai cách khác nhau. E4M3 có bias $$2^3 - 1 = 7$$. Nó không có vô cực và chỉ có một dãy bit NaN cho mỗi dấu (mọi bit đều là 1), nên dùng cả giá trị cao nhất $$E = 15$$ cho các số bình thường. Giá trị lớn nhất của nó có số mũ $$15 - 7 = 8$$ và mantissa $$110_2$$, tức $$(1 + 6/8) \times 2^8 = 1.75 \times 2^{8} = 448$$. Nếu theo quy tắc ở trên, giá trị cao nhất đó bị dành riêng và số lớn nhất chỉ là $$(2 - 2^{-3}) \times 2^{7} = 240$$. E5M2 thì theo đúng quy tắc đó, vốn lấy từ IEEE 754, tiêu chuẩn về số dấu phẩy động. Nó có 5 bit số mũ như fp16, nên giá trị lớn nhất là $$(1 + 3/4) \times 2^{15} = 1.75 \times 2^{15} = 57{,}344$$.

**Phạm vi hẹp của fp16 trong thực tế.** $$300 \times 300 = 90{,}000 > 65{,}504$$ bị tràn thành `inf`. Ở đầu kia, số dưới chuẩn nhỏ nhất của fp16 là $$2^{-24} \approx 6.0 \times 10^{-8}$$, và số nào nhỏ hơn một nửa giá trị đó thì gần 0 hơn. Vì vậy một gradient bằng $$10^{-8}$$ bị làm tròn thành 0. Giá trị mặc định $$\epsilon = 10^{-8}$$ của Adam cũng vậy; đây là số nhỏ mà Adam cộng vào mẫu số để không bao giờ phải chia cho 0.

## Khoảng cách giữa các số float {#the-gap-between-floats}

Vì mantissa có số bit cố định, mỗi lũy thừa của 2 mở ra một khối mới có cùng số lượng giá trị cách đều nhau. bf16, với 7 bit mantissa, có $$2^7 = 128$$ số float từ 1 đến trước 2, thêm 128 số từ 2 đến trước 4, rồi thêm 128 số từ 4 đến trước 8. Mỗi khối rộng gấp đôi khối trước, nên khoảng cách **tuyệt đối**, tức độ xa giữa hai số liền nhau, tăng gấp đôi sau mỗi lũy thừa của 2. Khoảng cách **tương đối**, tức độ xa đó chia cho chính con số, luôn nằm giữa $$1/128$$ ở đầu khối và khoảng $$1/256$$ ở cuối khối. Gần 0, các số dưới chuẩn thế chỗ và khoảng cách ngừng co lại.

<figure class="nb-fig">
<div class="nb-widget" data-widget="number-line" data-config='{"formats":["bf16","fp16"],"around":256}'></div>
<figcaption>Thử xem: mỗi vạch là một số mà định dạng lưu được, trong một cửa sổ quanh 256. Bên trái 256, bf16 có khoảng cách 1, bên phải là 2. fp16 có thêm 3 bit mantissa, nên có nhiều giá trị gấp 2³ = 8 lần. Kéo độ lớn lên gần 65,504 thì fp16 hết phạm vi trong khi bf16 vẫn tiếp tục; kéo xuống dưới 2⁻¹⁴ thì khoảng cách của fp16 ngừng co lại (số dưới chuẩn). Chọn các định dạng fp8 quanh 1–8 để thấy những khối chỉ có 4 giá trị (E5M2, 2 bit mantissa) hoặc 8 giá trị (E4M3, 3 bit mantissa).</figcaption>
</figure>

### Machine epsilon và sai số làm tròn {#machine-epsilon-and-the-rounding-error}

Khi lưu một số, ta dịch nó về số float gần nhất. Nó có thể bị dịch đi bao xa? Đây là bf16, với $$p = 7$$ bit mantissa và vì thế $$2^7 = 128$$ số float mỗi khối, ở ba vị trí:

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

Làm tròn về số float gần nhất (cách mặc định; khi cách đều hai bên thì chọn số float có bit cuối bằng 0) dịch một số thực $$x$$ trong binade này đi tối đa nửa khoảng cách. Gọi $$\mathrm{fl}(x)$$ là số float mà $$x$$ được làm tròn về. Vì $$\lvert x \rvert \ge 2^e$$, sai số tương đối là

$$
\frac{\lvert x - \mathrm{fl}(x) \rvert}{\lvert x \rvert} \le \frac{2^{e} \cdot 2^{-p-1}}{2^e} = 2^{-p-1} = \frac{\varepsilon}{2} .
$$

Cận này không phụ thuộc vào $$e$$: mọi số float chuẩn đều mang cùng một độ chính xác *tương đối*, bất kể lớn hay nhỏ. Từ đó có hai hệ quả, được dùng xuyên suốt chương này:

- Sau mỗi phép toán số học, kết quả bị làm tròn, nên máy tính nhận được kết quả chính xác nhân với $$(1 + \delta)$$. Ở đây $$\delta$$ là sai số làm tròn tương đối, một số nhỏ với $$\lvert \delta \rvert \le \varepsilon/2$$. [[Numerical Stability]] dùng mô hình này để xem sai số tích lũy ra sao.
- Cộng vào 1 một số dương nhỏ hơn $$\varepsilon/2$$ thì lại được đúng 1, vì khi đó 1 là số float gần nhất. Tương tự, một bước cập nhật nhỏ hơn nhiều so với trọng số mà nó được cộng vào sẽ biến mất ([ví dụ ở dưới](#lost-updates-and-non-associative-sums)).

Như vậy là bao nhiêu chữ số thập phân? Một bit đáng giá $$\log_{10} 2 \approx 0.301$$ chữ số thập phân, nên $$p + 1$$ bit đáng giá $$(p+1) \log_{10} 2$$: khoảng $$24 \cdot 0.301 \approx 7.2$$ chữ số với fp32, 3.3 với fp16 ($$p + 1 = 11$$) và 2.4 với bf16 ($$p + 1 = 8$$).

### Những số không lưu được chính xác {#numbers-that-cannot-be-stored-exactly}

Trong hệ nhị phân, $$0.1 = 0.0001100110011\ldots_2$$ lặp lại mãi mãi, giống như 1/3 = 0.333… trong hệ thập phân, nên nó bị làm tròn: fp32 lưu $$0.100000001490116\ldots$$ còn fp64, định dạng 64 bit với 52 bit mantissa, lưu $$0.1000000000000000055511\ldots$$ Đó là lý do trong Python (fp64), `0.1 + 0.2` cho ra `0.30000000000000004` và `0.1 + 0.2 == 0.3` là `False`. Vì vậy đừng so sánh hai số float $$a$$ và $$b$$ đã qua tính toán bằng `==`. Hãy hỏi xem chúng có chênh nhau không quá một phần nhỏ của độ lớn hay không, ví dụ một phần triệu: $$\lvert a - b \rvert \le 10^{-6} \max(\lvert a \rvert, \lvert b \rvert)$$.

π cũng bị làm tròn: fp32 lưu $$3.1415927$$; fp16 và bf16 đều lưu $$3.140625$$. Ngay cả số nguyên cũng chỉ chính xác tới một giới hạn, vì một số float có $$p + 1$$ bit có nghĩa. Ở fp32 đó là 24 bit, nên mọi số nguyên tới $$2^{24} = 16{,}777{,}216$$ đều chính xác. Trên mức đó khoảng cách là 2, và $$16{,}777{,}217$$ thành $$16{,}777{,}216$$. Ở bf16 chỉ có 8 bit và giới hạn là $$2^8 = 256$$. Số 257 nằm chính giữa hai số float 256 và 258, và trở thành 256 vì đó là số có bit cuối bằng 0.

### Cập nhật bị mất và phép cộng không kết hợp {#lost-updates-and-non-associative-sums}

Một trọng số $$w = 1.0$$ nhận một bước cập nhật $$0.001$$. Ở bf16, khoảng cách ngay trên 1 là $$\varepsilon = 2^{-7} = 0.0078125$$, mà $$0.001 < \varepsilon/2 = 0.0039$$, nên $$1.0 + 0.001$$ bị làm tròn về đúng $$1.0$$: bước cập nhật bị mất. Lặp lại một nghìn lần cũng không thay đổi gì. Ở fp32, tổng này là $$1.001$$, đúng tới khoảng 7 chữ số. Đây là lý do [[Mixed-Precision Training]] giữ thêm một bản trọng số ở fp32, gọi là **bản sao chính** (master copy), và cộng các bước cập nhật vào bản đó.

Làm tròn sau mỗi phép toán còn phá vỡ một luật đại số. Phép cộng thông thường có **tính kết hợp** (associative): thứ tự cộng không làm thay đổi tổng. Phép cộng float thì không. Gần $$10^8$$, khoảng cách giữa các số float fp32 là 8, nên cộng 1 vào $$10^8$$ không thay đổi gì. Vì vậy $$(10^8 + 1) - 10^8 = 0$$ nhưng $$(10^8 - 10^8) + 1 = 1$$. GPU cộng những dãy số dài bằng cách chia thành nhiều phần chạy song song, và thứ tự gộp các phần có thể thay đổi giữa các lần chạy. Khi đó kết quả sẽ hơi khác nhau.

Hình 2 cho thấy các hiệu ứng làm tròn này cộng dồn lại thành gì sau rất nhiều phép toán.

<figure class="nb-fig">
<img src="/assets/img/notebook/floating-point-rounding-at-work.png" alt="Ba khung. a: đồ thị log-log của tổng khi cộng dồn 0.01, theo số lần cộng; tổng fp32 bám theo đường chính xác tới khoảng 10,000, tổng fp16 đi ngang ở 32 sau 2,798 lần cộng, tổng bf16 đi ngang ở 4 sau 350 lần cộng. b: sai số của tích vô hướng giữa các đầu vào bf16 theo độ dài từ 16 đến 16,384 trên trục log; với bộ tích lũy bf16 sai số tăng từ 0.5 lên 9 phần trăm, với fp16 từ 0.06 lên 1.1 phần trăm, với fp32 nằm trong khoảng 1e-8 đến 1.3e-6. c: loss huấn luyện vượt mức tối ưu trên thang log qua 3000 bước gradient của hồi quy tuyến tính trên dữ liệu chim cánh cụt; trọng số fp32 giảm xuống dưới 1e-8, tính toán bf16 với trọng số chính fp32 chững lại gần 2e-6, còn trọng số lưu ở bf16 ngừng cải thiện sau khoảng 200 bước ở mức 0.17." loading="lazy">
<figcaption>Hình 2. Tác động của làm tròn sau rất nhiều phép toán. (a) Cộng 0.01 hết lần này đến lần khác: bf16 mắc kẹt ở 4 và fp16 ở 32, nơi 0.01 nhỏ hơn một nửa khoảng cách giữa các số float (tại 4, bf16 có khoảng cách 0.031); fp32 vẫn tiếp tục, nhưng các sai số làm tròn nhỏ dồn lại khiến tổng hụt đi một chút. (b) Sai số của các tích vô hướng dài giữa các vector bf16, theo định dạng của tổng cộng dồn: tới 8.8% với bf16, khoảng 0.0001% với fp32. (c) Huấn luyện một mô hình hồi quy tuyến tính với trọng số lưu ở bf16 dừng quá sớm, vì các bước cập nhật nhỏ bị làm tròn mất; khi có bản sao chính ở fp32, loss tiếp tục giảm đến khi chỉ còn cách giá trị tốt nhất có thể 0.000002. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu (c): Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Chọn giữa phạm vi và độ chính xác {#choosing-between-range-and-precision}

Bảng dưới đây so sánh các định dạng dùng trong deep learning. Cột thứ hai đếm số bit dấu, số mũ và mantissa. Cột cuối là bộ nhớ cho một mô hình 7 tỉ tham số, chẳng hạn một LLM cỡ nhỏ: ở fp32 mỗi tham số chiếm 32 bit, tức 4 byte, nên 7 tỉ tham số chiếm 28 GB.

| định dạng | số bit (dấu/mũ/mantissa) | giá trị lớn nhất | số chuẩn nhỏ nhất | $$\varepsilon$$ | bộ nhớ cho 7B tham số |
|---|---|---|---|---|---|
| fp32 | 1/8/23 | $$\approx 3.4 \times 10^{38}$$ | $$\approx 1.2 \times 10^{-38}$$ | $$2^{-23} \approx 1.2 \times 10^{-7}$$ | 28 GB |
| fp16 | 1/5/10 | 65,504 | $$\approx 6.1 \times 10^{-5}$$ | $$2^{-10} \approx 9.8 \times 10^{-4}$$ | 14 GB |
| bf16 | 1/8/7 | $$\approx 3.4 \times 10^{38}$$ | $$\approx 1.2 \times 10^{-38}$$ | $$2^{-7} \approx 7.8 \times 10^{-3}$$ | 14 GB |
| fp8 E4M3 | 1/4/3 | 448 | $$2^{-6}$$ | $$2^{-3}$$ | 7 GB |
| fp8 E5M2 | 1/5/2 | 57,344 | $$2^{-14}$$ | $$2^{-2}$$ | 7 GB |

Bảng này cho thấy sự đánh đổi. fp16 và bf16 đều có 16 bit, nhưng chia chúng theo cách khác nhau. Chuyển 3 bit từ mantissa sang số mũ (từ fp16 sang bf16) nâng giá trị lớn nhất từ 65,504 lên $$3.4 \times 10^{38}$$, đổi lại khoảng cách giữa các số thô hơn $$2^3 = 8$$ lần.

Với huấn luyện, đây là lựa chọn đúng. Activation và gradient trải dài qua nhiều bậc độ lớn, và chỉ một giá trị vượt phạm vi cũng thành `inf`. Một `inf` trong một activation thường làm loss rồi mọi gradient thành `inf` hoặc NaN, và sau bước cập nhật kế tiếp thì toàn bộ trọng số coi như hỏng. Ngược lại, độ chính xác thô chỉ thêm vào một lượng nhiễu làm tròn nhỏ hơn rất nhiều so với nhiễu của [[Stochastic Gradient Descent|stochastic gradient]]. Những chỗ mà độ chính xác thực sự quan trọng, tức các tổng dài và bước cập nhật trọng số, được giữ ở fp32 ([[Mixed-Precision Training]]).

Các GPU gần đây còn đi thêm một bước và nhân cả số dấu phẩy động 4 bit: 1 bit dấu, 2 bit số mũ và 1 bit mantissa, không dành mã nào cho vô cực hay NaN. Không kể dấu, các giá trị biểu diễn được chỉ gồm 0, 0.5, 1, 1.5, 2, 3, 4 và 6. Trọng số thực tế phần lớn nhỏ hơn 0.5 rất nhiều. Vì vậy mỗi khối 16 hoặc 32 giá trị có riêng một **hệ số tỉ lệ** (scale factor), tức một con số lưu thêm: cả khối được chia cho nó trước khi làm tròn rồi nhân trở lại sau đó ([[Quantization#MXFP4 and NVFP4|MXFP4 và NVFP4]]).

## Các định dạng có ý nghĩa gì cho huấn luyện và phục vụ mô hình {#what-the-formats-mean-for-training-and-serving}

- [[Mixed-Precision Training]] tính toán ở bf16/fp16 nhưng giữ trọng số chính ở fp32 (xem phần cập nhật bị mất ở trên), và với fp16 thì nhân loss lên (loss scaling) để các gradient nhỏ không bị **tràn dưới** (underflow), tức bị làm tròn thành 0 (xem phạm vi của fp16 ở trên).
- [[Numerical Stability]]: $$e^{x}$$ đã tràn fp32 ngay khi $$x > 88.7$$, vì $$e^{88.7} \approx 3.3 \times 10^{38}$$ đã sát giá trị lớn nhất. Softmax và cross-entropy phải tính những hàm mũ như vậy, nên chúng trừ đi đầu vào lớn nhất trước, một bước gọi là mẹo log-sum-exp.
- [[How a GPU Works#Tensor Cores|Tensor Core]], bộ phận nhân ma trận của GPU, nhận đầu vào bf16, fp16 hoặc fp8 nhưng cộng dồn các tích ở fp32. Hình 2b cho thấy lý do: tổng của 16,384 tích mà giữ ở bf16 thì lệch 8.8%.
- [[FLOPs and Memory of a Transformer]]: số tham số nhân với số byte mỗi tham số (4, 2 hoặc 1) cho ta bộ nhớ của trọng số, và từ đó biết mô hình cần ít nhất bao nhiêu GPU. [[Momentum and Adam|Adam]] còn lưu hai trung bình trượt cho mỗi trọng số, thường ở fp32.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Mã hóa 0.75 ở bf16: cho biết bit dấu, trường số mũ, trường mantissa, và 16 bit viết ở hệ hex.</summary>

$$0.75 = \tfrac{1}{2} + \tfrac{1}{4} = 0.11_2 = 1.1_2 \times 2^{-1}$$, nên bit dấu là 0, trường số mũ là $$-1 + 127 = 126 = 01111110_2$$ (bf16 có bias 127 như fp32), còn mantissa là $$1000000$$ (số 1 đứng đầu được ẩn đi). Dãy bit `0 01111110 1000000` là `0x3F40`, cũng chính là nửa trên của `0x3F400000` ở fp32.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">fp16 có nhiều hơn bf16 ba bit mantissa. Vậy tại sao các mô hình lớn vẫn huấn luyện bằng bf16?</summary>

bf16 giữ 8 bit số mũ của fp32, nên giữ luôn phạm vi tới khoảng $$3.4 \times 10^{38}$$, trong khi fp16 tràn khi vượt 65,504 và không có số nào nằm giữa 0 và khoảng $$6 \times 10^{-8}$$. Trong huấn luyện, chỉ một giá trị ra ngoài phạm vi cũng thành `inf` hoặc 0 và có thể làm hỏng cả lượt chạy, còn sai số làm tròn thô hơn của bf16 thì nhỏ so với nhiễu của stochastic gradient ([Phạm vi hay độ chính xác](#choosing-between-range-and-precision)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Có người chạy toàn bộ bước cập nhật Adam ở fp16, kể cả mẫu số $$\sqrt{v} + \epsilon$$ với $$\epsilon = 10^{-8}$$ mặc định. Chuyện gì sẽ hỏng?</summary>

Số dưới chuẩn nhỏ nhất của fp16 là $$2^{-24} \approx 6 \times 10^{-8}$$, nên $$10^{-8}$$ bị làm tròn về 0 và $$\epsilon$$ không còn bảo vệ phép chia. Ở đây $$v$$ là trung bình trượt của bình phương gradient trong Adam. Bình phương của các gradient nhỏ cũng bị tràn dưới: gradient $$10^{-4}$$ có bình phương $$10^{-8}$$, lại thành 0. Chỗ nào $$v$$ bằng 0 thì bước cập nhật chia cho 0 và thành `inf` hoặc NaN. Đó là lý do trạng thái optimizer được giữ ở fp32.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Ở bf16, $$1.0 + 0.001$$ bị làm tròn về lại $$1.0$$. Vậy $$0.01 + 0.001$$ ở bf16 cho kết quả gì, và vì sao khác nhau?</summary>

Khoảng 0.011: $$0.01$$ nằm giữa $$2^{-7} \approx 0.0078$$ và $$2^{-6} \approx 0.0156$$, nơi khoảng cách giữa hai số liền nhau là $$2^{-7} \cdot 2^{-7} = 2^{-14} \approx 6.1 \times 10^{-5}$$, nên bước cập nhật $$0.001$$ rộng bằng nhiều khoảng cách và vẫn được giữ lại (chỉ bị làm tròn tối đa nửa khoảng cách). Độ chính xác là tương đối: một bước cập nhật bị mất khi nó nhỏ hơn khoảng $$\varepsilon/2 \approx 0.4\%$$ của số mà nó được cộng vào, chứ không phải khi nó nhỏ theo nghĩa tuyệt đối.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Hai lần chạy trên GPU với cùng seed và cùng dữ liệu cho giá trị loss khác nhau ở chữ số thứ sáu. Đó có phải là bug không?</summary>

Chưa chắc. Phép cộng số float không có tính kết hợp, và GPU, vốn cộng song song, có thể cộng cùng những con số theo thứ tự khác nhau giữa các lần chạy, nên kết quả lệch nhau do làm tròn ([Cập nhật bị mất và phép cộng không kết hợp](#lost-updates-and-non-associative-sums)). Muốn lần nào cũng ra đúng các bit như nhau, những chương trình chạy trên GPU (gọi là **kernel**) phải luôn cộng theo cùng một thứ tự; khi đó chúng được gọi là tất định (deterministic), và thường chạy chậm hơn.

</details>

## Tìm hiểu thêm {#learn-more}

- [Deep Learning book](https://www.deeplearningbook.org/), chương 4 (Numerical Computation): tràn số, tràn dưới và điều kiện của bài toán (conditioning, tức kết quả nhạy đến đâu với sai số nhỏ ở đầu vào) dưới góc nhìn ML.
- [Mixed Precision Training (Micikevicius et al.)](https://arxiv.org/abs/1710.03740): các mục về phạm vi của fp16, trọng số chính và loss scaling, kèm histogram của gradient.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): bài giảng về tính toán tài nguyên trình bày fp32/fp16/bf16/fp8 và chi phí bộ nhớ của chúng.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Tác động của làm tròn sau rất nhiều phép toán (tính toán).

(a) Cộng 0.01 vào một tổng cộng dồn và làm tròn sau mỗi lần cộng. bf16 dừng ở 4 sau 350 lần cộng: tại đó khoảng cách giữa các số float là 2⁻⁵ = 0.031, và 0.01 nhỏ hơn một nửa khoảng cách này, nên mọi lần cộng tiếp theo đều bị làm tròn mất. Tổng chính xác sau 350 lần cộng là 3.5 chứ không phải 4, vì trên đường đi nhiều lần cộng đã được làm tròn lên (giữa 2 và 4 khoảng cách là 0.016, và mỗi 0.01 bị làm tròn lên thành từng đó). fp16 dừng ở 32 sau 2,798 lần cộng, nơi khoảng cách của nó cũng là 2⁻⁵. fp32 vẫn tiếp tục nhưng hụt dần: sau 10⁶ lần cộng, nó giữ giá trị 9,865 thay vì 10,000.

(b) Tích vô hướng của các vector bf16 ngẫu nhiên, tính theo cách Tensor Core làm, với tổng cộng dồn được giữ ở bf16, fp16 hoặc fp32. Sai số, so với độ lớn điển hình của tổng, đạt 8.8% ở độ dài 16,384 khi tổng cộng dồn (còn gọi là bộ tích lũy, accumulator) ở bf16, 1.1% với fp16 và 1.3 × 10⁻⁶ với fp32.

(c) Gradient descent (learning rate η = 0.01) cho bài toán hồi quy tuyến tính dự đoán khối lượng cơ thể từ ba số đo của 342 con chim cánh cụt. Khi trọng số được lưu ở bf16, các bước cập nhật nhỏ bị làm tròn mất: trọng số ngừng thay đổi sau khoảng 200 bước, trong khi loss vẫn cao hơn mức tối ưu 0.17 kg² (loss tối ưu là 0.15 kg², nên sai số đã tăng gấp đôi). Tính toán ở bf16 nhưng cộng các bước cập nhật vào một bản sao chính ở fp32, như trong huấn luyện mixed precision, chỉ chững lại ở mức cao hơn tối ưu khoảng 2 × 10⁻⁶ kg².

</div>
