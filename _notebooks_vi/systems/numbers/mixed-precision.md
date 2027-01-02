---
title: Mixed-Precision Training
subtitle: "Huấn luyện với độ chính xác hỗn hợp"
updated: 2027-01-02
order: 3
tags: [numerics, training]
aliases: [Mixed Precision]
---
> **Vì sao quan trọng?** GPU nhân các ma trận số 16 bit nhanh hơn nhiều so với ma trận số 32 bit (nhanh hơn khoảng 16 lần trên A100 của NVIDIA), và activation 16 bit chỉ tốn một nửa bộ nhớ. Nhưng nếu huấn luyện hoàn toàn bằng 16 bit thì các cập nhật nhỏ và gradient nhỏ sẽ bị mất, vì chúng bị làm tròn đi. Huấn luyện mixed precision (độ chính xác hỗn hợp) làm phần tính ma trận nặng bằng bf16 hoặc fp16, còn vài phần nhạy cảm về số học thì giữ ở fp32. Đây là cách mặc định để huấn luyện mọi mô hình lớn, kể cả mọi LLM hiện đại.

**Cần biết trước:** [[Floating-Point Numbers]] · [[Numerical Stability]] · [[Backpropagation]] · [[Momentum and Adam]]<br>**Đọc tiếp:** [[Quantization]] · [[Tensor Cores]] · [[FLOPs and Memory of a Transformer]] · [[Data Parallelism]] · [[Debugging Training]]
{: .nb-path}

## Máy tính bỏ túi và cuốn sổ cái ghi bằng mực {#a-pocket-calculator-and-a-ledger-in-ink}
Hãy hình dung một người kế toán cẩn thận: anh ấy tính nháp bằng máy tính bỏ túi, nhưng ghi sổ cái bằng mực. Rất nhiều phép tính trung gian (các phép nhân ma trận ở lượt lan truyền xuôi và ngược (forward/backward pass)) chỉ cần 2–3 chữ số có nghĩa là đủ. Còn **sổ cái**, tức chính các trọng số, nơi nhận hàng triệu cập nhật rất nhỏ, thì không chịu được như vậy. Gần 1.0, các số mà bf16 lưu được cách nhau 0.0078, nên $$1.0 + 0.001$$ bị làm tròn lại thành $$1.0$$ và bước cập nhật bị mất. Nếu điều này xảy ra với phần lớn cập nhật, một mô hình chỉ lưu ở 16 bit sẽ ngừng học.

Vì thế ta giữ hai bản trọng số: một **bản chính (master copy) fp32** để nhận cập nhật, và một **bản 16 bit** để tính toán. Với fp16 còn một vấn đề thứ hai, đó là khoảng giá trị (range) quá hẹp: gradient nhỏ hơn khoảng $$3 \times 10^{-8}$$ bị lưu thành 0. Vấn đề này được giải quyết bằng **loss scaling**, tức nhân loss, và cùng với nó là mọi gradient, với một số lớn.

## Một bước huấn luyện mixed precision {#one-mixed-precision-training-step}
Một bước huấn luyện gồm (Hình 1):

1. Ép kiểu (**cast**) trọng số chính fp32 sang bf16 (hoặc fp16), tức làm tròn từng số.
2. Lan truyền xuôi với đầu vào 16 bit. [[How a GPU Works#Tensor Cores|Tensor Core]], bộ phận nhân ma trận của GPU, nhận số 16 bit nhưng cộng dồn các tích bằng fp32. Những phép toán gộp nhiều số thành một bằng cách cộng, gọi là **phép rút gọn** (reduction), thì chạy hoàn toàn bằng fp32: softmax, trung bình và phương sai của bước chuẩn hóa, và loss ([[Numerical Stability]]).
3. Chỉ với fp16: nhân loss với một hệ số $$S$$ (ví dụ $$2^{16}$$) trước khi lan truyền ngược. Theo [[Chain Rule|quy tắc chuỗi]], mọi gradient cũng được nhân với $$S$$, nhờ đó các gradient rất nhỏ được nâng lên vào khoảng biểu diễn được của fp16.
4. Lan truyền ngược bằng 16 bit cho ra gradient $$S\, \nabla L$$.
5. Chia lại cho $$S$$ bằng fp32 để được gradient thật $$g = (S \nabla L)/S$$. Nếu có giá trị nào là `inf` hoặc `NaN` thì $$S$$ đã lớn đến mức làm một gradient bị tràn: bỏ qua lần cập nhật này và giảm $$S$$ đi một nửa. Sau nhiều bước không bị tràn (ví dụ 2000 bước) thì nhân đôi $$S$$. Cách điều chỉnh $$S$$ như vậy gọi là **dynamic loss scaling**.
6. Cập nhật trọng số chính fp32 bằng optimizer. Những con số mà optimizer tự lưu, gọi là **trạng thái** (state), cũng ở fp32. Với [[Momentum and Adam|Adam]], đó là $$m$$ và $$v$$, trung bình trượt của gradient và của bình phương gradient.

Với **bf16**, bước 3 thường không cần: bf16 có số bit số mũ bằng fp32 và lưu được các số nhỏ tới khoảng $$10^{-38}$$, nên gradient hiếm khi thành 0. Đó là lý do chính khiến bf16 thay thế fp16 khi huấn luyện mô hình lớn trên các GPU có hỗ trợ nó, như A100 và H100 của NVIDIA.

<figure class="nb-fig">
<svg viewBox="0 0 620 245" width="620" role="img" aria-label="Vòng lặp huấn luyện mixed precision với trọng số chính fp32 và tính toán bằng bf16">
<rect class="c1 thick" x="20" y="30" width="170" height="46" rx="6"/>
<text class="t tc" x="105.0" y="49">trọng số chính fp32</text>
<text class="ts tc" x="105.0" y="66">bản được cập nhật</text>
<rect class="c2 thick" x="225" y="30" width="170" height="46" rx="6"/>
<text class="t tc" x="310.0" y="49">bản trọng số bf16</text>
<text class="ts tc" x="310.0" y="66">cast một lần mỗi bước</text>
<rect class="c2 thick" x="430" y="30" width="170" height="46" rx="6"/>
<text class="t tc" x="515.0" y="49">lan truyền xuôi</text>
<text class="ts tc" x="515.0" y="66">matmul bf16, cộng dồn fp32</text>
<rect class="c1 thick" x="430" y="150" width="170" height="46" rx="6"/>
<text class="t tc" x="515.0" y="169">loss ở fp32</text>
<text class="ts tc" x="515.0" y="186">× S (loss scale, chỉ fp16)</text>
<rect class="c2 thick" x="225" y="150" width="170" height="46" rx="6"/>
<text class="t tc" x="310.0" y="169">lan truyền ngược</text>
<text class="ts tc" x="310.0" y="186">gradient bf16 / fp16</text>
<rect class="c1 thick" x="20" y="150" width="170" height="46" rx="6"/>
<text class="t tc" x="105.0" y="169">chia ÷ S, kiểm tra inf</text>
<text class="ts tc" x="105.0" y="186">bước Adam fp32 (m, v fp32)</text>
<line class="ax" x1="190" y1="53" x2="223" y2="53"/>
<polygon class="f1" points="223.0,53.0 215.0,57.0 215.0,49.0"/>
<line class="ax" x1="395" y1="53" x2="428" y2="53"/>
<polygon class="f1" points="428.0,53.0 420.0,57.0 420.0,49.0"/>
<line class="ax" x1="515" y1="76" x2="515" y2="148"/>
<polygon class="f1" points="515.0,148.0 511.0,140.0 519.0,140.0"/>
<line class="ax" x1="430" y1="173" x2="397" y2="173"/>
<polygon class="f1" points="397.0,173.0 405.0,169.0 405.0,177.0"/>
<line class="ax" x1="225" y1="173" x2="192" y2="173"/>
<polygon class="f1" points="192.0,173.0 200.0,169.0 200.0,177.0"/>
<line class="ax" x1="105" y1="150" x2="105" y2="78"/>
<polygon class="f1" points="105.0,78.0 109.0,86.0 101.0,86.0"/>
<rect class="c1 thick" x="20" y="222" width="22" height="12" rx="3"/><text class="ts" x="48" y="232">fp32</text>
<rect class="c2 thick" x="100" y="222" width="22" height="12" rx="3"/><text class="ts" x="128" y="232">16 bit (bf16 hoặc fp16)</text>
</svg>
<figcaption>Hình 1. Một bước mixed precision. Các phép nhân ma trận ("matmul", màu cam), chiếm phần lớn khối lượng tính toán, chạy bằng 16 bit; trọng số chính, loss và bước cập nhật của optimizer (màu xanh) vẫn ở fp32. Hệ số loss scale S cần cho fp16, thường không cần cho bf16.</figcaption>
</figure>

## Vì sao trọng số chính phải ở fp32 {#why-the-master-weights-must-be-fp32}
Một trọng số $$w = 1.0$$ nhận cập nhật $$5 \times 10^{-4}$$ ở mỗi bước, trong 100 bước.

- Chỉ dùng bf16: khoảng cách tới số kế tiếp phía trên 1.0 là $$2^{-7} = 0.0078$$, một nửa khoảng đó là $$0.0039 > 0.0005$$, nên mọi phép cộng đều bị làm tròn về 1.0. Sau 100 bước, $$w$$ vẫn là 1.0: cả 100 lần cập nhật đều mất.
- Có bản chính fp32: $$w = 1.0 + 100 \times 0.0005 = 1.05$$ (kể cả sai số làm tròn nhỏ của chính fp32 thì là 1.0499964). Khi cast sang bf16 cho lượt lan truyền xuôi tiếp theo, nó thành 1.046875, số bf16 gần nhất ($$1 + 6/128$$). Bản dùng để tính toán thì thô, nhưng bản chính giữ lại những gì mô hình đã học.

Việc mất cập nhật xảy ra thật khi huấn luyện. Ở Hình 2, một mô hình nhận dạng giọng nói huấn luyện bằng số học fp16 mà không có bản chính fp32 kết thúc với loss huấn luyện khoảng 10 đến 11. Baseline fp32 và lần chạy có bản chính đều xuống tới khoảng 5.

<figure class="nb-fig">
<img src="/assets/img/notebook/mixed-precision-master-copy-curves.png" alt="Chi phí huấn luyện theo số epoch, từ 0 đến 20, của ba lần chạy, gồm đường huấn luyện và các điểm trên tập dev. Baseline fp32 (xanh dương) và mixed precision có bản trọng số fp32 (cam) cùng giảm xuống khoảng 5. Mixed precision không có bản trọng số fp32 (xanh lá) giảm chậm hơn và chững lại quanh 10 đến 11 trên tập huấn luyện và khoảng 8 trên tập dev." width="520" loading="lazy">
<figcaption>Hình 2. Huấn luyện một mô hình nhận dạng tiếng Quan Thoại bằng fp32 (xanh dương), bằng số học fp16 có trọng số chính fp32 (cam), và bằng fp16 không có trọng số chính (xanh lá); đường liền là loss huấn luyện ("cost"), chấm là loss trên tập dev (development set), tức dữ liệu kiểm định để riêng. Có bản chính thì các đường khớp với lần chạy fp32; không có nó, các cập nhật nhỏ bị làm tròn mất và loss ngừng giảm ở mức cao khoảng gấp đôi.
<span class="nb-credit">Nguồn: Micikevicius et al. (2018), <a href="https://arxiv.org/abs/1710.03740">Mixed Precision Training</a>, Fig. 2(a).</span></figcaption>
</figure>

**Các trạng thái của optimizer cũng ở fp32.** [[Momentum and Adam|Adam]] giữ một trung bình trượt $$v$$ của bình phương gradient và chia mỗi bước cập nhật cho $$\sqrt{v} + \epsilon$$. Vì vậy sai số trong $$v$$ làm bước cập nhật quá lớn hoặc quá nhỏ. Hai định dạng 16 bit làm hỏng $$v$$ theo hai cách khác nhau.

Trong fp16, các con số quá nhỏ. Mọi gradient nhỏ hơn $$10^{-4}$$ đều có bình phương nhỏ hơn $$10^{-8}$$, và fp16 lưu nó thành 0. Chính $$\epsilon = 10^{-8}$$ của Adam cũng bị làm tròn về 0, và khi đó bước cập nhật chia cho 0.

Trong bf16, khoảng giá trị thì đủ, nhưng các thay đổi lại quá nhỏ. Quy tắc của Adam là $$v \leftarrow \beta_2 v + (1 - \beta_2)\, g^2$$, với $$g$$ là gradient. Với giá trị thường dùng $$\beta_2 = 0.999$$, mỗi bước làm $$v$$ thay đổi một lượng $$0.001\,(g^2 - v)$$. Lấy $$v = 1.5$$ và một bước có gradient bằng 0. Giá trị mới đáng lẽ là $$0.999 \cdot 1.5 = 1.4985$$. Các số bf16 ở đó cách nhau $$1/128 = 0.0078$$, nên hai số gần nhất là 1.5 và 1.4922, và kết quả bị làm tròn về 1.5. Dù có thêm bao nhiêu bước như vậy, $$v$$ vẫn đứng ở 1.5.

Tổng quát, nửa khoảng cách giữa hai số bf16 liền nhau bằng 0.2 đến 0.4% của $$v$$, và thay đổi nào nhỏ hơn mức đó thì bị làm tròn mất. Khi $$v$$ cần giảm, thay đổi nhiều nhất là $$0.001\,v$$, tức 0.1%, vì $$g^2$$ không thể nhỏ hơn 0. Mức này luôn quá nhỏ. Khi $$v$$ cần tăng, $$0.001\,(g^2 - v)$$ chỉ đạt $$0.002\,v$$ khi $$g^2 = 3v$$, và chỉ đạt $$0.004\,v$$ khi $$g^2 = 5v$$. Vì vậy một $$v$$ lưu ở bf16 có thể tăng sau những gradient lớn nhưng không bao giờ giảm lại được.

Với $$\beta_2$$ nhỏ hơn, mỗi thay đổi đủ lớn để không bị mất: với $$\beta_2 = 0.95$$, cùng bước đó cho $$0.95 \cdot 1.5 = 1.425$$, được bf16 lưu thành 1.4219. DeepSeek-V3, một LLM có 671 tỉ tham số, được huấn luyện với $$\beta_2 = 0.95$$ và lưu $$m$$ và $$v$$ ở bf16 mà không thấy chất lượng giảm, nhưng trọng số chính vẫn ở fp32 ([báo cáo](https://arxiv.org/abs/2412.19437), mục 3.3).

## Loss scaling {#loss-scaling}
**Vấn đề.** Một gradient bằng $$10^{-8}$$ nhỏ hơn số subnormal nhỏ nhất của fp16 ($$2^{-24} \approx 6.0 \times 10^{-8}$$), nên fp16 lưu nó thành 0. Trọng số vì thế không nhận được cập nhật nào từ nó, dù bạn huấn luyện bao nhiêu bước.

**Cách khắc phục.** Nhân loss với một số lớn $$S$$ trước lượt lan truyền ngược. Mọi gradient lớn lên $$S$$ lần, đủ lớn để fp16 lưu được. Trước khi cập nhật, chia lại cho $$S$$ trong fp32, nơi các số rất nhỏ không thành vấn đề. Với gradient $$10^{-8}$$:

| $$S$$ | gradient sau khi nhân | fp16 lưu thành | chia cho $$S$$ trong fp32 | sai số |
|---|---|---|---|---|
| 1 (không nhân) | $$10^{-8}$$ | 0 | 0 | 100% |
| 1,024 | $$1.024 \times 10^{-5}$$ | $$1.0252 \times 10^{-5}$$ (subnormal) | $$1.0012 \times 10^{-8}$$ | 0.1% |
| $$2^{16} = 65{,}536$$ | $$6.5536 \times 10^{-4}$$ | $$6.5517 \times 10^{-4}$$ (normal) | $$0.99972 \times 10^{-8}$$ | 0.03% |

Giá trị được lưu không bao giờ chính xác tuyệt đối, vì fp16 làm tròn nó. Loss scaling chỉ cần nâng gradient lên vùng mà khoảng cách giữa các số nhỏ so với nó. Với $$S = 1{,}024$$, giá trị sau khi nhân vẫn nằm trong vùng subnormal, nơi các số cách nhau $$6.0 \times 10^{-8}$$; với $$S = 65{,}536$$, nó là một số fp16 bình thường.

**Giới hạn.** $$S$$ không thể lớn tùy ý, vì các gradient lớn cũng bị nhân lên. Với $$S = 65{,}536$$, một gradient bằng $$2 \times 10^{-3}$$ thành $$131$$, vẫn ổn, nhưng một gradient bằng 1.0 thành 65,536, vượt giá trị lớn nhất của fp16 là 65,504, và bị tràn trên (overflow). Khi đó bước này bị bỏ qua và $$S$$ giảm một nửa. Dynamic scaling giữ $$S$$ lớn nhất có thể mà không bị tràn.

Hình 3 cho thấy vì sao điều này quan trọng trong một mạng thật: một phần lớn gradient nằm dưới số nhỏ nhất của fp16, trong khi phần lớn khoảng giá trị phía trên của fp16 lại bỏ trống.

<figure class="nb-fig">
<img src="/assets/img/notebook/mixed-precision-gradient-histogram.png" alt="Histogram độ lớn gradient của activation trên trục log2 từ âm 60 đến dương 16, với phần trăm số giá trị trên trục log. Một cột cao ở số không chiếm 67 phần trăm. Các giá trị còn lại tạo thành một cái bướu có tâm gần 2 mũ âm 28. Một vạch đỏ ở 2 mũ âm 24 đánh dấu nơi giá trị thành số không trong FP16, một vạch xanh ở 2 mũ âm 14 là điểm kết thúc của vùng denormal, và khoảng biểu diễn được kéo dài tới 2 mũ 15, không có gradient nào lớn hơn khoảng 2 mũ âm 10." width="560" loading="lazy">
<figcaption>Hình 3. Gradient của loss theo các activation, thu được khi huấn luyện SSD, một mạng tìm vật thể trong ảnh, bằng fp32. Chúng được xếp theo độ lớn trên trục log₂: −24 nghĩa là 2⁻²⁴. Ngoài các giá trị đúng bằng không (cột bên trái, 67%), phần lớn giá trị nằm bên trái vạch đỏ 2⁻²⁴ và sẽ bị ép về không trong fp16, phần còn lại hầu hết nằm trong vùng subnormal; không giá trị nào tiến gần tới đỉnh khoảng giá trị của fp16 ở 2¹⁵. Nhân loss với S = 2ᵏ sẽ dịch mọi giá trị sang phải k lũy thừa của hai, vào vùng biểu diễn được (các cột rộng hẹp khác nhau; phần lớn rộng hai đơn vị trên trục log₂). Ở fp16, mạng này phân kỳ khi không có loss scaling, và chỉ cần S = 8 là khớp với fp32. Vì 8 = 2³, hệ số này chỉ cứu được các gradient nằm giữa 2⁻²⁷ và 2⁻²⁴. Vậy các gradient đó quan trọng cho việc huấn luyện, còn các gradient nhỏ hơn thì không.
<span class="nb-credit">Nguồn: Micikevicius et al. (2018), <a href="https://arxiv.org/abs/1710.03740">Mixed Precision Training</a>, Fig. 3.</span></figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="loss-scaling" data-config='{"scale":1}'></div>
<figcaption>Thử xem: một histogram minh họa độ lớn gradient (mỗi lũy thừa của hai là một cột), đặt cạnh những gì fp16 lưu được. Khi chưa nhân hệ số, hơn một nửa số gradient bị ép về không. Tăng hệ số loss scale S: mọi cột dịch sang phải log₂ S; khoảng 2¹²–2¹⁶ thì gần như không còn gì bị tràn dưới, còn tới 2²⁴ thì các gradient lớn nhất tràn thành inf, và đó là tín hiệu để dynamic loss scaling giảm S một nửa. Chuyển sang bf16 thì ở hệ số nào cũng không mất gì.</figcaption>
</figure>

**bf16 không chính xác hơn fp16.** Nó kém chính xác hơn: 8 bit có nghĩa, khoảng 2.4 chữ số thập phân, so với 11 bit, khoảng 3.3 chữ số, ở fp16. Ưu điểm của nó là khoảng giá trị rộng. Gradient không thành 0 và giá trị lớn không thành `inf`, nên huấn luyện được mà không cần loss scaling.

## Bộ nhớ cho mỗi tham số {#memory-per-parameter}
Mỗi tham số cần trọng số, gradient, cùng $$m$$ và $$v$$ của Adam. Một số fp32 chiếm 4 byte (B) và một số bf16 chiếm 2. Tính cho mỗi tham số, khi huấn luyện với [[Momentum and Adam|Adam]]:

| | trọng số | gradient | bản chính | Adam $$m, v$$ | tổng |
|---|---|---|---|---|---|
| huấn luyện fp32 | 4 B | 4 B | — | 8 B | 16 B |
| hỗn hợp (bf16) | 2 B | 2 B | 4 B | 8 B | 16 B |

Vậy mixed precision không tiết kiệm bộ nhớ ở đây. Cả hai hàng đều cộng lại thành 16 byte mỗi tham số, và với mô hình 7 tỉ tham số thì đó là $$7 \times 10^9 \times 16 = 112$$ GB. Nó tiết kiệm ở hai chỗ khác. Các activation phải giữ cho lượt lan truyền ngược chỉ còn một nửa kích thước. Và các phép nhân ma trận chạy trên Tensor Core: A100 đạt khoảng 312 TFLOP/s ở bf16 (312 nghìn tỉ phép toán dấu phẩy động mỗi giây) và khoảng 19.5 TFLOP/s ở fp32 thường, chênh nhau 16 lần.

## Các phép rút gọn vẫn ở fp32 {#reductions-stay-in-fp32}
Tổng của hàng nghìn số bf16 mà bản thân nó cũng giữ ở bf16 thì sai tới vài phần trăm ([[Floating-Point Numbers]], Hình 2), vì các số hạng nhỏ bị làm tròn mất khi cộng vào một tổng đã lớn. Vì vậy softmax, các phép chuẩn hóa và loss nên chạy bằng fp32. **Cộng dồn gradient** (gradient accumulation) cũng thế: khi một batch không vừa bộ nhớ, nó được chia thành các micro-batch nhỏ hơn, và gradient của chúng được cộng lần lượt.

Quá trình huấn luyện Nemotron 3 Ultra của NVIDIA (một LLM có 550 tỉ tham số, 2026) cho thấy điều gì xảy ra nếu làm khác đi. Để giảm lượng dữ liệu phải truyền giữa các GPU, nhóm phát triển chuyển việc cộng dồn gradient của lớp đầu ra từ fp32 sang bf16. Lớp này còn nhận gradient từ hai loss phụ, mỗi loss chỉ được nhân với 0.05, và ở bf16 các số hạng nhỏ này bị làm tròn mất khi cộng với số hạng chính. Loss phân kỳ sau khoảng 8 nghìn tỉ token; quay về một checkpoint trước đó và dùng lại fp32 thì quá trình huấn luyện ổn định trở lại ([báo cáo](https://arxiv.org/abs/2606.15007), mục 2.7).

## autocast và GradScaler trong PyTorch {#autocast-and-gradscaler-in-pytorch}
PyTorch chia công thức này cho hai công cụ. `autocast` chọn độ chính xác cho từng phép toán: matmul và tích chập chạy bằng 16 bit; softmax, LayerNorm và loss chạy bằng fp32. `GradScaler` lo phần dynamic loss scaling. Trong code, `.cuda()` chuyển dữ liệu lên GPU, `AdamW` là Adam có weight decay, và `clip_grad_norm_` thu nhỏ gradient nếu độ dài của nó vượt 1.0. Các chú thích trong code nhắc tới [các bước ở trên](#one-mixed-precision-training-step).

```python
model = Net().cuda()                                  # tham số fp32: đây là bản chính
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)  # nên m và v cũng ở fp32
scaler = torch.amp.GradScaler("cuda")                 # chỉ cho fp16; S bắt đầu từ 65536

for x, y in loader:
    x, y = x.cuda(), y.cuda()
    with torch.autocast("cuda", dtype=torch.float16):
        loss = F.cross_entropy(model(x), y)           # bước 1-2: matmul fp16, loss fp32
    scaler.scale(loss).backward()                     # bước 3-4: gradient nhân với S
    scaler.unscale_(opt)                              # bước 5: chia cho S, tìm inf
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt)                                  # bước 6, bỏ qua nếu có inf
    scaler.update()                                   # chỉnh S: giảm một nửa hoặc tăng dần
    opt.zero_grad()
```

Với bf16, viết `dtype=torch.bfloat16` và bỏ scaler: `loss.backward()`, clip gradient, rồi `opt.step()`. Ở đây chính các tham số là bản chính fp32, và gradient của chúng cũng ở fp32, nên tổng vẫn là 4 + 4 + 8 = 16 byte mỗi tham số; các bản trọng số 16 bit chỉ tồn tại trong lượt lan truyền xuôi và ngược.

Đừng gọi `model.half()` hay `model.bfloat16()` ở đây. Làm vậy là ép kiểu chính các tham số; gradient và trạng thái Adam cũng đổi theo, và khi không còn bản fp32 nào thì bạn quay về huấn luyện hoàn toàn bằng 16 bit, tức đường xanh lá ở Hình 2.

## Xuống dưới bf16 {#going-below-bf16}
- Với [[Data Parallelism|song song dữ liệu]], mỗi GPU xử lý một phần của batch, rồi gradient được cộng lại trên mọi GPU (phép all-reduce). Việc này thường làm bằng bf16, nhờ đó lượng dữ liệu phải truyền chỉ bằng một nửa so với fp32. [[ZeRO and FSDP]] chia nhỏ (shard) trọng số chính fp32 và trạng thái Adam ra các GPU. Phần này chiếm 4 + 8 = 12 trong 16 byte mỗi tham số ở trên.
- [[Quantization|Lượng tử hóa]] đẩy cùng ý tưởng này đi xa hơn cho suy luận (inference), tức khi dùng mô hình đã huấn luyện xong. Lúc đó không còn cập nhật nên không cần bản chính, và trọng số có thể lưu thành số nguyên 8 bit hoặc 4 bit (int8, int4).
- Huấn luyện fp8, làm được trên H100 và các GPU mới hơn, dùng cùng công thức. fp8 có khoảng giá trị rất hẹp, nên mỗi tensor, hoặc mỗi khối nhỏ của tensor, có một hệ số scale riêng: giống loss scaling, nhưng áp dụng riêng cho từng tensor. DeepSeek-V3 được huấn luyện theo cách này, với matmul fp8 và trọng số chính fp32. Các GPU mà họ dùng chỉ giữ khoảng 14 bit khi cộng các tích fp8, nên cứ 128 số hạng thì tổng riêng phần lại được chuyển sang fp32.
- Matmul 4 bit là bước mới nhất: Nemotron 3 Ultra được pretrain trên 20 nghìn tỉ token bằng [[Quantization#MXFP4 and NVFP4|NVFP4]], một định dạng dấu phẩy động 4 bit, còn embedding, các phép chiếu của attention (các ma trận tạo ra query, key, value và đầu ra) và 16 lớp cuối trong tổng số 108 lớp thì ở độ chính xác cao hơn.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Với mô hình 13B huấn luyện bằng Adam mixed precision, trọng số và gradient bf16 chiếm bao nhiêu GB, còn bản chính fp32 và trạng thái Adam chiếm bao nhiêu?</summary>

Trọng số và gradient bf16 chiếm 2 + 2 = 4 byte mỗi tham số, tức $$13 \times 10^9 \times 4 = 52$$ GB. Bản chính cùng $$m, v$$ chiếm 4 + 8 = 12 byte, tức $$13 \times 10^9 \times 12 = 156$$ GB. Tổng cộng là 208 GB. Ba phần tư trạng thái huấn luyện là phần sổ sách fp32, nên ZeRO và FSDP chia nhỏ phần này trước tiên.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Nếu lượt forward chỉ dùng trọng số bf16, tại sao vẫn phải giữ một bản fp32?</summary>

Vì các bước cập nhật được cộng dồn ở đó. Một bước cập nhật thông thường nhỏ hơn nhiều so với nửa khoảng cách giữa hai số bf16 gần trọng số ($$0.0039$$ quanh 1.0), nên cộng thẳng vào trọng số bf16 thì nó bị làm tròn mất và mô hình ngừng học. Ở fp32, một trăm bước cập nhật $$5 \times 10^{-4}$$ cộng lại thành 0.05, và bản bf16 ép kiểu từ đó mang theo tiến triển này ([Vì sao trọng số chính phải ở fp32](#why-the-master-weights-must-be-fp32)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một đồng nghiệp chuyển từ fp32 sang Adam mixed precision để nhét vừa một mô hình đang hết bộ nhớ vì tham số và trạng thái optimizer. Cách đó có giúp được không?</summary>

Không. Mixed precision vẫn cần 16 byte mỗi tham số, bằng với huấn luyện fp32: trọng số và gradient 16 bit tiết kiệm được 4 byte, rồi bản chính fp32 lại cộng thêm đúng 4 byte đó. Nó giảm một nửa activation và cho phép nhân ma trận chạy trên Tensor Core, còn bộ nhớ cho tham số thì cần chia nhỏ ([[ZeRO and FSDP]]) hoặc giảm số tham số cần huấn luyện ([Bộ nhớ](#memory-per-parameter)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Khi huấn luyện fp16, gradient lớn nhất khoảng 0.5 và gradient nhỏ nhất còn quan trọng khoảng $$10^{-7}$$. Loss scale $$S$$ là lũy thừa của 2 lớn nhất nào không gây tràn, và nó có cứu được các gradient nhỏ không?</summary>

$$S = 2^{16} = 65{,}536$$: gradient lớn nhất thành $$0.5 \times 65{,}536 = 32{,}768$$, dưới giá trị lớn nhất 65,504 của fp16, còn $$2^{17}$$ sẽ cho 65,536 và bị tràn. Gradient nhỏ nhất thành $$10^{-7} \times 65{,}536 \approx 6.6 \times 10^{-3}$$, một số fp16 bình thường, cao hơn rất xa số subnormal nhỏ nhất, $$6 \times 10^{-8}$$. Vậy câu trả lời là có, các gradient nhỏ được cứu.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một lượt huấn luyện chuyển từ fp16 sang bf16. Phần nào trong công thức thường bỏ được, và những phần nào phải giữ?</summary>

Bỏ được loss scaling: bf16 có cùng phạm vi số mũ với fp32, nên gradient hiếm khi tràn dưới. Trọng số chính fp32 và các phép rút gọn fp32 (softmax, chuẩn hóa, loss) phải giữ lại, vì bf16 còn kém chính xác hơn fp16: 8 bit có nghĩa so với 11. Trạng thái optimizer thường cũng được giữ ở fp32 vì lý do đó.

</details>

## Tìm hiểu thêm {#learn-more}
- [Mixed Precision Training (Micikevicius et al.)](https://arxiv.org/abs/1710.03740): công thức gốc (trọng số chính fp32, loss scaling, cộng dồn fp32), kèm histogram gradient cho thấy vì sao cần loss scaling.
- [PyTorch: Automatic Mixed Precision examples](https://pytorch.org/docs/stable/notes/amp_examples.html): vẫn vòng lặp này, thêm cộng dồn gradient, gradient penalty và nhiều mô hình hoặc optimizer.
- [Hugging Face, The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): phần về huấn luyện mixed precision (fp16, bf16, fp8) và cách tính bộ nhớ.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): bài giảng về tính toán tài nguyên, nói về các định dạng số thực, bộ nhớ và mixed precision.
