---
title: Mixed-Precision Training
subtitle: "Huấn luyện với độ chính xác hỗn hợp"
updated: 2027-01-01
order: 3
tags: [numerics, training]
aliases: [Mixed Precision]
---
> **Vì sao quan trọng?** GPU nhân số 16 bit nhanh hơn số 32 bit nhiều lần, và activation 16 bit chỉ tốn một nửa bộ nhớ. Nhưng nếu huấn luyện hoàn toàn bằng 16 bit thì các cập nhật nhỏ và gradient nhỏ sẽ bị mất. Huấn luyện mixed precision (độ chính xác hỗn hợp) làm phần tính ma trận nặng bằng bf16 hoặc fp16, còn vài phần nhạy cảm về số học thì giữ ở fp32. Đây là cách mặc định để huấn luyện mọi mô hình lớn, kể cả mọi LLM hiện đại.

**Cần biết trước:** [[Floating-Point Numbers]] · [[Numerical Stability]] · [[Backpropagation]] · [[Momentum and Adam]]<br>**Đọc tiếp:** [[Quantization]] · [[Tensor Cores]] · [[FLOPs and Memory of a Transformer]] · [[Data Parallelism]] · [[Debugging Training]]
{: .nb-path}

## Máy tính bỏ túi và cuốn sổ cái ghi bằng mực {#a-pocket-calculator-and-a-ledger-in-ink}
Hãy hình dung một người kế toán cẩn thận: anh ấy tính nháp bằng máy tính bỏ túi, nhưng ghi sổ cái bằng mực. Rất nhiều phép tính trung gian (các phép nhân ma trận ở lượt lan truyền xuôi và ngược (forward/backward pass)) chỉ cần 2–3 chữ số có nghĩa là đủ. Còn **sổ cái**, tức chính các trọng số, nơi nhận hàng triệu cập nhật rất nhỏ, thì không chịu được như vậy: trong bf16, $$1.0 + 0.001$$ bị làm tròn lại thành $$1.0$$, nên một mô hình chỉ dùng 16 bit có thể đơn giản là ngừng học.

Vì thế ta giữ hai bản trọng số: một **bản chính (master copy) fp32** để nhận cập nhật, và một **bản 16 bit** để tính toán. Với fp16 còn một vấn đề thứ hai, đó là khoảng giá trị (range) quá hẹp; vấn đề này được giải quyết bằng **loss scaling** (nhân loss lên một hệ số).

## Một bước huấn luyện mixed precision {#one-mixed-precision-training-step}
Một bước huấn luyện gồm (Hình 1):

1. Ép kiểu (cast) trọng số chính fp32 sang bf16 (hoặc fp16).
2. Lan truyền xuôi với đầu vào 16 bit; [[How a GPU Works#Tensor Cores|Tensor Core]] cộng dồn các tích vô hướng bằng fp32. Các phép rút gọn (reduction) nhạy cảm (softmax, thống kê của bước chuẩn hóa, loss) chạy bằng fp32 ([[Numerical Stability]]).
3. Chỉ với fp16: nhân loss với một hệ số $$S$$ (ví dụ $$2^{16}$$) trước khi lan truyền ngược. Theo [[Chain Rule|quy tắc chuỗi]], mọi gradient cũng được nhân với $$S$$, nhờ đó các gradient rất nhỏ được nâng lên vào khoảng biểu diễn được của fp16.
4. Lan truyền ngược bằng 16 bit cho ra gradient $$S\, \nabla L$$.
5. Chia lại cho S (unscale) bằng fp32: $$g = (S \nabla L)/S$$. Nếu có giá trị nào là `inf`/`NaN` thì bỏ qua bước này và giảm $$S$$ đi một nửa; sau nhiều bước tốt liên tiếp (ví dụ 2000 bước) thì nhân đôi $$S$$ (**dynamic loss scaling**).
6. Cập nhật trọng số chính fp32 bằng optimizer; các trạng thái của optimizer ($$m$$ và $$v$$ của [[Momentum and Adam|Adam]]) cũng ở fp32.

Với **bf16**, bước 3 thường không cần: bf16 có khoảng số mũ giống fp32, nên gradient hiếm khi bị tràn dưới (underflow). Đó là lý do chính khiến bf16 thay thế fp16 khi huấn luyện mô hình lớn trên các GPU cỡ A100/H100.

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
<figcaption>Hình 1. Một bước mixed precision. Phần tính ma trận tốn kém (màu cam) chạy bằng 16 bit; trọng số chính, loss và bước cập nhật của optimizer (màu xanh) vẫn ở fp32. Hệ số loss scale S cần cho fp16, thường không cần cho bf16.</figcaption>
</figure>

## Vì sao trọng số chính phải ở fp32 {#why-the-master-weights-must-be-fp32}
Một trọng số $$w = 1.0$$ nhận cập nhật $$5 \times 10^{-4}$$ ở mỗi bước, trong 100 bước.

- Chỉ dùng bf16: khoảng cách tới số kế tiếp phía trên 1.0 là $$2^{-7} = 0.0078$$, một nửa khoảng đó là $$0.0039 > 0.0005$$, nên mọi phép cộng đều bị làm tròn về 1.0. Sau 100 bước, $$w = 1.0$$: mô hình không học được gì.
- Có bản chính fp32: $$w = 1.0 + 100 \times 0.0005 = 1.05$$ (fp32 cho 1.0499964). Khi cast sang bf16 cho lượt lan truyền xuôi tiếp theo, nó thành 1.046875. Bản dùng để tính toán thì thô, nhưng những gì mô hình đã học vẫn được giữ lại.

Việc mất cập nhật xảy ra thật khi huấn luyện. Ở Hình 2, một mô hình nhận dạng giọng nói huấn luyện bằng số học fp16 mà không có bản chính fp32 kết thúc với loss cao hơn hẳn baseline fp32, còn lần chạy có bản chính thì khớp với baseline.

<figure class="nb-fig">
<img src="/assets/img/notebook/mixed-precision-master-copy-curves.png" alt="Chi phí huấn luyện theo số epoch, từ 0 đến 20, của ba lần chạy, gồm đường huấn luyện và các điểm trên tập dev. Baseline fp32 (xanh dương) và mixed precision có bản trọng số fp32 (cam) cùng giảm xuống khoảng 5. Mixed precision không có bản trọng số fp32 (xanh lá) giảm chậm hơn và chững lại quanh 10 đến 11 trên tập huấn luyện và khoảng 8 trên tập dev." width="520" loading="lazy">
<figcaption>Hình 2. Huấn luyện một mô hình nhận dạng tiếng Quan Thoại bằng fp32 (xanh dương), bằng số học fp16 có trọng số chính fp32 (cam), và bằng fp16 không có trọng số chính (xanh lá); đường liền là chi phí huấn luyện, chấm là chi phí trên tập dev. Có bản chính thì các đường khớp với baseline; không có nó, các cập nhật nhỏ bị làm tròn mất và mô hình chững lại ở mức chi phí cao hơn nhiều.
<span class="nb-credit">Nguồn: Micikevicius et al. (2018), <a href="https://arxiv.org/abs/1710.03740">Mixed Precision Training</a>, Fig. 2(a).</span></figcaption>
</figure>

**Các trạng thái của optimizer cũng ở fp32.** [[Momentum and Adam|Adam]] giữ một trung bình chạy $$v$$ của bình phương gradient. Hai định dạng 16 bit làm hỏng nó theo hai cách khác nhau.

Trong fp16, các con số quá nhỏ. Bình phương gradient thường nhỏ hơn $$10^{-8}$$, và chính $$\epsilon = 10^{-8}$$ của Adam cũng bị làm tròn về 0.

Trong bf16, khoảng giá trị thì đủ, nhưng các thay đổi lại quá nhỏ. Với $$\beta_2 = 0.999$$, mỗi bước làm $$v$$ thay đổi một lượng $$0.001\,(g^2 - v)$$. Lấy $$v = 1.5$$ và một bước có gradient bằng 0. Giá trị mới đáng lẽ là 1.4985, nhưng hai số bf16 gần nhất là 1.5 và 1.4922, nên nó bị làm tròn về 1.5. Dù có thêm bao nhiêu bước như vậy, $$v$$ vẫn đứng ở 1.5.

Tổng quát, nửa khoảng cách giữa hai số bf16 liền nhau bằng 0.2 đến 0.4% của $$v$$, nên thay đổi đó bị làm tròn mất trừ khi $$g^2$$ lớn ít nhất gấp 3 đến 5 lần $$v$$. Một $$v$$ lưu ở bf16 có thể tăng nhưng không bao giờ giảm lại được.

Với $$\beta_2$$ nhỏ hơn, mỗi thay đổi đủ lớn để không bị mất: với $$\beta_2 = 0.95$$, cùng bước đó cho 1.425, được bf16 lưu thành 1.4219. DeepSeek-V3 huấn luyện với $$\beta_2 = 0.95$$ và lưu $$m$$ và $$v$$ ở bf16 mà không thấy thiệt hại gì, nhưng trọng số chính vẫn ở fp32 ([báo cáo](https://arxiv.org/abs/2412.19437), mục 3.3).

## Loss scaling {#loss-scaling}
**Vấn đề.** Một gradient bằng $$10^{-8}$$ nhỏ hơn số subnormal nhỏ nhất của fp16 ($$2^{-24} \approx 6.0 \times 10^{-8}$$), nên fp16 lưu nó thành 0. Trọng số vì thế không nhận được cập nhật nào từ nó, dù bạn huấn luyện bao nhiêu bước.

**Cách khắc phục.** Nhân loss với một số lớn $$S$$ trước lượt lan truyền ngược. Mọi gradient lớn lên $$S$$ lần, đủ lớn để fp16 lưu được. Trước khi cập nhật, chia lại cho $$S$$ trong fp32, nơi các số rất nhỏ không thành vấn đề. Với gradient $$10^{-8}$$:

| $$S$$ | gradient sau khi nhân | fp16 lưu thành | chia cho $$S$$ trong fp32 | sai số |
|---|---|---|---|---|
| 1 (không nhân) | $$10^{-8}$$ | 0 | 0 | 100% |
| 1,024 | $$1.024 \times 10^{-5}$$ | $$1.0252 \times 10^{-5}$$ (subnormal) | $$1.0012 \times 10^{-8}$$ | 0.1% |
| $$2^{16} = 65{,}536$$ | $$6.5536 \times 10^{-4}$$ | $$6.5517 \times 10^{-4}$$ (normal) | $$0.99972 \times 10^{-8}$$ | 0.03% |

**Giới hạn.** $$S$$ không thể lớn tùy ý, vì các gradient lớn cũng bị nhân lên. Với $$S = 65{,}536$$, một gradient bằng $$2 \times 10^{-3}$$ thành $$131$$, vẫn ổn, nhưng mọi giá trị lớn hơn khoảng 1.0 sẽ vượt 65,504 và tràn trên (overflow). Khi đó bước này bị bỏ qua và $$S$$ giảm một nửa. Dynamic scaling giữ $$S$$ lớn nhất có thể mà không bị tràn.

Hình 3 cho thấy vì sao điều này quan trọng trong một mạng thật: một phần lớn gradient nằm dưới số nhỏ nhất của fp16, trong khi phần lớn khoảng giá trị phía trên của fp16 lại bỏ trống.

<figure class="nb-fig">
<img src="/assets/img/notebook/mixed-precision-gradient-histogram.png" alt="Histogram độ lớn gradient của activation trên trục log2 từ âm 60 đến dương 16, với phần trăm số giá trị trên trục log. Một cột cao ở số không chiếm 67 phần trăm. Các giá trị còn lại tạo thành một cái bướu có tâm gần 2 mũ âm 28. Một vạch đỏ ở 2 mũ âm 24 đánh dấu nơi giá trị thành số không trong FP16, một vạch xanh ở 2 mũ âm 14 là điểm kết thúc của vùng denormal, và khoảng biểu diễn được kéo dài tới 2 mũ 15, không có gradient nào lớn hơn khoảng 2 mũ âm 10." width="560" loading="lazy">
<figcaption>Hình 3. Gradient của activation thu được khi huấn luyện mô hình phát hiện vật thể SSD bằng fp32, xếp theo độ lớn (log₂). Ngoài các giá trị đúng bằng không (cột bên trái, 67%), phần lớn giá trị nằm bên trái vạch đỏ 2⁻²⁴ và sẽ bị ép về không trong fp16, phần còn lại hầu hết nằm trong vùng subnormal; không giá trị nào tiến gần tới đỉnh khoảng giá trị của fp16 ở 2¹⁵. Nhân loss với S = 2ᵏ sẽ dịch mọi giá trị sang phải k lũy thừa của hai, vào vùng biểu diễn được (các cột rộng hẹp khác nhau; phần lớn rộng hai đơn vị trên trục log₂). Ở fp16, mạng này phân kỳ khi không có loss scaling, và chỉ cần S = 8 là khớp với fp32: các gradient nằm giữa 2⁻²⁷ và 2⁻²⁴ là quan trọng, còn các gradient nhỏ hơn thì không.
<span class="nb-credit">Nguồn: Micikevicius et al. (2018), <a href="https://arxiv.org/abs/1710.03740">Mixed Precision Training</a>, Fig. 3.</span></figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="loss-scaling" data-config='{"scale":1}'></div>
<figcaption>Thử xem: một histogram minh họa độ lớn gradient (mỗi lũy thừa của hai là một cột), đặt cạnh những gì fp16 lưu được. Khi chưa nhân hệ số, hơn một nửa số gradient bị ép về không. Tăng hệ số loss scale S: mọi cột dịch sang phải log₂ S; khoảng 2¹²–2¹⁶ thì gần như không còn gì bị tràn dưới, còn tới 2²⁴ thì các gradient lớn nhất tràn thành inf, và đó là tín hiệu để dynamic loss scaling giảm S một nửa. Chuyển sang bf16 thì ở hệ số nào cũng không mất gì.</figcaption>
</figure>

**bf16 không chính xác hơn fp16.** bf16 có độ chính xác thấp hơn (8 so với 11 bit có nghĩa); nó thắng nhờ khoảng giá trị rộng và ổn định, chứ không phải nhờ độ chính xác của từng giá trị.

## Bộ nhớ cho mỗi tham số {#memory-per-parameter}
Số byte cho mỗi tham số khi huấn luyện với [[Momentum and Adam|Adam]]:

| | trọng số | gradient | bản chính | Adam $$m, v$$ | tổng |
|---|---|---|---|---|---|
| huấn luyện fp32 | 4 B | 4 B | — | 8 B | 16 B |
| hỗn hợp (bf16) | 2 B | 2 B | 4 B | 8 B | 16 B |

Điều bất ngờ: bộ nhớ gắn với tham số vẫn *y như cũ*, 16 byte mỗi tham số (112 GB cho một mô hình 7B). Cái lợi nằm ở chỗ khác: activation chỉ còn một nửa kích thước, và các phép matmul chạy trên Tensor Core. Trên A100, bf16 đạt khoảng 312 TFLOP/s, so với khoảng 19.5 TFLOP/s của fp32 thường.

## Các phép rút gọn vẫn ở fp32 {#reductions-stay-in-fp32}
Cộng hàng nghìn số bf16 bằng bf16 sẽ mất gần hết các chữ số; softmax, các phép chuẩn hóa, loss và việc cộng dồn gradient qua các micro-batch nên làm bằng fp32.

Nemotron 3 Ultra của NVIDIA (550B tham số, 2026) cho thấy điều gì xảy ra nếu làm khác đi. Để giảm lượng dữ liệu phải truyền, nhóm phát triển chuyển việc cộng dồn gradient của lớp đầu ra từ fp32 sang bf16. Lớp này còn nhận gradient từ hai loss phụ, mỗi loss có trọng số 0.05, và ở bf16 các số hạng nhỏ này bị làm tròn mất khi cộng với số hạng chính. Loss phân kỳ sau khoảng 8 nghìn tỉ token; quay về một checkpoint trước đó và dùng lại fp32 thì quá trình huấn luyện ổn định trở lại ([báo cáo](https://arxiv.org/abs/2606.15007), mục 2.7).

## autocast và GradScaler trong PyTorch {#autocast-and-gradscaler-in-pytorch}
PyTorch chia công thức này cho hai công cụ. `autocast` chọn độ chính xác cho từng phép toán: matmul và tích chập chạy bằng 16 bit; softmax, LayerNorm và loss chạy bằng fp32. `GradScaler` lo phần dynamic loss scaling. Các chú thích trong code nhắc tới [các bước ở trên](#one-mixed-precision-training-step).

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
- [[Data Parallelism|Song song dữ liệu]] dùng all-reduce để tổng hợp gradient giữa các GPU, thường bằng bf16 để giảm một nửa lượng dữ liệu phải truyền; ZeRO/FSDP chia nhỏ (shard) trọng số chính fp32 và trạng thái Adam, tức 12 trong 16 byte mỗi tham số ở trên.
- [[Quantization|Lượng tử hóa]] đẩy cùng ý tưởng này đi xa hơn cho suy luận: không cần bản chính, nên trọng số có thể giảm xuống int8 hoặc int4.
- Huấn luyện fp8 trên các GPU cỡ H100 dùng cùng công thức, với hệ số scale riêng cho từng tensor hoặc từng khối nhỏ của tensor; về bản chất đó là loss scaling áp dụng cho mọi tensor. DeepSeek-V3 (671B tham số) được huấn luyện theo cách này, với matmul fp8 và trọng số chính fp32. Các GPU mà họ dùng chỉ giữ khoảng 14 bit khi cộng các tích fp8, nên cứ 128 số hạng thì tổng riêng phần lại được chuyển sang fp32.
- Matmul 4 bit là bước mới nhất: Nemotron 3 Ultra được pretrain trên 20 nghìn tỉ token bằng [[Quantization#MXFP4 and NVFP4|NVFP4]], còn embedding, các phép chiếu của attention và 16 lớp cuối trong tổng số 108 lớp thì ở độ chính xác cao hơn.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Với mô hình 13B huấn luyện bằng Adam mixed precision, trọng số và gradient bf16 chiếm bao nhiêu GB, còn bản chính fp32 và trạng thái Adam chiếm bao nhiêu?</summary>

Trọng số và gradient bf16 chiếm $$13 \times 10^9 \times 4 = 52$$ GB; bản chính cùng $$m, v$$ chiếm $$13 \times 10^9 \times 12 = 156$$ GB, tổng cộng 208 GB. Ba phần tư trạng thái huấn luyện là phần sổ sách fp32, nên ZeRO và FSDP chia nhỏ phần này trước tiên.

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

$$S = 2^{16} = 65{,}536$$: gradient lớn nhất thành 32,768, dưới 65,504, còn $$2^{17}$$ sẽ cho 65,536 và bị tràn. Gradient nhỏ nhất thành $$6.6 \times 10^{-3}$$, một số fp16 bình thường, cao hơn rất xa ngưỡng tràn dưới $$6 \times 10^{-8}$$.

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
