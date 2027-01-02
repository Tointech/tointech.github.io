---
title: Activation Checkpointing
updated: 2027-01-02
order: 8
tags: [scaling, memory]
aliases: [Gradient Checkpointing, Rematerialization]
---
> **Vì sao quan trọng?** Backpropagation cần các giá trị trung gian của forward pass, gọi là *activation*. Với Transformer, chúng tăng theo batch size, độ dài chuỗi và độ sâu, và nhanh chóng chiếm nhiều bộ nhớ hơn cả trọng số. Một mô hình 7 tỉ tham số (7B) có 14 GB trọng số, mỗi số 2 byte, nhưng cần khoảng 18 GB activation cho một chuỗi 4096 token, và 146 GB cho một chuỗi 32k token. Rải trọng số, gradient và trạng thái optimizer ra nhiều GPU ([[ZeRO and FSDP]]) không làm activation nhỏ đi. Activation checkpointing chỉ lưu một ít activation và tính lại phần còn lại trong backward pass. Cách này giảm bộ nhớ activation từ 10 lần trở lên, đổi lấy khoảng một phần ba tính toán thêm. Kỹ thuật này được bật trong gần như mọi lần huấn luyện với context dài hoặc mô hình lớn.

**Cần biết trước:** [[Backpropagation]] · [[FLOPs and Memory of a Transformer]] · [[ZeRO and FSDP]] · [[Kernels and Compilers]]<br>**Đọc tiếp:** [[FlashAttention]]
{: .nb-path}

## Vì sao forward pass phải ghi nhớ {#why-the-forward-pass-must-remember}
Xét một lớp tuyến tính $$Y = XW$$ bên trong một mạng, với đầu vào $$X$$ và trọng số $$W$$. Gọi loss là $$\mathcal{L}$$. Trong backward pass, thuật toán [[Backpropagation|backpropagation]] nhận gradient của loss theo đầu ra của lớp, $$G = \partial \mathcal{L} / \partial Y$$, và tính

$$
\frac{\partial \mathcal{L}}{\partial W} = X^\top G, \qquad \frac{\partial \mathcal{L}}{\partial X} = G W^\top .
$$

Gradient theo trọng số cần $$X$$, tức *đầu vào của lớp từ forward pass*. Các phép toán khác cũng cần giữ một thứ gì đó, vì đạo hàm của chúng phụ thuộc vào nó: GELU cần đầu vào, softmax cần đầu ra, còn dropout cần mask (bản ghi cho biết số nào đã bị đặt về không). Backward pass đi qua các lớp theo thứ tự ngược lại, lớp cuối trước, nên mỗi tensor như vậy phải được giữ từ lúc forward pass tạo ra nó cho tới khi backward pass đi đến nó. Ở thời điểm đỉnh, ngay khi backward pass bắt đầu, tất cả chúng cùng nằm trong bộ nhớ.

### Với Transformer thì là bao nhiêu? {#how-much-is-that-for-a-transformer}
Bài [[FLOPs and Memory of a Transformer#Activation memory|bộ nhớ activation]] đếm lượng này cho một lớp Transformer với kích thước ẩn $$d$$, $$a$$ head, độ dài chuỗi $$s$$ và $$b$$ chuỗi trong micro-batch, mỗi số 2 byte. Cộng mọi thứ mà lớp phải giữ lại, ta được

$$
\text{per layer: } 34\, sbd + 5\, a s^2 b \ \text{bytes} .
$$

Số hạng $$5as^2b$$ đến từ attention: mỗi head có một điểm cho mỗi cặp token, tức $$s^2$$ điểm, và softmax cùng dropout làm việc trên các điểm này. [[FlashAttention]], chủ đề của bài tiếp theo, tính attention mà không lưu chúng, nên khi dùng nó, chi phí là $$34\,sbd$$ mỗi lớp. Lấy một mô hình 7B ($$d = 4096$$, $$L = 32$$ lớp) và một chuỗi ($$b = 1$$). Với $$s = 4096$$, một lớp cần $$34 \cdot 4096 \cdot 4096 \approx 0.57 \times 10^9$$ byte:

| context $$s$$ | mỗi lớp $$34\,sbd$$ | cả 32 lớp |
|---|---|---|
| 4,096 | 0.57 GB | 18.3 GB |
| 32,768 | 4.6 GB | 146 GB |

So với trạng thái huấn luyện (trọng số, gradient và trạng thái optimizer): nó cần 16 byte cho mỗi tham số, tức 112 GB với 7B, và FSDP rải nó ra 8 GPU, mỗi GPU 14 GB. Ở context 4k token, activation của một chuỗi đã lớn hơn con số đó; ở 32k, một chuỗi không vừa trên một GPU 80 GB. DDP, ZeRO và FSDP không giúp được chuyện này, vì ở cả ba, mỗi GPU chạy toàn bộ mô hình trên các chuỗi của riêng nó.

## Đổi tính toán lấy bộ nhớ {#trade-compute-for-memory}
Cùng một đầu vào và cùng trọng số thì luôn cho ra cùng các activation. Vì vậy, activation nào cũng có thể vứt đi rồi tính lại sau, miễn là ta giữ lại một activation ở phía trước để bắt đầu từ đó. Đó là **activation checkpointing** (còn gọi là gradient checkpointing hay rematerialization):

1. **Forward pass.** Chia $$L$$ lớp thành các đoạn. Chạy forward pass như bình thường, nhưng bên trong một đoạn, giải phóng mọi giá trị trung gian ngay khi phép toán kế tiếp đã dùng xong. Chỉ giữ đầu vào của mỗi đoạn, gọi là *checkpoint*.
2. **Backward pass.** Khi backward pass đến một đoạn, chạy lại forward pass của đoạn đó từ checkpoint của nó, lần này giữ mọi giá trị trung gian, rồi chạy backward pass của đoạn và giải phóng chúng.

Tại mỗi thời điểm, bộ nhớ chỉ chứa activation đầy đủ của một đoạn, cộng với các checkpoint.

### Checkpoint ở mọi lớp {#checkpointing-every-layer}
Lựa chọn thông thường cho Transformer là mỗi lớp một đoạn. Checkpoint là đầu vào của lớp: mỗi token trong $$sb$$ token có một vector $$d$$ số, nên có $$sbd$$ số, chiếm $$2sbd$$ byte. Bộ nhớ đỉnh là toàn bộ checkpoint cộng với activation đầy đủ của một lớp khi nó đang được tính lại:

$$
M_{\text{ckpt}} = \underbrace{2sbd \cdot L}_{\text{layer inputs}} + \underbrace{34\,sbd}_{\text{one layer, recomputed}} = (2L + 34)\, sbd ,
$$

so với $$34\,sbd \cdot L$$ khi không checkpoint. Với $$L = 32$$:

$$
\frac{2 \cdot 32 + 34}{34 \cdot 32} = \frac{98}{1088} \approx 0.09 .
$$

Như vậy bộ nhớ ít đi 11 lần. Với mô hình 7B và 4096 token, các checkpoint chiếm $$2 \cdot 4096 \cdot 4096 \cdot 32$$ byte, tức 1.07 GB. Cộng 0.57 GB cho lớp đang được tính lại, tổng là khoảng 1.6 GB thay vì 18.3 GB.

<figure class="nb-fig">
<div class="nb-widget" data-widget="parallelism" data-config='{"params_b":7,"gpus":8,"strategy":"zero3","checkpointing":true}'></div>
<figcaption>Thử xem: một mô hình 7B dùng ZeRO-3 trên 8 GPU, mỗi GPU một chuỗi 4096 token (widget giả định có FlashAttention, nên không có số hạng s²). Tắt checkpointing và phần activation màu cam tăng từ dưới 2 GB lên khoảng 19 GB; chuyển chiến lược sang DDP, khi mỗi GPU giữ đủ 112 GB trạng thái huấn luyện, và riêng phần đó đã không còn vừa 80 GB.</figcaption>
</figure>

### Chi phí của việc tính lại {#what-recomputation-costs}
Trong backward pass, forward pass của mỗi lớp chạy lần thứ hai. Với một mô hình $$N$$ tham số, forward pass tốn khoảng $$2N$$ FLOP mỗi token và backward pass khoảng $$4N$$ ([[FLOPs and Memory of a Transformer#Why training costs 6N|vì sao huấn luyện là 6N]]). Khi tính lại toàn bộ:

$$
\frac{2N + 2N + 4N}{2N + 4N} = \frac{8N}{6N} = \frac{4}{3} ,
$$

tức thêm 33% FLOP mỗi bước. Thời gian tăng thêm đo được trong thực tế cũng gần mức đó: 30% với các mạng sâu của Chen et al. (mục sau), còn Korthikanti et al. (ở dưới) đo được 39% cho một lớp của mô hình 22B và 36% với mô hình 1T. Đây là lý do các bài báo phân biệt **model FLOPs utilization** (MFU, chỉ tính $$6N$$ FLOP mà một bước cần về mặt toán học) với **hardware FLOPs utilization** (HFU, tính cả FLOP tính lại). Khi checkpoint toàn bộ, chỉ $$6N$$ trong mỗi $$8N$$ FLOP được tính vào MFU, nên một lần chạy có 50% HFU sẽ có MFU là $$50\% \times 6/8 = 37.5\%$$. Muốn so hai lần chạy xem lần nào huấn luyện nhanh hơn, hãy dùng MFU.

## Cách chia đoạn √L {#the-l-schedule}
Mỗi đoạn một lớp có phải là lựa chọn tốt nhất không? Đoạn dài thì cần ít checkpoint, nhưng cả đoạn phải nằm trong bộ nhớ khi được tính lại. Đoạn ngắn thì ngược lại. Hãy thử với một chuỗi 16 lớp, trong đó activation duy nhất của mỗi lớp là đầu ra của nó, chiếm 1 đơn vị bộ nhớ. Lưu mọi thứ tốn 16 đơn vị. Với các đoạn 4 lớp, có $$16/4 = 4$$ checkpoint, và đoạn đang được tính lại thêm 4 đơn vị nữa, tổng cộng 8. Với các độ dài đoạn $$k$$ khác:

| số lớp mỗi đoạn $$k$$ | checkpoint | đoạn đang được tính lại | đỉnh |
|---|---|---|---|
| 1 | 16 | 1 | 17 |
| 2 | 8 | 2 | 10 |
| 4 | 4 | 4 | 8 |
| 8 | 2 | 8 | 10 |
| 16 | 1 | 16 | 17 |

Lựa chọn tốt nhất nằm ở giữa, $$k = 4 = \sqrt{16}$$, và nó giảm bộ nhớ còn một nửa.

Chen et al. ("Training Deep Nets with Sublinear Memory Cost", 2016) đã trả lời câu hỏi này cho một chuỗi lớp tổng quát. Giả sử mỗi lớp giữ activation kích thước $$A$$ khi lưu đầy đủ, và một checkpoint (đầu vào của một lớp) có kích thước $$c$$ (trong bảng, cả hai đều là 1 đơn vị). Với các đoạn gồm $$k$$ lớp, có $$L/k$$ checkpoint, và mỗi lúc chỉ một đoạn $$k$$ lớp được tính lại:

$$
M(k) = \frac{L}{k}\, c + k A .
$$

Số hạng đầu giảm khi $$k$$ tăng, số hạng sau tăng. Cho đạo hàm bằng không:

$$
\frac{dM}{dk} = -\frac{L c}{k^2} + A = 0
\quad \Longrightarrow \quad
k^\star = \sqrt{\frac{L c}{A}} ,
$$

và thế ngược lại,

$$
M(k^\star) = \frac{L c}{\sqrt{Lc/A}} + \sqrt{\frac{Lc}{A}}\, A = 2\sqrt{L c A} .
$$

Với một chuỗi đơn giản trong đó activation duy nhất của mỗi lớp là đầu ra của nó ($$c = A$$), $$k^\star = \sqrt{L}$$ và bộ nhớ giảm từ $$LA$$ xuống $$2\sqrt{L}\,A$$: **bộ nhớ tăng theo $$\sqrt{L}$$ thay vì $$L$$**. Chi phí tính toán không phụ thuộc vào $$k$$: dù đoạn dài bao nhiêu, mỗi lớp cũng được tính lại đúng một lần, nên cái giá luôn là thêm một forward pass.

Chen et al. đã kiểm tra dự đoán này trên các mạng residual từ 100 đến 1,000 lớp (Hình 1). Với huấn luyện thông thường, bộ nhớ tăng tỉ lệ thuận với độ sâu. Dùng lại phần bộ nhớ không còn cần đến sẽ giảm nó đi một hệ số hằng, nhưng nó vẫn tăng tỉ lệ thuận. Với các checkpoint đặt như ở trên, mà bài báo gọi là kế hoạch dưới tuyến tính (sublinear plan), số lớp gấp mười chỉ cần bộ nhớ gấp khoảng 2.5 lần (từ khoảng 1.6 lên 4 GB), không xa con số $$\sqrt{10} \approx 3.2$$ của công thức.

<figure class="nb-fig">
<img src="/assets/img/notebook/activation-checkpointing-sublinear-memory.svg" alt="Biểu đồ log-log của bộ nhớ feature map trung gian tính bằng GB theo số lớp, từ khoảng 100 đến 1024, cho các mạng residual sâu. Bốn đường thẳng song song có độ dốc một: không tối ưu từ khoảng 16 đến 150 GB, inplace, sharing, và drop bn, relu từ khoảng 4.5 đến 34 GB. Một đường thoải hơn nhiều, sublinear plan, chỉ tăng từ khoảng 1.6 đến 4 GB." width="480" loading="lazy">
<figcaption>Hình 1. Bộ nhớ cho activation (feature map) của các mạng residual sâu theo độ sâu, trên trục log-log, nơi một lũy thừa L^n là một đường thẳng có độ dốc n. Khi không tối ưu, khi dùng phép toán tại chỗ (in-place, đầu ra ghi đè lên đầu vào) và khi chia sẻ bộ nhớ, bộ nhớ tăng tỉ lệ thuận với số lớp: các đường song song có độ dốc 1, chỉ dịch xuống một hệ số hằng. Kế hoạch checkpoint √L (xanh dương) thoải hơn nhiều, có độ dốc gần với ½ như dự đoán ở trên, vì √L là L mũ ½.
<span class="nb-credit">Nguồn: Chen et al. (2016), <a href="https://arxiv.org/abs/1604.06174">Training Deep Nets with Sublinear Memory Cost</a>, Fig. 5(a).</span></figcaption>
</figure>

### Vì sao Transformer checkpoint ở mọi lớp {#why-transformers-checkpoint-every-layer}
Trong chuỗi lớp ở trên, activation của một lớp chỉ lớn bằng đầu vào của nó. Trong một lớp Transformer, chúng lớn hơn nhiều: đầu vào là $$c = 2sbd$$ byte, nhưng activation giữ bên trong là $$A = 34\,sbd$$, gấp 17 lần. Vậy $$c/A = 2/34$$ và

$$
k^\star = \sqrt{\frac{2L}{34}} = \sqrt{\frac{L}{17}} \approx 1.4 \quad \text{for } L = 32 .
$$

Điểm tối ưu là khoảng một lớp mỗi đoạn. Một đoạn phải có số lớp nguyên, nên hãy thay $$k = 1$$ và $$k = 2$$ vào $$M(k) = (2L/k + 34k)\, sbd$$: $$M(1) = (64 + 34)\, sbd = 98\, sbd$$ và $$M(2) = (32 + 68)\, sbd = 100\, sbd$$, nên $$k = 1$$ cần ít hơn một chút ở 32 lớp. Mô hình sâu hơn có nhiều checkpoint hơn, nên ở đó đoạn dài hơn lại tốt hơn: ở $$L = 80$$, $$M(1) = 194\, sbd$$ và $$M(2) = 148\, sbd$$, nên cứ hai lớp đặt một checkpoint sẽ tiết kiệm được khoảng một phần tư. Phần lớn các thư viện huấn luyện vẫn checkpoint ở mọi lớp, vì cách này đơn giản và phần chênh lệch là nhỏ so với mức giảm 11 lần đã có.

<figure class="nb-fig">
<svg viewBox="0 0 520 270" width="520" role="img" aria-label="Bộ nhớ activation đỉnh theo độ dài đoạn checkpoint, với 32 lớp">
<line class="grid" x1="70" y1="220.0" x2="490" y2="220.0"/><text class="ts" x="64" y="224.0" text-anchor="end">0.00</text>
<line class="grid" x1="70" y1="174.5" x2="490" y2="174.5"/><text class="ts" x="64" y="178.5" text-anchor="end">0.25</text>
<line class="grid" x1="70" y1="129.1" x2="490" y2="129.1"/><text class="ts" x="64" y="133.1" text-anchor="end">0.50</text>
<line class="grid" x1="70" y1="83.6" x2="490" y2="83.6"/><text class="ts" x="64" y="87.6" text-anchor="end">0.75</text>
<line class="grid" x1="70" y1="38.2" x2="490" y2="38.2"/><text class="ts" x="64" y="42.2" text-anchor="end">1.00</text>
<line class="ax" x1="70" y1="220" x2="490" y2="220"/><line class="ax" x1="70" y1="20" x2="70" y2="220"/>
<line class="ax" x1="70.0" y1="220" x2="70.0" y2="224"/><text class="ts tc" x="70.0" y="236">1</text>
<line class="ax" x1="154.0" y1="220" x2="154.0" y2="224"/><text class="ts tc" x="154.0" y="236">2</text>
<line class="ax" x1="238.0" y1="220" x2="238.0" y2="224"/><text class="ts tc" x="238.0" y="236">4</text>
<line class="ax" x1="322.0" y1="220" x2="322.0" y2="224"/><text class="ts tc" x="322.0" y="236">8</text>
<line class="ax" x1="406.0" y1="220" x2="406.0" y2="224"/><text class="ts tc" x="406.0" y="236">16</text>
<line class="ax" x1="490.0" y1="220" x2="490.0" y2="224"/><text class="ts tc" x="490.0" y="236">32</text>
<text class="ts tc" x="280.0" y="254">số lớp mỗi đoạn k (thang log)</text>
<text class="ts" x="20" y="14">bộ nhớ đỉnh ÷ khi không checkpoint</text>
<path class="c1 thick" d="M70.0,32.5 L75.3,40.0 L80.6,47.3 L85.9,54.1 L91.3,60.7 L96.6,66.9 L101.9,72.9 L107.2,78.5 L112.5,83.9 L117.8,89.1 L123.2,93.9 L128.5,98.6 L133.8,103.0 L139.1,107.2 L144.4,111.1 L149.7,114.9 L155.1,118.4 L160.4,121.8 L165.7,124.9 L171.0,127.9 L176.3,130.7 L181.6,133.4 L187.0,135.8 L192.3,138.1 L197.6,140.3 L202.9,142.3 L208.2,144.1 L213.5,145.8 L218.9,147.4 L224.2,148.8 L229.5,150.1 L234.8,151.2 L240.1,152.2 L245.4,153.1 L250.8,153.8 L256.1,154.5 L261.4,155.0 L266.7,155.3 L272.0,155.6 L277.3,155.7 L282.7,155.7 L288.0,155.6 L293.3,155.3 L298.6,155.0 L303.9,154.5 L309.2,153.8 L314.6,153.1 L319.9,152.2 L325.2,151.2 L330.5,150.1 L335.8,148.8 L341.1,147.4 L346.5,145.8 L351.8,144.1 L357.1,142.3 L362.4,140.3 L367.7,138.1 L373.0,135.8 L378.4,133.4 L383.7,130.7 L389.0,127.9 L394.3,124.9 L399.6,121.8 L404.9,118.4 L410.3,114.9 L415.6,111.1 L420.9,107.2 L426.2,103.0 L431.5,98.6 L436.8,93.9 L442.2,89.1 L447.5,83.9 L452.8,78.5 L458.1,72.9 L463.4,66.9 L468.7,60.7 L474.1,54.1 L479.4,47.3 L484.7,40.0 L490.0,32.5"/>
<path class="c2 thick" d="M70.0,203.6 L75.3,203.8 L80.6,204.0 L85.9,204.1 L91.3,204.3 L96.6,204.3 L101.9,204.4 L107.2,204.4 L112.5,204.4 L117.8,204.4 L123.2,204.3 L128.5,204.2 L133.8,204.1 L139.1,203.9 L144.4,203.7 L149.7,203.5 L155.1,203.2 L160.4,202.9 L165.7,202.6 L171.0,202.3 L176.3,201.9 L181.6,201.5 L187.0,201.0 L192.3,200.5 L197.6,200.0 L202.9,199.4 L208.2,198.8 L213.5,198.2 L218.9,197.5 L224.2,196.7 L229.5,195.9 L234.8,195.1 L240.1,194.2 L245.4,193.3 L250.8,192.3 L256.1,191.3 L261.4,190.2 L266.7,189.1 L272.0,187.9 L277.3,186.6 L282.7,185.3 L288.0,183.9 L293.3,182.4 L298.6,180.9 L303.9,179.3 L309.2,177.6 L314.6,175.8 L319.9,174.0 L325.2,172.0 L330.5,170.0 L335.8,167.9 L341.1,165.6 L346.5,163.3 L351.8,160.8 L357.1,158.3 L362.4,155.6 L367.7,152.8 L373.0,149.9 L378.4,146.8 L383.7,143.6 L389.0,140.2 L394.3,136.7 L399.6,133.0 L404.9,129.2 L410.3,125.2 L415.6,121.0 L420.9,116.6 L426.2,112.0 L431.5,107.2 L436.8,102.2 L442.2,97.0 L447.5,91.5 L452.8,85.8 L458.1,79.8 L463.4,73.6 L468.7,67.0 L474.1,60.2 L479.4,53.1 L484.7,45.6 L490.0,37.8"/>
<circle class="f1" cx="280.0" cy="155.7" r="4.5"/><text class="t" x="280.0" y="143.7" text-anchor="middle">k = √32 ≈ 5.7: 0.35</text>
<circle class="f2" cx="70.0" cy="203.6" r="4.5"/><text class="t" x="78.0" y="195.6">k = 1: 0.09</text>
<text class="ts" x="165.6" y="107.3">các lớp bằng nhau</text>
<text class="ts" x="371.1" y="178.9">lớp Transformer</text>
</svg>
<figcaption>Hình 2. Bộ nhớ activation đỉnh khi đặt checkpoint sau mỗi k lớp, với 32 lớp, so với khi lưu tất cả. Xanh dương: một chuỗi các lớp giống nhau, mỗi lớp chỉ có activation là đầu ra; điểm tối ưu k = √32 ≈ 5.7 giữ lại 35% bộ nhớ. Cam: các lớp Transformer, có activation bên trong gấp 17 lần đầu vào; điểm tối ưu gần k = 1 và chỉ giữ lại 9%.</figcaption>
</figure>

Áp dụng ý tưởng này một cách đệ quy (checkpoint bên trong các đoạn, rồi bên trong các đoạn con) sẽ khiến bộ nhớ chỉ tăng theo $$\log L$$, còn tính toán tăng theo $$L \log L$$ thay vì $$L$$, vì các lớp được tính lại nhiều lần. Chen et al. cũng mô tả cách này. Trong thực tế, cách checkpoint theo từng lớp đã tiết kiệm bộ nhớ đến mức đệ quy hiếm khi đáng với những forward pass chạy thêm.

## Tính lại có chọn lọc {#selective-recomputation}
Tính lại toàn bộ vứt đi mọi activation bên trong một lớp. Nhưng có activation chiếm nhiều bộ nhớ mà chỉ cần ít FLOP để tính lại, và có activation thì ngược lại. Tốt hơn là tính lại loại thứ nhất và lưu loại thứ hai.

### Điểm attention {#the-attention-scores}
Điểm attention, tức số hạng $$5as^2b$$, là trường hợp rõ nhất: khi context dài, chúng là activation lớn nhất, mà lại rẻ để tính lại. Tính lại chúng nghĩa là làm lại phần lõi của attention từ query, key và value $$Q$$, $$K$$, $$V$$ đã lưu: phép nhân ma trận (matmul) $$QK^\top$$ cho ra các điểm, softmax, và phép nhân với $$V$$.

Rẻ đến mức nào? Hai phép nhân của phần lõi tốn $$2bs^2d$$ FLOP mỗi phép, tổng là $$4bs^2d$$. Forward pass của cả lớp tốn $$24bsd^2 + 4bs^2d$$, trong đó $$24bsd^2$$ là cho các ma trận trọng số. Khi $$s = d$$, hai con số này có tỉ lệ 4 trên $$24 + 4 = 28$$. Cả một bước huấn luyện tốn bằng ba forward pass ($$6N$$ so với $$2N$$), tức $$3 \cdot 28 = 84$$ trên cùng thang đó, nên làm lại phần lõi thêm $$4/84 \approx 4.8\%$$. Trong trường hợp tổng quát:

$$
\frac{4bs^2d}{3\,(24bsd^2 + 4bs^2d)} = \frac{s}{3\,(6d + s)} ,
$$

với $$s = d = 4096$$ thì bằng đúng $$1/21 \approx 4.8\%$$ vừa tính.

Korthikanti et al. ("Reducing Activation Recomputation in Large Transformer Models", [arXiv 2205.05198](https://arxiv.org/abs/2205.05198)) gọi đây là **selective activation recomputation** (tính lại activation có chọn lọc): chỉ tính lại phần lõi attention và lưu mọi thứ khác. Cách này loại bỏ số hạng $$5as^2b$$ với vài phần trăm tính toán thêm, thay vì 33%. Họ kết hợp nó với tensor parallelism và sequence parallelism ([[Tensor and Pipeline Parallelism#What gets divided|Những gì được chia nhỏ]]), vốn chia công việc của mỗi lớp cho $$t$$ GPU. Khi đó phần $$34\,sbd$$ còn lại cũng được chia, và mỗi GPU giữ $$34\,sbd / t$$ cho mỗi lớp.

[[FlashAttention]] cũng tính lại đúng như vậy bên trong phần mã backward pass của chính nó, nên khi dùng FlashAttention, điểm attention không bao giờ được lưu.

<figure class="nb-fig">
<img src="/assets/img/notebook/activation-checkpointing-selective-attention.png" alt="Sơ đồ khối của một lớp self-attention: đầu vào X, một lớp tuyến tính XW tạo ra Q, K và V, phép nhân ma trận giữa Q và K, softmax, dropout, và phép nhân với V cho ra đầu ra Y. Một đường viền đỏ nét đứt bao quanh Q, K, V, hai phép nhân, softmax và dropout." width="600" loading="lazy">
<figcaption>Hình 3. Vùng của một khối self-attention mà cách tính lại có chọn lọc bỏ đi (đường đỏ nét đứt): phép matmul tính điểm, softmax, dropout và phép nhân với V. Những phép này tạo ra các tensor s × s của số hạng 5as²b, nhưng tính lại từ Q, K và V đã lưu thì rất rẻ; phép chiếu tuyến tính nằm ngoài vùng này được giữ lại.
<span class="nb-credit">Nguồn: Korthikanti et al. (2022), <a href="https://arxiv.org/abs/2205.05198">Reducing Activation Recomputation in Large Transformer Models</a>, Fig. 3.</span></figcaption>
</figure>

### Các phép toán từng phần tử {#pointwise-ops}
Trong phần $$34\,sbd$$ còn lại, một số tensor là đầu ra của matmul (Q, K, V, đầu ra attention, phép chiếu lên của MLP), và tính lại chúng nghĩa là làm lại một phép matmul. Số khác đến từ các phép toán từng phần tử (pointwise), tức những phép xử lý riêng từng số hoặc từng token, trên những tensor vốn đã được lưu: đầu ra của GELU (8 trong 34) từ đầu vào của GELU, hai đầu ra LayerNorm đưa vào matmul (4) từ đầu vào của LayerNorm, và các mask của dropout (2) từ trạng thái đã lưu của bộ sinh số ngẫu nhiên. Tính lại $$8 + 4 + 2 = 14$$ phần này chỉ tốn vài FLOP cho mỗi số, trong khi một phép matmul tốn hàng nghìn, và nó giảm bộ nhớ mỗi lớp từ $$34\,sbd$$ xuống khoảng $$20\,sbd$$.

Quy tắc này, lưu đầu ra matmul và tính lại các phép toán từng phần tử, có sẵn trong các thư viện phổ biến. Trong PyTorch, bạn chọn nó bằng `create_selective_checkpoint_contexts` ([Trong PyTorch](#in-pytorch)). Trình biên dịch của PyTorch, `torch.compile`, tự chọn gần giống như vậy khi gộp các phép toán từng phần tử thành một chương trình GPU ([[Kernels and Compilers]]). Trong JAX, thư viện của Google cho các chương trình trên mảng, đó là `jax.checkpoint` với `policy=jax.checkpoint_policies.dots_with_no_batch_dims_saveable`. Đừng nhầm chính sách này với `checkpoint_dots`, cũng của JAX, vốn lưu mọi phép nhân ma trận, kể cả điểm attention $$s \times s$$.

Hình 4 so sánh không tính lại, tính lại có chọn lọc và tính lại toàn bộ cho một mô hình 8 tỉ tham số khi chuỗi dài dần.

<figure class="nb-fig">
<img src="/assets/img/notebook/activation-checkpointing-recompute-memory.svg" alt="Ba ô hình gồm các cột chồng cho một mô hình 8B ở độ dài chuỗi 1024, 2048, 4096 và 8192, với tiêu đề Recomputation None, selective và full. Mỗi cột chồng tham số mô hình, gradient và trạng thái optimizer, cộng lại khoảng 100 GB, cùng activation màu cam; một vạch đỏ đánh dấu 80 GB. Khi không tính lại, activation tăng lên khoảng 350 GB ở 8192 token; với tính lại có chọn lọc chúng ở dưới khoảng 35 GB; với tính lại toàn bộ chúng gần như không thấy được." width="680" loading="lazy">
<figcaption>Hình 4. Bộ nhớ ước tính của một mô hình 8B (không chia nhỏ) theo độ dài chuỗi, với ba chính sách tính lại. Khi không tính lại, activation (cam) tăng theo bình phương độ dài chuỗi vì điểm attention, và chiếm phần lớn ở 8192 token. Tính lại có chọn lọc loại bỏ số hạng đó và chỉ để lại một phần nhỏ tăng tuyến tính; tính lại toàn bộ xóa gần hết bộ nhớ activation, với giá là thêm cả một forward pass. Chỉ riêng tham số, gradient và trạng thái optimizer đã vượt vạch 80 GB, và đó là vấn đề mà [[ZeRO and FSDP]] giải quyết.
<span class="nb-credit">Nguồn: Tazi et al. (2025), <a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook">The Ultra-Scale Playbook: Training LLMs on GPU Clusters</a>, "Activation recomputation". Apache-2.0.</span></figcaption>
</figure>

## Trong PyTorch {#in-pytorch}
Trong PyTorch, bạn gọi mỗi block Transformer thông qua hàm `checkpoint`:

```python
from torch.utils.checkpoint import checkpoint

class Model(nn.Module):
    def forward(self, x):
        for block in self.blocks:
            x = checkpoint(block, x, use_reentrant=False)   # lưu x, tính lại block
        return self.head(x)
```

Bên trong `checkpoint`, forward pass của block chạy mà không lưu các giá trị trung gian; chỉ `x` và các đối số của block được giữ lại. Trong backward pass, autograd (phần của PyTorch lo tính gradient) chạy lại block rồi tính gradient của nó. Những điểm cần biết:

- **Luôn truyền `use_reentrant=False`.** PyTorch có hai phiên bản checkpointing, và đối số này chọn giữa chúng. PyTorch khuyên dùng phiên bản với `False`, và một bản phát hành sau này sẽ báo lỗi nếu bạn không chọn. Phiên bản này cũng dừng tính lại ngay khi đã có đủ các tensor mà backward pass cần.
- **Tính ngẫu nhiên phải lặp lại y hệt.** Dropout trong forward pass chạy lại phải rút ra đúng mask cũ. `checkpoint` lưu trạng thái của bộ sinh số ngẫu nhiên (RNG) trước lần chạy đầu và khôi phục nó khi tính lại (mặc định `preserve_rng_state=True`).
- **Tác dụng phụ xảy ra hai lần.** Mọi thứ mà forward pass thay đổi ngoài đầu ra của nó, như một bộ đếm hay các trung bình trượt mà batch normalization giữ về đầu vào của nó, sẽ được cập nhật thêm một lần khi tính lại.
- **Với FSDP**, việc tính lại cần trọng số đầy đủ của block. FSDP vốn đã gom chúng lại trước backward pass của block, nên nếu FSDP và `checkpoint` đều làm việc theo từng block Transformer, việc tính lại chỉ thêm FLOP chứ không thêm giao tiếp.
- **Với pipeline parallelism**, các lớp được chia thành $$p$$ stage trên các GPU khác nhau. Theo lịch 1F1B, trong đó mỗi stage xen kẽ một forward pass và một backward pass, một stage giữ cùng lúc activation của tối đa $$p$$ micro-batch ([[Tensor and Pipeline Parallelism]]). Khi đó, một micro-batch còn đang chờ backward pass chỉ cần giữ đầu vào của các lớp, tốn ít bộ nhớ hơn $$34/2 = 17$$ lần so với toàn bộ activation. Thường đó chính là điều giúp các pipeline sâu vừa bộ nhớ.

Để tính lại có chọn lọc, đưa cho `checkpoint` danh sách các phép toán cần lưu đầu ra:

```python
from functools import partial
from torch.utils.checkpoint import create_selective_checkpoint_contexts

keep = [torch.ops.aten.mm.default, torch.ops.aten.addmm.default]   # lưu đầu ra matmul, tính lại phần còn lại
context_fn = partial(create_selective_checkpoint_contexts, keep)
x = checkpoint(block, x, use_reentrant=False, context_fn=context_fn)
```

Các tên bắt đầu bằng `aten` là tên nội bộ của PyTorch cho các phép toán của nó. Một lớp `nn.Linear` không có bias chạy thành `aten.mm` (một phép nhân ma trận); khi có bias, là mặc định, nó chạy thành `aten.addmm` (một phép nhân ma trận cộng thêm một phép cộng). Với cả hai trong danh sách, đầu ra của mọi lớp tuyến tính được giữ lại. Attention chạy thành một phép toán riêng: hãy thêm cả nó vào, nếu không nó sẽ bị tính lại.

## Chuyển ra CPU thay vì tính lại {#offloading-instead-of-recomputing}
Lựa chọn thứ ba là giữ mọi activation, nhưng trong bộ nhớ CPU (offloading): chép sang đó trong forward pass, và chép trở lại trước khi backward pass cần đến. Trong PyTorch, hãy chạy forward pass bên trong `with torch.autograd.graph.save_on_cpu(pin_memory=True):`. Cách này không tốn FLOP, nhưng các lần sao chép đi qua PCIe, đường nối giữa CPU và GPU. Chúng có thể chạy trong lúc GPU tính toán. Vì vậy câu hỏi là các lần sao chép của một lớp có xong trong thời gian lớp đó tính hay không.

Xét một lớp của mô hình 7B ở $$s = 4096$$, $$b = 1$$ trên một A100 đạt 40% của mức đỉnh 312 TFLOP/s, tức khoảng $$1.25 \times 10^{14}$$ FLOP/s. Forward pass của nó là $$24bsd^2 + 4bs^2d \approx 1.9 \times 10^{12}$$ FLOP, mất khoảng 15 ms. Đường PCIe của A100 (phiên bản 4.0, 16 làn) chở được khoảng 32 GB/s:

- chuyển toàn bộ $$34\,sbd = 570$$ MB activation của lớp mất khoảng 18 ms, lâu hơn phần tính toán của lớp, nên GPU sẽ phải chờ;
- chỉ chuyển checkpoint, $$2sbd = 34$$ MB, mất khoảng 1 ms, nên xong từ lâu trước khi lớp tính xong.

Vì vậy có thể kết hợp offloading và checkpointing: checkpoint ở mọi lớp và chuyển các checkpoint ra CPU. Khi đó GPU chỉ giữ activation của một lớp cộng với vài checkpoint đang được chép. Lượng này hầu như không phụ thuộc vào số lớp, và cái giá vẫn là thêm một forward pass. Nhờ vậy có thể huấn luyện trên các chuỗi rất dài với ít GPU hơn.

## Khi nào nên bật {#when-to-turn-it-on}
Checkpointing tốn tính toán thật, nên chỉ đáng dùng khi bộ nhớ là thứ giới hạn bạn:

- **Context ngắn, đủ bộ nhớ.** Mô hình 7B dùng FSDP trên 8 GPU còn trống khoảng $$80 - 14 = 66$$ GB mỗi GPU. Không checkpoint thì vừa 3 chuỗi 4096 token (mỗi chuỗi 18.3 GB, tổng 55 GB), tức micro-batch 12k token, đã đủ lớn để các phép matmul chạy gần mức đỉnh. Có checkpoint thì vừa khoảng 40 chuỗi (mỗi chuỗi 1.64 GB), nhưng số FLOP mà GPU làm được mỗi giây hầu như không hơn so với 3 chuỗi. Mỗi token sẽ tốn thêm khoảng một phần ba thời gian mà chẳng được gì. Hãy để tắt, hoặc chỉ dùng tính lại có chọn lọc.
- **Context dài.** Ở $$s = 32{,}768$$, một chuỗi cần 146 GB nếu không checkpoint. Có checkpoint: $$2 \cdot 32{,}768 \cdot 4096 \cdot 32 \approx 8.6$$ GB checkpoint cộng 4.6 GB cho một lớp, khoảng 13 GB. Chừng đó vừa GPU, nên ở đây chỉ có checkpointing thì mới huấn luyện được ([[Long Context]]).
- **Mô hình lớn.** Chúng có nhiều lớp hơn và lớp rộng hơn, còn một stage pipeline giữ cùng lúc activation của nhiều micro-batch. Vì vậy checkpoint toàn bộ hoặc có chọn lọc là tiêu chuẩn ở đó.

Nếu thiếu bộ nhớ, hãy thử lần lượt: FlashAttention, không cần thêm tính toán; rồi tính lại có chọn lọc các phép toán rẻ; rồi checkpoint toàn bộ ở mọi lớp; rồi chuyển các checkpoint ra CPU. Bạn cũng có thể thu nhỏ micro-batch và cộng gradient của nhiều micro-batch trước mỗi lần cập nhật (gradient accumulation), miễn là ở kích thước nhỏ hơn GPU vẫn chạy gần mức đỉnh.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình cỡ 13B có $$d = 5120$$ và $$L = 40$$ lớp, dùng FlashAttention. Một chuỗi 4096 token cần bao nhiêu bộ nhớ activation khi không checkpoint, và khi checkpoint ở mọi lớp?</summary>

Ở đây $$b = 1$$, nên $$sbd = 4096 \cdot 5120 \approx 2.1 \times 10^7$$. Không checkpoint thì cần $$34\,sbd \cdot 40 \approx 28.5$$ GB. Checkpoint ở mọi lớp thì cần $$(2 \cdot 40 + 34)\, sbd = 114\, sbd \approx 2.4$$ GB, ít hơn khoảng 12 lần.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Chuyển từ DDP sang ZeRO-3 trên 8 GPU làm trạng thái huấn luyện trên mỗi GPU giảm tám lần. Vì sao bộ nhớ activation trên mỗi GPU lại không giảm chút nào?</summary>

ZeRO và FSDP chia nhỏ trọng số, gradient và trạng thái optimizer, nhưng mỗi GPU vẫn chạy forward và backward của cả mô hình trên các chuỗi của riêng nó, nên vẫn giữ toàn bộ activation của các chuỗi đó. Chỉ có tính lại, micro-batch nhỏ hơn, hoặc chia activation của từng chuỗi ra nhiều GPU (tensor parallelism và sequence parallelism) mới giảm được chúng.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Lượt chạy A báo mức sử dụng FLOP 50% khi checkpoint toàn bộ; lượt chạy B báo 42% khi không checkpoint. Lượt nào huấn luyện nhanh hơn trên mỗi token?</summary>

Lượt B, nếu con số 50% của A có tính cả lượt forward chạy lại (hardware FLOPs utilization). Tính lại toàn bộ tốn $$8N$$ FLOP mỗi token cho $$6N$$ FLOP mà bước huấn luyện thực sự cần, nên model FLOPs utilization của A là $$50\% \times 6/8 = 37.5\%$$, thấp hơn 42% của B. Hãy so các lượt chạy bằng MFU ([Cái giá](#what-recomputation-costs)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với một chuỗi các lớp giống nhau, độ dài đoạn tốt nhất là $$\sqrt{L}$$, khoảng 6 với 32 lớp. Vậy tại sao Transformer lại checkpoint ở mọi lớp?</summary>

Activation bên trong một lớp Transformer ($$34\,sbd$$) gấp 17 lần đầu vào của nó ($$2sbd$$), nên tính lại một đoạn dài rất tốn bộ nhớ, còn một checkpoint tốn ít. Với $$c = 2sbd$$ cho một checkpoint và $$A = 34\,sbd$$ cho một lớp, $$k^\star = \sqrt{Lc/A} = \sqrt{32 \cdot 2/34} \approx 1.4$$; với $$k = 6$$, mức đỉnh sẽ vào khoảng $$(32/6) \cdot 2 + 6 \cdot 34 \approx 215\, sbd$$, so với $$98\, sbd$$ khi $$k = 1$$ ([Vì sao Transformer checkpoint ở mọi lớp](#why-transformers-checkpoint-every-layer)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Mô hình của bạn huấn luyện ở context 4k với micro-batch 12k token mỗi GPU, các phép matmul đã chạy gần mức đỉnh, và bộ nhớ vẫn đủ. Có nên bật checkpoint toàn bộ để nhét được micro-batch lớn hơn không?</summary>

Không. Các phép matmul đã chạy gần mức đỉnh, nên micro-batch lớn hơn hầu như không làm chúng nhanh hơn, trong khi tính lại toàn bộ tốn thêm khoảng một phần ba tính toán cho mỗi token. Mỗi token sẽ chậm đi mà chẳng được gì. Hãy để tắt, hoặc dùng tính lại có chọn lọc; chỉ bật checkpoint toàn bộ khi bộ nhớ là thứ giới hạn bạn, như khi context dài ([Khi nào nên bật](#when-to-turn-it-on)).

</details>

## Tìm hiểu thêm {#learn-more}
- Chen, Xu, Zhang and Guestrin, "Training Deep Nets with Sublinear Memory Cost" ([arXiv 1604.06174](https://arxiv.org/abs/1604.06174)): cách chia đoạn √L và phiên bản đệ quy O(log L) của nó.
- Korthikanti et al., "Reducing Activation Recomputation in Large Transformer Models" ([arXiv 2205.05198](https://arxiv.org/abs/2205.05198)): phép đếm 34sbd + 5as²b, tính lại có chọn lọc, và sequence parallelism.
- [Hugging Face, The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): phần về tính lại activation, với biểu đồ bộ nhớ của tính lại toàn bộ và tính lại có chọn lọc.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): các bài giảng về tính toán tài nguyên và hệ thống, nơi bộ nhớ activation được đếm bằng tay.
