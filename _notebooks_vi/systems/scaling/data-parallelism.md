---
title: Data Parallelism
subtitle: "Song song dữ liệu"
status: leaf
updated: 2026-12-06
order: 3
tags: [scaling, distributed]
aliases: [DDP]
---
> **Vì sao quan trọng?** Cách đơn giản nhất để huấn luyện trên nhiều GPU là đưa cho mỗi GPU một bản sao mô hình và một phần khác nhau của batch, rồi lấy trung bình các gradient. Song song dữ liệu (data parallelism) là cách gần như mọi lần huấn luyện lớn đạt được thông lượng, còn dạng chia nhỏ (shard) của nó (ZeRO / FSDP) giúp huấn luyện được cả những mô hình mà trạng thái huấn luyện (16 byte mỗi tham số) không vừa một GPU, mà không phải sửa một dòng code mô hình nào.

**Cần biết trước:** [[Stochastic Gradient Descent]] · [[Mixed-Precision Training]] · [[Memory Hierarchy and Bandwidth]] · [[FLOPs and Memory of a Transformer]]<br>**Đọc tiếp:** [[ZeRO and FSDP]] · [[Activation Checkpointing]] · [[Model Parallelism]] · [[Collective Communication]] · [[Job Schedulers and Slurm]]
{: .nb-path}

## Chia batch, không chia mô hình {#splitting-the-batch-not-the-model}
Huấn luyện một mô hình 7B trên $$2 \times 10^{12}$$ token tốn khoảng $$8.4 \times 10^{22}$$ FLOP ([[FLOPs and Memory of a Transformer#A 7B model by hand|tính tay cho một mô hình 7B]]): khoảng 7,800 ngày trên một A100 với hiệu suất sử dụng thực tế 40%. Cách duy nhất để xong trong một tuần là dùng khoảng một nghìn GPU cùng lúc. Câu hỏi là chia việc thế nào.

Thứ dễ chia nhất là dữ liệu. Gradient của một [[Stochastic Gradient Descent|mini-batch]] là trung bình trên các mẫu, và phép lấy trung bình thì chia ra rất gọn. Vậy: đặt một bản sao đầy đủ của mô hình trên mỗi GPU trong $$p$$ GPU, đưa cho mỗi GPU $$B/p$$ mẫu khác nhau của batch, để mỗi GPU tính gradient trên các mẫu của mình, lấy trung bình $$p$$ gradient, và cho mọi GPU áp dụng cùng một bước cập nhật. Đó là **song song dữ liệu**, và trong PyTorch nó là `DistributedDataParallel` (DDP).

### Vì sao gradient trung bình đúng bằng gradient của batch lớn {#why-the-averaged-gradient-is-exactly-the-big-batch-gradient}
Gọi loss của mini-batch là trung bình các loss theo từng mẫu $$\ell_i(\theta)$$ trên một batch kích thước $$B$$:

$$
L(\theta) = \frac{1}{B} \sum_{i=1}^{B} \ell_i(\theta) .
$$

Chia batch thành $$p$$ mảnh $$S_1, \dots, S_p$$, mỗi mảnh $$B/p$$ mẫu, và để GPU $$k$$ tính loss trung bình trên mảnh của nó:

$$
L_k(\theta) = \frac{p}{B} \sum_{i \in S_k} \ell_i(\theta) .
$$

Loss đầy đủ là trung bình loss của các mảnh:

$$
\frac{1}{p} \sum_{k=1}^{p} L_k(\theta) = \frac{1}{p} \cdot \frac{p}{B} \sum_{k=1}^{p} \sum_{i \in S_k} \ell_i(\theta) = \frac{1}{B} \sum_{i=1}^{B} \ell_i(\theta) = L(\theta) .
$$

Gradient là phép toán tuyến tính, nên điều tương tự cũng đúng với gradient:

$$
\nabla L(\theta) = \frac{1}{p} \sum_{k=1}^{p} \nabla L_k(\theta) .
$$

Vậy $$p$$ GPU, mỗi GPU xử lý một batch nhỏ, rồi lấy trung bình, sẽ thực hiện **đúng một bước SGD (hoặc Adam) trên toàn bộ batch $$B$$**, chỉ sai khác do làm tròn số thực theo thứ tự cộng. Bài toán tối ưu không thay đổi gì; chỉ có thời gian chạy thực tế thay đổi.

Hai chi tiết sẽ phá vỡ đẳng thức này nếu bạn không cẩn thận:

- **Các mảnh có kích thước khác nhau.** Trong mô hình hóa ngôn ngữ, loss thường là trung bình theo *token*, và khi có padding hoặc packing, các mảnh có thể chứa số token thật $$n_k$$ khác nhau. Khi đó trung bình của các trung bình trên từng GPU không còn là trung bình toàn cục theo token. Cách sửa là all-reduce riêng tổng và số đếm (hoặc nhân mỗi $$L_k$$ với trọng số $$n_k / \sum_j n_j$$).
- **Thống kê theo batch.** [[Initialization and Normalization|Batch Normalization]] tính thống kê trên batch cục bộ của mỗi GPU, nên DDP âm thầm huấn luyện với batch BN nhỏ hơn, trừ khi bạn đồng bộ chúng (`SyncBatchNorm`). LayerNorm, thứ Transformer dùng, không gặp vấn đề này.

## Một bước huấn luyện DDP {#one-ddp-training-step}
1. **Bắt đầu giống hệt nhau.** Khi khởi động, rank 0 broadcast trọng số ban đầu của nó để mọi bản sao bắt đầu với cùng một $$\theta$$.
2. **Forward pass và backward pass** trên mảnh batch cục bộ, độc lập trên từng GPU.
3. **All-reduce** các gradient: sau bước này, GPU nào cũng giữ $$\frac{1}{p} \sum_k \nabla L_k$$.
4. **Bước optimizer** trên mọi GPU với cùng một gradient. Các bản sao luôn giống hệt nhau mà không cần gửi lại trọng số lần nào nữa.

Bước 3 là lần giao tiếp duy nhất. Phép toán của nó, **all-reduce**, cộng một buffer trên mọi GPU và để lại kết quả trên từng GPU; đây là chủ đề của bài [[Collective Communication]].

### Chi phí của all-reduce {#the-cost-of-the-all-reduce}
Với thuật toán ring, mỗi GPU gửi và nhận khoảng

$$
2 \, \frac{p - 1}{p} \, \times \text{(gradient bytes)}
$$

mỗi bước (bài [[Collective Communication]] chứng minh điều này). Hệ số này tiến tới 2 khi $$p$$ tăng, nên lượng dữ liệu truyền trên mỗi GPU hầu như không phụ thuộc vào số GPU. Đó là điều giúp song song dữ liệu mở rộng tốt.

Với một mô hình 7B có gradient bf16 (14 GB) trên 8 GPU:

$$
2 \cdot \frac{7}{8} \cdot 14\ \text{GB} = 24.5\ \text{GB per GPU per step}.
$$

Qua NVLink bên trong một server A100 (khoảng 300 GB/s mỗi chiều cho mỗi GPU), việc này tốn ít nhất khoảng 80 ms. So với phần tính toán: nếu mỗi GPU xử lý 4 chuỗi 4096 token, một bước tốn $$6 \cdot 7 \times 10^9 \cdot 16{,}384 \approx 6.9 \times 10^{14}$$ FLOP mỗi GPU, khoảng 5.5 s ở 40% của 312 TFLOP/s. Giao tiếp chỉ chiếm khoảng 1.5% thời gian của bước, kể cả khi không chồng lấp gì. Giữa các server, đường truyền chậm hơn khoảng mười lần, và đó là lúc mẹo tiếp theo phát huy tác dụng.

### Chồng lấp giao tiếp với backward pass {#overlapping-communication-with-the-backward-pass}
Backward pass tạo ra gradient theo từng lớp, từ lớp cuối về lớp đầu. Gradient của lớp cuối đã xong từ lâu trước khi gradient của lớp đầu xuất hiện. DDP tận dụng điều này: nó gom các tham số thành các **bucket** (mặc định 25 MB trong PyTorch) theo thứ tự ngược, và khởi chạy all-reduce cho một bucket ngay khi mọi gradient trong đó sẵn sàng, trong khi backward pass vẫn tiếp tục tính các lớp phía trước. Bucket là thế cân bằng giữa hai loại chi phí: all-reduce cho từng tensor sẽ phải trả độ trễ cố định của một phép tập thể hàng nghìn lần, còn một all-reduce cho tất cả thì chỉ bắt đầu được sau khi backward pass kết thúc.

<figure class="nb-fig">
<img src="/assets/img/notebook/data-parallelism-overlap-bucketing.png" alt="Hai dòng thời gian của một bước huấn luyện cho một mô hình ba lớp. Trên: phần tính toán của GPU chạy forward 0, 1, 2 và backward 2, 1, 0, còn một hàng giao tiếp bên dưới có nhiều khối all-reduce nhỏ, mỗi khối cho một tensor gradient, bắt đầu trong backward pass và tiếp tục sau đó. Dưới: cùng phần tính toán đó, nhưng chỉ có ba khối all-reduce lớn hơn, mỗi khối cho một bucket theo lớp, mỗi khối bắt đầu ngay khi backward pass của lớp đó kết thúc và khối cuối cùng kết thúc ngay sau backward pass." width="640" loading="lazy">
<figcaption>Hình 1. Chồng lấp all-reduce (tím) với backward pass (cam) cho một mô hình ba lớp. Trên: mỗi tensor gradient có một all-reduce, bắt đầu ngay khi tensor đó sẵn sàng, nên phần lớn giao tiếp đã được giấu sau backward pass, nhưng có quá nhiều phép tập thể nhỏ, mỗi phép đều phải trả độ trễ cố định. Dưới: bucket gom gradient thành một all-reduce cho mỗi lớp, ít thông điệp hơn và lớn hơn, nên giao tiếp xong sớm hơn và bước optimizer có thể bắt đầu sớm hơn.
<span class="nb-credit">Nguồn: Tazi et al. (2025), <a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook">The Ultra-Scale Playbook: Training LLMs on GPU Clusters</a>, "Data Parallelism". Apache-2.0.</span></figcaption>
</figure>

Khi mỗi bước có đủ tính toán, mọi giao tiếp trừ bucket cuối cùng đều được giấu sau backward pass. **Gradient accumulation** (cộng dồn gradient) giúp theo cùng hướng: chạy vài micro-batch, cộng dồn gradient của chúng tại chỗ (trong PyTorch, bên trong `no_sync()`), rồi all-reduce một lần. Tính toán mỗi bước tăng lên, còn giao tiếp thì không.

## Bộ nhớ đi đâu {#where-the-memory-goes}
Song song dữ liệu chia *tính toán*, nhưng không chia *bộ nhớ*: GPU nào cũng giữ toàn bộ mô hình. Với [[Momentum and Adam|Adam]] và [[Mixed-Precision Training|mixed precision]], đó là 16 byte mỗi tham số ([[FLOPs and Memory of a Transformer#Bytes per parameter|số byte mỗi tham số]]):

$$
\underbrace{2N}_{\text{bf16 weights}} + \underbrace{2N}_{\text{bf16 gradients}} + \underbrace{4N + 4N + 4N}_{\text{fp32 master copy, Adam } m, v} = 16N \text{ bytes}.
$$

Với $$N = 7 \times 10^9$$, đó là 112 GB, nhiều hơn một GPU 80 GB, khi còn chưa tính đến một activation nào. Thêm GPU cũng không giúp được: mỗi bản sao trong 8 hay 1,000 bản sao vẫn cần 112 GB. Hơn nữa, cách này lãng phí. Cả $$p$$ GPU đều giữ những bản sao giống hệt nhau của trạng thái optimizer, và bản $$m$$, $$v$$ của mỗi GPU cho một tham số chỉ được dùng cho một phép cập nhật từng phần tử nhỏ mỗi bước.

## ZeRO: chia nhỏ những gì dư thừa {#zero-shard-what-is-redundant}
Ý tưởng của ZeRO (Zero Redundancy Optimizer) là giữ nguyên phần tính toán song song dữ liệu, nhưng mỗi phần của trạng thái huấn luyện chỉ được lưu trên một GPU, và được lấy về khi cần. ZeRO có ba stage, mỗi stage chia nhỏ thêm một loại trạng thái cho $$p$$ GPU.

<figure class="nb-fig">
<svg viewBox="0 0 640 300" width="640" role="img" aria-label="Song song dữ liệu trên bốn GPU: mỗi GPU giữ một bản đầy đủ của trọng số, gradient và trạng thái optimizer; với ZeRO-3 mỗi GPU chỉ giữ một phần tư">
<text class="tb" x="10" y="18">DDP: mọi GPU giữ một bản đầy đủ (W, G, trạng thái Adam)</text>
<rect class="ax" x="10" y="28" width="147" height="92" rx="5"/>
<text class="ts" x="16" y="43">GPU 0 · mảnh dữ liệu 0</text>
<text class="ts" x="16" y="63">W</text>
<rect class="f1" fill-opacity="0.75" x="50" y="52" width="100" height="14"/>
<text class="ts" x="16" y="83">G</text>
<rect class="f1" fill-opacity="0.35" x="50" y="72" width="100" height="14"/>
<text class="ts" x="16" y="103">Adam</text>
<rect class="f3" fill-opacity="0.5" x="50" y="92" width="100" height="14"/>
<text class="ts" x="16" y="114">16N byte</text>
<rect class="ax" x="167" y="28" width="147" height="92" rx="5"/>
<text class="ts" x="173" y="43">GPU 1 · mảnh dữ liệu 1</text>
<text class="ts" x="173" y="63">W</text>
<rect class="f1" fill-opacity="0.75" x="207" y="52" width="100" height="14"/>
<text class="ts" x="173" y="83">G</text>
<rect class="f1" fill-opacity="0.35" x="207" y="72" width="100" height="14"/>
<text class="ts" x="173" y="103">Adam</text>
<rect class="f3" fill-opacity="0.5" x="207" y="92" width="100" height="14"/>
<text class="ts" x="173" y="114">16N byte</text>
<rect class="ax" x="324" y="28" width="147" height="92" rx="5"/>
<text class="ts" x="330" y="43">GPU 2 · mảnh dữ liệu 2</text>
<text class="ts" x="330" y="63">W</text>
<rect class="f1" fill-opacity="0.75" x="364" y="52" width="100" height="14"/>
<text class="ts" x="330" y="83">G</text>
<rect class="f1" fill-opacity="0.35" x="364" y="72" width="100" height="14"/>
<text class="ts" x="330" y="103">Adam</text>
<rect class="f3" fill-opacity="0.5" x="364" y="92" width="100" height="14"/>
<text class="ts" x="330" y="114">16N byte</text>
<rect class="ax" x="481" y="28" width="147" height="92" rx="5"/>
<text class="ts" x="487" y="43">GPU 3 · mảnh dữ liệu 3</text>
<text class="ts" x="487" y="63">W</text>
<rect class="f1" fill-opacity="0.75" x="521" y="52" width="100" height="14"/>
<text class="ts" x="487" y="83">G</text>
<rect class="f1" fill-opacity="0.35" x="521" y="72" width="100" height="14"/>
<text class="ts" x="487" y="103">Adam</text>
<rect class="f3" fill-opacity="0.5" x="521" y="92" width="100" height="14"/>
<text class="ts" x="487" y="114">16N byte</text>
<line class="c2 thick" x1="158" y1="74" x2="165" y2="74"/>
<polygon class="f2" points="167,74 162,70 162,78"/>
<line class="c2 thick" x1="315" y1="74" x2="322" y2="74"/>
<polygon class="f2" points="324,74 319,70 319,78"/>
<line class="c2 thick" x1="472" y1="74" x2="479" y2="74"/>
<polygon class="f2" points="481,74 476,70 476,78"/>
<path class="c2 dash" d="M598,121 L598,128 L42,128 L42,121"/>
<polygon class="f2" points="42,120 38,126 46,126"/>
<text class="ts tc" x="320" y="142">ring all-reduce gradient G sau mỗi backward pass</text>
<text class="tb" x="10" y="165">ZeRO-3 / FSDP: mỗi GPU chỉ giữ một phần tư mỗi loại</text>
<rect class="ax" x="10" y="175" width="147" height="92" rx="5"/>
<text class="ts" x="16" y="190">GPU 0 · mảnh dữ liệu 0</text>
<text class="ts" x="16" y="210">W</text>
<rect class="fm" x="50" y="199" width="100" height="14"/>
<rect class="f1" fill-opacity="0.75" x="50.0" y="199" width="25.0" height="14"/>
<text class="ts" x="16" y="230">G</text>
<rect class="fm" x="50" y="219" width="100" height="14"/>
<rect class="f1" fill-opacity="0.35" x="50.0" y="219" width="25.0" height="14"/>
<text class="ts" x="16" y="250">Adam</text>
<rect class="fm" x="50" y="239" width="100" height="14"/>
<rect class="f3" fill-opacity="0.5" x="50.0" y="239" width="25.0" height="14"/>
<text class="ts" x="16" y="261">16N/4 byte</text>
<rect class="ax" x="167" y="175" width="147" height="92" rx="5"/>
<text class="ts" x="173" y="190">GPU 1 · mảnh dữ liệu 1</text>
<text class="ts" x="173" y="210">W</text>
<rect class="fm" x="207" y="199" width="100" height="14"/>
<rect class="f1" fill-opacity="0.75" x="232.0" y="199" width="25.0" height="14"/>
<text class="ts" x="173" y="230">G</text>
<rect class="fm" x="207" y="219" width="100" height="14"/>
<rect class="f1" fill-opacity="0.35" x="232.0" y="219" width="25.0" height="14"/>
<text class="ts" x="173" y="250">Adam</text>
<rect class="fm" x="207" y="239" width="100" height="14"/>
<rect class="f3" fill-opacity="0.5" x="232.0" y="239" width="25.0" height="14"/>
<text class="ts" x="173" y="261">16N/4 byte</text>
<rect class="ax" x="324" y="175" width="147" height="92" rx="5"/>
<text class="ts" x="330" y="190">GPU 2 · mảnh dữ liệu 2</text>
<text class="ts" x="330" y="210">W</text>
<rect class="fm" x="364" y="199" width="100" height="14"/>
<rect class="f1" fill-opacity="0.75" x="414.0" y="199" width="25.0" height="14"/>
<text class="ts" x="330" y="230">G</text>
<rect class="fm" x="364" y="219" width="100" height="14"/>
<rect class="f1" fill-opacity="0.35" x="414.0" y="219" width="25.0" height="14"/>
<text class="ts" x="330" y="250">Adam</text>
<rect class="fm" x="364" y="239" width="100" height="14"/>
<rect class="f3" fill-opacity="0.5" x="414.0" y="239" width="25.0" height="14"/>
<text class="ts" x="330" y="261">16N/4 byte</text>
<rect class="ax" x="481" y="175" width="147" height="92" rx="5"/>
<text class="ts" x="487" y="190">GPU 3 · mảnh dữ liệu 3</text>
<text class="ts" x="487" y="210">W</text>
<rect class="fm" x="521" y="199" width="100" height="14"/>
<rect class="f1" fill-opacity="0.75" x="596.0" y="199" width="25.0" height="14"/>
<text class="ts" x="487" y="230">G</text>
<rect class="fm" x="521" y="219" width="100" height="14"/>
<rect class="f1" fill-opacity="0.35" x="596.0" y="219" width="25.0" height="14"/>
<text class="ts" x="487" y="250">Adam</text>
<rect class="fm" x="521" y="239" width="100" height="14"/>
<rect class="f3" fill-opacity="0.5" x="596.0" y="239" width="25.0" height="14"/>
<text class="ts" x="487" y="261">16N/4 byte</text>
</svg>
<figcaption>Hình 2. Song song dữ liệu bốn chiều. Trên: trong DDP, mọi GPU giữ toàn bộ trọng số W, gradient G và trạng thái Adam (16N byte) và làm việc trên mảnh batch của riêng mình; một ring all-reduce lấy trung bình G. Dưới: với ZeRO-3 (FSDP), GPU k chỉ sở hữu phần tư thứ k của mỗi loại, 16N/4 byte, và trọng số đầy đủ của một lớp chỉ tồn tại trong chốc lát khi lớp đó đang chạy.</figcaption>
</figure>

- **Stage 1** chia nhỏ trạng thái optimizer: all-reduce gradient trở thành một reduce-scatter (mỗi GPU nhận gradient đã cộng của phần riêng mình và cập nhật phần đó) cộng một all-gather trọng số mới, tổng số byte bằng một all-reduce. Bộ nhớ mỗi GPU: $$4N + 12N/p$$.
- **Stage 2** chia nhỏ thêm cả gradient, vẫn không tốn thêm giao tiếp: $$2N + 14N/p$$.
- **Stage 3** chia nhỏ thêm cả trọng số, gom trọng số của mỗi lớp ngay trước khi lớp đó chạy: $$16N/p$$, với lượng giao tiếp khoảng 1.5 lần DDP. **FSDP** của PyTorch cài đặt stage này.

Với mô hình 7B trên 8 GPU, mỗi GPU cần 38.5 GB (stage 1), 26.25 GB (stage 2) và 14 GB (stage 3), thay vì 112 GB. Bài [[ZeRO and FSDP]] suy ra các con số này, chi phí giao tiếp, lịch chạy theo từng lớp của FSDP có nạp trước (prefetch), offload sang CPU, và khi nào nên kết hợp chia nhỏ với tensor parallelism.

## Giới hạn của song song dữ liệu {#the-limits-of-data-parallelism}
**Activation không được chia nhỏ.** Mỗi GPU chạy toàn bộ mô hình trên micro-batch của riêng nó, nên nó lưu activation của micro-batch đó cho mọi lớp, khoảng 18 GB cho một chuỗi 4096 token của mô hình 7B ([[FLOPs and Memory of a Transformer#Activation memory|bộ nhớ activation]]). ZeRO không giảm được phần này. Công cụ ở đây là micro-batch nhỏ hơn kết hợp gradient accumulation, và **activation checkpointing**: chỉ lưu đầu vào của mỗi lớp và tính lại phần còn lại trong backward pass, với giá khoảng thêm một forward pass (tăng khoảng một phần ba tính toán).

**Batch toàn cục tăng theo $$p$$.** Batch cho mỗi bước optimizer là

$$
B = p \times (\text{micro-batch per GPU}) \times (\text{accumulation steps}) .
$$

Với 1,024 GPU và chỉ một chuỗi 4096 token mỗi GPU, $$B$$ đã là 4M token. Batch lớn hơn cho gradient ít nhiễu hơn, nhưng vượt quá một kích thước nào đó (*critical batch size*, phụ thuộc vào tác vụ và tăng dần trong quá trình huấn luyện), chúng không còn giảm được số bước cần thiết nữa, nên thêm GPU cũng không nhanh thêm. Learning rate và warmup thường phải tinh chỉnh lại khi $$B$$ thay đổi ([[Stochastic Gradient Descent]]).

**Giao tiếp giữa các node.** Bên trong một server, NVLink làm all-reduce trở nên rẻ. Giữa các server, nó phải đi qua mạng, chậm hơn khoảng một bậc độ lớn tính trên mỗi GPU. Vì vậy các lần huấn luyện lớn thường dùng chia nhỏ *lai* (hybrid sharding): ZeRO-3 bên trong một node, nơi all-gather nhanh, và sao chép thông thường giữa các node, nơi chỉ trao đổi gradient.

Hình 3 cho thấy hai trong các giới hạn này qua một phép đo: bộ nhớ mỗi GPU không giảm khi thêm bản sao, và khi vượt quá vài node, all-reduce bắt đầu ăn vào thông lượng.

<figure class="nb-fig">
<img src="/assets/img/notebook/data-parallelism-scaling-limits.svg" alt="Hai ô hình theo bậc song song dữ liệu 8, 16, 32, 64, 128 và 256. Trái: các cột thông lượng tính bằng token mỗi giây mỗi GPU giảm từ khoảng 40,000 xuống khoảng 15,700, với các mức giảm 6.3, 6.0, 12.0, 15.0 và 40.6 phần trăm được ghi chú. Phải: bộ nhớ sử dụng mỗi GPU đứng yên ở khoảng 36.7 GB." width="680" loading="lazy">
<figcaption>Hình 3. Khả năng mở rộng song song dữ liệu đo được của một cấu hình huấn luyện, từ 8 đến 256 GPU. Trái: thông lượng mỗi GPU giảm chậm cho đến 32 GPU rồi giảm nhanh hơn, mất 40% từ 128 lên 256, khi all-reduce gradient qua mạng không còn giấu được sau phần tính toán. Phải: bộ nhớ mỗi GPU hoàn toàn không đổi, vì mỗi bản sao giữ toàn bộ mô hình và activation của riêng nó.
<span class="nb-credit">Nguồn: Tazi et al. (2025), <a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook">The Ultra-Scale Playbook: Training LLMs on GPU Clusters</a>, "Data Parallelism". Apache-2.0.</span></figcaption>
</figure>

**Một lớp vẫn phải vừa một GPU.** ZeRO-3 gom trọng số của cả một lớp lên mọi GPU, và GPU nào cũng tính mọi lớp cho các mẫu của riêng mình. Khi từng phép matmul trở nên quá lớn hoặc quá chậm cho một GPU, bản thân mô hình phải được chia ra, và đó là [[Tensor and Pipeline Parallelism]]. Trong thực tế, cả ba được kết hợp, với song song dữ liệu là chiều ngoài cùng vì nó giao tiếp ít thường xuyên nhất.

## Tìm hiểu thêm {#learn-more}
- [ZeRO paper (Rajbhandari et al.)](https://arxiv.org/abs/1910.02054): bảng phân tích bộ nhớ và ba stage chia nhỏ, kèm chi phí giao tiếp của chúng.
- [Hugging Face, The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): các phần về song song dữ liệu và ZeRO, với sơ đồ và thông lượng đo được.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): các chương về phép tập thể (all-reduce, all-gather, reduce-scatter) và về song song hóa việc huấn luyện.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): các bài giảng về song song, nơi bạn tự cài đặt DDP và chia nhỏ trạng thái optimizer.
