---
title: ZeRO and FSDP
updated: 2027-01-02
order: 6
tags: [scaling, distributed]
aliases: [ZeRO, FSDP, Fully Sharded Data Parallel]
---
> **Vì sao quan trọng?** [[Data Parallelism|Song song dữ liệu]] thông thường lưu toàn bộ trạng thái huấn luyện (trọng số, gradient và trạng thái optimizer) trên mọi GPU. Khi dùng Adam với mixed precision, đó là 16 byte cho mỗi tham số, tức 112 GB cho một mô hình 7 tỉ tham số, nhiều hơn sức chứa của một card 80 GB. ZeRO và bản cài đặt của nó trong PyTorch là FSDP vẫn giữ cách tính toán của song song dữ liệu, nhưng mỗi mảnh trạng thái chỉ được lưu trên một GPU và được lấy về đúng lúc cần. Đây là cách phần lớn các mô hình từ vài tỉ đến vài chục tỉ tham số được huấn luyện ngày nay, thường không cần sửa gì trong code mô hình.

**Cần biết trước:** [[Data Parallelism]] · [[Collective Communication]] · [[Mixed-Precision Training]] · [[FLOPs and Memory of a Transformer]]<br>**Đọc tiếp:** [[Tensor and Pipeline Parallelism]] · [[Activation Checkpointing]]
{: .nb-path}

## Sự dư thừa trong song song dữ liệu {#redundancy-in-data-parallelism}
Trong song song dữ liệu thông thường, PyTorch gọi là DDP (DistributedDataParallel), mỗi GPU trong $$p$$ GPU giữ một bản sao đầy đủ của trạng thái huấn luyện. Với [[Momentum and Adam|Adam]] dùng [[Mixed-Precision Training|mixed precision]] và $$N$$ tham số, đó là ([[FLOPs and Memory of a Transformer#Bytes per parameter|Số byte cho mỗi tham số]])

$$
\underbrace{2N}_{\text{bf16 weights}} + \underbrace{2N}_{\text{bf16 gradients}} + \underbrace{12N}_{\text{fp32 master copy, Adam } m, v} = 16N \text{ bytes per GPU}.
$$

Phần cuối gồm ba số 4 byte cho mỗi tham số: bản fp32 chính xác của trọng số mà optimizer cập nhật, và hai trung bình trượt của Adam, $$m$$ của gradient và $$v$$ của bình phương gradient. Cả $$p$$ GPU gộp lại dùng $$16Np$$ byte để lưu cùng $$16N$$ byte ấy $$p$$ lần. Mỗi GPU chỉ dùng bản sao $$m$$ và $$v$$ của mình một lần mỗi bước, cho một phép cập nhật mà mọi GPU khác cũng lặp lại y hệt trên cùng những con số. **ZeRO** (Zero Redundancy Optimizer, Rajbhandari et al.) loại bỏ sự dư thừa này: chia trạng thái thành $$p$$ lát (slice), để GPU $$k$$ là chủ sở hữu duy nhất của lát $$k$$, và chỉ chuyển dữ liệu qua mạng khi GPU khác cần đến. Phần tính toán vẫn đúng là song song dữ liệu: mỗi GPU vẫn chạy toàn bộ mô hình trên phần batch của mình, và kết quả vẫn là đúng bước SGD hay Adam trên cả batch.

### Hai phép collective cần dùng {#the-two-collectives-it-needs}
ZeRO được xây từ hai phép collective trong [[Collective Communication]], chính là hai nửa của một phép ring all-reduce. Lấy một buffer (một khối dữ liệu, chẳng hạn các gradient) $$\Psi$$ byte, chia thành $$p$$ lát:

- **reduce-scatter**: mỗi GPU đóng góp một buffer đầy đủ, và GPU $$k$$ nhận *tổng* của lát $$k$$ trên mọi GPU;
- **all-gather**: GPU $$k$$ đóng góp lát $$k$$, và mọi GPU nhận về buffer đầy đủ.

Ví dụ, hai GPU giữ hai buffer (1, 2) và (10, 20). Reduce-scatter để lại 11 trên GPU thứ nhất và 22 trên GPU thứ hai. Sau đó all-gather cho cả hai GPU (11, 22).

Với thuật toán ring, mỗi GPU gửi và nhận $$\frac{p-1}{p}\Psi \approx \Psi$$ byte, và một all-reduce đúng bằng một reduce-scatter theo sau bởi một all-gather, tức $$\approx 2\Psi$$. DDP vốn đã làm một all-reduce ở mỗi bước. Nếu ZeRO chỉ cần hai nửa của nó thì không phải gửi thêm gì, và đó đúng là trường hợp của hai stage đầu.

## Ba stage chia nhỏ {#three-stages-of-sharding}
Mỗi stage chia nhỏ (shard) thêm một loại trạng thái. Gọi $$N$$ là số tham số và $$p$$ là số GPU song song dữ liệu.

**Stage 1: chia nhỏ trạng thái optimizer.** GPU $$k$$ chỉ giữ trọng số chính fp32 và các moment của Adam cho lát $$1/p$$ tham số của mình. Sau backward pass, thay vì all-reduce gradient, các GPU **reduce-scatter** chúng: GPU $$k$$ nhận gradient đã cộng (rồi lấy trung bình) của lát của mình, đó là tất cả những gì nó cần để cập nhật lát đó. Sau đó một phép **all-gather** gửi trọng số bf16 mới của từng lát đến mọi GPU, để tất cả bắt đầu bước tiếp theo với đầy đủ trọng số. Mỗi GPU vẫn giữ toàn bộ trọng số bf16 ($$2N$$) và toàn bộ gradient bf16 ($$2N$$), nhưng chỉ một lát của $$12N$$ byte trạng thái optimizer. Bộ nhớ trên mỗi GPU:

$$
M_1 = 2N + 2N + \frac{12N}{p} .
$$

**Stage 2: chia nhỏ thêm gradient.** GPU $$k$$ chỉ cần đến gradient trung bình của lát mà nó sở hữu. Gradient được gửi theo từng nhóm gọi là bucket trong khi backward pass vẫn đang chạy. Ngay khi một bucket đã được reduce-scatter, mỗi GPU có thể giải phóng những phần nó không sở hữu. Dữ liệu phải gửi giống hệt stage 1, và giờ gradient cũng chỉ cần một lát:

$$
M_2 = 2N + \frac{2N + 12N}{p} .
$$

**Stage 3: chia nhỏ cả trọng số.** Mỗi GPU cũng chỉ giữ lát trọng số của mình. Trước khi một lớp chạy, một phép all-gather ghép đủ trọng số của lớp đó, lớp tính toán xong thì bản đã gom được giải phóng. Backward pass lại gom trọng số của từng lớp một lần nữa, tính gradient của nó, rồi reduce-scatter chúng. Bộ nhớ trên mỗi GPU:

$$
M_3 = \frac{2N + 2N + 12N}{p} = \frac{16N}{p} ,
$$

cộng thêm vài lớp đang được gom tại mỗi thời điểm. **FSDP** (Fully Sharded Data Parallel) của PyTorch mặc định cài đặt stage 3, và có thể cấu hình để hoạt động như stage 2.

### Ví dụ trong bài báo ZeRO {#the-zero-papers-example}
Bài báo ZeRO minh họa các stage bằng một mô hình 7.5 tỉ tham số trên 64 GPU. Thay $$N = 7.5 \times 10^9$$ và $$p = 64$$ vào các công thức. Mỗi tham số một byte thì là 7.5 GB, nên kết quả ra thẳng đơn vị GB:

- DDP: $$16 \cdot 7.5 = 120$$ GB mỗi GPU.
- Stage 1: $$4 \cdot 7.5 + 12 \cdot 7.5 / 64 \approx 30 + 1.4 = 31.4$$ GB.
- Stage 2: $$2 \cdot 7.5 + 14 \cdot 7.5 / 64 \approx 15 + 1.6 = 16.6$$ GB.
- Stage 3: $$16 \cdot 7.5 / 64 \approx 1.9$$ GB.

Chỉ riêng stage 1 đã bỏ được ba phần tư bộ nhớ, vì trạng thái optimizer chiếm 12 trong 16 byte. Ở stage 1, dù có bao nhiêu GPU thì mỗi GPU vẫn giữ $$4N$$ byte, và ở stage 2 vẫn giữ $$2N$$ byte. Ở stage 3, mọi thứ đều chia cho $$p$$, nên với số GPU gấp đôi, trạng thái của một mô hình lớn gấp đôi vẫn vừa.

<figure class="nb-fig">
<img src="/assets/img/notebook/zero-fsdp-stage-memory.png" alt="Sơ đồ bốn hàng, Baseline, P_os, P_os+g và P_os+g+p, mỗi hàng vẽ GPU 0, GPU i và GPU N-1 thành các thanh xếp chồng gồm tham số (xanh dương), gradient (cam) và trạng thái optimizer (xanh lá). Ở hàng Baseline, các thanh đầy đủ trên mọi GPU; ở các hàng sau, ngày càng nhiều phần của mỗi thanh bị thu lại thành một lát mỏng trên mỗi GPU. Các cột bên phải ghi công thức bộ nhớ và giá trị với K = 12, 7.5 tỉ tham số và 64 GPU: 120 GB, 31.4 GB, 16.6 GB và 1.9 GB." width="640" loading="lazy">
<figcaption>Hình 1. Ba stage cho ví dụ ở trên, theo ký hiệu của bài báo (Ψ tham số, K = 12 byte trạng thái optimizer cho mỗi tham số, N<sub>d</sub> = 64 GPU). Ở baseline, mọi GPU giữ cả ba loại trạng thái; P<sub>os</sub> (stage 1), P<sub>os+g</sub> (stage 2) và P<sub>os+g+p</sub> (stage 3) lần lượt biến thêm một loại thành một lát 1/N<sub>d</sub> trên mỗi GPU. Trạng thái optimizer màu xanh lá là khối lớn nhất, nên ngay stage 1 đã tiết kiệm được phần lớn bộ nhớ.
<span class="nb-credit">Nguồn: Rajbhandari et al. (2020), <a href="https://arxiv.org/abs/1910.02054">ZeRO: Memory Optimizations Toward Training Trillion Parameter Models</a>, Fig. 1.</span></figcaption>
</figure>

### Mô hình 7B trên một server 8 GPU {#a-7b-model-on-one-8-gpu-server}
Với mô hình 7B, có 112 GB trạng thái huấn luyện, trên 8 GPU A100 80GB:

| chiến lược | trạng thái mỗi GPU | công thức |
|---|---|---|
| DDP | 112 GB | $$16N$$ |
| ZeRO-1 | 38.5 GB | $$4N + 12N/8$$ |
| ZeRO-2 | 26.25 GB | $$2N + 14N/8$$ |
| ZeRO-3 / FSDP | 14 GB | $$16N/8$$ |

DDP hoàn toàn không vừa. ZeRO-1 để lại $$80 - 38.5$$, khoảng 40 GB, cho activation (các kết quả trung gian lưu lại cho backward pass), còn ZeRO-3 để lại khoảng 65 GB. Không stage nào làm activation nhỏ đi, vì mỗi GPU vẫn chạy toàn bộ mô hình trên phần batch của mình. Muốn giảm chúng, bạn cần [[Activation Checkpointing]].

<figure class="nb-fig">
<div class="nb-widget" data-widget="parallelism" data-config='{"params_b":7,"gpus":8,"strategy":"zero3"}'></div>
<figcaption>Thử xem: một mô hình 7B với Adam và mixed precision. Song song dữ liệu thông thường giữ cả 112 GB trạng thái huấn luyện trên mọi GPU, nên dù thêm bao nhiêu GPU nó cũng không vừa 80 GB. Lần lượt chọn ZeRO-1, 2 và 3 để thấy trạng thái optimizer, rồi gradient, rồi trọng số được chia cho số GPU, và tăng số GPU để thấy ZeRO-3 tiếp tục nhỏ đi. Phần activation màu cam không nhỏ đi; nút bật checkpointing mới làm được việc đó.</figcaption>
</figure>

## Một bước chia nhỏ tốn bao nhiêu giao tiếp {#what-a-sharded-step-costs-in-communication}
Hãy đếm số byte mỗi GPU gửi đi trong một bước. Trọng số và gradient đều là $$2N$$ byte ở bf16, nên đặt $$\Psi = 2N$$ và lấy nó làm đơn vị. Một reduce-scatter hay một all-gather gửi $$\frac{p-1}{p}\Psi$$ trên mỗi GPU, ta làm tròn lên thành $$\Psi$$:

- **DDP**: một all-reduce trên gradient, $$2\Psi$$.
- **Stage 1 và 2**: một reduce-scatter gradient ($$\Psi$$) cộng một all-gather trọng số đã cập nhật ($$\Psi$$), tức $$2\Psi$$. Đúng bằng số byte của DDP, nên phần bộ nhớ tiết kiệm được là miễn phí.
- **Stage 3**: một all-gather trọng số ở forward pass ($$\Psi$$), một lần nữa ở backward pass ($$\Psi$$), và một reduce-scatter gradient ($$\Psi$$), tức $$3\Psi$$. Không cần all-gather sau bước optimizer, vì forward pass tiếp theo đằng nào cũng gom trọng số.

Vậy ZeRO-3 truyền số byte gấp $$3\Psi / 2\Psi = $$ **1.5 lần** DDP. Thời điểm truyền còn quan trọng hơn. Trong ZeRO-3, một lớp không thể bắt đầu khi trọng số của nó chưa đến, trong khi all-reduce của DDP chỉ cần xong trước bước optimizer. Nếu mỗi phép gom chạy trong lúc GPU vẫn đang tính việc khác, stage 3 gần như không tốn thêm thời gian. Nếu không, GPU phải chờ trước mỗi lớp.

## Lịch chạy của FSDP {#the-fsdp-schedule}
FSDP gom các tham số của mô hình thành các **unit** (đơn vị bọc), thường mỗi khối Transformer là một unit, cộng một unit gốc chứa phần còn lại (embedding, lớp chuẩn hóa cuối và lớp output). Mọi thao tác đều làm theo từng unit: tham số của một unit được gom cùng nhau, dùng cùng nhau và giải phóng cùng nhau. Một bước huấn luyện chạy như sau:

1. **Forward, lần lượt từng unit**: all-gather trọng số của unit, chạy forward của nó, giải phóng trọng số đã gom (chỉ giữ lại mảnh cục bộ).
2. **Backward, lần lượt từng unit theo thứ tự ngược**: all-gather lại trọng số của unit, chạy backward để có gradient đầy đủ của các tham số, reduce-scatter các gradient đó để mỗi GPU giữ gradient trung bình của mảnh của mình, rồi giải phóng trọng số đã gom và gradient đầy đủ.
3. **Bước optimizer**: mỗi GPU cập nhật mảnh của mình bằng mảnh gradient và trạng thái Adam của chính nó. Không có giao tiếp.

Nếu làm theo cách đơn giản nhất, mỗi phép all-gather sẽ bắt GPU đứng chờ. Thay vào đó, FSDP **lấy trước (prefetch)**: trong khi unit $$i$$ đang tính, phép all-gather cho unit $$i+1$$ (ở forward pass) hoặc unit $$i-1$$ (ở backward pass) đã chạy rồi. Việc trên GPU được khởi chạy trong các hàng đợi gọi là CUDA stream. Các việc trong một stream chạy nối tiếp nhau, nhưng các stream khác nhau có thể chạy cùng lúc, nên phép gom có stream riêng. Ở backward pass, all-gather của unit kế tiếp thường được phát lệnh trước reduce-scatter của unit hiện tại, để trọng số cần dùng tiếp theo không bị kẹt phía sau luồng gradient.

<figure class="nb-fig">
<svg viewBox="0 0 620 190" width="620" role="img" aria-label="Lịch FSDP cho bốn unit: các all-gather được lấy trước trên stream giao tiếp, chồng lấp với tính toán forward và backward; reduce-scatter chạy sau mỗi backward">
<text class="t" x="62" y="55" text-anchor="end">tính</text>
<text class="t" x="62" y="95" text-anchor="end">truyền</text>
<rect class="f3" fill-opacity="0.5" x="94.5" y="38" width="36.8" height="24"/>
<rect class="ax thin" x="94.5" y="38" width="36.8" height="24"/>
<text class="ts tc" x="112.9" y="54">F1</text>
<rect class="f3" fill-opacity="0.5" x="131.2" y="38" width="36.8" height="24"/>
<rect class="ax thin" x="131.2" y="38" width="36.8" height="24"/>
<text class="ts tc" x="149.6" y="54">F2</text>
<rect class="f3" fill-opacity="0.5" x="168.0" y="38" width="36.8" height="24"/>
<rect class="ax thin" x="168.0" y="38" width="36.8" height="24"/>
<text class="ts tc" x="186.4" y="54">F3</text>
<rect class="f3" fill-opacity="0.5" x="204.8" y="38" width="36.8" height="24"/>
<rect class="ax thin" x="204.8" y="38" width="36.8" height="24"/>
<text class="ts tc" x="223.1" y="54">F4</text>
<rect class="f3" fill-opacity="0.5" x="266.0" y="38" width="73.5" height="24"/>
<rect class="ax thin" x="266.0" y="38" width="73.5" height="24"/>
<text class="ts tc" x="302.8" y="54">B4</text>
<rect class="f3" fill-opacity="0.5" x="339.5" y="38" width="73.5" height="24"/>
<rect class="ax thin" x="339.5" y="38" width="73.5" height="24"/>
<text class="ts tc" x="376.2" y="54">B3</text>
<rect class="f3" fill-opacity="0.5" x="413.0" y="38" width="73.5" height="24"/>
<rect class="ax thin" x="413.0" y="38" width="73.5" height="24"/>
<text class="ts tc" x="449.8" y="54">B2</text>
<rect class="f3" fill-opacity="0.5" x="486.5" y="38" width="73.5" height="24"/>
<rect class="ax thin" x="486.5" y="38" width="73.5" height="24"/>
<text class="ts tc" x="523.2" y="54">B1</text>
<rect class="fm" fill-opacity="0.5" x="584.5" y="38" width="24.5" height="24"/>
<rect class="ax thin" x="584.5" y="38" width="24.5" height="24"/>
<text class="ts tc" x="596.8" y="54">opt</text>
<rect class="f1" fill-opacity="0.5" x="70.0" y="78" width="24.5" height="24"/>
<rect class="ax thin" x="70.0" y="78" width="24.5" height="24"/>
<text class="ts tc" x="82.2" y="94">AG1</text>
<rect class="f1" fill-opacity="0.5" x="94.5" y="78" width="24.5" height="24"/>
<rect class="ax thin" x="94.5" y="78" width="24.5" height="24"/>
<text class="ts tc" x="106.8" y="94">AG2</text>
<rect class="f1" fill-opacity="0.5" x="131.2" y="78" width="24.5" height="24"/>
<rect class="ax thin" x="131.2" y="78" width="24.5" height="24"/>
<text class="ts tc" x="143.5" y="94">AG3</text>
<rect class="f1" fill-opacity="0.5" x="168.0" y="78" width="24.5" height="24"/>
<rect class="ax thin" x="168.0" y="78" width="24.5" height="24"/>
<text class="ts tc" x="180.2" y="94">AG4</text>
<rect class="f1" fill-opacity="0.5" x="241.5" y="78" width="24.5" height="24"/>
<rect class="ax thin" x="241.5" y="78" width="24.5" height="24"/>
<text class="ts tc" x="253.8" y="94">AG4</text>
<rect class="f1" fill-opacity="0.5" x="266.0" y="78" width="24.5" height="24"/>
<rect class="ax thin" x="266.0" y="78" width="24.5" height="24"/>
<text class="ts tc" x="278.2" y="94">AG3</text>
<rect class="f1" fill-opacity="0.5" x="339.5" y="78" width="24.5" height="24"/>
<rect class="ax thin" x="339.5" y="78" width="24.5" height="24"/>
<text class="ts tc" x="351.8" y="94">AG2</text>
<rect class="f2" fill-opacity="0.5" x="364.0" y="78" width="24.5" height="24"/>
<rect class="ax thin" x="364.0" y="78" width="24.5" height="24"/>
<text class="ts tc" x="376.2" y="94">RS4</text>
<rect class="f1" fill-opacity="0.5" x="413.0" y="78" width="24.5" height="24"/>
<rect class="ax thin" x="413.0" y="78" width="24.5" height="24"/>
<text class="ts tc" x="425.2" y="94">AG1</text>
<rect class="f2" fill-opacity="0.5" x="437.5" y="78" width="24.5" height="24"/>
<rect class="ax thin" x="437.5" y="78" width="24.5" height="24"/>
<text class="ts tc" x="449.8" y="94">RS3</text>
<rect class="f2" fill-opacity="0.5" x="486.5" y="78" width="24.5" height="24"/>
<rect class="ax thin" x="486.5" y="78" width="24.5" height="24"/>
<text class="ts tc" x="498.8" y="94">RS2</text>
<rect class="f2" fill-opacity="0.5" x="560.0" y="78" width="24.5" height="24"/>
<rect class="ax thin" x="560.0" y="78" width="24.5" height="24"/>
<text class="ts tc" x="572.2" y="94">RS1</text>
<line class="cm dash" x1="253.8" y1="26" x2="253.8" y2="112"/>
<text class="ts tc" x="155.8" y="24">forward</text><text class="ts tc" x="425.2" y="24">backward</text>
<line class="ax" x1="70" y1="122" x2="609.0" y2="122"/><text class="ts" x="609.0" y="136" text-anchor="end">thời gian →</text>
<rect class="f3" fill-opacity="0.5" x="20" y="156" width="12" height="12"/><text class="ts" x="36" y="166">tính một unit (F forward, B backward)</text>
<rect class="f1" fill-opacity="0.5" x="272.79999999999995" y="156" width="12" height="12"/><text class="ts" x="288.79999999999995" y="166">AG all-gather trọng số</text>
<rect class="f2" fill-opacity="0.5" x="430.4" y="156" width="12" height="12"/><text class="ts" x="446.4" y="166">RS reduce-scatter grad</text>
</svg>
<figcaption>Hình 2. Lịch chạy FSDP cho một mô hình có bốn unit (sơ đồ minh họa, thời gian không theo tỉ lệ). Phép all-gather (AG) của unit kế tiếp chạy trên stream giao tiếp trong khi unit hiện tại đang tính, nên ở mỗi lượt GPU chỉ phải đứng chờ lần gom đầu tiên. Ở backward pass, trọng số của mỗi unit được gom lại lần nữa, và gradient của nó được reduce-scatter (RS) ngay khi backward của unit đó xong. Bước optimizer chỉ đụng đến các mảnh cục bộ.</figcaption>
</figure>

### Khi nào prefetch che được các phép gom? {#when-does-prefetching-hide-the-gathers}
Trọng số của unit tiếp theo phải đến nơi trước khi unit hiện tại tính xong. Nếu không, GPU phải chờ. Lấy một khối Transformer (một lớp) của mô hình 7B có 32 khối, khoảng $$2 \times 10^8$$ tham số. Nó chạy trên một A100 ở nửa hiệu năng đỉnh 312 TFLOP/s, tức 156 TFLOP/s, với NVLink 300 GB/s:

- **Gom** trọng số bf16 của khối phải truyền $$2 \times 2 \times 10^8$$ byte, tức 0.4 GB. Ở 300 GB/s, việc này mất khoảng 1.3 ms.
- **Tính** forward pass của khối trên 4,096 token tốn $$2 \cdot 2 \times 10^8 \cdot 4{,}096 \approx 1.6 \times 10^{12}$$ FLOPs, mất khoảng 10.5 ms ở 156 TFLOP/s. Phép gom của unit tiếp theo xong trước đó rất lâu, nên không tốn thêm thời gian: nó được che phía sau phần tính toán.
- Nếu chỉ có 256 token, phần tính toán mất 0.66 ms. Giờ phép gom lâu hơn, và GPU phải chờ.

Vậy điều quan trọng là mỗi GPU xử lý bao nhiêu token. Điều kiện tổng quát cho biết cần ít nhất bao nhiêu thì đủ. Lấy một unit có $$n_u$$ tham số, và cho mỗi GPU xử lý $$b$$ token mỗi micro-batch. Forward pass của unit tốn khoảng $$2 n_u b$$ FLOPs ([[FLOPs and Memory of a Transformer#FLOPs of the forward pass|2 FLOPs cho mỗi tham số, với mỗi token]]); với hiệu năng đỉnh $$\pi$$ (FLOPs mỗi giây) và mức tận dụng $$u$$ (tỉ lệ thực sự đạt được so với đỉnh), nó mất

$$
t_{\text{comp}} = \frac{2 n_u b}{u \pi} .
$$

Gom trọng số bf16 của unit truyền khoảng $$2 n_u$$ byte trên mỗi GPU; với băng thông đường truyền mỗi GPU là $$\beta$$, việc này mất

$$
t_{\text{comm}} = \frac{2 n_u}{\beta} .
$$

Các unit có kích thước gần bằng nhau, nên phép gom của một unit được che phía sau phần tính toán của unit đứng trước nếu $$t_{\text{comp}} \ge t_{\text{comm}}$$:

$$
\frac{2 n_u b}{u \pi} \ge \frac{2 n_u}{\beta}
\quad \Longleftrightarrow \quad
b \ge \frac{u \pi}{\beta} .
$$

Kích thước unit bị triệt tiêu: điều kiện chỉ nằm ở **số token trên mỗi GPU**. Đó là cùng loại điều kiện như trong [[Arithmetic Intensity and the Roofline Model|mô hình roofline]], chỉ thay bộ nhớ GPU bằng mạng: mỗi byte trọng số lấy về phải được dùng cho đủ nhiều tính toán, ở đây là cho đủ nhiều token. Backward pass có số FLOPs gấp đôi và số byte cũng gấp đôi (một lần gom và một reduce-scatter), nên cho cùng một điều kiện.

Với A100 có $$\pi \approx 312$$ TFLOP/s và $$u = 0.5$$:

- trong một server qua NVLink, $$\beta \approx 300$$ GB/s mỗi chiều: $$b \ge 156 \times 10^{12} / 300 \times 10^9 = 520$$ token;
- giữa các server, cả tám GPU của một server đều cần những trọng số giống nhau, nên mỗi byte chỉ phải vào server một lần, rồi NVLink chuyền tiếp. Thứ quyết định là băng thông mạng của cả server ([[Collective Communication#Where the links are fast and slow|Đường truyền nhanh và chậm nằm ở đâu]]). Với một card mạng 200 Gb/s cho mỗi GPU, đó là $$8 \times 25 = 200$$ GB/s: $$b \ge 780$$ token. Nếu cả server chỉ có một card như vậy thì là 25 GB/s: $$b \ge 6{,}240$$ token.

Một chuỗi 4,096 token trên mỗi GPU là quá đủ trong một server, và giữa các server cũng đủ nếu mỗi GPU có card mạng riêng. Nếu mỗi server chỉ có một card thì cần hai chuỗi. Việc truyền thật chậm hơn những mức đỉnh này, nên hãy dùng nhiều token hơn hẳn mức tối thiểu. Với ít token hơn, các GPU phải chờ trọng số ở mọi lớp, và đó là một lý do phổ biến khiến FSDP được lợi rất ít khi thêm GPU.

### Kích thước unit và đỉnh bộ nhớ {#unit-size-and-peak-memory}
Kích thước unit không ảnh hưởng đến điều kiện chồng lấp, nhưng nó quyết định hai chi phí khác. **Bộ nhớ**: tại mỗi thời điểm, một GPU giữ các mảnh của mình, trọng số đã gom của unit hiện tại và của unit được lấy trước, và ở backward pass còn có gradient đầy đủ của unit hiện tại. Với một khối cỡ mô hình 7B, $$n_u = 12d^2 \approx 2.0 \times 10^8$$ tham số với $$d = 4096$$, một unit đã gom chiếm khoảng 0.4 GB ở bf16. Hai unit đã gom và gradient của một unit là $$3 \times 0.4 = 1.2$$ GB, nên phần phụ thêm vào khoảng 1–1.5 GB bên cạnh 14 GB các mảnh. Nếu bọc cả mô hình thành một unit, mỗi GPU sẽ gom cả 14 GB trọng số cùng lúc, và khoản tiết kiệm bộ nhớ của stage 3 sẽ mất. **Độ trễ**: mỗi phép collective đều tốn một chi phí khởi động cố định, nên unit quá nhỏ (từng lớp tuyến tính riêng lẻ) sẽ biến mỗi bước thành hàng trăm phép collective nhỏ. Mỗi khối Transformer một unit là cách cân bằng hai yếu tố này.

## FSDP trong PyTorch {#fsdp-in-pytorch}
API này có hai thế hệ. Lớp `FullyShardedDataParallel` ban đầu, dùng để bọc quanh mô hình (wrapper), nay đã lỗi thời (deprecated). Nó viết mọi tham số của một unit nối tiếp nhau thành một vector dài, gọi là `FlatParameter`, rồi cắt vector đó thành các mảnh bằng nhau, nên mỗi lần gom chỉ là một phép collective lớn duy nhất. `fully_shard` (thường gọi là FSDP2), lựa chọn cho code mới, cắt riêng từng ma trận trọng số, theo hàng. Mỗi mảnh nhớ nó là phần nào của ma trận nào (PyTorch gọi tensor như vậy là tensor phân tán, DTensor). Cả unit vẫn được gom trong một phép collective. Vì các ma trận vẫn tách riêng, việc xử lý khác nhau cho từng ma trận dễ hơn, chẳng hạn giữ cố định một số trọng số (đóng băng) hay dùng định dạng số khác cho chúng, và việc lưu các mảnh ra đĩa cũng vậy. Cả hai đều chạy theo lịch ở trên.

Huấn luyện chạy mỗi GPU một tiến trình, và lúc bắt đầu các tiến trình này kết nối với nhau (tạo thành một process group). Sau đó, chia nhỏ một mô hình bằng `fully_shard` chỉ cần vài dòng, còn vòng lặp huấn luyện giữ nguyên. Chính sách `mp` cho biết trọng số được gom và dùng ở bf16, còn gradient được cộng ở fp32:

```python
import torch
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
for block in model.layers:         # mỗi khối Transformer là một unit
    fully_shard(block, mp_policy=mp)
fully_shard(model, mp_policy=mp)   # unit gốc: những gì còn lại
opt = torch.optim.AdamW(model.parameters(), lr=1e-4)   # tạo sau cùng, để chỉ thấy các mảnh
```

### Các chiến lược chia nhỏ {#sharding-strategies}
Cũng đoạn code đó có thể đặt để chia nhỏ ít hơn. Trong bảng, $$g$$ là số GPU trong một nhóm, sẽ giải thích bên dưới:

| chiến lược | hoạt động như | bộ nhớ mỗi GPU |
|---|---|---|
| không chia nhỏ | DDP | $$16N$$ |
| chia nhỏ gradient và optimizer | ZeRO-2 | $$2N + 14N/p$$ |
| chia nhỏ toàn bộ | ZeRO-3 | $$16N/p$$ |
| chia nhỏ lai (hybrid) | ZeRO-3 trong nhóm, DDP giữa các nhóm | $$16N/g$$ |

Với `fully_shard`, chia nhỏ toàn bộ là mặc định (`reshard_after_forward=True` cho mọi unit trừ unit gốc). Đặt `reshard_after_forward=False` thì trọng số đã gom được giữ lại đến backward pass, tương ứng với hàng thứ hai. Với hàng cuối, bạn xếp các GPU thành một bảng (device mesh 2D): mỗi hàng là một nhóm chia nhau các mảnh của một bản sao mô hình, và mỗi hàng giữ bản sao riêng.

**Chia nhỏ lai (hybrid sharding, HSDP)** tính đến việc đường truyền trong một server nhanh hơn nhiều so với giữa các server. Khi chia nhỏ toàn bộ trên nhiều server, mọi phép gom đều phải đi qua mạng chậm giữa các server. Chia nhỏ lai giữ các phép gom bên trong một server:

1. Lập các nhóm $$g$$ GPU, thường là một server 8 GPU. Trọng số chỉ được chia nhỏ trong nhóm, nên các phép all-gather chỉ đi qua NVLink.
2. Giữa $$p/g$$ nhóm, mô hình được nhân bản như trong DDP. Mỗi GPU chỉ all-reduce gradient của mảnh của mình với những GPU giữ cùng mảnh đó ở các server khác: một mảnh có $$\Psi/g$$ byte và một all-reduce gửi khoảng gấp đôi kích thước đó, nên khoảng $$2\Psi/g$$ byte mỗi GPU đi qua mạng chậm.

Với chia nhỏ toàn bộ, mỗi server phải nhận tất cả trọng số được gom, nên mỗi server có $$3\Psi$$ byte đi qua lại với các server khác. Đó là $$3\Psi/g$$ mỗi GPU khi các card mạng của $$g$$ GPU trong server chia nhau gánh, và hai phần ba số đó là các phép gom mà từng lớp phải chờ. Cái giá của chia nhỏ lai là bộ nhớ: $$16N/g$$ thay vì $$16N/p$$. Với mô hình 7B trên 64 GPU và $$g = 8$$, đó là 14 GB mỗi GPU thay vì 1.75 GB.

Hình 3 vẽ cách bố trí này cho hai server 8 GPU.

<figure class="nb-fig">
<img src="/assets/img/notebook/zero-fsdp-hybrid-sharding.svg" alt="Một FlatParameter chia thành tám mảnh đánh số 0 đến 7. Bên dưới là mười sáu GPU, rank 0 đến 15, xếp thành hai hàng tám. Mỗi hàng là một nhóm chia nhỏ (hồng); rank 0 đến 7 giữ các mảnh 0 đến 7, và rank 8 đến 15 cũng giữ các mảnh 0 đến 7. Mỗi cột, như rank 0 và 8, là một nhóm nhân bản (xanh dương) giữ cùng một mảnh." width="560" loading="lazy">
<figcaption>Hình 3. Chia nhỏ lai trên 16 GPU với các nhóm g = 8. Mỗi hàng (một nhóm chia nhỏ, thường là một server) chia các tham số đã làm phẳng thành 8 mảnh, mỗi GPU một mảnh, và all-gather chúng qua NVLink. Mỗi cột (một nhóm nhân bản) giữ cùng một mảnh trên các server khác nhau, nên gradient của mảnh đó chỉ được all-reduce giữa hai GPU trong cột.
<span class="nb-credit">Nguồn: Zhao et al. (2023), <a href="https://arxiv.org/abs/2304.11277">PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel</a>, Fig. 4. CC BY-NC-ND 4.0.</span></figcaption>
</figure>

### Mixed precision bên trong FSDP {#mixed-precision-inside-fsdp}
FSDP thường giữ mỗi mảnh tham số ở fp32, ép kiểu sang bf16 *trước* phép all-gather (để mỗi tham số chỉ truyền 2 byte thay vì 4), chạy forward và backward ở bf16, và reduce-scatter gradient ở bf16 hoặc fp32. Mảnh gradient và các moment của Adam nằm ở fp32. Với mỗi tham số, đó là 4 byte cho trọng số fp32, 4 byte cho gradient fp32 và 8 byte cho $$m$$ và $$v$$ của Adam. Cách chia này khác với ở đầu bài ($$2 + 2 + 12$$), nhưng tổng vẫn là 16 byte, chia cho $$p$$. Các bản bf16 chỉ tồn tại trong lúc một unit đang được gom.

### Những chỗ dễ hỏng {#things-that-break}
- **Đụng vào tham số bên ngoài forward.** Giữa các unit, tham số chỉ là các mảnh. Code nào đọc trực tiếp một trọng số, ví dụ lớp output dùng lại ma trận embedding đầu vào (tied embeddings) nhưng nằm ở unit khác, hay một dòng bạn tự viết để tính chuẩn (norm) của một trọng số, phải chạy bên trong unit sở hữu trọng số đó hoặc gom nó về một cách tường minh.
- **Checkpoint.** Checkpoint là một bản sao của mô hình trên đĩa, từ đó có thể huấn luyện tiếp. `state_dict()` là hàm của PyTorch trả về mọi trọng số. Ở wrapper cũ, mặc định nó gom toàn bộ mô hình, và điều này có thể làm GPU hết bộ nhớ. Các lần chạy lớn lưu checkpoint *dạng chia mảnh*: mỗi tiến trình GPU (rank) ghi lát của riêng mình, và các lát được cắt lại khi nạp nếu số GPU đã thay đổi. Với `fully_shard`, `state_dict()` chỉ trả về các mảnh cục bộ, và `torch.distributed.checkpoint` lo việc lưu và nạp lại chúng.
- **Gradient clipping.** Clipping thu nhỏ gradient khi chuẩn (norm, tức độ dài) của nó vượt một giới hạn. Chuẩn của toàn bộ gradient cần tổng bình phương trên mọi mảnh. Vì vậy mỗi GPU cộng bình phương trên mảnh của mình, rồi một all-reduce cộng các con số này lại, mỗi GPU một số. Nếu clip từng mảnh cục bộ, mỗi rank sẽ có một bước cập nhật khác nhau. Với mô hình dùng `fully_shard`, `torch.nn.utils.clip_grad_norm_` tự lo việc này; wrapper cũ thì phải gọi phương thức `clip_grad_norm_` của chính nó.

## Offload sang CPU và NVMe {#cpu-and-nvme-offload}
Khi ngay cả $$16N/p$$ vẫn quá nhiều, hoặc khi có ít GPU, ZeRO-Offload chuyển trạng thái optimizer và bước optimizer sang CPU. Bộ nhớ của CPU (bộ nhớ host) thường lớn hơn bộ nhớ GPU rất nhiều. Ở mỗi bước, các GPU gửi mảnh gradient của mình xuống đó qua PCIe, đường nối giữa GPU và CPU. CPU chạy Adam trên trạng thái fp32, rồi trọng số bf16 đã cập nhật được gửi ngược lên. Khi đó GPU chỉ giữ trọng số bf16 (có chia nhỏ hay không) và activation.

Chi phí này có chấp nhận được không lại là câu hỏi về băng thông. Lấy mô hình 7B và PCIe 4.0 x16 với khoảng 32 GB/s ([[Memory Hierarchy and Bandwidth]]).

**ZeRO-3 trên 8 GPU.** Mảnh gradient của mỗi GPU là $$2N / 8 = 1.75$$ GB. Chiều xuống mất $$1.75 / 32$$ s, khoảng 55 ms, và chiều lên cũng vậy, trong khi một bước kéo dài vài giây khi mỗi GPU xử lý vài chuỗi 4096 token. Mức này chấp nhận được, nhất là khi việc truyền chồng lấp với backward pass. Bản thân bước Adam trên CPU bị giới hạn bởi băng thông bộ nhớ của host, vì nó phải đọc và ghi 12 byte trạng thái cho mỗi tham số.

**Một GPU và không chia nhỏ.** Mỗi chiều phải truyền trọn 14 GB, khoảng 0.44 giây mỗi chiều. Sau đó CPU phải một mình cập nhật cả $$12 \times 7 = 84$$ GB trạng thái optimizer, việc này lâu hơn phần truyền.

Vì vậy offload hợp với việc fine-tune một mô hình lớn trên máy có ít GPU. Một cụm máy lớn có đủ bộ nhớ GPU để chứa trạng thái và tránh được bước CPU chậm chạp. ZeRO-Infinity mở rộng cùng ý tưởng đó sang ổ SSD NVMe, loại ổ flash nhanh, cho những mô hình mà trạng thái không vừa cả bộ nhớ host.

<figure class="nb-fig">
<img src="/assets/img/notebook/zero-fsdp-offload-dataflow.png" alt="Trái: đồ thị luồng dữ liệu của một bước huấn luyện với các nút FWD, BWD, param update và float2half, và các nút dữ liệu cho activation, tham số và gradient 16-bit cùng tham số, momentum và variance 32-bit, với các cạnh ghi 2M, 4M và 12M. Phải: cùng đồ thị đó chia thành phần GPU chứa siêu nút FWD-BWD và phần CPU chứa siêu nút update cùng trạng thái 32-bit, nối với nhau bằng một cạnh gradient 2M đi xuống và một cạnh tham số 2M đi lên." width="640" loading="lazy">
<figcaption>Hình 4. Chỗ ZeRO-Offload cắt bước huấn luyện, cho một mô hình M tham số. Trái: luồng dữ liệu của một bước, mỗi cạnh ghi kích thước tính bằng byte. Phải: forward và backward ở lại GPU; tham số fp32, momentum và variance (chính là <em>m</em> và <em>v</em> ở trên) và phép cập nhật ở lại CPU. Chỉ gradient 16-bit (2M byte) đi xuống qua PCIe và tham số 16-bit (2M byte) đi lên; lưu lượng 12M byte của trạng thái optimizer không bao giờ phải đi qua bus.
<span class="nb-credit">Nguồn: Ren et al. (2021), <a href="https://arxiv.org/abs/2101.06840">ZeRO-Offload: Democratizing Billion-Scale Model Training</a>, Fig. 2. CC BY 4.0.</span></figcaption>
</figure>

## Khi nào cần thêm tensor parallelism {#when-to-add-tensor-parallelism}
Khi có đủ GPU, chỉ riêng FSDP đã chứa được trạng thái của những mô hình rất lớn. Nhưng vẫn có ba lý do để kết hợp nó với một cách thứ hai, **tensor parallelism**: cắt mỗi ma trận trọng số thành $$t$$ phần, để $$t$$ GPU cùng nhau tính mọi lớp trên cùng những token. Bài tiếp theo giải thích cách làm ([[Tensor and Pipeline Parallelism]]); ở đây chỉ cần biết lý do.

**Batch toàn cục.** Song song dữ liệu không thể chia nhỏ một chuỗi, nên mỗi GPU phải xử lý ít nhất một chuỗi. Trên 4096 GPU với các chuỗi 4096 token, đó là $$4{,}096 \times 4{,}096 \approx 17$$ triệu token mỗi bước. Mỗi GPU có 4,096 token, gấp năm lần mức 780 đủ để che các phép gom, và cả batch thường lớn hơn mức mà thêm dữ liệu mỗi bước vẫn còn giúp huấn luyện nhanh hơn. Với tensor parallelism bậc $$t$$, $$t$$ GPU dùng chung một micro-batch, nên batch toàn cục nhỏ nhất giảm đi $$t$$ lần.

Nhưng cách này không làm các phép gom dễ che hơn. Mỗi GPU chỉ gom một lát $$1/t$$ của mỗi ma trận, nhưng cũng chỉ làm $$1/t$$ số FLOPs, nên một server vẫn cần đủ $$8 \times 780 = 6{,}240$$ token. Với $$t = 8$$, đó là hai chuỗi mỗi server thay vì tám. 4,096 GPU là 512 server, nên một bước có $$512 \times 2 \times 4{,}096 \approx 4$$ triệu token thay vì 17.

**Activation.** FSDP chia nhỏ trạng thái, không chia nhỏ activation. Mọi GPU đều lưu activation của micro-batch của mình cho mọi lớp, khoảng 18 GB cho một chuỗi 4096 token của mô hình 7B nếu không tính lại. Tensor parallelism, kèm một phần bổ sung gọi là sequence parallelism, chia phần lớn số đó cho $$t$$. Activation checkpointing thì bỏ phần lớn chúng đi rồi tính lại trong backward pass.

**Một lớp phải vừa bộ nhớ và chạy đủ nhanh.** FSDP gom cả một unit về mọi GPU và chạy nó ở đó. Với mô hình 70B có 80 lớp, một khối có khoảng 0.9 tỉ tham số, tức 1.75 GB khi gom ở bf16: vẫn ổn. Nhưng mỗi GPU phải tính cả lớp cho ít nhất một chuỗi. Thêm GPU thì mỗi bước xử lý được nhiều chuỗi hơn, nhưng một chuỗi không đi qua lớp nhanh hơn chút nào. Muốn rút ngắn bước thêm nữa, phải chia nhỏ chính các lớp.

Vì vậy các mô hình dense lớn (mô hình mà mỗi token dùng mọi tham số, khác với Mixture of Experts) thường được huấn luyện bằng cả hai: tensor parallelism với $$t = 8$$ bên trong mỗi server, nơi các phép all-reduce dày đặc của nó chạy qua NVLink, và FSDP giữa các server. Thay cho FSDP, một số lần chạy dùng ZeRO-1 cùng pipeline parallelism, cách giao cho mỗi nhóm GPU một số lớp. Ví dụ, một mô hình 70B trên 64 GPU chỉ dùng FSDP có $$16 \cdot 70 / 64 = 17.5$$ GB trạng thái mỗi GPU, vừa bộ nhớ, nhưng cần ít nhất một chuỗi mỗi GPU, tức 64 chuỗi mỗi bước; với $$t = 8$$, hai chuỗi mỗi server là đủ để che các phép gom giữa các node, tức 16 chuỗi mỗi bước.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Tính lại điều kiện prefetch cho H100 (989 TFLOP/s, $$u = 0.5$$): mỗi GPU cần bao nhiêu token để che được các phép gom qua NVLink 450 GB/s, và giữa các server 8 GPU với một card mạng 400 Gb/s cho mỗi GPU?</summary>

Điều kiện là $$b \ge u\pi/\beta$$, và $$u\pi = 0.5 \times 989 \times 10^{12} \approx 4.9 \times 10^{14}$$ FLOP/s. Bên trong một server, ta được $$4.9 \times 10^{14} / 4.5 \times 10^{11} \approx 1{,}100$$ token. Giữa các server, tám card mạng chia nhau số byte cần gom, nên $$\beta = 8 \times 50 = 400$$ GB/s (400 Gb/s là 50 GB/s) và $$4.9 \times 10^{14} / 4 \times 10^{11} \approx 1{,}200$$ token. Khả năng tính toán tăng nhanh hơn đường truyền, nên GPU nhanh hơn lại cần nhiều token hơn trên mỗi GPU, chứ không phải ít hơn ([Khi nào prefetch che được các phép gom?](#when-does-prefetching-hide-the-gathers)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">ZeRO stage 1 và 2 giảm bộ nhớ đi nhiều lần. Vì sao chúng không gửi nhiều byte hơn DDP?</summary>

Một phép all-reduce đúng bằng một reduce-scatter nối tiếp một all-gather. Phép all-reduce gradient của DDP được thay bằng reduce-scatter gradient (mỗi GPU nhận tổng gradient của phần nó cập nhật) và all-gather trọng số đã cập nhật: vẫn hai nửa đó, tổng cộng khoảng $$2\Psi$$. Chỉ stage 3, vốn còn phải gom trọng số trước mỗi lớp ở cả hai lượt, mới tốn hơn, khoảng $$3\Psi$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Cho đơn giản, có người bọc cả mô hình 7B thành một unit FSDP duy nhất. Chuyện gì sẽ hỏng?</summary>

Unit là thứ được gom, nên mọi GPU sẽ gom cả 14 GB trọng số bf16 một lúc, mất luôn khoản tiết kiệm bộ nhớ của stage 3, và khi chỉ có một unit thì không có unit kế tiếp nào để việc gom chạy chồng lên phần tính toán. Mỗi unit là một khối Transformer giữ phần tốn thêm ở khoảng 1–1.5 GB và để prefetch che được các phép gom ([Kích thước unit và đỉnh bộ nhớ](#unit-size-and-peak-memory)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình 7B huấn luyện trên 8 server, mỗi server 8 GPU. Hãy so chia nhỏ toàn bộ trên cả 64 GPU với chia nhỏ lai theo nhóm 8: trạng thái trên mỗi GPU, và số byte mỗi GPU phải gửi qua mạng chậm.</summary>

Chia nhỏ toàn bộ: $$112 / 64 = 1.75$$ GB trạng thái, nhưng cả ba phép collective đều trải trên nhiều server. Mỗi server truyền khoảng $$3\Psi \approx 42$$ GB mỗi bước qua mạng, tức 5.3 GB mỗi GPU nếu tám card mạng chia nhau gánh, và hai phần ba số đó là các phép gom mà từng lớp phải chờ. Chia nhỏ lai: $$16N/8 = 14$$ GB trạng thái, các phép gom chạy trên NVLink, và chỉ khoảng $$2\Psi/8 = 3.5$$ GB mỗi GPU đi qua mạng, toàn là gradient mà không lớp nào phải chờ. Với GPU 80 GB, phần bộ nhớ thêm vào là chấp nhận được, và không lớp nào phải chờ mạng chậm ([Các chiến lược chia nhỏ](#sharding-strategies)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Khi dùng FSDP, một đồng nghiệp cắt gradient (gradient clipping) bằng cách tính chuẩn của phần gradient cục bộ trên mỗi GPU. Vì sao như vậy là sai?</summary>

Ngưỡng cắt áp dụng cho chuẩn của toàn bộ gradient. Mỗi rank chỉ thấy chuẩn của phần mình và nhân phần đó với một hệ số khác nhau, nên bước cập nhật không còn là gradient đầy đủ đã được cắt. Chuẩn toàn cục cần tổng bình phương trên mọi phần, tức một all-reduce của một con số trên mỗi GPU ([Những chỗ dễ hỏng](#things-that-break)).

</details>

## Tìm hiểu thêm {#learn-more}
- [ZeRO paper (Rajbhandari et al.)](https://arxiv.org/abs/1910.02054): phân tích bộ nhớ, ba stage ($$P_{os}$$, $$P_{os+g}$$, $$P_{os+g+p}$$) và phân tích giao tiếp của chúng.
- [PyTorch FSDP paper (Zhao et al.)](https://arxiv.org/abs/2304.11277): unit, thiết kế flat-parameter, prefetch, chia nhỏ lai và các số đo về khả năng mở rộng.
- [ZeRO-Offload paper (Ren et al.)](https://arxiv.org/abs/2101.06840): nên chuyển gì sang CPU và vì sao bước optimizer là phần nên chuyển.
- [Hugging Face, The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): các phần về ZeRO, có sơ đồ cho từng stage và thông lượng đo được.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): chương về song song hóa quá trình huấn luyện, suy ra khi nào FSDP bị giới hạn bởi tính toán bằng đúng lập luận roofline như ở trên, và chương về GPU, làm lại phép tính đó cho các cụm H100.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): các bài giảng về song song hóa, và bài tập tự cài đặt DDP cùng việc chia nhỏ trạng thái optimizer.
