---
title: Collective Communication
subtitle: "Giao tiếp tập thể giữa các GPU"
updated: 2027-01-01
order: 4
tags: [scaling, distributed]
aliases: [All-Reduce, NCCL]
---
> **Vì sao quan trọng?** Ngay khi một mô hình được huấn luyện hoặc phục vụ trên nhiều hơn một GPU, các GPU phải trao đổi gradient, activation hoặc các mảnh trọng số ở mỗi bước. Chỉ vài phép toán tập thể (collective) tiêu chuẩn (all-reduce, all-gather, reduce-scatter, all-to-all) đã bao quát gần như toàn bộ việc này. Và một mô hình chi phí chỉ với hai tham số sẽ cho bạn biết một cấu hình song song bị giới hạn bởi tính toán hay bởi đường truyền giữa các GPU, cũng như nên đặt mỗi kiểu song song ở đâu.

**Cần biết trước:** [[Memory Hierarchy and Bandwidth]] · [[NVLink, PCIe and Interconnects]]<br>**Đọc tiếp:** [[Data Parallelism]] · [[ZeRO and FSDP]] · [[Tensor and Pipeline Parallelism]] · [[Inference Serving]]
{: .nb-path}

## Tám GPU, một gradient {#eight-gpus-one-gradient}
Sau backward pass của huấn luyện [[Data Parallelism|song song dữ liệu]], mỗi GPU trong $$p$$ GPU giữ vector gradient riêng $$g_k$$, dài $$N$$ byte. GPU nào cũng cần tổng $$\sum_k g_k$$ (rồi chia cho $$p$$). Chúng nên lấy tổng này bằng cách nào?

Cách hiển nhiên: mọi GPU gửi gradient của mình cho GPU 0, GPU 0 cộng lại rồi gửi tổng về cho mọi GPU. Khi đó GPU 0 nhận $$(p-1)N$$ byte và gửi $$(p-1)N$$ byte, trong khi các GPU khác ngồi không. Với một mô hình 7B ở bf16 ($$N = 14$$ GB) trên 8 GPU, riêng GPU 0 phải nhận 98 GB. Đường truyền của nó trở thành nút thắt cổ chai, và thời gian tăng tuyến tính theo $$p$$.

Cách tốt hơn là để mọi GPU gửi và nhận cùng lúc, và mỗi byte đi càng ít càng tốt. Với cách này, mỗi GPU chỉ chuyển khoảng $$2N$$ byte, *bất kể* $$p$$ là bao nhiêu. Cách đó, gọi là ring all-reduce (all-reduce vòng), cùng các biến thể của nó là những gì các thư viện như **NCCL** của NVIDIA cài đặt, và là thứ `torch.distributed` gọi đến bên dưới.

## Các phép toán cơ bản {#the-primitives}
Phép toán tập thể (collective) là phép toán mà cả $$p$$ GPU (thường gọi là các *rank*) cùng gọi. Hãy hình dung buffer của mỗi GPU gồm $$p$$ mảnh bằng nhau, mỗi mảnh $$N/p$$ byte.

| phép tập thể | trước | sau |
|---|---|---|
| broadcast | rank 0 có $$x$$ | mọi rank đều có $$x$$ |
| reduce | rank $$k$$ có $$x_k$$ | rank 0 có $$\sum_k x_k$$ |
| all-reduce | rank $$k$$ có $$x_k$$ | mọi rank đều có $$\sum_k x_k$$ |
| reduce-scatter | rank $$k$$ có $$x_k$$ | rank $$k$$ có mảnh thứ $$k$$ của $$\sum_j x_j$$ |
| all-gather | rank $$k$$ có mảnh $$k$$ | mọi rank đều có đủ $$p$$ mảnh |
| all-to-all | rank $$k$$ có các mảnh $$c_{k,1}, \dots, c_{k,p}$$ | rank $$j$$ có $$c_{1,j}, \dots, c_{p,j}$$ |

Phép rút gọn thường là phép cộng, nhưng max hay min cũng được. All-to-all là một phép chuyển vị phân tán: mỗi rank gửi một mảnh khác nhau cho từng rank khác. Đây là phép tập thể của các mô hình Mixture of Experts, nơi mỗi token phải đi tới GPU chứa expert của nó rồi quay về.

<figure class="nb-fig">
<img src="/assets/img/notebook/collective-communication-primitives.png" alt="Ba sơ đồ trên GPU 0, 1 và 2. AllGather: mỗi GPU bắt đầu với một khối màu và kết thúc với cả ba. ReduceScatter: mỗi GPU bắt đầu với các mảnh 1, 2, 3, chúng đi qua một hộp rút gọn, và GPU k kết thúc với mảnh k đã rút gọn. AllToAll: mỗi GPU bắt đầu với các mảnh 1, 2, 3 và GPU k kết thúc với mảnh k từ mọi GPU." width="600" loading="lazy">
<figcaption>Hình 1. Ba phép toán cơ bản trên 3 GPU. All-gather: mỗi rank đóng góp một mảnh và cuối cùng rank nào cũng có tất cả. Reduce-scatter: mảnh k của mọi rank được rút gọn, và chỉ rank k giữ kết quả. All-to-all: rank k nhận mảnh k từ mọi rank, một phép chuyển vị không có phép tính số học nào.
<span class="nb-credit">Nguồn: Austin et al. (2025), <a href="https://jax-ml.github.io/scaling-book/sharding/">How to Scale Your Model</a>, "Sharded Matrices and How to Multiply Them". MIT.</span></figcaption>
</figure>

Hai trong số này là hai nửa của một phép thứ ba:

$$
\text{all-reduce} = \text{reduce-scatter} + \text{all-gather} .
$$

Sau reduce-scatter, rank $$k$$ sở hữu tổng hoàn chỉnh của mảnh $$k$$; all-gather trao mọi mảnh đã hoàn chỉnh cho tất cả. Cách phân rã này chính là cách all-reduce nhanh hoạt động, và cũng là lý do ZeRO có thể thay all-reduce của DDP bằng một reduce-scatter và một all-gather mà không tốn thêm gì ([[Data Parallelism#ZeRO|ZeRO]]).

## Ring all-reduce {#the-ring-all-reduce}
Xếp $$p$$ GPU thành một vòng, $$0 \to 1 \to \dots \to p-1 \to 0$$, mỗi GPU chỉ gửi cho GPU kề bên phải.

**Tính tay với ba GPU.** Mỗi GPU giữ ba mảnh a, b, c, ở đây mỗi mảnh chỉ là một con số, và GPU nào cũng cần ba tổng 111, 222 và 333. Ở bước 1, GPU 0 gửi mảnh a của nó, GPU 1 gửi mảnh b và GPU 2 gửi mảnh c. Bên nhận cộng thứ vừa đến vào bản sao của mình. Ở bước 2, mỗi GPU chuyển tiếp đúng mảnh mà nó vừa cộng vào:

| | ban đầu (a, b, c) | sau bước 1 | sau bước 2 |
|---|---|---|---|
| GPU 0 | 1, 2, 3 | 1, 2, 303 | 1, **222**, 303 |
| GPU 1 | 10, 20, 30 | 11, 20, 30 | 11, 20, **333** |
| GPU 2 | 100, 200, 300 | 100, 220, 300 | **111**, 220, 300 |

Sau hai bước, mỗi GPU sở hữu một tổng hoàn chỉnh (in đậm), và đó chính là một reduce-scatter. Thêm hai bước nữa để chuyền các số in đậm quanh vòng, rồi GPU nào cũng có đủ cả ba. Ở bước nào cả ba đường truyền cũng đều bận.

**Reduce-scatter trong $$p - 1$$ bước.** Cách này đúng với mọi $$p$$. Một mảnh đi vòng quanh sẽ nhặt thêm phần đóng góp của một GPU sau mỗi chặng. Sau $$p - 1$$ chặng, nó đã đi qua mọi GPU, nên tổng của nó đã hoàn chỉnh. Viết bằng ký hiệu: ở bước $$s = 0, 1, \dots, p-2$$, GPU $$i$$ gửi mảnh $$(i - s) \bmod p$$ trong buffer hiện tại của nó cho GPU $$i+1$$, GPU này cộng nó vào bản sao mảnh đó của mình. Cuối cùng, GPU $$i$$ giữ tổng hoàn chỉnh của mảnh $$(i + 1) \bmod p$$.

**All-gather trong $$p - 1$$ bước nữa.** Giờ mỗi mảnh hoàn chỉnh lại được chuyền quanh vòng thêm một lượt, lần này được sao chép thay vì cộng, cho đến khi GPU nào cũng có đủ.

<figure class="nb-fig">
<svg viewBox="0 0 640 210" width="640" role="img" aria-label="Ring all-reduce trên 4 GPU: reduce-scatter rồi all-gather, thể hiện mỗi mảnh đã chứa phần đóng góp của bao nhiêu GPU">
<text class="tb" x="60" y="18" font-size="12">reduce-scatter</text>
<text class="ts" x="60" y="32">sau bước 1</text>
<text class="ts tc" x="74.0" y="42">a</text>
<text class="ts tc" x="102.0" y="42">b</text>
<text class="ts tc" x="130.0" y="42">c</text>
<text class="ts tc" x="158.0" y="42">d</text>
<text class="ts" x="10" y="63">GPU 0</text>
<rect class="f1" fill-opacity="0.35" x="60" y="46" width="26" height="24"/>
<text class="ts tc" x="73.0" y="62">1</text>
<rect class="f1" fill-opacity="0.35" x="88" y="46" width="26" height="24"/>
<text class="ts tc" x="101.0" y="62">1</text>
<rect class="f1" fill-opacity="0.35" x="116" y="46" width="26" height="24"/>
<text class="ts tc" x="129.0" y="62">1</text>
<rect class="f1" fill-opacity="0.55" x="144" y="46" width="26" height="24"/>
<text class="ts tc" x="157.0" y="62">2</text>
<text class="ts" x="10" y="89">GPU 1</text>
<rect class="f1" fill-opacity="0.55" x="60" y="72" width="26" height="24"/>
<text class="ts tc" x="73.0" y="88">2</text>
<rect class="f1" fill-opacity="0.35" x="88" y="72" width="26" height="24"/>
<text class="ts tc" x="101.0" y="88">1</text>
<rect class="f1" fill-opacity="0.35" x="116" y="72" width="26" height="24"/>
<text class="ts tc" x="129.0" y="88">1</text>
<rect class="f1" fill-opacity="0.35" x="144" y="72" width="26" height="24"/>
<text class="ts tc" x="157.0" y="88">1</text>
<text class="ts" x="10" y="115">GPU 2</text>
<rect class="f1" fill-opacity="0.35" x="60" y="98" width="26" height="24"/>
<text class="ts tc" x="73.0" y="114">1</text>
<rect class="f1" fill-opacity="0.55" x="88" y="98" width="26" height="24"/>
<text class="ts tc" x="101.0" y="114">2</text>
<rect class="f1" fill-opacity="0.35" x="116" y="98" width="26" height="24"/>
<text class="ts tc" x="129.0" y="114">1</text>
<rect class="f1" fill-opacity="0.35" x="144" y="98" width="26" height="24"/>
<text class="ts tc" x="157.0" y="114">1</text>
<text class="ts" x="10" y="141">GPU 3</text>
<rect class="f1" fill-opacity="0.35" x="60" y="124" width="26" height="24"/>
<text class="ts tc" x="73.0" y="140">1</text>
<rect class="f1" fill-opacity="0.35" x="88" y="124" width="26" height="24"/>
<text class="ts tc" x="101.0" y="140">1</text>
<rect class="f1" fill-opacity="0.55" x="116" y="124" width="26" height="24"/>
<text class="ts tc" x="129.0" y="140">2</text>
<rect class="f1" fill-opacity="0.35" x="144" y="124" width="26" height="24"/>
<text class="ts tc" x="157.0" y="140">1</text>
<text class="t tc" x="212" y="102">→</text>
<text class="tb" x="260" y="18" font-size="12">reduce-scatter, 3 bước</text>
<text class="ts" x="260" y="32">mỗi GPU một mảnh đủ</text>
<text class="ts tc" x="274.0" y="42">a</text>
<text class="ts tc" x="302.0" y="42">b</text>
<text class="ts tc" x="330.0" y="42">c</text>
<text class="ts tc" x="358.0" y="42">d</text>
<rect class="f1" fill-opacity="0.35" x="260" y="46" width="26" height="24"/>
<text class="ts tc" x="273.0" y="62">1</text>
<rect class="f3" fill-opacity="0.85" x="288" y="46" width="26" height="24"/>
<text class="ts tc" x="301.0" y="62">4</text>
<rect class="f1" fill-opacity="0.75" x="316" y="46" width="26" height="24"/>
<text class="ts tc" x="329.0" y="62">3</text>
<rect class="f1" fill-opacity="0.55" x="344" y="46" width="26" height="24"/>
<text class="ts tc" x="357.0" y="62">2</text>
<rect class="f1" fill-opacity="0.55" x="260" y="72" width="26" height="24"/>
<text class="ts tc" x="273.0" y="88">2</text>
<rect class="f1" fill-opacity="0.35" x="288" y="72" width="26" height="24"/>
<text class="ts tc" x="301.0" y="88">1</text>
<rect class="f3" fill-opacity="0.85" x="316" y="72" width="26" height="24"/>
<text class="ts tc" x="329.0" y="88">4</text>
<rect class="f1" fill-opacity="0.75" x="344" y="72" width="26" height="24"/>
<text class="ts tc" x="357.0" y="88">3</text>
<rect class="f1" fill-opacity="0.75" x="260" y="98" width="26" height="24"/>
<text class="ts tc" x="273.0" y="114">3</text>
<rect class="f1" fill-opacity="0.55" x="288" y="98" width="26" height="24"/>
<text class="ts tc" x="301.0" y="114">2</text>
<rect class="f1" fill-opacity="0.35" x="316" y="98" width="26" height="24"/>
<text class="ts tc" x="329.0" y="114">1</text>
<rect class="f3" fill-opacity="0.85" x="344" y="98" width="26" height="24"/>
<text class="ts tc" x="357.0" y="114">4</text>
<rect class="f3" fill-opacity="0.85" x="260" y="124" width="26" height="24"/>
<text class="ts tc" x="273.0" y="140">4</text>
<rect class="f1" fill-opacity="0.75" x="288" y="124" width="26" height="24"/>
<text class="ts tc" x="301.0" y="140">3</text>
<rect class="f1" fill-opacity="0.55" x="316" y="124" width="26" height="24"/>
<text class="ts tc" x="329.0" y="140">2</text>
<rect class="f1" fill-opacity="0.35" x="344" y="124" width="26" height="24"/>
<text class="ts tc" x="357.0" y="140">1</text>
<text class="t tc" x="412" y="102">→</text>
<text class="tb" x="460" y="18" font-size="12">all-gather, 3 bước</text>
<text class="ts" x="460" y="32">all-reduce xong</text>
<text class="ts tc" x="474.0" y="42">a</text>
<text class="ts tc" x="502.0" y="42">b</text>
<text class="ts tc" x="530.0" y="42">c</text>
<text class="ts tc" x="558.0" y="42">d</text>
<rect class="f3" fill-opacity="0.85" x="460" y="46" width="26" height="24"/>
<rect class="f3" fill-opacity="0.85" x="488" y="46" width="26" height="24"/>
<rect class="f3" fill-opacity="0.85" x="516" y="46" width="26" height="24"/>
<rect class="f3" fill-opacity="0.85" x="544" y="46" width="26" height="24"/>
<rect class="f3" fill-opacity="0.85" x="460" y="72" width="26" height="24"/>
<rect class="f3" fill-opacity="0.85" x="488" y="72" width="26" height="24"/>
<rect class="f3" fill-opacity="0.85" x="516" y="72" width="26" height="24"/>
<rect class="f3" fill-opacity="0.85" x="544" y="72" width="26" height="24"/>
<rect class="f3" fill-opacity="0.85" x="460" y="98" width="26" height="24"/>
<rect class="f3" fill-opacity="0.85" x="488" y="98" width="26" height="24"/>
<rect class="f3" fill-opacity="0.85" x="516" y="98" width="26" height="24"/>
<rect class="f3" fill-opacity="0.85" x="544" y="98" width="26" height="24"/>
<rect class="f3" fill-opacity="0.85" x="460" y="124" width="26" height="24"/>
<rect class="f3" fill-opacity="0.85" x="488" y="124" width="26" height="24"/>
<rect class="f3" fill-opacity="0.85" x="516" y="124" width="26" height="24"/>
<rect class="f3" fill-opacity="0.85" x="544" y="124" width="26" height="24"/>
<text class="ts" x="10" y="176">số = mảnh đó đã cộng giá trị của bao nhiêu GPU (xanh lá = đủ cả 4)</text>
<text class="ts" x="10" y="194">mỗi bước, mọi GPU gửi một mảnh (N/4 byte) cho GPU kề bên phải trong vòng 0 → 1 → 2 → 3 → 0</text>
</svg>
<figcaption>Hình 2. Ring all-reduce trên 4 GPU, với buffer được cắt thành các mảnh a–d. Mỗi ô ghi số GPU có giá trị đã được cộng vào bản sao mảnh đó của GPU này. Sau một bước reduce-scatter, bốn mảnh chứa phần đóng góp của hai GPU; sau ba bước, mỗi GPU sở hữu một tổng hoàn chỉnh (xanh lá), chẳng hạn GPU 0 sở hữu b; sau đó ba bước all-gather sao chép các mảnh hoàn chỉnh cho tất cả.</figcaption>
</figure>

### Đếm số byte {#counting-the-bytes}
Trong mỗi bước của $$2(p-1)$$ bước, mọi GPU gửi một mảnh $$N/p$$ byte và nhận một mảnh. Vậy mỗi GPU gửi

$$
2(p - 1) \cdot \frac{N}{p} = 2 \, \frac{p - 1}{p} \, N
$$

byte, và nhận cũng chừng đó. Với $$p = 2$$ là $$N$$; với $$p = 8$$ là $$1.75N$$; với $$p = 1024$$ là $$1.998N$$. Không bao giờ vượt quá $$2N$$. Mọi đường truyền đều bận ở mọi bước, nên nếu mỗi đường truyền mang được $$\beta$$ byte mỗi giây, phần thời gian do băng thông là $$2\frac{p-1}{p} N / \beta$$, về cơ bản không phụ thuộc vào số GPU.

<figure class="nb-fig">
<div class="nb-widget" data-widget="ring-allreduce" data-config='{"gpus":4,"gb":14,"link":"nvlink3"}'></div>
<figcaption>Thử xem: ring all-reduce gradient bf16 của một mô hình 7B (N = 14 GB) trên 4 GPU. Nhấn Bước để xem reduce-scatter cộng thêm giá trị của một GPU sau mỗi chặng, cho tới khi mỗi GPU giữ một mảnh đã cộng đủ (xanh lá), rồi all-gather chép các mảnh đã xong đi khắp vòng. Tổng cộng mỗi GPU gửi 2(p − 1)/p · N, ở đây là 21 GB; tăng vòng lên 8 GPU thì con số này chỉ lên 24.5 GB, còn cách ngây thơ qua GPU 0 tăng tỉ lệ với p. Thời gian chỉ ước lượng theo băng thông đỉnh của đường truyền (NVLink trên A100, khoảng 300 GB/s mỗi chiều), bỏ qua phần độ trễ.</figcaption>
</figure>

### Vì sao không thể làm tốt hơn {#why-you-cannot-do-better}
$$2\frac{p-1}{p}N$$ chỉ là một thuật toán tốt, hay là tối ưu? Hãy theo dõi một con số duy nhất trong buffer. Lúc đầu, mỗi GPU trong $$p$$ GPU giữ giá trị riêng của mình cho con số đó, và cuối cùng GPU nào cũng phải có tổng. Xét GPU đầu tiên biết được tổng (nếu có nhiều GPU cùng lúc thì chọn một). Tính đến lúc đó, mỗi GPU trong $$p - 1$$ GPU còn lại đều đã gửi ít nhất một lần, nên con số này đã tốn ít nhất $$p - 1$$ lượt truyền. Mà $$p - 1$$ GPU đó vẫn còn phải nhận tổng: ít nhất $$p - 1$$ lượt nữa. Vậy mỗi con số trong buffer tốn ít nhất $$2(p - 1)$$ lượt truyền, dù sắp xếp công việc thế nào. Chia đều cho $$p$$ GPU, mỗi GPU phải gửi $$2\frac{p-1}{p}N$$ byte. Ring làm đúng như vậy, nên nó tối ưu về băng thông.

Phép đếm này giả định rằng chỉ GPU mới cộng được. Từ thế hệ H100, NVSwitch cũng cộng được (NVIDIA gọi là SHARP): mỗi GPU gửi buffer của mình một lần, switch cộng lại, rồi mỗi GPU nhận kết quả một lần, khoảng $$N$$ byte thay vì $$2N$$. Trong thực tế mức lợi nhỏ hơn, băng thông chỉ tăng khoảng 30% trên một server 8×H100 (cùng nguồn với Hình 3).

## Mô hình chi phí với độ trễ và băng thông {#a-cost-model-with-latency-and-bandwidth}
Thời gian của một thông điệp thật không chỉ là số byte chia băng thông. Mỗi lần gửi còn phải trả một chi phí khởi động cố định: chi phí phần mềm, đồng bộ hóa, thời gian để byte đầu tiên đi qua đường truyền. **Mô hình alpha-beta** tiêu chuẩn tính chi phí cho một thông điệp $$n$$ byte là

$$
T(n) = \alpha + \frac{n}{\beta} ,
$$

với độ trễ (latency) $$\alpha$$ (giây) và băng thông $$\beta$$ (byte mỗi giây), giống cách tách đôi cho bộ nhớ trong [[Memory Hierarchy and Bandwidth#Bandwidth and latency are different limits|Memory Hierarchy and Bandwidth]]. Ring all-reduce có $$2(p-1)$$ bước nối tiếp nhau, mỗi bước gửi $$N/p$$ byte:

$$
T_{\text{ring}} = 2(p - 1)\, \alpha + 2 \, \frac{p - 1}{p} \, \frac{N}{\beta} .
$$

Số hạng băng thông giữ nguyên khi $$p$$ tăng; **số hạng độ trễ tăng tuyến tính** theo $$p$$. Số hạng nào đáng kể là tùy kích thước thông điệp. Với 8 GPU, $$\beta = 300$$ GB/s và giả sử $$\alpha = 5\ \mu\text{s}$$:

| thông điệp $$N$$ | số hạng độ trễ | số hạng băng thông |
|---|---|---|
| 16 KB | 70 µs | 0.1 µs |
| 25 MB | 70 µs | 146 µs |
| 14 GB | 70 µs | 81,667 µs |

Với gradient lớn, số hạng thứ hai chiếm ưu thế và ring là lý tưởng. Với thông điệp nhỏ trên nhiều GPU, số hạng thứ nhất lấn át, và các thư viện chuyển sang thuật toán **cây (tree)**, chỉ cần khoảng $$\log_2 p$$ bước nối tiếp, đổi lại tốn thêm một ít băng thông. NCCL chọn thuật toán và giao thức cho từng lời gọi dựa trên kích thước thông điệp và cấu trúc kết nối (topology).

Hình 3 cho thấy cả hai chế độ trong một phép đo trên một node 8 GPU.

<figure class="nb-fig">
<img src="/assets/img/notebook/collective-communication-allreduce-bandwidth.png" alt="Biểu đồ đường của băng thông all-reduce tính bằng byte mỗi giây theo kích thước thông điệp từ 10 kilobyte đến 10 gigabyte trên trục log, trên một node 8xH100. Bus bandwidth (xanh dương) và algorithm bandwidth (cam) gần bằng không khi dưới 1 megabyte, tăng vọt trong khoảng 1 đến 100 megabyte, rồi chững lại gần 370 và 210 gigabyte mỗi giây; một đường ngang đánh dấu 450 gigabyte mỗi giây." width="600" loading="lazy">
<figcaption>Hình 3. Thông lượng all-reduce đo được trên một node 8×H100 theo kích thước thông điệp, khi tắt tính năng cộng ngay trong switch (SHARP). Algorithm bandwidth (cam) là N chia cho thời gian; bus bandwidth (xanh dương) nhân nó với 2(p − 1)/p, tức số byte mỗi GPU thực sự gửi, nên có thể so sánh với tốc độ đường truyền (đường ngang, 450 GB/s). Dưới khoảng 1 MB, số hạng α chiếm ưu thế và gần như không đạt được băng thông nào; chỉ những thông điệp hàng trăm MB mới đến gần giới hạn β, và ngay cả chúng cũng dừng ở khoảng 80% giới hạn đó.
<span class="nb-credit">Nguồn: Austin et al. (2025), <a href="https://jax-ml.github.io/scaling-book/gpus/">How to Scale Your Model</a>, "How to Think About GPUs". MIT.</span></figcaption>
</figure>

### Đường truyền nhanh và chậm nằm ở đâu {#where-the-links-are-fast-and-slow}
$$\beta$$ không phải một con số duy nhất. Một cụm A100 điển hình có hai loại đường truyền rất khác nhau:

- **NVLink bên trong một server**: khoảng 300 GB/s mỗi chiều cho mỗi GPU (tổng 600 GB/s) giữa 8 GPU của một node, đi qua NVSwitch nên mọi cặp GPU đều nối trực tiếp với nhau.
- **Mạng giữa các server**: InfiniBand hoặc Ethernet, thường là một đường 200 Gb/s (25 GB/s) cho mỗi GPU. Chậm hơn khoảng 12 lần tính trên mỗi GPU.

Một vòng trải qua nhiều server sẽ chạy với tốc độ của chặng chậm nhất, nên sẽ lãng phí NVLink. Vì vậy các thư viện dùng thuật toán **phân cấp (hierarchical)**, làm càng nhiều việc càng tốt bên trong mỗi server trước:

1. Reduce-scatter bên trong mỗi node qua NVLink. Giờ mỗi GPU trong 8 GPU giữ một mảnh, nhỏ hơn buffer đầy đủ 8 lần.
2. All-reduce các mảnh này giữa các node, mỗi GPU dùng đường mạng riêng của nó, song song với các GPU khác.
3. All-gather bên trong mỗi node qua NVLink.

NCCL đạt hiệu quả tương tự bằng cách chạy nhiều vòng hoặc nhiều cây cùng lúc, mỗi cái ra khỏi server qua một card mạng khác nhau. Dù theo cách nào, thứ quyết định khi đi giữa các server là tổng băng thông mạng của cả server, ở đây là $$8 \times 25 = 200$$ GB/s, chứ không phải của một đường truyền riêng lẻ. Ví dụ ở mục [All-reduce gradient của một mô hình 7B](#all-reducing-a-7b-models-gradients) tính thời gian cho cả ba bước.

Khoảng cách giữa NVLink và mạng cũng là thứ quyết định nên đặt mỗi kiểu song song ở đâu; với tensor parallelism, điều này được suy ra trong [[Tensor and Pipeline Parallelism#Why tensor parallelism stays inside a node|vì sao tensor parallelism chỉ nằm trong một node]].

## Chiến lược nào dùng phép tập thể nào {#which-strategy-uses-which-collective}
Từ góc nhìn của mạng, mỗi chiến lược song song là một mẫu hình các phép tập thể. Bản thân các chiến lược được dạy ở những bài tiếp theo, nên khi đọc lần đầu, hãy coi danh sách này là phần xem trước và quay lại sau. Trong đó, $$\Psi = 2N_{\text{params}}$$ là kích thước trọng số bf16, $$b \cdot s$$ là số token trong một micro-batch (phần của batch mà một GPU xử lý mỗi lượt) và $$d$$ là độ rộng mô hình.

- **[[Data Parallelism|DDP]]**: mỗi GPU có một bản sao đầy đủ của mô hình và một phần riêng của batch. Một all-reduce gradient mỗi bước, khoảng $$2\Psi$$ mỗi GPU, chồng lấp với backward pass theo từng bucket.
- **[[ZeRO and FSDP|ZeRO]]-1/2**: giống DDP, nhưng các GPU chia nhau giữ trạng thái optimizer, và ở stage 2 chia cả gradient. Reduce-scatter gradient, all-gather trọng số đã cập nhật; vẫn là $$2\Psi$$.
- **[[ZeRO and FSDP|FSDP]] / ZeRO-3**: các GPU chia nhau giữ cả trọng số. All-gather trọng số của mỗi lớp ở forward pass và một lần nữa ở backward pass, reduce-scatter gradient của lớp đó: khoảng $$3\Psi$$. Một lớp không thể bắt đầu trước khi trọng số của nó đến, nên các phép gather được khởi động sớm (prefetch).
- **[[Tensor and Pipeline Parallelism|Tensor parallelism]]**: mỗi ma trận trọng số được cắt thành nhiều phần, mỗi GPU một phần. Mỗi lớp có hai all-reduce trên một activation kích thước $$b \cdot s \cdot d$$ ở forward pass và hai ở backward pass (hoặc các cặp reduce-scatter + all-gather khi dùng sequence parallelism). Các phép này diễn ra thường xuyên và chặn việc tính toán, nên tensor parallelism được giữ trong phạm vi NVLink.
- **[[Tensor and Pipeline Parallelism|Pipeline parallelism]]**: mỗi GPU giữ một số lớp. Không có phép tập thể nào, chỉ có các lần gửi point-to-point một activation giữa các stage kề nhau; đủ rẻ để đi qua mạng giữa các server.
- **Expert parallelism** (Mixture of Experts): một all-to-all để gửi token tới expert của chúng và một all-to-all nữa để mang kết quả về, ở mọi lớp MoE.
- **Suy luận với tensor parallelism**: vẫn hai all-reduce mỗi lớp, nhưng ở bước decode, mỗi lần chỉ mang $$b \cdot d$$ con số. Với $$b = 1$$ và $$d = 8192$$ ở bf16 là 16 KB, quá nhỏ để bị giới hạn bởi băng thông: số hạng độ trễ quyết định. Một mô hình 70B với 80 lớp thực hiện 160 lần như vậy cho mỗi token; giả sử mỗi lần 20 µs thì tốn khoảng 3 ms mỗi token, một phần đáng kể trong ngân sách độ trễ của [[Inference Serving]].

## All-reduce gradient của một mô hình 7B {#all-reducing-a-7b-models-gradients}
Lấy gradient bf16 của một mô hình 7B, $$N = 14$$ GB, trên một server 8 A100.

**Số byte.** Mỗi GPU gửi và nhận

$$
2 \cdot \frac{7}{8} \cdot 14\ \text{GB} = 24.5\ \text{GB}.
$$

**Thời gian qua NVLink.** Với khoảng 300 GB/s mỗi chiều, số hạng băng thông là $$24.5 / 300 \approx 82$$ ms mỗi bước. Một bước huấn luyện xử lý 16K token mỗi GPU tốn vài giây tính toán ([[Data Parallelism#The cost of the all-reduce|chi phí của all-reduce]]), nên đây chỉ là vài phần trăm, ngay cả trước khi chồng lấp.

**Bucket.** DDP không gửi 14 GB một lúc; nó all-reduce từng bucket 25 MB ngay khi gradient của bucket đó sẵn sàng, nhờ đó giao tiếp chồng lấp với phần còn lại của backward pass. Tức là nhiều nhất khoảng $$14\ \text{GB} / 25\ \text{MB} = 560$$ lần all-reduce mỗi bước. (DDP không bao giờ cắt nhỏ một tensor, mà gần như mọi ma trận của mô hình 7B đều lớn hơn 25 MB, nên con số thật gần 230 hơn.) Một bucket 25 MB phải trả số hạng độ trễ $$2(p-1)\alpha = 14\alpha$$; giả sử $$\alpha = 5\ \mu\text{s}$$ thì là 70 µs, bên cạnh số hạng băng thông $$1.75 \cdot 25\ \text{MB} / 300\ \text{GB/s} \approx 146\ \mu\text{s}$$. Bucket nhỏ hơn sẽ chồng lấp tốt hơn nhưng mất nhiều thời gian hơn cho độ trễ; bucket lớn hơn thì ngược lại. Giá trị mặc định là một thỏa hiệp giữa hai số hạng của mô hình chi phí.

**Qua 8 server (64 GPU).** Một vòng phẳng qua cả 64 GPU chạy với tốc độ của các chặng mạng 25 GB/s: $$2 \cdot \frac{63}{64} \cdot 14 / 25 \approx 1.1$$ s. Phiên bản phân cấp:

1. reduce-scatter bên trong mỗi node qua NVLink: $$\frac{7}{8} \cdot 14 / 300 \approx 41$$ ms, để lại cho mỗi GPU một mảnh 1.75 GB;
2. all-reduce mảnh đó giữa 8 node, 8 GPU của một node làm việc song song trên đường mạng riêng của chúng: $$2 \cdot \frac{7}{8} \cdot 1.75 / 25 \approx 123$$ ms;
3. all-gather bên trong mỗi node: thêm 41 ms.

Tổng cộng khoảng 0.2 s, nhanh hơn vòng phẳng khoảng 5 lần. Số byte ra khỏi mỗi server gần như không đổi ($$8 \times 2 \cdot \frac{7}{8} \cdot 1.75 = 24.5$$ GB so với $$2 \cdot \frac{63}{64} \cdot 14 \approx 27.6$$ GB), nhưng giờ có tám đường mạng cùng chở thay vì một. (Đây là các ước tính chỉ tính băng thông; thông lượng thực tế thấp hơn mức đỉnh của đường truyền.)

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Mười sáu GPU cần all-reduce một gradient 2 GB qua các đường truyền 300 GB/s. GPU bận nhất phải gửi bao nhiêu byte nếu theo cách "mọi GPU gửi về GPU 0", và nếu dùng ring?</summary>

Theo cách gửi về một gốc, GPU 0 nhận $$15 \times 2 = 30$$ GB rồi gửi ngược lại 30 GB, mỗi chiều mất khoảng 100 ms ở 300 GB/s. Với ring, mỗi GPU gửi $$2 \cdot \tfrac{15}{16} \cdot 2 = 3.75$$ GB, khoảng 12.5 ms, và mọi đường truyền cùng làm việc một lúc.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao thời gian băng thông của ring all-reduce gần như không đổi dù có 8 hay 1024 GPU?</summary>

Mỗi GPU gửi $$2\tfrac{p-1}{p}N$$ byte, con số này luôn ở ngay dưới $$2N$$ dù $$p$$ là bao nhiêu, và ở mỗi bước mọi đường truyền đều chở đúng một mảnh, nên không đường nào bị dồn tải. Lượng đó cũng chính là cận dưới khi chỉ GPU mới cộng được: mỗi con số cần $$p - 1$$ lượt truyền để được cộng đủ và $$p - 1$$ lượt nữa để đến mọi GPU ([Vì sao không thể làm tốt hơn](#why-you-cannot-do-better)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Phần băng thông của ring không phụ thuộc vào $$p$$, vậy mở rộng một job DDP từ 8 lên 512 GPU có miễn phí về mặt truyền thông không?</summary>

Không. Số hạng độ trễ $$2(p-1)\alpha$$ tăng tuyến tính: với giả định $$\alpha = 5\ \mu\text{s}$$, một vòng phẳng qua 512 GPU tốn khoảng 5 ms cho mỗi lần all-reduce, nên khoảng 230 bucket của một mô hình 7B sẽ mất hơn một giây mỗi bước chỉ riêng cho độ trễ. Vòng ring còn phải đi qua các đường mạng chậm. Vì thế các thư viện chuyển sang thuật toán dạng cây và phân cấp khi quy mô lớn ([Mô hình chi phí](#a-cost-model-with-latency-and-bandwidth)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trên một server 8 A100 (NVLink 300 GB/s), với mô hình 7B dùng FSDP / ZeRO-3, mỗi GPU gửi bao nhiêu dữ liệu mỗi bước, so với DDP?</summary>

FSDP all-gather trọng số hai lần và reduce-scatter gradient một lần, khoảng $$3 \cdot \tfrac{7}{8} \cdot 14 \approx 37$$ GB mỗi GPU, so với $$2 \cdot \tfrac{7}{8} \cdot 14 = 24.5$$ GB của DDP: khoảng 0.12 s so với 82 ms thời gian băng thông. Các lần all-gather còn nằm trên đường găng, nên phải được nạp trước (prefetch).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình 13B ($$d = 5120$$, 40 lớp) được phục vụ bằng tensor parallelism với batch size 1. Mỗi lần all-reduce khi decode lớn bao nhiêu, và chúng tốn bao nhiêu cho mỗi token nếu giả định mỗi lần mất 20 µs?</summary>

Mỗi lần chở $$b \cdot d = 5120$$ số bf16, khoảng 10 KB, nên thời gian của nó hoàn toàn là độ trễ. Với hai lần all-reduce mỗi lớp, mỗi token cần 80 lần, khoảng $$80 \times 20\ \mu\text{s} = 1.6$$ ms, bất kể băng thông của đường truyền là bao nhiêu.

</details>

## Tìm hiểu thêm {#learn-more}
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): chương về các phép tập thể và chi phí của chúng, và cách chúng xuất hiện trong mỗi chiến lược song song.
- [Hugging Face, The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): các phần về song song dữ liệu, ZeRO và tensor parallelism, kèm lượng giao tiếp mà mỗi cách cần.
- [CS149 Parallel Computing](https://gfxcourses.stanford.edu/cs149/): các bài giảng về chi phí giao tiếp và đồng bộ hóa trong chương trình song song.
- [ZeRO paper (Rajbhandari et al.)](https://arxiv.org/abs/1910.02054): phân tích giao tiếp cho thấy ZeRO-1/2 tốn bằng DDP, còn ZeRO-3 tốn gấp 1.5 lần.
