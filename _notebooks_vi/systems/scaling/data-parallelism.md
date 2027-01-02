---
title: Data Parallelism
subtitle: "Song song dữ liệu"
updated: 2027-01-02
order: 5
tags: [scaling, distributed]
aliases: [DDP]
---
> **Vì sao quan trọng?** Cách đơn giản nhất để huấn luyện trên nhiều GPU là đưa cho mỗi GPU một bản sao mô hình và một phần khác nhau của batch, rồi lấy trung bình các gradient. Đó là song song dữ liệu (data parallelism), và gần như mọi lần huấn luyện lớn đều dùng nó để xử lý được nhiều token hơn mỗi giây. Huấn luyện còn cần khoảng 16 byte bộ nhớ cho mỗi tham số để chứa trọng số, gradient và trạng thái optimizer, có thể nhiều hơn bộ nhớ của một GPU. Hai phương pháp họ hàng, ZeRO và FSDP, rải số byte này ra các GPU (chia nhỏ, sharding), mà không phải sửa một dòng code mô hình nào.

**Cần biết trước:** [[Stochastic Gradient Descent]] · [[Mixed-Precision Training]] · [[Memory Hierarchy and Bandwidth]] · [[FLOPs and Memory of a Transformer]]<br>**Đọc tiếp:** [[ZeRO and FSDP]] · [[Activation Checkpointing]] · [[Model Parallelism]] · [[Collective Communication]] · [[Job Schedulers and Slurm]]
{: .nb-path}

## Chia batch {#splitting-the-batch}
Huấn luyện một mô hình 7B trên $$2 \times 10^{12}$$ token tốn khoảng $$8.4 \times 10^{22}$$ FLOP ([[FLOPs and Memory of a Transformer#A 7B model by hand|tính tay cho một mô hình 7B]]): khoảng 7,800 ngày trên một GPU A100 chạy ở 40% tốc độ đỉnh, một con số thực tế. Muốn xong trong khoảng một tuần, bạn cần khoảng một nghìn GPU làm việc cùng lúc. Câu hỏi là chia việc thế nào.

Thứ dễ chia nhất là dữ liệu. Mỗi bước huấn luyện dùng một [[Stochastic Gradient Descent|mini-batch]] gồm $$B$$ mẫu, và gradient của nó là trung bình các gradient của từng mẫu. Một phép trung bình có thể tính theo từng phần. Vậy hãy đặt một bản sao đầy đủ của mô hình trên mỗi GPU trong $$p$$ GPU và đưa cho mỗi GPU $$B/p$$ mẫu riêng của batch. Mỗi GPU tính gradient trên các mẫu của mình. Sau đó lấy trung bình $$p$$ gradient, và mọi GPU áp dụng cùng một cập nhật. Đó là **song song dữ liệu**. Công cụ của PyTorch cho việc này tên là `DistributedDataParallel` (DDP).

### Vì sao gradient trung bình đúng bằng gradient của batch lớn {#why-the-averaged-gradient-is-exactly-the-big-batch-gradient}
Lấy một batch 4 mẫu, có gradient theo một trọng số nào đó là 1, 3, 5 và 7. Một GPU giữ cả batch sẽ lấy trung bình: $$(1 + 3 + 5 + 7)/4 = 4$$. Nếu hai GPU chia nhau batch này, GPU thứ nhất lấy trung bình 1 và 3, được 2; GPU thứ hai lấy trung bình 5 và 7, được 6. Trung bình của 2 và 6 lại là 4.

Điều này đúng trong trường hợp tổng quát. Gọi $$\theta$$ là toàn bộ trọng số của mô hình và $$\ell_i(\theta)$$ là loss trên mẫu $$i$$. Loss của mini-batch là trung bình trên $$B$$ mẫu của nó:

$$
L(\theta) = \frac{1}{B} \sum_{i=1}^{B} \ell_i(\theta) .
$$

Chia batch thành $$p$$ mảnh $$S_1, \dots, S_p$$, mỗi mảnh $$B/p$$ mẫu, và để GPU $$k$$ tính loss trung bình trên mảnh của nó. Chia cho $$B/p$$ mẫu cũng là nhân với $$p/B$$:

$$
L_k(\theta) = \frac{p}{B} \sum_{i \in S_k} \ell_i(\theta) .
$$

Loss đầy đủ là trung bình loss của các mảnh, vì hai thừa số $$p$$ triệt tiêu nhau, và cộng qua mọi mảnh chính là cộng qua cả batch:

$$
\frac{1}{p} \sum_{k=1}^{p} L_k(\theta) = \frac{1}{p} \cdot \frac{p}{B} \sum_{k=1}^{p} \sum_{i \in S_k} \ell_i(\theta) = \frac{1}{B} \sum_{i=1}^{B} \ell_i(\theta) = L(\theta) .
$$

Gradient của một tổng bằng tổng các gradient, và hằng số nhân có thể đưa ra ngoài (phép toán tuyến tính), nên điều tương tự cũng đúng với gradient:

$$
\nabla L(\theta) = \frac{1}{p} \sum_{k=1}^{p} \nabla L_k(\theta) .
$$

Vậy $$p$$ GPU, mỗi GPU xử lý một batch nhỏ, rồi lấy trung bình, sẽ thực hiện **đúng một bước SGD (hoặc Adam) trên toàn bộ batch $$B$$**, chỉ sai khác do làm tròn số thực theo thứ tự cộng. Mô hình học giống hệt như trên một GPU với batch $$B$$; chỉ là mỗi bước mất ít thời gian hơn.

Hai chi tiết sẽ phá vỡ đẳng thức này nếu bạn không cẩn thận:

- **Các mảnh có kích thước khác nhau.** Giả sử GPU thứ nhất ở trên chỉ có mẫu với gradient 1, còn GPU thứ hai có 3, 5 và 7. Trung bình của chúng là 1 và 5, và trung bình của hai số này là 3, không phải 4. Trong mô hình hóa ngôn ngữ, chuyện này rất dễ xảy ra: loss thường là trung bình theo *token*, mà các chuỗi dài ngắn khác nhau, và token rỗng lấp cho đầy chuỗi ngắn (padding) thì không được tính. Vì vậy mỗi GPU $$k$$ có thể có số token thật $$n_k$$ khác nhau. Một cách sửa là cộng riêng tổng loss và số token trên mọi GPU rồi mới chia. Cách kia là nhân mỗi $$L_k$$ với $$p \, n_k / \sum_j n_j$$ trước backward pass. (Cần thừa số $$p$$ vì DDP vẫn chia tổng các gradient cho $$p$$.) Trong ví dụ này, các thừa số là $$2 \cdot 1/4 = 0.5$$ và $$2 \cdot 3/4 = 1.5$$, và $$(0.5 \cdot 1 + 1.5 \cdot 5)/2 = 4$$.
- **Thống kê theo batch.** [[Initialization and Normalization|Batch Normalization]] chuẩn hóa mỗi đặc trưng bằng trung bình và phương sai trên batch. Với DDP, mỗi GPU chỉ thấy phần của nó, nên tính chúng từ $$B/p$$ mẫu thay vì $$B$$, và không có gì cảnh báo bạn. `SyncBatchNorm` của PyTorch tính chúng trên mọi GPU. LayerNorm, thứ Transformer dùng, làm việc trên từng token một, nên chia batch không làm nó thay đổi.

## Một bước huấn luyện DDP {#one-ddp-training-step}
1. **Bắt đầu giống hệt nhau.** Khi khởi động, GPU đầu tiên (rank 0) gửi trọng số ban đầu của nó cho mọi GPU khác, để mọi bản sao của mô hình (replica) bắt đầu với cùng một $$\theta$$.
2. **Forward pass và backward pass** trên mảnh batch cục bộ, độc lập trên từng GPU.
3. **All-reduce** các gradient: sau bước này, GPU nào cũng giữ $$\frac{1}{p} \sum_k \nabla L_k$$.
4. **Bước optimizer** trên mọi GPU với cùng một gradient. Các bản sao luôn giống hệt nhau mà không cần gửi lại trọng số lần nào nữa.

Bước 3 là lần giao tiếp duy nhất. Phép toán của nó, **all-reduce**, cộng một buffer trên mọi GPU và để lại kết quả trên từng GPU; đây là chủ đề của bài [[Collective Communication]].

### Chi phí của all-reduce {#the-cost-of-the-all-reduce}
Trong thuật toán ring, các GPU chuyền các mảnh gradient theo một vòng tròn và cộng dồn vào đó. Khi ấy mỗi GPU gửi và nhận khoảng

$$
2 \, \frac{p - 1}{p} \, \times \text{(gradient bytes)}
$$

mỗi bước (bài [[Collective Communication]] chứng minh điều này). Hệ số này là 1.75 với 8 GPU và tiến tới 2 khi $$p$$ tăng, nên lượng dữ liệu truyền trên mỗi GPU hầu như không phụ thuộc vào số GPU. Đó là lý do song song dữ liệu vẫn dùng được với hàng trăm GPU.

Với một mô hình 7B có gradient bf16 (14 GB) trên 8 GPU:

$$
2 \cdot \frac{7}{8} \cdot 14\ \text{GB} = 24.5\ \text{GB per GPU per step}.
$$

Qua NVLink, đường nối trực tiếp giữa các GPU trong một server, một A100 gửi khoảng 300 GB/s, nên việc này tốn ít nhất $$24.5 / 300 \approx 0.08$$ s, tức 80 ms. Hãy so với phần tính toán. Giả sử mỗi GPU xử lý 4 chuỗi 4096 token, tổng cộng 16,384 token. Với 6 FLOP cho mỗi tham số trên mỗi token ([[FLOPs and Memory of a Transformer]]), một bước tốn $$6 \cdot 7 \times 10^9 \cdot 16{,}384 \approx 6.9 \times 10^{14}$$ FLOP mỗi GPU. Ở 40% mức đỉnh 312 TFLOP/s của A100, việc đó mất khoảng 5.5 s. Vậy giao tiếp chỉ thêm khoảng 1.5% vào bước, kể cả khi các GPU không làm gì khác trong lúc gửi. Giữa các server, đường truyền chậm hơn khoảng mười lần. Khi đó, gửi trong lúc các GPU vẫn đang tính sẽ có ích.

### Chồng lấp giao tiếp với backward pass {#overlapping-communication-with-the-backward-pass}
Backward pass tạo ra gradient theo từng lớp, từ lớp cuối về lớp đầu. Gradient của lớp cuối đã xong từ lâu trước khi gradient của lớp đầu xuất hiện. DDP tận dụng điều này: nó gom các tham số thành các **bucket** (mặc định 25 MB trong PyTorch) theo thứ tự ngược, và khởi chạy all-reduce cho một bucket ngay khi mọi gradient trong đó sẵn sàng, trong khi backward pass vẫn tiếp tục tính các lớp phía trước. Kích thước bucket cân bằng hai loại chi phí. Mỗi lần all-reduce đều mất một khoảng thời gian khởi động cố định (độ trễ), dù gửi ít đến đâu. Nếu mỗi tensor trọng số có một all-reduce riêng, khoản này phải trả hàng trăm lần. Nếu chỉ có một all-reduce cho tất cả, việc gửi chỉ bắt đầu được sau khi backward pass kết thúc.

<figure class="nb-fig">
<img src="/assets/img/notebook/data-parallelism-overlap-bucketing.png" alt="Hai dòng thời gian của một bước huấn luyện cho một mô hình ba lớp. Trên: phần tính toán của GPU chạy forward 0, 1, 2 và backward 2, 1, 0, còn một hàng giao tiếp bên dưới có nhiều khối all-reduce nhỏ, mỗi khối cho một tensor gradient, bắt đầu trong backward pass và tiếp tục sau đó. Dưới: cùng phần tính toán đó, nhưng chỉ có ba khối all-reduce lớn hơn, mỗi khối cho một bucket theo lớp, mỗi khối bắt đầu ngay khi backward pass của lớp đó kết thúc và khối cuối cùng kết thúc ngay sau backward pass." width="640" loading="lazy">
<figcaption>Hình 1. Chồng lấp all-reduce (tím) với backward pass (cam) cho một mô hình ba lớp. Trên: mỗi tensor gradient có một all-reduce, bắt đầu ngay khi tensor đó sẵn sàng, nên phần lớn giao tiếp đã được giấu sau backward pass, nhưng nó bị chia thành nhiều all-reduce nhỏ, mỗi cái đều phải trả độ trễ cố định. Dưới: bucket gom gradient thành một all-reduce cho mỗi lớp, ít thông điệp hơn và lớn hơn, nên giao tiếp xong sớm hơn và bước optimizer có thể bắt đầu sớm hơn.
<span class="nb-credit">Nguồn: Tazi et al. (2025), <a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook">The Ultra-Scale Playbook: Training LLMs on GPU Clusters</a>, "Data Parallelism". Apache-2.0.</span></figcaption>
</figure>

Nếu tính gradient của một bucket lâu hơn gửi chúng đi, mọi giao tiếp trừ bucket cuối cùng đều diễn ra trong backward pass và không tốn thêm thời gian. **Gradient accumulation** (cộng dồn gradient) cũng làm giao tiếp chiếm phần nhỏ hơn trong bước. Mỗi GPU chạy vài batch nối tiếp nhau (micro-batch) và cộng dồn gradient của chúng. Sau đó mới có một lần all-reduce. `no_sync()` của PyTorch tắt all-reduce ở các micro-batch trước đó. Với 4 micro-batch, mỗi bước có lượng tính toán gấp 4 mà giao tiếp vẫn như cũ.

<figure class="nb-fig">
<div class="nb-widget" data-widget="dp-step" data-config='{"params_b":7,"gpus":8,"micro":4,"accum":1,"gpu":"a100","net":"25"}'></div>
<figcaption>Thử xem: một bước DDP của mô hình 7B ở trên, trên 8 GPU A100, mỗi GPU 4 chuỗi 4,096 token: khoảng 5.5 s tính toán so với 82 ms all-reduce. Vượt quá 8 GPU thì all-reduce phải đi qua nhiều server (trong mỗi server qua NVLink, rồi một phần tám dữ liệu qua mạng), nên chi phí của nó tăng trong khi phần tính toán mỗi GPU giữ nguyên; giảm xuống 1 chuỗi mỗi GPU thì phần giao tiếp còn chiếm nhiều hơn. Nút chồng lấp và gradient accumulation lại giấu nó đi, và dòng kết quả cho thấy batch toàn cục lớn lên theo mỗi GPU thêm vào. Giả định: tính toán = 6 × số tham số × số token ở 40% đỉnh bf16, gradient bf16, 8 GPU mỗi server, thời gian all-reduce chỉ tính theo băng thông đỉnh của đường truyền, không kiểm tra bộ nhớ.</figcaption>
</figure>

## Bộ nhớ đi đâu {#where-the-memory-goes}
Song song dữ liệu chia *tính toán*, nhưng không chia *bộ nhớ*: GPU nào cũng giữ toàn bộ mô hình. Với [[Momentum and Adam|Adam]] và [[Mixed-Precision Training|mixed precision]], đó là 16 byte cho mỗi tham số trong $$N$$ tham số ([[FLOPs and Memory of a Transformer#Bytes per parameter|số byte mỗi tham số]]). Trọng số bf16 2 byte dùng để tính, còn optimizer cập nhật một bản fp32 4 byte chính xác hơn. Adam giữ thêm hai số fp32 cho mỗi tham số, là trung bình trượt $$m$$ và $$v$$ của gradient và bình phương gradient:

$$
\underbrace{2N}_{\text{bf16 weights}} + \underbrace{2N}_{\text{bf16 gradients}} + \underbrace{4N + 4N + 4N}_{\text{fp32 master copy, Adam } m, v} = 16N \text{ bytes}.
$$

Với $$N = 7 \times 10^9$$, đó là 112 GB, nhiều hơn một GPU 80 GB, khi còn chưa tính đến một activation nào. Thêm GPU cũng không giúp được: mỗi bản sao trong 8 hay 1,000 bản sao vẫn cần 112 GB. Cách này còn lãng phí. Cả $$p$$ GPU đều giữ những bản sao giống hệt nhau của $$m$$, $$v$$ và bản trọng số chính, và tất cả cùng tính một cập nhật như nhau. Một bản là đủ, vì bước optimizer xử lý riêng từng tham số.

## ZeRO {#zero}
Ý tưởng của ZeRO (Zero Redundancy Optimizer) là giữ nguyên phần tính toán song song dữ liệu, nhưng mỗi phần của trạng thái huấn luyện chỉ được lưu trên một GPU, và được lấy về khi cần. Trong 16 byte cho mỗi tham số, 12 byte là trạng thái optimizer (bản chính fp32, $$m$$ và $$v$$), 2 byte là gradient và 2 byte là trọng số. ZeRO có ba stage, và mỗi stage chia thêm một trong ba phần này cho $$p$$, bắt đầu từ phần lớn nhất.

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

- **Stage 1** chia nhỏ trạng thái optimizer: mỗi GPU chỉ giữ $$m$$, $$v$$ và trọng số chính cho phần tham số riêng của nó. Nó chỉ cần gradient trung bình của phần này, nên all-reduce trở thành một reduce-scatter. Cập nhật xong phần của mình, nó gửi trọng số mới cho mọi GPU khác bằng một all-gather. Một all-reduce gồm đúng hai phép này, nên số byte phải gửi vẫn như cũ. Bộ nhớ mỗi GPU: $$4N + 12N/p$$, tức trọng số và gradient đầy đủ cộng một phần trạng thái optimizer.
- **Stage 2** chia nhỏ thêm cả gradient, vẫn không tốn thêm giao tiếp: $$2N + 14N/p$$.
- **Stage 3** chia nhỏ thêm cả trọng số, gom trọng số của mỗi lớp ngay trước khi lớp đó chạy: $$16N/p$$, với lượng giao tiếp khoảng 1.5 lần DDP. **FSDP** (Fully Sharded Data Parallel) của PyTorch cài đặt stage này.

Với mô hình 7B trên 8 GPU, $$N$$ tham số mà mỗi tham số 1 byte thì là 7 GB. Vậy mỗi GPU cần $$28 + 84/8 = 38.5$$ GB ở stage 1, $$14 + 98/8 = 26.25$$ GB ở stage 2 và $$112/8 = 14$$ GB ở stage 3, thay vì 112 GB. Bài tiếp theo, [[ZeRO and FSDP]], giải thích chi tiết từng stage.

## Giới hạn của song song dữ liệu {#the-limits-of-data-parallelism}
**Activation không được chia nhỏ.** Mỗi GPU chạy toàn bộ mô hình trên micro-batch của riêng nó, nên nó lưu activation (các kết quả trung gian mà backward pass cần) của micro-batch đó cho mọi lớp, khoảng 18 GB cho một chuỗi 4096 token của mô hình 7B ([[FLOPs and Memory of a Transformer#Activation memory|bộ nhớ activation]]). ZeRO không giảm được phần này. Công cụ ở đây là micro-batch nhỏ hơn kết hợp gradient accumulation, và **activation checkpointing**: chỉ lưu đầu vào của mỗi lớp và tính lại phần còn lại trong backward pass, với giá khoảng thêm một forward pass. Vì backward pass tốn gấp đôi forward, mỗi bước tăng từ 3 lên 4 lần forward, tức thêm một phần ba tính toán.

**Batch toàn cục tăng theo $$p$$.** Batch cho mỗi bước optimizer là

$$
B = p \times (\text{micro-batch per GPU}) \times (\text{accumulation steps}) .
$$

Với 1,024 GPU và chỉ một chuỗi 4096 token mỗi GPU, $$B$$ đã là $$1{,}024 \times 4{,}096 \approx 4$$ triệu token. Batch lớn hơn cho gradient ít nhiễu hơn, nhưng vượt quá một kích thước nào đó (*critical batch size*, phụ thuộc vào tác vụ và tăng dần trong quá trình huấn luyện), chúng không còn giảm được số bước cần thiết nữa, nên thêm GPU cũng không nhanh thêm. Learning rate và giai đoạn warmup của nó (những bước đầu, khi nó được tăng dần) thường phải tinh chỉnh lại khi $$B$$ thay đổi ([[Stochastic Gradient Descent]]).

**Giao tiếp giữa các node.** Node là một server trong cụm máy. Bên trong một node, all-reduce ở trên mất 80 ms qua NVLink. Giữa các node, dữ liệu phải đi qua mạng, chậm hơn khoảng mười lần tính trên mỗi GPU. Vì vậy các lần huấn luyện lớn thường dùng chia nhỏ *lai* (hybrid sharding). Bên trong mỗi node, các GPU chia nhau một bản sao của mô hình bằng ZeRO-3, cách liên tục phải gom trọng số. Mỗi node có bản sao riêng, nên giữa các node chỉ trao đổi gradient.

Hình 3 cho thấy hai trong các giới hạn này qua một phép đo: bộ nhớ mỗi GPU không giảm khi thêm bản sao, và khi có thêm node, mỗi GPU xử lý được ít token mỗi giây hơn, vì nó phải chờ all-reduce.

<figure class="nb-fig">
<img src="/assets/img/notebook/data-parallelism-scaling-limits.svg" alt="Hai ô hình theo bậc song song dữ liệu 8, 16, 32, 64, 128 và 256. Trái: các cột thông lượng tính bằng token mỗi giây mỗi GPU giảm từ khoảng 40,000 xuống khoảng 15,700, với các mức giảm 6.3, 6.0, 12.0, 15.0 và 40.6 phần trăm được ghi chú. Phải: bộ nhớ sử dụng mỗi GPU đứng yên ở khoảng 36.7 GB." width="680" loading="lazy">
<figcaption>Hình 3. Khả năng mở rộng song song dữ liệu đo được của một cấu hình huấn luyện, từ 8 đến 256 GPU. Trái: thông lượng mỗi GPU giảm chậm cho đến 32 GPU rồi giảm nhanh hơn, mất 40% từ 128 lên 256, khi all-reduce gradient qua mạng lâu hơn backward pass mà nó chạy song song. Phải: bộ nhớ mỗi GPU hoàn toàn không đổi, vì mỗi bản sao giữ toàn bộ mô hình và activation của riêng nó.
<span class="nb-credit">Nguồn: Tazi et al. (2025), <a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook">The Ultra-Scale Playbook: Training LLMs on GPU Clusters</a>, "Data Parallelism". Apache-2.0.</span></figcaption>
</figure>

**Một lớp vẫn phải vừa một GPU.** ZeRO-3 gom trọng số của cả một lớp lên mọi GPU, và GPU nào cũng tính mọi lớp cho các mẫu của riêng mình. Khi một phép nhân ma trận trở nên quá lớn hoặc quá chậm cho một GPU, bản thân mô hình phải được chia ra. Có hai cách: cắt mỗi ma trận thành nhiều mảnh (tensor parallelism) hoặc giao cho mỗi GPU một số lớp (pipeline parallelism), xem [[Tensor and Pipeline Parallelism]]. Trong thực tế, cả hai được kết hợp với song song dữ liệu. Một nhóm GPU gần nhau giữ một mô hình đã chia, và song song dữ liệu chạy nhiều nhóm như vậy, vì nó chỉ giao tiếp một lần mỗi bước.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình 7B dùng Adam mixed precision bị hết bộ nhớ trên một GPU 80 GB. Dùng DDP trên 8 GPU như vậy có giúp nó vừa không?</summary>

Không. DDP chia phần tính toán chứ không chia bộ nhớ: mỗi bản sao vẫn giữ trọn 112 GB gồm trọng số, gradient, bản chính và trạng thái Adam ($$16N$$ byte), cộng thêm activation của riêng nó. Chia nhỏ phần trạng thái đó bằng ZeRO hoặc FSDP mới giúp mô hình vừa ([Bộ nhớ đi đâu](#where-the-memory-goes)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Tám GPU, mỗi GPU tính gradient trên 4 chuỗi của riêng nó rồi lấy trung bình. Vì sao đó đúng là một bước optimizer trên batch 32 chuỗi, chứ không phải một phép xấp xỉ?</summary>

Khi các phần batch có cùng kích thước, loss của cả batch bằng trung bình các loss trung bình của từng phần, và gradient là tuyến tính, nên trung bình các gradient của từng phần bằng gradient của cả batch. Chỉ thứ tự cộng các số float là khác ([Vì sao gradient trung bình đúng bằng gradient của batch lớn](#why-the-averaged-gradient-is-exactly-the-big-batch-gradient)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">GPU A có 1000 token thật với loss trung bình 2.0, GPU B có 3000 token với loss trung bình 1.0. DDP lấy trung bình hai giá trị trung bình đó. Nó báo con số nào, và trung bình thật theo token là bao nhiêu?</summary>

Trung bình của hai giá trị trung bình là $$(2.0 + 1.0)/2 = 1.5$$, nhưng trung bình theo token là $$(1000 \cdot 2.0 + 3000 \cdot 1.0)/4000 = 1.25$$; hai GPU được tính ngang nhau, nhưng A chỉ có số token bằng một phần ba của B, nên mỗi token của A được tính nặng gấp ba lần một token của B, cả trong loss lẫn trong gradient. Hãy cộng riêng tổng loss và số token trên các GPU, hoặc nhân giá trị trung bình của mỗi GPU với $$p \, n_k / \sum_j n_j$$ trước khi DDP lấy trung bình. Ở đây hệ số đó là 0.5 cho A và 1.5 cho B, và $$(0.5 \cdot 2.0 + 1.5 \cdot 1.0)/2 = 1.25$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Dùng các công thức bộ nhớ trên mỗi GPU của ZeRO, trạng thái huấn luyện của mô hình 13B cần bao nhiêu bộ nhớ trên mỗi GPU trong 8 GPU, với DDP và với ZeRO stage 1, 2 và 3?</summary>

Với $$N = 1.3 \times 10^{10}$$: DDP cần $$16N = 208$$ GB; stage 1 cần $$4N + 12N/8 = 52 + 19.5 = 71.5$$ GB; stage 2 cần $$2N + 14N/8 = 26 + 22.75 = 48.75$$ GB; stage 3 cần $$16N/8 = 26$$ GB. Trên một GPU 80 GB, stage 1 chỉ chừa lại 8.5 GB cho activation, stage 2 khoảng 31 GB và stage 3 là 54 GB.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một lượt chạy dùng 256 GPU, mỗi GPU có micro-batch 2 chuỗi 4096 token, và 4 bước gradient accumulation. Batch toàn cục là bao nhiêu, và vì sao thêm GPU có thể không làm huấn luyện nhanh hơn?</summary>

$$B = 256 \times 2 \times 4 \times 4096 \approx 8.4$$M token mỗi bước. Thêm GPU thì $$B$$ còn tăng nữa, mà vượt quá critical batch size (kích thước mà từ đó gradient đã đủ chính xác) thì batch lớn hơn không còn giảm được số bước cần thiết, nên GPU thêm vào gần như không mua được tốc độ; learning rate và warmup cũng phải chỉnh lại khi $$B$$ thay đổi ([Giới hạn của song song dữ liệu](#the-limits-of-data-parallelism)).

</details>

## Tìm hiểu thêm {#learn-more}
- [ZeRO paper (Rajbhandari et al.)](https://arxiv.org/abs/1910.02054): bảng phân tích bộ nhớ và ba stage chia nhỏ, kèm chi phí giao tiếp của chúng.
- [Hugging Face, The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): các phần về song song dữ liệu và ZeRO, với sơ đồ và thông lượng đo được.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): các chương về phép tập thể (all-reduce, all-gather, reduce-scatter) và về song song hóa việc huấn luyện.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): các bài giảng về song song, nơi bạn tự cài đặt DDP và chia nhỏ trạng thái optimizer.
