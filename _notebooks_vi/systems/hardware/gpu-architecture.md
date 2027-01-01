---
title: How a GPU Works
subtitle: "GPU hoạt động như thế nào?"
updated: 2027-01-01
order: 1
tags: [hardware, gpu]
aliases: [GPU, CUDA, Tensor Cores]
---
> **Vì sao quan trọng?** Deep learning chỉ thực sự khả thi khi người ta chuyển các [[Matrix Multiplication|phép nhân ma trận]] từ CPU sang GPU, loại chip chạy cùng lúc hàng chục nghìn thread đơn giản. Hiểu bên trong GPU có gì (rất nhiều bộ xử lý nhỏ gọi là SM, dùng chung một bộ nhớ lớn nhưng tương đối chậm gọi là HBM) sẽ giúp bạn hiểu vì sao phép nhân ma trận chạy nhanh, vì sao các phép toán theo phần tử "miễn phí" về FLOP nhưng không miễn phí về thời gian, và vì sao các mẹo như gộp kernel (kernel fusion) hay [[FlashAttention]] lại quan trọng.

**Cần biết trước:** [[Matrices]] · [[Neural Networks]] · [[Floating-Point Numbers]]<br>**Đọc tiếp:** [[Memory Hierarchy and Bandwidth]] · [[Arithmetic Intensity and the Roofline Model]] · [[FLOPs and Memory of a Transformer]] · [[FlashAttention]] · [[Comparing GPUs]] · [[Monitoring GPUs]] · [[CUDA, Drivers and Python Environments]]
{: .nb-path}

## Một sân vận động đầy máy tính bỏ túi {#a-stadium-full-of-calculators}
CPU giống một nhóm nhỏ những người thợ rất giỏi: mỗi core chạy một luồng lệnh nhanh hết mức có thể, có cache lớn và bộ dự đoán rẽ nhánh để gần như không bao giờ phải chờ. GPU giống một sân vận động đầy người cầm máy tính bỏ túi: từng người thì chậm và chỉ làm được việc đơn giản, nhưng tất cả cùng làm *một* phép tính trên *những* con số khác nhau, vào cùng một lúc.

Điều đó rất hợp với mạng nơ-ron. Một lớp như $$y = Wx$$ là hàng triệu phép nhân-cộng độc lập, còn một hàm kích hoạt như [[Activation Functions|ReLU]] là cùng một hàm nhỏ áp lên từng phần tử. Việc của GPU là giữ cho tất cả những chiếc máy tính đó luôn bận. Phép tính thì dễ; phần khó là **đưa các con số tới chúng đủ nhanh**.

## Bên trong chip {#inside-the-chip}
Một chip GPU là một lưới các bộ xử lý nhỏ, gọi là **streaming multiprocessor (SM)**. Mỗi SM có riêng

- các **core FP32**, những đơn vị thông thường để tính toán với số 32-bit;
- các **Tensor Core**, nhân những ma trận nhỏ chỉ bằng một lệnh ([giải thích bên dưới](#tensor-cores));
- **register** và **shared memory**, những chỗ chứa nhỏ và rất nhanh cho các số đang được dùng.

Mọi SM dùng chung một **cache L2** trên chip và một **bộ nhớ băng thông cao (high-bandwidth memory, HBM)** nằm ngoài chip, lớn hơn và chậm hơn nhiều. Mô hình và dữ liệu của nó nằm trong HBM.

Số liệu xấp xỉ cho NVIDIA A100 80GB (SXM), trong đó 1 TFLOP/s là $$10^{12}$$ phép tính dấu phẩy động mỗi giây:

- 108 SM; mỗi SM có 64 core FP32, 4 Tensor Core (xem bên dưới), một tệp register 256 KB và tới 192 KB cho cache L1 cùng shared memory gộp chung.
- Cache L2 40 MB mà mọi SM dùng chung; 80 GB HBM2e với tốc độ khoảng 2.0 TB/s.
- Hiệu năng đỉnh khoảng 19.5 TFLOP/s ở FP32 trên các core thông thường, nhưng khoảng 312 TFLOP/s ở [[Floating-Point Numbers|bf16]] trên Tensor Core (nhân ma trận dày).

<figure class="nb-fig">
<svg viewBox="0 0 640 300" width="640" role="img" aria-label="Sơ đồ khối của một GPU: các SM bao quanh cache L2, các chồng HBM trên cùng gói chip, và bên trong một SM">
<rect class="ax" x="10" y="20" width="390" height="250" rx="6"/>
<text class="ts" x="16" y="14">gói chip GPU (A100, giản lược)</text>
<rect class="f3" fill-opacity="0.3" x="20" y="45" width="40" height="55"/>
<text class="ts tc" x="40" y="76">HBM</text>
<rect class="f3" fill-opacity="0.3" x="20" y="115" width="40" height="55"/>
<text class="ts tc" x="40" y="146">HBM</text>
<rect class="f3" fill-opacity="0.3" x="20" y="185" width="40" height="55"/>
<text class="ts tc" x="40" y="216">HBM</text>
<rect class="f3" fill-opacity="0.3" x="350" y="45" width="40" height="55"/>
<text class="ts tc" x="370" y="76">HBM</text>
<rect class="f3" fill-opacity="0.3" x="350" y="115" width="40" height="55"/>
<text class="ts tc" x="370" y="146">HBM</text>
<rect class="f3" fill-opacity="0.3" x="350" y="185" width="40" height="55"/>
<text class="ts tc" x="370" y="216">HBM</text>
<rect class="ax thick" x="70" y="30" width="270" height="230"/>
<rect class="f1" fill-opacity="0.3" x="82" y="42" width="36" height="26"/>
<text class="ts tc" x="100.0" y="59">SM</text>
<rect class="f1" fill-opacity="0.3" x="126" y="42" width="36" height="26"/>
<text class="ts tc" x="144.0" y="59">SM</text>
<rect class="f1" fill-opacity="0.3" x="170" y="42" width="36" height="26"/>
<text class="ts tc" x="188.0" y="59">SM</text>
<rect class="f1" fill-opacity="0.3" x="214" y="42" width="36" height="26"/>
<text class="ts tc" x="232.0" y="59">SM</text>
<rect class="f1" fill-opacity="0.3" x="258" y="42" width="36" height="26"/>
<text class="ts tc" x="276.0" y="59">SM</text>
<rect class="f1" fill-opacity="0.3" x="302" y="42" width="36" height="26"/>
<text class="ts tc" x="320.0" y="59">SM</text>
<rect class="f1" fill-opacity="0.3" x="82" y="74" width="36" height="26"/>
<text class="ts tc" x="100.0" y="91">SM</text>
<rect class="f1" fill-opacity="0.3" x="126" y="74" width="36" height="26"/>
<text class="ts tc" x="144.0" y="91">SM</text>
<rect class="f1" fill-opacity="0.3" x="170" y="74" width="36" height="26"/>
<text class="ts tc" x="188.0" y="91">SM</text>
<rect class="f1" fill-opacity="0.3" x="214" y="74" width="36" height="26"/>
<text class="ts tc" x="232.0" y="91">SM</text>
<rect class="f1" fill-opacity="0.3" x="258" y="74" width="36" height="26"/>
<text class="ts tc" x="276.0" y="91">SM</text>
<rect class="f1" fill-opacity="0.3" x="302" y="74" width="36" height="26"/>
<text class="ts tc" x="320.0" y="91">SM</text>
<rect class="f1" fill-opacity="0.3" x="82" y="186" width="36" height="26"/>
<text class="ts tc" x="100.0" y="203">SM</text>
<rect class="f1" fill-opacity="0.3" x="126" y="186" width="36" height="26"/>
<text class="ts tc" x="144.0" y="203">SM</text>
<rect class="f1" fill-opacity="0.3" x="170" y="186" width="36" height="26"/>
<text class="ts tc" x="188.0" y="203">SM</text>
<rect class="f1" fill-opacity="0.3" x="214" y="186" width="36" height="26"/>
<text class="ts tc" x="232.0" y="203">SM</text>
<rect class="f1" fill-opacity="0.3" x="258" y="186" width="36" height="26"/>
<text class="ts tc" x="276.0" y="203">SM</text>
<rect class="f1" fill-opacity="0.3" x="302" y="186" width="36" height="26"/>
<text class="ts tc" x="320.0" y="203">SM</text>
<rect class="f1" fill-opacity="0.3" x="82" y="218" width="36" height="26"/>
<text class="ts tc" x="100.0" y="235">SM</text>
<rect class="f1" fill-opacity="0.3" x="126" y="218" width="36" height="26"/>
<text class="ts tc" x="144.0" y="235">SM</text>
<rect class="f1" fill-opacity="0.3" x="170" y="218" width="36" height="26"/>
<text class="ts tc" x="188.0" y="235">SM</text>
<rect class="f1" fill-opacity="0.3" x="214" y="218" width="36" height="26"/>
<text class="ts tc" x="232.0" y="235">SM</text>
<rect class="f1" fill-opacity="0.3" x="258" y="218" width="36" height="26"/>
<text class="ts tc" x="276.0" y="235">SM</text>
<rect class="f1" fill-opacity="0.3" x="302" y="218" width="36" height="26"/>
<text class="ts tc" x="320.0" y="235">SM</text>
<rect class="f2" fill-opacity="0.3" x="82" y="112" width="246" height="66"/>
<text class="t tc" x="205" y="142">L2 cache</text>
<text class="ts tc" x="205" y="160">40 MB, mọi SM dùng chung</text>
<path class="cm dash" d="M338,42 L440,20 M338,68 L440,270"/>
<rect class="ax thick" x="440" y="20" width="190" height="250"/>
<text class="tb" x="450" y="40">một SM</text>
<rect class="fm" x="450" y="54" width="170" height="32"/>
<text class="t tc" x="535.0" y="75">4 bộ lập lịch warp</text>
<rect class="f1" fill-opacity="0.3" x="450" y="96" width="170" height="32"/>
<text class="t tc" x="535.0" y="117">64 core FP32</text>
<rect class="f2" fill-opacity="0.3" x="450" y="138" width="170" height="32"/>
<text class="t tc" x="535.0" y="159">4 Tensor Core</text>
<rect class="fm" x="450" y="180" width="170" height="32"/>
<text class="t tc" x="535.0" y="201">register 256 KB</text>
<rect class="f3" fill-opacity="0.3" x="450" y="222" width="170" height="32"/>
<text class="t tc" x="535.0" y="243">L1 / shared 192 KB</text>
<text class="ts" x="16" y="290">HBM ↔ L2 ↔ SM: tổng ~2 TB/s từ 80 GB HBM2e</text>
</svg>
<figcaption>Hình 1. Một GPU gồm nhiều SM (màu xanh dương; hình vẽ 24 trong số 108 SM của A100) dùng chung một cache L2 (màu cam) và HBM nằm ngoài chip (màu xanh lá; thiết kế chip đầy đủ có sáu chồng HBM, A100 dùng năm chồng trong số đó). Mỗi SM có core riêng, Tensor Core riêng, register riêng và shared memory nhanh riêng; mọi dữ liệu mà SM tính toán đều phải đi vào từ HBM trước.</figcaption>
</figure>

## Kernel, warp và block {#kernels-warps-and-blocks}
Bạn viết một **kernel**: một hàm mà mỗi thread chạy trên phần dữ liệu riêng của nó. Các thread được tổ chức theo thứ bậc:

- một **warp** = 32 thread cùng thực thi một lệnh, bước đều nhau (SIMT: single instruction, multiple threads, tức một lệnh cho nhiều thread);
- một **block** = tối đa 1024 thread chạy trên một SM và có thể dùng chung shared memory của SM đó;
- một **grid** = toàn bộ các block của một lần chạy kernel, trải ra trên mọi SM.

Vì cả warp dùng chung một luồng lệnh, việc rẽ nhánh sẽ tốn thêm: nếu các thread trong cùng một warp đi vào các nhánh `if` khác nhau, warp phải chạy lần lượt cả hai nhánh (gọi là warp divergence).

Mỗi thread tìm phần tử của mình dựa vào chỉ số block và chỉ số thread. Đây là một kernel cộng vector viết bằng CUDA C++:

```cuda
__global__ void add(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;   // global index of this thread
  if (i < n) c[i] = a[i] + b[i];
}
add<<<(n + 255) / 256, 256>>>(a, b, c, n);         // grid of blocks, 256 threads each
```

Các lời gọi GPU là bất đồng bộ (asynchronous): Python trả về ngay, trước khi kernel chạy xong. Vì vậy khi đo thời gian, hãy dùng `torch.cuda.synchronize()` (hoặc CUDA event), nếu không bạn chỉ đo được thời gian khởi chạy kernel.

<figure class="nb-fig">
<svg viewBox="0 0 610 158" width="610" role="img" aria-label="Thứ bậc thread trong CUDA: grid gồm các block, block gồm các warp, warp gồm 32 thread">
<text class="tb" x="20" y="20">grid (một lần chạy kernel)</text>
<rect class="f1" fill-opacity="0.3" x="20" y="32" width="34" height="28"/>
<rect class="f1" fill-opacity="0.3" x="60" y="32" width="34" height="28"/>
<rect class="f1" fill-opacity="0.3" x="100" y="32" width="34" height="28"/>
<rect class="f1" fill-opacity="0.3" x="140" y="32" width="34" height="28"/>
<rect class="f1" fill-opacity="0.3" x="20" y="66" width="34" height="28"/>
<rect class="f1" fill-opacity="0.3" x="60" y="66" width="34" height="28"/>
<rect class="f1" fill-opacity="0.3" x="100" y="66" width="34" height="28"/>
<rect class="f1" fill-opacity="0.3" x="140" y="66" width="34" height="28"/>
<rect class="f1" fill-opacity="0.3" x="20" y="100" width="34" height="28"/>
<rect class="f1" fill-opacity="0.3" x="60" y="100" width="34" height="28"/>
<rect class="f1" fill-opacity="0.3" x="100" y="100" width="34" height="28"/>
<rect class="f1" fill-opacity="0.3" x="140" y="100" width="34" height="28"/>
<text class="ts" x="20" y="148">4096 block, chia cho 108 SM</text>
<line class="c1" x1="184" y1="80" x2="216" y2="80"/>
<polygon class="f1" points="224,80 215,75 215,85"/>
<text class="tb" x="232" y="20">một block = 256 thread</text>
<rect class="f2" fill-opacity="0.3" x="232" y="32.0" width="150" height="10"/>
<rect class="f2" fill-opacity="0.3" x="232" y="44.5" width="150" height="10"/>
<rect class="f2" fill-opacity="0.3" x="232" y="57.0" width="150" height="10"/>
<rect class="f2" fill-opacity="0.3" x="232" y="69.5" width="150" height="10"/>
<rect class="f2" fill-opacity="0.3" x="232" y="82.0" width="150" height="10"/>
<rect class="f2" fill-opacity="0.3" x="232" y="94.5" width="150" height="10"/>
<rect class="f2" fill-opacity="0.3" x="232" y="107.0" width="150" height="10"/>
<rect class="f2" fill-opacity="0.3" x="232" y="119.5" width="150" height="10"/>
<text class="ts" x="232" y="148">= 8 warp, chạy trên một SM</text>
<line class="c1" x1="392" y1="80" x2="424" y2="80"/>
<polygon class="f1" points="432,80 423,75 423,85"/>
<text class="tb" x="440" y="20">một warp = 32 thread</text>
<line class="c3" x1="442" y1="40" x2="442" y2="120"/>
<line class="c3" x1="447" y1="40" x2="447" y2="120"/>
<line class="c3" x1="452" y1="40" x2="452" y2="120"/>
<line class="c3" x1="457" y1="40" x2="457" y2="120"/>
<line class="c3" x1="462" y1="40" x2="462" y2="120"/>
<line class="c3" x1="467" y1="40" x2="467" y2="120"/>
<line class="c3" x1="472" y1="40" x2="472" y2="120"/>
<line class="c3" x1="477" y1="40" x2="477" y2="120"/>
<line class="c3" x1="482" y1="40" x2="482" y2="120"/>
<line class="c3" x1="487" y1="40" x2="487" y2="120"/>
<line class="c3" x1="492" y1="40" x2="492" y2="120"/>
<line class="c3" x1="497" y1="40" x2="497" y2="120"/>
<line class="c3" x1="502" y1="40" x2="502" y2="120"/>
<line class="c3" x1="507" y1="40" x2="507" y2="120"/>
<line class="c3" x1="512" y1="40" x2="512" y2="120"/>
<line class="c3" x1="517" y1="40" x2="517" y2="120"/>
<line class="c3" x1="522" y1="40" x2="522" y2="120"/>
<line class="c3" x1="527" y1="40" x2="527" y2="120"/>
<line class="c3" x1="532" y1="40" x2="532" y2="120"/>
<line class="c3" x1="537" y1="40" x2="537" y2="120"/>
<line class="c3" x1="542" y1="40" x2="542" y2="120"/>
<line class="c3" x1="547" y1="40" x2="547" y2="120"/>
<line class="c3" x1="552" y1="40" x2="552" y2="120"/>
<line class="c3" x1="557" y1="40" x2="557" y2="120"/>
<line class="c3" x1="562" y1="40" x2="562" y2="120"/>
<line class="c3" x1="567" y1="40" x2="567" y2="120"/>
<line class="c3" x1="572" y1="40" x2="572" y2="120"/>
<line class="c3" x1="577" y1="40" x2="577" y2="120"/>
<line class="c3" x1="582" y1="40" x2="582" y2="120"/>
<line class="c3" x1="587" y1="40" x2="587" y2="120"/>
<line class="c3" x1="592" y1="40" x2="592" y2="120"/>
<line class="c3" x1="597" y1="40" x2="597" y2="120"/>
<text class="ts" x="440" y="136">cùng một lệnh,</text>
<text class="ts" x="440" y="148">32 phần tử khác nhau</text>
</svg>
<figcaption>Hình 2. Thứ bậc thread trong CUDA cho phép cộng hai vector 2²⁰ phần tử: 4096 block, mỗi block 256 thread; mỗi block gồm 8 warp; mỗi warp chạy một lệnh trên 32 phần tử cùng lúc.</figcaption>
</figure>

### Che độ trễ {#hiding-latency}
Một lần đọc từ HBM mất hàng trăm chu kỳ xung nhịp. Thay vì ngồi chờ, mỗi SM giữ sẵn nhiều warp (trên A100 là tới 2048 thread mỗi SM) và chuyển sang warp nào đã có dữ liệu. Cách này chỉ hiệu quả khi có thật nhiều việc song song, và đó là một lý do GPU thích batch lớn.

## Phân cấp bộ nhớ {#the-memory-hierarchy}
Trên đường tới một đơn vị tính toán, một con số đi qua nhiều tầng bộ nhớ. Tầng càng gần các core thì càng nhỏ và càng nhanh. Trên A100 80GB:

| tầng | nằm ở đâu | dung lượng | dùng chung bởi |
|---|---|---|---|
| register | bên trong mỗi SM | 256 KB mỗi SM (tổng khoảng 27 MB) | một thread |
| shared memory / L1 | bên trong mỗi SM | tới 192 KB mỗi SM | các thread của một block |
| L2 cache | trên chip | 40 MB | mọi SM |
| HBM | ngoài chip, cùng gói | 80 GB, khoảng 2.0 TB/s | mọi SM |

Register và shared memory là SRAM nằm trên chip: mỗi lần truy cập chỉ mất vài đến vài chục chu kỳ, và tổng băng thông lớn hơn HBM rất nhiều. HBM thì lớn nhưng mỗi lần truy cập mất hàng trăm chu kỳ, và băng thông của nó là đường ống hẹp nhất trong cả hệ thống.

Hãy đặt hai con số chính cạnh nhau. Tensor Core làm được khoảng $$312 \times 10^{12}$$ FLOP/s, còn HBM cung cấp khoảng $$2.0 \times 10^{12}$$ byte/s. Trong thời gian HBM đưa tới một byte, chip có thể làm khoảng 156 FLOP. Kernel nào làm ít việc hơn mức đó trên mỗi byte đọc từ HBM sẽ để các core phải chờ: nó bị **giới hạn bởi bộ nhớ (memory-bound)**.

Vì vậy, cốt lõi của mọi thứ là **dùng lại dữ liệu**: nạp một con số từ HBM một lần, rồi dùng nó nhiều lần từ register hoặc shared memory. Phép toán theo phần tử không làm được điều này, vì mỗi đầu vào chỉ dùng một lần; dù bạn làm gì, nó vẫn memory-bound. Phép nhân ma trận thì làm được, vì mỗi phần tử của $$A$$ được cả một hàng đầu ra cần đến. Nó có thực sự dùng lại dữ liệu hay không còn tùy vào cách viết kernel (tiling, xem bên dưới).

### Thời gian của phép cộng vector đi đâu? {#where-does-the-time-go-in-a-vector-add}
Lấy phép cộng vector ở trên với $$n = 10^8$$ phần tử ở [[Floating-Point Numbers|bf16]] (mỗi phần tử 2 byte). Kernel đọc $$a$$ và $$b$$, ghi $$c$$: $$3 \times 2 \times 10^8 = 6 \times 10^8$$ byte $$= 0.6$$ GB, và làm $$10^8$$ phép cộng.

- Thời gian bộ nhớ trên A100: $$0.6 \text{ GB} / 2.0 \text{ TB/s} = 0.3$$ ms.
- Thời gian tính, ngay cả trên core FP32: $$10^8 / 19.5 \times 10^{12} \approx 5\ \mu\text{s}$$.

Phần tính **nhanh hơn 60 lần** so với việc di chuyển dữ liệu, nên kernel chỉ chạy ở khoảng $$10^8 / 0.3\text{ ms} \approx 0.33$$ TFLOP/s, cỡ 0.1% hiệu năng đỉnh của Tensor Core. Phép toán theo phần tử bị giới hạn bởi băng thông bộ nhớ chứ không phải bởi FLOP; [[Arithmetic Intensity and the Roofline Model|mô hình Roofline]] biến nhận xét này thành một quy tắc.

<figure class="nb-fig">
<div class="nb-widget" data-widget="roofline" data-config='{"gpu":"a100","op":"add","size":67108864}'></div>
<figcaption>Thử xem: phép cộng theo phần tử nằm tít dưới đường dốc băng thông, ở khoảng 0.1% hiệu năng đỉnh của Tensor Core. Đổi phép toán sang nhân ma trận và tăng kích thước để thấy nó leo lên phần trần tính toán nằm ngang; đổi GPU để thấy H100 chỉ tăng tốc kernel memory-bound theo tỉ lệ băng thông (khoảng 1.7 lần), chứ không theo tỉ lệ FLOP.</figcaption>
</figure>

Các lớp theo phần tử ([[Activation Functions]], phép cộng của kết nối tắt, [[Initialization and Normalization|Layer Normalization]], [[Softmax]]) đều bị giới hạn bởi băng thông giống như phép cộng vector này. Vì thế trình biên dịch *gộp* chuỗi các phép đó thành một kernel duy nhất, chỉ đọc dữ liệu từ HBM một lần.

Kernel rất nhỏ còn gặp giới hạn thứ ba ngoài bộ nhớ và tính toán: chi phí phụ (overhead). Mỗi lần khởi chạy kernel tốn vài micro giây thời gian của CPU và driver; nhiều phép toán nhỏ trên tensor nhỏ sẽ khiến GPU phải ngồi chờ. Batch lớn hơn, gộp kernel và CUDA graph giúp giảm vấn đề này.

### Phép nhân ma trận dùng lại dữ liệu thế nào {#how-a-matmul-reuses-data}
Xét $$C = AB$$ ở bf16 với chiều trong là $$k$$.

**Kernel đơn giản (naive).** Mỗi thread lo một đầu ra $$C_{ij}$$, đọc hàng $$i$$ của $$A$$ và cột $$j$$ của $$B$$ từ HBM, rồi làm $$k$$ phép nhân-cộng. Tức là nạp $$2k$$ số để làm $$2k$$ FLOP: 1 FLOP cho mỗi số, hay 0.5 FLOP cho mỗi byte. Nếu cache không giúp được gì, kernel này sẽ chạy thấp hơn khoảng 300 lần so với mức 156 FLOP/byte mà chip cần, dù các phần tử giống hệt nhau của $$A$$ và $$B$$ vẫn bị các thread lân cận nạp đi nạp lại.

**Dùng chung các số.** Bây giờ cho một block tính nhiều đầu ra cùng lúc, chẳng hạn một tile $$2 \times 2$$ đầu ra. Với mỗi bước dọc theo $$k$$, nó cần 2 số từ $$A$$ (mỗi hàng của tile một số) và 2 số từ $$B$$ (mỗi cột một số), tức là nạp 4 số. Cả 4 đầu ra đều dùng chúng, mỗi đầu ra cho một phép nhân-cộng, tổng cộng 8 FLOP. Như vậy là 2 FLOP cho mỗi số, gấp đôi kernel đơn giản, vì giờ mỗi số phục vụ hai đầu ra. Tile càng lớn thì mỗi số càng được nhiều đầu ra dùng chung.

**Kernel chia tile.** Tổng quát, mỗi block tính một tile $$T \times T$$ của $$C$$ và giữ nó trong register. Block đi dọc theo $$k$$ theo từng lát có độ rộng $$k_t$$. Với mỗi lát:

1. Các thread của block nạp một lát $$T \times k_t$$ của $$A$$ và một lát $$k_t \times T$$ của $$B$$ vào shared memory: $$2Tk_t$$ số từ HBM.
2. Mỗi đầu ra trong $$T^2$$ đầu ra làm $$k_t$$ phép nhân-cộng với các số đó: $$2T^2 k_t$$ FLOP, tất cả đều lấy từ shared memory và register.

Hình 3 minh họa quá trình đi dọc theo $$k$$ cho một tile.

<figure class="nb-fig">
<img src="/assets/img/notebook/gpu-architecture-matmul-tiling.png" alt="Các ma trận A (M x K), B (K x N) và C (M x N) vẽ dưới dạng lưới. Một tile 3 x 3 của C tô màu tím. Các hàng tương ứng của A được chia dọc theo K thành một tile 3 x 3 xanh lá nhạt và một tile xanh lá đậm; các cột tương ứng của B thành một tile xanh dương nhạt và một tile xanh dương đậm. Bên dưới là đẳng thức: tile tím bằng xanh lá nhạt nhân xanh dương nhạt cộng xanh lá đậm nhân xanh dương đậm." width="400" loading="lazy">
<figcaption>Hình 3. Chia tile cho C = AB. Một block phụ trách tile màu tím của C. Nó nạp lát đầu tiên của các hàng A (xanh lá nhạt) và các cột B (xanh dương nhạt) vào shared memory rồi cộng dồn tích của chúng, sau đó làm tương tự với lát tiếp theo (xanh lá đậm, xanh dương đậm), và cứ thế dọc theo K. Mỗi số được nạp vào đều được cả một hàng hoặc một cột của tile dùng đến, chứ không chỉ một đầu ra.
<span class="nb-credit">Nguồn: Tazi et al. (2025), <a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook">The Ultra-Scale Playbook: Training LLMs on GPU Clusters</a>, "Tiling". Apache-2.0.</span></figcaption>
</figure>

Cường độ số học là

$$
\frac{2T^2 k_t \text{ FLOPs}}{2Tk_t \text{ numbers}} = T \text{ FLOPs per number} = \frac{T}{2} \text{ FLOPs per byte (bf16)} .
$$

Giờ đây mỗi số được nạp sẽ được dùng $$T$$ lần thay vì một lần.

Tile có thể lớn đến đâu? Lấy $$T = 128$$ và $$k_t = 32$$:

- Hai lát chiếm $$2 \cdot 128 \cdot 32 \cdot 2 = 16$$ KB shared memory, nên còn chỗ để nạp lát kế tiếp trong khi lát hiện tại đang được dùng (double buffering).
- Tile $$128 \times 128$$ chứa các tổng đang cộng dồn được giữ ở fp32 và chiếm 64 KB, trải đều trên register của các thread trong block.

Kích thước tile bị giới hạn bởi chính hai dung lượng này.

Với $$T = 128$$, kernel làm 64 FLOP cho mỗi byte nạp vào. Nếu mọi lát đều phải lấy từ HBM, con số đó vẫn thấp hơn mức 156 mà chip cần. Trong thực tế, các block lân cận cần cùng những lát của $$A$$ và $$B$$ và thường tìm thấy chúng trong cache L2 40 MB, nên lưu lượng HBM thật còn thấp hơn nữa. Đó là cách một phép nhân ma trận lớn vượt qua điểm gãy và leo lên trần tính toán của [[Arithmetic Intensity and the Roofline Model|mô hình Roofline]]. Cũng cách làm đó, nạp một tile vào SRAM và làm hết mọi việc trên nó trước khi ghi bất cứ thứ gì ra, là cốt lõi của [[FlashAttention]].

## Tensor Core {#tensor-cores}
Gần như toàn bộ số FLOP được quảng cáo của một GPU hiện đại đến từ **Tensor Core**: các đơn vị bên trong mỗi SM nhân những tile ma trận nhỏ chỉ trong một lệnh. Một warp phát ra một lệnh *nhân-tích lũy ma trận* (matrix multiply-accumulate) $$D = AB + C$$ trên một tile, chẳng hạn $$16 \times 16 \times 16$$ với $$A, B$$ ở fp16, trong khi phần tích lũy $$C, D$$ thường được giữ ở fp32.

- **Vì sao chúng nhanh đến vậy.** Trên A100, 4 Tensor Core của mỗi SM cùng nhau làm được 1024 phép nhân-cộng fp16/bf16 dày mỗi chu kỳ, so với 64 trên các core FP32: gấp 16 lần. Trên 108 SM ở khoảng 1.4 GHz, con số đó là chừng 312 TFLOP/s so với 19.5 TFLOP/s (giá trị đỉnh xấp xỉ).
- **Đầu vào độ chính xác thấp, đầu ra 32 bit.** Đầu vào là fp16, [[Floating-Point Numbers|bf16]], TF32 hoặc int8 (và cả fp8 trên các GPU cỡ H100); các tích được cộng dồn ở fp32 (int32 với đầu vào int8), vì cộng hàng nghìn số hạng ở bf16 sẽ làm mất phần lớn chữ số. Đây là nửa phần cứng của [[Mixed-Precision Training]]; các đường int8/fp8 phục vụ cho [[Quantization]].
- **Kích thước quan trọng.** Các chiều là bội của 8 hoặc 16 (tốt hơn nữa là 64) khớp trọn vào các tile; nếu không sẽ phải đệm thêm hoặc chuyển sang đường tính chậm hơn. Đó là lý do bộ từ vựng thường được đệm cho tròn, ví dụ 50,257 token của GPT-2 được đệm thành 50,304 = 64 × 786.
- **Hiếm khi bạn lập trình trực tiếp cho chúng.** Các phép nhân ma trận và tích chập của cuBLAS/cuDNN dùng Tensor Core khi đầu vào là 16 bit (`autocast` trong PyTorch), hoặc dùng TF32 cho phép nhân ma trận fp32 nếu được bật; kernel tự viết thì gọi tới chúng qua các lệnh cấp warp `mma` / WMMA, hoặc qua các tile của Triton được trung chuyển qua shared memory.

Chỉ phép nhân ma trận mới hợp với khuôn này. Softmax, chuẩn hóa, hàm kích hoạt và phép cộng của kết nối tắt chạy trên các core thông thường, và như ví dụ phía trên cho thấy, giới hạn thật của chúng dù sao cũng nằm ở bộ nhớ.

## Phần cứng có ý nghĩa gì cho huấn luyện và phục vụ mô hình {#what-the-hardware-means-for-training-and-serving}
Khi decode từng token trong [[Language Models]], mỗi bước phải đọc toàn bộ trọng số và [[KV Cache]] từ HBM, nên tốc độ bị giới hạn bởi băng thông HBM.

80 GB của một GPU không đủ cho các mô hình lớn: [[Data Parallelism]] và [[Tensor and Pipeline Parallelism]] chia công việc cho nhiều GPU được nối với nhau bằng NVLink.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một phép ReLU đọc và ghi một tensor bf16 gồm $$5 \times 10^8$$ phần tử trên A100 (2.0 TB/s, 19.5 TFLOP/s trên các core FP32). Phần di chuyển dữ liệu và phần tính toán mỗi phần mất khoảng bao lâu?</summary>

Kernel đọc 1 GB và ghi 1 GB, nên phần bộ nhớ mất $$2 \times 10^9 / 2.0 \times 10^{12} = 1$$ ms. Còn $$5 \times 10^8$$ phép so sánh mất $$5 \times 10^8 / 19.5 \times 10^{12} \approx 26\ \mu\text{s}$$, ít hơn khoảng 40 lần. Giống phép cộng vector, thời gian của kernel do bộ nhớ quyết định.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Phép cộng theo phần tử và phép nhân ma trận đều đọc đầu vào từ cùng một HBM. Vì sao phép nhân ma trận chạy được gần hiệu năng đỉnh của Tensor Core, còn phép cộng thì không bao giờ?</summary>

Vì dùng lại dữ liệu. Trong phép cộng, mỗi đầu vào chỉ dùng một lần, nên mỗi số nạp vào chỉ được tối đa một FLOP, thấp xa so với 156 FLOP mỗi byte mà A100 cần. Trong phép nhân ma trận, mỗi phần tử của $$A$$ được cả một hàng đầu ra cần đến, và kernel tiling giữ các lát trong shared memory và register để mỗi số nạp từ HBM được dùng $$T$$ lần ([Tiling](#how-a-matmul-reuses-data)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn đo thời gian một phép nhân ma trận trong PyTorch bằng hai lần gọi `time.time()` bao quanh nó và được 20 micro giây cho một ma trận rất lớn. Sai ở đâu?</summary>

Các lệnh GPU chạy bất đồng bộ: Python trả về ngay khi kernel được khởi chạy, nên bạn chỉ đo được lúc khởi chạy chứ không đo được phần việc. Hãy gọi `torch.cuda.synchronize()` trước mỗi lần đọc đồng hồ (hoặc dùng CUDA event).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Tăng tile từ $$T = 128$$ lên $$T = 256$$ sẽ tăng gấp đôi mức dùng lại dữ liệu. Vì sao nó không vừa trong một SM của A100?</summary>

Tile tích lũy fp32 sẽ chiếm $$256 \times 256 \times 4$$ byte $$= 256$$ KB, bằng toàn bộ 256 KB register của SM, không còn chỗ cho bất cứ thứ gì khác (tile $$T = 128$$ chỉ cần 64 KB). Kích thước tile bị register và shared memory chặn trên, nên kernel thật còn dựa vào cache L2 để dùng lại dữ liệu thêm.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong một kernel, các thread có chỉ số chẵn đi vào một nhánh của lệnh `if`, các thread chỉ số lẻ đi vào nhánh kia, hai nhánh dài gần bằng nhau. Tốc độ sẽ ra sao?</summary>

Warp nào gồm 32 thread cũng có cả hai loại, mà một warp chỉ chạy một dòng lệnh, nên nó phải chạy lần lượt cả hai nhánh, mỗi lần một nửa số thread ngồi không (warp divergence). Đoạn rẽ nhánh đó chậm đi khoảng hai lần; sắp xếp công việc sao cho cả warp đi cùng một nhánh sẽ tránh được chuyện này.

</details>

## Tìm hiểu thêm {#learn-more}
- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): tính toán, băng thông bộ nhớ và chi phí phụ, cùng việc gộp toán tử (operator fusion); bài nên đọc đầu tiên.
- [CS149 Parallel Computing](https://gfxcourses.stanford.edu/cs149/): các bài giảng về kiến trúc GPU và lập trình CUDA (SIMD/SIMT, warp, che độ trễ).
- [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/): mục "Programming Model" (kernel, thứ bậc thread, phân cấp bộ nhớ) và, trong "Advanced Kernel Programming", phần về cách phần cứng hoạt động (SIMT, warp).
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): chương về GPU, giải thích cách SM, HBM và NVLink đặt ra giới hạn cho việc huấn luyện và suy luận LLM.
