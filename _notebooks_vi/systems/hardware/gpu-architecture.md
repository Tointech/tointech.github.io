---
title: How a GPU Works
subtitle: "GPU hoạt động như thế nào?"
updated: 2027-01-02
order: 1
tags: [hardware, gpu]
aliases: [GPU, CUDA, Tensor Cores]
---
> **Vì sao quan trọng?** Deep learning chỉ thực sự khả thi khi người ta chuyển các [[Matrix Multiplication|phép nhân ma trận]] từ CPU, bộ xử lý đa dụng có trong mọi máy tính, sang GPU, loại chip chạy cùng lúc hàng chục nghìn thread đơn giản (một thread là một chuỗi lệnh được thực hiện lần lượt từng bước). Một GPU gồm rất nhiều bộ xử lý nhỏ gọi là SM, dùng chung một bộ nhớ lớn nhưng tương đối chậm gọi là HBM. Chỉ riêng điều đó đã giải thích ba chuyện: vì sao phép nhân ma trận ("matmul") chạy nhanh; vì sao các phép toán trên từng phần tử một, như cộng hai vector, tốn ít FLOP (phép tính dấu phẩy động, tức từng phép cộng hay phép nhân đơn lẻ) mà vẫn mất nhiều thời gian; và vì sao nên ghép vài chương trình GPU nhỏ thành một (kernel fusion), hoặc sắp xếp lại attention để di chuyển ít dữ liệu hơn ([[FlashAttention]]).

**Cần biết trước:** [[Matrices]] · [[Neural Networks]] · [[Floating-Point Numbers]]<br>**Đọc tiếp:** [[Memory Hierarchy and Bandwidth]] · [[Arithmetic Intensity and the Roofline Model]] · [[FLOPs and Memory of a Transformer]] · [[FlashAttention]] · [[Comparing GPUs]] · [[Monitoring GPUs]] · [[CUDA, Drivers and Python Environments]]
{: .nb-path}

## Một sân vận động đầy máy tính bỏ túi {#a-stadium-full-of-calculators}
CPU giống một nhóm nhỏ những người thợ rất giỏi. Mỗi core của nó (core là một đơn vị tính toán) chạy một luồng lệnh nhanh hết mức có thể. Phần lớn con chip được dành để khỏi phải chờ: cache lớn, tức bộ nhớ nhỏ và nhanh giữ bản sao của dữ liệu vừa dùng, và bộ dự đoán rẽ nhánh, đoán trước một lệnh `if` sẽ đi hướng nào. GPU giống một sân vận động đầy người cầm máy tính bỏ túi: từng người thì chậm và chỉ làm được việc đơn giản, nhưng tất cả cùng làm *một* phép tính trên *những* con số khác nhau, vào cùng một lúc.

Điều đó rất hợp với mạng nơ-ron. Một lớp như $$y = Wx$$ với ma trận $$W$$ cỡ $$4096 \times 4096$$ là khoảng 17 triệu phép nhân-cộng (nhân hai số rồi cộng kết quả vào một tổng), và 4096 đầu ra có thể được tính độc lập với nhau; còn một hàm kích hoạt như [[Activation Functions|ReLU]] là cùng một hàm nhỏ áp lên từng phần tử. Việc của GPU là giữ cho tất cả những chiếc máy tính bỏ túi đó luôn bận. Phép tính thì dễ; phần khó là **đưa các con số tới chúng đủ nhanh**.

## Bên trong chip {#inside-the-chip}
Một chip GPU là một lưới các bộ xử lý nhỏ, gọi là **streaming multiprocessor (SM)**. Mỗi SM có riêng các bộ phận sau:

- các **core FP32**, những đơn vị thông thường để tính toán với số 32-bit;
- các **Tensor Core**, nhân những ma trận nhỏ chỉ bằng một lệnh ([giải thích bên dưới](#tensor-cores));
- **register** và **shared memory**, những chỗ chứa nhỏ và rất nhanh cho các số đang được dùng.

Mọi SM còn dùng chung hai bộ nhớ nữa. **Cache L2** nằm trên chip và giữ bản sao của dữ liệu vừa được dùng ("L2" là level 2, tức tầng 2; tầng 1 là cache nhỏ hơn bên trong mỗi SM). **Bộ nhớ băng thông cao (high-bandwidth memory, HBM)** nằm trong những con chip riêng đặt cạnh chip GPU. Trong ví dụ dưới đây nó lớn hơn cache L2 khoảng 2000 lần, và chậm hơn. Đây chính là "bộ nhớ GPU" mà mô hình và dữ liệu của nó phải nằm vừa.

GPU làm ví dụ trong ghi chú này là NVIDIA A100 với 80 GB bộ nhớ, một GPU cho trung tâm dữ liệu (bản SXM, tức một mô-đun gắn thẳng lên bo mạch của máy chủ chứ không phải card cắm). Dưới đây là các số liệu xấp xỉ của nó. 1 TFLOP/s là $$10^{12}$$ phép tính dấu phẩy động mỗi giây, còn 1 TB/s là $$10^{12}$$ byte mỗi giây:

- 108 SM; mỗi SM có 64 core FP32, 4 Tensor Core, 256 KB register và tới 192 KB bộ nhớ vừa làm cache tầng 1 (L1), do phần cứng tự nạp, vừa làm shared memory, do chương trình tự nạp.
- Cache L2 40 MB mà mọi SM dùng chung; 80 GB HBM2e (một thế hệ HBM), đọc hoặc ghi được khoảng 2.0 TB/s. Tốc độ này gọi là **băng thông (bandwidth)**.
- Hiệu năng đỉnh, tức là khi mọi đơn vị đều bận suốt: khoảng 19.5 TFLOP/s ở FP32 trên các core thông thường, nhưng khoảng 312 TFLOP/s ở [[Floating-Point Numbers|bf16]] (định dạng 2 byte) trên Tensor Core, vốn chỉ biết nhân ma trận. [Phần về Tensor Core](#tensor-cores) sẽ tính ra cả hai con số.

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
<figcaption>Hình 1. Một GPU gồm nhiều SM (màu xanh dương; hình vẽ 24 trong số 108 SM của A100) dùng chung một cache L2 (màu cam) và HBM nằm ngoài chip (màu xanh lá; thiết kế chip đầy đủ có sáu chồng HBM, A100 dùng năm chồng trong số đó). Mỗi SM có core riêng, Tensor Core riêng, register riêng và shared memory nhanh riêng; mọi dữ liệu mà SM tính toán đều phải đi vào từ HBM trước. Bộ lập lịch warp quyết định nhóm thread nào chạy tiếp theo; phần sau sẽ giải thích warp là gì.</figcaption>
</figure>

## Kernel, warp và block {#kernels-warps-and-blocks}
Một chương trình chạy trên GPU gọi là **kernel**: một hàm mà mọi thread đều chạy, mỗi thread trên phần dữ liệu riêng của mình. Chẳng hạn để cộng hai vector, mỗi thread chạy cùng một dòng `c[i] = a[i] + b[i]` với giá trị `i` của riêng nó. Các thread được gom nhóm theo ba cấp:

- một **warp** = 32 thread cùng thực thi một lệnh vào cùng một lúc, mỗi thread trên dữ liệu riêng (NVIDIA gọi đây là SIMT: single instruction, multiple threads, tức một lệnh cho nhiều thread);
- một **block** = tối đa 1024 thread (32 warp) chạy trên một SM và có thể trao đổi dữ liệu qua shared memory của SM đó;
- một **grid** = toàn bộ các block của một lần chạy kernel, trải ra trên mọi SM.

Vì cả warp dùng chung một luồng lệnh, việc rẽ nhánh có thể tốn thêm. Nếu trong một warp có vài thread cần phần `if` còn các thread khác cần phần `else`, warp phải chạy lần lượt cả hai phần, và những thread không cần phần đang chạy thì đứng chờ. Hiện tượng này gọi là warp divergence.

Mỗi thread tính ra phần tử của mình từ số thứ tự của block và số thứ tự của nó trong block. Đây là một kernel cộng hai vector dài `n`, viết bằng CUDA C++, ngôn ngữ của NVIDIA cho chương trình GPU:

```cuda
__global__ void add(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;   // global index of this thread
  if (i < n) c[i] = a[i] + b[i];
}
add<<<(n + 255) / 256, 256>>>(a, b, c, n);         // grid of blocks, 256 threads each
```

Trong đoạn mã, `blockIdx.x` là số thứ tự của block, `blockDim.x` là số thread mỗi block (ở đây là 256) và `threadIdx.x` là số thứ tự của thread trong block. Vậy thread 3 của block 2 lo phần tử $$2 \times 256 + 3 = 515$$. Dòng cuối khởi chạy kernel: giữa `<<<` và `>>>` là số block và số thread mỗi block. Biểu thức `(n + 255) / 256` là $$n / 256$$ làm tròn lên, để không bỏ sót phần tử nào, còn phép kiểm tra `if (i < n)` ngăn các thread thừa của block cuối ghi quá cuối vector.

Các lời gọi GPU là **bất đồng bộ (asynchronous)**: CPU chỉ đưa kernel vào hàng đợi rồi đi tiếp, nên Python chuyển sang dòng sau khi kernel còn chưa chạy xong. Muốn đo một kernel mất bao lâu, hãy gọi `torch.cuda.synchronize()`, lệnh chờ đến khi GPU làm xong, trước mỗi lần đọc đồng hồ (hoặc dùng CUDA event, tức mốc thời gian do chính GPU ghi lại). Nếu không, bạn chỉ đo được thời gian khởi chạy.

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
<figcaption>Hình 2. Thứ bậc thread trong CUDA cho phép cộng hai vector 2²⁰ = 1,048,576 phần tử: 4096 block, mỗi block 256 thread, mỗi thread một phần tử; mỗi block gồm 256 / 32 = 8 warp; mỗi warp chạy một lệnh trên 32 phần tử cùng lúc.</figcaption>
</figure>

### Che độ trễ {#hiding-latency}
Một con chip làm việc theo từng bước gọi là chu kỳ xung nhịp; A100 chạy khoảng 1.4 tỉ chu kỳ mỗi giây (1.4 GHz). Một lần đọc từ HBM mất hàng trăm chu kỳ, và thời gian chờ này gọi là **độ trễ (latency)**. Thay vì đứng yên, mỗi SM giữ sẵn nhiều warp cùng lúc (trên A100 là tới 64 warp, tức 2048 thread) và ở mỗi chu kỳ chạy những warp đã có dữ liệu. Cách này chỉ hiệu quả khi có đủ warp để chuyển qua lại: 108 SM, mỗi SM 2048 thread, chứa được khoảng 221,000 thread. Đó là một lý do GPU chỉ đạt tốc độ cao với batch lớn chứ không phải với từng đầu vào nhỏ lẻ.

## Phân cấp bộ nhớ {#the-memory-hierarchy}
Trên đường tới một đơn vị tính toán, một con số đi qua nhiều tầng bộ nhớ. Tầng càng gần các core thì càng nhỏ và càng nhanh. Trên A100 80GB:

| tầng | nằm ở đâu | dung lượng | dùng chung bởi |
|---|---|---|---|
| register | bên trong mỗi SM | 256 KB mỗi SM (tổng khoảng 27 MB) | một thread |
| shared memory / L1 | bên trong mỗi SM | tới 192 KB mỗi SM | các thread của một block |
| L2 cache | trên chip | 40 MB | mọi SM |
| HBM | ngoài chip, cùng gói | 80 GB, khoảng 2.0 TB/s | mọi SM |

Con số tổng 27 MB của register là $$108 \times 256$$ KB. Register và shared memory là SRAM, một loại bộ nhớ nhanh nằm ngay trong chip: đọc chúng chỉ mất vài đến vài chục chu kỳ, và mọi SM có thể cùng lúc đọc phần của mình. HBM thì lớn, nhưng mỗi lần đọc mất hàng trăm chu kỳ, và cả 108 SM phải chia nhau 2.0 TB/s của nó. Vì vậy nó là tầng chậm nhất trong bốn tầng xét theo cả hai mặt.

Giờ hãy so tốc độ tính của chip với tốc độ HBM đưa số tới. Tensor Core làm được khoảng $$312 \times 10^{12}$$ FLOP/s, còn HBM cung cấp khoảng $$2.0 \times 10^{12}$$ byte/s. Trong thời gian HBM đưa tới một byte, chip có thể làm khoảng $$312 / 2.0 = 156$$ FLOP. Kernel nào làm ít hơn 156 FLOP trên mỗi byte đọc hoặc ghi ở HBM sẽ để Tensor Core phải chờ dữ liệu. Tốc độ của nó do bộ nhớ quyết định, và ta nói nó bị **giới hạn bởi bộ nhớ (memory-bound)**.

Muốn làm được nhiều FLOP hơn trên mỗi byte, kernel phải **dùng lại dữ liệu**: nạp một con số từ HBM một lần, rồi dùng nó nhiều lần từ register hoặc shared memory. Phép toán theo phần tử (xử lý riêng từng phần tử, như cộng hai vector) không làm được điều này, vì mỗi đầu vào chỉ dùng một lần. Dù kernel được viết thế nào, nó vẫn memory-bound. Phép nhân ma trận $$C = AB$$ thì làm được, vì phần tử $$A_{ij}$$ cần cho mọi đầu ra ở hàng $$i$$ của $$C$$. Nó có thực sự dùng lại dữ liệu hay không còn tùy vào cách viết kernel; [kernel chia tile bên dưới](#how-a-matmul-reuses-data) cho thấy cách làm.

### Thời gian của phép cộng vector đi đâu? {#where-does-the-time-go-in-a-vector-add}
Lấy phép cộng vector ở trên với $$n = 10^8$$ phần tử ở [[Floating-Point Numbers|bf16]] (mỗi phần tử 2 byte). Kernel đọc $$a$$ và $$b$$, ghi $$c$$, tức là di chuyển ba vector: $$3 \times 2 \times 10^8 = 6 \times 10^8$$ byte $$= 0.6$$ GB, và làm $$10^8$$ phép cộng.

- Thời gian bộ nhớ trên A100: $$0.6 \text{ GB} / 2.0 \text{ TB/s} = 0.3$$ ms.
- Thời gian tính ở tốc độ đỉnh của các core FP32, nơi làm phép cộng (Tensor Core không làm được): $$10^8 / 19.5 \times 10^{12} \approx 5\ \mu\text{s}$$.

Phần tính **nhanh hơn 60 lần** so với việc di chuyển dữ liệu, nên cả kernel mất khoảng 0.3 ms. Nó chỉ chạy ở khoảng $$10^8 / 0.3\text{ ms} \approx 0.33$$ TFLOP/s, cỡ 0.1% mức 312 TFLOP/s mà Tensor Core có thể đạt. Phép toán theo phần tử bị giới hạn bởi băng thông bộ nhớ chứ không phải bởi tốc độ tính; [[Arithmetic Intensity and the Roofline Model|mô hình Roofline]] biến nhận xét này thành một quy tắc.

<figure class="nb-fig">
<div class="nb-widget" data-widget="roofline" data-config='{"gpu":"a100","op":"add","size":67108864}'></div>
<figcaption>Thử xem: trục ngang là số FLOP mà kernel làm trên mỗi byte nó di chuyển, trục dọc là tốc độ nó đạt được. Ở đoạn dốc của đường, bộ nhớ đặt ra giới hạn; ở đoạn nằm ngang, giới hạn là các đơn vị tính toán. Phép cộng theo phần tử nằm tít dưới đoạn dốc, ở khoảng 0.1% hiệu năng đỉnh của Tensor Core. Đổi phép toán sang nhân ma trận và tăng kích thước để thấy nó leo lên đoạn nằm ngang. Đổi GPU sang H100, thế hệ sau A100: kernel memory-bound chỉ nhanh lên theo tỉ lệ hai băng thông (khoảng 1.7 lần), chứ không theo tỉ lệ hai tốc độ đỉnh.</figcaption>
</figure>

Những lớp chỉ làm vài FLOP trên mỗi phần tử ([[Activation Functions]], phép cộng của kết nối tắt, [[Initialization and Normalization|Layer Normalization]], [[Softmax]]) đều memory-bound giống như phép cộng vector này. Vì thế trình biên dịch, tức chương trình dịch mô hình của bạn thành các kernel, *gộp* (fuse) chuỗi các phép đó thành một kernel duy nhất. Ba phép toán riêng rẽ trên một vector sẽ đọc nó từ HBM và ghi trở lại ba lần. Kernel đã gộp đọc mỗi phần tử một lần, làm cả ba phép trên nó trong register rồi ghi một lần, tức là chỉ còn một phần ba lưu lượng.

Kernel rất nhỏ còn gặp giới hạn thứ ba ngoài bộ nhớ và tính toán: chi phí phụ (overhead), tức thời gian dành cho việc khởi động kernel chứ không phải cho công việc của nó. Mỗi lần khởi chạy tốn vài micro giây làm việc của CPU, trong Python và trong driver (phần mềm chuyển lệnh tới GPU). Nếu bản thân kernel chỉ cần một micro giây, GPU sẽ ngồi không phần lớn thời gian. Có ba cách để việc khởi chạy bớt ảnh hưởng: batch lớn hơn cho mỗi lần khởi chạy nhiều việc hơn, gộp kernel thì cần ít lần khởi chạy hơn, còn CUDA graph ghi lại cả một chuỗi kernel một lần rồi khởi chạy chúng như một khối.

### Phép nhân ma trận dùng lại dữ liệu thế nào {#how-a-matmul-reuses-data}
Xét $$C = AB$$ ở bf16, trong đó $$k$$ là chiều trong: số cột của $$A$$, cũng bằng số hàng của $$B$$.

**Kernel đơn giản (naive).** Mỗi thread lo một đầu ra $$C_{ij}$$, đọc hàng $$i$$ của $$A$$ và cột $$j$$ của $$B$$ từ HBM, rồi làm $$k$$ phép nhân-cộng. Tức là nạp $$2k$$ số để làm $$2k$$ FLOP (mỗi lần một phép nhân và một phép cộng): 1 FLOP cho mỗi số, hay 0.5 FLOP cho mỗi byte, vì một số bf16 chiếm 2 byte. Chip cần 156 FLOP cho mỗi byte mới luôn bận. Vậy nếu không có cache nào giúp, kernel này chỉ đạt khoảng $$0.5 / 156 \approx 1/300$$ tốc độ đỉnh. Nó còn lãng phí: mọi đầu ra ở hàng $$i$$ của $$C$$ đều cần cùng một hàng $$i$$ của $$A$$, và thread nào của chúng cũng nạp lại hàng đó.

**Dùng chung các số.** Bây giờ cho một block tính nhiều đầu ra cùng lúc, chẳng hạn một tile $$2 \times 2$$ đầu ra (tile là một mảnh nhỏ hình vuông hoặc chữ nhật của ma trận). Với mỗi bước dọc theo $$k$$, nó cần 2 số từ $$A$$ (mỗi hàng của tile một số) và 2 số từ $$B$$ (mỗi cột một số), tức là nạp 4 số. Cả 4 đầu ra đều dùng chúng, mỗi đầu ra cho một phép nhân-cộng, tổng cộng 8 FLOP. Như vậy là 2 FLOP cho mỗi số, gấp đôi kernel đơn giản, vì giờ mỗi số phục vụ hai đầu ra. Tile càng lớn thì mỗi số càng được nhiều đầu ra dùng chung.

**Kernel chia tile.** Tổng quát, mỗi block tính một tile $$T \times T$$ của $$C$$ và giữ nó trong register. Block đi dọc theo $$k$$ theo từng lát có độ rộng $$k_t$$, ví dụ mỗi lần 32 cột của $$A$$ và 32 hàng của $$B$$. Với mỗi lát:

1. Các thread của block nạp một lát $$T \times k_t$$ của $$A$$ và một lát $$k_t \times T$$ của $$B$$ vào shared memory: $$2Tk_t$$ số từ HBM.
2. Mỗi đầu ra trong $$T^2$$ đầu ra làm $$k_t$$ phép nhân-cộng với các số đó: $$2T^2 k_t$$ FLOP, tất cả đều lấy từ shared memory và register.

Hình 3 minh họa quá trình đi dọc theo $$k$$ cho một tile.

<figure class="nb-fig">
<img src="/assets/img/notebook/gpu-architecture-matmul-tiling.png" alt="Các ma trận A (M x K), B (K x N) và C (M x N) vẽ dưới dạng lưới. Một tile 3 x 3 của C tô màu tím. Các hàng tương ứng của A được chia dọc theo K thành một tile 3 x 3 xanh lá nhạt và một tile xanh lá đậm; các cột tương ứng của B thành một tile xanh dương nhạt và một tile xanh dương đậm. Bên dưới là đẳng thức: tile tím bằng xanh lá nhạt nhân xanh dương nhạt cộng xanh lá đậm nhân xanh dương đậm." width="400" loading="lazy">
<figcaption>Hình 3. Chia tile cho C = AB. Một block phụ trách tile màu tím của C. Nó nạp lát đầu tiên của các hàng A (xanh lá nhạt) và các cột B (xanh dương nhạt) vào shared memory rồi cộng dồn tích của chúng, sau đó làm tương tự với lát tiếp theo (xanh lá đậm, xanh dương đậm), và cứ thế dọc theo K. Mỗi số được nạp vào đều được cả một hàng hoặc một cột của tile dùng đến, chứ không chỉ một đầu ra.
<span class="nb-credit">Nguồn: Tazi et al. (2025), <a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook">The Ultra-Scale Playbook: Training LLMs on GPU Clusters</a>, "Tiling". Apache-2.0.</span></figcaption>
</figure>

Số FLOP trên mỗi số được nạp, hoặc trên mỗi byte, gọi là **cường độ số học (arithmetic intensity)** của kernel. Ở đây nó bằng

$$
\frac{2T^2 k_t \text{ FLOPs}}{2Tk_t \text{ numbers}} = T \text{ FLOPs per number} = \frac{T}{2} \text{ FLOPs per byte (bf16)} .
$$

Giờ đây mỗi số được nạp sẽ được dùng $$T$$ lần thay vì một lần, và với $$T = 2$$, công thức cho đúng 2 FLOP mỗi số của ví dụ nhỏ ở trên.

Tile có thể lớn đến đâu? Lấy $$T = 128$$ và $$k_t = 32$$:

- Hai lát (một của $$A$$, một của $$B$$), mỗi số 2 byte, chiếm $$2 \cdot 128 \cdot 32 \cdot 2 = 16$$ KB. SM có tới 192 KB shared memory, nên còn chỗ để nạp lát kế tiếp trong khi lát hiện tại đang được dùng. Cách này gọi là double buffering, và nhờ nó các core không phải chờ giữa hai lát.
- Tile $$128 \times 128$$ chứa các tổng đang cộng dồn được giữ ở fp32, mỗi số 4 byte, và chiếm $$128 \cdot 128 \cdot 4 = 64$$ KB. Nó được trải đều trên register của các thread trong block; mỗi SM có 256 KB register.

Hai dung lượng này, shared memory và register, giới hạn độ lớn của tile.

Với $$T = 128$$, kernel làm $$T / 2 = 64$$ FLOP cho mỗi byte nạp vào. Nếu mọi lát đều phải lấy từ HBM, con số đó vẫn thấp hơn mức 156 mà chip cần. Nhưng mọi block tính các tile nằm trên cùng những hàng của $$C$$ đều cần cùng những lát của $$A$$, và mọi block nằm trên cùng những cột đều cần cùng những lát của $$B$$. Thường thì một block khác vừa nạp lát đó ngay trước, nên nó có sẵn trong cache L2 40 MB, và lượng dữ liệu phải lấy từ HBM ít đi. Đó là cách một phép nhân ma trận lớn vượt mức 156 FLOP trên mỗi byte lưu lượng HBM. Từ đó trở đi, tốc độ của nó do các đơn vị tính toán quyết định chứ không phải bộ nhớ; [[Arithmetic Intensity and the Roofline Model|mô hình Roofline]] vẽ điều này thành một đoạn dốc dẫn tới một cái trần nằm ngang: trên đoạn dốc giới hạn là bộ nhớ, ở phần trần giới hạn là khả năng tính toán. Cũng ý tưởng đó, nạp một tile vào SRAM và làm hết mọi việc trên nó trước khi ghi bất cứ thứ gì ra, là cốt lõi của [[FlashAttention]].

## Tensor Core {#tensor-cores}
Trên A100 là 312 TFLOP/s so với 19.5 TFLOP/s: gần như toàn bộ tốc độ được quảng cáo của một GPU hiện đại đến từ **Tensor Core**, các đơn vị bên trong mỗi SM nhân những tile ma trận nhỏ chỉ trong một lệnh. Lệnh đó là phép *nhân-tích lũy ma trận* (matrix multiply-accumulate) $$D = AB + C$$: nó nhân hai tile $$A$$ và $$B$$ rồi cộng tích vào các tổng đang cộng dồn $$C$$. Cả 32 thread của một warp cùng phát ra lệnh này. Chẳng hạn ở cỡ $$16 \times 16 \times 16$$, $$A$$ và $$B$$ là các tile $$16 \times 16$$ ở fp16, và một lệnh làm $$16^3 = 4096$$ phép nhân-cộng. Các tổng cộng dồn $$C$$ và $$D$$ thường được giữ ở fp32.

- **Vì sao chúng nhanh đến vậy.** Trên A100, 4 Tensor Core của mỗi SM cùng nhau làm được 1024 phép nhân-cộng fp16 hoặc bf16 mỗi chu kỳ xung nhịp, so với 64 trên các core FP32: gấp 16 lần. Một phép nhân-cộng tính là 2 FLOP. Với 108 SM và 1.41 tỉ chu kỳ mỗi giây, ta được $$108 \times 1024 \times 2 \times 1.41 \times 10^9 \approx 312 \times 10^{12}$$ FLOP/s, còn nếu thay 1024 bằng 64 thì được 19.5 TFLOP/s.
- **Đầu vào độ chính xác thấp, đầu ra 32 bit.** Đầu vào là fp16, [[Floating-Point Numbers|bf16]], TF32 (số fp32 mà Tensor Core chỉ dùng 19 bit đầu) hoặc int8, tức số nguyên 8 bit; H100 và các GPU sau đó còn nhận fp8, số thực 8 bit. Các tích được cộng dồn ở fp32, hoặc ở số nguyên 32 bit với đầu vào int8. Lý do là bf16 chỉ giữ được 2 đến 3 chữ số thập phân, nên khi tổng của hàng nghìn số hạng đã lớn lên, các số hạng nhỏ tiếp theo sẽ bị làm tròn mất. [[Mixed-Precision Training]] dựa vào cách kết hợp này, còn [[Quantization]] dùng các đầu vào 8 bit.
- **Kích thước quan trọng.** Các chiều ma trận là bội của 8 hoặc 16 (tốt hơn nữa là 64) chia được thành các tile trọn vẹn. Với kích thước khác, tile cuối chỉ đầy một phần: nó phải được đệm (padding), tức là thêm các số 0 cho đầy mà vẫn tốn chừng ấy thời gian, hoặc phải dùng một kernel chậm hơn. Đó là lý do bộ từ vựng thường được đệm cho tròn: chẳng hạn 50,257 token của GPT-2 thành 50,304 = 64 × 786.
- **Hiếm khi bạn lập trình trực tiếp cho chúng.** PyTorch gọi các thư viện của NVIDIA, cuBLAS cho phép nhân ma trận và cuDNN cho tích chập cùng các lớp khác, và chúng tự dùng Tensor Core khi đầu vào là 16 bit (việc này `autocast` của PyTorch lo). Với phép nhân ma trận fp32, chúng làm vậy nếu bạn cho phép TF32. Chỉ người tự viết kernel mới phải làm việc trực tiếp với Tensor Core: qua các lệnh `mma` của CUDA (WMMA là giao diện đơn giản hơn của chúng), hoặc qua Triton, một ngôn ngữ để viết kernel bằng Python. Trong cả hai trường hợp, các tile được nạp vào shared memory trước, như ở kernel chia tile phía trên.

Tensor Core không làm được gì ngoài phép nhân ma trận (tích chập có thể viết lại thành phép nhân ma trận). Softmax, chuẩn hóa, hàm kích hoạt và phép cộng của kết nối tắt chạy trên các core thông thường. Với chúng, đó không phải thiệt thòi lớn: như phép cộng vector đã cho thấy, giới hạn của chúng là bộ nhớ, nên tính nhanh hơn cũng không giúp được gì.

## Phần cứng có ý nghĩa gì cho huấn luyện và phục vụ mô hình {#what-the-hardware-means-for-training-and-serving}
Khi viết văn bản, các [[Language Models|mô hình ngôn ngữ]] tạo ra từng token một. Với mỗi token, mô hình phải đọc toàn bộ trọng số từ HBM, và cả [[KV Cache]], tức các key và value đã lưu của những token trước. Nếu chỉ có một văn bản, mỗi trọng số chỉ được dùng cho một phép nhân-cộng, nên không có sự dùng lại nào, và tốc độ bị giới hạn bởi băng thông HBM. Chẳng hạn một mô hình có 14 GB trọng số không thể tạo ra quá khoảng $$2000 / 14 \approx 140$$ token mỗi giây trên A100, vốn đọc được 2000 GB/s.

80 GB của một GPU không đủ cho một mô hình có chẳng hạn 70 tỉ tham số, vốn cần 140 GB ở bf16. Vì vậy [[Tensor and Pipeline Parallelism]] chia mô hình cho nhiều GPU, còn [[Data Parallelism]] chia dữ liệu huấn luyện cho chúng để chạy nhanh hơn. Các GPU trao đổi kết quả qua NVLink, kết nối trực tiếp giữa các GPU của NVIDIA.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một phép ReLU đọc và ghi một tensor bf16 gồm $$5 \times 10^8$$ phần tử trên A100 (2.0 TB/s, 19.5 TFLOP/s trên các core FP32). Phần di chuyển dữ liệu và phần tính toán mỗi phần mất khoảng bao lâu?</summary>

Với 2 byte mỗi phần tử, kernel đọc 1 GB và ghi 1 GB, nên phần bộ nhớ mất $$2 \times 10^9 / 2.0 \times 10^{12} = 1$$ ms. Còn $$5 \times 10^8$$ phép so sánh mất $$5 \times 10^8 / 19.5 \times 10^{12} \approx 26\ \mu\text{s}$$, ít hơn khoảng 40 lần. Giống phép cộng vector, thời gian của kernel do bộ nhớ quyết định.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Phép cộng theo phần tử và phép nhân ma trận đều đọc đầu vào từ cùng một HBM. Vì sao phép nhân ma trận chạy được gần hiệu năng đỉnh của Tensor Core, còn phép cộng thì không bao giờ?</summary>

Vì dùng lại dữ liệu. Trong phép cộng, mỗi đầu vào chỉ dùng một lần, nên mỗi số nạp vào chỉ được tối đa một FLOP, tức 0.5 FLOP mỗi byte ở bf16, thấp xa so với 156 FLOP mỗi byte mà A100 cần. Trong phép nhân ma trận, mỗi phần tử của $$A$$ được cả một hàng đầu ra cần đến, và một kernel chia tile, tính $$T \times T$$ đầu ra cùng lúc, giữ các lát của $$A$$ và $$B$$ trong shared memory để mỗi số nạp từ HBM được dùng $$T$$ lần ([Tiling](#how-a-matmul-reuses-data)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn đo thời gian một phép nhân ma trận trong PyTorch bằng hai lần gọi `time.time()` bao quanh nó và được 20 micro giây cho một ma trận rất lớn. Sai ở đâu?</summary>

Các lệnh GPU chạy bất đồng bộ: Python trả về ngay khi kernel được khởi chạy, nên bạn chỉ đo được lúc khởi chạy chứ không đo được phần việc. Hãy gọi `torch.cuda.synchronize()` trước mỗi lần đọc đồng hồ (hoặc dùng CUDA event).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Tăng cạnh của tile đầu ra từ $$T = 128$$ lên $$T = 256$$ sẽ tăng gấp đôi mức dùng lại dữ liệu. Vì sao nó không vừa trong một SM của A100?</summary>

Tile chứa các tổng cộng dồn, giữ ở fp32 với 4 byte mỗi số, sẽ chiếm $$256 \times 256 \times 4$$ byte $$= 256$$ KB, bằng toàn bộ 256 KB register của SM, không còn chỗ cho bất cứ thứ gì khác (tile $$T = 128$$ chỉ cần 64 KB). Kích thước tile bị register và shared memory chặn trên, nên kernel thật còn dựa vào cache L2, nơi các block tìm thấy những lát mà block khác vừa nạp.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong một kernel, các thread có chỉ số chẵn đi vào một nhánh của lệnh `if`, các thread chỉ số lẻ đi vào nhánh kia, hai nhánh dài gần bằng nhau. Tốc độ sẽ ra sao?</summary>

Mỗi warp 32 thread đều có cả thread chẵn lẫn thread lẻ, mà một warp chỉ chạy một luồng lệnh, nên nó phải chạy lần lượt cả hai nhánh, mỗi lần một nửa số thread ngồi không (warp divergence). Đoạn rẽ nhánh đó chậm đi khoảng hai lần; sắp xếp công việc sao cho cả warp đi cùng một nhánh sẽ tránh được chuyện này.

</details>

## Tìm hiểu thêm {#learn-more}
- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): tính toán, băng thông bộ nhớ và chi phí phụ, cùng việc gộp toán tử (operator fusion); bài nên đọc đầu tiên.
- [CS149 Parallel Computing](https://gfxcourses.stanford.edu/cs149/): các bài giảng về kiến trúc GPU và lập trình CUDA (SIMD/SIMT, warp, che độ trễ).
- [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/): mục "Programming Model" (kernel, thứ bậc thread, phân cấp bộ nhớ) và, trong "Advanced Kernel Programming", phần về cách phần cứng hoạt động (SIMT, warp).
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): chương về GPU, giải thích cách SM, HBM và NVLink đặt ra giới hạn cho việc huấn luyện và suy luận LLM.
