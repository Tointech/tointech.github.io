---
title: Arithmetic Intensity and the Roofline Model
subtitle: "Cường độ số học và mô hình Roofline"
updated: 2027-01-01
order: 3
tags: [hardware, performance]
aliases: [Roofline Model, Arithmetic Intensity]
---
> **Vì sao quan trọng?** Mọi kernel trên GPU đều bị giới hạn bởi một trong hai thứ: tốc độ chip làm phép tính, hoặc tốc độ chip lấy dữ liệu từ bộ nhớ. Một con số, số FLOP trên mỗi byte di chuyển, gọi là *cường độ số học* (arithmetic intensity), cho bạn biết kernel thuộc loại nào ngay cả trước khi chạy. Nó giải thích vì sao các phép nhân ma trận lớn đạt 70–80% hiệu năng đỉnh, trong khi LayerNorm hay bước decode của LLM với batch 1 chỉ đạt khoảng 1%. Nó cũng chỉ ra cần đổi gì để chạy nhanh hơn: gom batch lớn hơn, gộp kernel (fuse), hay lượng tử hóa.

**Cần biết trước:** [[How a GPU Works]] · [[Memory Hierarchy and Bandwidth]] · [[Matrix Multiplication]] · [[Floating-Point Numbers]]<br>**Đọc tiếp:** [[Kernels and Compilers]] · [[FLOPs and Memory of a Transformer]] · [[FlashAttention]] · [[KV Cache]] · [[Comparing GPUs]]
{: .nb-path}

## Đầu bếp và người phục vụ {#the-chef-and-the-waiter}
Hãy hình dung một căn bếp. Đầu bếp (phần tính toán) thái được 300 củ rau mỗi phút, nhưng chỉ có một người phục vụ (băng thông bộ nhớ) mang vào được 2 thùng rau mỗi phút. Nếu mỗi thùng chỉ cần thái một chút, đầu bếp sẽ đứng chờ thùng tiếp theo: bạn đang bị **giới hạn bởi bộ nhớ (memory-bound)**. Nếu mỗi thùng cần rất nhiều công, người phục vụ theo kịp và chính đầu bếp mới là nút thắt: bạn đang bị **giới hạn bởi tính toán (compute-bound)**. Điều quyết định là *lượng việc trên mỗi thùng*, tức cường độ số học.

## Cường độ số học {#arithmetic-intensity}
Xét một kernel thực hiện $$F$$ phép toán dấu phẩy động và di chuyển $$B$$ byte giữa HBM và chip:

$$
I = \frac{F}{B} \quad \text{(FLOPs per byte)}.
$$

**Đếm đúng loại byte.** Cường độ số học chỉ tính lưu lượng tới tầng bộ nhớ đang là nút thắt (thường là HBM). Dữ liệu được dùng lại từ cache hay shared memory thì không tính. Đó chính là cách tiling làm tăng cường độ.

## Công thức roofline {#the-roofline-formula}
Một bộ xử lý có hai giới hạn: năng lực tính toán đỉnh $$\pi$$ (FLOP/s) và băng thông bộ nhớ $$\beta$$ (byte/s). Một A100 có khoảng $$\pi = 312$$ TFLOP/s ở bf16 và $$\beta = 2.0$$ TB/s. Giao cho nó một kernel làm $$F = 10^{11}$$ FLOP và di chuyển $$B = 10^9$$ byte:

- Phần tính cần ít nhất $$F/\pi = 10^{11} / (312 \times 10^{12}) \approx 0.32$$ ms.
- Phần dữ liệu cần ít nhất $$B/\beta = 10^9 / (2.0 \times 10^{12}) = 0.5$$ ms.

Hai việc này chạy chồng lên nhau, nên thời gian xấp xỉ bằng việc lâu hơn, 0.5 ms, và kernel này là memory-bound. Làm $$10^{11}$$ FLOP trong 0.5 ms tức là đạt 200 TFLOP/s, thấp hơn mức 312 mà chip có thể làm.

Cường độ số học cho ngay cùng tốc độ đó. Kernel này làm $$I = 10^{11}/10^9 = 100$$ FLOP mỗi byte, và mỗi giây có $$2.0 \times 10^{12}$$ byte đến nơi, nên nó làm $$2.0 \times 10^{12} \times 100 = 200 \times 10^{12}$$ FLOP mỗi giây. Nếu cường độ cao hơn, kernel sẽ nhanh hơn, cho tới khi chạm mức đỉnh 312.

Tổng quát:

$$
T \approx \max\!\left(\frac{F}{\pi}, \frac{B}{\beta}\right), \qquad \text{attainable FLOP/s} = \frac{F}{T} = \min(\pi,\ \beta \cdot I).
$$

Trên đồ thị log-log, $$\min(\pi, \beta I)$$ là một đường dốc (băng thông càng lớn, đường càng nằm cao) gặp một trần nằm ngang (năng lực tính toán đỉnh). Hình dạng này gọi là **roofline** ("đường mái nhà"). Hai đường gặp nhau tại **điểm gãy (ridge point)** $$I^\star = \pi / \beta$$. Kernel có $$I < I^\star$$ là memory-bound; kernel có $$I > I^\star$$ là compute-bound.

Hình 1 cho thấy chỗ gãy đó qua một phép đo. Kernel ở đây đã được gộp: nó đọc một tensor một lần, nhân với 2 tổng cộng `repeat` lần, rồi ghi ra một lần. Như vậy mỗi lần lặp thêm chỉ tăng số FLOP mà không tăng số byte.

<figure class="nb-fig">
<img src="/assets/img/notebook/roofline-model-measured-roofline.png" alt="Ba khung đồ thị log-log theo số lần lặp từ 1 đến 256: thời gian chạy tính bằng micro giây gần như không đổi quanh 100 cho tới 32 lần lặp rồi tăng vọt; số teraflop đạt được tăng tuyến tính về phía đường đỉnh màu xanh lá gần 10; băng thông bộ nhớ đạt được giữ nguyên rồi giảm sau 32 lần lặp." width="680" loading="lazy">
<figcaption>Hình 1. Roofline đo trên một GPU. Cho tới khoảng 32 lần lặp, thời gian chạy (trái) không đổi: kernel đang memory-bound, các phép nhân thêm vào là "miễn phí", số FLOP/s đạt được tăng dọc theo đường dốc băng thông (giữa), còn băng thông giữ nguyên ngay dưới đường đỉnh (phải; giá trị tính bằng TB/s, dù nhãn gốc ghi GB). Qua điểm gãy, kernel trở thành compute-bound: FLOP/s đi ngang ngay dưới đường đỉnh, thời gian chạy tăng theo lượng việc, và băng thông đạt được giảm xuống.
<span class="nb-credit">Nguồn: Horace He (2022), <a href="https://horace.io/brrr_intro.html">Making Deep Learning Go Brrrr From First Principles</a>.</span></figcaption>
</figure>

### Điểm gãy của A100 {#the-ridge-point-of-an-a100}
Với A100 80GB dùng [[How a GPU Works#Tensor Cores|Tensor Core]] ở định dạng [[Floating-Point Numbers|bf16]]: $$\pi \approx 312$$ TFLOP/s và $$\beta \approx 2.0$$ TB/s, nên

$$
I^\star \approx \frac{312 \times 10^{12}}{2.0 \times 10^{12}} \approx 156 \text{ FLOPs/byte}.
$$

Muốn dùng hết sức Tensor Core, một kernel phải làm khoảng 156 FLOP cho mỗi byte nó đọc hoặc ghi. (Với H100 SXM, khoảng 989 TFLOP/s và 3.35 TB/s cho điểm gãy gần 295, vì năng lực tính toán tăng nhanh hơn băng thông. Ở bf16, các thế hệ sau đó lại đi theo chiều ngược lại: khoảng 280 trên B200 và 210 trên Rubin.)

**Có hai trần.** Phép tính FP32 trên các core thông thường có trần thấp hơn nhiều (≈ 19.5 TFLOP/s trên A100) so với Tensor Core bf16. Một phép nhân ma trận lỡ chạy bằng FP32 thuần có thể chậm hơn tới 16 lần (nếu bật Tensor Core TF32 thì khoảng cách này hẹp lại).

**Kernel thật luôn nằm dưới trần.** Ma trận nhỏ hoặc có kích thước "lẻ" (các chiều không chia hết cho 8/16) không chạm tới trần [[How a GPU Works#Tensor Cores|Tensor Core]]; kernel thực tế thường chỉ đạt tối đa khoảng 70–80% mức đó.

## Cường độ của phép nhân ma trận {#intensity-of-a-matrix-multiplication}
Phép nhân ma trận $$C = AB$$ với $$A \in \mathbb{R}^{m \times k}$$, $$B \in \mathbb{R}^{k \times n}$$ ở định dạng 2 byte thực hiện $$2mkn$$ FLOP (mỗi số hạng gồm một phép nhân và một phép cộng). Trong trường hợp tốt nhất, mỗi ma trận chỉ được di chuyển một lần: $$2(mk + kn + mn)$$ byte. Với ma trận vuông $$n \times n$$:

$$
I = \frac{2n^3}{3 \cdot 2n^2} = \frac{n}{3},
$$

tức cường độ tăng theo $$n$$: nhân ma trận lớn là compute-bound. Các phép toán theo từng phần tử (elementwise) chỉ làm $$O(1)$$ FLOP cho mỗi phần tử dù kích thước lớn đến đâu, nên cường độ của chúng không tăng theo: $$1/6$$ với phép cộng, và chỉ vài FLOP mỗi byte với các hàm tốn nhiều phép tính hơn.

### Cường độ bị chặn bởi chiều nhỏ nhất {#only-as-intense-as-the-smallest-dimension}
Nếu các ma trận không vuông thì sao? Nhân một ma trận $$8 \times 4096$$ (8 token) với một ma trận trọng số $$4096 \times 4096$$. Gần như toàn bộ số byte là của trọng số, và mỗi trọng số chỉ được dùng cho 8 phép nhân-cộng, mỗi token một phép. Đó là 16 FLOP cho một số 2 byte, nên cường độ vào khoảng 8, dù hai trong ba chiều đều lớn. Phép nhân hai ma trận vuông với $$n = 4096$$ có cường độ $$4096/3 \approx 1365$$.

Với kích thước bất kỳ, rút gọn số 2 rồi chia cả tử và mẫu cho $$mkn$$:

$$
I = \frac{2mkn}{2(mk + kn + mn)} = \frac{mkn}{mk + kn + mn} = \frac{1}{\frac{1}{n} + \frac{1}{m} + \frac{1}{k}} .
$$

Tổng ở mẫu bị chi phối bởi số hạng lớn nhất là $$1/\min(m, k, n)$$, nên $$I < \min(m, k, n)$$. Trong ví dụ trên, $$1/8$$ lớn hơn nhiều so với hai số hạng $$1/4096$$, và $$I$$ ra ngay dưới 8. Ma trận vuông cho $$1/(3/n) = n/3$$. Nhưng chỉ cần một chiều nhỏ, phép nhân ma trận sẽ memory-bound, dù các chiều còn lại lớn đến đâu.

Trong một lớp Transformer, $$k$$ và $$n$$ là độ rộng của mô hình (hàng nghìn), còn $$m$$ là số token được xử lý cùng lúc. Với $$m = b$$ token và một ma trận trọng số $$d \times d$$:

$$
I = \frac{1}{\frac{1}{b} + \frac{2}{d}} = \frac{bd}{d + 2b} \approx b \quad (b \ll d) .
$$

Vậy cường độ gần bằng số token dùng chung các trọng số. Huấn luyện và prefill xử lý hàng nghìn token cùng lúc nên là compute-bound; còn decode mỗi chuỗi một token thì không (ví dụ 3 và 4).

<figure class="nb-fig">
<div class="nb-widget" data-widget="roofline" data-config='{"gpu":"a100","op":"matmul","size":4096}'></div>
<figcaption>Thử xem: roofline của A100 80GB (các giá trị đỉnh là xấp xỉ; nét đứt là trần FP32 khi không dùng Tensor Core). Phép nhân ma trận 4096 × 4096 (I ≈ 1365) nằm trên phần trần phẳng; thu nhỏ xuống n = 64 thì nó trượt xuống theo đường dốc băng thông. Hãy chọn phép cộng theo phần tử (I = 1/6) hoặc phép nhân ma trận × vector (I ≈ 1) trong các ví dụ bên dưới, và so sánh attention thông thường với FlashAttention ở cùng độ dài chuỗi.</figcaption>
</figure>

## Tính tay bốn kernel trên A100 {#four-kernels-on-an-a100-by-hand}
Tất cả chạy trên A100 80GB ở bf16 (2 byte mỗi số), $$\pi \approx 312$$ TFLOP/s, $$\beta \approx 2.0$$ TB/s.

**1. Cộng theo phần tử** $$c = a + b$$ với $$n = 10^8$$: $$F = 10^8$$, $$B = 3 \cdot 2 \cdot 10^8 = 6 \times 10^8$$ byte, nên $$I = 1/6$$. Thời gian bộ nhớ là 0.3 ms so với 0.3 µs cho phần tính, tức memory-bound tới 1000 lần (đây là ví dụ trong [[How a GPU Works]]); tốc độ đạt được là $$\beta I \approx 0.33$$ TFLOP/s.

**2. Nhân ma trận vuông**, $$n = 4096$$: $$F = 2 \cdot 4096^3 \approx 1.37 \times 10^{11}$$; $$B = 3 \cdot 2 \cdot 4096^2 \approx 1.01 \times 10^8$$ byte (100.7 MB); $$I = 4096/3 \approx 1365 > 156$$.
Thời gian tính $$\approx 0.44$$ ms so với thời gian bộ nhớ $$\approx 0.05$$ ms: compute-bound, đúng như mong đợi.

**3. Ma trận × vector** (một token đi qua ma trận trọng số $$4096 \times 4096$$, như khi decode với batch 1): $$F = 2 \cdot 4096^2 \approx 3.36 \times 10^7$$; riêng ma trận trọng số đã là $$2 \cdot 4096^2 \approx 3.36 \times 10^7$$ byte, nên $$I \approx 1$$.
Thời gian bộ nhớ $$\approx 16.8\ \mu\text{s}$$; thời gian tính $$\approx 0.11\ \mu\text{s}$$. GPU để không (idle) 99% thời gian.

**4. Gom batch để sửa ví dụ 3.** Khi $$b$$ token dùng chung một ma trận trọng số, $$F = 2b \cdot 4096^2$$ trong khi số byte gần như không đổi, nên $$I \approx b$$ (chính xác là $$bn/(n + 2b)$$ khi tính cả đầu vào và đầu ra, theo công thức ở trên). Đặt $$bn/(n+2b) = 156$$ ta được $$b \approx 170$$ token: đó đại khái là kích thước batch mà một server LLM cần để bước decode thoát khỏi giới hạn băng thông.

## Leo lên roofline {#climbing-the-roofline}
- [[FLOPs and Memory of a Transformer]]: các phép nhân ma trận khi huấn luyện có chiều batch × độ dài chuỗi lớn và nằm sát trần; đây là nguồn gốc của các con số "mức tận dụng FLOP của mô hình" (model FLOPs utilization, MFU).
- [[KV Cache]] và bước decode trong [[Language Models]]: mỗi token mới phải đọc toàn bộ trọng số cùng các key/value trong cache, nên thời gian cho mỗi token ≈ số byte / băng thông; gom batch giúp tăng cường độ.
- [[Quantization]] xuống int8/int4 giảm số byte mỗi trọng số đi một nửa hoặc ba phần tư, nhờ đó bước decode (vốn memory-bound) nhanh lên gần như tương ứng, dù phần tính toán không đổi.
- [[FlashAttention]] không giảm số FLOP của attention; nó tăng cường độ bằng cách giữ ma trận điểm $$n \times n$$ trong SRAM trên chip thay vì ghi ra HBM.
- Gộp kernel (kernel fusion, ví dụ `torch.compile`) ghép các phép toán theo phần tử như [[Activation Functions]] và [[Initialization and Normalization|Layer Normalization]] lại với nhau, để dữ liệu của chúng chỉ đi qua HBM một lần.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Cường độ số học của một phép nhân hai ma trận vuông $$64 \times 64$$ ở bf16 là bao nhiêu, và trên A100 nó đạt được tốc độ FLOP tối đa bao nhiêu?</summary>

$$I = n/3 \approx 21$$ FLOP mỗi byte ($$2 \cdot 64^3 = 524{,}288$$ FLOP trên $$3 \cdot 2 \cdot 64^2 = 24{,}576$$ byte). Con số này thấp hơn điểm gãy 156, nên phép tính memory-bound và đạt tối đa $$\beta I \approx 2.0 \times 10^{12} \times 21.3 \approx 43$$ TFLOP/s, khoảng 14% của đỉnh 312 TFLOP/s.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một phép nhân ma trận nhân vector $$1 \times 8192$$ với ma trận $$8192 \times 8192$$. Ma trận rất lớn, vậy tại sao kernel vẫn memory-bound?</summary>

Cường độ bằng $$1 / (1/m + 1/k + 1/n)$$, và số hạng ứng với chiều nhỏ nhất chiếm ưu thế, nên $$I < \min(m, k, n) = 1$$. Mỗi trọng số được nạp vào rồi chỉ dùng cho một phép nhân-cộng; tăng hai chiều còn lại chỉ làm số byte và số FLOP cùng tăng theo một tỉ lệ ([Cường độ bị chặn bởi chiều nhỏ nhất](#only-as-intense-as-the-smallest-dimension)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">H100 SXM có số FLOP/s bf16 gấp khoảng 3.2 lần A100. Một phép LayerNorm lớn, memory-bound, sẽ chạy nhanh hơn bao nhiêu trên H100?</summary>

Khoảng $$3.35 / 2.0 \approx 1.7$$ lần, đúng bằng tỉ lệ băng thông. Kernel memory-bound nằm trên đoạn dốc của roofline, nơi tốc độ đạt được là $$\beta I$$, nên hiệu năng tính toán đỉnh không góp mặt chút nào.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với $$d = 4096$$, cần khoảng bao nhiêu token $$b$$ dùng chung mỗi trọng số thì bước decode trên H100 SXM (điểm gãy khoảng 295) mới thôi bị giới hạn bởi băng thông?</summary>

Giải $$bd/(d + 2b) = 295$$: $$4096\,b = 295 \cdot 4096 + 590\,b$$, nên $$b \approx 1{,}208{,}000 / 3506 \approx 345$$ token, gần gấp đôi con số 170 mà A100 cần. Điểm gãy quyết định batch mà một GPU cần: trên Rubin, nơi điểm gãy ở bf16 chỉ gần 210, khoảng 230 token là đủ.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trọng số trong ví dụ 3 (một token đi qua trọng số $$4096 \times 4096$$) được lưu ở int4 thay vì bf16. Cường độ và thời gian chạy thay đổi thế nào?</summary>

Số FLOP vẫn là $$2 \cdot 4096^2$$ nhưng mỗi trọng số chỉ còn 0.5 byte, nên $$I \approx 4$$ FLOP mỗi byte. Con số này vẫn thấp xa điểm gãy, nên kernel vẫn memory-bound, và thời gian giảm theo số byte, từ khoảng 16.8 µs xuống khoảng 4.2 µs.

</details>

## Tìm hiểu thêm {#learn-more}
- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): bức tranh compute-bound / memory-bound / overhead-bound, kèm ví dụ bằng PyTorch.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): chương mở đầu về roofline (cường độ số học của phép nhân ma trận, roofline cho truyền thông).
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): các bài giảng về GPU và kernel, cùng các bài tập tính toán tài nguyên.
- Williams, Waterman and Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures" (2009): bài báo gốc về roofline.
