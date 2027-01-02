---
title: Arithmetic Intensity and the Roofline Model
subtitle: "Cường độ số học và mô hình Roofline"
updated: 2027-01-02
order: 3
tags: [hardware, performance]
aliases: [Roofline Model, Arithmetic Intensity]
---
> **Vì sao quan trọng?** Mọi kernel (chương trình chạy trên GPU) đều bị giới hạn bởi một trong hai thứ: tốc độ chip làm phép tính, hoặc tốc độ chip lấy dữ liệu từ bộ nhớ. Một con số cho bạn biết kernel thuộc loại nào ngay cả trước khi chạy: số phép tính dấu phẩy động (FLOP) mà kernel làm trên mỗi byte nó di chuyển, gọi là *cường độ số học* (arithmetic intensity). Nó giải thích vì sao các phép nhân ma trận lớn đạt 70–80% tốc độ đỉnh của chip, trong khi LayerNorm, hay một LLM mỗi lúc chỉ viết cho một người dùng, chỉ đạt khoảng 1%. Nó cũng cho biết cần đổi gì để chạy nhanh hơn: xử lý nhiều đầu vào cùng lúc (batch lớn hơn), ghép vài kernel thành một (fusion), hay lưu các con số bằng ít bit hơn (lượng tử hóa).

**Cần biết trước:** [[How a GPU Works]] · [[Memory Hierarchy and Bandwidth]] · [[Matrix Multiplication]] · [[Floating-Point Numbers]]<br>**Đọc tiếp:** [[Kernels and Compilers]] · [[FLOPs and Memory of a Transformer]] · [[FlashAttention]] · [[KV Cache]] · [[Comparing GPUs]]
{: .nb-path}

## Đầu bếp và người phục vụ {#the-chef-and-the-waiter}
Hãy hình dung một căn bếp. Đầu bếp (phần tính toán) thái được 300 củ rau mỗi phút, nhưng chỉ có một người phục vụ (băng thông bộ nhớ) mang vào được 2 thùng rau mỗi phút. Nếu mỗi thùng chỉ cần thái một chút, đầu bếp sẽ đứng chờ thùng tiếp theo: bạn đang bị **giới hạn bởi bộ nhớ (memory-bound)**. Nếu mỗi thùng cần rất nhiều công, người phục vụ theo kịp và chính đầu bếp mới là nút thắt: bạn đang bị **giới hạn bởi tính toán (compute-bound)**. Điều quyết định là *lượng việc trên mỗi thùng*. Đầu bếp làm kịp $$300 / 2 = 150$$ củ mỗi thùng; ít hơn thì anh ta phải chờ, nhiều hơn thì các thùng dồn lại. Lượng việc trên mỗi thùng tương ứng với số FLOP trên mỗi byte, tức cường độ số học.

## Cường độ số học {#arithmetic-intensity}
Với một kernel thực hiện $$F$$ phép toán dấu phẩy động và di chuyển $$B$$ byte giữa HBM (bộ nhớ chính của GPU) và chip, cường độ số học là

$$
I = \frac{F}{B} \quad \text{(FLOPs per byte)}.
$$

**Đếm đúng loại byte.** $$B$$ chỉ tính lưu lượng tới tầng bộ nhớ đang là nút thắt, thường là HBM. Một con số được nạp một lần từ HBM rồi được dùng 100 lần từ cache hay shared memory (các bộ nhớ nhỏ và nhanh trên chip) chỉ tính một lần. Tiling, tức tính phép nhân ma trận theo từng mảnh vuông vừa với shared memory, làm tăng cường độ đúng theo cách này.

## Công thức roofline {#the-roofline-formula}
Một bộ xử lý có hai giới hạn: năng lực tính toán đỉnh $$\pi$$, số FLOP nhiều nhất nó làm được mỗi giây (ở đây là một cái tên, không phải số 3.14), và băng thông bộ nhớ $$\beta$$, số byte mà bộ nhớ cung cấp mỗi giây. Một A100, GPU ví dụ trong hai ghi chú trước, có khoảng $$\pi = 312$$ TFLOP/s ($$312 \times 10^{12}$$ FLOP mỗi giây) ở định dạng 2 byte bf16 và $$\beta = 2.0$$ TB/s. Giao cho nó một kernel làm $$F = 10^{11}$$ FLOP và di chuyển $$B = 10^9$$ byte:

- Phần tính cần ít nhất $$F/\pi = 10^{11} / (312 \times 10^{12}) \approx 0.32$$ ms.
- Phần dữ liệu cần ít nhất $$B/\beta = 10^9 / (2.0 \times 10^{12}) = 0.5$$ ms.

GPU làm cả hai việc cùng lúc: trong khi một số thread tính toán, các thread khác chờ dữ liệu của mình. Vì vậy thời gian xấp xỉ bằng việc lâu hơn trong hai việc, 0.5 ms, chứ không phải tổng của chúng. Phần dữ liệu lâu hơn, nên kernel này là memory-bound. Làm $$10^{11}$$ FLOP trong 0.5 ms tức là đạt 200 TFLOP/s, thấp hơn mức 312 mà chip có thể làm.

Cường độ số học cho ngay cùng tốc độ đó. Kernel này làm $$I = 10^{11}/10^9 = 100$$ FLOP mỗi byte, và mỗi giây có $$2.0 \times 10^{12}$$ byte đến nơi, nên nó làm $$2.0 \times 10^{12} \times 100 = 200 \times 10^{12}$$ FLOP mỗi giây. Nếu cường độ cao hơn, kernel sẽ nhanh hơn, cho tới khi chạm mức đỉnh 312.

Tổng quát, gọi $$T$$ là thời gian chạy của kernel:

$$
T \approx \max\!\left(\frac{F}{\pi}, \frac{B}{\beta}\right), \qquad \text{attainable FLOP/s} = \frac{F}{T} = \min(\pi,\ \beta \cdot I).
$$

Hãy vẽ tốc độ này theo $$I$$, với thang log trên cả hai trục. Khi $$I$$ nhỏ, tốc độ là $$\beta I$$: cường độ gấp đôi cho tốc độ gấp đôi, tức một đường dốc, và băng thông càng lớn thì đường càng nằm cao. Khi $$I$$ lớn, tốc độ giữ nguyên ở $$\pi$$, một đường nằm ngang, mà ta gọi là trần. Ghép lại, chúng trông như mép một mái nhà, vì thế có tên **roofline** ("đường mái nhà"). Hai đường gặp nhau ở chỗ $$\beta I = \pi$$, tức tại **điểm gãy (ridge point)** $$I^\star = \pi / \beta$$. Kernel có $$I < I^\star$$ là memory-bound; kernel có $$I > I^\star$$ là compute-bound.

Hình 1 cho thấy chỗ gãy đó qua một phép đo. Kernel đọc mỗi phần tử của một tensor một lần, nhân nó với 2 đúng số lần ghi ở `repeat`, rồi ghi ra một lần. Các phép nhân lặp lại diễn ra trong register, nên mỗi phép thêm vào chỉ tăng số FLOP mà không tăng số byte, và cường độ tăng tỉ lệ với `repeat`.

<figure class="nb-fig">
<img src="/assets/img/notebook/roofline-model-measured-roofline.png" alt="Ba khung đồ thị log-log theo số lần lặp từ 1 đến 256: thời gian chạy tính bằng micro giây gần như không đổi quanh 100 cho tới 32 lần lặp rồi tăng vọt; số teraflop đạt được tăng tuyến tính về phía đường đỉnh màu xanh lá gần 10; băng thông bộ nhớ đạt được giữ nguyên rồi giảm sau 32 lần lặp." width="680" loading="lazy">
<figcaption>Hình 1. Roofline đo trên một GPU. Cho tới khoảng 32 lần lặp, thời gian chạy (trái) không đổi: kernel đang memory-bound, và các phép nhân thêm vào không tốn thời gian, vì chúng được làm trong lúc chip đằng nào cũng phải chờ dữ liệu. Nhờ vậy số FLOP/s đạt được tăng lên (giữa), còn băng thông giữ nguyên ngay dưới đường đỉnh (phải; giá trị tính bằng TB/s, dù nhãn gốc ghi GB). Qua điểm gãy, kernel là compute-bound: FLOP/s đi ngang ngay dưới đường đỉnh, thời gian chạy tăng theo lượng việc, và băng thông mà nó dùng giảm xuống.
<span class="nb-credit">Nguồn: Horace He (2022), <a href="https://horace.io/brrr_intro.html">Making Deep Learning Go Brrrr From First Principles</a>.</span></figcaption>
</figure>

### Điểm gãy của A100 {#the-ridge-point-of-an-a100}
Với A100 80GB nhân các ma trận [[Floating-Point Numbers|bf16]] trên [[How a GPU Works#Tensor Cores|Tensor Core]], những đơn vị làm riêng cho việc này, $$\pi \approx 312$$ TFLOP/s và $$\beta \approx 2.0$$ TB/s, nên

$$
I^\star \approx \frac{312 \times 10^{12}}{2.0 \times 10^{12}} \approx 156 \text{ FLOPs/byte}.
$$

Muốn dùng hết sức Tensor Core, một kernel phải làm khoảng 156 FLOP cho mỗi byte nó đọc hoặc ghi. Trên H100 (bản SXM), thế hệ kế tiếp, khoảng 989 TFLOP/s và 3.35 TB/s cho điểm gãy gần 295: năng lực tính toán tăng 3.2 lần còn băng thông chỉ tăng 1.7 lần. Ở bf16, hai thế hệ sau đó lại đi theo chiều ngược lại, với khoảng 280 trên B200 và 210 trên Rubin ([[Comparing GPUs]] có các con số của chúng).

**Có hai trần.** Phép tính 32 bit (FP32) trên các core thông thường có trần thấp hơn nhiều, khoảng 19.5 TFLOP/s trên A100, so với bf16 trên Tensor Core là 312 TFLOP/s. Vì vậy một phép nhân ma trận lỡ chạy bằng FP32 thuần có thể chậm hơn tới $$312 / 19.5 = 16$$ lần. PyTorch cũng có thể chạy phép nhân ma trận FP32 trên Tensor Core ở một định dạng rút gọn là TF32, nếu bạn cho phép; khi đó khoảng cách nhỏ hơn.

**Kernel thật luôn nằm dưới trần.** Giá trị đỉnh giả định rằng mọi đơn vị đều bận ở mọi chu kỳ xung nhịp. [[How a GPU Works#Tensor Cores|Tensor Core]] nhân những tile nhỏ có kích thước cố định, nên ma trận có chiều không chia hết cho 8 hay 16 sẽ để vài tile trống một phần, còn ma trận nhỏ thì không đủ việc cho mọi đơn vị. Ngay cả những phép nhân ma trận lớn, kích thước đẹp cũng thường chỉ đạt khoảng 70–80% mức đỉnh.

## Cường độ của phép nhân ma trận {#intensity-of-a-matrix-multiplication}
Phép nhân ma trận $$C = AB$$ với $$A \in \mathbb{R}^{m \times k}$$, $$B \in \mathbb{R}^{k \times n}$$ ở định dạng 2 byte thực hiện $$2mkn$$ FLOP (mỗi số hạng gồm một phép nhân và một phép cộng). Trong trường hợp tốt nhất, mỗi ma trận trong ba ma trận chỉ được di chuyển một lần: $$2(mk + kn + mn)$$ byte, tức 2 byte cho mỗi phần tử của $$A$$, $$B$$ và $$C$$. Với ma trận vuông $$n \times n$$:

$$
I = \frac{2n^3}{3 \cdot 2n^2} = \frac{n}{3},
$$

tức cường độ tăng theo $$n$$: kích thước gấp đôi thì số FLOP gấp 8 lần nhưng số byte chỉ gấp 4 lần. Trên A100, một phép nhân ma trận vuông có thể là compute-bound khi $$n/3 > 156$$, tức với $$n$$ trên khoảng 470. Các phép toán theo từng phần tử làm cùng một số ít FLOP cho mỗi phần tử, dù tensor lớn đến đâu, nên cường độ của chúng không tăng. Phép cộng $$c = a + b$$ làm 1 FLOP cho ba số 2 byte được di chuyển, tức cường độ $$1/6$$. Những hàm cần nhiều phép tính hơn cho mỗi phần tử cũng chỉ đạt vài FLOP mỗi byte.

### Cường độ bị chặn bởi chiều nhỏ nhất {#only-as-intense-as-the-smallest-dimension}
Nếu các ma trận không vuông thì sao? Nhân một ma trận $$8 \times 4096$$ (8 token) với một ma trận trọng số $$4096 \times 4096$$. Gần như toàn bộ số byte là của trọng số, và mỗi trọng số chỉ được dùng cho 8 phép nhân-cộng, mỗi token một phép. Đó là 16 FLOP cho một số 2 byte, nên cường độ vào khoảng $$16 / 2 = 8$$, dù hai trong ba chiều đều là 4096. Phép nhân hai ma trận vuông với $$n = 4096$$ có cường độ $$4096/3 \approx 1365$$.

Với kích thước bất kỳ, rút gọn số 2 rồi chia cả tử và mẫu cho $$mkn$$:

$$
I = \frac{2mkn}{2(mk + kn + mn)} = \frac{mkn}{mk + kn + mn} = \frac{1}{\frac{1}{n} + \frac{1}{m} + \frac{1}{k}} .
$$

Số hạng lớn nhất trong ba số hạng ở mẫu ứng với chiều nhỏ nhất: nó là $$1/\min(m, k, n)$$. Cả tổng lớn hơn riêng số hạng này, nên $$I < \min(m, k, n)$$. Trong ví dụ trên, $$1/8 = 0.125$$ lớn hơn nhiều so với hai số hạng $$1/4096 \approx 0.00024$$, và $$I$$ ra 7.97. Ma trận vuông cho $$1/(3/n) = n/3$$, như trước. Vậy chỉ cần một chiều nhỏ hơn điểm gãy, tức 156 trên A100, thì phép nhân ma trận sẽ memory-bound, dù các chiều còn lại lớn đến đâu.

Trong một lớp Transformer, $$k$$ và $$n$$ là độ rộng của mô hình (hàng nghìn), còn $$m$$ là số token được xử lý cùng lúc. Thay $$m = b$$ token và $$k = n = d$$, tức một ma trận trọng số $$d \times d$$, vào công thức:

$$
I = \frac{1}{\frac{1}{b} + \frac{2}{d}} = \frac{bd}{d + 2b} \approx b \quad (b \ll d) .
$$

Ở đây $$b \ll d$$ nghĩa là $$b$$ nhỏ hơn $$d$$ nhiều. Vậy cường độ gần bằng số token dùng chung các trọng số. Huấn luyện xử lý hàng nghìn token cùng lúc, và prefill, lượt đầu tiên LLM đọc toàn bộ prompt, cũng vậy; cả hai đều compute-bound. Còn decode, tức bước sinh câu trả lời sau đó, mỗi lần một token cho mỗi chuỗi, thì không (ví dụ 3 và 4 bên dưới).

<figure class="nb-fig">
<div class="nb-widget" data-widget="roofline" data-config='{"gpu":"a100","op":"matmul","size":4096}'></div>
<figcaption>Thử xem: roofline của A100 80GB (các giá trị đỉnh là xấp xỉ; nét đứt là trần FP32 khi không dùng Tensor Core). Phép nhân ma trận 4096 × 4096 (I ≈ 1365) nằm trên phần trần phẳng; thu nhỏ xuống n = 64 thì nó trượt xuống theo đường dốc băng thông. Hãy chọn phép cộng theo phần tử (I = 1/6) hoặc phép nhân ma trận × vector (I ≈ 1) trong các ví dụ bên dưới, và so sánh attention thông thường, vốn ghi bảng điểm ra HBM, với FlashAttention, vốn không ghi, ở cùng độ dài chuỗi.</figcaption>
</figure>

## Tính tay bốn kernel trên A100 {#four-kernels-on-an-a100-by-hand}
Tất cả chạy trên A100 80GB ở bf16 (2 byte mỗi số), $$\pi \approx 312$$ TFLOP/s, $$\beta \approx 2.0$$ TB/s.

**1. Cộng theo phần tử** $$c = a + b$$ với $$n = 10^8$$: $$F = 10^8$$, $$B = 3 \cdot 2 \cdot 10^8 = 6 \times 10^8$$ byte, nên $$I = 1/6$$. Thời gian bộ nhớ là 0.3 ms so với khoảng 5 µs cho phần tính trên các nhân FP32 thông thường (19.5 TFLOP/s; Tensor Core chỉ nhân ma trận), tức memory-bound khoảng 60 lần (đây là ví dụ trong [[How a GPU Works]]); tốc độ đạt được là $$\beta I \approx 0.33$$ TFLOP/s.

**2. Nhân ma trận vuông**, $$n = 4096$$: $$F = 2 \cdot 4096^3 \approx 1.37 \times 10^{11}$$; $$B = 3 \cdot 2 \cdot 4096^2 \approx 1.01 \times 10^8$$ byte (100.7 MB); $$I = 4096/3 \approx 1365 > 156$$.
Phần tính cần $$F/\pi \approx 0.44$$ ms còn phần dữ liệu cần $$B/\beta \approx 0.05$$ ms: kernel là compute-bound, đúng như cường độ nằm trên điểm gãy 156 cho biết.

**3. Ma trận × vector** (một token đi qua ma trận trọng số $$4096 \times 4096$$, như khi LLM decode cho một người dùng duy nhất): $$F = 2 \cdot 4096^2 \approx 3.36 \times 10^7$$; riêng ma trận trọng số đã là $$2 \cdot 4096^2 \approx 3.36 \times 10^7$$ byte, nên $$I \approx 1$$.
Phần dữ liệu cần $$\approx 16.8\ \mu\text{s}$$, phần tính $$\approx 0.11\ \mu\text{s}$$. Tensor Core ngồi không (idle) 99% thời gian.

**4. Gom batch để sửa ví dụ 3.** Khi $$b$$ token dùng chung một ma trận trọng số, $$F = 2b \cdot 4096^2$$ trong khi số byte gần như không đổi, nên $$I \approx b$$. Nếu tính cả đầu vào và đầu ra, công thức ở trên cho chính xác $$bn/(n + 2b)$$ với $$n = 4096$$. Đặt $$bn/(n+2b) = 156$$ ta được $$b \approx 170$$ token. Vậy một server LLM phải decode cho khoảng 170 chuỗi cùng lúc thì các phép nhân ma trận này mới thôi memory-bound.

## Leo lên roofline {#climbing-the-roofline}
Các ghi chú tiếp theo còn dùng roofline nhiều lần. Đây là chỗ của từng ghi chú:
- [[FLOPs and Memory of a Transformer]]: khi huấn luyện, số token trong mỗi phép nhân ma trận bằng kích thước batch nhân độ dài chuỗi, thường là hàng nghìn, nên các phép nhân này nằm ở phần trần nằm ngang. "Mức tận dụng FLOP của mô hình" (model FLOPs utilization, MFU) cho biết một lần huấn luyện thực sự đạt được bao nhiêu phần của tốc độ đỉnh.
- [[KV Cache]] và bước decode trong [[Language Models]]: mỗi token mới phải đọc toàn bộ trọng số cùng các key và value đã lưu của những token trước, nên thời gian cho mỗi token xấp xỉ bằng số byte đó chia cho băng thông. Gom batch giúp tăng cường độ, như ở ví dụ 4.
- [[Quantization]] xuống số nguyên 8 bit hoặc 4 bit (int8, int4) giảm 2 byte mỗi trọng số đi một nửa hoặc ba phần tư. Bước decode, vốn memory-bound, nhờ đó nhanh lên gần 2 hoặc 4 lần, dù số FLOP không đổi.
- [[FlashAttention]] không giảm số FLOP của attention; nó tăng cường độ. Với một chuỗi $$n$$ token, attention tính một bảng điểm $$n \times n$$; FlashAttention tính bảng này theo từng mảnh nằm gọn trong bộ nhớ nhanh trên chip (SRAM) và không bao giờ ghi cả bảng ra HBM.
- Gộp kernel (kernel fusion, chẳng hạn do `torch.compile` của PyTorch làm) ghép các phép toán theo phần tử như [[Activation Functions]] và [[Initialization and Normalization|Layer Normalization]] thành một kernel. Khi đó dữ liệu của chúng chỉ được đọc từ HBM và ghi trở lại một lần, chứ không phải mỗi phép toán một lần.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Cường độ số học của một phép nhân hai ma trận vuông $$64 \times 64$$ ở bf16 là bao nhiêu, và trên A100 nó đạt được tốc độ FLOP tối đa bao nhiêu?</summary>

$$I = n/3 \approx 21$$ FLOP mỗi byte ($$2 \cdot 64^3 = 524{,}288$$ FLOP trên $$3 \cdot 2 \cdot 64^2 = 24{,}576$$ byte). Con số này thấp hơn điểm gãy 156, nên phép tính memory-bound và đạt tối đa $$\beta I \approx 2.0 \times 10^{12} \times 21.3 \approx 43$$ TFLOP/s, khoảng 14% của đỉnh 312 TFLOP/s.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một phép nhân ma trận nhân vector $$1 \times 8192$$ với ma trận $$8192 \times 8192$$. Ma trận rất lớn, vậy tại sao kernel vẫn memory-bound?</summary>

Cường độ bằng $$1 / (1/m + 1/k + 1/n)$$, ở đây với $$m = 1$$ và $$k = n = 8192$$. Tổng này lớn hơn số hạng $$1/m = 1$$ của nó, nên $$I < \min(m, k, n) = 1$$. Mỗi trọng số được nạp vào rồi chỉ dùng cho một phép nhân-cộng; tăng hai chiều còn lại chỉ làm số byte và số FLOP cùng tăng theo một tỉ lệ ([Cường độ bị chặn bởi chiều nhỏ nhất](#only-as-intense-as-the-smallest-dimension)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">H100 SXM có số FLOP/s bf16 gấp khoảng 3.2 lần A100. Một phép LayerNorm lớn, memory-bound, sẽ chạy nhanh hơn bao nhiêu trên H100?</summary>

Khoảng $$3.35 / 2.0 \approx 1.7$$ lần, đúng bằng tỉ lệ hai băng thông (3.35 TB/s và 2.0 TB/s). Kernel memory-bound nằm trên đoạn dốc của roofline, nơi tốc độ đạt được là $$\beta I$$, nên hiệu năng tính toán đỉnh không góp mặt chút nào.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với ma trận trọng số $$d \times d$$ và $$d = 4096$$, cần khoảng bao nhiêu token $$b$$ dùng chung các trọng số thì bước decode trên H100 SXM (điểm gãy khoảng 295) mới thôi memory-bound?</summary>

Cường độ bằng $$bd/(d + 2b)$$. Đặt $$bd/(d + 2b) = 295$$ rồi nhân với $$d + 2b$$: $$4096\,b = 295 \cdot 4096 + 590\,b$$, nên $$b \approx 1{,}208{,}000 / 3506 \approx 345$$ token, gần gấp đôi con số 170 mà A100 cần. Điểm gãy quyết định batch mà một GPU cần: trên Rubin, hai thế hệ sau H100, nơi điểm gãy ở bf16 chỉ gần 210, khoảng 230 token là đủ.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trọng số trong ví dụ 3 (một token đi qua trọng số $$4096 \times 4096$$) được lưu ở int4 (4 bit mỗi số) thay vì bf16. Cường độ và thời gian chạy thay đổi thế nào?</summary>

Số FLOP vẫn là $$2 \cdot 4096^2$$ nhưng mỗi trọng số giảm từ 2 byte xuống nửa byte, nên 2 FLOP cho mỗi trọng số giờ cho $$I \approx 4$$ FLOP mỗi byte. Con số này vẫn thấp xa điểm gãy, nên kernel vẫn memory-bound, và thời gian giảm theo số byte, từ khoảng 16.8 µs xuống khoảng 4.2 µs.

</details>

## Tìm hiểu thêm {#learn-more}
- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): bức tranh compute-bound / memory-bound / overhead-bound, kèm ví dụ bằng PyTorch.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): chương mở đầu về roofline (cường độ số học của phép nhân ma trận, roofline cho truyền thông).
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): các bài giảng về GPU và kernel, cùng các bài tập tính toán tài nguyên.
- Williams, Waterman and Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures" (2009): bài báo gốc về roofline.
