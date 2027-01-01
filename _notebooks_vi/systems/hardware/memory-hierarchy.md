---
title: Memory Hierarchy and Bandwidth
subtitle: "Phân cấp bộ nhớ và băng thông"
updated: 2027-01-01
order: 2
tags: [hardware, memory]
aliases: [HBM, SRAM, Memory Bandwidth]
---

> **Vì sao quan trọng?** Trên GPU hiện đại, việc di chuyển một con số thường tốn thời gian hơn nhiều so với việc tính toán với nó. Bộ nhớ được chia thành nhiều tầng, từ rất nhỏ mà rất nhanh (register, SRAM trên chip) đến rất lớn mà chậm (HBM, rồi bộ nhớ của CPU). Code ML chạy nhanh giữ dữ liệu ở các tầng nhanh nhiều nhất có thể. Điều này giải thích tiling, gộp kernel (kernel fusion), [[FlashAttention]], vì sao tốc độ decode của LLM do băng thông HBM quyết định, và vì sao việc phục vụ (serving) LLM bị giới hạn bởi kích thước [[KV Cache]].

**Cần biết trước:** [[How a GPU Works]] · [[Floating-Point Numbers]]<br>**Đọc tiếp:** [[Arithmetic Intensity and the Roofline Model]] · [[Kernels and Compilers]] · [[FlashAttention]] · [[KV Cache]]
{: .nb-path}

## Mô hình 7B "nói" nhanh được đến đâu? {#how-fast-can-a-7b-model-talk}

Hãy bắt đầu bằng một câu hỏi chẳng liên quan gì đến FLOP. Một mô hình ngôn ngữ 7 tỷ tham số được chạy ở [[Floating-Point Numbers|bf16]] trên một A100 80GB, mỗi lúc trả lời một người dùng. Nó sinh được tối đa bao nhiêu token mỗi giây?

Để sinh một token, mô hình chạy một lượt forward. Mỗi ma trận trọng số đều nhân với vector của token hiện tại, nên toàn bộ $$7 \times 10^9$$ trọng số phải đi từ bộ nhớ GPU tới các đơn vị tính toán một lần cho mỗi token. Ở bf16, lượng dữ liệu đó là

$$
7 \times 10^9 \times 2 \text{ bytes} = 14 \text{ GB per token}.
$$

Bộ nhớ chính của A100 (HBM) cung cấp khoảng 2.0 TB/s. Vậy chỉ riêng việc đọc trọng số đã mất

$$
\frac{14 \times 10^9 \text{ B}}{2.0 \times 10^{12} \text{ B/s}} = 7 \text{ ms},
$$

tức tốc độ sinh bị chặn ở khoảng $$1 / 7\ \text{ms} \approx 140$$ token mỗi giây. So với đó, phần tính toán rất nhỏ: khoảng $$2 \times 7 \times 10^9 = 1.4 \times 10^{10}$$ FLOP mỗi token, Tensor Core (khoảng 312 TFLOP/s ở bf16) làm xong trong 0.045 ms. GPU dành hơn 99% thời gian của mỗi bước chỉ để chờ dữ liệu.

Thay đổi phần tính toán không làm thay đổi kết quả này. Một GPU tính FLOP nhanh gấp đôi vẫn chỉ cho 140 token/s. Một GPU có băng thông cao hơn thì giúp ngay (H100 SXM với khoảng 3.35 TB/s đọc 14 GB trong khoảng 4.2 ms, tức chừng 240 token/s). Lưu trọng số bằng 4 bit ([[Quantization|int4]], 3.5 GB) thì thời gian đọc giảm còn khoảng 1.75 ms. Bài này nói về cơ chế đứng sau phép tính đó: dữ liệu nằm ở đâu trên GPU, mỗi nơi nhanh đến mức nào, và người ta viết kernel ra sao để đọc bộ nhớ chậm càng ít càng tốt.

## Các tầng bộ nhớ trên GPU {#the-levels-of-memory-on-a-gpu}

Một con số mà Tensor Core dùng có thể đến từ năm nơi. Càng gần các core thì càng nhỏ và càng nhanh. Dưới đây là số liệu xấp xỉ cho NVIDIA A100 80GB (SXM), giống như trong [[How a GPU Works]]:

<figure class="nb-fig">
<svg viewBox="0 0 640 260" width="640" role="img" aria-label="Kim tự tháp bộ nhớ của A100: register, shared memory, L2, HBM, bộ nhớ host, kèm dung lượng và băng thông">
<text class="ts" x="10" y="18">dung lượng (A100 80GB, xấp xỉ)</text>
<text class="ts" x="630" y="18" text-anchor="end">băng thông / ghi chú</text>
<polygon class="f2" fill-opacity="0.75" points="290.0,30 350.0,30 375.7,66 264.3,66"/>
<text class="t tc" x="320" y="53">register</text>
<text class="ts" x="10" y="53">256 KB / SM, tổng ≈27 MB</text>
<text class="ts" x="630" y="53" text-anchor="end">riêng cho một thread</text>
<polygon class="f2" fill-opacity="0.5" points="261.4,70 378.6,70 404.3,106 235.7,106"/>
<text class="t tc" x="320" y="93">shared mem / L1</text>
<text class="ts" x="10" y="93">≤192 KB / SM, tổng ≈20 MB</text>
<text class="ts" x="630" y="93" text-anchor="end">tổng ≈19 TB/s</text>
<polygon class="f3" fill-opacity="0.4" points="232.9,110 407.1,110 432.9,146 207.1,146"/>
<text class="t tc" x="320" y="133">L2 cache</text>
<text class="ts" x="10" y="133">40 MB</text>
<text class="ts" x="630" y="133" text-anchor="end">mọi SM dùng chung</text>
<polygon class="f1" fill-opacity="0.4" points="204.3,150 435.7,150 461.4,186 178.6,186"/>
<text class="t tc" x="320" y="173">HBM2e</text>
<text class="ts" x="10" y="173">80 GB</text>
<text class="ts" x="630" y="173" text-anchor="end">≈2.0 TB/s</text>
<polygon class="fm" fill-opacity="1" points="175.7,190 464.3,190 490.0,226 150.0,226"/>
<text class="t tc" x="320" y="213">CPU DRAM (host)</text>
<text class="ts" x="10" y="213">trăm GB – vài TB</text>
<text class="ts" x="630" y="213" text-anchor="end">≈32 GB/s (PCIe 4.0)</text>
<text class="ts tc" x="320" y="246">càng xuống dưới: càng lớn, càng chậm, càng xa core</text>
</svg>
<figcaption>Hình 1. Phân cấp bộ nhớ của A100 80GB (xấp xỉ). Register và shared memory là SRAM nằm trên chip, bên trong từng SM (A100 có 108 SM); con số 19 TB/s là tổng băng thông shared memory của mọi SM. Từ SRAM xuống HBM, băng thông giảm khoảng 10 lần; từ HBM xuống bộ nhớ host qua PCIe, giảm thêm khoảng 60 lần nữa.</figcaption>
</figure>

- **Register (thanh ghi).** 256 KB mỗi SM, tổng khoảng 27 MB trên 108 SM. Mỗi thread sở hữu từ vài chục đến vài trăm register 32 bit. Toán hạng của các phép tính lấy từ đây; truy cập gần như không tốn gì.
- **Shared memory / L1.** Tới 192 KB SRAM mỗi SM, chia giữa cache L1 do phần cứng quản lý và *shared memory*, một vùng nháp mà lập trình viên tự nạp dữ liệu vào và mọi thread trong cùng block đều đọc được. Mỗi SM lấy được 128 byte mỗi chu kỳ xung nhịp từ đây; với 108 SM ở khoảng 1.41 GHz, ta có $$128 \times 108 \times 1.41 \times 10^9 \approx 19.5$$ TB/s, chính là con số "19 TB/s" được nêu trong bài báo [[FlashAttention]].
- **L2 cache.** 40 MB trên chip, mọi SM dùng chung. Nó giữ dữ liệu cho các lần đọc lặp lại: nếu hai SM cần cùng một tile của ma trận, SM thứ hai thường tìm thấy tile đó ở đây.
- **HBM (high-bandwidth memory, bộ nhớ băng thông cao).** 80 GB DRAM xếp chồng, đặt cùng gói với chip, tốc độ khoảng 2.0 TB/s. Đây là nơi chứa trọng số, activation, gradient, trạng thái optimizer và [[KV Cache]]. Khi gặp lỗi hết bộ nhớ (out-of-memory), "bộ nhớ GPU" chính là HBM.
- **Bộ nhớ host.** DRAM của CPU, truy cập qua PCIe 4.0 với khoảng 32 GB/s mỗi chiều cho một đường x16. Dung lượng lớn nhưng chậm hơn HBM khoảng 60 lần: chép 14 GB trọng số từ host mất khoảng 0.44 s, quá lâu so với một bước decode 7 ms.

Khi có nhiều GPU, còn hai đường kết nối nữa đáng quan tâm. Các GPU trong một server trao đổi dữ liệu qua NVLink (tổng cộng khoảng 600 GB/s cho mỗi A100), còn các server trao đổi với nhau qua mạng như InfiniBand, còn chậm hơn nữa. Hai đường này quyết định cách làm [[Data Parallelism]], [[Tensor and Pipeline Parallelism]] và [[Collective Communication]].

**Sao không làm toàn bộ bằng SRAM?** SRAM lưu một bit bằng sáu transistor và nằm ngay cạnh mạch logic, nên rất nhanh nhưng tốn nhiều diện tích chip cho mỗi byte. DRAM lưu một bit dưới dạng điện tích trong một tụ điện, nên mật độ lưu trữ cao nhưng truy cập chậm, và nằm ngoài chip. Diện tích chip có hạn, nên các tầng nhanh chỉ tính bằng megabyte, còn các tầng lớn tính bằng gigabyte. Mỗi tầng là một sự thỏa hiệp giữa dung lượng và tốc độ, và đó là lý do có nhiều tầng đến vậy.

<figure class="nb-fig">
<div class="nb-widget" data-widget="data-movement" data-config='{"bytes":14000000000,"latency":true}'></div>
<figcaption>Thử xem: thời gian chuyển cùng một lượng byte ở mỗi tầng, tính bằng độ trễ cố định cộng số byte chia cho băng thông, trên trục thời gian log (A100 80GB, số liệu gần đúng; độ trễ là các số tròn giả định). 14 GB trọng số bf16 của một mô hình 7B mất 7 ms khi đọc từ HBM và khoảng 0.44 s khi chép từ bộ nhớ host qua PCIe. Chọn tile 32 KB thì ở mọi tầng độ trễ lại chiếm phần lớn; bỏ chọn độ trễ để chỉ xem phần băng thông. Băng thông thanh ghi chỉ tính toán hạng của các đơn vị FP32 nên là cận dưới, và thanh mờ đánh dấu lượng dữ liệu lớn hơn sức chứa của tầng đó.</figcaption>
</figure>

## Băng thông và độ trễ là hai giới hạn khác nhau {#bandwidth-and-latency-are-different-limits}

Có hai con số mô tả một bộ nhớ, và chúng gây chậm theo hai kiểu khác nhau.

- **Độ trễ (latency)** là thời gian một yêu cầu phải chờ cho tới byte đầu tiên. Một lần đọc từ HBM mất vài trăm chu kỳ xung nhịp.
- **Băng thông (bandwidth)** là số byte đến nơi mỗi giây khi các yêu cầu được gửi tới liên tục.

Hình ảnh quen thuộc là đường cao tốc: độ trễ là thời gian lái xe hết quãng đường, băng thông là số xe đi qua một điểm mỗi giờ. Thêm làn đường không làm chuyến đi ngắn lại, và chuyến đi ngắn cũng chẳng giúp gì nếu chỉ có một làn.

### Muốn che độ trễ, phải có đủ byte "đang trên đường" {#hiding-latency-needs-bytes-in-flight}

GPU đối phó với độ trễ bằng cách không chờ nó. Mỗi SM giữ sẵn nhiều warp (trên A100 là tới 64 warp, tức 2048 thread) và chuyển sang một warp đã có dữ liệu trong khi các warp khác chờ ([[How a GPU Works#Hiding latency|che độ trễ]]). Vậy cần bao nhiêu việc song song là đủ?

Hãy quay lại đường cao tốc. Nếu đi hết đường mất 10 phút và ta muốn mỗi phút có 30 xe đến nơi, thì lúc nào trên đường cũng phải có $$10 \times 30 = 300$$ xe. Ít xe hơn thì sẽ có khoảng trống, dù đường có bao nhiêu làn. Bộ nhớ cũng vậy, chỉ thay xe bằng byte. Một bộ nhớ có băng thông $$\beta$$ và độ trễ $$\lambda$$ chỉ được dùng hết khi

$$
\text{bytes in flight} = \beta \times \lambda .
$$

Đây là **định luật Little** trong lý thuyết hàng đợi.

Giờ hãy thay số của A100 vào. Giả sử một lần đọc HBM mất 600 chu kỳ ở 1.41 GHz, khoảng 425 ns (đây là một con số tròn giả định; điều quan trọng là bậc độ lớn). Khi đó, để giữ cho 2.0 TB/s luôn bận, cần

$$
2.0 \times 10^{12}\ \text{B/s} \times 425 \times 10^{-9}\ \text{s} \approx 850\ \text{KB in flight}.
$$

Chia cho 108 SM, đó là khoảng 7.9 KB mỗi SM. Một SM giữ tới 2048 thread, nên lúc nào mỗi thread cũng phải có khoảng một lệnh đọc 4 byte đang trên đường.

Một kernel có quá ít thread, hoặc có thread phát một lệnh đọc rồi ngồi chờ, sẽ không đạt được băng thông tối đa dù băng thông vẫn có sẵn. Đây là một lý do khiến các kernel nhỏ chạy trên tensor nhỏ đạt hiệu năng thấp hơn hẳn mọi trần (roofline).

### Những gì che độ trễ không cứu được {#what-latency-hiding-cannot-fix}

Khi đã có đủ yêu cầu đang trên đường, độ trễ được che đi và băng thông trở thành giới hạn. Lúc này chuyển đổi thread bao nhiêu cũng vô ích: nếu một kernel cần 14 GB mỗi bước và đường ống chuyển được 2.0 TB/s, nó sẽ mất 7 ms. Độ trễ là vấn đề *thiếu song song*; băng thông là vấn đề *thừa byte*. Cách chữa cũng khác nhau: với vấn đề thứ nhất, cần thêm warp hoặc thêm việc độc lập; với vấn đề thứ hai, cần *bớt byte*. Phần còn lại của bài nói về cách bớt byte.

Cả hai giới hạn đều dễ đo trên bất kỳ máy tính nào. Hình 2 đo chúng trên một core của CPU máy chủ, trong đó các cache (L1, L2, L3) đóng vai SRAM và L2 của GPU, còn DRAM đóng vai HBM.

<figure class="nb-fig">
<img src="/assets/img/notebook/memory-hierarchy-cpu-cliffs.png" alt="Ba khung đo trên một core CPU, có các đường nét đứt tại kích thước cache L1, L2 và L3. a: thời gian mỗi lần đọc khi dò theo con trỏ ngẫu nhiên, thang log, theo kích thước vùng dữ liệu từ 4 KB đến 1 GB; đồ thị là một chuỗi bậc thang ở 1.1 ns, 3.3 ns, 14 ns và 109 ns. b: băng thông đọc của phép cộng tuần tự theo kích thước vùng dữ liệu, 80 GB/s trong L1, khoảng 52 đến 56 GB/s trong L2 và L3, 22 GB/s từ DRAM. c: băng thông hữu ích theo bước nhảy giữa các từ 8 byte được đọc từ một mảng 256 MB, giảm từ 20 GB/s ở bước 8 xuống 3.7 GB/s ở 64 byte, khoảng 2 GB/s khi lớn hơn và 1.1 GB/s ở 4,096 byte, sát với đường nét đứt bằng 22 GB/s nhân với phần được dùng của mỗi cache line 64 byte." loading="lazy">
<figcaption>Hình 2. Độ trễ và băng thông trên một core CPU. (a) Độ trễ, khi mỗi lần đọc phải chờ lần trước: nó tăng thành bậc tại từng kích thước cache, từ 1.1 ns lên 109 ns, chênh nhau 100 lần. (b) Băng thông, khi các lần đọc có thể chồng lên nhau: chỉ giảm từ 80 xuống 22 GB/s. (c) Bộ nhớ luôn chuyển nguyên cả line 64 byte, nên đọc một từ 8 byte sau mỗi bước nhảy sẽ phí phần còn lại: băng thông hữu ích giảm từ 20 xuống 3.7 GB/s ở bước nhảy 64 byte. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Hình vẽ riêng cho notebook này (đo trên CPU của máy chủ).</span></figcaption>
</figure>

## Dùng lại dữ liệu {#reusing-data}

So sánh hai con số chính của A100: khoảng $$312 \times 10^{12}$$ FLOP/s và $$2.0 \times 10^{12}$$ B/s băng thông HBM. Trong khoảng thời gian một byte đi từ HBM tới, Tensor Core có thể làm khoảng 156 FLOP. Kernel nào làm ít việc hơn mức đó trên mỗi byte HBM sẽ để các core ngồi không. [[Arithmetic Intensity and the Roofline Model|Mô hình Roofline]] biến tỉ lệ này thành một quy tắc; ở đây ta xem ba kỹ thuật giúp nâng tỉ lệ ấy lên.

### Tiling {#tiling}

Trong phép nhân ma trận, mỗi phần tử của $$A$$ được cả một hàng đầu ra cần đến. Một kernel lấy phần tử đó từ HBM riêng cho từng đầu ra chỉ làm được 1 phép nhân-cộng cho mỗi số được nạp. Một kernel **chia tile** (tiling) nạp một lát $$T \times k_t$$ của $$A$$ và một lát $$k_t \times T$$ của $$B$$ vào shared memory, rồi cho cả $$T^2$$ đầu ra trong tile của nó dùng chung. Khi đó mỗi số được nạp sẽ được dùng $$T$$ lần:

$$
\frac{\text{FLOPs}}{\text{numbers loaded}} = \frac{2 T^2 k_t}{2 T k_t} = T .
$$

Tile càng lớn thì càng dùng lại được nhiều, nhưng tile phải vừa shared memory và các biến tích lũy của nó phải vừa register. Vì vậy dung lượng SRAM đặt ra trần cho mức dùng lại. [[How a GPU Works#How a matmul reuses data|How a GPU Works]] tính chi tiết trường hợp $$T = 128$$. Cũng cách làm đó, với kích thước chọn cho vừa lượng SRAM ấy, là phần cốt lõi của [[FlashAttention]]: ở đó "tile" là một khối query, còn dữ liệu được dùng lại là một khối key và value.

### Gộp kernel {#fusion}

Các phép toán theo phần tử không dùng lại được dữ liệu: mỗi phần tử đầu vào chỉ được dùng một lần. Cái chúng tránh được là các *chuyến đi về* (ghi ra HBM rồi lại đọc vào). Lấy ví dụ cộng bias, nhân hệ số và GELU áp lên một tensor activation gồm $$M$$ phần tử ở bf16. Nếu chạy thành ba kernel riêng, mỗi kernel đọc $$2M$$ byte và ghi $$2M$$ byte:

$$
\text{unfused: } 3 \times (2M + 2M) = 12M \text{ bytes}, \qquad \text{fused: } 2M + 2M = 4M \text{ bytes}.
$$

Kernel đã gộp giữ các giá trị trung gian trong register, làm đúng số FLOP như cũ và chạy nhanh hơn khoảng 3 lần, vì toàn bộ thời gian vốn nằm ở phần byte. Đây là việc mà `torch.compile`, XLA và các kernel gộp viết tay (fused LayerNorm, fused softmax, fused Adam) làm. Gộp kernel còn tiết kiệm được chi phí khởi chạy (launch) vài micro giây cho mỗi kernel, điều này đáng kể với tensor nhỏ.

### Tính lại thay vì lưu {#recompute-instead-of-store}

Đôi khi cách rẻ nhất để có lại một con số là tính lại nó. Nếu một giá trị chỉ tốn vài FLOP trên mỗi byte để tính lại, nhưng lại tốn một chuyến đi về qua HBM để lưu rồi nạp lại, thì tính lại sẽ có lợi hơn mỗi khi kernel đang memory-bound. Lượt backward của FlashAttention tính lại các điểm attention thay vì lưu chúng, còn activation checkpointing ([[FLOPs and Memory of a Transformer#Activation memory|bộ nhớ activation]]) tính lại cả lượt forward của một lớp để tiết kiệm dung lượng bộ nhớ.

## Kiểu truy cập và coalescing {#access-patterns-and-coalescing}

HBM trả dữ liệu theo từng khúc. Trên GPU NVIDIA, mỗi lần truy cập bộ nhớ toàn cục (global memory) được phục vụ theo các *sector* 32 byte, và hệ thống bộ nhớ gộp yêu cầu của 32 thread trong một warp vào càng ít sector càng tốt. Vì vậy, điều quan trọng không chỉ là warp dùng bao nhiêu byte, mà còn là nó đọc *những* địa chỉ nào.

**Truy cập liền (coalesced).** Thread $$i$$ đọc phần tử $$i$$ của một mảng fp32. 32 thread đọc 32 từ 4 byte liên tiếp, tức 128 byte liền nhau: đúng 4 sector. Mọi byte được lấy về đều được dùng.

**Truy cập cách quãng (strided).** Thread $$i$$ đọc phần tử $$32i$$, chẳng hạn khi đi dọc một cột của ma trận 32 cột lưu theo hàng (row-major). 4 byte của mỗi thread rơi vào một sector khác nhau, nên warp phải lấy $$32 \times 32 = 1024$$ byte để dùng 128 byte. Băng thông hiệu dụng giảm 8 lần, dù lượng dữ liệu "cần đọc" vẫn như cũ.

Đó là lý do bố cục (layout) của tensor quan trọng trong thực tế. Lệnh `.transpose()` hay `.permute()` của PyTorch chỉ đổi stride; kernel tiếp theo khi đó có thể đọc bộ nhớ theo kiểu cách quãng. Gọi `.contiguous()` tốn một lần sao chép để xếp các phần tử về lại thứ tự theo hàng, nhờ đó các kernel sau đọc được liền. Những kernel buộc phải đọc ma trận "theo chiều ngược", như phép chuyển vị, sẽ trung chuyển các tile qua shared memory: đọc từng hàng một cách liền từ HBM, rồi đọc theo cột từ SRAM, nơi truy cập cách quãng tốn rất ít (miễn là tránh được *bank conflict*, tức khi các thread trong một warp cùng đụng vào một trong 32 bank của shared memory).

## Dung lượng bộ nhớ {#memory-capacity}

Băng thông quyết định một bước chạy nhanh đến đâu; dung lượng quyết định nó có chạy được hay không. Ở tầng nào câu hỏi cũng như nhau: tập dữ liệu đang làm việc (working set) có vừa không?

- **Trong SRAM**, cho mỗi thread block: một tile của phép nhân ma trận hay một khối của FlashAttention phải vừa trong khoảng 100–200 KB. Điều này giới hạn kích thước tile và do đó giới hạn mức dùng lại.
- **Trong HBM**, cho mỗi GPU: trạng thái huấn luyện tốn 16 byte mỗi tham số khi dùng Adam với [[Mixed-Precision Training|mixed precision]] (112 GB cho mô hình 7B, nhiều hơn một card 80 GB), cộng thêm activation; còn khi suy luận là trọng số cộng với [[KV Cache]]. Khi không vừa, người ta chia mô hình ra nhiều GPU ([[Data Parallelism|ZeRO]], [[Tensor and Pipeline Parallelism|song song mô hình]]) thay vì đẩy sang bộ nhớ host, vì PCIe quá chậm.
- **Trong bộ nhớ host**: có thể đẩy (offload) trạng thái optimizer hoặc các khối KV cache sang CPU, và thực tế người ta có làm vậy, nhưng chỉ khi việc truyền dữ liệu chạy chồng được với việc khác, vì mỗi byte đều phải đi qua đường truyền 32 GB/s.

## Quay lại bước decode {#back-to-decoding}

Giờ đây, ví dụ mở đầu chỉ còn là một lập luận roofline một dòng. Decode với batch 1 nhân mỗi ma trận trọng số với đúng một vector: khoảng 2 FLOP cho mỗi trọng số 2 byte, tức cường độ gần 1 FLOP/byte, thấp hơn hai bậc độ lớn so với mức 156 mà chip cần. Vì vậy tốc độ của nó là

$$
\text{tokens/s} \approx \frac{\text{HBM bandwidth}}{\text{bytes read per token}} = \frac{2.0 \times 10^{12}}{14 \times 10^9} \approx 140 .
$$

Mọi cách tăng tốc đều hoặc giảm mẫu số, hoặc tăng mức dùng lại:

- **Ít byte hơn cho mỗi trọng số**: [[Quantization]] xuống int8 hay int4 giảm thời gian mỗi bước đi một nửa hoặc ba phần tư.
- **Nhiều token hơn cho mỗi byte**: gom batch $$b$$ chuỗi giúp mỗi trọng số được dùng lại $$b$$ lần sau mỗi lần đọc, nên một bước tốn thời gian gần như cũ nhưng cho ra $$b$$ token ([[Inference Serving]]). Tuy vậy, lượng đọc [[KV Cache]] tăng theo batch và chẳng mấy chốc chiếm phần lớn.
- **Nhiều token hơn cho mỗi bước**: [[Inference Serving|Speculative Decoding]] kiểm tra nhiều token nháp chỉ trong một lượt đi qua trọng số.

Cũng lối suy nghĩ đó, "đếm số byte phải đi qua đường truyền chậm nhất", sẽ trả lời được gần như mọi câu hỏi về hệ thống trong phần còn lại của cuốn sách này.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình 7B ở bf16 không vừa bộ nhớ cùng với KV cache của nó, nên có người để trọng số trong bộ nhớ host và truyền chúng qua PCIe 4.0 x16 (32 GB/s) cho mỗi token. Tốc độ sinh token đạt được bao nhiêu?</summary>

Mỗi token cần toàn bộ 14 GB trọng số, và $$14 / 32 \approx 0.44$$ s cho một token, tức khoảng 2 token mỗi giây, so với 140 khi đọc từ HBM. Vì vậy mô hình không vừa thì được chia ra nhiều GPU chứ không truyền từ bộ nhớ host, và việc chuyển dữ liệu sang host (offload) chỉ được dùng khi phần truyền có thể chạy chồng với việc khác.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Kernel A, khởi chạy với ít thread, chỉ đạt 20% băng thông HBM. Kernel B đạt 95% nhưng vẫn chạy quá lâu. Kernel nào nhanh lên khi có thêm thread hoặc thêm các lệnh đọc độc lập?</summary>

Chỉ A. Nó có quá ít byte "đang trên đường" để che độ trễ, nên theo định luật Little, thêm lệnh đọc đang chờ sẽ lấp đầy đường ống. B đã bị giới hạn bởi băng thông; thêm việc song song không giúp gì, cách duy nhất là di chuyển ít byte hơn: gộp kernel, dùng lại dữ liệu bằng tiling, hoặc kiểu dữ liệu nhỏ hơn ([Băng thông và độ trễ là hai giới hạn khác nhau](#bandwidth-and-latency-are-different-limits)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Thread $$i$$ của một warp đọc phần tử fp32 thứ $$32i$$ thay vì phần tử thứ $$i$$. Warp vẫn chỉ dùng 128 byte, vậy tốc độ có như cũ không?</summary>

Không. Bộ nhớ trả dữ liệu theo từng sector 32 byte, và 4 byte của mỗi thread giờ rơi vào một sector khác nhau, nên warp phải lấy $$32 \times 32 = 1024$$ byte để dùng 128: băng thông hiệu dụng giảm 8 lần. Đọc liền nhau, hoặc gọi `.contiguous()` để sao chép lại sau một phép chuyển vị, sẽ khôi phục truy cập coalesced ([Kiểu truy cập](#access-patterns-and-coalescing)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Decode batch size 1 mô hình 7B trên A100 cho khoảng 140 token/s. Phục vụ cùng lúc 8 người dùng thì tổng tốc độ cỡ bao nhiêu, và cuối cùng cái gì giới hạn nó?</summary>

Mỗi trọng số đọc từ HBM giờ được dùng cho 8 token, còn mỗi bước vẫn mất khoảng 7 ms, nên tổng tốc độ vào khoảng $$8 \times 140 \approx 1100$$ token/s, trong khi mỗi người dùng vẫn thấy khoảng 140. KV cache, thứ mà mỗi chuỗi phải đọc ở mọi bước, tăng theo batch và dần chiếm phần lớn số byte của mỗi bước.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Giả sử một lần đọc HBM trên H100 cũng mất khoảng 425 ns. Cần bao nhiêu byte "đang trên đường" để giữ cho 3.35 TB/s luôn bận, và tính ra mỗi SM bao nhiêu (132 SM)?</summary>

Theo định luật Little, $$3.35 \times 10^{12} \times 425 \times 10^{-9} \approx 1.4$$ MB, khoảng 10.8 KB mỗi SM, so với 7.9 KB trên A100. Bộ nhớ càng nhanh thì càng cần nhiều việc song song mới đạt được băng thông của nó, nên các kernel nhỏ trên GPU mới còn tụt xa trần hơn nữa.

</details>

## Tìm hiểu thêm {#learn-more}

- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): mục "memory bandwidth" và lý do việc gộp toán tử (operator fusion) có ích.
- [FlashAttention paper](https://arxiv.org/abs/2205.14135): Hình 1 (trái) và Mục 2.1 tóm tắt phân cấp bộ nhớ GPU và cách thiết kế "IO-aware" khai thác nó.
- [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/): mục "GPU Memory" trong mô hình lập trình, và mục "Memory Performance" về các kiểu truy cập bộ nhớ (coalescing, bank conflict của shared memory).
- [CS149 Parallel Computing](https://gfxcourses.stanford.edu/cs149/): các bài giảng về kiến trúc GPU, che độ trễ và các chương trình bị giới hạn bởi băng thông.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Độ trễ và băng thông đo trên một core của CPU máy chủ (mỗi core có L1 32 KB và L2 512 KB, L3 32 MB dùng chung cho 8 core).

(a) Độ trễ: địa chỉ của mỗi lần đọc lấy từ kết quả lần đọc trước, theo thứ tự ngẫu nhiên, nên không có gì chạy chồng lên nhau được. Thời gian mỗi lần đọc tăng thành bậc tại từng kích thước cache, từ 1.1 ns ở L1 đến 109 ns từ DRAM, chênh nhau 100 lần.

(b) Băng thông: phép cộng tuần tự phát ra các lệnh đọc độc lập, được core và bộ nạp trước (prefetcher) giữ cho luôn đang trên đường. Băng thông chỉ giảm từ 80 GB/s ở L1 xuống 22 GB/s từ DRAM, chênh 3.6 lần. Theo định luật Little, để đạt mức đó cần khoảng 22 GB/s × 109 ns ≈ 2.4 KB, tức chừng 38 cache line, đang trên đường.

(c) Phiên bản CPU của coalescing (xem bên dưới): bộ nhớ luôn chuyển nguyên cả line 64 byte, nên đọc một từ 8 byte sau mỗi bước nhảy sẽ phí phần còn lại của line. Băng thông hữu ích giảm từ 20 GB/s khi đọc các từ liền nhau xuống 3.7 GB/s ở bước nhảy 64 byte, sát với đường nét đứt (tốc độ DRAM × phần được dùng của mỗi line), và xuống khoảng 2 GB/s với bước nhảy lớn hơn (1.1 GB/s ở bước nhảy 4,096 byte).

</div>
