---
title: Memory Hierarchy and Bandwidth
subtitle: "Phân cấp bộ nhớ và băng thông"
updated: 2027-01-02
order: 2
tags: [hardware, memory]
aliases: [HBM, SRAM, Memory Bandwidth]
---

> **Vì sao quan trọng?** Trên GPU hiện đại, việc di chuyển một con số thường tốn thời gian hơn nhiều so với việc tính toán với nó. (Trong phép cộng vector ở ghi chú trước là gấp 60 lần.) Bộ nhớ được chia thành nhiều tầng. Nhỏ nhất và nhanh nhất là register và shared memory bên trong mỗi SM, tức những bộ xử lý nhỏ tạo nên GPU; cả hai đều là SRAM, loại bộ nhớ nhanh nằm ngay trên chip. Tiếp đến là cache L2 của chip, bộ nhớ chính lớn của GPU (HBM), và chậm nhất là bộ nhớ của CPU. Code ML chạy nhanh đọc các tầng chậm càng ít càng tốt. Chỉ một ý đó đứng sau tiling (tính tích ma trận theo từng mảnh), gộp kernel (kernel fusion, ghép vài chương trình GPU thành một) và [[FlashAttention]]. Nó cũng giải thích vì sao tốc độ viết của LLM do băng thông HBM quyết định, và vì sao số người dùng mà LLM phục vụ được bị giới hạn bởi kích thước [[KV Cache]], tức các key và value đã lưu của đoạn văn bản cho đến lúc này.

**Cần biết trước:** [[How a GPU Works]] · [[Floating-Point Numbers]]<br>**Đọc tiếp:** [[Arithmetic Intensity and the Roofline Model]] · [[Kernels and Compilers]] · [[FlashAttention]] · [[KV Cache]]
{: .nb-path}

## Mô hình 7B "nói" nhanh được đến đâu? {#how-fast-can-a-7b-model-talk}

Hãy bắt đầu bằng một câu hỏi mà lời đáp hầu như chẳng liên quan gì đến FLOP. Một mô hình ngôn ngữ 7 tỷ tham số (7B) được chạy ở [[Floating-Point Numbers|bf16]], mỗi số 2 byte, trên một A100, chiếc GPU cho trung tâm dữ liệu với 80 GB bộ nhớ ở ghi chú trước, mỗi lúc trả lời một người dùng. Nó sinh được tối đa bao nhiêu token mỗi giây?

Để sinh một token, mô hình chạy một lượt forward. Mỗi ma trận trọng số đều nhân với vector của token hiện tại, nên toàn bộ $$7 \times 10^9$$ trọng số phải đi từ bộ nhớ GPU tới các đơn vị tính toán một lần cho mỗi token. Ở bf16, lượng dữ liệu đó là

$$
7 \times 10^9 \times 2 \text{ bytes} = 14 \text{ GB per token}.
$$

Bộ nhớ chính của A100 (HBM) cung cấp khoảng 2.0 TB/s. Vậy chỉ riêng việc đọc trọng số đã mất

$$
\frac{14 \times 10^9 \text{ B}}{2.0 \times 10^{12} \text{ B/s}} = 7 \text{ ms},
$$

tức tốc độ sinh bị chặn ở khoảng $$1 / 7\ \text{ms} \approx 140$$ token mỗi giây. So với đó, phần tính toán rất nhỏ: khoảng $$2 \times 7 \times 10^9 = 1.4 \times 10^{10}$$ FLOP mỗi token, tức một phép nhân và một phép cộng cho mỗi trọng số. Tensor Core, các đơn vị nhân ma trận với tốc độ khoảng 312 TFLOP/s ở bf16, có thể làm xong trong $$1.4 \times 10^{10} / 312 \times 10^{12} \approx 0.045$$ ms. Con số đó chưa tới 1% của 7 ms; suốt phần còn lại của bước, chúng ngồi chờ dữ liệu.

Tính nhanh hơn cũng không làm thay đổi kết quả này: một GPU tính FLOP nhanh gấp đôi vẫn chỉ cho 140 token/s. Băng thông cao hơn thì giúp ngay: H100 (bản SXM), thế hệ sau A100, có khoảng 3.35 TB/s, đọc 14 GB trong khoảng 4.2 ms, nên đạt chừng 240 token/s. Ít byte hơn cũng giúp: nếu lưu trọng số bằng 4 bit thay vì 16 ([[Quantization|int4]]), 14 GB còn 3.5 GB, và việc đọc mất khoảng 1.75 ms. Bài này giải thích những gì đứng sau phép tính đó: dữ liệu nằm ở đâu trên GPU, mỗi nơi nhanh đến mức nào, và người ta viết kernel ra sao để đọc bộ nhớ chậm càng ít càng tốt.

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
<figcaption>Hình 1. Phân cấp bộ nhớ của A100 80GB (xấp xỉ). Register và shared memory là SRAM nằm trên chip, bên trong từng SM (A100 có 108 SM); con số 19 TB/s là tổng băng thông shared memory của mọi SM. Bộ nhớ host là bộ nhớ của CPU, còn PCIe là đường nối giữa CPU và GPU. Từ shared memory xuống HBM, băng thông giảm khoảng 10 lần (từ 19 còn 2 TB/s); từ HBM xuống bộ nhớ host, giảm thêm khoảng 60 lần nữa (từ 2000 còn 32 GB/s).</figcaption>
</figure>

- **Register (thanh ghi).** 256 KB mỗi SM, tổng khoảng 27 MB trên 108 SM. Mỗi thread sở hữu từ vài chục đến vài trăm register 32 bit, mỗi register giữ một con số: nếu SM chứa đủ 2048 thread thì mỗi thread được 32 register. Mọi lệnh tính toán lấy đầu vào từ register và ghi kết quả vào register, và các core hầu như không bao giờ phải chờ chúng.
- **Shared memory / L1.** Tới 192 KB SRAM mỗi SM, chia cho hai công dụng. Cache L1 do phần cứng tự nạp, giữ bản sao của dữ liệu vừa đọc. *Shared memory* do chính chương trình nạp, và mọi thread trong cùng một block (nhóm tối đa 1024 thread trên một SM) đều đọc được. Mỗi SM lấy được 128 byte mỗi chu kỳ xung nhịp từ đây; với 108 SM ở khoảng 1.41 GHz, ta có $$128 \times 108 \times 1.41 \times 10^9 \approx 19.5$$ TB/s, chính là con số "19 TB/s" được nêu trong bài báo [[FlashAttention]].
- **L2 cache.** 40 MB trên chip, mọi SM dùng chung. Nhờ nó mà khỏi phải đọc lại từ HBM: nếu hai SM cần cùng một tile (mảnh nhỏ) của ma trận, SM thứ hai thường tìm thấy tile đó ở đây.
- **HBM (high-bandwidth memory, bộ nhớ băng thông cao).** 80 GB với tốc độ khoảng 2.0 TB/s. Nó gồm DRAM, loại bộ nhớ cũng dùng trong máy tính thông thường, với các chip nhớ xếp chồng lên nhau và đặt trong cùng một vỏ (gói chip) với chip GPU. Mọi thứ mô hình cần đều nằm ở đây: trọng số, activation, gradient, các trung bình động của optimizer và [[KV Cache]]. Khi gặp lỗi hết bộ nhớ (out-of-memory), "bộ nhớ GPU" chính là HBM.
- **Bộ nhớ host.** DRAM của CPU; "host" là máy tính mà GPU nằm trong đó. GPU truy cập nó qua PCIe, chuẩn kết nối cho các card cắm trong máy tính. Phiên bản 4.0 với 16 làn song song ("x16") chuyển được khoảng 32 GB/s mỗi chiều. Bộ nhớ host có thể lớn tới hàng terabyte, nhưng đường này chậm hơn HBM khoảng 60 lần: chép 14 GB trọng số từ host mất $$14 / 32 \approx 0.44$$ s, so với 7 ms từ HBM.

Khi có nhiều GPU, còn hai đường kết nối nữa đáng quan tâm. Các GPU trong một server trao đổi dữ liệu qua NVLink, đường nối trực tiếp giữa chúng (tổng cộng khoảng 600 GB/s cho mỗi A100). Các server trao đổi với nhau qua mạng; InfiniBand, một loại mạng nhanh cho trung tâm dữ liệu, là lựa chọn phổ biến và còn chậm hơn nữa. Hai tốc độ này quyết định nên chia công việc thế nào trong [[Data Parallelism]], [[Tensor and Pipeline Parallelism]] và [[Collective Communication]]; ghi chú [[NVLink, PCIe and Interconnects]] so sánh chúng.

**Sao không làm toàn bộ bằng SRAM?** SRAM lưu một bit bằng sáu transistor, những công tắc tí hon tạo nên con chip. Nó nằm ngay cạnh các đơn vị tính toán nên nhanh, nhưng tốn nhiều diện tích chip cho mỗi byte. DRAM lưu một bit dưới dạng điện tích trong một tụ điện kèm một transistor. Nó cần ít diện tích hơn nhiều cho mỗi bit, nhưng đọc lượng điện tích nhỏ đó thì chậm, và DRAM nằm ngoài chip GPU. Diện tích chip có hạn, nên các tầng nhanh chỉ chứa được hàng megabyte, còn các tầng chậm chứa hàng gigabyte. Không có loại bộ nhớ nào vừa lớn vừa nhanh, và đó là lý do phải có nhiều tầng.

<figure class="nb-fig">
<div class="nb-widget" data-widget="data-movement" data-config='{"bytes":14000000000,"latency":true}'></div>
<figcaption>Thử xem: thời gian chuyển cùng một lượng byte ở mỗi tầng. Nó được tính bằng một khoảng chờ cố định (độ trễ, giải thích ở phần sau) cộng số byte chia cho băng thông. Trục thời gian là trục log: mỗi nấc nhân thời gian với một hệ số cố định (A100 80GB, số liệu gần đúng; độ trễ là các số tròn giả định). 14 GB trọng số bf16 của một mô hình 7B mất 7 ms khi đọc từ HBM và khoảng 0.44 s khi chép từ bộ nhớ host qua PCIe. Chọn tile 32 KB thì ở mọi tầng độ trễ lại chiếm phần lớn thời gian; bỏ chọn độ trễ để chỉ xem phần băng thông. Băng thông register chỉ tính những con số mà các core FP32 đọc và ghi, nên giá trị thật còn cao hơn. Thanh mờ đánh dấu lượng dữ liệu lớn hơn sức chứa của tầng đó.</figcaption>
</figure>

## Băng thông và độ trễ là hai giới hạn khác nhau {#bandwidth-and-latency-are-different-limits}

Có hai con số mô tả một bộ nhớ nhanh đến đâu, và số nào cũng có thể là thứ làm kernel chậm lại.

- **Độ trễ (latency)** là thời gian một yêu cầu phải chờ cho tới byte đầu tiên. Một lệnh đọc (nạp một giá trị vào register) từ HBM mất vài trăm chu kỳ xung nhịp, tức nhịp thời gian cơ bản của chip; trên A100 một chu kỳ dài khoảng 0.7 ns.
- **Băng thông (bandwidth)** là số byte đến nơi mỗi giây khi nhiều yêu cầu được gửi đi liên tục, không nghỉ.

Hình ảnh quen thuộc là đường cao tốc: độ trễ là thời gian lái xe hết quãng đường, băng thông là số xe đi qua một điểm mỗi giờ. Thêm làn đường không làm chuyến đi ngắn lại, và chuyến đi ngắn cũng chẳng giúp gì nếu chỉ có một làn.

### Muốn che độ trễ, phải có đủ byte "đang trên đường" {#hiding-latency-needs-bytes-in-flight}

GPU đối phó với độ trễ bằng cách không chờ nó. Mỗi SM giữ sẵn nhiều warp (nhóm 32 thread), trên A100 là tới 64 warp tức 2048 thread, và chuyển sang một warp đã có dữ liệu trong khi các warp khác chờ ([[How a GPU Works#Hiding latency|che độ trễ]]). Vậy cần bao nhiêu việc song song là đủ?

Hãy quay lại đường cao tốc. Nếu đi hết đường mất 10 phút và ta muốn mỗi phút có 30 xe đến nơi, thì lúc nào trên đường cũng phải có $$10 \times 30 = 300$$ xe, vì mọi xe sẽ đến nơi trong 10 phút tới đều đã khởi hành rồi. Ít xe hơn thì sẽ có khoảng trống, dù đường có bao nhiêu làn. Bộ nhớ cũng vậy, chỉ thay xe bằng byte. Những byte đã được yêu cầu mà chưa tới nơi gọi là byte "đang trên đường" (in flight). Một bộ nhớ có băng thông $$\beta$$ (byte mỗi giây) và độ trễ $$\lambda$$ (giây) chỉ được dùng hết khi

$$
\text{bytes in flight} = \beta \times \lambda .
$$

Đây là **định luật Little** trong lý thuyết hàng đợi.

Giờ hãy thay số của A100 vào. Giả sử một lần đọc HBM mất 600 chu kỳ ở 1.41 GHz, tức $$600 / 1.41 \approx 425$$ ns. (Số 600 là một con số tròn giả định; kết quả chỉ nhằm cho thấy độ lớn áng chừng.) Khi đó, để giữ cho 2.0 TB/s luôn bận, cần

$$
2.0 \times 10^{12}\ \text{B/s} \times 425 \times 10^{-9}\ \text{s} \approx 850\ \text{KB in flight}.
$$

Chia cho 108 SM, đó là khoảng 7.9 KB mỗi SM. Một SM giữ tới 2048 thread, và $$7900 / 2048 \approx 4$$ byte. Vậy trong một SM đã chứa đầy thread, lúc nào mỗi thread cũng phải có khoảng một lệnh đọc 4 byte (một số fp32) đang trên đường.

Một kernel có ít thread hơn thế, hoặc có những quãng nghỉ dài giữa các lệnh đọc của một thread, không thể đạt băng thông tối đa của bộ nhớ. Đây là một lý do khiến các kernel chạy trên tensor nhỏ không đạt được cả băng thông đỉnh lẫn tốc độ tính đỉnh của chip.

### Những gì che độ trễ không cứu được {#what-latency-hiding-cannot-fix}

Khi đã có đủ yêu cầu đang trên đường, độ trễ được che đi và băng thông trở thành giới hạn. Lúc này chuyển đổi thread cũng vô ích: nếu một kernel cần 14 GB mỗi bước và bộ nhớ cung cấp 2.0 TB/s, nó sẽ mất 7 ms, dù có bao nhiêu thread. Độ trễ gây hại khi có quá ít việc song song; băng thông gây hại khi có quá nhiều byte. Cách chữa cũng khác nhau: với vấn đề thứ nhất, cần thêm warp hoặc thêm việc độc lập; với vấn đề thứ hai, cần *bớt byte*. Phần còn lại của bài nói về cách bớt byte.

Cả hai giới hạn đều dễ đo trên bất kỳ máy tính nào. Hình 2 đo chúng trên một core của CPU máy chủ. CPU cũng có nhiều tầng bộ nhớ: ba cache là L1 (32 KB, nhanh nhất), L2 (512 KB) và L3 (32 MB), rồi đến DRAM lớn. Các cache tương ứng với shared memory và cache L2 của GPU, còn DRAM tương ứng với HBM.

<figure class="nb-fig">
<img src="/assets/img/notebook/memory-hierarchy-cpu-cliffs.png" alt="Ba khung đo trên một core CPU, có các đường nét đứt tại kích thước cache L1, L2 và L3. a: thời gian mỗi lần đọc khi dò theo con trỏ ngẫu nhiên, thang log, theo kích thước vùng dữ liệu từ 4 KB đến 1 GB; đồ thị là một chuỗi bậc thang ở 1.1 ns, 3.3 ns, 14 ns và 109 ns. b: băng thông đọc của phép cộng tuần tự theo kích thước vùng dữ liệu, 80 GB/s trong L1, khoảng 52 đến 56 GB/s trong L2 và L3, 22 GB/s từ DRAM. c: băng thông hữu ích theo bước nhảy giữa các từ 8 byte được đọc từ một mảng 256 MB, giảm từ 20 GB/s ở bước 8 xuống 3.7 GB/s ở 64 byte, khoảng 2 GB/s khi lớn hơn và 1.1 GB/s ở 4,096 byte, sát với đường nét đứt bằng 22 GB/s nhân với phần được dùng của mỗi cache line 64 byte." loading="lazy">
<figcaption>Hình 2. Độ trễ và băng thông trên một core CPU. (a) Độ trễ, đo bằng những lần đọc mà lần nào cũng phải chờ lần trước. Trục ngang là lượng dữ liệu mà chương trình xử lý. Mỗi khi lượng này vượt sức chứa của một cache, thời gian mỗi lần đọc lại tăng một bậc, từ 1.1 ns ở L1 lên 109 ns ở DRAM, chênh nhau 100 lần. (b) Băng thông, đo bằng những lần đọc có thể chồng lên nhau: chỉ giảm từ 80 xuống 22 GB/s. (c) Bộ nhớ luôn chuyển nguyên từng khối 64 byte, gọi là cache line. Bước nhảy là khoảng cách từ một số 8 byte được đọc tới số được đọc tiếp theo. Ở bước nhảy 64 byte, chỉ 8 trong 64 byte của mỗi line được dùng, và băng thông hữu ích giảm từ 20 xuống 3.7 GB/s. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Hình vẽ riêng cho notebook này (đo trên CPU của máy chủ).</span></figcaption>
</figure>

## Dùng lại dữ liệu {#reusing-data}

Giờ nói đến việc di chuyển ít byte hơn. Hãy so tốc độ tính của A100 với tốc độ bộ nhớ của nó cung cấp dữ liệu: khoảng $$312 \times 10^{12}$$ FLOP/s và $$2.0 \times 10^{12}$$ B/s băng thông HBM. Trong khoảng thời gian một byte đi từ HBM tới, Tensor Core có thể làm khoảng $$312 / 2.0 = 156$$ FLOP. Kernel nào làm ít FLOP hơn mức đó trên mỗi byte HBM sẽ để các core ngồi không một phần thời gian; nó được gọi là memory-bound. [[Arithmetic Intensity and the Roofline Model|Mô hình Roofline]] biến điều này thành một quy tắc. Ở đây ta xem ba kỹ thuật giúp kernel làm xong việc với ít byte từ HBM hơn.

### Tiling {#tiling}

Trong phép nhân ma trận $$C = AB$$, mỗi phần tử của $$A$$ được cả một hàng đầu ra cần đến. Một kernel lấy lại phần tử đó từ HBM cho từng đầu ra chỉ dùng mỗi số nạp vào cho đúng một phép nhân-cộng. Vì một phép nhân-cộng cần hai số (một của $$A$$, một của $$B$$) và là 2 FLOP, tính ra là 1 FLOP cho mỗi số được nạp. Một kernel **chia tile** (tiling) tính một mảnh vuông gồm $$T \times T$$ đầu ra, gọi là một tile, cùng một lúc. Nó nạp một lát $$T \times k_t$$ của $$A$$ và một lát $$k_t \times T$$ của $$B$$ vào shared memory, trong đó $$k_t$$ là số cột của $$A$$ được xử lý mỗi lần, rồi cho cả $$T^2$$ đầu ra trong tile của nó dùng chung. Mỗi đầu ra làm $$k_t$$ phép nhân-cộng với $$2Tk_t$$ số đó. Khi đó mỗi số được nạp sẽ được dùng $$T$$ lần:

$$
\frac{\text{FLOPs}}{\text{numbers loaded}} = \frac{2 T^2 k_t}{2 T k_t} = T .
$$

Tile càng lớn thì càng dùng lại được nhiều. Nhưng hai lát phải vừa shared memory và các tổng đang cộng dồn của $$T^2$$ đầu ra phải vừa register, nên dung lượng của hai bộ nhớ trên chip này giới hạn mức dùng lại. [[How a GPU Works#How a matmul reuses data|How a GPU Works]] tính chi tiết trường hợp $$T = 128$$. [[FlashAttention]] cũng làm đúng như vậy trong cùng vùng shared memory đó: ở đấy tile là một khối query, còn dữ liệu được dùng lại là một khối key và value.

### Gộp kernel {#fusion}

Các phép toán theo phần tử không dùng lại được dữ liệu: mỗi phần tử đầu vào chỉ được dùng một lần. Cái chúng tránh được là việc ghi một kết quả ra HBM chỉ để kernel sau lại đọc vào. Lấy ba phép toán áp lần lượt lên một tensor gồm $$M$$ phần tử ở bf16: cộng bias, nhân với một số, và hàm kích hoạt GELU. Nếu chạy thành ba kernel riêng ("unfused"), mỗi kernel đọc $$2M$$ byte và ghi $$2M$$ byte. Ghép thành một kernel ("fused"), chúng chỉ đọc và ghi một lần:

$$
\text{unfused: } 3 \times (2M + 2M) = 12M \text{ bytes}, \qquad \text{fused: } 2M + 2M = 4M \text{ bytes}.
$$

Kernel đã gộp giữ các giá trị trung gian trong register, làm đúng số FLOP như cũ và chạy nhanh hơn khoảng 3 lần, vì gần như toàn bộ thời gian là để di chuyển byte, mà số byte giờ chỉ còn một phần ba. Các trình biên dịch tự động làm việc này: `torch.compile` cho PyTorch và XLA, trình biên dịch đứng sau JAX. Một số kernel gộp cũng được viết tay, chẳng hạn cho LayerNorm, softmax và bước cập nhật của optimizer Adam. Gộp kernel còn tiết kiệm số lần khởi chạy: mỗi kernel tốn vài micro giây để khởi động, chiếm phần lớn thời gian khi tensor nhỏ.

### Tính lại thay vì lưu {#recompute-instead-of-store}

Đôi khi cách rẻ nhất để có lại một con số là tính lại nó. Lưu một giá trị nghĩa là ghi nó ra HBM rồi sau đó đọc lại, và trong thời gian ấy các core có thể làm khoảng 156 FLOP cho mỗi byte được chuyển. Nếu có thể tính lại giá trị đó từ dữ liệu đã nằm sẵn trên chip chỉ với vài FLOP, thì tính lại sẽ nhanh hơn. Lượt backward của FlashAttention làm đúng như vậy: nó tính các điểm attention lần thứ hai thay vì lưu cả bảng điểm. Tính lại cũng có thể tiết kiệm chỗ chứa thay vì thời gian. Activation checkpointing ([[FLOPs and Memory of a Transformer#Activation memory|bộ nhớ activation]]) không giữ activation của mọi lớp mà chạy lại một số phần của lượt forward trong khi chạy lượt backward. Việc này tốn thêm thời gian, nhưng nhờ thế một mô hình hay một batch lớn hơn vừa được bộ nhớ.

## Kiểu truy cập và coalescing {#access-patterns-and-coalescing}

HBM trả dữ liệu theo từng khúc. Trên GPU NVIDIA, dữ liệu từ HBM tới theo từng mẩu 32 byte gọi là *sector*, kể cả khi một thread chỉ cần 4 byte trong đó, và hệ thống bộ nhớ gộp yêu cầu của 32 thread trong một warp vào càng ít sector càng tốt. Vì vậy, điều quan trọng không chỉ là warp dùng bao nhiêu byte, mà còn là nó đọc *những* địa chỉ nào.

**Truy cập liền (coalesced).** Thread $$i$$ đọc phần tử $$i$$ của một mảng fp32. 32 thread của một warp đọc 32 số 4 byte nằm cạnh nhau, tổng cộng 128 byte: đúng 4 sector. Mọi byte được lấy về đều được dùng.

**Truy cập cách quãng (strided).** Thread $$i$$ đọc phần tử $$32i$$, chẳng hạn để đọc một cột của ma trận 32 cột được lưu hết hàng này đến hàng khác (row-major). Các số cần đọc giờ cách nhau $$32 \times 4 = 128$$ byte. 4 byte của mỗi thread rơi vào một sector khác nhau, nên warp phải lấy $$32 \times 32 = 1024$$ byte để dùng 128 byte. Băng thông hữu ích giảm 8 lần, dù warp yêu cầu đúng số giá trị như cũ.

Vì vậy, thứ tự các phần tử của tensor nằm trong bộ nhớ có ảnh hưởng tới tốc độ. Trong PyTorch, `.transpose()` và `.permute()` không di chuyển dữ liệu nào cả. Chúng chỉ đổi stride, tức những con số cho biết các phần tử kề nhau theo mỗi chiều nằm cách nhau bao xa trong bộ nhớ, và kernel tiếp theo khi đó có thể phải đọc bộ nhớ theo kiểu cách quãng. Gọi `.contiguous()` sẽ sao chép tensor một lần về thứ tự row-major, và mọi kernel sau đó đều đọc liền được.

Một kernel chuyển vị ma trận thì đằng nào cũng phải đọc hoặc ghi dọc theo các cột. Vì thế nó làm từng tile một: đọc liền các hàng của một tile từ HBM vào shared memory, rồi đọc các cột từ đó. Truy cập cách quãng trong shared memory không tốn thêm gì, trừ một trường hợp. Shared memory được chia thành 32 phần (bank), mỗi phần phục vụ một số mỗi chu kỳ; nếu nhiều thread của một warp cần cùng một bank, chúng phải lần lượt chờ nhau, gọi là *bank conflict*.

## Dung lượng bộ nhớ {#memory-capacity}

Băng thông quyết định một bước chạy nhanh đến đâu; dung lượng quyết định nó có chạy được hay không. Ở tầng nào câu hỏi cũng như nhau: phần dữ liệu mà phép tính cần cùng một lúc (working set) có vừa không?

- **Trong SRAM**, cho mỗi thread block: một tile của phép nhân ma trận hay một khối của FlashAttention phải vừa trong khoảng 100–200 KB. Điều đó giới hạn kích thước tile và do đó giới hạn mức dùng lại.
- **Trong HBM**, cho mỗi GPU: khi huấn luyện với [[Mixed-Precision Training|mixed precision]] và optimizer Adam, mỗi tham số tốn 16 byte. Đó là 2 byte cho trọng số bf16, 2 cho gradient của nó, 4 cho bản sao fp32 chính xác của trọng số và 8 cho hai trung bình động của Adam. Một mô hình 7B khi đó cần 112 GB, nhiều hơn một card 80 GB, và còn phải cộng thêm activation. Khi suy luận, HBM phải chứa trọng số và [[KV Cache]]. Phần không vừa một GPU được chia ra (shard) cho nhiều GPU, như trong [[ZeRO and FSDP|ZeRO]] hay [[Tensor and Pipeline Parallelism|song song mô hình]], và thường không để ở bộ nhớ host, vì PCIe quá chậm.
- **Trong bộ nhớ host**: vẫn có thể tạm chuyển một số dữ liệu sang đó, gọi là offload, chẳng hạn các trung bình động của optimizer hoặc những phần KV cache chưa cần ngay. Cách này chỉ có lợi khi việc truyền dữ liệu chạy được cùng lúc với việc khác, vì mỗi byte đều phải đi qua đường truyền 32 GB/s.

## Quay lại bước decode {#back-to-decoding}

Hãy quay lại mô hình 7B ở đầu bài. Decode, tức sinh văn bản từng token một, cho một người dùng duy nhất (batch 1) nhân mỗi ma trận trọng số với đúng một vector. Tức là khoảng 2 FLOP cho mỗi trọng số 2 byte, hay 1 FLOP/byte, ít hơn khoảng 156 lần so với mức chip cần để luôn bận. Vì vậy tốc độ của nó do bộ nhớ quyết định:

$$
\text{tokens/s} \approx \frac{\text{HBM bandwidth}}{\text{bytes read per token}} = \frac{2.0 \times 10^{12}}{14 \times 10^9} \approx 140 .
$$

Mọi cách tăng tốc đều hoặc đọc ít byte hơn, hoặc lấy được nhiều token hơn từ cùng số byte đó:

- **Ít byte hơn cho mỗi trọng số**: [[Quantization]] xuống int8 (1 byte mỗi trọng số) hay int4 (nửa byte) giảm thời gian mỗi bước đi một nửa hoặc ba phần tư.
- **Nhiều token hơn cho mỗi byte**: sinh văn bản cho $$b$$ người dùng cùng lúc (một batch) giúp mỗi trọng số được dùng $$b$$ lần sau mỗi lần đọc, nên một bước tốn thời gian gần như cũ nhưng cho ra $$b$$ token ([[Inference Serving]]). Cách này có giới hạn, vì mỗi người dùng có một [[KV Cache]] riêng cũng phải đọc ở mọi bước. Khi tổng các cache của batch lớn hơn 14 GB trọng số, phần lớn thời gian sẽ dành cho việc đọc chúng.
- **Nhiều token hơn cho mỗi bước**: [[Inference Serving|Speculative Decoding]] để một mô hình nhỏ, nhanh đoán trước vài token tiếp theo; mô hình lớn sau đó kiểm tra tất cả chỉ trong một lượt đi qua trọng số và giữ lại những token đúng.

Cách làm ở đây, đếm số byte phải đi qua đường truyền chậm nhất rồi chia cho tốc độ của nó, sẽ trở lại trong nhiều ghi chú tiếp theo của notebook này.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình 7B ở bf16 không vừa bộ nhớ cùng với KV cache của nó, nên có người để trọng số trong bộ nhớ host và truyền chúng qua PCIe 4.0 x16 (32 GB/s) cho mỗi token. Tốc độ sinh token đạt được bao nhiêu?</summary>

Mỗi token cần toàn bộ 14 GB trọng số, và $$14 / 32 \approx 0.44$$ s cho một token, tức khoảng 2 token mỗi giây, so với 140 khi đọc từ HBM. Vì vậy mô hình không vừa thì được chia ra nhiều GPU chứ không truyền từ bộ nhớ host, và việc chuyển dữ liệu sang host (offload) chỉ được dùng khi phần truyền có thể chạy chồng với việc khác.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Kernel A, khởi chạy với ít thread, chỉ đạt 20% băng thông HBM. Kernel B đạt 95% nhưng vẫn chạy quá lâu. Kernel nào nhanh lên khi có thêm thread hoặc thêm các lệnh đọc độc lập?</summary>

Chỉ A. Nó có quá ít byte "đang trên đường" để che độ trễ, nên theo định luật Little, thêm lệnh đọc cùng đang trên đường sẽ tăng băng thông của nó. B đã dùng gần hết băng thông có được; thêm việc song song không giúp gì, cách duy nhất là di chuyển ít byte hơn: gộp kernel, dùng lại dữ liệu bằng tiling, hoặc kiểu dữ liệu nhỏ hơn ([Băng thông và độ trễ là hai giới hạn khác nhau](#bandwidth-and-latency-are-different-limits)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Thread $$i$$ của một warp đọc phần tử fp32 thứ $$32i$$ thay vì phần tử thứ $$i$$. Warp vẫn chỉ dùng 128 byte, vậy tốc độ có như cũ không?</summary>

Không. Bộ nhớ trả dữ liệu theo từng sector 32 byte, và 4 byte của mỗi thread giờ rơi vào một sector khác nhau, nên warp phải lấy $$32 \times 32 = 1024$$ byte để dùng 128: băng thông hiệu dụng giảm 8 lần. Đọc liền nhau, hoặc gọi `.contiguous()` để sao chép lại sau một phép chuyển vị, sẽ khôi phục truy cập coalesced ([Kiểu truy cập](#access-patterns-and-coalescing)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Decode mô hình 7B ở bf16 cho một người dùng trên A100 đạt khoảng 140 token/s. Phục vụ cùng lúc 8 người dùng thì tổng tốc độ cỡ bao nhiêu, và cuối cùng cái gì giới hạn nó?</summary>

Mỗi trọng số đọc từ HBM giờ được dùng cho 8 token, còn mỗi bước vẫn mất khoảng 7 ms, nên tổng tốc độ vào khoảng $$8 \times 140 \approx 1100$$ token/s, trong khi mỗi người dùng vẫn thấy khoảng 140. KV cache, thứ mà mỗi chuỗi phải đọc ở mọi bước, tăng theo batch và dần chiếm phần lớn số byte của mỗi bước.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Giả sử một lần đọc HBM trên H100 cũng mất khoảng 425 ns. Cần bao nhiêu byte "đang trên đường" để giữ cho 3.35 TB/s luôn bận, và tính ra mỗi SM bao nhiêu (132 SM)?</summary>

Theo định luật Little, $$3.35 \times 10^{12} \times 425 \times 10^{-9} \approx 1.4$$ MB, khoảng 10.8 KB mỗi SM, so với 7.9 KB trên A100. Bộ nhớ càng nhanh thì càng cần nhiều việc song song mới đạt được băng thông của nó, nên trên GPU mới, các kernel chạy trên tensor nhỏ dùng được phần băng thông còn nhỏ hơn nữa.

</details>

## Tìm hiểu thêm {#learn-more}

- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): mục "memory bandwidth" và lý do việc gộp toán tử (operator fusion) có ích.
- [FlashAttention paper](https://arxiv.org/abs/2205.14135): Hình 1 (trái) và Mục 2.1 tóm tắt phân cấp bộ nhớ GPU và cách thiết kế "IO-aware" khai thác nó.
- [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/): mục "GPU Memory" trong mô hình lập trình, và mục "Memory Performance" về các kiểu truy cập bộ nhớ (coalescing, bank conflict của shared memory).
- [CS149 Parallel Computing](https://gfxcourses.stanford.edu/cs149/): các bài giảng về kiến trúc GPU, che độ trễ và các chương trình bị giới hạn bởi băng thông.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Độ trễ và băng thông đo trên một core của CPU máy chủ (mỗi core có L1 32 KB và L2 512 KB, L3 32 MB dùng chung cho 8 core).

(a) Độ trễ: địa chỉ của mỗi lần đọc lấy từ kết quả lần đọc trước, theo thứ tự ngẫu nhiên, nên không có gì chạy chồng lên nhau được. Thời gian mỗi lần đọc tăng thành bậc tại từng kích thước cache, từ 1.1 ns ở L1 đến 109 ns từ DRAM, chênh nhau 100 lần.

(b) Băng thông: phép cộng tuần tự phát ra các lệnh đọc độc lập, được core giữ cho luôn đang trên đường, với sự trợ giúp của bộ nạp trước (prefetcher, mạch đoán xem dữ liệu nào sắp cần và yêu cầu sớm). Băng thông chỉ giảm từ 80 GB/s ở L1 xuống 22 GB/s từ DRAM, chênh 3.6 lần. Theo định luật Little, để đạt mức đó cần khoảng 22 GB/s × 109 ns ≈ 2.4 KB, tức chừng 38 cache line 64 byte, đang trên đường.

(c) Phiên bản CPU của [coalescing](#access-patterns-and-coalescing): bộ nhớ luôn chuyển nguyên cả line 64 byte, nên đọc một số 8 byte sau mỗi bước nhảy (khoảng cách giữa các số được đọc) sẽ phí phần còn lại của line. Băng thông hữu ích giảm từ 20 GB/s khi đọc các từ liền nhau xuống 3.7 GB/s ở bước nhảy 64 byte, sát với đường nét đứt (tốc độ DRAM × phần được dùng của mỗi line), và xuống khoảng 2 GB/s với bước nhảy lớn hơn (1.1 GB/s ở bước nhảy 4,096 byte).

</div>
