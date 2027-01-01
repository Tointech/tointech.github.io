---
title: Profiling and Speeding Up Training
subtitle: "Tìm chỗ chậm và tăng tốc huấn luyện"
updated: 2027-01-01
order: 3
tags: [scaling, performance]
aliases: [Profiling, Performance Profiling, PyTorch Profiler, Amdahl's Law]
---
> **Vì sao quan trọng?** Cùng một mô hình, cùng một GPU, mỗi bước có thể mất 1000 ms hoặc 90 ms mà phần toán không đổi. Mười một lần chênh lệch đó là khoảng cách giữa một thí nghiệm mỗi tuần và một, hai thí nghiệm mỗi ngày. Nhưng phần lớn mẹo tăng tốc không giúp gì cho phần lớn công việc, vì mỗi mẹo chỉ chữa một nút thắt, còn nút thắt của bạn có thể nằm chỗ khác. Bài này nói về việc tìm nút thắt trước: đo thời gian trên GPU sao cho đúng, biết mình còn cách giới hạn bao xa, đọc trace ra sao, triệu chứng nào dùng cách chữa nào, và khi nào thì dừng.

**Cần biết trước:** [[Arithmetic Intensity and the Roofline Model]] · [[Monitoring GPUs]] · [[Kernels and Compilers]] · [[FLOPs and Memory of a Transformer]] · [[Mixed-Precision Training]]<br>**Đọc tiếp:** [[Data Loading and Storage]] · [[Data Parallelism]] · [[Activation Checkpointing]] · [[Reimplementing a Paper]]
{: .nb-path}

## Chẩn đoán trước khi chữa {#diagnose-before-you-treat}

Xét riêng trên GPU, một bước huấn luyện có thể chậm vì ba lý do. Nó **compute-bound** (bị giới hạn bởi tính toán) khi các đơn vị số học là chỗ nghẽn, **memory-bound** (bị giới hạn bởi bộ nhớ) khi việc chuyển dữ liệu giữa bộ nhớ GPU và chip là chỗ nghẽn, và **overhead-bound** (bị giới hạn bởi chi phí phụ) khi GPU phải chờ CPU khởi chạy việc tiếp theo. He (2022) đã làm cách chia này trở nên phổ biến, còn [[Kernels and Compilers#Three ways to be slow|Kernels and Compilers]] rút ra công thức cho nó. Trong công việc thật còn hai kiểu chờ nữa nằm ngoài mô hình: chờ batch tiếp theo (**nghẽn dữ liệu**, data stall) và chờ các GPU khác (**truyền thông**, hoặc một GPU cùng nhóm chạy chậm).

Cần phân biệt vì cách chữa của trường hợp này không dùng được cho trường hợp kia. GPU có gấp đôi FLOP/s không giúp gì cho công việc đang chờ Python. Thêm worker nạp dữ liệu không giúp gì khi attention đang chạy sai độ chính xác. Vì vậy việc này có thứ tự cố định: đo một bước, so với mức phần cứng làm được, tìm chỗ chờ lớn nhất, sửa đúng một chỗ đó, rồi đo lại. Hình 1 tóm quy trình vào một trang. Nó đi từ ngoài vào trong, vì các câu hỏi đầu vừa rẻ vừa loại được nhiều nguyên nhân nhất.

<figure class="nb-fig">
<svg viewBox="0 0 680 390" width="680" role="img" aria-label="Sơ đồ bốn câu hỏi theo thứ tự: nghẽn dữ liệu, truyền thông, chi phí phụ, hiệu quả kernel; nếu mọi câu trả lời là không thì công việc compute-bound">
<rect class="f1" fill-opacity="0.18" x="10" y="8" width="300" height="40"/>
<rect class="ax thin" x="10" y="8" width="300" height="40"/>
<text class="t tc" x="160" y="25">Mốc: thời gian bước ổn định,</text>
<text class="t tc" x="160" y="41">số token hoặc ảnh mỗi giây, MFU</text>
<line class="ax" x1="160" y1="48" x2="160" y2="70"/>
<path class="ax" d="M156.0,64L160.0,70L164.0,64"/>
<rect class="ax thin" x="10" y="70" width="300" height="44"/>
<text class="t tc" x="160" y="88">1. Huấn luyện trên một batch có sẵn:</text>
<text class="t tc" x="160" y="105">bước có nhanh hơn hẳn không?</text>
<line class="ax" x1="310" y1="92" x2="370" y2="92"/>
<path class="ax" d="M364,88L370,92L364,96"/>
<text class="ts tc" x="340" y="86">có</text>
<rect class="f2" fill-opacity="0.18" x="370" y="70" width="300" height="44"/>
<rect class="ax thin" x="370" y="70" width="300" height="44"/>
<text class="tb tc" x="520" y="88">Nghẽn dữ liệu</text>
<text class="ts tc" x="520" y="105">giải mã, tăng cường, ổ đĩa, worker</text>
<line class="ax" x1="160" y1="114" x2="160" y2="138"/>
<path class="ax" d="M156.0,132L160.0,138L164.0,132"/>
<text class="ts" x="168" y="130">không</text>
<rect class="ax thin" x="10" y="138" width="300" height="44"/>
<text class="t tc" x="160" y="156">2. Một GPU, cùng batch mỗi GPU:</text>
<text class="t tc" x="160" y="173">bước có nhanh hơn hẳn không?</text>
<line class="ax" x1="310" y1="160" x2="370" y2="160"/>
<path class="ax" d="M364,156L370,160L364,164"/>
<text class="ts tc" x="340" y="154">có</text>
<rect class="f2" fill-opacity="0.18" x="370" y="138" width="300" height="44"/>
<rect class="ax thin" x="370" y="138" width="300" height="44"/>
<text class="tb tc" x="520" y="156">Truyền thông hoặc straggler</text>
<text class="ts tc" x="520" y="173">chồng lấp, lệch tải, một rank chậm</text>
<line class="ax" x1="160" y1="182" x2="160" y2="206"/>
<path class="ax" d="M156.0,200L160.0,206L164.0,200"/>
<text class="ts" x="168" y="198">không</text>
<rect class="ax thin" x="10" y="206" width="300" height="44"/>
<text class="t tc" x="160" y="224">3. Mở trace: có khoảng trống</text>
<text class="t tc" x="160" y="241">trên hàng GPU không?</text>
<line class="ax" x1="310" y1="228" x2="370" y2="228"/>
<path class="ax" d="M364,224L370,228L364,232"/>
<text class="ts tc" x="340" y="222">có</text>
<rect class="f2" fill-opacity="0.18" x="370" y="206" width="300" height="44"/>
<rect class="ax thin" x="370" y="206" width="300" height="44"/>
<text class="tb tc" x="520" y="224">Chi phí phụ hoặc đồng bộ ẩn</text>
<text class="ts tc" x="520" y="241">kernel tí hon, .item(), graph break</text>
<line class="ax" x1="160" y1="250" x2="160" y2="274"/>
<path class="ax" d="M156.0,268L160.0,274L164.0,268"/>
<text class="ts" x="168" y="266">không</text>
<rect class="ax thin" x="10" y="274" width="300" height="44"/>
<text class="t tc" x="160" y="292">4. Hàng GPU kín: có nhiều thời gian</text>
<text class="t tc" x="160" y="309">ngoài matmul, hoặc matmul chậm?</text>
<line class="ax" x1="310" y1="296" x2="370" y2="296"/>
<path class="ax" d="M364,292L370,296L364,300"/>
<text class="ts tc" x="340" y="290">có</text>
<rect class="f2" fill-opacity="0.18" x="370" y="274" width="300" height="44"/>
<rect class="ax thin" x="370" y="274" width="300" height="44"/>
<text class="tb tc" x="520" y="292">Hiệu quả kernel</text>
<text class="ts tc" x="520" y="309">độ chính xác, attention gộp, fusion, shape</text>
<line class="ax" x1="160" y1="318" x2="160" y2="342"/>
<path class="ax" d="M156.0,336L160.0,342L164.0,336"/>
<text class="ts" x="168" y="334">không</text>
<rect class="f3" fill-opacity="0.2" x="10" y="342" width="300" height="40"/>
<rect class="ax thin" x="10" y="342" width="300" height="40"/>
<text class="t tc" x="160" y="359">Compute-bound: bớt FLOP, hạ độ</text>
<text class="t tc" x="160" y="375">chính xác, thêm GPU, hoặc dừng ở đây</text>
<text class="ts" x="370" y="359">Sau mỗi lần sửa: đo lại và bắt đầu lại từ</text>
<text class="ts" x="370" y="375">câu hỏi 1. Nút thắt đã chuyển chỗ.</text>
</svg>
<figcaption>Hình 1. Quy trình chẩn đoán một công việc huấn luyện chậm. Hai câu hỏi đầu là hai thí nghiệm chỉ mất vài phút và không cần profiler. Sau đó mới đáng mở trace. Mỗi lần sửa xong, hãy bắt đầu lại: gỡ một nút thắt sẽ làm lộ ra nút thắt kế tiếp. (sơ đồ)</figcaption>
</figure>

**Câu hỏi 1** chỉ cần một thay đổi: giữ một batch thật trong bộ nhớ GPU và huấn luyện lặp lại trên nó. Loss khi đó vô nghĩa, nhưng thời gian bước thì có nghĩa. Nếu bước giảm từ 200 xuống 120 ms thì 80 ms của mỗi bước là do pipeline đầu vào, và dù bạn sửa mô hình thế nào cũng không lấy lại được phần đó. Cách chữa nằm ở [[Data Loading and Storage]].

**Chi phí phụ cũng có phép thử nhanh.** Nó không tăng theo batch, còn tính toán và lưu lượng bộ nhớ thì có. Hãy tăng gấp đôi batch: nếu bước chỉ dài thêm 10% thì nhiều khả năng bạn đang overhead-bound (He, 2022).

## Đo cho đúng {#measure-correctly}

**Đồng hồ nói dối.** **Kernel** là một hàm chạy trên GPU. Khi Python gọi một phép toán PyTorch trên tensor GPU, CPU chỉ đưa kernel vào hàng đợi rồi trả về ngay. Đồng hồ đọc ngay sau đó đo tốc độ bạn *xếp hàng* công việc, chứ không đo tốc độ công việc chạy. Hãy gọi `torch.cuda.synchronize()` trước mỗi lần đọc đồng hồ, để CPU chờ đến khi hàng đợi trống.

Lỗi này có một vẻ ngoài quen thuộc. Đo riêng lượt forward, lượt backward và `loss.item()` mà không đồng bộ: hai phần đầu trông gần như miễn phí, còn `.item()` có vẻ mất 80 ms. `.item()` chẳng có lỗi gì. Nó là lời gọi đầu tiên cần một kết quả, nên toàn bộ thời gian chờ dồn vào nó.

**Các bước đầu không điển hình.** Bộ nhớ được cấp phát lần đầu, các thư viện được nạp, còn `torch.compile` có thể biên dịch mất vài phút. Hãy bỏ qua chúng.

**Các bước sau cũng dao động.** Một bài hướng dẫn của Hugging Face đo đi đo lại đúng một phép nhân ma trận: nó thường mất khoảng 580 µs, nhưng trung bình của năm lần là 1,084 µs vì có vài lần chạy chậm (Gosthipaty et al., 2026). Hãy báo cáo trung vị và một phân vị cao. Trung vị 100 ms với phân vị 95 là 400 ms nghĩa là thỉnh thoảng bị khựng, một vấn đề khác hẳn với 160 ms đều đặn.

```python
import time, torch

def time_steps(step_fn, warmup=20, steps=100):
    ms = []
    for i in range(warmup + steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        step_fn()                      # next batch, forward, backward, optimizer
        torch.cuda.synchronize()
        if i >= warmup:
            ms.append(1000 * (time.perf_counter() - t0))
    q = torch.tensor(ms).quantile(torch.tensor([0.5, 0.95]))
    return q[0].item(), q[1].item()    # median and 95th percentile, in ms
```

Chỉ dùng đoạn này để chẩn đoán: các lần đồng bộ khiến CPU không chạy trước được, nên vòng lặp này có thể chậm hơn vòng lặp thật một chút.

## Bạn còn cách giới hạn bao xa? {#how-far-from-the-limit-are-you}

### Vì sao utilization 100% chẳng chứng minh được bao nhiêu {#why-100-utilization-proves-little}

`nvidia-smi` định nghĩa GPU utilization là phần trăm thời gian có *một hoặc nhiều kernel* đang chạy. Nó không nói gì về việc kernel đó dùng bao nhiêu phần của chip. Giá trị thấp là báo động đáng tin; giá trị cao chẳng chứng minh được bao nhiêu ([[Monitoring GPUs]]).

Nó thậm chí có thể chỉ sai hướng. Hao et al. (2023) profile các mô hình của TorchBench, một bộ 84 mô hình dùng để kiểm thử PyTorch. Một mô hình văn bản giữ GPU hoạt động 98.0% thời gian khi huấn luyện và 44.7% khi inference trên cùng một đầu vào. Các tác giả lần ra nguyên nhân là độ chính xác: inference dùng số 16-bit nên các kernel xong sớm hơn, và GPU ngồi không trong lúc CPU đuổi theo. Cấu hình *chậm hơn* lại có utilization đẹp hơn.

Hình 2 cho thấy cả bộ. Phần nạp dữ liệu đã được loại ra, nên phần màu xám chủ yếu là chi phí phụ: GPU chờ Python, chờ framework, hoặc chờ phần việc làm trên CPU. Trung bình GPU chỉ hoạt động 56.8% thời gian huấn luyện.

<figure class="nb-fig">
<img src="/assets/img/notebook/profiling-torchbench-breakdown.png" alt="Các cột chồng cho khoảng 70 mô hình, sắp theo tỉ lệ thời gian GPU hoạt động. Các mô hình ngoài cùng bên trái, chủ yếu là Transformer lớn và vgg16, trên 90 phần trăm; các mô hình ở giữa như resnet50 gần 50 phần trăm; các mô hình học tăng cường và mô hình rất nhỏ bên phải gần 10 phần trăm. Một dải đỏ mỏng cho việc chuyển dữ liệu xuất hiện ở vài cột, phần còn lại màu xám là thời gian rảnh." width="680" loading="lazy">
<figcaption>Hình 2. Tỉ lệ thời gian huấn luyện mà GPU hoạt động (xanh dương), chép dữ liệu giữa CPU và GPU (đỏ) hoặc rảnh (xám), cho các mô hình TorchBench trên một A100 với PyTorch ở chế độ eager. Không tính phần nạp dữ liệu. Phần lớn mô hình ngôn ngữ giữ cho GPU bận rộn; nhiều mô hình phát hiện vật thể và các mô hình học tăng cường nhỏ thì không.
<span class="nb-credit">Nguồn: Hao et al. (2023), <a href="https://arxiv.org/abs/2304.14226">TorchBench: Benchmarking PyTorch with High API Surface Coverage</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

### Đo bằng MFU {#measuring-with-mfu}

**Model FLOPs utilization** (MFU), được đưa ra cùng PaLM (Chowdhery et al., 2022), lấy số FLOP mỗi giây mà mô hình cần ở tốc độ hiện tại chia cho mức đỉnh của phần cứng:

$$
\text{MFU} = \frac{\text{FLOPs per token} \times \text{tokens per second}}{\text{number of GPUs} \times \text{peak FLOP/s}} .
$$

**Ví dụ.** Huấn luyện một Transformer tốn khoảng 6 FLOP cho mỗi tham số trên mỗi token, cộng một số hạng cho attention ([[FLOPs and Memory of a Transformer]]). Với GPT-2 small, có 124 triệu tham số và ngữ cảnh 1024 token, đó là 0.86 GFLOP mỗi token. Một batch $$16 \times 1024$$ token tốn 14.1 TFLOP. A100 có đỉnh 312 TFLOP/s ở bf16, nên không bước nào có thể ngắn hơn $$14.1/312 = 45$$ ms. Nếu bạn đo được 300 ms thì MFU là $$45/300 = 15\%$$: vẫn còn hơn sáu lần để lấy, mà không phải mua gì thêm.

Bao nhiêu là tốt? PaLM 540B đạt 46.2% trên TPU, còn một mô hình 7B được tinh chỉnh kỹ đạt 57% trên 128 A100, sau đó 68% nhờ `torch.compile`. Công việc thông thường thấp hơn nhiều. Trên một cụm máy lớn của NVIDIA, các công việc huấn luyện LLM đạt trung bình 17.2% theo một thước đo phần cứng rất gần với MFU (NVIDIA, 2026). Dưới 50% là chuyện bình thường, không phải lỗi.

Hai điều cần cẩn thận. Hãy dùng đỉnh *dense* của đúng độ chính xác bạn chạy, đừng dùng con số "with sparsity", vốn cao gấp đôi. Và MFU là công cụ chẩn đoán, không phải mục tiêu: một mô hình rộng hơn có thể làm nó tăng trong khi huấn luyện chậm đi. Mục tiêu là thời gian để đạt một kết quả cho trước.

## Đọc một trace {#read-a-trace}

**Trace** là dòng thời gian của mọi việc CPU và GPU đã làm trong vài bước. [[Monitoring GPUs]] có sẵn công thức ghi trace bằng `torch.profiler`; mở file đó ở ui.perfetto.dev. Hãy nhìn hàng GPU trước, và chỉ nhìn các khoảng trống của nó. Hình 3 cho thấy những hình dạng đáng chú ý.

<figure class="nb-fig">
<svg viewBox="0 0 660 384" width="660" role="img" aria-label="Năm trace sơ đồ của một bước huấn luyện: khỏe mạnh, nghẽn dữ liệu, chi phí phụ, đồng bộ ẩn, straggler">
<text class="tb" x="8" y="14">khỏe mạnh</text>
<text class="ts" x="650" y="14" text-anchor="end">CPU chạy trước, hàng GPU kín</text>
<text class="ts" x="142" y="35" text-anchor="end">CPU</text>
<rect class="f1" fill-opacity="0.45" x="150" y="22" width="110" height="18"/>
<rect class="ax thin" x="150" y="22" width="110" height="18"/>
<text class="ts tc" x="205" y="35">khởi chạy</text>
<rect class="ax thin" x="260" y="22" width="390" height="18"/>
<text class="ts tc" x="455" y="35">chờ</text>
<text class="ts" x="142" y="57" text-anchor="end">GPU</text>
<rect class="f1" fill-opacity="0.45" x="160" y="44" width="200" height="18"/>
<rect class="ax thin" x="160" y="44" width="200" height="18"/>
<text class="ts tc" x="260" y="57">forward</text>
<rect class="f2" fill-opacity="0.45" x="360" y="44" width="240" height="18"/>
<rect class="ax thin" x="360" y="44" width="240" height="18"/>
<text class="ts tc" x="480" y="57">backward</text>
<rect class="f3" fill-opacity="0.45" x="600" y="44" width="50" height="18"/>
<rect class="ax thin" x="600" y="44" width="50" height="18"/>
<text class="ts tc" x="625" y="57">opt</text>
<text class="tb" x="8" y="88">nghẽn dữ liệu</text>
<text class="ts" x="650" y="88" text-anchor="end">mỗi bước một khoảng trống dài, dưới dataloader</text>
<text class="ts" x="142" y="109" text-anchor="end">CPU</text>
<rect class="ax thin" x="150" y="96" width="225" height="18"/>
<text class="ts tc" x="262.5" y="109">DataLoader __next__</text>
<rect class="f1" fill-opacity="0.45" x="375" y="96" width="60" height="18"/>
<rect class="ax thin" x="375" y="96" width="60" height="18"/>
<rect class="ax thin" x="435" y="96" width="215" height="18"/>
<text class="ts tc" x="542.5" y="109">chờ</text>
<text class="ts" x="142" y="131" text-anchor="end">GPU</text>
<rect class="f1" fill-opacity="0.45" x="385" y="118" width="100" height="18"/>
<rect class="ax thin" x="385" y="118" width="100" height="18"/>
<text class="ts tc" x="435" y="131">forward</text>
<rect class="f2" fill-opacity="0.45" x="485" y="118" width="130" height="18"/>
<rect class="ax thin" x="485" y="118" width="130" height="18"/>
<text class="ts tc" x="550" y="131">backward</text>
<rect class="f3" fill-opacity="0.45" x="615" y="118" width="35" height="18"/>
<rect class="ax thin" x="615" y="118" width="35" height="18"/>
<text class="ts tc" x="632.5" y="131">opt</text>
<text class="tb" x="8" y="162">chi phí phụ</text>
<text class="ts" x="650" y="162" text-anchor="end">nhiều kernel ngắn, sau mỗi kernel là một khoảng trống</text>
<text class="ts" x="142" y="183" text-anchor="end">CPU</text>
<rect class="f1" fill-opacity="0.45" x="150" y="170" width="35" height="18"/>
<rect class="ax thin" x="150" y="170" width="35" height="18"/>
<rect class="f1" fill-opacity="0.45" x="185" y="170" width="35" height="18"/>
<rect class="ax thin" x="185" y="170" width="35" height="18"/>
<rect class="f1" fill-opacity="0.45" x="220" y="170" width="35" height="18"/>
<rect class="ax thin" x="220" y="170" width="35" height="18"/>
<rect class="f1" fill-opacity="0.45" x="255" y="170" width="35" height="18"/>
<rect class="ax thin" x="255" y="170" width="35" height="18"/>
<rect class="f1" fill-opacity="0.45" x="290" y="170" width="35" height="18"/>
<rect class="ax thin" x="290" y="170" width="35" height="18"/>
<rect class="f1" fill-opacity="0.45" x="325" y="170" width="35" height="18"/>
<rect class="ax thin" x="325" y="170" width="35" height="18"/>
<rect class="f1" fill-opacity="0.45" x="360" y="170" width="35" height="18"/>
<rect class="ax thin" x="360" y="170" width="35" height="18"/>
<rect class="f1" fill-opacity="0.45" x="395" y="170" width="35" height="18"/>
<rect class="ax thin" x="395" y="170" width="35" height="18"/>
<rect class="f1" fill-opacity="0.45" x="430" y="170" width="35" height="18"/>
<rect class="ax thin" x="430" y="170" width="35" height="18"/>
<rect class="f1" fill-opacity="0.45" x="465" y="170" width="35" height="18"/>
<rect class="ax thin" x="465" y="170" width="35" height="18"/>
<rect class="f1" fill-opacity="0.45" x="500" y="170" width="35" height="18"/>
<rect class="ax thin" x="500" y="170" width="35" height="18"/>
<rect class="f1" fill-opacity="0.45" x="535" y="170" width="35" height="18"/>
<rect class="ax thin" x="535" y="170" width="35" height="18"/>
<rect class="f1" fill-opacity="0.45" x="570" y="170" width="35" height="18"/>
<rect class="ax thin" x="570" y="170" width="35" height="18"/>
<rect class="f1" fill-opacity="0.45" x="605" y="170" width="35" height="18"/>
<rect class="ax thin" x="605" y="170" width="35" height="18"/>
<text class="ts" x="142" y="205" text-anchor="end">GPU</text>
<rect class="f1" fill-opacity="0.45" x="176" y="192" width="9" height="18"/>
<rect class="ax thin" x="176" y="192" width="9" height="18"/>
<rect class="f1" fill-opacity="0.45" x="211" y="192" width="9" height="18"/>
<rect class="ax thin" x="211" y="192" width="9" height="18"/>
<rect class="f1" fill-opacity="0.45" x="246" y="192" width="9" height="18"/>
<rect class="ax thin" x="246" y="192" width="9" height="18"/>
<rect class="f1" fill-opacity="0.45" x="281" y="192" width="9" height="18"/>
<rect class="ax thin" x="281" y="192" width="9" height="18"/>
<rect class="f1" fill-opacity="0.45" x="316" y="192" width="9" height="18"/>
<rect class="ax thin" x="316" y="192" width="9" height="18"/>
<rect class="f1" fill-opacity="0.45" x="351" y="192" width="9" height="18"/>
<rect class="ax thin" x="351" y="192" width="9" height="18"/>
<rect class="f1" fill-opacity="0.45" x="386" y="192" width="9" height="18"/>
<rect class="ax thin" x="386" y="192" width="9" height="18"/>
<rect class="f1" fill-opacity="0.45" x="421" y="192" width="9" height="18"/>
<rect class="ax thin" x="421" y="192" width="9" height="18"/>
<rect class="f1" fill-opacity="0.45" x="456" y="192" width="9" height="18"/>
<rect class="ax thin" x="456" y="192" width="9" height="18"/>
<rect class="f1" fill-opacity="0.45" x="491" y="192" width="9" height="18"/>
<rect class="ax thin" x="491" y="192" width="9" height="18"/>
<rect class="f1" fill-opacity="0.45" x="526" y="192" width="9" height="18"/>
<rect class="ax thin" x="526" y="192" width="9" height="18"/>
<rect class="f1" fill-opacity="0.45" x="561" y="192" width="9" height="18"/>
<rect class="ax thin" x="561" y="192" width="9" height="18"/>
<rect class="f1" fill-opacity="0.45" x="596" y="192" width="9" height="18"/>
<rect class="ax thin" x="596" y="192" width="9" height="18"/>
<rect class="f1" fill-opacity="0.45" x="631" y="192" width="9" height="18"/>
<rect class="ax thin" x="631" y="192" width="9" height="18"/>
<text class="tb" x="8" y="236">đồng bộ ẩn</text>
<text class="ts" x="650" y="236" text-anchor="end">hàng đợi cạn ở cùng một dòng code mỗi bước</text>
<text class="ts" x="142" y="257" text-anchor="end">CPU</text>
<rect class="f1" fill-opacity="0.45" x="150" y="244" width="40" height="18"/>
<rect class="ax thin" x="150" y="244" width="40" height="18"/>
<rect class="ax thin" x="190" y="244" width="160" height="18"/>
<text class="ts tc" x="270" y="257">.item(): chờ</text>
<rect class="f2" fill-opacity="0.45" x="350" y="244" width="70" height="18"/>
<rect class="ax thin" x="350" y="244" width="70" height="18"/>
<text class="ts tc" x="385" y="257">khởi chạy</text>
<rect class="ax thin" x="420" y="244" width="230" height="18"/>
<text class="ts tc" x="535" y="257">chờ</text>
<text class="ts" x="142" y="279" text-anchor="end">GPU</text>
<rect class="f1" fill-opacity="0.45" x="160" y="266" width="190" height="18"/>
<rect class="ax thin" x="160" y="266" width="190" height="18"/>
<text class="ts tc" x="255" y="279">forward</text>
<rect class="f2" fill-opacity="0.45" x="380" y="266" width="220" height="18"/>
<rect class="ax thin" x="380" y="266" width="220" height="18"/>
<text class="ts tc" x="490" y="279">backward</text>
<rect class="f3" fill-opacity="0.45" x="600" y="266" width="50" height="18"/>
<rect class="ax thin" x="600" y="266" width="50" height="18"/>
<text class="ts tc" x="625" y="279">opt</text>
<text class="tb" x="8" y="310">straggler</text>
<text class="ts" x="650" y="310" text-anchor="end">rank chậm chờ ít nhất trong all-reduce</text>
<text class="ts" x="142" y="331" text-anchor="end">GPU rank 0</text>
<rect class="f1" fill-opacity="0.45" x="150" y="318" width="300" height="18"/>
<rect class="ax thin" x="150" y="318" width="300" height="18"/>
<text class="ts tc" x="300" y="331">tính toán</text>
<rect class="ax thin" x="450" y="318" width="175" height="18"/>
<text class="ts tc" x="537.5" y="331">all-reduce (chủ yếu là chờ)</text>
<rect class="f3" fill-opacity="0.45" x="625" y="318" width="25" height="18"/>
<rect class="ax thin" x="625" y="318" width="25" height="18"/>
<text class="ts" x="142" y="353" text-anchor="end">GPU rank 1</text>
<rect class="f1" fill-opacity="0.45" x="150" y="340" width="425" height="18"/>
<rect class="ax thin" x="150" y="340" width="425" height="18"/>
<text class="ts tc" x="362.5" y="353">tính toán</text>
<rect class="ax thin" x="575" y="340" width="50" height="18"/>
<text class="ts tc" x="600" y="353">all-r.</text>
<rect class="f3" fill-opacity="0.45" x="625" y="340" width="25" height="18"/>
<rect class="ax thin" x="625" y="340" width="25" height="18"/>
<text class="ts" x="150" y="380">thời gian →</text>
</svg>
<figcaption>Hình 3. Các vấn đề thường gặp trông ra sao trong trace của một bước. Ô trắng là chờ đợi. Ở bước khỏe mạnh, CPU khởi chạy xong sớm và hàng GPU không có khoảng trống. Ở cặp cuối, hai GPU (gọi là <strong>rank</strong>) có tổng thời gian như nhau, và thủ phạm là rank 1, rank chờ ít nhất. (sơ đồ)</figcaption>
</figure>

Một ô `cudaDeviceSynchronize` dài trên hàng CPU không phải là làm việc: CPU đang chờ GPU. Ở cuối bước, đó là điều bạn muốn. Ở giữa bước, nó đánh dấu một lần **đồng bộ ẩn**, tức một dòng code nào đó cần giá trị của tensor trên CPU: `.item()`, `.cpu()`, `print(loss)`, hay một `if` dựa trên tensor. Mỗi bước một lần thì vô hại. Mỗi lớp một lần thì không, vì CPU không bao giờ chạy trước được. Hãy giữ các thống kê dưới dạng tensor GPU và đọc chúng mỗi 50 bước.

Nếu hàng GPU đã kín, hãy đọc tên kernel. Trên A100, `s16816gemm` là phép nhân ma trận 16-bit trên Tensor Core, đơn vị được làm riêng cho việc này; `sgemm` trơn là phép nhân 32-bit trên các nhân thường, chậm hơn nhiều lần. Cách này bắt được lỗi sai độ chính xác mà không biểu đồ utilization nào cho thấy.

Profiler là lựa chọn đầu tiên, nhưng không phải duy nhất:

| Câu hỏi | Công cụ |
|---|---|
| Phép toán nào chậm, và khoảng trống nằm ở đâu? | `torch.profiler`, 3 đến 5 bước |
| CPU, các worker dữ liệu và GPU cùng làm gì? | Nsight Systems: `nsys profile` |
| Python tốn thời gian ở đâu, hay kẹt ở đâu? | `py-spy dump --pid PID`, `py-spy record -o cpu.svg --pid PID` |
| Vì sao `torch.compile` không giúp bao nhiêu? | `TORCH_LOGS="graph_breaks,recompiles" python train.py` |
| Cái gì chiếm bộ nhớ GPU? | [memory snapshot](https://pytorch.org/blog/understanding-gpu-memory-1/), xem ở pytorch.org/memory_viz |

## Các cách chữa thường dùng, kèm số đo {#the-usual-fixes-with-measured-evidence}

Chuỗi cải tiến được ghi lại rõ nhất là bài giảng năm 2024 của Karpathy, dựng lại GPT-2 small trên một A100. Hình 4 liệt kê các thời gian bước ông báo cáo và MFU tương ứng.

<figure class="nb-fig">
<svg viewBox="0 0 650 212" width="650" role="img" aria-label="Biểu đồ cột: thời gian bước giảm từ 1000 ms xuống 90 ms qua sáu thay đổi, MFU tăng từ 4.5 lên 50.2 phần trăm">
<text class="tb" x="190" y="16">thời gian mỗi bước</text>
<text class="tb" x="640" y="16" text-anchor="end">MFU</text>
<text class="t" x="182" y="40" text-anchor="end">mốc FP32</text>
<rect class="f2" fill-opacity="0.5" x="190" y="26" width="330" height="19"/>
<rect class="ax thin" x="190" y="26" width="330" height="19"/>
<text class="t" x="526" y="40">1000 ms</text>
<text class="t" x="640" y="40" text-anchor="end">4.5%</text>
<text class="t" x="182" y="66" text-anchor="end">TF32 matmuls</text>
<rect class="f1" fill-opacity="0.5" x="190" y="52" width="109.89" height="19"/>
<rect class="ax thin" x="190" y="52" width="109.89" height="19"/>
<text class="t" x="305.89" y="66">333 ms</text>
<text class="t" x="640" y="66" text-anchor="end">13.6%</text>
<text class="t" x="182" y="92" text-anchor="end">bf16 autocast</text>
<rect class="f1" fill-opacity="0.5" x="190" y="78" width="99" height="19"/>
<rect class="ax thin" x="190" y="78" width="99" height="19"/>
<text class="t" x="295" y="92">300 ms</text>
<text class="t" x="640" y="92" text-anchor="end">15.1%</text>
<text class="t" x="182" y="118" text-anchor="end">torch.compile</text>
<rect class="f1" fill-opacity="0.5" x="190" y="104" width="42.9" height="19"/>
<rect class="ax thin" x="190" y="104" width="42.9" height="19"/>
<text class="t" x="238.9" y="118">130 ms</text>
<text class="t" x="640" y="118" text-anchor="end">34.7%</text>
<text class="t" x="182" y="144" text-anchor="end">attention gộp</text>
<rect class="f1" fill-opacity="0.5" x="190" y="130" width="31.68" height="19"/>
<rect class="ax thin" x="190" y="130" width="31.68" height="19"/>
<text class="t" x="227.68" y="144">96 ms</text>
<text class="t" x="640" y="144" text-anchor="end">47.0%</text>
<text class="t" x="182" y="170" text-anchor="end">vocab 50257 → 50304</text>
<rect class="f1" fill-opacity="0.5" x="190" y="156" width="30.69" height="19"/>
<rect class="ax thin" x="190" y="156" width="30.69" height="19"/>
<text class="t" x="226.69" y="170">93 ms</text>
<text class="t" x="640" y="170" text-anchor="end">48.6%</text>
<text class="t" x="182" y="196" text-anchor="end">AdamW gộp</text>
<rect class="f1" fill-opacity="0.5" x="190" y="182" width="29.7" height="19"/>
<rect class="ax thin" x="190" y="182" width="29.7" height="19"/>
<text class="t" x="225.7" y="196">90 ms</text>
<text class="t" x="640" y="196" text-anchor="end">50.2%</text>
</svg>
<figcaption>Hình 4. Thời gian một bước huấn luyện GPT-2 small (124M) trên một A100 khi lần lượt thêm sáu thay đổi, và MFU tương ứng so với đỉnh bf16 312 TFLOP/s. <span class="nb-credit">Dữ liệu: thời gian bước lấy từ danh sách chương của A. Karpathy (2024), <a href="https://youtu.be/l8pRSuU81PU">Let's reproduce GPT-2 (124M)</a>; MFU tính trong bài này. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

Hãy hỏi mỗi thay đổi đã chữa giới hạn nào, và các con số sẽ tự giải thích.

- **FP32 sang TF32: 3.0×.** Mốc ban đầu đạt 14.1 TFLOP/s. Đó chỉ là 4.5% của đỉnh bf16, nhưng là 72% của mức 19.5 TFLOP/s mà A100 có cho số học 32-bit không dùng Tensor Core. Công việc đã compute-bound, nhưng *trên nhầm đơn vị tính*. Một dòng `torch.set_float32_matmul_precision("high")` chuyển các phép nhân ma trận sang đúng đơn vị.
- **TF32 sang bf16: 1.1×.** Đỉnh lại tăng gấp đôi, nhưng bước gần như không nhúc nhích. Phép nhân ma trận không còn là nút thắt. Đổi kiểu nghẽn nhìn từ ngoài là như vậy đó. Xem [[Mixed-Precision Training]].
- **`torch.compile`: 2.3×.** Lúc này thời gian nằm ở lưu lượng bộ nhớ và các lần khởi chạy kernel. Trình biên dịch gộp các chuỗi phép toán nhỏ, nên ít lần khởi chạy hơn và dữ liệu qua bộ nhớ GPU ít lần hơn.
- **Attention gộp: 1.35×.** `F.scaled_dot_product_attention` thay cho vài kernel vốn ghi ra rồi đọc lại một ma trận điểm số lớn ([[FlashAttention]]).
- **Từ vựng 50,257 lên 50,304, và optimizer gộp: mỗi thứ 3%.** Kích thước mới là bội của 128, vừa với cỡ khối mà các kernel ưa dùng; `AdamW(..., fused=True)` cập nhật nhiều tensor trong một kernel.

Đừng mong cùng các hệ số đó ở nơi khác. Trên hơn 180 mô hình, `torch.compile` cho trung bình nhân 1.41× khi huấn luyện (Ansel et al., 2024). Với các mô hình 7B đến 70B, nhóm PyTorch và IBM đo được 10% đến 23%.

Hai cách chữa nữa cũng hay dùng đến.

- **Chuỗi có độ dài thay đổi.** Một batch đắt bằng chuỗi dài nhất của nó. Với các độ dài 100, 120, 130 và 900, thêm padding cho đủ 900 nghĩa là 3,600 vị trí cho 1,250 token thật: 65% công việc bị lãng phí. Hãy gom các độ dài gần nhau vào một batch (**bucketing**) hoặc xếp nhiều chuỗi vào một hàng (**packing**), cách đã tăng gấp đôi tốc độ một giai đoạn pretraining của BERT (Krell et al., 2021).
- **Batch lớn hơn.** Nó tăng thông lượng cho đến khi các ma trận đủ lớn. Nhưng nó cũng làm thay đổi quá trình tối ưu: thêm 30% ảnh mỗi giây vẫn là lỗ nếu sau đó bạn cần thêm 40% số epoch.

Nếu cấu hình nhanh không vừa bộ nhớ, [[Activation Checkpointing]] đổi thời gian lấy chỗ. Hãy dùng mức ít nhất đủ để đạt batch bạn cần.

## Profiling nhiều GPU {#profiling-several-gpus}

Trong huấn luyện đồng bộ, mọi GPU phải xong thì mới lấy trung bình gradient được, nên thời gian bước là một giá trị *lớn nhất*, không phải trung bình. GPU làm những GPU khác phải chờ gọi là **straggler**.

Những lần khựng hiếm hoi cộng dồn rất nhanh. Giả sử mỗi GPU trong 128 GPU khựng 500 bước một lần, mỗi GPU vào một lúc riêng:

1. Một GPU đi qua một bước mà không khựng với xác suất $$1 - 1/500 = 0.998$$.
2. Cả 128 GPU cùng đi qua bước đó mà không khựng với xác suất $$0.998^{128} \approx 0.77$$.
3. Vậy có ít nhất một GPU khựng, và làm mọi GPU khác phải chờ, ở $$1 - 0.77 = 23\%$$ số bước.

Lin et al. (2025) nghiên cứu 3,079 công việc huấn luyện LLM ở ByteDance, mỗi công việc ít nhất 128 GPU. Trong 42.5% số đó, straggler làm mất ít nhất 10%. Phần cứng hỏng hiếm khi là nguyên nhân. Các nguyên nhân phổ biến là công việc chia không đều, các chuỗi dài ngắn khác nhau, và bộ dọn rác (garbage collector) của Python làm mỗi tiến trình khựng vào một lúc khác nhau. Cho bộ dọn rác chạy ở cùng một bước trên mọi GPU đã cho thêm 12.6% ở một công việc.

Muốn tìm straggler, đừng so thời gian bước: nó giống nhau ở mọi nơi, vì ai cũng chờ GPU cuối cùng. Hãy so thời gian chờ trong all-reduce, phép giao tiếp lấy trung bình gradient. GPU chờ *ngắn nhất* là GPU chậm, vì nó đến sau cùng. Nếu mọi GPU đều nhau mà công việc vẫn mở rộng kém thì chính truyền thông là giới hạn; xem [[Data Parallelism]].

## Định luật Amdahl {#amdahls-law}

Làm một phần của bước nhanh hơn chỉ có ích đúng bằng tỉ trọng của phần đó. Lấy một bước 200 ms (số liệu tự đặt): 40 ms chờ dữ liệu, 100 ms nhân ma trận, 40 ms cho các phép toán theo phần tử và 20 ms cho optimizer. Một GPU nhân ma trận nhanh gấp đôi làm 100 ms kia giảm một nửa, còn 100 ms của các phần khác giữ nguyên. Bảng dưới so sánh cách này với các cách chữa khác.

| Cách chữa | Bước mới | Tăng tốc |
|---|---|---|
| GPU nhân ma trận nhanh gấp đôi | 40 + 50 + 40 + 20 = 150 ms | 1.33× |
| thêm worker nạp dữ liệu: hết chờ | 0 + 100 + 40 + 20 = 160 ms | 1.25× |
| gộp kernel: phép theo phần tử nhanh 4× | 40 + 100 + 10 + 20 = 170 ms | 1.18× |
| cả hai cách ngay trên | 0 + 100 + 10 + 20 = 130 ms | 1.54× |

Hai cách chữa phần mềm rẻ tiền thắng chiếc GPU đắt tiền. Hãy lập bảng này trước khi bỏ ra một ngày cho bất cứ việc gì.

Quy tắc tổng quát là **định luật Amdahl**. Nếu một phần $$p$$ của bước nhanh hơn $$s$$ lần và phần còn lại giữ nguyên, mức tăng tốc là

$$
S = \frac{1}{(1-p) + p/s} \;\le\; \frac{1}{1-p} .
$$

Ở hàng đầu, $$p = 100/200 = 0.5$$ và $$s = 2$$, nên $$S = 1/(0.5 + 0.25) = 1.33$$. Chặn trên ở vế phải là mức tăng tốc khi phần được cải thiện không còn tốn chút thời gian nào. Dù phép nhân ma trận nhanh đến đâu, bước này cũng không thể nhanh hơn quá $$1/(1 - 0.5) = 2$$ lần.

Định luật này giả định các phần chạy nối tiếp nhau. Thường thì chúng chồng lên nhau. Giả sử các worker dữ liệu cần 150 ms cho mỗi batch ở chế độ nền và GPU cần 200 ms. Phần nạp dữ liệu không hiện ra trong profile. Giảm một nửa thời gian GPU còn 100 ms thì bước thành 150 ms, không phải 100: phần nạp dữ liệu là nút thắt mới. Vì thế Hình 1 bảo bạn quay lại câu hỏi 1 sau mỗi lần sửa.

## Kiểm tra kết quả, rồi dừng {#check-the-result-then-stop}

**Chạy nhanh hơn mà học được ít hơn thì không phải là tăng tốc.** Biên dịch, kernel gộp và các thiết lập dataloader phải cho cùng con số, chỉ khác phần làm tròn: chạy vài trăm bước với cùng seed và so loss. Một cú nhảy hay một độ lệch cố định là bug. Chuyên gia cũng gặp: nhóm PyTorch và IBM thấy huấn luyện có compile và không compile không khớp nhau, và phải cùng nhau debug nhiều ngày. Thay đổi batch size, độ dài chuỗi hay thứ tự dữ liệu thì làm khác đi chính bài toán học, nên chỉ đánh giá chúng bằng *thời gian để đạt một chất lượng cố định*, qua vài seed.

**Biết mức trần thực tế.** Nhóm BLOOM tinh chỉnh hệ thống 384 GPU của họ từ dưới 100 lên 150 TFLOP/s mỗi GPU trong vài tuần. Họ biết rằng khoảng 155 là mức tốt nhất mà ai đó duy trì được trên phần cứng như vậy vào thời đó, nên họ dừng lại và bắt đầu huấn luyện (Bekman, 2023).

**Làm phép tính.** Rút ngắn 10% một lần chạy 4 ngày tiết kiệm 9.6 giờ, một lần. Nếu bạn mất hai ngày để làm việc đó, nó chỉ có lời khi bạn chạy lại nhiều lần. Giờ profiling đầu tiên gần như luôn có lời, vì sai độ chính xác hay dataloader đói dữ liệu làm mất cả mấy lần, chứ không phải vài phần trăm. Giờ thứ mười thì hiếm khi.

Một quy trình cho dự án mới:

1. Đo 100 bước ổn định và ước lượng MFU.
2. Lặp lại với một batch có sẵn, rồi với một GPU.
3. Bật mixed precision, attention gộp, `torch.compile` và optimizer gộp. Đo riêng từng cái.
4. Lấy một trace và giải thích mọi khoảng trống lớn.
5. Kiểm tra rằng đường loss không đổi, ghi các con số lại, rồi huấn luyện.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn đo được lượt forward 3 ms, lượt backward 5 ms và `loss.item()` 110 ms. Một đồng nghiệp đề nghị bỏ `loss.item()` để huấn luyện nhanh hơn 14 lần. Chuyện gì sẽ xảy ra?</summary>

Gần như không có gì. Hai con số đầu là thời gian *xếp hàng* các kernel; `.item()` là lời gọi đầu tiên phải chờ chúng, nên thời gian GPU của cả bước dồn vào nó. Bỏ nó đi thì việc chờ chuyển sang lần đồng bộ kế tiếp, và bước vẫn dài gần như cũ. Hãy đặt `torch.cuda.synchronize()` trước mỗi lần đọc đồng hồ để có cách chia thật ([Đo cho đúng](#measure-correctly)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">GPT-2 small (0.86 GFLOP mỗi token) huấn luyện ở 90,000 token/s trên một H100 có đỉnh bf16 dense 989 TFLOP/s. MFU là bao nhiêu, và `nvidia-smi` báo 99%: còn chỗ để cải thiện không?</summary>

Công việc làm $$0.86 \times 10^9 \times 9 \times 10^4 = 77$$ TFLOP/s, nên MFU là $$77/989 \approx 8\%$$. Còn rất nhiều chỗ. Con số 99% chỉ nói rằng gần như lúc nào cũng có một kernel đang chạy. Vì hàng GPU đã kín, hãy xem kernel nào đang chạy: sai độ chính xác, attention chưa gộp, hoặc nhiều phép theo phần tử memory-bound là những nguyên nhân dễ gặp.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trên 4 GPU, trace cho thấy thời gian all-reduce là 45, 44, 6 và 46 ms. Mọi rank báo cùng một thời gian bước. Bạn điều tra rank nào?</summary>

Rank thứ ba, với 6 ms. Một phép giao tiếp tập thể không thể xong trước khi rank cuối cùng đến, nên các rank đến sớm phải chờ và hiện all-reduce dài, còn straggler thấy mọi người đã sẵn sàng. Nó mất khoảng 40 ms trước phép giao tiếp đó: hãy so phần nạp dữ liệu, độ dài chuỗi, xung nhịp và tải CPU của nó với các rank khác.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Attention chiếm 30% của một bước. Một kernel mới làm nó nhanh gấp 3, nhưng bước chỉ ngắn đi 8%. Định luật Amdahl dự đoán bao nhiêu, và điều gì có thể giải thích chênh lệch?</summary>

Amdahl dự đoán $$1/(0.7 + 0.1) = 1.25$$×, tức bước ngắn đi 20%. Các lý do có thể: thứ gì đó vốn chạy song song, như dataloader hay truyền thông, giờ là đường dài nhất; kernel mới chỉ được dùng ở vài lớp, hoặc lùi về bản chậm với một số đầu vào; hoặc con số 30% lấy từ một lần chạy có chi phí của profiler. Hãy đo lại với một batch có sẵn và xem tên các kernel.

</details>

## Tìm hiểu thêm {#learn-more}

- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html) (2022): ba kiểu nghẽn; bài nên đọc đầu tiên.
- [Hugging Face, Profiling in PyTorch](https://huggingface.co/blog/torch-profiler) (2026): đọc các trace thật theo từng câu hỏi, có bảng tra nhanh.
- [Karpathy, Let's reproduce GPT-2 (124M)](https://youtu.be/l8pRSuU81PU), từ 1:22:18: mọi bước tăng tốc của Hình 4, làm trực tiếp.
- [Stanford CS336, Language Modeling from Scratch](https://cs336.stanford.edu/) (mùa xuân 2026): các bài giảng về tính toán tài nguyên, GPU và kernel; bài tập 2 bắt bạn profile Transformer của chính mình.
- [Bekman, Machine Learning Engineering](https://github.com/stas00/ml-engineering/blob/master/training/performance/README.md): sổ tay của người làm thực tế, có câu chuyện BLOOM.
- [PyTorch Performance Tuning Guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html): danh sách kiểm tra chính thức.
- [Maximizing Training Throughput with FSDP](https://pytorch.org/blog/maximizing-training/) và [phần tiếp theo với torch.compile](https://pytorch.org/blog/maximizing-training-throughput/) (2024): bảng MFU cho các mô hình 7B đến 70B.
- Các phép đo được trích trong bài: [TorchBench](https://arxiv.org/abs/2304.14226) (Hao et al., 2023), [PyTorch 2](https://pytorch.org/assets/pytorch2-2.pdf) (Ansel et al., 2024), [straggler ở ByteDance](https://arxiv.org/abs/2505.05713) (Lin et al., 2025), [sequence packing](https://arxiv.org/abs/2107.02027) (Krell et al., 2021), [PaLM](https://arxiv.org/abs/2204.02311) (Chowdhery et al., 2022), [utilization trên cả một cụm máy](https://developer.nvidia.com/blog/measure-gpu-compute-efficiency-at-scale-with-nvidia-tensor-flop-utilization/) (NVIDIA, 2026).
