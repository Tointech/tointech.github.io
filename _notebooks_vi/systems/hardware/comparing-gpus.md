---
title: Comparing GPUs
subtitle: "So sánh các GPU"
updated: 2027-01-01
order: 5
tags: [hardware, gpu]
aliases: [GPU Generations, A100, H100, A6000, A5000, Which GPU, VRAM, GPU Memory]
---
> **Vì sao quan trọng?** Cùng một script huấn luyện có thể chạy nhanh gấp năm lần trên GPU này so với GPU khác, hoặc không chạy nổi vì mô hình không vừa bộ nhớ. Gần như mọi thứ được quyết định bởi ba con số trên bảng thông số: card có bao nhiêu bộ nhớ (VRAM), bộ nhớ đó nhanh tới đâu (băng thông), và card làm được bao nhiêu FLOP nhân ma trận ở độ chính xác (precision) bạn dùng. Biết đọc ba con số đó, bạn có thể đoán trước, trước khi thuê bất cứ thứ gì, xem một job có vừa không, chạy mất bao lâu, và card nào đáng đồng tiền. Năm nào cũng có sản phẩm mới, nhưng bạn vẫn so sánh chúng theo cùng một cách.

**Cần biết trước:** [[How a GPU Works]] · [[Memory Hierarchy and Bandwidth]] · [[Arithmetic Intensity and the Roofline Model]] · [[Floating-Point Numbers]] · [[Mixed-Precision Training]]<br>**Đọc tiếp:** [[NVLink, PCIe and Interconnects]] · [[FLOPs and Memory of a Transformer]] · [[Fine-Tuning and LoRA]] · [[Inference Serving]] · [[Monitoring GPUs]]
{: .nb-path}

## Cùng một script, tốc độ khác nhau {#same-script-different-speeds}
Giả sử bạn fine-tune một mô hình trên một chiếc RTX A5000 ở lab, rồi trên một chiếc A100 trong cluster, rồi trên một chiếc H100 thuê trên cloud. Mỗi lần đổi card, thời gian một epoch lại giảm, và giảm rất nhiều. Vì sao?

Một GPU không chỉ có một tốc độ. Một bước huấn luyện trộn lẫn các phép nhân ma trận lớn, vốn bị giới hạn bởi khả năng tính toán, với các phép toán theo từng phần tử (elementwise) và các việc có batch nhỏ, vốn bị giới hạn bởi tốc độ lấy byte ra khỏi bộ nhớ ([[Arithmetic Intensity and the Roofline Model|mô hình roofline]]). Thêm vào đó, job hoặc là vừa với bộ nhớ của card, hoặc là không. Vì vậy, để so sánh các card, hãy hỏi vài câu:

1. **Có vừa không?** Dung lượng bộ nhớ, tức VRAM.
2. **Phép nhân ma trận (matmul) nhanh tới đâu?** Thông lượng của Tensor Core ở độ chính xác bạn dùng (bf16, fp8, ...).
3. **Bộ nhớ nhanh tới đâu?** Băng thông, thứ quyết định tốc độ của việc decode, chuẩn hóa (normalization), attention khi không được gộp kernel, và các batch nhỏ.
4. **Các card trao đổi dữ liệu với nhau nhanh tới đâu?** Interconnect, thứ quyết định tốc độ huấn luyện nhiều GPU ([[NVLink, PCIe and Interconnects]]).
5. **Phần mềm có chạy tốt trên đó không?** CUDA, cuDNN, NCCL và các thư viện kernel như [[FlashAttention]] được tối ưu trước tiên cho các chip datacenter mới nhất của NVIDIA.

Phần còn lại của bài đi lần lượt qua từng câu hỏi, rồi tính ra những con số cụ thể cho các card thật.

## VRAM là gì {#what-vram-is}
**VRAM** (video RAM, cái tên còn sót lại từ thời card đồ họa) là bộ nhớ riêng của GPU, được hàn trên card ngay cạnh con chip. Nó tách biệt với bộ nhớ chính của máy tính (RAM hệ thống, gắn với CPU). Các đơn vị tính toán của GPU chỉ làm việc được với dữ liệu nằm trong VRAM; mọi thứ trong RAM hệ thống đều phải được chép sang qua bus PCIe trước, mà bus này chậm hơn chính VRAM khoảng 60 lần (32 GB/s với PCIe 4.0 x16, so với khoảng 2 TB/s của bộ nhớ trên A100). Đó là lý do có `model.to("cuda")` và `batch.to("cuda")`: chúng là những lệnh chép tường minh từ bộ nhớ này sang bộ nhớ kia.

Có hai loại VRAM:

- **GDDR** (GDDR6, GDDR6X, GDDR7) trên các card phổ thông và card máy trạm: các chip nhớ đặt quanh GPU trên bảng mạch, nối bằng một bus rộng vài trăm bit (384 bit trên RTX A6000). Rẻ và dung lượng lớn, băng thông ở mức vừa phải: khoảng 0.77 TB/s trên RTX A6000, khoảng 1 TB/s trên RTX 4090.
- **HBM** (high-bandwidth memory, bộ nhớ băng thông cao: HBM2e, HBM3, HBM3e, HBM4) trên các card datacenter: các chồng die DRAM đặt sát ngay cạnh die GPU trên cùng một package, nối bằng hàng nghìn đường dây (giao tiếp rộng 5120 bit trên A100). Đắt, và chính là lý do card datacenter đạt 2–8 TB/s, hoặc khoảng 20 TB/s với HBM4 vào năm 2026.

`nvidia-smi` hiển thị VRAM ở mục "Memory-Usage", ví dụ `30512MiB / 81920MiB` (bài [[Monitoring GPUs]] giải thích từng trường).

### Thứ gì chiếm VRAM khi huấn luyện {#what-fills-it-during-training}
Khi huấn luyện [[Mixed-Precision Training|mixed precision]] với Adam, một mô hình có $$N$$ tham số cần, cho mỗi tham số:

- trọng số bf16: 2 byte;
- gradient bf16: 2 byte;
- trọng số chính (master weights) fp32: 4 byte;
- moment bậc một và bậc hai của Adam ở fp32: 4 + 4 byte.

Tổng cộng:

$$
2 + 2 + 4 + 4 + 4 = 16 \text{ bytes per parameter},
$$

nên một mô hình 7B cần $$7 \times 10^9 \times 16 = 112$$ GB, chưa tính bất cứ thứ gì khác. Cộng thêm vào đó là

- **activation** được lưu lại cho lượt lan truyền ngược (backward pass), tăng theo tích của batch size và độ dài chuỗi (với Transformer, xem [[FLOPs and Memory of a Transformer]]); với batch lớn hoặc chuỗi dài, đây thường là khoản lớn nhất;
- **CUDA context**: vài trăm MB cho mỗi tiến trình, dành cho driver, kernel và các thư viện, bị chiếm ngay khi tiến trình chạm vào GPU;
- **cache của bộ cấp phát (allocator)**: PyTorch giữ lại các khối nhớ đã giải phóng để dùng lại, thay vì trả về cho driver, nên `nvidia-smi` hiển thị lượng bộ nhớ đang dùng nhiều hơn con số `torch.cuda.memory_allocated()` báo; `torch.cuda.memory_reserved()` cho tổng lượng đang được giữ trong cache. Hiện tượng phân mảnh (fragmentation) cũng có thể khiến bộ nhớ trống bị vỡ thành những mảnh quá nhỏ để chứa một tensor lớn.

### Thứ gì chiếm VRAM khi suy luận {#what-fills-it-during-inference}
Khi phục vụ (serving), ta cần trọng số (2 byte mỗi tham số ở bf16, khoảng 0.5 byte khi [[Quantization|int4]] 4-bit) cộng với [[KV Cache]]. Cache này tồn tại vì mỗi token mới đều nhìn lại mọi token trước đó: với mỗi token của cuộc hội thoại, mỗi attention head ở mỗi lớp lưu hai vector, một key và một value, để khỏi phải tính lại.

Hãy đếm cho một mô hình 7B có 32 lớp và 32 KV head, mỗi head kích thước 128, ở bf16. Các thừa số dưới đây lần lượt là 2 vector (key và value), 32 lớp, 32 head, 128 số mỗi vector và 2 byte mỗi số:

$$
2 \cdot 32 \cdot 32 \cdot 128 \cdot 2 \text{ bytes} = 524{,}288 \text{ bytes} = 0.5 \text{ MiB per token}.
$$

Vậy một cuộc hội thoại 4096 token chiếm 2 GiB cache, và cache tăng theo batch size và độ dài ngữ cảnh. Không có trạng thái của optimizer, không có gradient, activation nhỏ: suy luận chỉ cần khoảng một phần tám bộ nhớ so với huấn luyện cùng mô hình đó.

### "CUDA out of memory" {#cuda-out-of-memory}
Lỗi này nghĩa là có một lần cấp phát bộ nhớ không đáp ứng được: tổng của mọi thứ kể trên, ở thời điểm đỉnh (thường là trong backward pass), đã vượt quá dung lượng card. Các cách sửa đầu tiên, theo thứ tự nên thử:

1. **Micro-batch nhỏ hơn**, kèm gradient accumulation để giữ nguyên batch size hiệu dụng: activation giảm tuyến tính, còn phép toán vẫn y như cũ.
2. **bf16 autocast** nếu bạn đang huấn luyện ở fp32: activation giảm một nửa và các phép matmul nhanh hơn.
3. **[[Activation Checkpointing]]**: chỉ lưu một số activation và tính lại phần còn lại, đổi lại tốn thêm khoảng một lượt forward, tức là mỗi bước phải tính nhiều hơn khoảng một phần ba.
4. **Ít tham số cần huấn luyện hơn**: [[Fine-Tuning and LoRA|LoRA]] loại bỏ phần lớn 14 byte mỗi tham số không phải là trọng số; QLoRA còn thu nhỏ trọng số xuống 4 bit.
5. **Chia nhỏ (shard) ra nhiều GPU**: [[ZeRO and FSDP]] chia trọng số, gradient và trạng thái optimizer ra các card.
6. **Phân mảnh**: nếu bộ nhớ trống được báo cáo còn nhiều mà cấp phát vẫn thất bại, đặt `PYTORCH_ALLOC_CONF=expandable_segments:True` thường giúp ích (trước PyTorch 2.10, biến này tên là `PYTORCH_CUDA_ALLOC_CONF`; tên cũ vẫn dùng được).

Cũng hãy kiểm tra xem có tiến trình nào khác đang giữ card không (`nvidia-smi` liệt kê chúng), và bạn có lỡ giữ tham chiếu tới tensor qua các bước không, ví dụ cộng dồn `loss` thay vì `loss.item()` để ghi log, khiến đồ thị tính toán của mọi bước đều bị giữ lại trong bộ nhớ.

## Tensor Core và độ chính xác {#tensor-cores-and-precision}
Gần như toàn bộ FLOP trên một GPU hiện đại đến từ [[How a GPU Works#Tensor Cores|Tensor Core]], đơn vị nhân các khối ma trận nhỏ chỉ trong một lệnh. Tốc độ của chúng phụ thuộc vào độ chính xác của đầu vào, và mỗi thế hệ lại bổ sung một định dạng hẹp hơn, nhanh hơn:

- **fp32 không dùng Tensor Core** là mức nền chậm: một A100 đạt khoảng 19.5 TFLOP/s trên các core thông thường, so với 312 khi dùng bf16.
- **TF32** (từ Ampere trở đi) giữ phần mũ 8 bit của fp32 nhưng chỉ còn 10 bit phần định trị (mantissa), nhờ đó code fp32 dùng được Tensor Core với tốc độ bằng một nửa bf16 (khoảng 156 TFLOP/s dense trên A100). PyTorch dùng nó cho các phép matmul fp32 sau khi gọi `torch.set_float32_matmul_precision("high")`.
- **bf16 / fp16** (bf16 từ Ampere trở đi): độ chính xác tiêu chuẩn để huấn luyện, chạy với tốc độ đầy đủ của Tensor Core. [[Floating-Point Numbers|bf16]] có cùng khoảng giá trị với fp32, nên không cần loss scaling.
- **fp8** (từ Hopper trở đi, có cả trên các card phổ thông Ada): tốc độ gấp đôi bf16. Có hai định dạng, E4M3 cho trọng số và activation, E5M2 cho gradient, cùng các hệ số co giãn (scale factor) cho từng tensor do thư viện Transformer Engine của NVIDIA quản lý.
- **fp6 / fp4** (từ Blackwell trở đi): fp6 chạy với tốc độ của fp8 và chỉ tiết kiệm bộ nhớ; fp4 nhanh gấp hai đến ba lần fp8. Cả hai chủ yếu dùng cho suy luận; NVIDIA cũng đã công bố một quy trình huấn luyện ở 4 bit (NVFP4).

Một độ chính xác chỉ có ích nếu code của bạn thực sự dùng nó. Một mô hình huấn luyện bằng fp32 thuần trên H100 mà không bật TF32 sẽ chạy trên đường fp32 chậm và lãng phí phần lớn con chip. Trên các card cũ hơn Ampere (V100, RTX 20xx) hoàn toàn không có bf16; ở đó fp16 cần loss scaling.

### Đọc một con số đỉnh {#reading-a-peak-number}
Con số đỉnh (peak) trên bảng thông số chỉ là một tích:

$$
\text{peak} = (\text{number of SMs}) \times (\text{multiply-adds per SM per clock}) \times 2 \times (\text{clock rate}),
$$

trong đó số 2 là vì một phép nhân-cộng (multiply-add) được tính là hai FLOP. Với bf16 dense:

| GPU | Số SM | Phép nhân-cộng bf16 mỗi SM mỗi chu kỳ | xung nhịp boost | đỉnh |
|---|---|---|---|---|
| RTX A5000 | 64 | 512 | 1.695 GHz | ≈ 111 TFLOP/s |
| RTX A6000 | 84 | 512 | 1.80 GHz | ≈ 155 TFLOP/s |
| A100 SXM | 108 | 1024 | 1.41 GHz | ≈ 312 TFLOP/s |
| H100 SXM | 132 | 2048 | 1.83 GHz | ≈ 989 TFLOP/s |

Kiểm tra một dòng: $$108 \times 1024 \times 2 \times 1.41 \times 10^9 \approx 3.12 \times 10^{14}$$. Bảng cho thấy khoảng cách đến từ đâu. A6000 và A100 đều thuộc Ampere, nhưng một SM của A100 (thiết kế datacenter GA100) có thông lượng Tensor Core gấp đôi một SM của A6000 (thiết kế GA102, dùng chung với các card GeForce). Hopper lại gấp đôi con số đó trên mỗi SM và có thêm nhiều SM hơn.

Ba điều cần lưu ý khi đọc bất kỳ bảng thông số nào:

- **Dense và sparse.** Bảng của NVIDIA thường in một con số "with sparsity" gấp đôi con số dense: nó giả định dùng độ thưa có cấu trúc (structured sparsity) 2:4 (cứ bốn trọng số thì có hai bằng 0), điều mà huấn luyện thông thường không dùng. Con số "624 TFLOP/s bf16" của A100 thực ra là 312 khi dense. Hãy luôn so sánh các con số dense.
- **Xung nhịp boost.** Con số đỉnh giả định xung nhịp boost cao nhất. Khi chạy tải liên tục, card có thể hạ xung khi chạm giới hạn công suất hoặc nhiệt độ, nhất là trong một máy trạm nóng.
- **Không ai đạt được con số đỉnh.** Huấn luyện thực tế chỉ đạt một phần của nó, gọi là model FLOPs utilization ([[FLOPs and Memory of a Transformer#Utilization (MFU)|MFU]]), thường khoảng 30–50% với các lần chạy lớn đã được tinh chỉnh tốt.

Các con số fp32 không dùng Tensor Core lại không theo cùng quy luật: ở đó một RTX A6000 đạt khoảng 38.7 TFLOP/s fp32, gấp đôi con số 19.5 của A100. Code không dùng được Tensor Core có thể chạy nhanh hơn trên card máy trạm.

## Vì sao decode phụ thuộc vào băng thông bộ nhớ {#why-decoding-depends-on-memory-bandwidth}
Băng thông là số byte mỗi giây di chuyển giữa VRAM và con chip. Nó quan trọng mỗi khi một kernel chỉ làm ít phép tính trên mỗi byte: các phép elementwise, chuẩn hóa, các phép nhân ma trận với vector cỡ nhỏ. Trường hợp rõ nhất là decode của LLM với batch size 1, khi mỗi trọng số được đọc một lần cho mỗi token sinh ra và chỉ dùng cho khoảng một phép nhân-cộng ([[Memory Hierarchy and Bandwidth#How fast can a 7B model talk?|Một mô hình 7B "nói" nhanh tới đâu?]]). Khi đó

$$
\text{tokens per second} \le \frac{\text{memory bandwidth}}{\text{bytes of weights}} ,
$$

và tốc độ FLOP hoàn toàn không xuất hiện.

Tỉ số giữa hai tốc độ là **điểm gãy** (ridge point) của roofline, tức cường độ số học (arithmetic intensity, số FLOP trên mỗi byte) mà một kernel cần đạt để bị giới hạn bởi tính toán (compute-bound): khoảng 145 với A5000, 202 với A6000, 156 với A100 và 295 với H100. Điểm gãy cao của H100 nghĩa là khả năng tính toán tăng nhanh hơn băng thông, nên trên H100, phần lớn hơn của một khối lượng công việc điển hình bị giới hạn bởi bộ nhớ (memory-bound), và việc gộp kernel (kernel fusion) hay dùng batch lớn hơn càng quan trọng.

<figure class="nb-fig">
<div class="nb-widget" data-widget="roofline" data-config='{"gpu":"a6000","op":"matvec","size":4096}'></div>
<figcaption>Thử xem: decode với batch 1 (ma trận × vector) trên RTX A6000 nằm rất xa về bên trái điểm gãy, nên thời gian của nó do 0.77 TB/s của GDDR6 quyết định. Đổi GPU sang A100 hoặc H100: điểm này đi lên tỉ lệ với băng thông, chứ không theo bước nhảy lớn hơn nhiều của FLOP/s đỉnh. Sau đó chọn "matmul" với kích thước lớn để thấy các trần tính toán.</figcaption>
</figure>

## Card phổ thông, card máy trạm và card datacenter {#consumer-workstation-and-datacenter-cards}
NVIDIA bán mỗi thế hệ ở ba phân khúc.

- **GeForce phổ thông** (RTX 3090, 4090, 5090): FLOP rẻ nhất, 24 GB GDDR trên 3090 và 4090, 32 GB trên 5090, tản nhiệt kiểu chơi game. RTX 4090 đạt khoảng 165 TFLOP/s bf16 dense và 1 TB/s, tức là khả năng tính toán còn cao hơn A6000. 3090 lắp được cầu NVLink; dòng 40 đã bỏ NVLink. Giấy phép driver hạn chế việc dùng chúng trong datacenter.
- **RTX máy trạm** (RTX A5000, A6000; sau này là RTX 6000 Ada và các card Blackwell RTX PRO): cùng họ chip với GeForce, nhưng nhiều bộ nhớ hơn (48 GB trên A6000, 96 GB trên RTX PRO 6000 Blackwell), có tùy chọn ECC cho GDDR, tản nhiệt kiểu thổi (blower) đẩy hơi nóng ra khỏi thùng máy để bốn card có thể nằm sát nhau, công suất thấp hơn (230 W với A5000, 300 W với A6000 và bản Max-Q của RTX PRO 6000), và driver được chứng nhận. Bản RTX PRO 6000 đầy đủ là ngoại lệ: 600 W, với tản nhiệt thổi xuyên qua card như card chơi game.
- **Datacenter** (A100, H100, H200, B200): một thiết kế chip khác, với thông lượng Tensor Core trên mỗi SM cao hơn, HBM, ECC luôn bật, tản nhiệt thụ động dựa vào quạt của server (hoặc tản nhiệt bằng chất lỏng), NVLink, và **MIG** (multi-instance GPU), tính năng chia một card thành tối đa 7 GPU nhỏ hơn, cách ly với nhau, tiện để nhiều job nhỏ dùng chung một card. Không có cổng xuất hình.

Card datacenter có hai dạng. Module **SXM** gắn trên một bo mạch nền (bo HGX của NVIDIA chứa 8 module) nối mọi GPU vào một mạng chuyển mạch NVLink, và được cấp công suất cao hơn: khoảng 400 W với A100 SXM và tới 700 W với H100 SXM. Card **PCIe** cắm vào khe server thông thường, chạy ở công suất và xung nhịp thấp hơn, và chủ yếu trao đổi dữ liệu qua PCIe; H100 PCIe có khoảng 2 TB/s thay vì 3.35 TB/s. Chỉ nói "A100" hay "H100" thì chưa biết bạn đang có loại nào; `nvidia-smi` in ra tên đầy đủ, ví dụ "NVIDIA H100 80GB HBM3" cho bản SXM.

## Các thế hệ GPU {#gpu-generations}
Mỗi thế hệ datacenter của NVIDIA, khoảng hai năm một lần, lại mang tới một hai tính năng mới làm thay đổi cách huấn luyện mô hình.

- **Ampere (2020)**: A100 cùng dòng RTX 30 / RTX A. bf16 và TF32 trên Tensor Core (nhờ đó mixed precision không còn cần loss scaling), độ thưa có cấu trúc 2:4, MIG, NVLink 3 (tổng 600 GB/s mỗi A100).
- **Hopper (2022)**: H100 và H200. Tensor Core fp8 cùng Transformer Engine, tốc độ bf16 dense khoảng gấp 3 lần A100, HBM3, NVLink 4 (tổng 900 GB/s mỗi GPU), và phần cứng di chuyển dữ liệu bất đồng bộ mà các kernel như FlashAttention-3 tận dụng.
- **Blackwell (2024–25)**: B200, GB200, B300. Tensor Core fp4 và fp6, hai die trong một package, HBM3e lớn hơn, NVLink 5 (khoảng 1.8 TB/s mỗi GPU), và miền NVLink ở quy mô cả tủ rack: một tủ GB200 NVL72 nối 72 GPU trong cùng một miền NVLink, trong khi một server HGX chỉ nối 8.
- **Rubin (2026)**: HBM4 với băng thông bộ nhớ hơn gấp đôi Blackwell, NVLink 6 (3 TB/s mỗi GPU), và phần tính toán tăng thêm chủ yếu nằm ở độ chính xác thấp: tốc độ bf16 dense gấp khoảng 1.8 lần B200, nhưng tốc độ fp8 gấp 3.9 lần. Giống Blackwell, nó cũng được bán dưới dạng tủ rack 72 GPU, tên là Vera Rubin NVL72.

Các dòng phổ thông và máy trạm đi theo cùng kiến trúc, chỉ chậm hơn một chút (Ada Lovelace của dòng RTX 40 nằm giữa Ampere và Blackwell, có fp8 nhưng không có NVLink).

## Bốn GPU đặt cạnh nhau {#four-gpus-side-by-side}
Những card bạn dễ gặp nhất, với các con số dense (tất cả đều là xấp xỉ):

| GPU | phân khúc, kiến trúc | VRAM | băng thông | bf16 dense | fp32 (không Tensor Core) | công suất | kết nối nhiều GPU |
|---|---|---|---|---|---|---|---|
| RTX A5000 | máy trạm, Ampere | 24 GB GDDR6 | 0.77 TB/s | 111 TFLOP/s | 27.8 TFLOP/s | 230 W | cầu NVLink, 2 GPU |
| RTX A6000 | máy trạm, Ampere | 48 GB GDDR6 | 0.77 TB/s | 155 TFLOP/s | 38.7 TFLOP/s | 300 W | cầu NVLink, 2 GPU |
| A100 80GB SXM | datacenter, Ampere | 80 GB HBM2e | 2.0 TB/s | 312 TFLOP/s | 19.5 TFLOP/s | 400 W | NVLink 3 + NVSwitch, 8 GPU |
| H100 SXM | datacenter, Hopper | 80 GB HBM3 | 3.35 TB/s | 989 TFLOP/s (fp8 ≈ 1979) | 67 TFLOP/s | 700 W | NVLink 4 + NVSwitch, 8 GPU |

Từ A5000 lên H100, khả năng tính toán tăng khoảng 9 lần, còn băng thông tăng khoảng 4.4 lần. Bạn được hưởng tỉ lệ nào là tùy vào loại công việc (workload) của bạn, và hai ví dụ tiếp theo sẽ làm rõ điều đó. (A100 40GB có 1.6 TB/s; A100 80GB PCIe khoảng 1.9 TB/s.)

### Decode một mô hình 7B: trần tốc độ token trên từng card {#decoding-a-7b-model-token-rate-ceiling-on-each-card}
Một mô hình 7B ở bf16 có 14 GB trọng số. Với batch size 1, mỗi token phải đọc toàn bộ chỗ đó một lần:

| GPU | thời gian đọc 14 GB | trần token/s | với trọng số int4 (3.5 GB) |
|---|---|---|---|
| RTX A5000 | 18 ms | ≈ 55 | ≈ 220 |
| RTX A6000 | 18 ms | ≈ 55 | ≈ 220 |
| A100 80GB | 7 ms | ≈ 140 | ≈ 570 |
| H100 SXM | 4.2 ms | ≈ 240 | ≈ 960 |

Ví dụ, $$0.768 \times 10^{12} / (14 \times 10^9) \approx 55$$. Ở đây A6000 không nhanh hơn A5000, dù khả năng tính toán cao hơn 40%, vì hai card có cùng loại bộ nhớ. H100 nhanh hơn A5000 4.4 lần, chứ không phải 9 lần. Các hệ thống thực tế có lẽ đạt khoảng 60–80% các mức trần này. Với batch size lớn hơn, trọng số được dùng lại cho nhiều yêu cầu, và khả năng tính toán bắt đầu có ý nghĩa ([[Inference Serving]]).

### Thời gian huấn luyện tính từ FLOP và MFU {#training-time-from-flops-and-mfu}
Chi phí huấn luyện vào khoảng $$6ND$$ FLOP cho $$N$$ tham số và $$D$$ token ([[FLOPs and Memory of a Transformer]]). Lấy ví dụ một mô hình 1B tham số huấn luyện trên 20B token (xấp xỉ tỉ lệ tối ưu về tính toán là 20 token cho mỗi tham số, [[Pretraining and Scaling Laws]]):

$$
6 \cdot 10^9 \cdot 2 \times 10^{10} = 1.2 \times 10^{20} \text{ FLOPs}.
$$

Với MFU 40%, một A100 cho $$0.4 \times 312 = 125$$ TFLOP/s, nên

$$
\frac{1.2 \times 10^{20}}{1.25 \times 10^{14}\ \text{FLOP/s}} \approx 9.6 \times 10^5 \text{ s} \approx 11 \text{ days}.
$$

Cùng phép tính đó cho từng card, giả định cùng MFU 40%:

| GPU | một GPU | tám GPU (mở rộng lý tưởng) |
|---|---|---|
| RTX A5000 | ≈ 31 ngày | ≈ 3.9 ngày |
| RTX A6000 | ≈ 22 ngày | ≈ 2.8 ngày |
| A100 80GB | ≈ 11 ngày | ≈ 1.4 ngày |
| H100 SXM | ≈ 3.5 ngày | ≈ 0.44 ngày |

Ở đây tính toán chiếm ưu thế, nên các tỉ lệ đi theo cột bf16. Có hai điểm cần nói rõ: để đạt MFU 40% trên H100 cần các phép matmul lớn và kernel tốt (mô hình nhỏ hơn thường đạt thấp hơn), và việc "mở rộng lý tưởng" trên tám card máy trạm còn phụ thuộc vào PCIe ([[NVLink, PCIe and Interconnects]]). Với fp8, H100 còn có thể chạy nhanh hơn nữa.

## Có vừa không? 7B, 13B và 70B trên 24, 48 và 80 GB {#will-it-fit-7b-13b-and-70b-on-24-48-and-80-gb}
Bảng dưới đây chỉ tính trọng số và trạng thái huấn luyện (số byte mỗi tham số lấy từ phần VRAM ở trên); activation, CUDA context và, khi suy luận, KV cache còn chiếm thêm, nên hãy chừa lại 10–30% dư địa.

| tác vụ | byte mỗi tham số | 7B | 13B | 70B |
|---|---|---|---|---|
| suy luận, bf16 | 2 | 14 GB: card 24 GB, ít chỗ cho KV cache | 26 GB: card 48 GB | 140 GB: hai card 80 GB |
| suy luận, int4 | khoảng 0.5 | 3.5 GB: card 24 GB nào cũng được | 6.5 GB: card 24 GB | 35 GB: card 48 GB |
| LoRA trên mô hình nền bf16 | khoảng 2 + adapter | 14+ GB: chật trên 24, thoải mái trên 48 | 26+ GB: card 48 GB | 140+ GB: nhiều card 80 GB |
| QLoRA (mô hình nền 4-bit) | khoảng 0.5 + adapter | khoảng 7 GB: card 24 GB | khoảng 11 GB: card 24 GB | khoảng 40–48 GB: một card 48 GB, sát giới hạn |
| fine-tune toàn bộ, Adam mixed precision | 16 | 112 GB: hai card 80 GB với ZeRO, hoặc nhiều hơn | 208 GB: bốn card 80 GB, có shard | 1120 GB: từ 16 card 80 GB trở lên, có shard |

Cách đọc bảng: một mô hình 7B có thể phục vụ suy luận trên A5000, LoRA thoải mái trên A6000, còn fine-tune toàn bộ thì chỉ được khi chia ra nhiều card với [[ZeRO and FSDP|FSDP hoặc ZeRO]]: tám chiếc A6000 cho 384 GB, và khi chia nhỏ toàn bộ (full sharding) mỗi card chỉ phải giữ 14 GB trạng thái. Dòng QLoRA lấy theo tổng bộ nhớ mà bài báo QLoRA báo cáo cho một chuỗi 512 token: 6.9 GB với 7B, 11.3 GB với 13B và 45.0 GB với 65B. Trong đó trọng số 4-bit chiếm 5.0, 8.5 và 37 GB; phần lớn còn lại là các adapter cùng gradient và trạng thái optimizer của chúng. Vì vậy mô hình 70B trên một card 48 GB đã ở sát giới hạn: hãy dùng adapter nhỏ và chuỗi ngắn. Mô hình 70B là quy mô mà từ đó phần cứng datacenter trở thành bắt buộc nếu muốn huấn luyện toàn bộ.

Hình 1 cho thấy vì sao các dòng LoRA và QLoRA nhỏ hơn hẳn so với fine-tune toàn bộ: phần trạng thái optimizer lớn chỉ tồn tại cho các adapter nhỏ, và QLoRA còn lưu mô hình nền đã đóng băng ở 4 bit.

<figure class="nb-fig">
<img src="/assets/img/notebook/comparing-gpus-qlora-memory.png" alt="Ba cột, Full Finetuning, LoRA và QLoRA, mỗi cột có các hàng cho trạng thái optimizer (32 bit), adapter (16 bit) và mô hình nền. Full fine-tuning có một khối trạng thái optimizer lớn cập nhật trực tiếp một Transformer 16 bit. LoRA có ba khối trạng thái optimizer nhỏ cập nhật ba adapter nhỏ trên một Transformer 16 bit đã đóng băng. QLoRA có các khối nhỏ tương tự trên một Transformer 4 bit nhỏ hơn, với một mũi tên cong chuyển trạng thái optimizer qua lại với một ô CPU." width="640" loading="lazy">
<figcaption>Hình 1. Bộ nhớ đi đâu trong ba cách fine-tune. Fine-tune toàn bộ giữ trạng thái optimizer 32 bit cho mọi trọng số của mô hình 16 bit. LoRA đóng băng mô hình nền và chỉ giữ trạng thái optimizer cho các adapter 16 bit nhỏ, nên trọng số nền (2 byte mỗi tham số) chiếm phần lớn. QLoRA thu nhỏ mô hình nền đã đóng băng xuống 4 bit (khoảng 0.5 byte mỗi tham số) và chuyển (page) trạng thái optimizer sang bộ nhớ CPU khi bộ nhớ tăng vọt trong chốc lát và lẽ ra sẽ gây lỗi hết bộ nhớ.
<span class="nb-credit">Nguồn: Dettmers và cộng sự (2023), <a href="https://arxiv.org/abs/2305.14314">QLoRA: Efficient Finetuning of Quantized LLMs</a>, Hình 1. CC BY 4.0.</span></figcaption>
</figure>

## Các GPU huấn luyện hàng đầu hiện nay (tính đến cuối năm 2026) {#current-top-training-gpus-as-of-late-2026}
Danh sách sản phẩm thay đổi hằng năm; hãy xem trang của nhà sản xuất trước khi mua hoặc thuê, và so sánh các con số dense ở độ chính xác bạn sẽ dùng. Tính đến cuối năm 2026, các lựa chọn chính là:

- **NVIDIA H200**: chip H100 với 141 GB HBM3e, khoảng 4.8 TB/s. Khả năng tính toán giống H100, nên nó giúp ích cho các việc bị giới hạn bởi bộ nhớ (decode, ngữ cảnh dài) và cho phép đặt mô hình lớn hơn trên mỗi GPU.
- **NVIDIA B200** (Blackwell): khoảng 180–192 GB HBM3e tùy hệ thống, khoảng 8 TB/s, NVLink 5 khoảng 1.8 TB/s mỗi GPU, và khoảng 2.25 PFLOP/s bf16 dense và 4.5 PFLOP/s fp8 dense (tất cả đều xấp xỉ). GB200 ghép hai chip này với một CPU NVIDIA Grace, và tủ NVL72 đặt 72 chip trong cùng một miền NVLink.
- **NVIDIA B300** (Blackwell Ultra): tối đa 288 GB HBM3e mỗi GPU, khoảng 8 TB/s, tốc độ bf16 và fp8 như B200, nhắm đặc biệt tới suy luận mô hình lớn và các tác vụ suy luận nhiều bước (reasoning).
- **NVIDIA Rubin**: 288 GB HBM4, khoảng 19 TB/s mỗi GPU trong tủ rack NVL72 (khoảng 250 GB và 16 TB/s trên bo HGX 8 GPU), NVLink 6 đạt 3 TB/s mỗi GPU, và khoảng 4 PFLOP/s bf16 dense và 17.5 PFLOP/s fp8 dense. Những tủ NVL72 đầu tiên đã chạy ở các nhà cung cấp cloud từ tháng 7 năm 2026; việc giao hàng đại trà bắt đầu vào mùa thu.
- **AMD Instinct**: MI355X (2025) có 288 GB HBM3e với 8 TB/s và khoảng 2.5 PFLOP/s bf16 dense, trên giấy tờ gần ngang B200 và có nhiều bộ nhớ hơn; các bản cũ hơn là MI300X và MI325X có 192 và 256 GB. MI455X (2026) có 432 GB HBM4 với khoảng 23 TB/s và khoảng 5 PFLOP/s bf16 dense, được thiết kế cho tủ rack Helios 72 GPU của AMD. Điều cần lưu ý là phần mềm: bộ ROCm của AMD chạy được PyTorch, nhưng các kernel CUDA tự viết, một số thư viện và công cụ cho nhiều node cần được chuyển đổi hoặc còn tụt lại phía sau, nên hãy kiểm tra xem bộ phần mềm của bạn có chạy được không trước khi quyết định.
- **TPU của Google** (v5p, Trillium v6e, Ironwood; thế hệ thứ tám, gồm TPU 8t để huấn luyện và 8i để suy luận, được công bố năm 2026): không phải GPU mà là các bộ tăng tốc ma trận, được cho thuê trên Google Cloud và, từ năm 2026, còn được bán cho một số khách hàng để đặt trong datacenter của chính họ. Chúng được lập trình chủ yếu qua JAX, hoặc từ PyTorch qua TorchTPU (công cụ thay thế PyTorch/XLA), và được nối thành các pod lớn bằng interconnect riêng của Google. Một lựa chọn mạnh nếu code của bạn viết bằng JAX.

Dù thứ gì ra đời tiếp theo, hãy so sánh nó trên cùng các trục: VRAM, băng thông, FLOP/s dense ở độ chính xác bạn dùng, interconnect, và phần mềm của bạn có chạy được trên đó không. Và hãy dùng số liệu của sản phẩm được giao thật, đừng dùng số liệu lúc công bố: Rubin được công bố với 22 TB/s băng thông bộ nhớ và 3.6 TB/s NVLink mỗi GPU, nhưng tủ NVL72 giao cho khách hàng chỉ đạt 19.2 và 3.0.

## Khi nào card chậm hơn lại là lựa chọn đúng {#when-a-slower-card-is-the-right-choice}
GPU nhanh nhất không phải lúc nào cũng là lựa chọn tốt nhất cho công việc.

- **Khi job không dùng tới phần tính toán dư ra.** Một CNN nhỏ, một pipeline bị nghẽn ở khâu nạp dữ liệu, hay một đoạn code khoa học chạy fp32 sẽ không nhanh hơn 9 lần trên H100. Hãy đo mức sử dụng GPU trước ([[Monitoring GPUs]]).
- **Khi dung lượng bộ nhớ trên mỗi đồng tiền quan trọng hơn tốc độ.** Một card máy trạm 48 GB chứa được một lần chạy QLoRA 70B hoặc một mô hình 13B để suy luận; giá của card chỉ bằng một phần nhỏ của card datacenter 80 GB.
- **Với nhiều job nhỏ độc lập.** Một đợt dò siêu tham số (hyperparameter sweep) gồm năm mươi lần chạy, mỗi lần vừa một card, sẽ xong sớm hơn trên năm mươi GPU rẻ so với xếp hàng chờ trên tám GPU nhanh; thứ quan trọng là tổng thông lượng, chứ không phải tốc độ của từng job.
- **Khi phát triển và debug.** Thử đi thử lại trên một máy trạm do bạn tự quản lý, rồi mới chạy job cuối cùng trên cluster, sẽ không phí giờ GPU đắt tiền vào những lần chương trình bị sập.
- **Khi hàng đợi là yếu tố quyết định.** Thời gian thực sự để có kết quả bằng thời gian chờ cộng thời gian chạy; một chiếc A100 rảnh ngay bây giờ tốt hơn một chiếc H100 phải đợi tới tuần sau.

Hãy so chi phí trên mỗi kết quả, đừng so chi phí trên mỗi giờ: một chiếc H100 có giá thuê theo giờ gấp ba A100 vẫn rẻ hơn nếu nó hoàn thành một job compute-bound nhanh hơn quá ba lần, và đắt hơn nếu job của bạn bị giới hạn bởi bộ nhớ hoặc bởi khâu nạp dữ liệu đầu vào.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Với batch size 1, trần tốc độ token của một mô hình 13B ở bf16 trên A100 80GB (2.0 TB/s) và trên H100 SXM (3.35 TB/s) là bao nhiêu?</summary>

Trọng số nặng $$13 \times 10^9 \times 2 = 26$$ GB và được đọc một lần cho mỗi token. A100 đạt $$2.0 \times 10^{12} / (26 \times 10^9) \approx 77$$ token/s, còn H100 đạt $$3.35 \times 10^{12} / (26 \times 10^9) \approx 129$$ token/s. Tỉ lệ giữa hai card là 1.7, và nó chỉ do băng thông quyết định.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">RTX A6000 có khả năng tính toán bf16 cao hơn RTX A5000 40%. Vậy tại sao khi decode một mô hình 7B với batch size 1, nó lại không nhanh hơn?</summary>

Với batch size 1, mỗi trọng số được đọc một lần cho mỗi token và chỉ dùng cho khoảng một phép nhân-cộng, nên decode bị giới hạn bởi bộ nhớ: tốc độ bằng băng thông chia cho số byte trọng số. Hai card có cùng bộ nhớ GDDR6 0.77 TB/s, nên cả hai đều dừng ở khoảng 55 token/s; số Tensor Core dư ra chỉ ngồi chờ (xem [Băng thông](#why-decoding-depends-on-memory-bandwidth)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một đồng nghiệp ước lượng thời gian huấn luyện trên A100 bằng con số "624 TFLOP/s bf16" trong bảng thông số. Ước lượng này cần sửa hai chỗ nào?</summary>

Thứ nhất, 624 là con số "with sparsity", giả định sparsity có cấu trúc 2:4 mà huấn luyện thông thường không dùng; đỉnh dense chỉ là 312. Thứ hai, huấn luyện thực tế chỉ đạt một phần của đỉnh, tức MFU, thường 30–50%. Với MFU 40%, A100 cho khoảng 125 TFLOP/s, ít hơn năm lần so với con số đồng nghiệp đã dùng.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">H200 là chip H100 với 141 GB HBM3e, 4.8 TB/s. Lần huấn luyện mô hình 1B tham số trên 20B token trong bài mất bao lâu trên một H200, và H200 thực ra tăng tốc được việc gì?</summary>

Lần chạy này bị giới hạn bởi tính toán, mà H200 có cùng 989 TFLOP/s như H100, nên với MFU 40% nó vẫn mất $$1.2 \times 10^{20} / (0.4 \times 989 \times 10^{12}) \approx 3.0 \times 10^5$$ s, khoảng 3.5 ngày. Bộ nhớ lớn hơn và băng thông cao hơn giúp các việc bị giới hạn bởi bộ nhớ: decode nhanh hơn khoảng $$4.8 / 3.35 \approx 1.4$$ lần, và mô hình hay KV cache lớn hơn vẫn vừa trên một card.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Giá thuê H100 theo giờ gấp ba A100. Với huấn luyện compute-bound, và với decode batch size 1, H100 có phải lựa chọn rẻ hơn không?</summary>

Với huấn luyện compute-bound ở cùng MFU, H100 nhanh hơn khoảng $$989 / 312 \approx 3.2$$ lần, nên rẻ hơn một chút trên mỗi kết quả (với điều kiện nó thực sự đạt được MFU đó). Với decode batch size 1, nó chỉ nhanh hơn $$3.35 / 2.0 \approx 1.7$$ lần, nên mỗi token tốn gần gấp đôi. Hãy so chi phí trên mỗi kết quả, đừng so theo giờ ([Khi nào card chậm hơn lại là lựa chọn đúng](#when-a-slower-card-is-the-right-choice)).

</details>

## Tìm hiểu thêm {#learn-more}
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): các chương về roofline và về phần cứng (TPU và GPU), áp dụng cùng lối suy luận "đếm FLOP và đếm byte" cho cả một mô hình.
- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): các chế độ bị giới hạn bởi tính toán, bởi bộ nhớ và bởi chi phí phụ (overhead), cách nhìn giúp đọc hiểu bất kỳ bảng thông số nào.
- [kipply, Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/): ước lượng bộ nhớ và độ trễ khi decode trên những GPU cụ thể.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): các bài giảng về GPU và về cách tính toán tài nguyên cho các lần huấn luyện.
- [QLoRA paper (Dettmers et al.)](https://arxiv.org/abs/2305.14314): fine-tune một mô hình 65B trên một GPU 48 GB duy nhất.
