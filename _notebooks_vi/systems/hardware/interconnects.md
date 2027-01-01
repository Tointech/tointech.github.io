---
title: NVLink, PCIe and Interconnects
subtitle: "Các kết nối giữa GPU"
updated: 2027-01-01
order: 6
tags: [hardware, distributed]
aliases: [NVLink, NVSwitch, PCIe, InfiniBand, GPU Interconnect]
---
> **Vì sao quan trọng?** Ngay khi một job dùng nhiều hơn một GPU, các GPU phải trao đổi gradient, activation hoặc các mảnh trọng số ở mọi bước, và đường nối giữa chúng trở thành một phần của chính chiếc máy tính. Các đường dây này chênh nhau tới 100 lần: từ vài GB/s trên một đường PCIe dùng chung đến 450 GB/s mỗi chiều qua NVLink. Biết các GPU của bạn thực sự đang dùng chung đường kết nối nào sẽ giải thích được vì sao cùng một script đa GPU lại scale tốt trên máy này mà ì ạch trên máy khác, vì sao tensor parallelism chỉ nằm trong một server, và `nvidia-smi topo -m` cùng `NCCL_DEBUG=INFO` đang nói gì với bạn.

**Cần biết trước:** [[Comparing GPUs]] · [[How a GPU Works]] · [[Memory Hierarchy and Bandwidth]]<br>**Đọc tiếp:** [[Data Parallelism]] · [[ZeRO and FSDP]] · [[Tensor and Pipeline Parallelism]] · [[Collective Communication]] · [[Monitoring GPUs]] · [[Job Schedulers and Slurm]]
{: .nb-path}

## Dây nối chở những gì {#what-the-wires-carry}
Một GPU đọc bộ nhớ của chính nó ở tốc độ 0.8–3.35 TB/s với các card dùng trong bài này, và từ 8 TB/s trở lên với các card mới nhất ([[Comparing GPUs]]). Mọi thứ rời khỏi GPU đều phải đi qua một đường kết nối chậm hơn nhiều.

Phần lớn lưu lượng này là các **phép truyền tập thể** (collective operation), trong đó mọi GPU của job cùng tham gia. [[Collective Communication]] giải thích cách chúng hoạt động; ở đây chỉ cần biết chúng làm gì:

- **All-reduce**: cộng một tensor trên mọi GPU rồi đưa tổng cho từng GPU.
- **All-gather**: mỗi GPU giữ một mảnh, và sau đó GPU nào cũng có đủ mọi mảnh.
- **Reduce-scatter**: cộng trên mọi GPU, nhưng mỗi GPU chỉ giữ lại một mảnh của tổng.
- **All-to-all**: mỗi GPU gửi cho từng GPU khác một mảnh khác nhau.

Vậy có những loại lưu lượng nào, và nhiều đến đâu?

- **Batch đầu vào**, từ bộ nhớ CPU lên GPU, ở mọi bước. Lượng này nhỏ: một batch 256 ảnh kích thước 224 × 224 × 3 ở fp32 chỉ là 154 MB.
- **Gradient** khi huấn luyện [[Data Parallelism|song song dữ liệu]]: mỗi bước có một lần all-reduce toàn bộ gradient, mỗi GPU gửi khoảng $$2N$$ byte cho $$N$$ byte gradient ([[Collective Communication]]). Với mô hình 7B ở bf16, $$N = 14$$ GB.
- **Các mảnh trọng số** trong [[ZeRO and FSDP|FSDP]]: trọng số của mỗi lớp được all-gather trước khi dùng, lưu lượng khoảng 1.5 lần so với song song dữ liệu.
- **Activation** trong [[Tensor and Pipeline Parallelism|tensor parallelism]]: mỗi lớp có vài lần all-reduce một activation kích thước (số token × độ rộng). Chúng nằm trên đường tới hạn (critical path), nên không thể giấu sau phần tính toán.
- **Token** trong các lớp Mixture of Experts (all-to-all), và **KV cache** hoặc activation truyền giữa các server trong các hệ thống [[Inference Serving|suy luận]] lớn.

Vì vậy câu hỏi "đường kết nối của tôi có đủ nhanh không?" không có một câu trả lời chung. Nó phụ thuộc vào số byte mỗi bước của kiểu song song bạn dùng, so với thời gian tính toán của bước đó. Ví dụ tính toán ở cuối bài sẽ gắn con số cụ thể cho điều này.

## Bậc thang băng thông {#a-ladder-of-bandwidths}
Dưới đây là các đường kết nối, từ nhanh nhất đến chậm nhất, với số liệu đỉnh xấp xỉ cho mỗi GPU và mỗi chiều (một đường kết nối chở cùng một lượng dữ liệu theo cả hai chiều cùng lúc; tài liệu kỹ thuật thường cộng hai chiều lại và ghi là băng thông "total" hay "bidirectional"):

| đường kết nối | mỗi chiều | ghi chú |
|---|---|---|
| HBM trên H100 SXM (để so sánh) | 3.35 TB/s | bộ nhớ, không phải đường kết nối |
| NVLink 6 (Rubin) | 1.5 TB/s | tổng 3 TB/s, 36 link |
| NVLink 5 (B200) | 900 GB/s | tổng 1.8 TB/s, 18 link |
| NVLink 4 (H100 SXM) | 450 GB/s | tổng 900 GB/s, 18 link |
| NVLink 3 (A100 SXM) | 300 GB/s | tổng 600 GB/s, 12 link |
| PCIe 6.0 x16 | ≈ 128 GB/s | các server mới nhất (B300, Rubin) |
| InfiniBand XDR, 800 Gb/s | 100 GB/s | giữa các server |
| PCIe 5.0 x16 | ≈ 64 GB/s | H100 PCIe, các server đời mới |
| Cầu nối NVLink (RTX A6000 / A5000) | ≈ 56 GB/s | tổng 112.5 GB/s, chỉ cho hai GPU |
| InfiniBand NDR, 400 Gb/s | 50 GB/s | giữa các server |
| PCIe 4.0 x16 | ≈ 32 GB/s | A100, A6000, đa số máy trạm |
| InfiniBand HDR, 200 Gb/s | 25 GB/s | giữa các server |
| Ethernet 100 Gb | 12.5 GB/s | giữa các server |
| Ethernet 10 Gb | 1.25 GB/s | mạng văn phòng hay phòng lab thông thường |

Tốc độ mạng được ghi bằng gigabit (Gb) mỗi giây; chia cho 8 để ra gigabyte. Và đây là các giá trị đỉnh: trong thực tế, một phép collective trên một đường kết nối tốt đạt khoảng 70–90% mức đó.

## PCIe {#pcie}
**PCIe** (PCI Express) là đường bus đa dụng nối CPU với GPU, card mạng và ổ NVMe. Một đường PCIe gồm nhiều **lane**, mỗi lane là một cặp dây nối tiếp cho mỗi chiều; khe cắm GPU có 16 lane, ký hiệu **x16**. Mỗi thế hệ tăng gấp đôi tốc độ mỗi lane: khoảng 1 GB/s mỗi lane mỗi chiều với PCIe 3.0, 2 GB/s với 4.0, 4 GB/s với 5.0, 8 GB/s với 6.0. Từ đó có quy tắc nhẩm nhanh: x16 thế hệ 4 cho khoảng 32 GB/s mỗi chiều.

Lane được cấp từ CPU (từ *root complex* của nó) và số lượng có hạn. CPU máy bàn có khoảng 20–24 lane, nên một máy bàn có hai GPU thường chạy mỗi GPU ở x8, tức một nửa tốc độ. CPU máy trạm và máy chủ có 64–128 lane, đủ cho vài GPU ở x16 cộng thêm card mạng. Server có nhiều GPU còn dùng **PCIe switch**, những con chip chia một đường x16 phía trên ra cho nhiều thiết bị. Các GPU nằm dưới cùng một switch có thể trao đổi dữ liệu trực tiếp mà không cần đi qua CPU, nhưng phải dùng chung đường lên của switch để tới mọi thứ khác.

Bạn có thể kiểm tra mỗi GPU thực sự đang chạy ở mức nào:

```bash
nvidia-smi --query-gpu=index,name,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max --format=csv
```

GPU đang rảnh sẽ hạ xuống thế hệ PCIe thấp hơn để tiết kiệm điện, nên hãy đọc `gen.current` khi đang có job chạy. Nếu `width.current` là 8 trong khi `width.max` là 16, nghĩa là khe cắm (hoặc dây riser) chỉ cấp được một nửa số lane.

### Sao chép từ host sang device và pinned memory {#host-to-device-copies-and-pinned-memory}
Việc sao chép giữa bộ nhớ CPU và GPU do các **copy engine** của GPU đảm nhận, dùng DMA (direct memory access, truy cập bộ nhớ trực tiếp): engine đọc bộ nhớ host theo địa chỉ vật lý trong khi GPU và CPU làm việc khác. DMA cần vùng nhớ mà hệ điều hành cam kết không di chuyển hay swap ra đĩa, gọi là bộ nhớ **pinned** (page-locked, khóa trang). Bộ nhớ *pageable* thông thường có thể bị hệ điều hành di chuyển bất cứ lúc nào, nên sao chép từ nó phải đi hai chặng: driver dùng CPU chép dữ liệu vào một bộ đệm trung gian đã pinned, rồi mới DMA lên GPU. Lần chép thêm đó tốn thời gian CPU và làm cho việc truyền trở thành đồng bộ.

Trong PyTorch, cách khắc phục là hai cờ luôn đi cùng nhau:

```python
loader = torch.utils.data.DataLoader(ds, batch_size=256, num_workers=8, pin_memory=True)
for x, y in loader:
    x = x.to("cuda", non_blocking=True)   # async DMA from pinned memory
    y = y.to("cuda", non_blocking=True)
    loss = model(x, y)                     # queued on the same CUDA stream, runs after the copy
```

`pin_memory=True` khiến loader đặt mỗi batch vào pinned memory; `non_blocking=True` cho phép CPU trả về ngay và xếp hàng việc tiếp theo thay vì chờ chép xong. Batch ảnh 154 MB ở trên mất khoảng 6 ms ở 25 GB/s, nhỏ so với một bước huấn luyện vài trăm mili giây, nhưng đó hoàn toàn là thời gian chờ nếu không được chạy chồng với việc khác, và còn chậm hơn nhiều nếu chép từ bộ nhớ pageable. Với mô hình mà mỗi bước chỉ vài mili giây, việc chép đầu vào có thể trở thành nút thắt ([[Monitoring GPUs]] chỉ cách phát hiện điều này). Đừng pin quá nhiều bộ nhớ: các trang đã pinned không thể swap, và pin hàng chục GB có thể làm phần còn lại của máy thiếu bộ nhớ.

### Truyền dữ liệu giữa hai GPU qua PCIe {#gpu-to-gpu-over-pcie}
Hai GPU trên PCIe có thể chép thẳng vào bộ nhớ của nhau (**peer-to-peer**, P2P) nếu nền tảng cho phép, lý tưởng nhất là khi chúng nằm dưới cùng một PCIe switch. Khi không dùng được P2P, chẳng hạn khi hai GPU nằm ở hai socket CPU khác nhau, hoặc khi driver tắt P2P trên một số card tiêu dùng, dữ liệu phải đi GPU → bộ nhớ host → GPU, với tốc độ thấp hơn hẳn mức đỉnh của PCIe. Bạn có thể hỏi PyTorch:

```python
import torch
print(torch.cuda.can_device_access_peer(0, 1))   # True if GPU 0 can read/write GPU 1 directly
```

## NVLink {#nvlink}
**NVLink** là đường kết nối điểm-điểm của NVIDIA giữa các GPU, tách biệt với PCIe. Mỗi GPU có một số cổng NVLink, mỗi cổng chở 25 GB/s mỗi chiều ở NVLink 3 và 4; tổng của chúng là băng thông NVLink của GPU: 12 link (300 GB/s mỗi chiều) trên A100, 18 link (450 GB/s mỗi chiều) trên H100. NVLink 5 của Blackwell tăng gấp đôi mức đó, lên khoảng 1.8 TB/s tổng cộng mỗi GPU, còn NVLink 6 của Rubin đạt 3 TB/s.

Cách đi dây quyết định GPU nào trao đổi nhanh được với GPU nào:

- **Cầu nối (bridge) trên card máy trạm.** RTX A5000 và A6000 (cùng GeForce RTX 3090) có một đầu nối NVLink ở cạnh trên. Một cầu nối NVLink (NVLink bridge) nối đúng **hai** card với nhau ở khoảng 56 GB/s mỗi chiều: nhanh cho riêng cặp đó, còn mọi cặp khác trong máy vẫn dùng PCIe. Thế hệ card tiêu dùng và máy trạm tiếp theo đã bỏ NVLink (dòng RTX 40 và RTX 6000 Ada không có).
- **NVLink + NVSwitch trong server HGX/DGX.** Trong một server 8 GPU A100 hoặc H100, các link của mỗi GPU đi tới các chip **NVSwitch** trên bo mạch, tạo thành một ma trận chuyển mạch (crossbar) nối mọi GPU với mọi GPU khác. Bất kỳ cặp nào, hoặc cả tám GPU cùng lúc, đều giao tiếp ở tốc độ đầy đủ 300 hoặc 450 GB/s mỗi chiều. 8 GPU này tạo thành một **NVLink domain**.
- **Domain cỡ cả rack.** Với Blackwell, các switch NVLink được chuyển ra khay riêng để cả một rack trở thành một domain: GB200 NVL72 nối 72 GPU ở tốc độ NVLink đầy đủ. Domain càng lớn thì tensor parallelism hay expert parallelism càng trải được trên nhiều GPU trước khi phải lùi về dùng mạng.

<figure class="nb-fig">
<svg viewBox="0 0 640 300" width="640" role="img" aria-label="Một server 8 GPU trong đó mọi GPU nối vào mạng NVSwitch, bên cạnh một máy trạm 4 GPU trong đó các GPU nối với CPU qua PCIe và từng cặp dùng chung một cầu nối NVLink">
<text class="tb" x="20" y="18" font-size="12">Server HGX 8 GPU (A100 / H100)</text>
<line class="c2 thick" x1="50" y1="72" x2="50" y2="120"/>
<line class="c2 thick" x1="50" y1="150" x2="50" y2="198"/>
<line class="c2 thick" x1="125" y1="72" x2="125" y2="120"/>
<line class="c2 thick" x1="125" y1="150" x2="125" y2="198"/>
<line class="c2 thick" x1="200" y1="72" x2="200" y2="120"/>
<line class="c2 thick" x1="200" y1="150" x2="200" y2="198"/>
<line class="c2 thick" x1="275" y1="72" x2="275" y2="120"/>
<line class="c2 thick" x1="275" y1="150" x2="275" y2="198"/>
<rect class="f1" fill-opacity="0.25" x="20" y="38" width="60" height="34" rx="3"/>
<text class="t tc" x="50" y="60">GPU 0</text>
<rect class="f1" fill-opacity="0.25" x="20" y="198" width="60" height="34" rx="3"/>
<text class="t tc" x="50" y="220">GPU 4</text>
<rect class="f1" fill-opacity="0.25" x="95" y="38" width="60" height="34" rx="3"/>
<text class="t tc" x="125" y="60">GPU 1</text>
<rect class="f1" fill-opacity="0.25" x="95" y="198" width="60" height="34" rx="3"/>
<text class="t tc" x="125" y="220">GPU 5</text>
<rect class="f1" fill-opacity="0.25" x="170" y="38" width="60" height="34" rx="3"/>
<text class="t tc" x="200" y="60">GPU 2</text>
<rect class="f1" fill-opacity="0.25" x="170" y="198" width="60" height="34" rx="3"/>
<text class="t tc" x="200" y="220">GPU 6</text>
<rect class="f1" fill-opacity="0.25" x="245" y="38" width="60" height="34" rx="3"/>
<text class="t tc" x="275" y="60">GPU 3</text>
<rect class="f1" fill-opacity="0.25" x="245" y="198" width="60" height="34" rx="3"/>
<text class="t tc" x="275" y="220">GPU 7</text>
<rect class="f2" fill-opacity="0.3" x="20" y="120" width="285" height="30" rx="3"/>
<text class="t tc" x="162.5" y="140">mạng NVSwitch</text>
<text class="ts" x="20" y="252">mọi cặp GPU đều đạt tốc độ NVLink tối đa:</text>
<text class="ts" x="20" y="266">≈ 300 GB/s mỗi chiều mỗi GPU (A100), ≈ 450 (H100)</text>
<text class="ts" x="20" y="280">+ mỗi GPU một NIC 200–400 Gb/s ra server khác</text>
<line class="cm" x1="325" y1="10" x2="325" y2="290"/>
<text class="tb" x="345" y="18" font-size="12">Máy trạm 4 GPU (A6000 / A5000)</text>
<rect class="fm" x="420" y="38" width="140" height="34" rx="3"/>
<text class="t tc" x="490" y="60">CPU (PCIe root)</text>
<line class="cm thick" x1="430" y1="72" x2="375" y2="170"/>
<line class="cm thick" x1="450" y1="72" x2="450" y2="170"/>
<line class="cm thick" x1="470" y1="72" x2="525" y2="170"/>
<line class="cm thick" x1="490" y1="72" x2="600" y2="170"/>
<rect class="f1" fill-opacity="0.25" x="345" y="170" width="60" height="34" rx="3"/>
<text class="t tc" x="375" y="192">GPU 0</text>
<rect class="f1" fill-opacity="0.25" x="420" y="170" width="60" height="34" rx="3"/>
<text class="t tc" x="450" y="192">GPU 1</text>
<rect class="f1" fill-opacity="0.25" x="495" y="170" width="60" height="34" rx="3"/>
<text class="t tc" x="525" y="192">GPU 2</text>
<rect class="f1" fill-opacity="0.25" x="570" y="170" width="60" height="34" rx="3"/>
<text class="t tc" x="600" y="192">GPU 3</text>
<path class="c2 thick" d="M375,204 L375,222 L450,222 L450,204"/>
<text class="ts tc" x="412.5" y="236">cầu nối</text>
<path class="c2 thick" d="M525,204 L525,222 L600,222 L600,204"/>
<text class="ts tc" x="562.5" y="236">cầu nối</text>
<rect class="fb" x="378" y="111" width="192" height="15"/>
<text class="ts tc" x="474" y="122">PCIe 4.0 x16: ≈ 32 GB/s mỗi chiều</text>
<text class="ts" x="345" y="252">cầu nối cặp GPU 0–1, 2–3: ≈ 56 GB/s mỗi chiều</text>
<text class="ts" x="345" y="266">GPU 0 ↔ GPU 2 phải đi PCIe qua CPU</text>
<text class="ts" x="345" y="280">mạng: thường chỉ một cổng Ethernet chung</text>
</svg>
<figcaption>Hình 1. Trái: trong một server HGX 8 GPU, mọi GPU nối vào mạng NVSwitch, nên mọi cặp đều giao tiếp ở tốc độ NVLink tối đa, và mỗi GPU có card mạng riêng. Phải: trong một máy trạm 4 GPU, mỗi GPU treo vào CPU qua PCIe; các cầu nối NVLink tạo ra hai cặp nhanh, nhưng lưu lượng giữa hai cặp vẫn phải đi qua PCIe, nên một vòng (ring) chạy qua cả bốn GPU chỉ đạt tốc độ PCIe.</figcaption>
</figure>

Hình bên phải giải thích vì sao card máy trạm có cầu nối giúp ít hơn ta mong đợi với các job 4 GPU. Một phép collective trên cả bốn GPU chỉ nhanh bằng chặng chậm nhất của nó, mà có hai chặng là PCIe. Cầu nối chỉ thực sự có lợi cho job 2 GPU, hoặc khi bạn gán phần lưu lượng trao đổi nhiều nhất (một cặp tensor parallelism) vào đúng cặp có cầu nối.

## Kết nối giữa các server {#links-between-servers}
Khi một job trải ra nhiều server, các GPU giao tiếp qua **card mạng** (network interface card, NIC). Các cụm huấn luyện lớn dùng **InfiniBand** (phổ biến là 200 Gb/s HDR hoặc 400 Gb/s NDR mỗi cổng, mới nhất là 800 Gb/s XDR) hoặc **RoCE** (RDMA over Converged Ethernet). Cả hai đều hỗ trợ **RDMA**, truy cập bộ nhớ trực tiếp từ xa: NIC ghi thẳng vào bộ nhớ của máy kia mà CPU hay hệ điều hành bên đó không phải động vào dữ liệu, nhờ vậy độ trễ chỉ tính bằng micro giây và CPU gần như không phải làm gì.

Có hai cải tiến giúp mạng dùng được cho GPU:

- **GPUDirect RDMA.** NIC đọc và ghi thẳng vào bộ nhớ GPU qua PCIe, thay vì dữ liệu phải được chép xuống bộ nhớ host trước rồi mới gửi đi. Điều này đòi hỏi NIC và GPU nằm gần nhau trong cây PCIe, lý tưởng là dưới cùng một PCIe switch.
- **Mỗi GPU một NIC.** Server HGX ghép mỗi GPU với một NIC riêng (tám NIC mỗi server), để cả tám GPU cùng gửi song song ở tốc độ mạng tối đa. Một server có 8 cổng 400 Gb/s đạt tổng băng thông mạng 400 GB/s, vẫn kém NVLink bên trong máy vài lần.

Hình 2 cho thấy các thành phần này ghép thành một cụm như thế nào: các NVLink domain gồm 8 GPU, nối với nhau bằng một mạng InfiniBand có switch.

<figure class="nb-fig">
<img src="/assets/img/notebook/interconnects-h100-cluster.png" alt="Sơ đồ một cụm H100: hai node, mỗi node có tám GPU H100 nối đầy đủ với bốn switch NVLink, đi lên các switch InfiniBand lá (leaf), rồi các switch lá nối lên các switch InfiniBand trục (spine), kèm chú thích giải thích node, switch NVLink, switch lá và trục, cùng cấu trúc fat-tree." width="680" loading="lazy">
<figcaption>Hình 2. Một cụm H100 điển hình. Trong mỗi node (một NVLink domain), tám GPU tới được nhau qua các switch NVLink (NVLS, màu xanh lá). Giữa các node, mỗi node nối vào các switch InfiniBand lá (leaf), các switch lá lại nối lên các switch trục (spine) phía trên (IBS); cấu trúc fat tree này được thiết kế để có băng thông chia đôi (bisection bandwidth) đầy đủ, tức là một nửa số node bất kỳ gửi được cho nửa còn lại ở tốc độ mạng tối đa. Hai tầng switch đủ cho một đến hai nghìn GPU; các cụm lớn hơn cần thêm tầng thứ ba. Mọi chặng đi ra khỏi node đều chạy ở tốc độ mạng, chậm hơn NVLink vài lần.
<span class="nb-credit">Nguồn: Austin et al. (2025), <a href="https://jax-ml.github.io/scaling-book/gpus/">How to Scale Your Model</a>, "How to Think About GPUs". MIT.</span></figcaption>
</figure>

Một server trong phòng lab chỉ có một cổng Ethernet 10 hoặc 25 Gb thì ở một đẳng cấp khác hẳn: huấn luyện nhiều node qua đó vẫn chạy được, nhưng chỉ hợp với các job ít khi phải trao đổi dữ liệu.

## Đọc topology bằng nvidia-smi {#reading-the-topology-with-nvidia-smi}
Để xem các GPU trong một máy được nối với nhau ra sao, hãy chạy

```bash
nvidia-smi topo -m
```

Lệnh này in ra một ma trận với một hàng và một cột cho mỗi GPU (và cho mỗi NIC, nếu có), kèm theo CPU và NUMA node gần nhất với mỗi GPU (affinity). Mỗi ô ghi đường đi giữa hai thiết bị, từ tốt nhất đến tệ nhất:

| mã | đường đi giữa hai thiết bị |
|---|---|
| NV# | một nhóm # NVLink gộp lại (nối thẳng, hoặc qua NVSwitch) |
| PIX | qua tối đa một cầu PCIe (ví dụ cùng một PCIe switch) |
| PXB | qua nhiều cầu PCIe, nhưng không đi qua CPU |
| PHB | qua một PCIe host bridge, thường là CPU |
| NODE | qua kết nối giữa các PCIe host bridge trong cùng một NUMA node |
| SYS | đi qua giữa các socket CPU (đường nối giữa các NUMA node) |
| X | chính thiết bị đó |

Một server H100 HGX 8 GPU hiện NV18 giữa mọi cặp GPU (NV12 trên server A100): cả 18 (hoặc 12) link đều tới được mọi GPU khác qua NVSwitch. Một máy trạm 4 GPU với hai cặp có cầu nối có thể trông như sau (minh họa, đã lược bớt cột; con số sau NV tùy loại card):

```text
        GPU0    GPU1    GPU2    GPU3    CPU Affinity    NUMA Affinity
GPU0     X      NV4     NODE    NODE    0-31            0
GPU1    NV4      X      NODE    NODE    0-31            0
GPU2    NODE    NODE     X      NV4     0-31            0
GPU3    NODE    NODE    NV4      X      0-31            0
```

Cách đọc: GPU 0–1 và 2–3 là các cặp có cầu nối; mọi cặp khác đều đi qua PCIe host bridge của CPU. Trên server hai socket, bạn sẽ thấy thêm SYS, nghĩa là lưu lượng phải đi qua lại giữa hai CPU, đường chậm nhất bên trong một máy. Các cột affinity cho biết những core CPU nào gần mỗi GPU nhất; các worker của data loader bị gắn vào socket ở xa sẽ phải trả thêm một chặng cho mỗi batch.

Có hai hệ quả thực tế. Nếu bạn dùng hai GPU trên một máy như thế, hãy chọn một cặp có cầu nối (`CUDA_VISIBLE_DEVICES=0,1`, chứ không phải `0,2`). Còn với NIC, hãy tìm các cặp GPU-NIC được đánh dấu PIX hoặc PXB: đó là những cặp mà GPUDirect RDMA chạy tốt.

## NCCL chọn đường đi thế nào {#how-nccl-picks-the-path}
`torch.distributed` của PyTorch gửi các phép collective qua **NCCL** (NVIDIA Collective Communications Library). Khi khởi động, NCCL đọc topology giống như `nvidia-smi topo -m`, rồi dựng các **ring** (vòng) và **tree** (cây) trên những đường nhanh nhất nó tìm được: NVLink nếu có, rồi đến PCIe P2P, bộ nhớ host dùng chung, và cuối cùng là mạng (InfiniBand với GPUDirect RDMA nếu có, nếu không thì TCP socket). Với mỗi lời gọi, NCCL chọn thuật toán và giao thức dựa trên kích thước thông điệp: ring cho thông điệp lớn (tối ưu về băng thông), tree cho thông điệp nhỏ hoặc khi có nhiều node (ít bước tuần tự hơn); sự đánh đổi này được suy ra trong [[Collective Communication#A cost model with latency and bandwidth|Collective Communication]].

Để xem NCCL đã chọn gì, hãy đặt một biến môi trường trước khi chạy:

```bash
NCCL_DEBUG=INFO torchrun --nproc_per_node=4 train.py 2>&1 | tee nccl.log
grep -E "via|NET/" nccl.log | head      # which transport each channel uses
```

Những dòng như `via P2P/IPC` hay `via P2P/direct pointer` nghĩa là chép thẳng từ GPU sang GPU (NVLink hoặc PCIe P2P), `via SHM` nghĩa là trung chuyển qua bộ nhớ host, còn `NET/IB` hay `NET/Socket` cho biết lưu lượng giữa các node đang đi qua InfiniBand hay TCP thường. Một job nhiều node bất ngờ hiện `NET/Socket` là nguyên nhân kinh điển của chuyện "huấn luyện trên hai node chậm hơn 10 lần". Vài biến khác hữu ích khi chẩn đoán (không phải để dùng hằng ngày): `NCCL_P2P_DISABLE=1` và `NCCL_IB_DISABLE=1` tắt một kiểu truyền để kiểm tra xem nó có bị hỏng không, còn `NCCL_SOCKET_IFNAME` chọn giao diện mạng cho socket.

Muốn đo một đường kết nối thay vì đoán, bộ `nccl-tests` của NVIDIA đo thời gian một phép collective trên một dải kích thước thông điệp:

```bash
./build/all_reduce_perf -b 8M -e 4G -f 2 -g 4     # all-reduce from 8 MB to 4 GB, doubling, on 4 GPUs
```

Công cụ này báo hai loại băng thông. *algbw* là kích thước thông điệp chia cho thời gian. *busbw* nhân algbw với $$2(p-1)/p$$ đối với all-reduce, đúng bằng hệ số byte-mỗi-GPU của ring. Vì vậy busbw là băng thông thực đạt được trên mỗi đường kết nối, và có thể so trực tiếp với bậc thang ở trên.

## All-reduce gradient của mô hình 7B trên bốn kiểu máy {#all-reducing-7b-gradients-on-four-kinds-of-machine}
Một lần all-reduce gradient bf16 của mô hình 7B ($$N = 14$$ GB) mất bao lâu, và điều đó có đáng kể không? Ta dùng ring all-reduce. $$p$$ GPU chuyền dữ liệu cho nhau theo vòng tròn, và gradient được cắt thành $$p$$ mảnh kích thước $$N/p$$. Các mảnh đi quanh vòng hai lượt: một lượt để cộng dồn, và một lượt để phát các tổng đã xong. Ở mỗi lượt, mỗi GPU gửi $$p - 1$$ mảnh, nên tổng cộng nó gửi

$$
2 \, \frac{p - 1}{p} \, N
$$

byte ([[Collective Communication#Counting the bytes|chứng minh ở đây]]). Đường kết nối chậm nhất trên vòng quyết định tốc độ. Vì vậy thời gian bằng số byte đó chia cho băng thông mỗi chiều $$\beta$$ của đường này; ta bỏ qua số hạng độ trễ, vốn rất nhỏ khi truyền 14 GB.

**Hai GPU qua PCIe 4.0** ($$p = 2$$, $$\beta \approx 32$$ GB/s): mỗi GPU gửi $$2 \cdot \tfrac{1}{2} \cdot 14 = 14$$ GB, nên

$$
\frac{14\ \text{GB}}{32\ \text{GB/s}} \approx 0.44 \text{ s}.
$$

**Hai RTX A6000 với cầu nối NVLink** ($$\beta \approx 56$$ GB/s): $$14 / 56.25 \approx 0.25$$ s.

**Bốn GPU qua PCIe 4.0** ($$p = 4$$): $$2 \cdot \tfrac{3}{4} \cdot 14 = 21$$ GB mỗi GPU, $$21 / 32 \approx 0.66$$ s, và thực tế còn chậm hơn, vì bốn GPU dùng chung các đường PCIe của CPU.

**Tám A100 với NVLink và NVSwitch** ($$p = 8$$, $$\beta \approx 300$$ GB/s): $$2 \cdot \tfrac{7}{8} \cdot 14 = 24.5$$ GB, $$24.5 / 300 \approx 82$$ ms.

**Hai server, mỗi server 8 A100, nối qua InfiniBand 200 Gb/s**, mỗi GPU một NIC ($$\beta \approx 25$$ GB/s giữa các server). Một ring phẳng đi qua cả 16 GPU sẽ chạy ở tốc độ của mạng và tốn $$2 \cdot \tfrac{15}{16} \cdot 14 / 25 \approx 1.05$$ s. NCCL đạt được hiệu quả của một all-reduce phân cấp, vốn gửi ít dữ liệu hơn qua mạng:

1. **Bên trong mỗi server**, một reduce-scatter qua NVLink cộng gradient của tám GPU và để lại cho mỗi GPU một phần tám của tổng, $$14/8 = 1.75$$ GB. Bước này mất $$\tfrac{7}{8} \cdot 14 / 300 \approx 41$$ ms.
2. **Giữa hai server**, mỗi GPU all-reduce phần 1.75 GB của mình với GPU tương ứng ở server kia. Tám NIC làm việc song song, nên bước này mất $$2 \cdot \tfrac{1}{2} \cdot 1.75 / 25 = 70$$ ms.
3. **Bên trong mỗi server**, một all-gather qua NVLink đưa cho mỗi GPU đủ cả tám mảnh đã xong. Bước này mất thêm 41 ms.

Tổng cộng khoảng 150 ms, nhanh hơn ring phẳng khoảng bảy lần.

Giờ hãy so với phần tính toán. Với 16K token mỗi GPU mỗi bước, một bước tốn $$6 \cdot 7 \times 10^9 \cdot 16{,}384 \approx 6.9 \times 10^{14}$$ FLOP mỗi GPU, khoảng 5.5 s trên A100 và 11 s trên A6000 ở mức MFU 40%. Vậy:

| cấu hình | all-reduce | tính toán mỗi bước | tỉ lệ truyền thông (không chạy chồng) |
|---|---|---|---|
| 2 × A6000, PCIe 4.0 | ≈ 0.44 s | ≈ 11 s | ≈ 4% |
| 2 × A6000, cầu nối NVLink | ≈ 0.25 s | ≈ 11 s | ≈ 2% |
| 8 × A100, NVSwitch | ≈ 0.08 s | ≈ 5.5 s | ≈ 1.5% |
| 2 × 8 A100, IB 200 Gb/s | ≈ 0.15 s | ≈ 5.5 s | ≈ 3% |

(Toàn bộ trạng thái huấn luyện của mô hình 7B là 112 GB, không card nào ở đây chứa nổi một mình. [[ZeRO and FSDP|Chia mảnh]] trên tám A100 thì mỗi card giữ 14 GB, nhưng trên hai A6000 vẫn là 56 GB, vượt quá 48 GB của chúng, nên hãy coi hai dòng đầu chỉ là phép so sánh giữa các đường kết nối. Chia mảnh trạng thái optimizer và gradient vẫn gửi lượng byte như vậy, dưới dạng một reduce-scatter cộng một all-gather, nên các con số thời gian vẫn đúng; chia mảnh cả trọng số thì gửi nhiều gấp khoảng 1.5 lần.)

Bài học không phải là "PCIe là đủ", mà là "song song dữ liệu với batch lớn trên mỗi GPU ít đòi hỏi về đường truyền". DDP còn chạy all-reduce chồng lên lượt backward. Bức tranh thay đổi trong ba trường hợp:

- **Batch nhỏ trên mỗi GPU, hoặc mô hình nhỏ và nhanh**: phần tính toán co lại, và cùng lượng byte gradient đó trở thành một phần lớn của mỗi bước.
- **Tensor parallelism**: activation được trao đổi nhiều lần trong mỗi lớp, và phần tính toán không thể đi tiếp cho tới khi chúng đến nơi, nên cần băng thông cỡ NVLink ([[Tensor and Pipeline Parallelism#Why tensor parallelism stays inside a node|Vì sao tensor parallelism chỉ nằm trong một node]]). Qua PCIe, chia một mô hình cho nhiều GPU theo cách này có thể còn chậm hơn chạy trên một GPU.
- **Mạng chậm giữa các node**: một đường 10 Gb/s mất $$14 / 1.25 \approx 11$$ s cho một lần all-reduce phẳng giữa 2 GPU, lâu bằng chính phần tính toán.

Vậy quy tắc khi lên kế hoạch cho một job là: đặt phần truyền thông diễn ra thường xuyên nhất và buộc phần tính toán phải chờ (tensor parallelism) lên các đường nhanh nhất, đặt song song dữ liệu và các tầng pipeline lên các đường chậm hơn, rồi dùng `nvidia-smi topo -m` và `NCCL_DEBUG=INFO` để kiểm tra rằng các đường kết nối bạn tưởng mình có đúng là những đường đang được dùng.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một lần ring all-reduce gradient bf16 của mô hình 7B ($$N = 14$$ GB) mất bao lâu trên tám H100 nối bằng NVLink 4 và NVSwitch (450 GB/s mỗi chiều)?</summary>

Mỗi GPU gửi $$2 \cdot \tfrac{7}{8} \cdot 14 = 24.5$$ GB, và $$24.5 / 450 \approx 54$$ ms. Một bước với 16K token mỗi GPU mất khoảng $$6.9 \times 10^{14} / (0.4 \times 989 \times 10^{12}) \approx 1.7$$ s trên H100 ở MFU 40%, nên phần truyền thông chiếm khoảng 3% của bước, khi chưa tính chạy chồng.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Song song dữ liệu qua PCIe chỉ tốn vài phần trăm của một bước 7B. Vậy tại sao tensor parallelism qua cùng đường PCIe đó thường còn chậm hơn chạy trên một GPU?</summary>

Song song dữ liệu trao đổi gradient mỗi bước một lần và có thể chạy chồng lên lượt backward. Tensor parallelism all-reduce activation nhiều lần trong mỗi lớp, và phép nhân ma trận tiếp theo không thể bắt đầu cho tới khi dữ liệu đến nơi, nên truyền thông nằm ngay trên đường găng. Nó cần băng thông cỡ NVLink, vì vậy nó chỉ nằm trong một server.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một đồng nghiệp so InfiniBand 400 Gb/s với con số NVLink "900 GB/s" của H100 và kết luận NVLink chỉ nhanh gấp khoảng hai lần. Phép so sánh này sai ở hai chỗ nào?</summary>

Tốc độ mạng tính bằng gigabit, nên 400 Gb/s là 50 GB/s. Còn 900 GB/s là tổng của cả hai chiều; NVLink 4 truyền 450 GB/s mỗi chiều. So theo từng chiều và cùng đơn vị, NVLink nhanh hơn $$450 / 50 = 9$$ lần.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trên một máy trạm 4 GPU, `nvidia-smi topo -m` hiện NV4 giữa GPU 0 và 1, giữa GPU 2 và 3, còn lại là NODE. Một job 2 GPU nên dùng những GPU nào, và all-reduce trên cả 4 GPU chạy nhanh cỡ nào?</summary>

Hãy dùng một cặp có cầu nối, `CUDA_VISIBLE_DEVICES=0,1`, để hai GPU nói chuyện với nhau ở khoảng 56 GB/s mỗi chiều thay vì qua PCIe. Một vòng ring qua cả bốn GPU buộc phải đi qua PCIe giữa hai cặp, mà một collective chỉ nhanh bằng chặng chậm nhất của nó, nên nó chạy ở tốc độ PCIe, khoảng 32 GB/s hoặc thấp hơn ([Đọc topology](#reading-the-topology-with-nvidia-smi)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một job chạy nhanh trên một server 8 GPU lại chậm đi khoảng mười lần trên hai server như thế nối bằng InfiniBand. Bạn sẽ kiểm tra gì đầu tiên?</summary>

Chạy với `NCCL_DEBUG=INFO` và xem các dòng về transport. Nếu thấy `NET/Socket` thay vì `NET/IB`, NCCL đã lùi về TCP thông thường qua Ethernet thay vì InfiniBand với RDMA, nguyên nhân kinh điển của kiểu chậm này ([NCCL chọn đường đi thế nào](#how-nccl-picks-the-path)).

</details>

## Tìm hiểu thêm {#learn-more}
- [NCCL User Guide](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/): mục biến môi trường giải thích `NCCL_DEBUG`, `NCCL_P2P_DISABLE`, `NCCL_IB_DISABLE` và `NCCL_SOCKET_IFNAME`.
- [nccl-tests](https://github.com/NVIDIA/nccl-tests): bộ benchmark; phần ghi chú về hiệu năng định nghĩa algbw và busbw.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): các chương về collective và về mạng GPU, đưa chi phí NVLink và InfiniBand vào việc chọn kiểu song song.
- [Hugging Face, The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): cách song song dữ liệu, tensor và pipeline dùng băng thông trong node và giữa các node, kèm số đo thực tế.
- [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/): các mục về bộ nhớ host page-locked, sao chép bất đồng bộ và truy cập bộ nhớ peer-to-peer.
