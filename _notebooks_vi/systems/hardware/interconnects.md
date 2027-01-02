---
title: NVLink, PCIe and Interconnects
subtitle: "Các kết nối giữa GPU"
updated: 2027-01-02
order: 6
tags: [hardware, distributed]
aliases: [NVLink, NVSwitch, PCIe, InfiniBand, GPU Interconnect]
---
> **Vì sao quan trọng?** Ngay khi một job dùng nhiều hơn một GPU, các GPU phải trao đổi gradient, activation hoặc các mảnh trọng số ở mọi bước, và đường nối giữa chúng trở thành một phần của chính chiếc máy tính. Tốc độ của các đường này chênh nhau tới 100 lần: từ vài GB/s khi nhiều thiết bị dùng chung một đường PCIe đến 450 GB/s mỗi chiều qua NVLink, đường kết nối riêng của NVIDIA giữa các GPU. Khi biết các GPU của mình dùng đường nào, bạn giải thích được vì sao cùng một script đa GPU chạy tốt trên máy này mà rất chậm trên máy khác, và vì sao tensor parallelism (chia mỗi phép nhân ma trận ra nhiều GPU) chỉ được dùng giữa các GPU nối với nhau bằng NVLink, thường là trong cùng một server. Bạn cũng đọc được kết quả của `nvidia-smi topo -m` và `NCCL_DEBUG=INFO`, vốn cho thấy những đường kết nối đang có và những đường đang được dùng.

**Cần biết trước:** [[Comparing GPUs]] · [[How a GPU Works]] · [[Memory Hierarchy and Bandwidth]]<br>**Đọc tiếp:** [[Data Parallelism]] · [[ZeRO and FSDP]] · [[Tensor and Pipeline Parallelism]] · [[Collective Communication]] · [[Monitoring GPUs]] · [[Job Schedulers and Slurm]]
{: .nb-path}

## Dây nối chở những gì {#what-the-wires-carry}
Một GPU đọc bộ nhớ của chính nó ở tốc độ 0.8–3.35 TB/s với các card dùng trong bài này, và từ 8 TB/s trở lên với các card mới nhất ([[Comparing GPUs]]). Mọi thứ rời khỏi GPU đều phải đi qua một đường kết nối chậm hơn: tối đa 0.45 TB/s mỗi chiều trên H100, kém bộ nhớ của nó 7 lần, và 0.032 TB/s qua PCIe 4.0.

Phần lớn lưu lượng này là các **phép truyền tập thể** (collective operation), trong đó mọi GPU của job cùng tham gia. [[Collective Communication]] giải thích cách chúng hoạt động; ở đây chỉ cần biết chúng làm gì:

- **All-reduce**: cộng một tensor trên mọi GPU rồi đưa tổng cho từng GPU.
- **All-gather**: mỗi GPU giữ một mảnh, và sau đó GPU nào cũng có đủ mọi mảnh.
- **Reduce-scatter**: cộng trên mọi GPU, nhưng mỗi GPU chỉ giữ lại một mảnh của tổng.
- **All-to-all**: mỗi GPU gửi cho từng GPU khác một mảnh khác nhau.

Dưới đây là các loại dữ liệu phải di chuyển, và lượng của từng loại:

- **Batch đầu vào**, từ bộ nhớ CPU lên GPU, ở mọi bước. Lượng này nhỏ: một batch 256 ảnh kích thước 224 × 224 pixel với 3 màu ở fp32 là 256 × 224 × 224 × 3 × 4 byte ≈ 154 MB.
- **Gradient** khi huấn luyện [[Data Parallelism|song song dữ liệu]], trong đó mỗi GPU có một bản sao đầy đủ của mô hình và phần batch của riêng mình. Các bản sao phải luôn giống nhau, nên mỗi bước có một lần all-reduce toàn bộ gradient. Với $$N$$ byte gradient, mỗi GPU gửi khoảng $$2N$$ byte, như ví dụ ở cuối bài cho thấy. Mô hình 7B ở bf16 có $$N = 7 \times 10^9 \times 2 = 14 \times 10^9$$ byte, tức 14 GB.
- **Các mảnh trọng số** trong [[ZeRO and FSDP|FSDP]], trong đó mỗi GPU chỉ lưu một phần (shard) của trọng số. Trọng số của mỗi lớp được all-gather trước lượt forward và một lần nữa trước lượt backward, còn gradient được reduce-scatter. Mỗi phép trong ba phép này gửi khoảng $$N$$ byte, tổng cộng $$3N$$, gấp 1.5 lần mức $$2N$$ của song song dữ liệu.
- **Activation** trong [[Tensor and Pipeline Parallelism|tensor parallelism]]: mỗi GPU tính một phần của mọi phép nhân ma trận, nên ở mỗi lớp các kết quả từng phần phải được cộng lại bằng vài lần all-reduce. Mỗi lần như vậy chở một activation gồm, cho mỗi token, một vector có độ dài bằng độ rộng của mô hình. Phép nhân tiếp theo cần tổng này, nên các GPU phải chờ trong lúc truyền; ngược lại, gradient có thể được truyền trong khi các lớp khác đang được tính.
- **Vector của token** trong các lớp [[Mixture of Experts|mixture-of-experts]]: mỗi token được gửi tới GPU giữ expert được chọn cho nó, rồi kết quả được gửi trả về (hai lần all-to-all). Trong các hệ thống [[Inference Serving|suy luận]] lớn, **KV cache** cũng được truyền giữa các server, khi một server đọc prompt còn một server khác viết câu trả lời.

Vì vậy câu hỏi "đường kết nối của tôi có đủ nhanh không?" không có một câu trả lời chung. Hãy so hai khoảng thời gian: đường kết nối cần bao lâu để truyền số byte của một bước, và các GPU tính toán bao lâu trong bước đó. Ví dụ ở cuối bài làm việc này cho bốn kiểu máy.

## Bậc thang băng thông {#a-ladder-of-bandwidths}
Dưới đây là các đường kết nối, từ nhanh nhất đến chậm nhất, với số liệu đỉnh xấp xỉ cho mỗi GPU và mỗi chiều (một đường kết nối chở cùng một lượng dữ liệu theo cả hai chiều cùng lúc; tài liệu kỹ thuật thường cộng hai chiều lại và ghi là băng thông "total" hay "bidirectional"). PCIe và NVLink nối các thiết bị bên trong một server. InfiniBand và Ethernet là mạng giữa các server, còn XDR, NDR và HDR là các thế hệ của InfiniBand, từ mới đến cũ. Các phần dưới đây giải thích từng loại.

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

Tốc độ mạng được ghi bằng gigabit (Gb) mỗi giây. Một byte có 8 bit, nên hãy chia cho 8 để ra gigabyte: 400 Gb/s là 50 GB/s. Mọi con số trong bảng đều là giá trị đỉnh; trong thực tế, một phép collective đạt có lẽ khoảng 70–90% mức đó khi đường kết nối hoạt động bình thường.

## PCIe {#pcie}
**PCIe** (PCI Express) là đường nối chuẩn giữa CPU và các thiết bị cắm vào máy tính: GPU, card mạng và ổ đĩa thể rắn nhanh (ổ NVMe). Một đường PCIe gồm nhiều **lane**. Mỗi lane có một cặp dây cho mỗi chiều và gửi các bit lần lượt từng bit một; khe cắm GPU có 16 lane, ký hiệu **x16**. Mỗi thế hệ tăng gấp đôi tốc độ mỗi lane: khoảng 1 GB/s mỗi lane mỗi chiều với PCIe 3.0, 2 GB/s với 4.0, 4 GB/s với 5.0, 8 GB/s với 6.0. Vì vậy một khe x16 thế hệ 4 chở được 16 × 2 = 32 GB/s mỗi chiều.

Các lane bắt đầu từ CPU, ở một bộ phận gọi là *root complex*, và số lượng là cố định. CPU máy bàn có khoảng 20–24 lane, không đủ cho hai GPU ở x16 (32 lane), nên một máy bàn có hai GPU thường chạy mỗi GPU ở x8, tức một nửa tốc độ. CPU máy trạm và máy chủ có 64–128 lane, đủ cho vài GPU ở x16 cộng thêm card mạng. Server có nhiều GPU còn dùng **PCIe switch**, những con chip nối nhiều thiết bị vào một đường x16 đi lên CPU. Các GPU nằm dưới cùng một switch có thể gửi dữ liệu cho nhau mà không cần đi qua CPU, nhưng phải dùng chung đường x16 đó khi gửi tới mọi nơi khác. Nếu bốn GPU dưới cùng một switch cùng lúc đọc từ bộ nhớ CPU qua PCIe 4.0, mỗi GPU chỉ được khoảng 32 / 4 = 8 GB/s.

Khi máy tính khởi động, card và khe cắm thống nhất thế hệ và số lane cao nhất mà cả hai cùng hỗ trợ. Bạn có thể kiểm tra mỗi GPU được mức nào:

```bash
nvidia-smi --query-gpu=index,name,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max --format=csv
```

GPU đang rảnh sẽ hạ xuống thế hệ PCIe thấp hơn để tiết kiệm điện, nên hãy đọc `gen.current` khi đang có job chạy. Nếu `width.current` là 8 trong khi `width.max` là 16, nghĩa là chỉ một nửa số lane được dùng, do khe cắm hoặc do dây riser (dây nối dài giữa khe cắm và card).

### Sao chép từ host sang device và pinned memory {#host-to-device-copies-and-pinned-memory}
Theo cách gọi của CUDA, phần máy tính quanh GPU là *host*, gồm CPU và bộ nhớ của nó, còn GPU là *device*. Việc sao chép giữa hai bộ nhớ do những đơn vị riêng của GPU đảm nhận, gọi là **copy engine**, dùng DMA (direct memory access, truy cập bộ nhớ trực tiếp): engine tự đọc bộ nhớ host trong khi các core của GPU và CPU làm việc khác. Muốn vậy, dữ liệu phải nằm yên ở một chỗ cố định trong chip nhớ. Bình thường, hệ điều hành được phép di chuyển bộ nhớ của một chương trình theo từng khối nhỏ gọi là trang (page), hoặc ghi chúng ra đĩa khi thiếu bộ nhớ (*swap*); bộ nhớ như vậy gọi là *pageable*. Bộ nhớ **pinned** (page-locked, khóa trang) là bộ nhớ mà hệ điều hành cam kết để yên tại chỗ.

Vì vậy, sao chép từ bộ nhớ pageable phải qua hai bước: CPU chép dữ liệu vào một bộ đệm pinned của driver trước, rồi từ đó copy engine mới chuyển lên GPU. Bước đầu tốn thời gian CPU, và chương trình phải chờ nó xong (việc chép là *đồng bộ*, synchronous).

Trong PyTorch, cách khắc phục là hai cờ luôn đi cùng nhau:

```python
loader = torch.utils.data.DataLoader(ds, batch_size=256, num_workers=8, pin_memory=True)
for x, y in loader:
    x = x.to("cuda", non_blocking=True)   # async DMA from pinned memory
    y = y.to("cuda", non_blocking=True)
    loss = model(x, y)                     # queued on the same CUDA stream, runs after the copy
```

`pin_memory=True` khiến loader đặt mỗi batch vào pinned memory; `non_blocking=True` cho phép CPU đi tiếp và xếp hàng việc sau đó thay vì chờ chép xong. Ở đây làm vậy vẫn an toàn vì việc chép và mô hình chạy trên cùng một *stream*, tức một hàng đợi mà GPU thực hiện các việc theo đúng thứ tự. Batch ảnh 154 MB ở trên mất $$0.154 / 25 \approx 0.006$$ s, tức 6 ms, ở 25 GB/s, một tốc độ thực tế với PCIe 4.0. Khoảng này nhỏ so với một bước huấn luyện vài trăm mili giây, nhưng trong lúc đó GPU chỉ ngồi chờ, trừ khi batch tiếp theo được chép trong khi batch hiện tại vẫn đang được tính. Chép từ bộ nhớ pageable thì mất nhiều thời gian hơn vì có thêm một bước. Với mô hình mà mỗi bước chỉ vài mili giây, việc chép đầu vào có thể trở thành nút thắt ([[Monitoring GPUs]] chỉ cách phát hiện điều này). Đừng pin hàng chục GB: các trang đã pinned không thể ghi ra đĩa, nên những chương trình khác trên máy có thể bị thiếu bộ nhớ.

### Truyền dữ liệu giữa hai GPU qua PCIe {#gpu-to-gpu-over-pcie}
Hai GPU trên PCIe có thể chép thẳng vào bộ nhớ của nhau (**peer-to-peer**, P2P) nếu bo mạch và driver cho phép; trường hợp tốt nhất là hai GPU nằm dưới cùng một PCIe switch. P2P có thể không dùng được khi hai GPU thuộc hai CPU khác nhau trong một server có hai chip CPU (hai *socket*), và driver tắt P2P trên một số card tiêu dùng. Khi đó dữ liệu phải đi GPU → bộ nhớ host → GPU. Như vậy là hai lần chép thay vì một, nên tốc độ thấp hơn hẳn mức đỉnh của PCIe. Bạn có thể hỏi PyTorch:

```python
import torch
print(torch.cuda.can_device_access_peer(0, 1))   # True if GPU 0 can read/write GPU 1 directly
```

## NVLink {#nvlink}
**NVLink** là đường kết nối riêng của NVIDIA giữa các GPU, tách biệt với PCIe. Mỗi GPU có một số cổng NVLink, và băng thông của GPU là tổng của chúng. Ở NVLink 3 và 4, một link chở 25 GB/s mỗi chiều, nên A100 với 12 link có 12 × 25 = 300 GB/s mỗi chiều, còn H100 với 18 link có 18 × 25 = 450 GB/s. NVLink 5 của Blackwell tăng gấp đôi tốc độ mỗi link lên 50 GB/s: 18 link cho 900 GB/s mỗi chiều, chính là tổng 1.8 TB/s trong bảng. NVLink 6 của Rubin tăng gấp đôi số link lên 36, và tủ rack đang bán đạt tổng 3 TB/s.

Cách đi dây quyết định những GPU nào trao đổi dữ liệu nhanh được với nhau:

- **Cầu nối (bridge) trên card máy trạm.** RTX A5000 và A6000 (cùng GeForce RTX 3090) có một đầu nối NVLink ở cạnh trên. Một cầu nối NVLink (NVLink bridge), đầu nối nhỏ cắm lên hai card cạnh nhau, nối đúng **hai** card ở khoảng 56 GB/s mỗi chiều. Cặp đó có băng thông gấp 1.8 lần PCIe 4.0, còn mọi cặp khác trong máy vẫn dùng PCIe. Thế hệ card tiêu dùng và máy trạm tiếp theo đã bỏ NVLink (dòng RTX 40 và RTX 6000 Ada không có).
- **NVLink + NVSwitch trong server HGX/DGX.** HGX là bo mạch 8 GPU của NVIDIA, được các hãng khác lắp vào server; DGX là server hoàn chỉnh của chính NVIDIA. Ở đó, các link của mỗi GPU đi tới các chip **NVSwitch** trên bo mạch, chuyển dữ liệu từ bất kỳ GPU nào tới bất kỳ GPU nào khác. Một cặp dùng được đầy đủ 300 (A100) hoặc 450 (H100) GB/s mỗi chiều, và cả tám GPU cùng lúc cũng vậy. 8 GPU này tạo thành một **NVLink domain**.
- **Domain cỡ cả rack.** Với Blackwell, các switch NVLink còn có thể nằm trong những hộp riêng bên trong rack, tức tủ chứa các server, để cả rack trở thành một domain: GB200 NVL72 nối 72 GPU ở tốc độ NVLink đầy đủ. Trong một domain như vậy, tensor parallelism, hay các expert của một mô hình mixture-of-experts, có thể trải ra tới 72 GPU thay vì 8 trước khi phần lưu lượng này phải dùng tới mạng chậm hơn.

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
<figcaption>Hình 1. Trái: trong một server HGX 8 GPU, mọi GPU nối vào các chip NVSwitch, nên mọi cặp đều giao tiếp ở tốc độ NVLink tối đa, và mỗi GPU có card mạng riêng. Phải: trong một máy trạm 4 GPU, mỗi GPU nối với CPU qua PCIe; các cầu nối NVLink tạo ra hai cặp nhanh, nhưng lưu lượng giữa hai cặp vẫn phải đi qua PCIe, nên một vòng (ring) chạy qua cả bốn GPU (mỗi GPU chuyển dữ liệu cho GPU kế tiếp) chỉ đạt tốc độ PCIe.</figcaption>
</figure>

Hình bên phải cho thấy vì sao cầu nối không làm nhanh thêm một phép collective trên cả bốn GPU. Dữ liệu đi quanh vòng 0 → 1 → 2 → 3 → 0 dùng cầu nối từ 0 sang 1 và từ 2 sang 3, nhưng dùng PCIe từ 1 sang 2 và từ 3 về 0, và chặng chậm nhất trong số này quyết định tốc độ. Cầu nối có ích cho các job 2 GPU. Nó cũng có ích khi một job 4 GPU đặt phần lưu lượng nặng nhất, chẳng hạn tensor parallelism giữa hai GPU, vào đúng cặp có cầu nối.

## Kết nối giữa các server {#links-between-servers}
Khi một job chạy trên nhiều server, các GPU trao đổi dữ liệu qua **card mạng** (network interface card, NIC), card nối server với mạng. Các cụm huấn luyện lớn dùng **InfiniBand**, loại mạng làm riêng cho các cụm máy (phổ biến là 200 Gb/s HDR hoặc 400 Gb/s NDR mỗi cổng, mới nhất là 800 Gb/s XDR), hoặc **RoCE** (RDMA over Converged Ethernet), vốn đem lại cùng khả năng đó cho phần cứng Ethernet thông thường. Khả năng đó là **RDMA**, truy cập bộ nhớ trực tiếp từ xa: NIC ghi thẳng vào bộ nhớ của máy kia, còn CPU và hệ điều hành bên đó không phải xử lý dữ liệu. Nhờ vậy, khởi động một lần truyền chỉ mất vài micro giây, và các CPU gần như không phải làm gì.

Thêm hai cải tiến nữa giúp GPU dùng được mạng này ở tốc độ tối đa:

- **GPUDirect RDMA.** NIC đọc và ghi thẳng vào bộ nhớ GPU qua PCIe, thay vì dữ liệu phải được chép xuống bộ nhớ host trước rồi mới gửi đi. Cách này chạy tốt nhất khi NIC và GPU nằm dưới cùng một PCIe switch, vì khi đó dữ liệu không phải đi qua CPU.
- **Mỗi GPU một NIC.** Server HGX ghép mỗi GPU với một NIC riêng (tám NIC mỗi server), để cả tám GPU cùng gửi song song ở tốc độ mạng tối đa. Với các cổng 400 Gb/s, mỗi GPU được 50 GB/s và cả server được tổng 8 × 50 = 400 GB/s. Con số này vẫn kém 9 lần so với NVLink bên trong một server H100, nơi mỗi GPU được 450 GB/s.

Hình 2 cho thấy các thành phần này ghép thành một cụm như thế nào: các NVLink domain gồm 8 GPU, nối với nhau bằng các switch InfiniBand. Một *node* là một server của cụm.

<figure class="nb-fig">
<img src="/assets/img/notebook/interconnects-h100-cluster.png" alt="Sơ đồ một cụm H100: hai node, mỗi node có tám GPU H100 nối đầy đủ với bốn switch NVLink, đi lên các switch InfiniBand lá (leaf), rồi các switch lá nối lên các switch InfiniBand trục (spine), kèm chú thích giải thích node, switch NVLink, switch lá và trục, cùng cấu trúc fat-tree." width="680" loading="lazy">
<figcaption>Hình 2. Một cụm H100 điển hình. Trong mỗi node (một NVLink domain), tám GPU tới được nhau qua các switch NVLink (NVLS, màu xanh lá). Giữa các node, dữ liệu đi qua hai tầng switch InfiniBand (IBS): mỗi node nối vào các switch lá (leaf), và các switch này nối lên các switch trục (spine) phía trên. Cách bố trí này gọi là fat tree. Nó có băng thông ở tầng trên bằng ở tầng dưới, nên một nửa số node bất kỳ gửi được cho nửa còn lại ở tốc độ mạng tối đa (băng thông chia đôi đầy đủ, full bisection bandwidth). Hai tầng switch đủ cho một đến hai nghìn GPU; các cụm lớn hơn cần thêm tầng thứ ba. Mọi thứ đi ra khỏi node đều chạy ở tốc độ mạng, chậm hơn NVLink 9 lần với các cổng 400 Gb/s.
<span class="nb-credit">Nguồn: Austin et al. (2025), <a href="https://jax-ml.github.io/scaling-book/gpus/">How to Scale Your Model</a>, "How to Think About GPUs". MIT.</span></figcaption>
</figure>

Một server trong phòng lab thường chỉ có một cổng Ethernet 10 hoặc 25 Gb/s, tức 1.25 hoặc khoảng 3 GB/s cho tất cả GPU của nó cộng lại. Huấn luyện trên nhiều server như vậy chỉ thực tế với các job ít khi phải trao đổi dữ liệu.

## Đọc topology bằng nvidia-smi {#reading-the-topology-with-nvidia-smi}
Để xem các GPU trong một máy được nối với nhau ra sao, hãy chạy

```bash
nvidia-smi topo -m
```

Lệnh này in ra một ma trận với một hàng và một cột cho mỗi GPU (và cho mỗi NIC, nếu có), cùng hai cột nữa về CPU. Trong một server có hai chip CPU, mỗi chip có phần bộ nhớ chính của riêng nó; một chip cùng với bộ nhớ của nó gọi là một *NUMA node* (NUMA: non-uniform memory access), và truy cập bộ nhớ của chip kia thì mất nhiều thời gian hơn. Hai cột này cho biết những core CPU nào và NUMA node nào gần mỗi GPU nhất, gọi là *affinity*. Mỗi ô ghi đường đi giữa hai thiết bị. Bảng dưới liệt kê các mã từ tốt nhất đến tệ nhất; *cầu PCIe* (PCIe bridge) trong bảng là một điểm nối bên trong PCIe switch, còn *host bridge* là nơi các lane PCIe đi vào CPU:

| mã | đường đi giữa hai thiết bị |
|---|---|
| NV# | một nhóm # NVLink gộp lại (nối thẳng, hoặc qua NVSwitch) |
| PIX | qua tối đa một cầu PCIe (ví dụ cùng một PCIe switch) |
| PXB | qua nhiều cầu PCIe, nhưng không đi qua CPU |
| PHB | qua một PCIe host bridge, thường là CPU |
| NODE | qua kết nối giữa các PCIe host bridge trong cùng một NUMA node |
| SYS | đi qua giữa các socket CPU (đường nối giữa các NUMA node) |
| X | chính thiết bị đó |

Một server H100 HGX 8 GPU hiện NV18 giữa mọi cặp GPU (NV12 trên server A100): mỗi GPU dùng được cả 18 (hoặc 12) link của nó để tới bất kỳ GPU nào khác qua NVSwitch. Một máy trạm 4 GPU với hai cặp có cầu nối có thể trông như sau (chỉ để minh họa, ít cột hơn kết quả thật; con số sau NV tùy loại card, và NV4 nghĩa là cầu nối chở 4 link):

```text
        GPU0    GPU1    GPU2    GPU3    CPU Affinity    NUMA Affinity
GPU0     X      NV4     NODE    NODE    0-31            0
GPU1    NV4      X      NODE    NODE    0-31            0
GPU2    NODE    NODE     X      NV4     0-31            0
GPU3    NODE    NODE    NV4      X      0-31            0
```

GPU 0 và 1 là một cặp có cầu nối, GPU 2 và 3 cũng vậy; mọi cặp khác đều đi qua các PCIe host bridge của CPU. Trên server có hai chip CPU, bạn sẽ thấy thêm SYS: dữ liệu phải đi từ CPU này sang CPU kia, đường chậm nhất bên trong một máy. Các cột affinity cho biết các core CPU từ 0 đến 31 ở gần những GPU này nhất. Nếu các tiến trình worker của data loader lại chạy trên CPU kia, mỗi batch phải đi thêm một chặng từ CPU này sang CPU khác.

Trong thực tế, bảng này cho bạn biết hai điều. Nếu bạn dùng hai GPU trên một máy như thế, hãy chọn một cặp có cầu nối bằng biến môi trường `CUDA_VISIBLE_DEVICES=0,1` (chứ không phải `0,2`), biến quyết định chương trình nhìn thấy những GPU nào. Hãy đặt thêm `CUDA_DEVICE_ORDER=PCI_BUS_ID`, để các số này chỉ đúng những GPU mà `nvidia-smi` hiển thị: mặc định CUDA xếp GPU nhanh nhất lên đầu, nên trên máy có nhiều loại card, hai thứ tự có thể khác nhau. Còn nếu máy có NIC, hãy tìm các cặp GPU-NIC được đánh dấu PIX hoặc PXB: đường đi của chúng không qua CPU, điều mà GPUDirect RDMA cần để chạy nhanh.

## NCCL chọn đường đi thế nào {#how-nccl-picks-the-path}
`torch.distributed` của PyTorch gửi các phép collective qua **NCCL** (NVIDIA Collective Communications Library). Khi khởi động, NCCL đọc topology (những thiết bị nào nối với nhau, và nối bằng gì) giống như `nvidia-smi topo -m`. Sau đó nó tìm đường nhanh nhất giữa các GPU. Bên trong một server, đó là NVLink nếu có, rồi đến PCIe P2P, rồi đến việc chép qua một phần bộ nhớ host mà các tiến trình dùng chung. Giữa các server, đó là InfiniBand với GPUDirect RDMA nếu có, nếu không thì là TCP, giao thức mạng thông thường của internet, do hệ điều hành xử lý.

Trên các đường này, NCCL dựng các **ring** (vòng), trong đó mỗi GPU chuyển dữ liệu cho GPU kế tiếp, và các **tree** (cây), trong đó dữ liệu được gộp dần từ nhiều GPU về một GPU rồi gửi trở lại. Với mỗi phép collective, nó chọn một trong hai, chủ yếu theo kích thước thông điệp. Với ring, mỗi GPU gửi số byte ít nhất có thể, tốt nhất cho thông điệp lớn. Với tree, số bước phải nối tiếp nhau ít hơn, tốt nhất cho thông điệp nhỏ hoặc khi có nhiều node, lúc độ trễ của mỗi bước đáng kể hơn số byte. Phép so sánh này được suy ra trong [[Collective Communication#A cost model with latency and bandwidth|Collective Communication]].

Để xem NCCL đã chọn gì, hãy đặt một biến môi trường khi khởi động job. Ở đây `torchrun`, chương trình khởi chạy của PyTorch, chạy `train.py` với một tiến trình cho mỗi GPU trong 4 GPU; `tee` lưu thêm kết quả vào một file, và `grep` in ra các dòng nói về đường đi:

```bash
NCCL_DEBUG=INFO torchrun --nproc_per_node=4 train.py 2>&1 | tee nccl.log
grep -E "via|NET/" nccl.log | head      # which transport each channel uses
```

Những dòng như `via P2P/IPC` hay `via P2P/direct pointer` nghĩa là chép thẳng từ GPU sang GPU (NVLink hoặc PCIe P2P), còn `via SHM` nghĩa là chép qua bộ nhớ host dùng chung. `NET/IB` nghĩa là lưu lượng giữa các node đi qua InfiniBand, còn `NET/Socket` nghĩa là đi qua TCP. Khi huấn luyện trên hai node chậm đi mười lần, một dòng `NET/Socket` ngoài dự kiến là nguyên nhân thường gặp: nếu lưu lượng rơi từ cổng InfiniBand 200 Gb/s xuống cổng Ethernet 10 Gb/s, mỗi lần truyền mất thời gian gấp 20 lần. Vài biến khác hữu ích khi tìm lỗi (không phải để dùng hằng ngày). `NCCL_P2P_DISABLE=1` và `NCCL_IB_DISABLE=1` tắt P2P hoặc InfiniBand; nếu không có nó mà job chạy được, bạn biết lỗi nằm ở đâu. `NCCL_SOCKET_IFNAME` chỉ định card mạng mà TCP sẽ dùng.

Muốn đo một đường kết nối thay vì đoán, hãy dùng `nccl-tests` của NVIDIA, những chương trình nhỏ đo thời gian một phép collective trên một dải kích thước thông điệp:

```bash
./build/all_reduce_perf -b 8M -e 4G -f 2 -g 4     # all-reduce from 8 MB to 4 GB, doubling, on 4 GPUs
```

Công cụ này báo hai loại băng thông. *algbw* là kích thước thông điệp chia cho thời gian. Nhưng trong một ring all-reduce trên $$p$$ GPU, mỗi GPU gửi nhiều hơn kích thước thông điệp, gấp $$2(p-1)/p$$ lần (phần sau cho thấy vì sao), và *busbw* là algbw nhân với hệ số này. Ví dụ, nếu 4 GPU cần 0.1 s cho một thông điệp 2 GB, algbw là 2 / 0.1 = 20 GB/s, hệ số là 2 · 3/4 = 1.5, và busbw là 30 GB/s. Vậy busbw là băng thông mà các đường kết nối thực sự đạt được, và bạn có thể so nó với bảng băng thông ở trên: 30 GB/s là gần mức 32 của PCIe 4.0.

## All-reduce gradient của mô hình 7B trên bốn kiểu máy {#all-reducing-7b-gradients-on-four-kinds-of-machine}
Một lần all-reduce gradient bf16 của mô hình 7B ($$N = 14$$ GB) mất bao lâu, và điều đó có đáng kể không? Ta dùng ring all-reduce. $$p$$ GPU chuyền dữ liệu cho nhau theo vòng tròn, và gradient được cắt thành $$p$$ mảnh kích thước $$N/p$$. Các mảnh đi quanh vòng hai lượt: một lượt để cộng dồn, và một lượt để phát các tổng đã xong. Ở mỗi lượt trong hai lượt này, một mảnh đi $$p - 1$$ chặng để tới đủ $$p$$ GPU, và mọi GPU cùng gửi một lúc, nên mỗi GPU gửi $$p - 1$$ mảnh mỗi lượt. Tổng cộng nó gửi $$2 \, (p - 1)$$ mảnh, mỗi mảnh $$N/p$$ byte, tức là

$$
2 \, \frac{p - 1}{p} \, N
$$

byte ([[Collective Communication#Counting the bytes|chứng minh ở đây]]). Đường kết nối chậm nhất trên vòng quyết định tốc độ. Vì vậy thời gian bằng số byte đó chia cho băng thông mỗi chiều $$\beta$$ của đường này; ta bỏ qua độ trễ, khoảng chờ cố định cỡ micro giây khi bắt đầu mỗi lần truyền, vì chuyển 14 GB mất lâu hơn nhiều.

**Hai GPU qua PCIe 4.0** ($$p = 2$$, $$\beta \approx 32$$ GB/s): mỗi GPU gửi $$2 \cdot \tfrac{1}{2} \cdot 14 = 14$$ GB, nên

$$
\frac{14\ \text{GB}}{32\ \text{GB/s}} \approx 0.44 \text{ s}.
$$

**Hai RTX A6000 với cầu nối NVLink** ($$\beta \approx 56$$ GB/s): cũng 14 GB đó nhưng qua đường nhanh hơn, $$14 / 56.25 \approx 0.25$$ s.

**Bốn GPU qua PCIe 4.0** ($$p = 4$$): $$2 \cdot \tfrac{3}{4} \cdot 14 = 21$$ GB mỗi GPU, $$21 / 32 \approx 0.66$$ s, và thực tế còn chậm hơn, vì bốn GPU dùng chung các đường PCIe của CPU.

**Tám A100 với NVLink và NVSwitch** ($$p = 8$$, $$\beta \approx 300$$ GB/s): $$2 \cdot \tfrac{7}{8} \cdot 14 = 24.5$$ GB, $$24.5 / 300 \approx 82$$ ms.

**Hai server, mỗi server 8 A100, nối qua InfiniBand 200 Gb/s**, mỗi GPU một NIC ($$\beta \approx 25$$ GB/s giữa các server). Một ring đi qua cả 16 GPU (ring phẳng, coi mọi GPU như nhau) sẽ chạy ở tốc độ của đường chậm nhất, tức là mạng, và mất $$2 \cdot \tfrac{15}{16} \cdot 14 / 25 \approx 1.05$$ s. Một all-reduce phân cấp làm việc bên trong mỗi server trước, nhờ vậy gửi ít dữ liệu hơn qua mạng; NCCL đạt được hiệu quả tương đương. Cách phân cấp này có ba bước:

1. **Bên trong mỗi server**, một reduce-scatter qua NVLink cộng gradient của tám GPU và để lại cho mỗi GPU một phần tám của tổng, $$14/8 = 1.75$$ GB. Bước này mất $$\tfrac{7}{8} \cdot 14 / 300 \approx 41$$ ms.
2. **Giữa hai server**, mỗi GPU all-reduce phần 1.75 GB của mình với GPU tương ứng ở server kia. Tám NIC làm việc song song, nên bước này mất $$2 \cdot \tfrac{1}{2} \cdot 1.75 / 25 = 70$$ ms.
3. **Bên trong mỗi server**, một all-gather qua NVLink đưa cho mỗi GPU đủ cả tám mảnh đã xong. Bước này mất thêm 41 ms.

Tổng cộng khoảng 150 ms, nhanh hơn ring phẳng khoảng bảy lần.

Giờ hãy so với thời gian của phần tính toán. Huấn luyện tốn khoảng 6 FLOP cho mỗi tham số và mỗi token ([[Comparing GPUs#Training time from FLOPs and MFU|giải thích ở đây]]). Với 16K = 16,384 token mỗi GPU mỗi bước, một bước tốn $$6 \cdot 7 \times 10^9 \cdot 16{,}384 \approx 6.9 \times 10^{14}$$ FLOP mỗi GPU. Ở mức MFU 40%, tức 40% tốc độ đỉnh, A100 đạt 125 TFLOP/s và cần khoảng 5.5 s, còn A6000 đạt 62 TFLOP/s và cần khoảng 11 s. Cột cuối chia thời gian all-reduce cho thời gian của cả bước, nếu all-reduce chỉ bắt đầu sau khi tính toán xong (không chạy chồng):

| cấu hình | all-reduce | tính toán mỗi bước | tỉ lệ truyền thông (không chạy chồng) |
|---|---|---|---|
| 2 × A6000, PCIe 4.0 | ≈ 0.44 s | ≈ 11 s | ≈ 4% |
| 2 × A6000, cầu nối NVLink | ≈ 0.25 s | ≈ 11 s | ≈ 2% |
| 8 × A100, NVSwitch | ≈ 0.08 s | ≈ 5.5 s | ≈ 1.5% |
| 2 × 8 A100, IB 200 Gb/s | ≈ 0.15 s | ≈ 5.5 s | ≈ 3% |

(Toàn bộ trạng thái huấn luyện của mô hình 7B là 112 GB, với 16 byte mỗi tham số, không card nào ở đây chứa nổi một mình. [[ZeRO and FSDP|Chia mảnh]] trên tám A100 thì mỗi card giữ 14 GB, nhưng trên hai A6000 vẫn là 56 GB, vượt quá 48 GB của chúng, nên hãy coi hai dòng đầu chỉ là phép so sánh giữa các đường kết nối. Chia mảnh trạng thái optimizer và gradient vẫn gửi lượng byte như vậy, dưới dạng một reduce-scatter cộng một all-gather, nên các con số thời gian vẫn đúng; chia mảnh cả trọng số thì gửi nhiều gấp khoảng 1.5 lần.)

Vậy với song song dữ liệu và từng này token trên mỗi GPU, ngay cả PCIe cũng chỉ tốn vài phần trăm của bước. Ngoài ra DDP, cách huấn luyện song song dữ liệu của PyTorch, còn che bớt một phần thời gian đó, vì nó gửi gradient của các lớp cuối trong khi lượt backward vẫn đang tính gradient của các lớp trước. Điều này không đúng với mọi job. Tỉ lệ truyền thông tăng lên trong ba trường hợp:

- **Batch nhỏ trên mỗi GPU, hoặc mô hình nhỏ và nhanh**: phần tính toán mỗi bước co lại, nhưng số byte gradient không phụ thuộc vào batch. Với 1,024 token mỗi GPU thay vì 16,384, A6000 chỉ tính trong 0.7 s, và 0.44 s qua PCIe chiếm 39% của bước.
- **Tensor parallelism**: activation được trao đổi nhiều lần trong mỗi lớp, và phần tính toán không thể đi tiếp cho tới khi chúng đến nơi, nên cần mức hàng trăm GB/s của NVLink ([[Tensor and Pipeline Parallelism#Why tensor parallelism stays inside a node|Vì sao tensor parallelism chỉ nằm trong một node]]). Qua PCIe, chia một mô hình cho nhiều GPU theo cách này có thể còn chậm hơn chạy trên một GPU.
- **Mạng chậm giữa các node**: một đường 10 Gb/s mất $$14 / 1.25 \approx 11$$ s cho một lần all-reduce giữa 2 GPU ở hai server khác nhau, lâu bằng 11 s tính toán trên A6000, nên cả bước mất thời gian gấp đôi.

Khi lên kế hoạch cho một job, hãy đặt phần truyền thông mà tính toán phải chờ thường xuyên nhất (tensor parallelism) lên các đường nhanh nhất. Đặt song song dữ liệu, và pipeline parallelism, trong đó mỗi GPU giữ vài lớp liên tiếp và chuyển activation của mình đi tiếp, lên các đường chậm hơn. Sau đó dùng `nvidia-smi topo -m` và `NCCL_DEBUG=INFO` để kiểm tra rằng các đường kết nối bạn tưởng mình có đúng là những đường đang được dùng.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một lần ring all-reduce gradient bf16 của mô hình 7B ($$N = 14$$ GB) mất bao lâu trên tám H100 nối bằng NVLink 4 và NVSwitch (450 GB/s mỗi chiều)?</summary>

Mỗi GPU gửi $$2 \cdot \tfrac{7}{8} \cdot 14 = 24.5$$ GB, và $$24.5 / 450 \approx 54$$ ms. Một bước với 16K token mỗi GPU mất khoảng $$6.9 \times 10^{14} / (0.4 \times 989 \times 10^{12}) \approx 1.7$$ s trên H100 ở MFU 40%, nên phần truyền thông chiếm khoảng 3% của bước, khi chưa tính chạy chồng.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Song song dữ liệu qua PCIe chỉ tốn vài phần trăm của một bước 7B. Vậy tại sao tensor parallelism qua cùng đường PCIe đó thường còn chậm hơn chạy trên một GPU?</summary>

Song song dữ liệu trao đổi gradient mỗi bước một lần và có thể chạy chồng lên lượt backward. Tensor parallelism all-reduce activation nhiều lần trong mỗi lớp, và phép nhân ma trận tiếp theo không thể bắt đầu cho tới khi dữ liệu đến nơi, nên mỗi lần truyền đều làm bước dài thêm. Mỗi GPU cũng có ít phép tính hơn để làm, vì các phép nhân đã được chia nhỏ. Chỉ băng thông hàng trăm GB/s, như của NVLink, mới giữ cho các lần truyền đủ ngắn. Vì vậy tensor parallelism chỉ được dùng giữa các GPU nối với nhau bằng NVLink: thường là một server, hoặc một rack như NVL72.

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

Chạy với `NCCL_DEBUG=INFO` và xem các dòng có chữ `NET/`. Nếu thấy `NET/Socket` thay vì `NET/IB`, NCCL đã không tìm được kết nối InfiniBand hoạt động được và dùng TCP qua Ethernet thay thế, một nguyên nhân thường gặp của kiểu chậm này ([NCCL chọn đường đi thế nào](#how-nccl-picks-the-path)).

</details>

## Tìm hiểu thêm {#learn-more}
- [NCCL User Guide](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/): mục biến môi trường giải thích `NCCL_DEBUG`, `NCCL_P2P_DISABLE`, `NCCL_IB_DISABLE` và `NCCL_SOCKET_IFNAME`.
- [nccl-tests](https://github.com/NVIDIA/nccl-tests): bộ benchmark; phần ghi chú về hiệu năng định nghĩa algbw và busbw.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): các chương về collective và về mạng GPU, đưa chi phí NVLink và InfiniBand vào việc chọn kiểu song song.
- [Hugging Face, The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): cách song song dữ liệu, tensor và pipeline dùng băng thông trong node và giữa các node, kèm số đo thực tế.
- [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/): các mục về bộ nhớ host page-locked, sao chép bất đồng bộ và truy cập bộ nhớ peer-to-peer.
