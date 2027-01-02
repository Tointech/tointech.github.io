---
title: Monitoring GPUs
subtitle: "Theo dõi GPU"
updated: 2027-01-02
order: 3
tags: [gpu-server, monitoring]
aliases: [nvidia-smi, nvtop, CUDA_VISIBLE_DEVICES, GPU Utilization]
---
> **Vì sao quan trọng?** Thời gian GPU rất đắt, và một GPU có thể trông như đang bận mà làm được rất ít việc có ích. Lệnh `nvidia-smi` cho thấy trạng thái của mọi GPU trên server. Đọc được nó, bạn biết một card có đang trống không, chương trình của ai đang chạy trên đó, job của chính bạn có khiến card làm việc liên tục không, và vì sao bộ nhớ vẫn bị chiếm sau khi chương trình crash. Điều này có thể tiết kiệm rất nhiều thời gian. Chẳng hạn, nếu một nửa thời gian GPU phải ngồi chờ batch dữ liệu tiếp theo, thì sửa phần nạp dữ liệu sẽ giúp huấn luyện nhanh lên tới hai lần.

**Cần biết trước:** [[How a GPU Works]] · [[Processes and Resources]] · [[tmux and Long-Running Jobs]] · [[Comparing GPUs]]<br>**Đọc tiếp:** [[CUDA, Drivers and Python Environments]] · [[Job Schedulers and Slurm]] · [[Kernels and Compilers]] · [[Debugging Training]]
{: .nb-path}

## Các con số đến từ đâu {#where-the-numbers-come-from}

Hầu hết các con số trong bài này đều đến từ **driver NVIDIA**, phần mềm mà qua đó hệ điều hành điều khiển GPU. Driver giữ các bộ đếm cho từng GPU: đã cấp phát bao nhiêu bộ nhớ, kernel chạy thường xuyên đến mức nào, card đang tiêu thụ bao nhiêu điện. (*Kernel* của GPU là một hàm chạy trên GPU, chẳng hạn một phép nhân ma trận. Nó không liên quan gì đến kernel của Linux.) Một thư viện tên là **NVML** (NVIDIA Management Library) đọc các bộ đếm đó, còn `nvidia-smi` ("system management interface") là một chương trình dòng lệnh nhỏ chạy trên NVML. Các công cụ khác hiện cùng những bộ đếm đó dưới dạng khác: nvtop và gpustat trong terminal, và các biểu đồ GPU của Weights & Biases, một trang web để theo dõi các lần huấn luyện. Vì vậy khi đã hiểu các trường của nvidia-smi, bạn đọc được tất cả các công cụ này.

Từ đó rút ra hai hệ quả. Thứ nhất, nvidia-smi biết về **thiết bị và tiến trình** (process), chứ không biết gì về mô hình của bạn: nó không thể cho bạn biết lớp (layer) nào chạy chậm. Muốn biết điều đó, bạn cần một profiler, tức công cụ ghi lại mỗi phép toán mất bao lâu ([phần cuối bài](#a-first-look-at-the-pytorch-profiler)). Thứ hai, nvidia-smi nói chuyện trực tiếp với driver, nên nó bỏ qua biến `CUDA_VISIBLE_DEVICES`, biến giới hạn những GPU mà chương trình Python của bạn nhìn thấy. Vì vậy cùng một GPU có thể mang một số trong nvidia-smi và một số khác trong chương trình của bạn. Điều này được giải thích [ở dưới](#choosing-gpus-with-cuda_visible_devices).

## Đọc nvidia-smi, từng trường một {#reading-nvidia-smi-field-by-field}

Mở một terminal trên server và chạy lệnh này, không cần tham số:

```bash
nvidia-smi
```

Output dưới đây là ví dụ từ một server có hai card NVIDIA A100, một card đang bận và một card rảnh. Mỗi card có 80 GB bộ nhớ. SXM nghĩa là GPU được gắn thẳng lên bo mạch của server chứ không phải một card cắm rời. Con số của bạn sẽ khác.

```text
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 550.54.15              Driver Version: 550.54.15      CUDA Version: 12.4     |
|-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA A100-SXM4-80GB          On  |   00000000:07:00.0 Off |                    0 |
| N/A   61C    P0            352W /  400W |   71234MiB /  81920MiB |     98%      Default |
|                                         |                        |             Disabled |
+-----------------------------------------+------------------------+----------------------+
|   1  NVIDIA A100-SXM4-80GB          On  |   00000000:0F:00.0 Off |                    0 |
| N/A   33C    P0             62W /  400W |       4MiB /  81920MiB |      0%      Default |
|                                         |                        |             Disabled |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI        PID   Type   Process name                              GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|    0   N/A  N/A    123456      C   python                                      71224MiB |
+-----------------------------------------------------------------------------------------+
```

### Dòng tiêu đề {#the-header-line}

- **Driver Version** là phiên bản driver NVIDIA được cài trên máy. Chỉ quản trị viên mới thay đổi được nó.
- **CUDA Version** *không phải* là bản CUDA bạn đang dùng. Đó là phiên bản CUDA mới nhất mà driver này hỗ trợ đầy đủ. PyTorch mang theo các thư viện CUDA của riêng nó, và chúng có thể cũ hơn phiên bản hiện ở đây. Như thế không sao cả; bài [[CUDA, Drivers and Python Environments]] giải thích quy tắc này.
- Từ nhánh driver 610 (năm 2026), hai mục này được ghi là **KMD Version** (kernel-mode driver) và **CUDA UMD Version** (user-mode driver). Ý nghĩa vẫn như cũ.

### Khối thông tin của từng GPU {#the-per-gpu-block}

Mỗi GPU có ba dòng. Đi từ trái sang phải, từ trên xuống dưới:

- **GPU** là chỉ số (0, 1, ...). **Name** là tên model. **Bus-Id** là địa chỉ của khe cắm chứa card, trên bus PCI nối các card với CPU, và nvidia-smi đánh số GPU theo thứ tự các địa chỉ này. Chỉ số có thể thay đổi, chẳng hạn khi một card hỏng bị tháo ra, còn địa chỉ của khe cắm thì giữ nguyên. Bản thân card có một định danh cố định là UUID, một mã dài mà `nvidia-smi -L` in ra.
- **Persistence-M** (persistence mode, chế độ duy trì). Bình thường, khi không có chương trình nào dùng GPU, driver sẽ tắt nó đi, và chương trình kế tiếp phải chờ một giây hoặc hơn để GPU được thiết lập lại. Khi persistence mode **On**, driver giữ GPU luôn ở trạng thái đã khởi tạo. Server thường bật chế độ này lúc khởi động máy (qua daemon `nvidia-persistenced`); bạn không cần đụng tới.
- **Disp.A** (display active) cho biết trên GPU có khởi tạo màn hình hiển thị hay không. Trên server thì là Off.
- **Volatile Uncorr. ECC** đếm số lỗi bộ nhớ *không sửa được* kể từ khi driver được nạp ("volatile" nghĩa là mỗi lần như vậy bộ đếm bắt đầu lại từ 0). Thỉnh thoảng một bit trong bộ nhớ tình cờ bị đổi từ 0 sang 1 hoặc ngược lại. Bộ nhớ ECC (error-correcting code, mã sửa lỗi) lưu thêm vài bit, nhờ đó tìm ra và sửa được một bit sai. Nếu nhiều bit sai cùng lúc thì nó không sửa được, và dữ liệu bị mất. Card trung tâm dữ liệu (A100, H100) bật ECC; card workstation thường hiện Off hoặc N/A. Ở đây mà khác 0 là phần cứng có vấn đề: hãy báo quản trị viên và đừng tin các kết quả tính trên card đó.
- **Fan** là N/A trên các card trung tâm dữ liệu không có quạt riêng (quạt của server làm mát cho chúng). **Temp** là nhiệt độ của chip GPU, tính bằng °C. Khi card quá nóng, nó tự hạ xung nhịp, tức số bước nó làm trong mỗi giây, để bảo vệ mình, và job của bạn chạy chậm đi mà không có thông báo lỗi nào. `nvidia-smi -q -d TEMPERATURE` in ra các ngưỡng nhiệt mà card của bạn bắt đầu giảm tốc và tự tắt.
- **Perf** là trạng thái hiệu năng, từ P0 (hiệu năng tối đa) đến P8 hoặc P12 (rảnh, xung nhịp thấp). Card trung tâm dữ liệu khi làm việc sẽ ở P0, còn card GeForce, dòng card của NVIDIA cho máy chơi game, thường chạy chương trình CUDA ở P2. Cả hai đều bình thường, và GPU rảnh ở P8 cũng vậy.
- **Pwr:Usage/Cap** là công suất điện đang tiêu thụ và giới hạn công suất, ở đây là 352 W trên 400 W với GPU 0, và 62 W với GPU 1 đang rảnh. Công suất cho thấy card làm việc nặng đến đâu, vì phép tính nào cũng tốn năng lượng. Những phép nhân ma trận lớn khiến phần lớn con chip bận rộn và đưa card tới gần giới hạn. Một GPU chỉ chạy các kernel nhỏ, hoặc các kernel chủ yếu ngồi chờ bộ nhớ, thì tiêu thụ ít hơn rõ rệt, dù GPU-Util của nó có hiện 100%.
- **Memory-Usage** là lượng bộ nhớ GPU đang dùng trên tổng số, tính bằng MiB (1 MiB = 2²⁰ byte và 1,024 MiB = 1 GiB, nên 81920 MiB = 80 GiB). Con số này tính mọi thứ mà các chương trình đã giữ chỗ. PyTorch giữ chỗ nhiều hơn lượng mà các tensor đang cần (xem [ở dưới](#pytorchs-caching-allocator)), nên các tensor của bạn thường cần ít hơn con số hiện ra.
- **GPU-Util** được giải thích trong một phần riêng, vì nó không có nghĩa như phần lớn mọi người vẫn tưởng.
- **Compute M.** (compute mode, chế độ tính toán). *Default* cho phép nhiều tiến trình dùng chung GPU. *Exclusive_Process* chỉ cho phép một tiến trình mỗi lúc; một số cluster đặt chế độ này để hai job không thể rơi vào cùng một GPU.
- **MIG M.** là chế độ Multi-Instance GPU. A100 và H100 có thể được chia bằng phần cứng thành tối đa bảy GPU nhỏ hơn, tách biệt nhau, mỗi GPU có phần bộ nhớ riêng và phần SM riêng (SM là các nhân của GPU). Nếu MIG là *Enabled*, `nvidia-smi -L` sẽ liệt kê các instance, mỗi cái có một ID bắt đầu bằng `MIG-`, và bạn chọn một instance bằng `CUDA_VISIBLE_DEVICES=MIG-...`. Card workstation đời cũ, làm cho máy để bàn ở văn phòng (A5000, A6000), không hỗ trợ MIG; một số card mới hơn, như RTX PRO 6000 Blackwell, thì có.

### Bảng tiến trình {#the-process-table}

Bảng ở dưới cùng liệt kê mọi tiến trình đang giữ bộ nhớ trên một GPU: chỉ số GPU, **PID** (mã tiến trình, xem [[Processes and Resources]]), loại (**C** = compute, tức CUDA; **G** = đồ họa), tên chương trình và lượng bộ nhớ nó đang giữ. GI và CI là ID của các instance MIG (N/A nếu không dùng MIG). Bảng này *không* cho biết người dùng là ai. Bên trong một container (một môi trường khép kín cho chương trình, xem [[Containers and Docker]]), bảng này thường trống hoặc hiện những PID mà bạn không tìm thấy ở đó. Lý do là container có danh sách tiến trình riêng với cách đánh số riêng, còn driver dùng các số của chiếc máy bên ngoài container.

## GPU-Util không phải là "phần trăm FLOPs" {#gpu-util-is-not-percent-of-flops}

NVIDIA định nghĩa GPU-Util là phần trăm thời gian, trong chu kỳ lấy mẫu gần nhất (từ 1/6 s đến 1 s tùy card), mà **có ít nhất một kernel đang chạy** trên GPU. Nó không cho biết kernel đó dùng bao nhiêu SM của GPU (streaming multiprocessor, các nhân của GPU; xem [[How a GPU Works]]). Nó cũng không cho biết kernel đang tính toán hay đang chờ dữ liệu từ bộ nhớ. FLOPs, tức số phép cộng và phép nhân mà mô hình cần, hoàn toàn không có mặt trong định nghĩa này.

<figure class="nb-fig">
<svg viewBox="0 0 640 250" width="640" role="img" aria-label="Ba dòng thời gian của GPU: huấn luyện tốt, bị data loader bỏ đói, và kernel rất nhỏ; GPU-Util đều báo 100 phần trăm cho trường hợp huấn luyện tốt và trường hợp kernel nhỏ">
<text class="ts" x="170" y="16">tỉ lệ SM bận trong một giây →</text>
<text class="tb" x="470" y="16">nvidia-smi</text>
<text class="tb" x="565" y="16">SM bận</text>
<text class="tb" x="10" y="50">Huấn luyện tốt</text>
<text class="ts" x="10" y="66">kernel lớn nối tiếp nhau</text>
<rect class="fm" x="170" y="30" width="280" height="44"/>
<rect class="f1" fill-opacity="0.7" x="170.0" y="34.4" width="86.8" height="39.6"/>
<rect class="f1" fill-opacity="0.7" x="259.6" y="34.4" width="92.4" height="39.6"/>
<rect class="f1" fill-opacity="0.7" x="354.8" y="34.4" width="92.4" height="39.6"/>
<line class="ax" x1="170" y1="74" x2="450" y2="74"/>
<text class="t" x="470" y="56">≈ 100%</text>
<text class="t" x="565" y="56">≈ 90%</text>
<text class="tb" x="10" y="122">Đói dữ liệu</text>
<text class="ts" x="10" y="138">GPU chờ từng batch</text>
<rect class="fm" x="170" y="102" width="280" height="44"/>
<rect class="f1" fill-opacity="0.7" x="170.0" y="106.4" width="28.0" height="39.6"/>
<rect class="f1" fill-opacity="0.7" x="268.0" y="106.4" width="28.0" height="39.6"/>
<rect class="f1" fill-opacity="0.7" x="366.0" y="106.4" width="28.0" height="39.6"/>
<line class="ax" x1="170" y1="146" x2="450" y2="146"/>
<text class="t" x="470" y="128">≈ 30%</text>
<text class="t" x="565" y="128">≈ 27%</text>
<text class="tb" x="10" y="194">Kernel rất nhỏ</text>
<text class="ts" x="10" y="210">mỗi lúc một kernel nhỏ</text>
<rect class="fm" x="170" y="174" width="280" height="44"/>
<rect class="f1" fill-opacity="0.7" x="170.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="184.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="198.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="212.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="226.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="240.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="254.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="268.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="282.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="296.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="310.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="324.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="338.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="352.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="366.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="380.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="394.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="408.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="422.6" y="212.7" width="12.9" height="5.3"/>
<rect class="f1" fill-opacity="0.7" x="436.6" y="212.7" width="12.9" height="5.3"/>
<line class="ax" x1="170" y1="218" x2="450" y2="218"/>
<text class="t" x="470" y="200">≈ 100%</text>
<text class="t" x="565" y="200">≈ 12%</text>
<text class="ts" x="170" y="234">0 s</text>
<text class="ts" x="436" y="234">1 s</text>
</svg>
<figcaption>Hình 1. Ba GPU giả định trong một giây. Chiều cao của các cột màu xanh là tỉ lệ SM đang được dùng, còn khoảng trống là lúc không có kernel nào chạy. GPU-Util chỉ nhìn vào các khoảng trống. Ở hàng trên gần như không có khoảng trống, và khoảng 90% số SM làm việc. Ở hàng giữa, kernel chỉ chạy 30% thời gian nên GPU-Util thấp; tính trung bình cả giây thì 30% × 90% = 27% số SM bận. Ở hàng dưới, các kernel nhỏ nối nhau không có khoảng trống, nên GPU-Util hiện 100% dù chỉ khoảng 12% số SM làm việc.</figcaption>
</figure>

Vì vậy chỉ nên đọc GPU-Util theo một chiều:

- **GPU-Util thấp là một báo động đáng tin.** Nếu nó đứng ở 30%, GPU rảnh 70% thời gian, gần như luôn là do đang chờ dữ liệu hoặc chờ CPU. Phần [Tìm nguyên nhân utilization thấp](#finding-the-cause-of-low-utilization) chỉ cách tìm ra đó là nguyên nhân nào.
- **GPU-Util cao không chứng minh là hiệu quả.** Một chương trình cho mô hình chạy từng đầu vào một, hay một mô hình có nhiều lớp rất nhỏ, sẽ khởi chạy hết kernel nhỏ này đến kernel nhỏ khác và có thể hiện 100%. Một kernel bị giới hạn bởi bộ nhớ (memory-bound), tức kernel dành phần lớn thời gian chờ dữ liệu từ bộ nhớ, cũng vậy. Với người chỉ nhìn con số phần trăm, hàng đầu và hàng cuối của Hình 1 trông giống hệt nhau.

Con số thật sự cho biết việc huấn luyện dùng được bao nhiêu phần của phần cứng là **MFU** (model FLOPs utilization): số FLOPs mỗi giây mà mô hình của bạn cần, chia cho mức tối đa GPU làm được mỗi giây. Với Transformer, huấn luyện tốn khoảng 6 FLOPs cho mỗi tham số trên mỗi token: 2 ở lượt forward và 4 ở lượt backward ([[FLOPs and Memory of a Transformer]]). Lấy ví dụ một mô hình 1.3 tỉ tham số được huấn luyện với tốc độ 12,000 token mỗi giây trên một A100. A100 làm được tối đa khoảng 312 TFLOP/s (312 × 10¹² phép tính mỗi giây) khi nhân ma trận ở bf16, một định dạng số 16 bit. Lấy số tham số nhân với số token mỗi giây rồi nhân 6, ta được số FLOPs mà mô hình cần:

$$
6 \times 1.3 \times 10^{9} \times 12{,}000 = 9.36 \times 10^{13} \text{ FLOP/s} = 93.6 \text{ TFLOP/s}
$$

$$
\text{MFU} = 93.6 / 312 = 30\%
$$

Với lần chạy này, nvidia-smi sẽ hiện gần 100%. Những lần huấn luyện mô hình lớn được tối ưu tốt thường đạt 30–50% MFU; bài [[Comparing GPUs]] có mức tối đa của các card khác. Nếu không muốn tính MFU, hai con số trong nvidia-smi đã cho biết nhiều hơn GPU-Util: **công suất điện** gần giới hạn, và **xung nhịp SM** ở tốc độ bình thường, không bị hạ vì nhiệt hay vì giới hạn công suất.

Nếu cluster của bạn chạy NVIDIA **DCGM** (Data Center GPU Manager), nó cho thấy nhiều chi tiết hơn, chẳng hạn tỉ lệ SM đang hoạt động và tỉ lệ thời gian mà Tensor Core, các đơn vị chuyên nhân ma trận, đang bận. Hãy hỏi quản trị viên xem có trang web nào hiện các biểu đồ này không.

## Theo dõi theo thời gian {#watching-over-time}

Mỗi lần gọi, nvidia-smi chỉ cho thấy một thời điểm, và một giây sau GPU có thể đã rảnh. Có ba cách để theo dõi liên tục:

```bash
watch -n 1 nvidia-smi          # chạy lại nvidia-smi mỗi giây, toàn màn hình; Ctrl-C để thoát
nvidia-smi -l 1                # vòng lặp riêng của nvidia-smi: in một bảng mới mỗi giây
nvidia-smi dmon                # mỗi GPU một dòng gọn mỗi giây: công suất, nhiệt độ, SM %, bộ nhớ %, xung nhịp
```

`watch` là công cụ đa dụng: nó chạy lại bất kỳ lệnh nào sau mỗi *n* giây và vẽ lại màn hình, nên `watch -n 2 'df -h /data'` cũng dùng được. `dmon` ("device monitor") là cách tốt nhất trong ba cách để thấy các con số thay đổi ra sao, vì mỗi giây thêm một dòng mới và các dòng trước vẫn còn trên màn hình. Chẳng hạn, với một GPU phải chờ dữ liệu, giá trị SM % sẽ lên xuống liên tục. `nvidia-smi pmon` in ra các dòng kiểu đó cho từng tiến trình.

Hai công cụ không bắt buộc nhưng dễ đọc hơn: **nvtop** vẽ biểu đồ trực tiếp về utilization và bộ nhớ của từng GPU, giống như `htop` làm với CPU, và liệt kê các tiến trình *kèm người dùng*. Trên Ubuntu đời mới nó có trong kho phần mềm chuẩn (`sudo apt install nvtop`, hoặc nhờ quản trị viên). **gpustat** (`pip install gpustat`, rồi `gpustat -i 1`) in mỗi GPU một dòng có màu, kèm người dùng và bộ nhớ của từng tiến trình. Cả hai đều đọc NVML, nên hiện cùng những con số đó.

### Ghi số liệu GPU ra file CSV {#logging-gpu-metrics-to-a-csv}

Với một lần chạy dài, bạn có thể ghi các con số ra file rồi vẽ biểu đồ sau. `--query-gpu` chọn các trường, còn `--format=csv` in chúng thành một bảng có dấu phẩy giữa các cột, để Python hay một bảng tính đọc được:

```bash
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu,clocks.sm \
           --format=csv -l 5 > gpu_log.csv &
# -l 5         lấy mẫu mỗi 5 giây
# > file &     ghi ra file và chạy nền (xem bài Processes and Resources)
kill %1        # về sau: dừng tiến trình ghi log đang chạy nền (job số 1 trong shell này)
```

File trông như thế này:

```text
timestamp, index, utilization.gpu [%], utilization.memory [%], memory.used [MiB], power.draw [W], temperature.gpu, clocks.current.sm [MHz]
2026/12/06 10:15:02.511, 0, 97 %, 41 %, 71234 MiB, 351.84 W, 61, 1410 MHz
```

Dòng thứ hai cho biết lúc 10:15:02, GPU 0 có GPU-Util 97%, dùng 71,234 MiB bộ nhớ, tiêu thụ 351.84 W, nóng 61 °C và chạy ở 1410 MHz. Con số 41% thì dễ hiểu nhầm: `utilization.memory` là tỉ lệ thời gian bộ nhớ GPU đang được đọc hoặc ghi, chứ không phải bộ nhớ đầy đến đâu (cái đó là `memory.used`). Thêm `noheader,nounits` vào format (`--format=csv,noheader,nounits`) khi một script sẽ đọc các con số; cách này bỏ dòng tiêu đề và các đơn vị. `nvidia-smi --help-query-gpu` liệt kê mọi trường kèm một dòng giải thích; đáng đọc qua một lần.

Khi một lần chạy chậm một cách khó hiểu, hãy kiểm tra xem GPU có hạ xung nhịp không và vì sao:

```bash
nvidia-smi -q -d PERFORMANCE   # "clocks event reasons" (driver cũ: "throttle reasons"): giới hạn công suất, nhiệt, rảnh...
nvidia-smi -q -d CLOCK         # xung nhịp hiện tại so với tối đa
```

Lệnh đầu liệt kê các lý do có thể khiến xung nhịp thấp, và ghi *Active* hoặc *Not Active* sau mỗi lý do. Nếu trên một card của server, mục giảm tốc vì nhiệt đang *Active* trong khi các card khác vẫn ổn, thường là hệ thống làm mát có vấn đề; hãy báo cho quản trị viên.

## Ai đang dùng GPU này? {#who-is-using-this-gpu}

Trước khi chạy bất cứ thứ gì trên server dùng chung, hãy kiểm tra xem GPU đã có người dùng chưa. nvidia-smi cho biết PID của từng tiến trình nhưng không cho biết người dùng, nên hãy tra PID đó bằng `ps`:

```bash
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
# 123456, 71224 MiB

ps -o user=,pid=,etime=,args= -p 123456
# bob   123456   2-03:14:07 python train.py --config big.yaml
```

`ps -o` chọn các cột: `user`, `pid`, `etime` (thời gian đã trôi qua kể từ khi tiến trình bắt đầu, ở đây là 2 ngày 3 giờ) và `args` (toàn bộ dòng lệnh). Dấu `=` sau mỗi tên sẽ bỏ dòng tiêu đề. Một vòng lặp làm việc này cho mọi tiến trình GPU cùng lúc:

```bash
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits \
  | while IFS=', ' read -r pid mem; do
      echo "$mem MiB  $(ps -o user=,etime=,args= -p "$pid")"
    done
```

Vòng lặp hoạt động như sau:

1. `nvidia-smi` in ra mỗi tiến trình GPU một dòng, chẳng hạn `123456, 71224`, và pipe chuyển các dòng này cho vòng lặp ([[Pipes and Text Processing]] giải thích pipe).
2. `while ... read -r pid mem` lấy từng dòng một và lưu hai cột của nó vào `pid` và `mem` ([[Users, Permissions and Scripts]] nói thêm về vòng lặp). `IFS=', '` bảo `read` tách dòng tại dấu phẩy và dấu cách.
3. `$(ps ... -p "$pid")` tra người dùng, thời gian đã chạy và dòng lệnh của PID đó, rồi `echo` in chúng ra sau lượng bộ nhớ.

Thêm hai cách nữa để tìm ai đang dùng GPU:

```bash
nvtop                          # hiện thẳng cột USER
fuser -v /dev/nvidia*          # mọi tiến trình đang mở một file thiết bị GPU
```

Trong Linux, chương trình truy cập một thiết bị qua một file đặc biệt trong `/dev`. Mọi chương trình CUDA đều mở các file `/dev/nvidia0`, `/dev/nvidia1`, ... (mỗi GPU một file) và `/dev/nvidiactl`. `fuser -v` liệt kê ai đang mở chúng, nhờ vậy bắt được cả những tiến trình mà nvidia-smi không hiện (ví dụ từ một container). Nếu không có quyền root, cách này chỉ cho bạn thấy tiến trình của chính mình, vì các file đang mở của người dùng khác là riêng tư.

## Chọn GPU bằng CUDA_VISIBLE_DEVICES {#choosing-gpus-with-cuda_visible_devices}

Mặc định, một chương trình CUDA thấy mọi GPU trên máy, và PyTorch đặt tensor của bạn lên GPU 0 nếu không được bảo khác. Trên server dùng chung, GPU 0 thường là của người khác. Biến môi trường `CUDA_VISIBLE_DEVICES` giới hạn những GPU mà tiến trình của bạn nhìn thấy. CUDA đọc biến này khi chương trình bắt đầu dùng GPU:

```bash
CUDA_VISIBLE_DEVICES=2 python train.py          # chỉ nhìn thấy GPU vật lý số 2
CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc_per_node=2 train.py   # hai tiến trình, mỗi tiến trình một GPU trong hai GPU 2 và 3
export CUDA_VISIBLE_DEVICES=1                   # áp dụng cho mọi lệnh sau đó trong shell này
CUDA_VISIBLE_DEVICES= python eval.py            # để trống: không có GPU nào (buộc chạy trên CPU)
```

(Biến môi trường là một thiết lập dạng tên=giá trị mà một tiến trình truyền lại cho các chương trình nó khởi động; bài [[Users, Permissions and Scripts]] có nói về chúng.) Bốn điều sau về biến này hay gây lỗi:

1. **Các GPU nhìn thấy được đánh số lại từ 0.** Với `CUDA_VISIBLE_DEVICES=2,3`, `cuda:0` trong chương trình của bạn là GPU vật lý 2 và `cuda:1` là GPU vật lý 3. Nếu trong code ghi sẵn `cuda:2`, giờ nó sẽ báo lỗi "invalid device ordinal", nghĩa là không có GPU nào mang số này: tiến trình chỉ thấy 0 và 1. Hãy viết `cuda` hoặc `cuda:0` trong code, và chọn GPU bằng biến này khi chạy chương trình.
2. **nvidia-smi bỏ qua biến này.** nvidia-smi luôn hiện chỉ số vật lý. Tiến trình của bạn chạy trên "cuda:0" sẽ hiện dưới GPU 2.
3. **Thứ tự mặc định có thể không khớp với nvidia-smi.** Mặc định CUDA đánh số GPU nhanh nhất trước, còn nvidia-smi đánh số theo thứ tự bus PCI. Trên server có nhiều loại card khác nhau, hai cách đánh số có thể lệch nhau. Đặt `export CUDA_DEVICE_ORDER=PCI_BUS_ID` (chẳng hạn trong `~/.bashrc`) để cả hai dùng chung một cách đánh số.
4. **Phải đặt biến trước khi CUDA khởi động.** Gán `os.environ["CUDA_VISIBLE_DEVICES"]` bên trong Python chỉ có tác dụng nếu làm trước lần gọi CUDA đầu tiên (trước khi bất cứ thứ gì đụng tới `torch.cuda`). Đặt nó trên dòng lệnh thì an toàn hơn.

Các dòng sau chọn GPU đang dùng ít bộ nhớ nhất:

```bash
gpu=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
      | sort -t, -k2 -n | head -n 1 | cut -d, -f1)
echo "using GPU $gpu"
CUDA_VISIBLE_DEVICES=$gpu python train.py
```

Với server ở trên, nvidia-smi in ra các dòng `0, 71234` và `1, 4`. `sort -t, -k2 -n` sắp xếp chúng theo giá trị số của trường thứ hai, tách bằng dấu phẩy (bộ nhớ đang dùng), nên `1, 4` lên đầu. `head -n 1` chỉ giữ lại dòng này, và `cut -d, -f1` lấy trường thứ nhất của nó, tức chỉ số 1. Trên cluster có bộ lập lịch thì bạn không bao giờ làm việc này: Slurm tự đặt `CUDA_VISIBLE_DEVICES` thành các GPU nó đã cấp cho job của bạn ([[Job Schedulers and Slurm]]).

<figure class="nb-fig">
<div class="nb-widget" data-widget="terminal" data-config='{"tasks":[{"prompt":"Hiển thị các GPU và các tiến trình đang chạy trên chúng.","hint":"nvidia-smi","check":[{"type":"command_matches","regex":"^\\s*nvidia-smi\\s*$"},{"type":"output_contains","text":"48213"}]},{"prompt":"GPU 1 đang bận. Hãy tìm xem ai là chủ tiến trình trên đó và nó đã chạy bao lâu.","hint":"ps -o user,pid,etime,cmd -p 48213","check":[{"type":"command_matches","regex":"^\\s*ps\\b"},{"type":"output_contains","text":"bob"}]},{"prompt":"In chỉ số, bộ nhớ đang dùng và utilization của mọi GPU dưới dạng CSV.","hint":"nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv","check":[{"type":"command_matches","regex":"--query-gpu=\\S*memory\\.used"},{"type":"command_matches","regex":"--query-gpu=\\S*utilization\\.gpu"},{"type":"command_matches","regex":"--format=csv"}]},{"prompt":"Chỉ cho các chương trình bạn chạy từ shell này nhìn thấy GPU đang trống.","hint":"export CUDA_VISIBLE_DEVICES=0","check":{"type":"env","name":"CUDA_VISIBLE_DEVICES","value":"0"}},{"prompt":"Kiểm tra bằng PyTorch xem giờ nó thấy bao nhiêu GPU, và là GPU nào.","hint":"python -c \"import torch; print(torch.cuda.device_count(), torch.cuda.get_device_name(0))\"","check":[{"type":"command_matches","regex":"^\\s*python3?\\s+-c"},{"type":"output_contains","text":"1 NVIDIA"}]},{"prompt":"Thử dừng tiến trình trên GPU 1.","hint":"kill 48213","check":[{"type":"command_matches","regex":"^\\s*kill\\b.*48213"},{"type":"output_contains","text":"Operation not permitted"}]}]}'></div>
<figcaption>Thử xem: một server dùng chung mô phỏng có hai GPU, một GPU đang bị người dùng khác chiếm. Theo dõi nó bằng nvidia-smi, gpustat hoặc watch -n 1 nvidia-smi (Ctrl-C để dừng), rồi chọn GPU trống cho việc của bạn.</figcaption>
</figure>

## Bộ nhớ không được trả lại {#memory-that-does-not-come-back}

### Bộ cấp phát có cache của PyTorch {#pytorchs-caching-allocator}

Ở mỗi bước, việc huấn luyện tạo ra rồi xóa đi rất nhiều tensor. Lần nào cũng xin driver cấp bộ nhớ thì chậm, còn trả bộ nhớ lại có thể buộc chương trình chờ đến khi GPU làm xong việc. Vì vậy PyTorch giữ lại bộ nhớ đã dùng trong một **cache**: khi một tensor bị xóa, khối bộ nhớ của nó vẫn được tiến trình của bạn giữ chỗ, và được dùng lại cho tensor tiếp theo có kích thước tương tự. Giả sử các tensor đang tồn tại (*live*) cần 35 GB, và 25 GB nữa nằm trong cache mà không ai dùng. Khi đó nvidia-smi hiện khoảng 35 + 25 = 60 GB cho tiến trình của bạn. Ngoài ra, mỗi tiến trình còn cần bộ nhớ cho **CUDA context**, tức dữ liệu mà driver giữ cho tiến trình đó cùng các kernel đã nạp. Phần này thường là vài trăm MB trên mỗi GPU mà tiến trình dùng.

PyTorch cho bạn biết bao nhiêu là của các tensor đang tồn tại, bao nhiêu là cache. Nó đếm theo byte, chia cho `2**30` thì được GiB:

```python
import torch
print(torch.cuda.memory_allocated() / 2**30, "GiB in live tensors")
print(torch.cuda.memory_reserved() / 2**30, "GiB reserved by the cache (what nvidia-smi sees, minus the context)")
print(torch.cuda.max_memory_allocated() / 2**30, "GiB peak of live tensors so far")
print(torch.cuda.memory_summary())   # một bảng dài: cấp phát, cache, phân mảnh
torch.cuda.empty_cache()             # trả các khối trong cache không dùng đến về cho driver
```

`empty_cache()` chỉ giải phóng các khối không có tensor nào dùng. Nó không giải phóng một tensor mà một biến nào đó của bạn vẫn đang trỏ tới. Nó cũng làm các lần cấp phát sau chậm hơn, vì PyTorch lại phải xin driver, nên đừng gọi nó trong vòng lặp huấn luyện. Nó có ích trong Jupyter notebook: `del model` xóa biến, `import gc; gc.collect()` khiến Python dọn những đối tượng không còn ai dùng, rồi `empty_cache()` trả bộ nhớ lại để tiến trình khác dùng được. Phần context thì vẫn còn. Một Jupyter kernel, tức tiến trình Python đứng sau một notebook, giữ context và cache của nó cho đến khi bạn khởi động lại hoặc tắt nó, kể cả khi bạn chỉ mới đóng tab trình duyệt.

Khi gặp lỗi `CUDA out of memory`, hãy đọc hết thông báo. Nó cho biết PyTorch đã cấp phát bao nhiêu bộ nhớ cho các tensor, và bao nhiêu là *đã giữ chỗ nhưng chưa cấp phát*, tức nằm trong cache mà không tensor nào dùng. Con số thứ hai này cho biết bạn cần làm gì.

**Nếu nó lớn hơn lượng bạn đang xin**, bộ nhớ đang bị phân mảnh: tổng phần trống thì đủ, nhưng không liền một khối. Ví dụ, hai khối trống 3 GiB nằm tách rời không chứa được một tensor 4 GiB, dù có tới 6 GiB đang trống. Đặt `PYTORCH_ALLOC_CONF=expandable_segments:True` trước khi chạy thường giúp được, vì khi đó PyTorch có thể nới rộng một khối đã giữ thay vì phải tìm khối mới (trước PyTorch 2.10, biến này tên là `PYTORCH_CUDA_ALLOC_CONF`; tên cũ vẫn dùng được).

**Nếu nó nhỏ hơn**, các tensor của bạn thật sự đã chiếm đầy card, và chương trình phải cần ít bộ nhớ hơn. Bạn có thể dùng batch nhỏ hơn rồi cộng dồn gradient của vài batch trước mỗi lần cập nhật (gradient accumulation), lưu các số bằng 16 bit ([[Mixed-Precision Training]]), tính lại activation thay vì lưu chúng ([[Activation Checkpointing]]), hoặc chia dữ liệu của mô hình ra nhiều GPU ([[ZeRO and FSDP]]).

### Tiến trình còn sót lại {#leftover-processes}

Bạn nhấn Ctrl-C với một job nhiều GPU, terminal đã trả lại dấu nhắc, nhưng nvidia-smi vẫn cho thấy bộ nhớ đang bị dùng. Thường là vẫn còn vài **tiến trình con đang chạy**. Một job nhiều GPU chạy bằng `torchrun` có mỗi GPU một tiến trình, và mỗi tiến trình được gọi là một *rank*. Có thể một rank không nhận được tín hiệu, hoặc nó bị kẹt trong một phép collective, nơi nó chờ dữ liệu từ các rank khác vốn đã dừng. Hãy tìm và dừng chúng:

```bash
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader   # những PID nào vẫn giữ bộ nhớ
ps -o pid,ppid,stat,etime,args -u "$USER" | grep -i python             # các tiến trình python của bạn, kèm PID cha và trạng thái
kill 123456                    # SIGTERM: yêu cầu lịch sự, cho tiến trình dọn dẹp
kill -9 123456                 # SIGKILL: chỉ dùng khi nó lờ SIGTERM; không dọn dẹp được
pkill -u "$USER" -f train.py   # mọi tiến trình của bạn có dòng lệnh chứa train.py
```

Hãy kiểm tra mẫu của `pkill` bằng `pgrep -u "$USER" -af train.py` trước: `-f` khớp ở bất kỳ đâu trong dòng lệnh, nên một mẫu ngắn có thể khớp nhiều hơn bạn muốn. Đừng bao giờ `kill` tiến trình của người khác, kể cả khi bạn có quyền; hãy nhắn cho họ hoặc cho quản trị viên. Bài [[Processes and Resources]] giải thích về tín hiệu (signal) và cột `stat`.

Một **zombie** (trạng thái `Z` trong `ps`) không phải là nguyên nhân. Nó đã kết thúc và đã trả bộ nhớ GPU; chỉ còn lại mục của nó trong bảng tiến trình, cho đến khi tiến trình cha đọc mã thoát. Nếu bộ nhớ vẫn bị chiếm mà bạn không tìm thấy tiến trình nào, nguyên nhân thường là một tiến trình trong container khác, hoặc một tiến trình ở trạng thái `D`, đang chờ bên trong kernel của Linux và không phản ứng với tín hiệu. Nếu mọi cách đều không được, chỉ còn `nvidia-smi --gpu-reset -i 2` (chỉ root, và chỉ khi không có gì đang dùng GPU đó) hoặc khởi động lại máy: đó là việc của quản trị viên.

## Dùng chung server một cách lịch sự {#sharing-a-server-politely}

Khi không có bộ lập lịch, không có gì ngăn hai người dùng cùng một GPU, nên ai cũng phải để ý:

- **Nhìn trước khi chạy**: xem nvidia-smi hoặc nvtop, rồi chọn GPU đang trống và ghi chúng vào `CUDA_VISIBLE_DEVICES`. Không đặt biến này, một chương trình nhiều GPU có thể chiếm mọi GPU trên server.
- **Chỉ lấy những gì mình dùng.** JAX và TensorFlow, hai thư viện học sâu khác, giữ chỗ bộ nhớ trước khi cần đến. Mặc định JAX lấy 75% bộ nhớ của mỗi GPU nhìn thấy được (đặt `XLA_PYTHON_CLIENT_PREALLOCATE=false` để tắt), còn TensorFlow lấy gần hết, nên chỉ một phép thử nhỏ cũng có thể chiếm cả một card. Trong PyTorch, `torch.cuda.set_per_process_memory_fraction(0.5)` giới hạn tiến trình của bạn ở một nửa bộ nhớ GPU, phòng khi hai người buộc phải dùng chung một card.
- **Xong việc thì trả lại.** Tắt các Jupyter kernel đang rảnh; đừng để một phiên tương tác giữ GPU qua đêm.
- **Để ý cả CPU và ổ đĩa.** Bốn job, mỗi job 32 worker nạp dữ liệu, tạo ra 4 × 32 = 128 tiến trình, nhiều hơn số nhân CPU của nhiều server, và chương trình của mọi người đều chậm đi. Hãy chạy các bước tiền xử lý nặng CPU bằng `nice`, lệnh nhường cho các tiến trình khác chạy trước. Đừng để tập dữ liệu trong `/tmp` hay trên ổ home dùng chung, trừ khi đó là chỗ mọi người đã thống nhất.
- **Theo quy định của nơi bạn làm việc**: một bảng đăng ký, một kênh chat, hoặc một bộ lập lịch. Nếu cluster dùng Slurm, hãy chạy mọi job qua Slurm, đừng bao giờ chạy thẳng trên một node.

## Tìm nguyên nhân utilization thấp {#finding-the-cause-of-low-utilization}

Nếu GPU-Util thấp, hoặc nhảy qua lại giữa 0% và 100%, thì GPU đang phải chờ, thường là vì một trong ba lý do:

- các file của batch tiếp theo được đọc quá chậm;
- CPU mất quá nhiều thời gian để giải mã và chuẩn bị batch;
- việc chép batch sang GPU mất quá nhiều thời gian.

Hai lý do đầu khiến vòng lặp huấn luyện phải chờ batch tiếp theo. Vì vậy, hãy bắt đầu bằng cách đo riêng thời gian cho **dữ liệu** và cho **tính toán** ở mỗi bước. Trong đoạn code dưới đây, `time.perf_counter()` đọc một đồng hồ chính xác. `t1 - t0` là thời gian vòng lặp chờ batch, còn `t2 - t1` là thời gian chép batch sang GPU và tính toán, nên việc chép được tính vào phần tính toán.

```python
import time, torch

t0 = time.perf_counter()
for step, (x, y) in enumerate(loader):
    t1 = time.perf_counter()                       # batch đã tới
    x = x.cuda(non_blocking=True); y = y.cuda(non_blocking=True)
    loss = train_step(model, x, y)                 # forward, backward, bước optimizer
    torch.cuda.synchronize()                       # chờ GPU, nếu không thì thời gian đo dưới đây vô nghĩa
    t2 = time.perf_counter()
    if step % 20 == 0:
        print(f"step {step}: waiting for data {t1 - t0:.3f}s, compute {t2 - t1:.3f}s")
    t0 = t2
```

`synchronize` quan trọng vì các lời gọi CUDA là *bất đồng bộ*: Python đưa các kernel vào hàng đợi rồi đi tiếp ngay, nên thiếu nó thì bạn chỉ đo được thời gian xếp hàng. (Chỉ dùng cách này để chẩn đoán; bản thân việc đồng bộ cũng tốn một chút thời gian.) Giả sử nó in ra "waiting for data 0.200s, compute 0.200s". Khi đó mỗi bước mất 0.4 s, và một nửa thời gian đó GPU không có việc gì làm. Nút thắt là việc nạp dữ liệu. Còn nếu thời gian chờ gần bằng 0 thì dữ liệu tới kịp, và thời gian bị mất ở việc chép hoặc ở các kernel. Hai phép kiểm tra nữa giúp khoanh vùng:

- **Cho mô hình dùng một batch cố định** (nạp một batch rồi huấn luyện lặp đi lặp lại trên nó). Nếu các bước nhanh lên rõ rệt và GPU-Util tăng, thì mô hình không có vấn đề gì, chỗ chậm là việc nạp dữ liệu.
- **Theo dõi `htop` trong lúc huấn luyện.** Nếu mỗi tiến trình worker của data loader đều ở mức 100% CPU, việc nạp dữ liệu đang bị **giới hạn bởi CPU** (CPU bound): CPU không giải mã JPEG, đổi kích thước hay augmentation (biến đổi ảnh một cách ngẫu nhiên) kịp. Nếu CPU phần lớn đang rảnh mà mỗi bước vẫn phải chờ, nó đang bị **giới hạn bởi I/O** (I/O bound; I/O là input và output, tức đọc và ghi): đọc file chậm. Điều này được xác nhận khi có các tiến trình ở trạng thái `D`, tức đang chờ ổ đĩa, và giá trị `wa` cao trong `top`, tức tỉ lệ thời gian CPU chờ đọc ghi. `iostat -x 1` (gói `sysstat`) cho thấy mỗi ổ đĩa đang bận đến mức nào.

Trước hết hãy thử các thiết lập của data loader trong PyTorch. Với các giá trị dưới đây, 8 tiến trình chuẩn bị batch cùng lúc và mỗi tiến trình giữ sẵn 4 batch, nên có tới 8 × 4 = 32 batch chờ trong bộ nhớ:

```python
loader = torch.utils.data.DataLoader(
    dataset, batch_size=256, shuffle=True,
    num_workers=8,            # số tiến trình worker song song; bắt đầu gần số nhân CPU mỗi GPU, rồi tinh chỉnh
    pin_memory=True,          # giữ batch trong vùng RAM mà hệ thống không bao giờ di chuyển: chép sang GPU nhanh hơn
    persistent_workers=True,  # giữ worker sống giữa các epoch thay vì khởi động lại
    prefetch_factor=4,        # số batch mỗi worker chuẩn bị trước (cần num_workers > 0)
)
```

Những cách khác thì tùy nguyên nhân:

- **Giới hạn bởi CPU**: tăng `num_workers` (tới số nhân bạn được phép dùng; `nproc` in ra con số này), dùng augmentation rẻ hơn, giải mã ở độ phân giải thấp hơn, chuyển augmentation lên GPU, hoặc tiền xử lý một lần rồi lưu kết quả (ví dụ ảnh đã đổi kích thước, đặc trưng (feature) đã trích sẵn, hoặc các tile cắt sẵn từ một ảnh rất lớn thay vì lần nào cũng đọc cả ảnh).
- **Giới hạn bởi I/O**: nhiều file nhỏ trên hệ thống file mạng thì chậm, vì file nào cũng phải mở qua mạng. Hãy gói chúng thành một vài file lớn (WebDataset, HDF5 và LMDB là các định dạng thường dùng cho việc này), hoặc chép tập dữ liệu vào một SSD nằm trong máy khi job bắt đầu.
- **Chi phí sao chép**: `pin_memory=True` cùng với `.cuda(non_blocking=True)` cho phép việc chép từ bộ nhớ của CPU sang GPU diễn ra trong lúc GPU vẫn đang tính (bài [[NVLink, PCIe and Interconnects]] giải thích vì sao pinned memory nhanh hơn).
- **Kernel nhỏ** (GPU-Util cao nhưng huấn luyện vẫn chậm): dùng batch lớn hơn để mỗi kernel có nhiều việc hơn, hoặc giảm chi phí khởi chạy kernel. `torch.compile` gộp nhiều kernel nhỏ thành một, còn CUDA graphs khởi chạy cả một danh sách kernel cùng lúc ([[Kernels and Compilers]]).

## Làm quen với PyTorch profiler {#a-first-look-at-the-pytorch-profiler}

Khi cách đo thời gian đơn giản chưa đủ, **PyTorch profiler** ghi lại mọi phép toán của PyTorch (gọi là *operator*, toán tử) trên CPU và mọi kernel trên GPU trong vài bước. Đoạn code dưới đây bỏ qua bước 0 (`wait`), bật profiler ở bước 1 nhưng bỏ kết quả đi (`warmup`, vì bước đo đầu tiên bị sai lệch do profiler mới khởi động), rồi ghi lại các bước 2, 3 và 4 (`active`):

```python
from torch.profiler import profile, schedule, ProfilerActivity

with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    schedule=schedule(wait=1, warmup=1, active=3, repeat=1),   # bỏ qua 1 bước, khởi động 1 bước, ghi 3 bước rồi dừng
    on_trace_ready=lambda p: p.export_chrome_trace("trace.json"),
) as prof:
    for step, (x, y) in enumerate(loader):
        train_step(model, x.cuda(), y.cuda())
        prof.step()                                        # báo cho profiler biết một bước đã xong
        if step >= 5:
            break

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))
```

Hãy giữ `repeat=1`. Nếu thiếu nó, một chu kỳ thứ hai bắt đầu ngay sau đó, bước khởi động của chu kỳ này xóa các sự kiện đã ghi, và bảng in ra ở cuối sẽ rỗng.

Bảng này liệt kê các toán tử tốn nhiều thời gian GPU nhất. `aten` là tên thư viện toán tử của PyTorch. Trong một Transformer chạy tốt, các hàng đầu là attention và các phép nhân ma trận `aten::mm`, `aten::addmm` (kèm một phép cộng) và `aten::bmm` (cho cả một batch ma trận), vì phần lớn FLOPs của nó nằm ở đó. File `trace.json` là một dòng thời gian (timeline): chép nó về laptop (`scp` hoặc `rsync`, [[SSH and Remote Servers]]) rồi mở ở ui.perfetto.dev hoặc `chrome://tracing`. Hãy tìm ba thứ:

- **Khoảng trống trên hàng GPU**: GPU đang rảnh. Nếu trong khoảng trống đó hàng CPU hiện `enumerate(DataLoader)...__next__`, thủ phạm là data loader.
- **Một dãy dài các kernel rất nhỏ**: việc khởi chạy kernel chiếm một phần lớn thời gian. Đây gọi là bị giới hạn bởi chi phí phụ (overhead-bound); `torch.compile` giúp được, như đã nói ở trên.
- **Những lời gọi `cudaStreamSynchronize` hay memcpy bất ngờ**: lời gọi thứ nhất nghĩa là "chờ đến khi GPU làm xong", lời gọi thứ hai chép bộ nhớ. Có thứ gì đó buộc CPU chờ GPU, thường là một `.item()`, `.cpu()` hay `print(loss)` bên trong vòng lặp, vì chúng đều cần một giá trị mà GPU còn đang tính. Hãy ghi log loss sau mỗi *n* bước thay vì mỗi bước.

Hình 2 là trace thật của một bước huấn luyện trên nhiều GPU, có kèm chú thích. Khi dùng nhiều GPU, mỗi GPU tính gradient của riêng nó, rồi một phép *all-reduce* cộng chúng lại trên tất cả các GPU ([[Collective Communication]]). *Stream* là một hàng đợi kernel mà GPU làm lần lượt; các stream khác nhau có thể chạy cùng lúc.

<figure class="nb-fig">
<img src="/assets/img/notebook/monitoring-gpus-profiler-trace.png" alt="Một trace của PyTorch profiler mở trong trình xem dòng thời gian. Phía trên: hai luồng CPU, một luồng chạy lượt forward và một luồng chạy lượt backward, đang khởi chạy các kernel. Phía dưới: các hàng của GPU 0 gồm SM efficiency, utilization, một stream tính toán và hai stream truyền thông. Các mũi tên cho thấy CPU khởi chạy kernel đi trước GPU. Stream truyền thông thứ nhất bận cùng lúc với stream tính toán; sau lượt backward, stream tính toán ngồi không trong khi một kernel NCCL all-reduce dài chạy trên stream thứ hai. Trong khoảng trống đó, hàng utilization vẫn cao còn hàng SM efficiency tụt xuống gần bằng không." width="680" loading="lazy">
<figcaption>Hình 2. Một bước huấn luyện của một lần chạy trên nhiều GPU, trong trình xem trace. Các luồng CPU (phía trên) chạy trước: chúng đưa kernel vào hàng đợi mà không chờ kernel chạy xong. Các hàng GPU (phía dưới) cho thấy lúc công việc thực sự được thực thi. Phần truyền thông trên stream 32 chạy chồng lên phần tính toán trên stream 7. Phép all-reduce trên stream 40 thì không: nó chỉ bắt đầu khi lượt backward đã xong, và khi đó stream tính toán ngồi không gần một giây. Khoảng trống này trên hàng GPU là do truyền thông, không phải do data loader. Hàng utilization vẫn cao trong khoảng trống đó, vì all-reduce cũng là một kernel; chỉ có hàng SM efficiency (ước tính tỉ lệ SM đang được dùng) tụt xuống gần bằng không.
<span class="nb-credit">Nguồn: Tazi et al. (2025), <a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook">The Ultra-Scale Playbook: Training LLMs on GPU Clusters</a>, "Profiling GPU compute and communication". Apache-2.0.</span></figcaption>
</figure>

Để phân tích sâu hơn, **Nsight Systems** của NVIDIA (`nsys profile python train.py`) ghi lại một dòng thời gian tương tự cho toàn bộ tiến trình, kể cả phần truyền thông giữa các GPU, vốn đi qua thư viện NCCL của NVIDIA.

## Tóm tắt nhanh {#cheat-sheet}

Đây là những lệnh trong bài mà bạn sẽ dùng thường xuyên nhất.

| Lệnh | Tác dụng |
|---|---|
| `nvidia-smi` | ảnh chụp mọi GPU và mọi tiến trình đang giữ bộ nhớ GPU |
| `watch -n 1 nvidia-smi` | làm mới ảnh chụp đó mỗi giây |
| `nvidia-smi dmon` | mỗi GPU một dòng mỗi giây: công suất, nhiệt độ, hoạt động của SM và bộ nhớ |
| `nvidia-smi -L` | liệt kê các GPU (và instance MIG) kèm UUID |
| `nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv -l 5` | ghi các trường đã chọn ra CSV mỗi 5 s |
| `nvidia-smi --query-compute-apps=pid,used_memory --format=csv` | PID và bộ nhớ của các tiến trình GPU |
| `nvidia-smi --help-query-gpu` | mọi trường truy vấn được và ý nghĩa của chúng |
| `nvidia-smi -q -d PERFORMANCE` | vì sao xung nhịp bị hạ (công suất, nhiệt) |
| `nvidia-smi topo -m` | các GPU được nối với nhau thế nào (NVLink, PCIe) |
| `ps -o user=,etime=,args= -p PID` | ai sở hữu một tiến trình, nó đã chạy bao lâu, lệnh của nó |
| `fuser -v /dev/nvidia*` | các tiến trình của bạn đang mở GPU |
| `nvtop` | biểu đồ trực tiếp cho từng GPU kèm người dùng (cài thêm nếu muốn) |
| `CUDA_VISIBLE_DEVICES=2 python train.py` | chỉ chạy trên GPU vật lý 2 (được thấy là cuda:0) |
| `export CUDA_DEVICE_ORDER=PCI_BUS_ID` | cho cách đánh số của CUDA khớp với nvidia-smi |
| `torch.cuda.memory_summary()` | góc nhìn riêng của PyTorch: tensor đang tồn tại so với cache |
| `torch.cuda.max_memory_allocated()` | bộ nhớ đỉnh của các tensor đang tồn tại (để chọn batch size) |
| `PYTORCH_ALLOC_CONF=expandable_segments:True` | bớt lỗi hết bộ nhớ do bộ nhớ bị phân mảnh |
| `pgrep -u "$USER" -af train.py` | liệt kê các tiến trình khớp mẫu của bạn trước khi kill |

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">nvidia-smi cho thấy GPU 1 đang bận, nhưng bảng tiến trình không có cột người dùng. Bạn gõ gì để biết tiến trình đó của ai và đã chạy bao lâu?</summary>

Lấy PID bằng `nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader`, rồi chạy `ps -o user=,etime=,args= -p PID`. `etime` là thời gian đã chạy, `args` là toàn bộ dòng lệnh. Nếu máy có `nvtop` thì nó hiện thẳng tên người dùng.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn chạy với `CUDA_VISIBLE_DEVICES=2,3` và code gọi `.to("cuda:2")`. Chương trình báo lỗi "invalid device ordinal". Vì sao?</summary>

Các GPU được nhìn thấy sẽ được đánh số lại từ 0, nên tiến trình của bạn chỉ thấy `cuda:0` (GPU vật lý 2) và `cuda:1` (GPU vật lý 3). Không có `cuda:2`. Hãy viết `cuda` hoặc `cuda:0` trong code và chọn GPU bằng biến này (xem [Chọn GPU bằng CUDA_VISIBLE_DEVICES](#choosing-gpus-with-cuda_visible_devices)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình 7B tham số huấn luyện với tốc độ 1,500 token/s trên một A100 (đỉnh 312 TFLOP/s với bf16 dày đặc). MFU của nó là bao nhiêu?</summary>

Khoảng 6 FLOP cho mỗi tham số trên mỗi token: $$6 \times 7 \times 10^{9} \times 1{,}500 = 6.3 \times 10^{13}$$ FLOP/s = 63 TFLOP/s, và $$63 / 312 \approx 20\%$$. Trong lúc đó nvidia-smi vẫn có thể báo GPU-Util gần 100%.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong lúc huấn luyện, GPU-Util cứ nhảy qua lại giữa 0% và 100%. Bạn đo gì trước tiên?</summary>

Đo riêng thời gian chờ dữ liệu và thời gian tính toán của mỗi bước, có `torch.cuda.synchronize()` trước khi đọc đồng hồ. Nếu thời gian chờ dài xấp xỉ thời gian tính, GPU ngồi không trong một nửa mỗi bước, và nút thắt là việc nạp dữ liệu. Khi đó `htop` cho biết việc nạp bị giới hạn bởi CPU (các worker chạy 100%) hay bởi I/O (CPU rảnh, tiến trình ở trạng thái `D`). Xem [Utilization thấp](#finding-the-cause-of-low-utilization).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Các tensor đang dùng chỉ cần 35 GB, vậy mà nvidia-smi cho thấy tiến trình của bạn giữ 60 GB. Vì sao?</summary>

Bộ cấp phát có cache của PyTorch giữ lại khối bộ nhớ của các tensor đã xóa để dùng lại, vì xin bộ nhớ từ driver rất chậm. Ở đây phần đó lên tới 60 − 35 = 25 GB, trừ đi vài trăm MB cho CUDA context của tiến trình. nvidia-smi thấy phần bộ nhớ đã giữ chỗ; `torch.cuda.memory_allocated()` và `memory_reserved()` cho biết hai phần này tách ra thế nào.

</details>

## Tìm hiểu thêm {#learn-more}

- [nvidia-smi documentation (NVIDIA)](https://docs.nvidia.com/deploy/nvidia-smi/index.html): mô tả chính thức của mọi trường, gồm cả định nghĩa chính xác của GPU-Util và các tùy chọn truy vấn.
- [PyTorch CUDA semantics](https://pytorch.org/docs/stable/notes/cuda.html): các phần về thực thi bất đồng bộ, quản lý bộ nhớ và bộ cấp phát có cache, và `PYTORCH_ALLOC_CONF`.
- [PyTorch profiler recipe](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html): hướng dẫn ngắn về `torch.profiler`, bảng key averages và cách xuất trace.
- [PyTorch data loading (torch.utils.data)](https://pytorch.org/docs/stable/data.html): `num_workers`, `pin_memory`, `persistent_workers` và `prefetch_factor` làm gì.
- [nvtop on GitHub](https://github.com/Syllo/nvtop): cách cài đặt và ý nghĩa các biểu đồ của nó.
- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): vì sao một GPU có thể bận mà vẫn chậm, vì nó chờ bộ nhớ hoặc vì việc khởi chạy kernel chiếm phần lớn thời gian. GPU-Util không cho thấy điều này.
