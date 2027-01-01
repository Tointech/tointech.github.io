---
title: Monitoring GPUs
subtitle: "Theo dõi GPU"
updated: 2027-01-01
order: 3
tags: [gpu-server, monitoring]
aliases: [nvidia-smi, nvtop, CUDA_VISIBLE_DEVICES, GPU Utilization]
---
> **Vì sao quan trọng?** Một giờ GPU là khoản đắt nhất trong ngân sách nghiên cứu, và một GPU có thể bận rộn mà chẳng làm được việc gì có ích. Đọc đúng nvidia-smi cho bạn biết một card có đang trống không, ai đang giữ nó, job của bạn có dùng nó hiệu quả không, và vì sao bộ nhớ không được trả lại sau khi chương trình bị crash. Chỉ vài phút theo dõi thường đủ để tìm ra mức tăng tốc 2–3 lần đang ẩn trong data loader.

**Cần biết trước:** [[How a GPU Works]] · [[Processes and Resources]] · [[tmux and Long-Running Jobs]] · [[Comparing GPUs]]<br>**Đọc tiếp:** [[CUDA, Drivers and Python Environments]] · [[Job Schedulers and Slurm]] · [[Kernels and Compilers]] · [[Debugging Training]]
{: .nb-path}

## Các con số đến từ đâu {#where-the-numbers-come-from}

Mọi con số trong bài này đều đến từ **driver NVIDIA**. Driver giữ các bộ đếm cho từng GPU: đã cấp phát bao nhiêu bộ nhớ, kernel chạy thường xuyên đến mức nào, card đang tiêu thụ bao nhiêu điện. Một thư viện tên là **NVML** (NVIDIA Management Library) đọc các bộ đếm đó, còn `nvidia-smi` ("system management interface") là một chương trình dòng lệnh nhỏ chạy trên NVML. nvtop, gpustat, DCGM và các bảng GPU của Weights & Biases đều đọc cùng những bộ đếm NVML này. Vì vậy khi đã hiểu các trường của nvidia-smi, bạn sẽ hiểu được tất cả các công cụ kia.

Từ đó rút ra hai hệ quả. Thứ nhất, nvidia-smi biết về **thiết bị và tiến trình** (process), chứ không biết gì về mô hình của bạn: nó không thể cho bạn biết lớp (layer) nào chạy chậm. Muốn biết điều đó, bạn cần một profiler (phần cuối bài). Thứ hai, nvidia-smi nói chuyện trực tiếp với driver, nên nó bỏ qua biến `CUDA_VISIBLE_DEVICES` mà chương trình Python của bạn tuân theo. Sự lệch nhau này gây ra rất nhiều nhầm lẫn, và có hẳn một phần riêng ở dưới.

## Đọc nvidia-smi, từng trường một {#reading-nvidia-smi-field-by-field}

Mở một terminal trên server và chạy lệnh này, không cần tham số:

```bash
nvidia-smi
```

Output dưới đây là ví dụ từ một server có hai card A100 80GB SXM, một card đang bận và một card rảnh (con số của bạn sẽ khác):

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

- **Driver Version** là phiên bản driver kernel NVIDIA được cài trên máy. Chỉ quản trị viên mới thay đổi được nó.
- **CUDA Version** *không phải* là bản CUDA bạn đang dùng. Đó là phiên bản CUDA mới nhất mà driver này hỗ trợ đầy đủ. PyTorch của bạn có thể đi kèm một bản CUDA cũ hơn, và như thế không sao cả; bài [[CUDA, Drivers and Python Environments]] giải thích quy tắc này.
- Từ nhánh driver 610 (năm 2026), hai mục này được ghi là **KMD Version** (kernel-mode driver) và **CUDA UMD Version** (user-mode driver). Ý nghĩa vẫn như cũ.

### Khối thông tin của từng GPU {#the-per-gpu-block}

Mỗi GPU có ba dòng. Đi từ trái sang phải, từ trên xuống dưới:

- **GPU** là chỉ số (0, 1, ...) theo thứ tự bus PCI. **Name** là tên model. **Bus-Id** là địa chỉ PCI của card. Nó gắn với khe cắm, nên rất có ích khi các chỉ số bị đánh số lại. Bản thân card có một định danh cố định, là UUID mà `nvidia-smi -L` in ra.
- **Persistence-M** (persistence mode, chế độ duy trì). Bình thường, khi không có chương trình nào dùng GPU, driver sẽ giải phóng trạng thái của nó, và chương trình kế tiếp phải chờ một giây hoặc hơn để driver thiết lập lại. Khi persistence mode **On**, driver giữ GPU luôn ở trạng thái đã khởi tạo. Server thường bật chế độ này lúc khởi động máy (qua daemon `nvidia-persistenced`); bạn không cần đụng tới.
- **Disp.A** (display active) cho biết trên GPU có khởi tạo màn hình hiển thị hay không. Trên server thì là Off.
- **Volatile Uncorr. ECC** đếm số lỗi bộ nhớ *không sửa được* kể từ khi driver được nạp. Bộ nhớ ECC (error-correcting code, mã sửa lỗi) phát hiện và sửa được lỗi lật một bit; lỗi không sửa được nghĩa là dữ liệu đã bị hỏng. Card trung tâm dữ liệu (A100, H100) bật ECC; card workstation thường hiện Off hoặc N/A. Ở đây mà khác 0 là phần cứng có vấn đề: hãy báo quản trị viên và đừng tin các kết quả tính trên card đó.
- **Fan** là N/A trên các card trung tâm dữ liệu làm mát thụ động (quạt của server làm mát cho chúng). **Temp** là nhiệt độ của chip GPU. Khi card quá nóng, nó tự hạ xung nhịp để bảo vệ mình, và job của bạn chạy chậm đi mà không có thông báo lỗi nào. `nvidia-smi -q -d TEMPERATURE` in ra các ngưỡng nhiệt mà card của bạn bắt đầu giảm tốc và tự tắt.
- **Perf** là trạng thái hiệu năng, từ P0 (hiệu năng tối đa) đến P8 hoặc P12 (rảnh, xung nhịp thấp). Card trung tâm dữ liệu khi làm việc sẽ ở P0, còn card GeForce thường chạy chương trình CUDA ở P2. Cả hai đều bình thường, và GPU rảnh ở P8 cũng vậy.
- **Pwr:Usage/Cap** là công suất điện đang tiêu thụ và giới hạn công suất. Đây là tín hiệu "có thật sự đang làm việc không" đáng tin hơn GPU-Util: các phép nhân ma trận dày đặc trên Tensor Core khiến card tiêu thụ gần sát giới hạn (A100 SXM là card 400 W), trong khi một GPU "dùng 100%" với các kernel nhỏ hoặc bị giới hạn bởi bộ nhớ thì tiêu thụ ít hơn nhiều.
- **Memory-Usage** là lượng bộ nhớ thiết bị đang dùng trên tổng số, tính bằng MiB (1 MiB = 2²⁰ byte, nên 81920 MiB = 80 GiB). Con số này tính mọi thứ mà mọi tiến trình đã giữ chỗ, kể cả cache của PyTorch (xem bên dưới), nên nó chỉ là cận trên của lượng bộ nhớ mà các tensor của bạn thực sự cần.
- **GPU-Util** được giải thích trong một phần riêng, vì đây là con số bị đọc sai nhiều nhất trên màn hình.
- **Compute M.** (compute mode, chế độ tính toán). *Default* cho phép nhiều tiến trình dùng chung GPU. *Exclusive_Process* chỉ cho phép một tiến trình mỗi lúc; một số cluster đặt chế độ này để các job không giẫm chân nhau.
- **MIG M.** là chế độ Multi-Instance GPU. A100 và H100 có thể được chia bằng phần cứng thành tối đa bảy GPU nhỏ hơn, tách biệt nhau, mỗi GPU có bộ nhớ và SM riêng. Nếu MIG là *Enabled*, `nvidia-smi -L` sẽ liệt kê các instance, mỗi cái có một ID bắt đầu bằng `MIG-`, và bạn chọn một instance bằng `CUDA_VISIBLE_DEVICES=MIG-...`. Card workstation đời cũ (A5000, A6000) không hỗ trợ MIG; một số card mới hơn, như RTX PRO 6000 Blackwell, thì có.

### Bảng tiến trình {#the-process-table}

Bảng ở dưới cùng liệt kê mọi tiến trình đang giữ bộ nhớ trên một GPU: chỉ số GPU, **PID** (mã tiến trình, xem [[Processes and Resources]]), loại (**C** = compute, tức CUDA; **G** = đồ họa), tên chương trình và lượng bộ nhớ nó đang giữ. GI và CI là ID của các instance MIG (N/A nếu không dùng MIG). Bảng này *không* cho biết người dùng là ai. Bên trong một container, bảng này thường trống hoặc hiện PID của máy chủ host, vì container có không gian tên tiến trình (process namespace) riêng.

## GPU-Util không phải là "phần trăm FLOPs" {#gpu-util-is-not-percent-of-flops}

NVIDIA định nghĩa GPU-Util là phần trăm thời gian, trong chu kỳ lấy mẫu gần nhất (từ 1/6 s đến 1 s tùy card), mà **có ít nhất một kernel đang chạy** trên GPU. Chỉ có vậy thôi. Nó không quan tâm kernel đó dùng bao nhiêu SM của GPU (streaming multiprocessor, các nhân của GPU; xem [[How a GPU Works]]), cũng không quan tâm kernel đang tính toán hay đang chờ bộ nhớ.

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
<figcaption>Hình 1. GPU-Util chỉ hỏi "có kernel nào đang chạy không?" trong mỗi lần lấy mẫu. Một GPU bị đói dữ liệu có những khoảng trống và con số thấp, rất dễ nhận ra. Một GPU chạy hết kernel nhỏ này đến kernel nhỏ khác thì báo 100% dù phần lớn SM của nó đang ngồi không (chiều cao phần màu xanh = tỉ lệ SM đang được dùng).</figcaption>
</figure>

Vì vậy chỉ nên đọc GPU-Util theo một chiều:

- **GPU-Util thấp là một báo động đáng tin.** Nếu nó đứng ở 30%, GPU rảnh 70% thời gian, gần như luôn là do đang chờ dữ liệu hoặc chờ CPU. Đây là vấn đề hay gặp nhất và cũng dễ sửa nhất (xem phần "Utilization thấp" ở dưới).
- **GPU-Util cao không chứng minh là hiệu quả.** Một vòng lặp suy luận (inference) với batch size 1, một mô hình có nhiều lớp rất nhỏ, hay một kernel bị giới hạn bởi bộ nhớ đều có thể hiện 100%. Với người chỉ nhìn con số phần trăm, hàng đầu và hàng cuối của Hình 1 trông giống hệt nhau.

Thước đo trung thực cho việc huấn luyện dùng phần cứng tốt đến đâu là **MFU** (model FLOPs utilization): số FLOPs mỗi giây mà mô hình của bạn cần, chia cho đỉnh của GPU. Với Transformer, huấn luyện tốn khoảng 6 FLOPs cho mỗi tham số trên mỗi token ([[FLOPs and Memory of a Transformer]]). Giả sử mô hình 1.3 tỉ tham số của bạn huấn luyện với tốc độ 12,000 token/s trên một A100 (đỉnh khoảng 312 TFLOP/s ở bf16 dày đặc):

$$
6 \times 1.3 \times 10^{9} \times 12{,}000 = 9.36 \times 10^{13} \text{ FLOP/s} = 93.6 \text{ TFLOP/s}
$$

$$
\text{MFU} = 93.6 / 312 = 30\%
$$

Với lần chạy này, nvidia-smi sẽ hiện gần 100%. Một lần huấn luyện mô hình lớn được tối ưu tốt thường đạt khoảng 30–50% MFU; bài [[Comparing GPUs]] có số liệu đỉnh của các card khác. Nằm giữa GPU-Util và MFU là hai tín hiệu dễ xem: **công suất điện** gần giới hạn, và **xung nhịp SM** ở mức boost bình thường (không bị hạ vì nhiệt hay vì giới hạn công suất).

Nếu cluster của bạn chạy NVIDIA **DCGM** (Data Center GPU Manager), nó cung cấp các bộ đếm chi tiết hơn, chẳng hạn tỉ lệ SM đang hoạt động và tỉ lệ chu kỳ mà Tensor Core bận. Hãy hỏi quản trị viên xem có dashboard không; nó trả lời thẳng câu hỏi "job của mình có dùng Tensor Core không?".

## Theo dõi theo thời gian {#watching-over-time}

Một ảnh chụp đơn lẻ không nói được nhiều. Có ba cách để theo dõi liên tục:

```bash
watch -n 1 nvidia-smi          # chạy lại nvidia-smi mỗi giây, toàn màn hình; Ctrl-C để thoát
nvidia-smi -l 1                # vòng lặp riêng của nvidia-smi: in một bảng mới mỗi giây
nvidia-smi dmon                # mỗi GPU một dòng gọn mỗi giây: công suất, nhiệt độ, SM %, bộ nhớ %, xung nhịp
```

`watch` là công cụ đa dụng: nó chạy lại bất kỳ lệnh nào sau mỗi *n* giây và vẽ lại màn hình, nên `watch -n 2 'df -h /data'` cũng dùng được. `dmon` ("device monitor") là tốt nhất trong ba cách để nhận ra quy luật, vì mỗi giây là một dòng mới và bạn thấy lịch sử trôi qua trước mắt. `nvidia-smi pmon` làm việc tương tự cho từng tiến trình.

Các công cụ dễ chịu hơn (không bắt buộc): **nvtop** vẽ biểu đồ trực tiếp kiểu htop về utilization và bộ nhớ của từng GPU, và liệt kê các tiến trình *kèm người dùng*; trên Ubuntu đời mới nó có trong kho phần mềm chuẩn (`sudo apt install nvtop`, hoặc nhờ quản trị viên). **gpustat** (`pip install gpustat`, rồi `gpustat -i 1`) in mỗi GPU một dòng có màu, kèm người dùng và bộ nhớ của từng tiến trình. Cả hai đều đọc NVML, nên hiện cùng những con số đó.

### Ghi số liệu GPU ra file CSV {#logging-gpu-metrics-to-a-csv}

Với một lần chạy dài, bạn sẽ muốn có một log để sau này vẽ cạnh đường cong loss. `--query-gpu` chọn các trường, còn `--format=csv` làm cho output dễ đọc bằng máy:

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

`utilization.memory` là tỉ lệ thời gian bộ nhớ thiết bị đang được đọc hoặc ghi, chứ không phải bộ nhớ đầy đến đâu (cái đó là `memory.used`). Thêm `noheader,nounits` vào format (`--format=csv,noheader,nounits`) khi một script sẽ đọc các con số. `nvidia-smi --help-query-gpu` liệt kê mọi trường kèm một dòng giải thích; đáng đọc qua một lần.

Khi một lần chạy chậm một cách khó hiểu, hãy kiểm tra xem GPU có hạ xung nhịp không và vì sao:

```bash
nvidia-smi -q -d PERFORMANCE   # "clocks event reasons" (driver cũ: "throttle reasons"): giới hạn công suất, nhiệt, rảnh...
nvidia-smi -q -d CLOCK         # xung nhịp hiện tại so với tối đa
```

Nếu một card trong server đang ở trạng thái giảm tốc vì nhiệt hay công suất (*Active*) trong khi các card bên cạnh vẫn ổn, thường là do hệ thống làm mát có vấn đề; hãy báo lại.

## Ai đang dùng GPU này? {#who-is-using-this-gpu}

Trước khi chạy bất cứ thứ gì trên server dùng chung, hãy nhìn trước. nvidia-smi cho bạn PID chứ không cho người dùng, nên hãy ghép hai thông tin này bằng `ps`:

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

Mọi chương trình CUDA đều mở các file thiết bị `/dev/nvidia0`, `/dev/nvidia1`, ... và `/dev/nvidiactl`. `fuser -v` liệt kê ai đang giữ chúng, nhờ vậy bắt được cả những tiến trình mà nvidia-smi không hiện (ví dụ từ một container). Nếu không có quyền root, cách này chỉ cho bạn thấy tiến trình của chính mình, vì các file đang mở của người dùng khác là riêng tư.

## Chọn GPU bằng CUDA_VISIBLE_DEVICES {#choosing-gpus-with-cuda_visible_devices}

Mặc định, một chương trình CUDA thấy mọi GPU trên máy, và PyTorch đặt tensor của bạn lên GPU 0 nếu không được bảo khác. Trên server dùng chung, GPU 0 thường là của người khác. Biến môi trường `CUDA_VISIBLE_DEVICES` giới hạn những GPU mà CUDA runtime cho tiến trình của bạn nhìn thấy:

```bash
CUDA_VISIBLE_DEVICES=2 python train.py          # chỉ nhìn thấy GPU vật lý số 2
CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc_per_node=2 train.py
export CUDA_VISIBLE_DEVICES=1                   # áp dụng cho mọi lệnh sau đó trong shell này
CUDA_VISIBLE_DEVICES= python eval.py            # để trống: không có GPU nào (buộc chạy trên CPU)
```

(Biến môi trường là một thiết lập dạng tên=giá trị mà một tiến trình truyền lại cho các chương trình nó khởi động; bài [[Users, Permissions and Scripts]] có nói về chúng.) Bốn điều sau về biến này sẽ tiết kiệm cho bạn hàng giờ:

1. **Các GPU nhìn thấy được đánh số lại từ 0.** Với `CUDA_VISIBLE_DEVICES=2,3`, `cuda:0` trong chương trình của bạn là GPU vật lý 2 và `cuda:1` là GPU vật lý 3. Code nào viết cứng `cuda:2` giờ sẽ báo lỗi "invalid device ordinal". Hãy viết `cuda` hoặc `cuda:0` và chọn GPU từ bên ngoài.
2. **nvidia-smi bỏ qua biến này.** nvidia-smi luôn hiện chỉ số vật lý. Tiến trình của bạn chạy trên "cuda:0" sẽ hiện dưới GPU 2.
3. **Thứ tự mặc định có thể không khớp với nvidia-smi.** Mặc định CUDA đánh số GPU nhanh nhất trước, còn nvidia-smi đánh số theo thứ tự bus PCI. Trên server có nhiều loại card khác nhau, hai cách đánh số có thể lệch nhau. Đặt `export CUDA_DEVICE_ORDER=PCI_BUS_ID` (chẳng hạn trong `~/.bashrc`) để cả hai dùng chung một cách đánh số.
4. **Phải đặt biến trước khi CUDA khởi động.** Gán `os.environ["CUDA_VISIBLE_DEVICES"]` bên trong Python chỉ có tác dụng nếu làm trước lần gọi CUDA đầu tiên (trước khi bất cứ thứ gì đụng tới `torch.cuda`). Đặt nó trên dòng lệnh thì an toàn hơn.

Một thói quen nhỏ giúp tự động chọn GPU trống nhất:

```bash
gpu=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
      | sort -t, -k2 -n | head -n 1 | cut -d, -f1)
echo "using GPU $gpu"
CUDA_VISIBLE_DEVICES=$gpu python train.py
```

`sort -t, -k2 -n` sắp xếp các dòng theo giá trị số của trường thứ hai (tách bằng dấu phẩy, tức bộ nhớ đang dùng), `head -n 1` giữ lại GPU dùng ít nhất, và `cut -d, -f1` lấy chỉ số của nó. Trên cluster có bộ lập lịch thì bạn không bao giờ làm việc này: Slurm tự đặt `CUDA_VISIBLE_DEVICES` thành các GPU nó đã cấp cho job của bạn ([[Job Schedulers and Slurm]]).

<figure class="nb-fig">
<div class="nb-widget" data-widget="terminal" data-config='{"tasks":[{"prompt":"Hiển thị các GPU và các tiến trình đang chạy trên chúng.","hint":"nvidia-smi","check":[{"type":"command_matches","regex":"^\\s*nvidia-smi\\s*$"},{"type":"output_contains","text":"48213"}]},{"prompt":"GPU 1 đang bận. Hãy tìm xem ai là chủ tiến trình trên đó và nó đã chạy bao lâu.","hint":"ps -o user,pid,etime,cmd -p 48213","check":[{"type":"command_matches","regex":"^\\s*ps\\b"},{"type":"output_contains","text":"bob"}]},{"prompt":"In chỉ số, bộ nhớ đang dùng và utilization của mọi GPU dưới dạng CSV.","hint":"nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv","check":[{"type":"command_matches","regex":"--query-gpu=\\S*memory\\.used"},{"type":"command_matches","regex":"--query-gpu=\\S*utilization\\.gpu"},{"type":"command_matches","regex":"--format=csv"}]},{"prompt":"Chỉ cho các chương trình bạn chạy từ shell này nhìn thấy GPU đang trống.","hint":"export CUDA_VISIBLE_DEVICES=0","check":{"type":"env","name":"CUDA_VISIBLE_DEVICES","value":"0"}},{"prompt":"Kiểm tra bằng PyTorch xem giờ nó thấy bao nhiêu GPU, và là GPU nào.","hint":"python -c \"import torch; print(torch.cuda.device_count(), torch.cuda.get_device_name(0))\"","check":[{"type":"command_matches","regex":"^\\s*python3?\\s+-c"},{"type":"output_contains","text":"1 NVIDIA"}]},{"prompt":"Thử dừng tiến trình trên GPU 1.","hint":"kill 48213","check":[{"type":"command_matches","regex":"^\\s*kill\\b.*48213"},{"type":"output_contains","text":"Operation not permitted"}]}]}'></div>
<figcaption>Thử xem: một server dùng chung mô phỏng có hai GPU, một GPU đang bị người dùng khác chiếm. Theo dõi nó bằng nvidia-smi, gpustat hoặc watch -n 1 nvidia-smi (Ctrl-C để dừng), rồi chọn GPU trống cho việc của bạn.</figcaption>
</figure>

## Bộ nhớ không được trả lại {#memory-that-does-not-come-back}

### Bộ cấp phát có cache của PyTorch {#pytorchs-caching-allocator}

Xin driver cấp bộ nhớ GPU (`cudaMalloc`) là thao tác chậm và có thể buộc GPU phải đồng bộ. Vì vậy PyTorch giữ lại bộ nhớ đã dùng trong một **cache**: khi một tensor được giải phóng, khối bộ nhớ của nó vẫn được tiến trình của bạn giữ chỗ, và được dùng lại cho tensor tiếp theo có kích thước tương tự. Đó là lý do nvidia-smi cho thấy tiến trình của bạn giữ, chẳng hạn, 60 GB trong khi các tensor đang tồn tại chỉ cần 35 GB. Ngoài ra, mỗi tiến trình còn tốn một phần cố định cho **CUDA context** (trạng thái driver dành cho tiến trình đó, cộng với các kernel đã nạp), thường vài trăm MB trên mỗi GPU mà nó đụng tới.

PyTorch cho bạn biết con số thật được chia ra sao:

```python
import torch
print(torch.cuda.memory_allocated() / 2**30, "GiB in live tensors")
print(torch.cuda.memory_reserved() / 2**30, "GiB reserved by the cache (what nvidia-smi sees, minus the context)")
print(torch.cuda.max_memory_allocated() / 2**30, "GiB peak of live tensors so far")
print(torch.cuda.memory_summary())   # một bảng dài: cấp phát, cache, phân mảnh
torch.cuda.empty_cache()             # trả các khối trong cache không dùng đến về cho driver
```

`empty_cache()` chỉ giải phóng các khối không có tensor nào dùng. Nó không giải phóng các tensor bạn vẫn đang tham chiếu tới, và nó làm các lần cấp phát sau chậm hơn, nên đừng gọi nó trong vòng lặp huấn luyện. Công dụng thật của nó là trong Jupyter notebook: sau `del model` và `import gc; gc.collect()`, nó trả bộ nhớ lại để tiến trình khác dùng được. Một Jupyter kernel đã đụng tới CUDA sẽ giữ context và cache của nó cho đến khi bạn khởi động lại kernel. Đây là cách phổ biến nhất để "đánh mất" một GPU trên server dùng chung.

Khi gặp lỗi `CUDA out of memory`, hãy đọc hết thông báo. Nó cho biết PyTorch đã cấp phát bao nhiêu bộ nhớ cho các tensor, và bao nhiêu là *đã giữ chỗ nhưng chưa cấp phát*, tức nằm trong cache mà không tensor nào dùng. Con số thứ hai này cho biết bạn cần làm gì.

**Nếu nó lớn**, bộ nhớ đang bị phân mảnh: tổng phần trống thì đủ, nhưng không liền một khối. Ví dụ, hai khối trống 3 GiB nằm tách rời không chứa được một tensor 4 GiB, dù có tới 6 GiB đang trống. Đặt `PYTORCH_ALLOC_CONF=expandable_segments:True` trước khi chạy thường giúp được (trước PyTorch 2.10, biến này tên là `PYTORCH_CUDA_ALLOC_CONF`; tên cũ vẫn dùng được).

**Nếu nó nhỏ**, bạn thật sự cần dùng ít bộ nhớ hơn: batch nhỏ hơn kèm tích lũy gradient (gradient accumulation), [[Mixed-Precision Training]], [[Activation Checkpointing]], hoặc chia nhỏ (sharding) với [[ZeRO and FSDP]].

### Tiến trình còn sót lại {#leftover-processes}

Bạn nhấn Ctrl-C với một job nhiều GPU, terminal đã trả lại dấu nhắc, nhưng nvidia-smi vẫn cho thấy bộ nhớ đang bị dùng. Thường là vẫn còn vài **tiến trình con đang chạy**: một rank của job `torchrun` không nhận được tín hiệu, hoặc một tiến trình bị kẹt khi chờ một phép collective. Hãy tìm và dừng chúng:

```bash
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader   # những PID nào vẫn giữ bộ nhớ
ps -o pid,ppid,stat,etime,args -u "$USER" | grep -i python             # các tiến trình python của bạn, kèm PID cha và trạng thái
kill 123456                    # SIGTERM: yêu cầu lịch sự, cho tiến trình dọn dẹp
kill -9 123456                 # SIGKILL: chỉ dùng khi nó lờ SIGTERM; không dọn dẹp được
pkill -u "$USER" -f train.py   # mọi tiến trình của bạn có dòng lệnh chứa train.py
```

Hãy kiểm tra mẫu của `pkill` bằng `pgrep -u "$USER" -af train.py` trước: `-f` khớp ở bất kỳ đâu trong dòng lệnh, nên một mẫu ngắn có thể khớp nhiều hơn bạn muốn. Đừng bao giờ `kill` tiến trình của người khác, kể cả khi bạn có quyền; hãy nhắn cho họ hoặc cho quản trị viên. Bài [[Processes and Resources]] giải thích về tín hiệu (signal) và cột `stat`.

Một **zombie** thực sự (trạng thái `Z` trong `ps`) đã kết thúc và đã trả bộ nhớ GPU; chỉ còn lại mục của nó trong bảng tiến trình, chờ tiến trình cha đọc mã thoát. Nếu bộ nhớ vẫn bị giữ mà không có tiến trình nào được liệt kê ở đâu cả, thủ phạm thường là một tiến trình trong container khác, hoặc một tiến trình bị kẹt trong kernel hệ điều hành (trạng thái `D`). Biện pháp cuối cùng là `nvidia-smi --gpu-reset -i 2` (chỉ root, và chỉ khi không có gì đang dùng GPU đó) hoặc khởi động lại máy: đó là việc của quản trị viên.

## Dùng chung server một cách lịch sự {#sharing-a-server-politely}

Một server GPU dùng chung vận hành dựa trên lòng tin. Vài thói quen sau giúp nó chạy ổn:

- **Nhìn trước khi chạy**: xem nvidia-smi hoặc nvtop, rồi chọn GPU đang trống và cố định chúng bằng `CUDA_VISIBLE_DEVICES`. Đừng bao giờ mặc định chạy trên "tất cả GPU".
- **Chỉ lấy những gì mình dùng.** Mặc định JAX giữ trước 75% bộ nhớ của mỗi GPU nhìn thấy được (đặt `XLA_PYTHON_CLIENT_PREALLOCATE=false` để tắt), còn TensorFlow mặc định chiếm gần hết, nên chỉ một phép thử nhỏ cũng có thể khóa cả một card. Trong PyTorch, `torch.cuda.set_per_process_memory_fraction(0.5)` giới hạn phần của bạn nếu buộc phải chạy chung card với người khác.
- **Xong việc thì trả lại.** Tắt các Jupyter kernel đang rảnh; đừng để một phiên tương tác giữ GPU qua đêm.
- **Để ý cả CPU và ổ đĩa.** Bốn job, mỗi job một data loader 32 worker, sẽ làm CPU của mọi người bị đói; dùng `nice` cho các bước tiền xử lý nặng CPU; đừng để tập dữ liệu trong `/tmp` hay trên ổ home dùng chung, trừ khi đó là chỗ mọi người đã thống nhất.
- **Theo quy định của nơi bạn làm việc**: một bảng đăng ký, một kênh chat, hoặc một bộ lập lịch. Nếu cluster dùng Slurm, đừng bao giờ chạy job trên các node mà không thông qua nó.

## Tìm nguyên nhân utilization thấp {#finding-the-cause-of-low-utilization}

GPU-Util thấp, hoặc nhảy qua lại giữa 0% và 100%? GPU đang phải chờ, thường là chờ một trong ba thứ:

- các file của batch tiếp theo được đọc quá chậm;
- CPU mất quá nhiều thời gian để giải mã và chuẩn bị batch;
- việc chép batch sang GPU mất quá nhiều thời gian.

Hai thứ đầu khiến vòng lặp huấn luyện phải chờ batch tiếp theo. Vì vậy, hãy bắt đầu bằng cách đo riêng thời gian cho **dữ liệu** và cho **tính toán** ở mỗi bước. Đoạn code dưới đây tính việc chép vào phần tính toán.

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

`synchronize` quan trọng vì các lời gọi CUDA là *bất đồng bộ*: Python đưa các kernel vào hàng đợi rồi đi tiếp ngay, nên thiếu nó thì bạn chỉ đo được thời gian xếp hàng. (Chỉ dùng cách này để chẩn đoán; bản thân việc đồng bộ cũng tốn một chút thời gian.) Nếu "waiting for data" cỡ ngang "compute", pipeline đầu vào chính là nút thắt cổ chai. Hai phép kiểm tra nữa giúp khoanh vùng:

- **Cho mô hình ăn một batch cố định** (nạp một batch rồi huấn luyện lặp đi lặp lại trên nó). Nếu thời gian mỗi bước và GPU-Util tăng vọt, mô hình không có vấn đề gì, đường dữ liệu mới là chỗ chậm.
- **Theo dõi `htop` trong lúc huấn luyện.** Nếu mỗi tiến trình worker của data loader đều ở mức 100% CPU, bạn đang bị **giới hạn bởi CPU** (CPU bound): giải mã JPEG, đổi kích thước, augmentation. Nếu CPU phần lớn đang rảnh mà mỗi bước vẫn phải chờ, bạn đang bị **giới hạn bởi I/O** (I/O bound): đọc file chậm. Các tiến trình ở trạng thái `D` và giá trị `wa` (I/O wait) cao trong `top` sẽ xác nhận điều này. `iostat -x 1` (gói `sysstat`) cho thấy mỗi ổ đĩa đang bận đến mức nào.

Các cách sửa, theo thứ tự nên thử:

```python
loader = torch.utils.data.DataLoader(
    dataset, batch_size=256, shuffle=True,
    num_workers=8,            # số tiến trình worker song song; bắt đầu gần số nhân CPU mỗi GPU, rồi tinh chỉnh
    pin_memory=True,          # bộ nhớ host khóa trang: chép sang GPU nhanh hơn và bất đồng bộ
    persistent_workers=True,  # giữ worker sống giữa các epoch thay vì khởi động lại
    prefetch_factor=4,        # số batch mỗi worker chuẩn bị trước (cần num_workers > 0)
)
```

- **Giới hạn bởi CPU**: tăng `num_workers` (tới số nhân bạn được phép dùng; `nproc` in ra con số này), dùng augmentation rẻ hơn, giải mã ở độ phân giải thấp hơn, chuyển augmentation lên GPU, hoặc tiền xử lý một lần rồi lưu kết quả (ví dụ ảnh đã đổi kích thước, đặc trưng (feature) đã trích sẵn, hoặc các tile cắt sẵn từ một ảnh rất lớn thay vì lần nào cũng đọc cả ảnh).
- **Giới hạn bởi I/O**: nhiều file nhỏ trên hệ thống file mạng thì chậm; hãy gói chúng thành một vài file lớn (các shard tar của WebDataset, HDF5, LMDB), hoặc chép tập dữ liệu vào SSD cục bộ của node khi job bắt đầu.
- **Chi phí sao chép**: `pin_memory=True` cùng với `.cuda(non_blocking=True)` cho phép việc chép từ host sang thiết bị chạy chồng lên việc tính toán (bài [[NVLink, PCIe and Interconnects]] giải thích vì sao pinned memory nhanh hơn).
- **Kernel nhỏ** (GPU-Util cao nhưng vẫn chậm): batch lớn hơn, [[Mixed-Precision Training]], `torch.compile` và CUDA graphs ([[Kernels and Compilers]]).

## Làm quen với PyTorch profiler {#a-first-look-at-the-pytorch-profiler}

Khi cách đo thời gian đơn giản chưa đủ, **PyTorch profiler** ghi lại mọi toán tử (operator) trên CPU và mọi kernel trên GPU trong vài bước:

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

Bảng này liệt kê các toán tử tốn nhiều thời gian GPU nhất: trong một Transformer khỏe mạnh, các hàng đầu là phép nhân ma trận (`aten::mm`, `aten::addmm`, `aten::bmm`) và attention. File `trace.json` là một dòng thời gian (timeline): chép nó về laptop (`scp` hoặc `rsync`, [[SSH and Remote Servers]]) rồi mở ở ui.perfetto.dev hoặc `chrome://tracing`. Hãy tìm ba thứ:

- **Khoảng trống trên hàng GPU**: GPU đang rảnh. Nếu trong khoảng trống đó hàng CPU hiện `enumerate(DataLoader)...__next__`, thủ phạm là data loader.
- **Một dãy dài các kernel rất nhỏ**: bị giới hạn bởi chi phí phụ (overhead-bound); gộp kernel (fusion) và biên dịch sẽ giúp ích.
- **Những lời gọi `cudaStreamSynchronize` hay memcpy bất ngờ**: có thứ gì đó buộc CPU chờ GPU, thường là một `.item()`, `.cpu()` hay `print(loss)` bên trong vòng lặp. Hãy ghi log loss sau mỗi *n* bước thay vì mỗi bước.

Hình 2 là trace thật của một bước huấn luyện trên nhiều GPU, có kèm chú thích.

<figure class="nb-fig">
<img src="/assets/img/notebook/monitoring-gpus-profiler-trace.png" alt="Một trace của PyTorch profiler mở trong trình xem dòng thời gian. Phía trên: hai luồng CPU, một luồng chạy lượt forward và một luồng chạy lượt backward, đang khởi chạy các kernel. Phía dưới: các hàng của GPU 0 gồm SM efficiency, utilization, một stream tính toán và hai stream truyền thông. Các mũi tên cho thấy CPU khởi chạy kernel đi trước GPU. Stream truyền thông thứ nhất bận cùng lúc với stream tính toán; sau lượt backward, stream tính toán ngồi không trong khi một kernel NCCL all-reduce dài chạy trên stream thứ hai. Trong khoảng trống đó, hàng utilization vẫn cao còn hàng SM efficiency tụt xuống gần bằng không." width="680" loading="lazy">
<figcaption>Hình 2. Một bước huấn luyện của một lần chạy trên nhiều GPU, trong trình xem trace. Các luồng CPU (phía trên) chạy trước và đưa kernel vào hàng đợi một cách bất đồng bộ; các hàng GPU (phía dưới) cho thấy lúc công việc thực sự được thực thi. Phần truyền thông trên stream 32 chạy chồng lên phần tính toán trên stream 7. Phép all-reduce trên stream 40 thì không: nó chỉ bắt đầu khi lượt backward đã xong, và khi đó stream tính toán ngồi không gần một giây. Khoảng trống này trên hàng GPU là do truyền thông, không phải do data loader. Hàng utilization vẫn cao trong khoảng trống đó, vì all-reduce cũng là một kernel; chỉ có hàng SM efficiency (ước tính tỉ lệ SM đang được dùng) tụt xuống gần bằng không.
<span class="nb-credit">Nguồn: Tazi et al. (2025), <a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook">The Ultra-Scale Playbook: Training LLMs on GPU Clusters</a>, "Profiling GPU compute and communication". Apache-2.0.</span></figcaption>
</figure>

Để phân tích sâu hơn, **Nsight Systems** của NVIDIA (`nsys profile python train.py`) ghi lại một dòng thời gian tương tự cho toàn bộ tiến trình, kể cả phần truyền thông NCCL.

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
| `PYTORCH_ALLOC_CONF=expandable_segments:True` | giảm lỗi hết bộ nhớ do phân mảnh |
| `pgrep -u "$USER" -af train.py` | liệt kê các tiến trình khớp mẫu của bạn trước khi kill |

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">nvidia-smi cho thấy GPU 1 đang bận, nhưng bảng tiến trình không có cột người dùng. Bạn gõ gì để biết tiến trình đó của ai và đã chạy bao lâu?</summary>

Lấy PID bằng `nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader`, rồi chạy `ps -o user=,etime=,args= -p PID`. `etime` là thời gian đã chạy, `args` là toàn bộ dòng lệnh. Nếu máy có `nvtop` thì nó hiện thẳng tên người dùng.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn chạy với `CUDA_VISIBLE_DEVICES=2,3` và code gọi `.to("cuda:2")`. Chương trình báo lỗi "invalid device ordinal". Vì sao?</summary>

Các GPU được nhìn thấy sẽ được đánh số lại từ 0, nên tiến trình của bạn chỉ thấy `cuda:0` (GPU vật lý 2) và `cuda:1` (GPU vật lý 3). Hãy viết `cuda` hoặc `cuda:0` trong code và chọn GPU từ bên ngoài (xem [Chọn GPU bằng CUDA_VISIBLE_DEVICES](#choosing-gpus-with-cuda_visible_devices)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình 7B tham số huấn luyện với tốc độ 1,500 token/s trên một A100 (đỉnh 312 TFLOP/s với bf16 dày đặc). MFU của nó là bao nhiêu?</summary>

Khoảng 6 FLOP cho mỗi tham số trên mỗi token: $$6 \times 7 \times 10^{9} \times 1{,}500 = 6.3 \times 10^{13}$$ FLOP/s = 63 TFLOP/s, và $$63 / 312 \approx 20\%$$. Trong lúc đó nvidia-smi vẫn có thể báo GPU-Util gần 100%.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong lúc huấn luyện, GPU-Util cứ nhảy qua lại giữa 0% và 100%. Bạn đo gì trước tiên?</summary>

Đo riêng thời gian chờ dữ liệu và thời gian tính toán của mỗi bước, có `torch.cuda.synchronize()` trước khi đọc đồng hồ. Nếu thời gian chờ xấp xỉ thời gian tính, pipeline đầu vào là nút thắt; khi đó `htop` cho biết bạn bị giới hạn bởi CPU (các worker chạy 100%) hay bởi I/O (CPU rảnh, tiến trình ở trạng thái `D`). Xem [Utilization thấp](#finding-the-cause-of-low-utilization).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Các tensor đang dùng chỉ cần 35 GB, vậy mà nvidia-smi cho thấy tiến trình của bạn giữ 60 GB. Vì sao?</summary>

Bộ cấp phát có cache của PyTorch giữ lại các khối đã giải phóng để dùng lại, vì xin bộ nhớ từ driver rất chậm, và mỗi tiến trình còn tốn thêm phần cho CUDA context. nvidia-smi thấy phần bộ nhớ đã giữ chỗ; `torch.cuda.memory_allocated()` và `memory_reserved()` cho biết hai phần này tách ra thế nào.

</details>

## Tìm hiểu thêm {#learn-more}

- [nvidia-smi documentation (NVIDIA)](https://docs.nvidia.com/deploy/nvidia-smi/index.html): mô tả chính thức của mọi trường, gồm cả định nghĩa chính xác của GPU-Util và các tùy chọn truy vấn.
- [PyTorch CUDA semantics](https://pytorch.org/docs/stable/notes/cuda.html): các phần về thực thi bất đồng bộ, quản lý bộ nhớ và bộ cấp phát có cache, và `PYTORCH_ALLOC_CONF`.
- [PyTorch profiler recipe](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html): hướng dẫn ngắn về `torch.profiler`, bảng key averages và cách xuất trace.
- [PyTorch data loading (torch.utils.data)](https://pytorch.org/docs/stable/data.html): `num_workers`, `pin_memory`, `persistent_workers` và `prefetch_factor` làm gì.
- [nvtop on GitHub](https://github.com/Syllo/nvtop): cách cài đặt và ý nghĩa các biểu đồ của nó.
- [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): vì sao một GPU có thể bận mà vẫn chậm (công việc bị giới hạn bởi bộ nhớ và bởi chi phí phụ), đúng điều mà GPU-Util không thể cho thấy.
