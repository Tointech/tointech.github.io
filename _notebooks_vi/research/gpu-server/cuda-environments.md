---
title: CUDA, Drivers and Python Environments
subtitle: "CUDA, driver và môi trường Python"
updated: 2027-01-02
order: 4
tags: [gpu-server, environments]
aliases: [CUDA Version, conda, venv, uv, Driver]
---

> **Vì sao quan trọng?** "Hôm qua còn chạy được", "trên laptop của tôi thì chạy", "`torch.cuda.is_available()` ra False": những câu như vậy thường có nguyên nhân là các phiên bản phần mềm không khớp nhau, chứ không phải lỗi trong mô hình của bạn. CUDA là bộ phần mềm của NVIDIA để chạy chương trình trên GPU của hãng. Nó gồm nhiều lớp, và vấn đề sẽ dễ giải quyết hơn khi bạn biết lớp nào do ai cài. Lớp thấp nhất, driver, thuộc về máy, và chỉ quản trị viên mới thay đổi được. Các lớp phía trên được cài riêng cho từng dự án, và bạn tự thay đổi được. Bài này giải thích những phiên bản nào đi được với nhau, cách cho mỗi dự án một bộ package riêng, và cách ghi lại các phiên bản để một năm sau vẫn chạy lại được một thí nghiệm.

**Cần biết trước:** [[Monitoring GPUs]] · [[The Shell and the Filesystem]] · [[Users, Permissions and Scripts]] · [[How a GPU Works]]<br>**Đọc tiếp:** [[Job Schedulers and Slurm]] · [[Collective Communication]] · [[Git on the Command Line]] · [[Containers and Docker]] · [[PyTorch Essentials]]
{: .nb-path}

## Các lớp của bộ phần mềm CUDA {#the-layers-of-the-cuda-stack}

Khi PyTorch chạy `model.cuda()`, lệnh chép một mô hình sang GPU, yêu cầu này đi xuống qua nhiều tầng phần mềm trước khi tới GPU. Mỗi tầng có một phiên bản riêng, và mỗi tầng đến từ một nơi khác nhau:

- **GPU** có một *compute capability*, tức một số phiên bản cho biết con chip hiểu được những lệnh nào: 7.0 cho V100, 8.0 cho A100, 8.6 cho RTX A5000/A6000 và RTX 3090, 8.9 cho RTX 4090 và L40, 9.0 cho H100. Code GPU được biên dịch, tức được dịch thành các lệnh, cho những compute capability cụ thể. Trong tên file và tên tùy chọn, chúng được viết không có dấu chấm: `sm_80` là 8.0.
- **Kernel driver** (`nvidia.ko`) là một phần được thêm vào kernel Linux, phần lõi của hệ điều hành. Nó điều khiển phần cứng, quản lý bộ nhớ GPU và sắp lịch công việc từ các tiến trình (process) khác nhau.
- **User-mode driver** (`libcuda.so`) là thư viện mà các chương trình gọi tới khi cần GPU làm gì đó; tập hợp các hàm mà nó cung cấp là **CUDA driver API**. Nó được cài cùng với kernel driver thành một *gói driver*, và hai thành phần này phải có phiên bản giống hệt nhau.
- **CUDA runtime** (`libcudart.so`) là một thư viện nằm trên driver API, với những hàm dễ lập trình hơn. Các **thư viện CUDA** thì chứa code GPU viết sẵn: cuBLAS (nhân ma trận), cuDNN (tích chập, attention và các kernel khác cho mạng nơ-ron), NCCL (truyền thông giữa các GPU, xem [[Collective Communication]]). Khi người ta nói "CUDA 12.1" hay "CUDA 11.8", đó là phiên bản của lớp này.
- **CUDA toolkit** là bộ công cụ cho lập trình viên: runtime và các thư viện, cộng thêm trình biên dịch `nvcc` và những file mà nó cần. Bạn chỉ cần `nvcc` khi phải tự *biên dịch* code CUDA. Đó là khi bạn viết code GPU của riêng mình cho PyTorch (gọi là một CUDA *extension*), hoặc khi cài một package như flash-attn, một bản attention chạy nhanh, từ mã nguồn của nó.
- **PyTorch** được biên dịch với một phiên bản CUDA cụ thể, và các wheel PyTorch (file package đã build sẵn) bạn cài bằng pip **mang theo bản sao riêng** của runtime, cuBLAS, cuDNN và NCCL dưới dạng các package Python (tên kiểu `nvidia-cublas-cu12`).

<figure class="nb-fig">
<svg viewBox="0 0 600 324" width="600" role="img" aria-label="Chồng phần mềm CUDA từ phần cứng GPU lên tới code của bạn, kèm ai là người cài từng lớp">
<text class="tb" x="20" y="18">lớp</text>
<text class="tb" x="370" y="18">ai cung cấp</text>
<rect class="f3" fill-opacity="0.25" x="20" y="30" width="330" height="34" rx="4"/>
<text class="tb" x="28" y="44">Code của bạn</text>
<text class="ts" x="28" y="58">train.py, notebook</text>
<text class="t" x="370" y="52">bạn</text>
<rect class="f3" fill-opacity="0.25" x="20" y="70" width="330" height="34" rx="4"/>
<text class="tb" x="28" y="84">PyTorch</text>
<text class="ts" x="28" y="98">torch.__version__, vd. 2.5.1+cu121</text>
<text class="t" x="370" y="92">môi trường (venv, conda, uv)</text>
<rect class="f3" fill-opacity="0.25" x="20" y="110" width="330" height="34" rx="4"/>
<text class="tb" x="28" y="124">CUDA runtime + thư viện</text>
<text class="ts" x="28" y="138">libcudart, cuBLAS, cuDNN, NCCL</text>
<text class="t" x="370" y="132">môi trường (wheel/container)</text>
<rect class="fm" fill-opacity="0.25" x="20" y="150" width="330" height="34" rx="4"/>
<text class="tb" x="28" y="164">Trình biên dịch CUDA (tùy chọn)</text>
<text class="ts" x="28" y="178">nvcc: chỉ để build code CUDA</text>
<text class="t" x="370" y="172">hệ thống, module, conda</text>
<rect class="f2" fill-opacity="0.25" x="20" y="190" width="330" height="34" rx="4"/>
<text class="tb" x="28" y="204">User-mode driver</text>
<text class="ts" x="28" y="218">libcuda.so: CUDA driver API</text>
<text class="t" x="370" y="212">quản trị (gói driver)</text>
<rect class="f2" fill-opacity="0.25" x="20" y="230" width="330" height="34" rx="4"/>
<text class="tb" x="28" y="244">Kernel driver</text>
<text class="ts" x="28" y="258">module kernel nvidia.ko</text>
<text class="t" x="370" y="252">quản trị (gói driver)</text>
<rect class="f1" fill-opacity="0.25" x="20" y="270" width="330" height="34" rx="4"/>
<text class="tb" x="28" y="284">Phần cứng GPU</text>
<text class="ts" x="28" y="298">compute capability, vd. sm_80 cho A100</text>
<text class="t" x="370" y="292">bản thân máy</text>
<path class="c2 thick" d="M358,192 L358,262"/>
<path class="c3 thick" d="M358,72 L358,142"/>
</svg>
<figcaption>Hình 1. Chồng phần mềm CUDA. Các lớp màu xanh lá nằm trong môi trường dự án của bạn và bạn được tự do thay đổi; các lớp màu cam thuộc về máy và chỉ quản trị viên mới thay đổi được. nvidia-smi báo thông tin của các lớp màu cam; torch.version.cuda báo phiên bản của runtime đi kèm PyTorch, nằm trong các lớp màu xanh lá.</figcaption>
</figure>

Hệ quả rút ra là điều hữu ích nhất trong bài này: **để huấn luyện bằng PyTorch, trên máy chỉ cần có driver.** Bạn không cần một CUDA toolkit cài cho toàn hệ thống, và nếu máy có cài sẵn thì PyTorch cũng bỏ qua nó. Mọi thứ màu xanh lá trong Hình 1 nằm trong môi trường dự án của bạn, và bạn có thể thay đổi chúng mà không cần hỏi ai.

Cái giá phải trả là dung lượng: các thư viện đóng gói kèm này rất lớn, và môi trường nào cài PyTorch cũng có một bản sao riêng. Hình 2 cộng lại những gì `pip install torch` tải về trên Linux. Các dung lượng lấy từ PyPI, trang web mà pip mặc định tải package từ đó.

<figure class="nb-fig">
<img src="/assets/img/notebook/cuda-environments-wheel-sizes.png" alt="Hai panel. a: các thanh ngang thể hiện dung lượng tải về của từng wheel mà pip install torch==2.5.1 lấy về trên Linux x86_64: bản thân torch 906 MB, rồi các thư viện CUDA của nvidia gồm cudnn 665 MB, cublas 363, cufft 211, cusparse 207, nccl 189, cusolver 128, curand 56 và vài cái nhỏ, cộng thêm triton 210 MB; tổng cộng 3.00 GB, trong đó 1.88 GB là thư viện của nvidia. b: các thanh xếp chồng cho cùng tổng đó ở mỗi bản phát hành từ 2.0 đến 2.15, chia thành wheel torch, các thư viện nvidia và triton, mỗi thanh ghi phiên bản CUDA mà nó đóng gói kèm; tổng tăng từ 2.3 GB ở bản 2.0 (CUDA 11.7) lên 3.9 đến 4.1 GB ở các bản 2.8 đến 2.10 (CUDA 12.8), giảm xuống 2.7 GB với các bản build CUDA 13.0 của 2.11 và đạt 3.0 GB ở bản 2.15 (CUDA 13.2)." loading="lazy">
<figcaption>Hình 2. Những gì <code>pip install torch</code> tải về trên Linux. (a) Bản 2.5.1: riêng PyTorch nặng 906 MB, và các thư viện CUDA đi kèm cộng thêm 1.88 GB. Triton, một trình biên dịch mà PyTorch dùng cho code GPU, thêm 0.21 GB. Đây là các lớp màu xanh lá trong Hình 1, nên máy không cần cài CUDA toolkit. (b) Cùng tổng đó cho mọi bản phát hành từ 2.0 trở đi: mỗi môi trường mới tốn từ 2.3 đến 4.1 GB, một lý do để xóa các môi trường cũ. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: metadata trên PyPI của các package torch, nvidia-* và triton (JSON API công khai và các file metadata của wheel), lấy ngày 6 tháng 12 năm 2026. Hình vẽ riêng cho notebook này (tính toán).</span></figcaption>
</figure>

### Ba con số phiên bản không giống nhau {#three-version-numbers-that-are-not-the-same}

Có ba lệnh, lệnh nào cũng in ra một "phiên bản CUDA", nhưng chúng trả lời những câu hỏi khác nhau:

```bash
nvidia-smi              # tiêu đề: "CUDA Version: 12.4" = bản CUDA MỚI NHẤT mà driver này hỗ trợ đầy đủ
                        # (driver từ nhánh 610 trở đi in nó là "CUDA UMD Version")
nvcc --version          # trình biên dịch của toolkit trên PATH, nếu có ("command not found" cũng không sao)
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
# 2.5.1+cu121 12.1 True   = phiên bản PyTorch, bản CUDA nó được build cùng và mang theo, và nó có tìm thấy GPU không
```

Trên một server mà mọi thứ đều chạy tốt, ba con số này vẫn thường khác nhau, ví dụ driver "12.4", nvcc "11.8" (một toolkit cũ chưa ai gỡ) và PyTorch "12.1". Như vậy không sao cả. Điều quan trọng là driver phải đủ mới so với bản CUDA mà PyTorch của bạn dùng. Driver luôn đủ mới khi con số của PyTorch không vượt quá con số của driver, như ở đây: 12.1 ≤ 12.4. (Trong một phiên bản như 12.4, 12 là phiên bản *chính* (major version) và 4 là phiên bản *phụ* (minor version). Một bản PyTorch có phiên bản phụ mới hơn driver thường cũng chạy được; mục tiếp theo nêu quy tắc chính xác.) nvcc chỉ quan trọng khi bạn biên dịch thứ gì đó. Khi ấy phiên bản chính của nó nên giống phiên bản chính của CUDA trong PyTorch (12 với 12), vì PyTorch từ chối build một extension với hai phiên bản chính khác nhau.

## Quy tắc tương thích {#the-compatibility-rule}

NVIDIA giữ cho driver **tương thích ngược** (backward compatible): driver mới hơn chạy được chương trình build với bất kỳ bản CUDA cũ hơn nào. Một driver mà nvidia-smi báo 12.4 chạy được PyTorch build cho CUDA 12.1, 11.8 hay 11.3. Chiều ngược lại nói chung không đúng: driver CUDA 12 không chạy được PyTorch build cho CUDA 13.

Trong cùng một phiên bản chính, NVIDIA bổ sung **tương thích phiên bản phụ** (minor version compatibility): phần mềm build với bất kỳ CUDA 12.x nào chạy được trên mọi driver có hỗ trợ CUDA 12, dù có thể thiếu vài tính năng mới. Driver có cách đánh số phiên bản riêng, hiện ở mục "Driver Version" của nvidia-smi. Trên Linux, driver đầu tiên cho CUDA 12 là 525.60.13, nên mọi driver từ bản này trở đi đều đủ. Với CUDA 11, driver cũ nhất dùng được là 450.80.02, còn với CUDA 13 là 580.65.06.

Lấy một server mà nvidia-smi báo 12.2. Hai quy tắc trên cho kết quả:

| PyTorch build cho | Có chạy không? | Vì sao |
|---|---|---|
| CUDA 11.8 | có | cũ hơn 12.2 |
| CUDA 12.1 | có | cũ hơn 12.2 |
| CUDA 12.4 | thường là có | mới hơn 12.2, nhưng cùng phiên bản chính |
| CUDA 13.0 | không | phiên bản chính mới hơn |

Ở hàng thứ ba, vẫn có hai thứ có thể lỗi: chương trình có thể dùng một tính năng mà chỉ driver mới hơn mới có, hoặc một extension có thể chỉ chứa code GPU dưới dạng PTX, tức dạng mới biên dịch một nửa mà driver phải biên dịch nốt cho GPU. Driver cũ hơn có thể không đọc được PTX mới hơn. Bảng này cũng cho thấy vì sao các lỗi "driver quá cũ" giờ chủ yếu liên quan tới phiên bản *chính*: phần mềm CUDA 13 chạy trên driver CUDA 12.

Ngoài ra còn có gói **tương thích xuôi** (forward compatibility, `cuda-compat`) cho phép một bản CUDA mới hơn chạy trên driver cũ hơn, nhưng nó chỉ dùng được trên GPU trung tâm dữ liệu như A100, và phải do quản trị viên thiết lập hoặc có sẵn trong container. Trong thực tế:

- **Quản trị viên quyết định về driver**, và trên server dùng chung thì hiếm khi được nâng cấp, vì nâng cấp cần khởi động lại máy và làm dừng job của mọi người.
- **Bạn chọn bản build PyTorch cho khớp với driver.** Mỗi bản phát hành PyTorch có vài bản build, mỗi bản cho một phiên bản CUDA, với tên như `cu121` cho CUDA 12.1. Lựa chọn an toàn là bản mới nhất mà không vượt quá phiên bản nvidia-smi in ra. Nếu nvidia-smi báo 12.2 thì đó là `cu121`. Một bản 12.x mới hơn như `cu126` thường cũng chạy được; `cu130` thì không.
- **Lệnh `pip install torch` không kèm gì thêm có thể cài bản quá mới so với server của bạn.** Trên Linux, từ PyTorch 2.11 (tháng 3/2026), nó cài bản build CUDA 13, và bản này cần driver 580 trở lên. Nếu driver của bạn thuộc CUDA 12, hãy cài bản build `cu126`, theo cách chỉ [ở dưới](#venv). PyTorch 2.14 là bản cuối cùng còn có bản build `cu126`. Bản build này không hỗ trợ card thuộc thế hệ Blackwell. Với các card đó, hãy lấy `cu128`, có đến PyTorch 2.11, hoặc `cu129`, có đến 2.13.
- **GPU mới cần bản build mới, GPU cũ cần bản build cũ.** Phần mềm phải chứa code được biên dịch cho compute capability của GPU. Một bản PyTorch build từ trước khi có H100 sẽ không có code `sm_90`, còn các GPU thế hệ Blackwell, ra đời sau H100, cần wheel build với CUDA 12.8 trở lên. Theo chiều ngược lại, các wheel CUDA 13 không có code cho V100 (thế hệ Volta) và các card cũ hơn.

Bạn có thể hỏi PyTorch xem bản build của nó hỗ trợ những GPU nào và nó đang thấy gì:

```python
import torch
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))  # vd. NVIDIA A100-SXM4-80GB (8, 0)
print(torch.cuda.get_arch_list())        # các compute capability được biên dịch sẵn, vd. ['sm_50', ..., 'sm_80', 'sm_86', 'sm_90']
print(torch.backends.cudnn.version())    # cuDNN đóng gói kèm bản PyTorch này
print(torch.cuda.nccl.version())         # NCCL đóng gói kèm bản PyTorch này
```

Khi báo lỗi cho quản trị viên, hay cho người phát triển một package trên GitHub, hãy dán output của bản báo cáo do chính PyTorch tạo ra, nó thu thập tất cả những thông tin trên cộng thêm hệ điều hành, driver và các package pip:

```bash
python -m torch.utils.collect_env
```

## Vì sao mỗi dự án một môi trường {#why-one-environment-per-project}

Một **môi trường** (environment) Python là một thư mục có trình thông dịch Python riêng (chương trình `python`) và các package đã cài riêng. Kích hoạt nó sẽ đưa thư mục `bin/` của nó lên đầu `PATH`, tức danh sách các thư mục mà shell tìm lệnh trong đó ([[The Shell and the Filesystem]]), nên từ lúc đó `python` và `pip` là các bản nằm bên trong môi trường:

```bash
which python      # trước khi kích hoạt: /usr/bin/python, hoặc không in gì (Ubuntu chỉ có sẵn python3)
source .venv/bin/activate
which python      # sau khi kích hoạt: /home/alice/proj/.venv/bin/python
```

Sao không cài mọi thứ vào một chỗ? Vì hai dự án có thể cần những phiên bản khác nhau của cùng một package. Giả sử dự án A cần bản 4.40 của `transformers`, một thư viện có sẵn các mô hình ngôn ngữ, và PyTorch 2.1, vì bài báo của nó đã dùng các bản này. Dự án B cần bản mới nhất của cả hai. Mỗi môi trường chỉ chứa được một phiên bản của mỗi package. Nếu bạn nâng cấp cho B, dự án A có thể không chạy nữa, hoặc vẫn chạy nhưng cho kết quả hơi khác, vì một giá trị mặc định hay một cách tính đã đổi giữa các phiên bản. Với mỗi dự án một môi trường, dự án nào giữ phiên bản của dự án đó, và bạn có thể xóa một môi trường mà không làm hỏng các môi trường khác. Đừng bao giờ `sudo pip install`: lệnh này thay đổi các package trong Python của chính hệ thống. Một số công cụ của Ubuntu dùng Python đó, và chúng có thể không chạy nữa (các bản Ubuntu gần đây từ chối nó với lỗi "externally-managed-environment" cũng chính vì lý do này).

Có ba công cụ phổ biến. Cả ba đều giữ cho các dự án tách biệt nhau. Chúng khác nhau ở tốc độ và ở những gì cài được.

### venv {#venv}

```bash
python3 -m venv .venv                 # tạo môi trường trong thư mục .venv (Ubuntu: cần package python3-venv)
source .venv/bin/activate             # kích hoạt trong shell này; dấu nhắc hiện (.venv)
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu121   # dùng index URL mà trang PyTorch Get Started đưa cho bạn
python -m pip install -r requirements.txt
deactivate                            # rời khỏi môi trường
```

Ở dòng cài `torch`, `--index-url` cho pip một địa chỉ khác để tải về thay cho PyPI. Một danh mục package như vậy gọi là *index*. PyTorch có một index riêng cho mỗi phiên bản CUDA, và phần cuối của URL là tên của nó: `cu121` là CUDA 12.1. Hãy chọn theo quy tắc tương thích ở trên. File `requirements.txt` ở dòng tiếp theo là danh sách các package, mỗi dòng một cái, mà hầu hết dự án đều có.

Dùng `python -m pip` thay vì `pip` trơn đảm bảo pip cài vào đúng Python bạn đang chạy, chứ không phải một Python khác tình cờ đứng trước trên `PATH`. venv dùng phiên bản Python nào có sẵn trên hệ thống; nó không cài được phiên bản khác.

### conda và mamba {#conda-and-mamba}

conda quản lý các môi trường chứa **phiên bản Python riêng và cả phần mềm không viết bằng Python**, như trình biên dịch, CUDA toolkit, FFmpeg (xử lý video) hay GDAL (xử lý bản đồ). Nó lấy package từ các *kênh* (channel), tức những kho package giống như PyPI. Hãy cài nó dưới dạng **Miniforge**, bản mặc định dùng conda-forge, một kênh do cộng đồng tình nguyện duy trì. Miniforge còn kèm theo `mamba`, một chương trình hiểu cùng các lệnh với `conda`. (Trước đây `mamba` tìm ra các phiên bản package khớp nhau nhanh hơn nhiều. Từ bản 23.10, conda cũng dùng phương pháp nhanh đó.)

```bash
conda create -n proj python=3.11      # một môi trường mới tên proj với Python 3.11
conda activate proj
conda install -c conda-forge ffmpeg   # một thư viện không phải Python: thế mạnh của conda
python -m pip install torch --index-url https://download.pytorch.org/whl/cu121
conda env list                        # mọi môi trường và vị trí của chúng
conda env remove -n proj              # xóa một môi trường
```

Hai thói quen giúp tránh phần lớn rắc rối với conda. Đừng bao giờ cài vào `base`, môi trường mà conda tạo ra cho chính nó, vì một package hỏng ở đó có thể làm hỏng cả conda. Và cài PyTorch bằng pip bên trong môi trường conda, như trang PyTorch Get Started khuyên: PyTorch đã ngừng phát hành package conda của riêng mình sau bản 2.5. Bạn có thể dùng lẫn conda và pip, miễn là cài các package conda trước rồi mới cài package pip. conda không theo dõi những gì pip đã cài, nên một lệnh `conda install` về sau có thể ghi đè lên chúng.

### uv {#uv}

**uv** là một công cụ mới hơn, làm được việc của cả pip lẫn venv và còn ghi lại phiên bản chính xác của các package ([ở dưới](#pinning-versions-so-results-can-be-rerun)). Nó thường nhanh hơn pip rất nhiều, và tự tải được các phiên bản Python.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # cài uv cho tài khoản của bạn (không cần sudo); hoặc: pip install uv
uv venv --python 3.11                 # tạo .venv với Python 3.11 (tải về nếu cần)
source .venv/bin/activate
uv pip install -r requirements.txt    # giao diện tương thích pip, nhanh hơn nhiều

# hoặc dùng quy trình theo dự án:
uv init myproject && cd myproject     # tạo pyproject.toml
uv add numpy einops                   # thêm vào pyproject.toml, cập nhật uv.lock, rồi cài
uv run python train.py                # chạy trong môi trường của dự án, đồng bộ nó trước
```

Nửa sau của khối lệnh là một cách làm việc khác. `pyproject.toml` là file liệt kê các package mà dự án của bạn cần. `uv add` thêm một package vào danh sách này, ghi các phiên bản chính xác vào file `uv.lock`, rồi cài chúng. `uv run` trước hết làm cho môi trường khớp với hai file này ("đồng bộ"), rồi chạy lệnh của bạn trong đó.

Trên Linux, `uv add torch` cài bản build mặc định trên PyPI, hiện là một bản CUDA 13. Muốn dùng phiên bản CUDA khác, bạn phải ghi địa chỉ index của PyTorch vào `pyproject.toml`; tài liệu của uv có một trang về PyTorch chỉ rõ cách làm. Nếu bạn dùng `uv pip`, thì `uv pip install torch --torch-backend=auto` tự chọn bản build khớp với driver. Hãy chạy lệnh này trên máy có GPU, vì nếu không thấy GPU, nó sẽ cài bản chỉ có CPU.

Nên chọn cái nào? Với một dự án mới chỉ cần các package Python, hãy chọn uv. Nếu cần cả phần mềm khác, hãy chọn conda (Miniforge). Nếu không cài thêm được công cụ nào, hãy dùng venv, vốn có sẵn cùng Python. Dù chọn cái nào, hãy ghi **tên hoặc thư mục của môi trường vào README của dự án**.

## Ghi cố định phiên bản để chạy lại được kết quả {#pinning-versions-so-results-can-be-rerun}

Sau vài tháng, bạn sẽ không còn nhớ mình đã cài những phiên bản nào. Hãy ghi chúng vào một file, và giữ file này cùng với code trong Git, công cụ lưu các phiên bản của code ([[Git on the Command Line]]). Việc ghi cố định một phiên bản chính xác như vậy gọi là *pin*:

```bash
python -m pip freeze > requirements.txt          # mọi package đã cài kèm phiên bản chính xác
python -m pip install -r requirements.txt        # dựng lại nó ở nơi khác
conda env export --from-history > environment.yml   # conda: chỉ các package conda bạn đã yêu cầu, KHÔNG có package pip như torch
conda env create -f environment.yml
```

`pip freeze` ghi cố định *mọi* package, kể cả những cái chỉ được cài vì package khác cần đến. Như vậy thì chính xác, nhưng việc cài có thể thất bại trên một hệ điều hành khác, nơi một số package này không tồn tại. File conda ngắn gọn chỉ liệt kê những gì bạn đã yêu cầu, nên dùng được trên nhiều hệ thống hơn, nhưng nó bỏ sót mọi thứ bạn cài bằng pip, nên hãy giữ cả hai file.

Nếu trong file có một bản build CUDA như `torch==2.5.1+cu121`, hãy thêm `--extra-index-url https://download.pytorch.org/whl/cu121` vào lệnh cài, vì PyPI không có bản build đó.

**Lock file** có cả hai ưu điểm. Bạn chỉ ghi vài package mà code của bạn trực tiếp import (trong `pyproject.toml` hoặc `requirements.in`). Sau đó một công cụ tìm ra mọi package khác mà chúng cần và ghi phiên bản chính xác của từng cái vào lock file. Nó thường ghi kèm một mã hash, tức một mã ngắn được tính từ nội dung của file package, để lần cài sau kiểm tra được rằng nó nhận đúng file đó. `uv.lock` (từ `uv add` / `uv lock`), `pip-compile` của pip-tools và `conda-lock` làm việc này.

Hãy lưu các phiên bản cùng với cả mỗi **lần chạy**, vì môi trường có thể thay đổi giữa hai lần chạy. Khi bắt đầu huấn luyện, hãy ghi ba thứ vào thư mục output của lần chạy đó (ở đây là `runs/exp42`): commit git, tức mã định danh của đúng phiên bản code đang dùng, kết quả của `pip freeze`, và thông tin về GPU cùng driver:

```bash
mkdir -p runs/exp42
git rev-parse HEAD                  > runs/exp42/git_commit.txt
python -m pip freeze                > runs/exp42/requirements.txt
nvidia-smi --query-gpu=name,driver_version --format=csv > runs/exp42/gpu.txt
```

Nhờ vậy, về sau bạn tìm lại được code nào và phần mềm nào đã tạo ra một con số trong bảng kết quả.

Các môi trường rất lớn (một môi trường có PyTorch nặng vài GB), và cache cũng vậy, tức những thư mục mà pip, conda và uv giữ lại các file đã tải để dùng lần sau. Nếu dung lượng thư mục home của bạn bị giới hạn, hãy đặt cả hai lên một ổ đĩa lớn hơn: thiết lập `envs_dirs` của conda, `UV_CACHE_DIR`, `PIP_CACHE_DIR` và `HF_HOME` (cache mô hình của Hugging Face) đều nhận một đường dẫn. Dọn cache bằng `pip cache purge`, `conda clean --all` hoặc `uv cache clean`.

## Container {#containers}

Một môi trường giữ cho các package Python tách biệt, nhưng mọi môi trường vẫn dùng chung các thư viện của hệ điều hành. Một **container** đi xa hơn. Nó đóng gói mọi thứ trừ kernel Linux vào một **image**: các file và thư viện của một hệ thống như Ubuntu, CUDA runtime và các thư viện CUDA, Python và các package của bạn. Nhờ đó chương trình của bạn gặp đúng cùng một bộ phần mềm trên mọi máy, miễn là driver đủ mới. Driver GPU không nằm trong image. Nó thuộc về chiếc máy đang chạy container, gọi là máy *host*. Một công cụ tên là **NVIDIA Container Toolkit** làm cho container nhìn thấy `libcuda.so` của host khi khởi động. (Bài [[Containers and Docker]] giải thích container từ đầu; ở đây ta chỉ xem phần liên quan tới GPU.) Vì vậy quy tắc tương thích vẫn áp dụng: driver của host phải đủ mới so với bản CUDA bên trong image.

### Docker {#docker}

```bash
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi   # container có thấy GPU không?

docker run --rm -it --gpus '"device=0,1"' \
    --shm-size=16g \
    -v "$HOME/proj:/workspace" -w /workspace \
    nvcr.io/nvidia/pytorch:24.05-py3 \
    python train.py
```

- `docker run` khởi động một container từ một image rồi chạy lệnh đứng sau tên image, ở đây là `nvidia-smi` và `python train.py`. `-it` nối nó với terminal của bạn, còn `-w` đặt thư mục mà lệnh bắt đầu chạy.
- `--gpus all` cho container thấy mọi GPU; `--gpus '"device=0,1"'` chỉ cho thấy GPU 0 và 1 (cách đặt dấu nháy kỳ quặc này là bắt buộc vì có dấu phẩy).
- `--shm-size=16g` cho container 16 GB bộ nhớ dùng chung (shared memory), một vùng RAM mà nhiều tiến trình cùng dùng được. Các worker của DataLoader chuyển batch cho tiến trình huấn luyện qua vùng này. Mức mặc định của Docker là 64 MB. Chỉ một batch gồm 256 ảnh, mỗi ảnh 3 × 224 × 224 số, mỗi số 4 byte, đã chiếm 154 MB, nên mức mặc định là quá nhỏ, và việc huấn luyện sẽ crash với lỗi "bus error" hoặc "DataLoader worker killed". (Với `--ipc=host`, container dùng luôn bộ nhớ dùng chung của host.)
- `-v host:container` làm cho một thư mục của host xuất hiện bên trong container, ở đây `$HOME/proj` hiện ra thành `/workspace`. Hãy lưu kết quả ở đó. Mọi thứ ghi ở chỗ khác bên trong container sẽ mất khi container thoát, vì `--rm` xóa container.
- `nvcr.io/nvidia/pytorch:YY.MM-py3` là các image PyTorch mà NVIDIA phát hành hằng tháng (YY.MM là năm và tháng, nên 24.05 là tháng 5/2024), với các bản PyTorch và thư viện CUDA được NVIDIA tinh chỉnh cho GPU của hãng. Dự án PyTorch cũng phát hành các image nhỏ gọn hơn của riêng mình dưới tên `pytorch/pytorch` trên Docker Hub, một kho image công khai.

Để dùng Docker, thông thường bạn phải nằm trong nhóm người dùng `docker`. Thành viên của nhóm này làm được mọi thứ trên máy, giống như quản trị viên root, vì họ có thể khởi động một container với quyền root và cho nó truy cập bất kỳ thư mục nào của host. Vì vậy nhiều server dùng chung không cho người dùng thường vào nhóm này, và các cluster dùng Apptainer thay thế.

### Apptainer (Singularity) trên cluster {#apptainer-singularity-on-clusters}

**Apptainer**, trước đây là Singularity, chạy container dưới tài khoản *của chính bạn*, nên bên trong container bạn có đúng những quyền như ở bên ngoài. Nó cũng dùng được image Docker:

```bash
apptainer pull pytorch.sif docker://nvcr.io/nvidia/pytorch:24.05-py3   # chuyển một image Docker thành một file .sif
apptainer exec --nv pytorch.sif python -c "import torch; print(torch.cuda.is_available())"
apptainer exec --nv --bind /data:/data pytorch.sif python train.py
```

`--nv` cho bên trong container dùng được driver NVIDIA và các GPU của host, giống `--gpus` trong Docker. Thư mục home và thư mục hiện tại của bạn tự động có sẵn bên trong; với các đường dẫn khác, như `/data` ở dòng cuối, bạn cần `--bind`. Image là một file bình thường, ở đây là `pytorch.sif`. Hãy giữ một bản của nó cùng với code, và bạn có toàn bộ phần mềm của một thí nghiệm trong một file duy nhất. Trên các cluster cũ, lệnh này vẫn mang tên `singularity`.

### Environment module {#environment-modules}

Nhiều cluster còn cung cấp phần mềm qua **environment module**. Cluster cài sẵn nhiều phiên bản của một chương trình cạnh nhau, và lệnh `module load` chọn một bản trong số đó. Nó làm việc này bằng cách thay đổi `PATH`, danh sách thư mục để tìm lệnh, và `LD_LIBRARY_PATH`, danh sách thư mục để tìm thư viện:

```bash
module avail cuda          # cluster có sẵn những CUDA toolkit nào
module load cuda/12.1      # đưa nvcc và các thư viện của toolkit đó vào đường dẫn của bạn
module list                # những gì đang được nạp
```

Bạn cần cái này chủ yếu để biên dịch extension với một bản `nvcc` cụ thể; dù sao thì wheel PyTorch cũng đã mang theo CUDA của riêng nó.

## Các lỗi thường gặp và ý nghĩa của chúng {#common-errors-and-what-they-mean}

Hãy tìm thông báo bạn gặp; mỗi đoạn nêu nguyên nhân và cách xử lý.

**`torch.cuda.is_available()` trả về False.** Kiểm tra theo thứ tự: `nvidia-smi` có chạy không (nếu không, lỗi nằm ở driver, hãy hỏi quản trị viên)? `CUDA_VISIBLE_DEVICES` có bị đặt thành giá trị rỗng hoặc sai không ([[Monitoring GPUs]])? pip có cài nhầm bản chỉ có CPU không (`torch.__version__` kết thúc bằng `+cpu`, hoặc `torch.version.cuda` là `None`)? Driver có quá cũ so với bản CUDA của PyTorch không? PyTorch thường in ra cảnh báo nói rõ là trường hợp nào.

**`The NVIDIA driver on your system is too old (found version 12020)`.** Con số đó là phiên bản CUDA mà driver hỗ trợ: 12020 nghĩa là 12.2. PyTorch của bạn được build cho một phiên bản chính mới hơn, thường là CUDA 13 sau một lệnh `pip install torch` không kèm gì thêm. Hãy cài bản build cho đúng phiên bản chính của driver (`cu126` với driver 12.x, hoặc `cu128` nếu là card Blackwell; `cu118` với 11.x), hoặc xin nâng cấp driver.

**`Failed to initialize NVML: Driver/library version mismatch`** từ nvidia-smi. (NVML là thư viện mà qua đó nvidia-smi đọc trạng thái của GPU.) Gói driver đã được nâng cấp, thường do cập nhật tự động, nhưng kernel driver cũ vẫn đang chạy. Vì vậy hai phần của driver, `libcuda.so` cùng các thư viện khác và `nvidia.ko`, có phiên bản khác nhau. Không gì trong môi trường của bạn sửa được lỗi này; máy cần khởi động lại, hoặc quản trị viên phải tự nạp kernel driver mới.

**`CUDA error: no kernel image is available for execution on the device`.** "Kernel image" là code đã biên dịch của một hàm GPU. Chương trình không chứa code nào cho compute capability của GPU này: một bản PyTorch cũ trên GPU mới, một bản build CUDA 13 trên GPU cũ như V100, hoặc một extension tự viết được biên dịch cho card khác. Hãy cài một bản build PyTorch mà `torch.cuda.get_arch_list()` có card của bạn, hoặc build lại extension cho card đó, ví dụ `TORCH_CUDA_ARCH_LIST="8.0;8.6;9.0" pip install --no-build-isolation .` chạy trong thư mục mã nguồn của extension. Danh sách này nêu các compute capability cần biên dịch cho, ở đây là của A100, A6000 và H100, còn `--no-build-isolation` khiến quá trình build dùng đúng bản PyTorch bạn đã cài.

**`ImportError: libcudart.so.11.0: cannot open shared object file`.** Một package đã biên dịch đi tìm runtime của CUDA 11 (số `11.0` trong tên file) mà không thấy. Có thể nó chưa được cài, hoặc nằm trong một thư mục mà hệ thống không tìm tới. Thường là package đó được build cho phiên bản CUDA khác với PyTorch của bạn; hãy cài bản được build cho đúng phiên bản của bạn. Để xem một file đã biên dịch cần những thư viện nào và thiếu những cái nào:

```bash
ldd path/to/extension.so | grep "not found"
```

**`undefined symbol: ...` khi import một extension** (flash-attn, xformers, hoặc code CUDA tự viết). Extension gọi một hàm mà nó không tìm thấy trong bản PyTorch đang cài, vì nó được biên dịch với một phiên bản PyTorch khác với bản đang cài. Hãy cài lại nó sau khi cài PyTorch, đúng các phiên bản mà tài liệu của nó liệt kê.

**`CUDA error: device-side assert triggered`.** *Assert* là một phép kiểm tra trong code, không đạt thì chương trình dừng. Ở đây một phép kiểm tra bên trong kernel GPU không đạt, thường gặp nhất là vì một chỉ số vượt phạm vi. Chẳng hạn với 10 lớp, nhãn phải từ 0 đến 9, và một nhãn bằng 10 sẽ gây ra lỗi này trong cross-entropy. Một token ID không nhỏ hơn số hàng của bảng embedding cũng vậy. Python không chờ GPU: nó khởi chạy một kernel rồi đi tiếp. Vì vậy khi lỗi được báo về, traceback chỉ vào một dòng phía sau, không liên quan gì tới lỗi. Hãy chạy lại với `CUDA_LAUNCH_BLOCKING=1 python train.py` (mỗi kernel chờ kernel trước xong, chậm nhưng traceback giờ sẽ đúng), hoặc chạy cùng batch đó trên CPU để có thông báo lỗi dễ đọc. Sau một lỗi như vậy, tiến trình không dùng được GPU nữa; hãy khởi động lại nó (trong notebook thì khởi động lại kernel).

**Job nhiều GPU bị treo** ở phép collective đầu tiên (hoặc sau vài bước). Collective là một phép mà mọi tiến trình huấn luyện, gọi là các rank, phải cùng gọi, chẳng hạn phép all-reduce cộng gradient của chúng lại ([[Collective Communication]]). NCCL, thư viện thực hiện phép đó, đang chờ một rank không bao giờ tới, và PyTorch chỉ dừng job sau một khoảng timeout (mặc định 10 phút). Trước hết hãy bật log:

```bash
NCCL_DEBUG=INFO torchrun --nproc_per_node=4 train.py 2>&1 | tee nccl.log
```

Log cho thấy NCCL gửi dữ liệu giữa các GPU bằng đường nào và nó dừng ở đâu. Trong một máy, dữ liệu đi thẳng từ GPU này sang GPU kia (P2P, viết tắt của peer-to-peer, chẳng hạn qua NVLink) hoặc đi qua bộ nhớ dùng chung của CPU. Giữa các máy, dữ liệu đi qua mạng thông thường (socket) hoặc qua InfiniBand, một loại mạng nhanh hơn ([[NVLink, PCIe and Interconnects]]). Các nguyên nhân thường gặp:

- Một rank bỏ qua một phép collective mà các rank khác đã gọi, vì một phần code chỉ chạy trên một số rank. Ví dụ, chỉ rank 0 đánh giá mô hình và gọi một all-reduce ở đó, rồi chờ mãi các rank khác. `TORCH_DISTRIBUTED_DEBUG=DETAIL` khiến PyTorch kiểm tra xem mọi rank có gọi cùng các phép collective hay không.
- Việc chép trực tiếp giữa các GPU (peer-to-peer) bị lỗi, như trên một số máy workstation PCIe. Hãy thử với `NCCL_P2P_DISABLE=1`, biến này tắt cách chép đó.
- Với job nhiều node (chạy trên nhiều máy), NCCL chọn sai card mạng, vì một máy có thể có nhiều kết nối mạng. Hãy chỉ định card đúng bằng `NCCL_SOCKET_IFNAME=eth0`, dùng tên mà `ip addr` hiện ra.
- Với job nhiều node, một tường lửa, tức bộ lọc kết nối mạng, chặn lưu lượng giữa các node.

## Tóm tắt nhanh {#cheat-sheet}

Đây là những phép kiểm tra và lệnh trong bài mà bạn sẽ dùng thường xuyên nhất.

| Lệnh | Tác dụng |
|---|---|
| `nvidia-smi` | phiên bản driver và bản CUDA mới nhất nó hỗ trợ |
| `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"` | phiên bản PyTorch, bản CUDA đóng gói kèm, có tìm thấy GPU không? |
| `python -m torch.utils.collect_env` | báo cáo đầy đủ về môi trường để gửi kèm báo lỗi |
| `nvcc --version` | trình biên dịch CUDA trên PATH (chỉ cần khi build code CUDA) |
| `python3 -m venv .venv` rồi `source .venv/bin/activate` | tạo và vào một venv |
| `conda create -n NAME python=3.11` | môi trường conda mới với Python riêng |
| `uv venv --python 3.11` | tạo venv nhanh với phiên bản Python tự chọn |
| `which python` | shell sẽ chạy Python nào |
| `python -m pip install torch --index-url URL` | PyTorch cho bản CUDA tự chọn (URL lấy từ trang Get Started) |
| `python -m pip freeze > requirements.txt` | ghi lại phiên bản chính xác của các package |
| `uv lock` | ghi phiên bản chính xác của mọi package cần thiết vào một lock file |
| `docker run --rm --gpus all IMAGE nvidia-smi` | kiểm tra container có truy cập được GPU không |
| `apptainer exec --nv image.sif python train.py` | chạy trong container trên cluster, có GPU |
| `module load cuda/12.1` | nạp một CUDA toolkit do cluster cung cấp |
| `CUDA_LAUNCH_BLOCKING=1 python train.py` | tìm đúng dòng gây ra lỗi CUDA |
| `NCCL_DEBUG=INFO` | cho NCCL in ra cách nó nối các GPU và nó dừng ở đâu |
| `ldd FILE.so` | các thư viện dùng chung (shared library) mà một file đã biên dịch cần, và những cái bị thiếu |

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Dòng đầu của `nvidia-smi` ghi "CUDA Version: 12.2". Những bản build PyTorch nào sau đây chạy được trên server này: `cu121`, `cu126`, `cu130`?</summary>

`cu121` chắc chắn chạy: 12.1 ≤ 12.2 nên driver hỗ trợ mọi thứ trong đó. `cu126` thường cũng chạy, vì driver cùng phiên bản chính chạy được mọi phần mềm CUDA 12.x, chỉ thiếu vài tính năng mới. `cu130` thì không: CUDA 13 cần driver 580 trở lên (xem [Quy tắc tương thích](#the-compatibility-rule)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trên một server có GPU, `torch.cuda.is_available()` lại trả về False. Bạn kiểm tra gì đầu tiên, và vì sao?</summary>

Chạy `nvidia-smi`. Nếu lệnh này lỗi thì vấn đề nằm ở driver, thứ mà môi trường của bạn không sửa được, nên hãy báo admin. Nếu nó chạy bình thường, hãy xem tiếp `CUDA_VISIBLE_DEVICES`, xem `torch.__version__` có kết thúc bằng `+cpu` không, và driver có quá cũ so với CUDA của PyTorch không.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">`nvidia-smi` báo `Failed to initialize NVML: Driver/library version mismatch`. Chuyện gì đã xảy ra, và cài lại môi trường của bạn có sửa được không?</summary>

Gói driver đã được nâng cấp nhưng kernel module cũ vẫn đang được nạp, nên thư viện phía người dùng và kernel module lệch phiên bản nhau. Không sửa được: lỗi nằm bên dưới môi trường của bạn. Máy cần khởi động lại, hoặc admin nạp lại module.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Quá trình huấn luyện dừng với `CUDA error: device-side assert triggered`, và traceback chỉ vào một dòng trông vô hại. Bạn chạy gì để tìm ra dòng thật sự gây lỗi?</summary>

`CUDA_LAUNCH_BLOCKING=1 python train.py`. Python không chờ GPU nên lỗi chỉ hiện ra ở một dòng phía sau; với biến này, mỗi kernel chờ kernel trước chạy xong và traceback sẽ đúng. Nguyên nhân thường gặp là chỉ số vượt phạm vi, chẳng hạn một nhãn ≥ số lớp.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao bạn vẫn huấn luyện được bằng PyTorch cài qua pip trên một server không hề cài CUDA toolkit?</summary>

Các wheel của PyTorch tự mang theo CUDA runtime, cuBLAS, cuDNN và NCCL dưới dạng các gói `nvidia-*`, nên phần CUDA duy nhất máy cần cung cấp là driver. `nvcc` của toolkit chỉ cần khi biên dịch code CUDA, ví dụ một extension tự viết.

</details>

## Tìm hiểu thêm {#learn-more}

- [CUDA Compatibility (NVIDIA)](https://docs.nvidia.com/deploy/cuda-compatibility/index.html): các quy tắc chính thức về tương thích ngược, tương thích phiên bản phụ và tương thích xuôi, kèm bảng phiên bản driver tối thiểu.
- [PyTorch Get Started](https://pytorch.org/get-started/locally/): bộ chọn cài đặt cho bạn đúng lệnh pip và index URL cho từng biến thể CUDA.
- [uv documentation](https://docs.astral.sh/uv/): dự án và lock file, quản lý phiên bản Python, và hướng dẫn dùng uv với PyTorch.
- [Python venv documentation](https://docs.python.org/3/library/venv.html): môi trường ảo hoạt động thế nào và việc kích hoạt thay đổi những gì.
- [conda documentation](https://docs.conda.io/): quản lý môi trường và kênh (channel).
- [NVIDIA Container Toolkit install guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html): Docker truy cập GPU bằng cách nào, và các tùy chọn `--gpus`.
- [Apptainer](https://apptainer.org/): hướng dẫn sử dụng để build và chạy container trên cluster, gồm cả `--nv` và bind mount.
- [MIT, The Missing Semester of Your CS Education](https://missing.csail.mit.edu/): bài giảng về môi trường shell và `PATH`, kiến thức nền để hiểu việc kích hoạt hoạt động ra sao.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Những gì <code>pip install torch</code> tải về trên Linux x86\_64 (wheel cho Python 3.11, dung lượng nén theo PyPI; dung lượng sau khi cài lớn hơn).

(a) Với bản 2.5.1, phiên bản dùng trong các ví dụ của bài này: wheel torch nặng 906 MB, còn CUDA runtime và các thư viện mà nó phụ thuộc, dưới dạng các package <code>nvidia-\*</code> riêng, cộng thêm 1.88 GB, nhiều nhất là cuDNN (665 MB) và cuBLAS (363 MB); tính cả trình biên dịch Triton (210 MB) thì tổng là 3.00 GB. Đây chính là các lớp màu xanh lá trong Hình 1, và không lớp nào cần CUDA toolkit trên máy. Bản build mặc định trên PyPI của 2.5.1 đóng gói kèm CUDA 12.4; bản build <code>+cu121</code> trong các ví dụ ở trên lấy từ package index riêng của PyTorch và đóng gói kèm CUDA 12.1.

(b) Cùng phép cộng đó cho bản đầu tiên của mỗi lần phát hành, 2.0.0, 2.1.0 và cứ thế đến 2.15.0. Một môi trường mới tốn 2.3 GB với bản 2.0 (CUDA 11.7) và 3.9 đến 4.1 GB với các bản build CUDA 12.8 của 2.8 đến 2.10, rồi còn 2.7 GB khi 2.11 chuyển sang CUDA 13.0, và 3.0 GB với 2.15. Với mỗi dự án một môi trường, con số này nhân lên theo số dự án; đó là một lý do để đặt cache và môi trường trên ổ đĩa lớn và xóa những môi trường cũ.

</div>
