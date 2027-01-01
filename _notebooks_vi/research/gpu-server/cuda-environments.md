---
title: CUDA, Drivers and Python Environments
subtitle: "CUDA, driver và môi trường Python"
updated: 2027-01-01
order: 4
tags: [gpu-server, environments]
aliases: [CUDA Version, conda, venv, uv, Driver]
---

> **Vì sao quan trọng?** "Hôm qua còn chạy được", "trên laptop của tôi thì chạy", "`torch.cuda.is_available()` ra False": phần lớn những ngày mất trắng trên một server mới là do vấn đề phiên bản, chứ không phải vấn đề ML. Chúng trở nên dễ xử lý khi bạn nhìn CUDA như một chồng các lớp có chủ khác nhau: driver thuộc về máy, còn mọi thứ phía trên thuộc về môi trường của dự án. Với mỗi dự án một môi trường, phiên bản được ghi cố định và dùng container khi cần, một kết quả từ năm ngoái vẫn có thể chạy lại vào năm sau.

**Cần biết trước:** [[Monitoring GPUs]] · [[The Shell and the Filesystem]] · [[Users, Permissions and Scripts]] · [[How a GPU Works]]<br>**Đọc tiếp:** [[Job Schedulers and Slurm]] · [[Collective Communication]] · [[Git on the Command Line]] · [[Containers and Docker]] · [[PyTorch Essentials]]
{: .nb-path}

## Các lớp của bộ phần mềm CUDA {#the-layers-of-the-cuda-stack}

Khi `model.cuda()` chạy, yêu cầu của bạn đi xuống qua nhiều tầng phần mềm trước khi tới GPU. Mỗi tầng có một phiên bản riêng, và mỗi tầng đến từ một nơi khác nhau:

- **GPU** có một *compute capability*, tức số phiên bản của tập lệnh: 7.0 cho V100, 8.0 cho A100, 8.6 cho RTX A5000/A6000 và RTX 3090, 8.9 cho RTX 4090 và L40, 9.0 cho H100. Code GPU đã biên dịch được viết cho những compute capability cụ thể (có tên `sm_80`, `sm_86`, `sm_90`, ...).
- **Kernel driver** (`nvidia.ko`) là một module của kernel Linux. Nó nói chuyện với phần cứng, quản lý bộ nhớ GPU và sắp lịch công việc từ các tiến trình (process) khác nhau.
- **User-mode driver** (`libcuda.so`) là thư viện mà các chương trình gọi tới; giao diện của nó là **CUDA driver API**. Nó được cài cùng với kernel driver thành một *gói driver*, và hai thành phần này phải có phiên bản giống hệt nhau.
- **CUDA runtime** (`libcudart.so`) là một lớp dễ dùng hơn nằm trên driver API, và bên cạnh nó là các **thư viện CUDA**: cuBLAS (nhân ma trận), cuDNN (tích chập, attention và các kernel khác cho mạng nơ-ron), NCCL (truyền thông giữa các GPU, xem [[Collective Communication]]). Đây chính là "CUDA 12.1" hay "CUDA 11.8" mà mọi người hay nhắc tới.
- **CUDA toolkit** là bộ công cụ cho lập trình viên: runtime và các thư viện, cộng thêm trình biên dịch `nvcc` và các file header. Bạn chỉ cần `nvcc` khi phải *biên dịch* code CUDA: một CUDA extension tự viết, hoặc một package như flash-attn được build từ mã nguồn.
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
<figcaption>Hình 1. Chồng phần mềm CUDA. Các lớp màu xanh lá nằm trong môi trường dự án của bạn và bạn được tự do thay đổi; các lớp màu cam thuộc về máy và chỉ quản trị viên mới thay đổi được. nvidia-smi báo thông tin của các lớp màu cam; torch.version.cuda báo bản runtime được đóng gói trong các lớp màu xanh lá.</figcaption>
</figure>

Hệ quả rút ra là điều hữu ích nhất trong bài này: **để huấn luyện bằng PyTorch, trên máy chỉ cần có driver.** Bạn không cần một CUDA toolkit cài cho toàn hệ thống, và nếu máy có cài sẵn thì PyTorch cũng bỏ qua nó. Mọi thứ màu xanh lá trong Hình 1 nằm trong môi trường dự án của bạn, và bạn có thể thay đổi chúng mà không cần hỏi ai.

Cái giá phải trả là dung lượng: các thư viện đóng gói kèm này rất lớn, và môi trường nào cài PyTorch cũng có một bản sao riêng. Hình 2 cộng lại những gì `pip install torch` tải về trên Linux, dựa trên metadata của các package trên PyPI.

<figure class="nb-fig">
<img src="/assets/img/notebook/cuda-environments-wheel-sizes.png" alt="Hai panel. a: các thanh ngang thể hiện dung lượng tải về của từng wheel mà pip install torch==2.5.1 lấy về trên Linux x86_64: bản thân torch 906 MB, rồi các thư viện CUDA của nvidia gồm cudnn 665 MB, cublas 363, cufft 211, cusparse 207, nccl 189, cusolver 128, curand 56 và vài cái nhỏ, cộng thêm triton 210 MB; tổng cộng 3.00 GB, trong đó 1.88 GB là thư viện của nvidia. b: các thanh xếp chồng cho cùng tổng đó ở mỗi bản phát hành từ 2.0 đến 2.15, chia thành wheel torch, các thư viện nvidia và triton, mỗi thanh ghi phiên bản CUDA mà nó đóng gói kèm; tổng tăng từ 2.3 GB ở bản 2.0 (CUDA 11.7) lên 3.9 đến 4.1 GB ở các bản 2.8 đến 2.10 (CUDA 12.8), giảm xuống 2.7 GB với các bản build CUDA 13.0 của 2.11 và đạt 3.0 GB ở bản 2.15 (CUDA 13.2)." loading="lazy">
<figcaption>Hình 2. Những gì <code>pip install torch</code> tải về trên Linux. (a) Bản 2.5.1: riêng PyTorch nặng 906 MB, và các thư viện CUDA đi kèm cộng thêm 1.88 GB. Đây là các lớp màu xanh lá trong Hình 1, nên máy không cần cài CUDA toolkit. (b) Cùng tổng đó cho mọi bản phát hành từ 2.0 trở đi: mỗi môi trường mới tốn từ 2.3 đến 4.1 GB, một lý do để xóa các môi trường cũ. <a href="#figure-2-numbers">Toàn bộ số đo</a>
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

Trên một server hoàn toàn bình thường, ba con số này thường khác nhau, ví dụ driver "12.4", nvcc "11.8" (một toolkit cũ chưa ai gỡ) và PyTorch "12.1". Như vậy không sao cả. Điều quan trọng là driver phải đủ mới so với bản CUDA mà PyTorch của bạn dùng. Driver luôn đủ mới khi con số của PyTorch không vượt quá con số của driver, như ở đây: 12.1 ≤ 12.4. (Phiên bản phụ mới hơn thường cũng chạy được; mục tiếp theo nêu quy tắc chính xác.) nvcc chỉ quan trọng khi bạn biên dịch thứ gì đó, và khi đó nó nên khớp phiên bản chính (major version) CUDA của PyTorch (12 với 12), vì công cụ build extension của PyTorch không chịu trộn các phiên bản chính khác nhau.

## Quy tắc tương thích {#the-compatibility-rule}

NVIDIA giữ cho driver **tương thích ngược** (backward compatible): driver mới hơn chạy được chương trình build với bất kỳ bản CUDA cũ hơn nào. Một driver mà nvidia-smi báo 12.4 chạy được PyTorch build cho CUDA 12.1, 11.8 hay 11.3. Chiều ngược lại nói chung không đúng: driver CUDA 12 không chạy được PyTorch build cho CUDA 13.

Trong cùng một phiên bản chính, NVIDIA bổ sung **tương thích phiên bản phụ** (minor version compatibility): phần mềm build với bất kỳ CUDA 12.x nào chạy được trên mọi driver từ bản driver 12.x đầu tiên trở lên (bản 525.60.13 trên Linux), chỉ thiếu một số tính năng. Với 11.x, mức sàn là 450.80.02, còn với 13.x là 580.65.06.

Lấy một server mà nvidia-smi báo 12.2. Hai quy tắc trên cho kết quả:

| PyTorch build cho | Có chạy không? | Vì sao |
|---|---|---|
| CUDA 11.8 | có | cũ hơn 12.2 |
| CUDA 12.1 | có | cũ hơn 12.2 |
| CUDA 12.4 | thường là có | mới hơn 12.2, nhưng cùng phiên bản chính |
| CUDA 13.0 | không | phiên bản chính mới hơn |

Ở hàng thứ ba, vẫn có hai thứ có thể lỗi: một lời gọi cần tính năng mới của driver, hoặc một extension phân phối code dưới dạng PTX, một dạng trung gian mà driver phải biên dịch tiếp cho GPU. Bảng này cũng cho thấy vì sao các lỗi "driver quá cũ" giờ chủ yếu liên quan tới phiên bản *chính*: phần mềm CUDA 13 chạy trên driver CUDA 12.

Ngoài ra còn có gói **tương thích xuôi** (forward compatibility, `cuda-compat`) cho phép một bản CUDA mới hơn chạy trên driver cũ hơn, nhưng nó chỉ dùng được trên GPU trung tâm dữ liệu và phải do quản trị viên hoặc container thiết lập. Trong thực tế:

- **Driver là quyết định của quản trị viên**, và trên server dùng chung thì hiếm khi được nâng cấp, vì nâng cấp cần khởi động lại máy và làm dừng job của mọi người.
- **Bạn chọn bản build PyTorch cho khớp với driver.** Lựa chọn an toàn là biến thể CUDA mới nhất mà không vượt quá phiên bản nvidia-smi in ra. Nếu nvidia-smi báo 12.2 thì đó là `cu121`, tên PyTorch đặt cho bản build CUDA 12.1. Một bản 12.x mới hơn như `cu126` thường cũng chạy được; `cu130` thì không.
- **Lệnh `pip install torch` không kèm gì thêm có thể cài bản quá mới so với server của bạn.** Trên Linux, từ PyTorch 2.11 (tháng 3/2026), nó cài bản build CUDA 13, và bản này cần driver 580 trở lên. Nếu driver của bạn thuộc CUDA 12, hãy cài từ index `cu126` (với card Blackwell thì từ `cu128`). PyTorch 2.14 là bản cuối cùng còn có index này.
- **GPU mới cần bản build mới, GPU cũ cần bản build cũ.** Phần mềm phải chứa code được biên dịch cho compute capability của GPU. Một bản PyTorch cũ build từ trước khi có H100 sẽ không có code `sm_90`, còn các GPU Blackwell cần wheel build với CUDA 12.8 trở lên. Theo chiều ngược lại, các wheel CUDA 13 không có code cho Volta (V100) và các card cũ hơn.

Bạn có thể hỏi PyTorch xem bản build của nó hỗ trợ những GPU nào và nó đang thấy gì:

```python
import torch
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))  # vd. NVIDIA A100-SXM4-80GB (8, 0)
print(torch.cuda.get_arch_list())        # các compute capability được biên dịch sẵn, vd. ['sm_50', ..., 'sm_80', 'sm_86', 'sm_90']
print(torch.backends.cudnn.version())    # cuDNN đóng gói kèm bản PyTorch này
print(torch.cuda.nccl.version())         # NCCL đóng gói kèm bản PyTorch này
```

Khi báo lỗi (cho quản trị viên, hay trong một GitHub issue), hãy dán output của bản báo cáo riêng của PyTorch, nó thu thập tất cả những thông tin trên cộng thêm hệ điều hành, driver và các package pip:

```bash
python -m torch.utils.collect_env
```

## Vì sao mỗi dự án một môi trường {#why-one-environment-per-project}

Một **môi trường** (environment) Python là một thư mục có trình thông dịch Python riêng và các package đã cài riêng. Kích hoạt nó sẽ đưa thư mục `bin/` của nó lên đầu `PATH`, tức danh sách các thư mục mà shell tìm lệnh trong đó ([[The Shell and the Filesystem]]), nên từ lúc đó `python` và `pip` là các bản nằm bên trong môi trường:

```bash
which python      # trước khi kích hoạt: /usr/bin/python, hoặc không in gì (Ubuntu chỉ có sẵn python3)
source .venv/bin/activate
which python      # sau khi kích hoạt: /home/alice/proj/.venv/bin/python
```

Sao không cài mọi thứ vào một chỗ? Vì các dự án đòi hỏi khác nhau. Dự án A cần `transformers` 4.40 và PyTorch 2.1 (bản mà bài báo của nó đã dùng); dự án B cần bản mới nhất của cả hai. Nếu chỉ có một môi trường, nâng cấp cho B sẽ âm thầm làm thay đổi các con số mà A cho ra, hoặc làm hỏng A. Mỗi dự án một môi trường (thường là mỗi bài báo một môi trường) giúp tách biệt chúng, và xóa một môi trường thì không ảnh hưởng gì tới thứ khác. Đừng bao giờ `sudo pip install`: lệnh này ghi vào Python của hệ thống, thứ mà chính các công cụ của Ubuntu phụ thuộc vào (các bản Ubuntu gần đây từ chối nó với lỗi "externally-managed-environment" cũng chính vì lý do này).

Có ba công cụ phổ biến. Cả ba đều giải quyết chuyện tách biệt; chúng khác nhau ở tốc độ và ở những gì cài được.

### venv {#venv}

```bash
python3 -m venv .venv                 # tạo môi trường trong thư mục .venv (Ubuntu: cần package python3-venv)
source .venv/bin/activate             # kích hoạt trong shell này; dấu nhắc hiện (.venv)
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu121   # dùng index URL mà trang PyTorch Get Started đưa cho bạn
python -m pip install -r requirements.txt
deactivate                            # rời khỏi môi trường
```

Ở dòng cài `torch`, `--index-url` cho pip biết tải từ server nào. PyTorch có một index riêng cho mỗi phiên bản CUDA, và phần cuối của URL là tên của nó: `cu121` là CUDA 12.1. Hãy chọn theo quy tắc tương thích ở trên.

Dùng `python -m pip` thay vì `pip` trơn đảm bảo pip cài vào đúng Python bạn đang chạy, chứ không phải một Python khác tình cờ đứng trước trên `PATH`. venv dùng phiên bản Python nào có sẵn trên hệ thống; nó không cài được phiên bản khác.

### conda và mamba {#conda-and-mamba}

conda quản lý các môi trường chứa **phiên bản Python riêng và cả các thư viện không phải Python** (trình biên dịch, CUDA toolkit, FFmpeg, GDAL...). Hãy cài nó dưới dạng **Miniforge**, bản mặc định dùng kênh cộng đồng conda-forge và có kèm `mamba`, một bản thay thế dùng y hệt lệnh `conda`. (Trước đây `mamba` nhanh hơn nhiều; từ bản 23.10, conda cũng đã có solver nhanh.)

```bash
conda create -n proj python=3.11      # một môi trường mới tên proj với Python 3.11
conda activate proj
conda install -c conda-forge ffmpeg   # một thư viện không phải Python: thế mạnh của conda
python -m pip install torch --index-url https://download.pytorch.org/whl/cu121
conda env list                        # mọi môi trường và vị trí của chúng
conda env remove -n proj              # xóa một môi trường
```

Hai thói quen giúp tránh phần lớn rắc rối với conda. Đừng bao giờ cài vào môi trường `base`; hãy để nó cho riêng conda. Và cài PyTorch bằng pip bên trong môi trường conda, như trang PyTorch Get Started khuyên: PyTorch đã ngừng phát hành package conda của riêng mình sau bản 2.5. Trộn conda và pip không sao, miễn là bạn cài các package conda trước rồi mới cài package pip.

### uv {#uv}

**uv** là một công cụ mới hơn (viết bằng Rust), thay thế cùng lúc pip, venv và các công cụ ghi cố định phiên bản, và thường nhanh hơn pip rất nhiều. Nó còn tự tải được các phiên bản Python.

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

Trên Linux, `uv add torch` cài bản build mặc định trên PyPI, hiện là một bản CUDA 13. Muốn dùng biến thể CUDA khác trong quy trình theo dự án, bạn cần cấu hình index của PyTorch trong `pyproject.toml`; tài liệu của uv có một trang về PyTorch chỉ rõ cách làm. Với giao diện kiểu pip, `uv pip install torch --torch-backend=auto` tự chọn bản build khớp với driver. Hãy chạy lệnh này trên máy có GPU, vì nếu không thấy GPU, nó sẽ cài bản chỉ có CPU.

Nên chọn cái nào? Với một dự án mới thuần Python, chọn uv. Khi cần thư viện không phải Python, chọn conda (Miniforge). Dùng venv khi máy không có công cụ nào khác. Chọn gì thì chọn, hãy ghi **tên hoặc thư mục của môi trường vào README của dự án**.

## Ghi cố định phiên bản để chạy lại được kết quả {#pinning-versions-so-results-can-be-rerun}

Một môi trường bạn tự tay dựng hồi mùa xuân năm ngoái thì hôm nay đã thành bí ẩn. Hãy ghi nó vào một file được lưu trong Git ([[Git on the Command Line]]):

```bash
python -m pip freeze > requirements.txt          # mọi package đã cài kèm phiên bản chính xác
python -m pip install -r requirements.txt        # dựng lại nó ở nơi khác
conda env export --from-history > environment.yml   # conda: chỉ các package conda bạn đã yêu cầu, KHÔNG có package pip như torch
conda env create -f environment.yml
```

`pip freeze` ghi cố định *mọi thứ*, chính xác nhưng dễ vỡ khi chuyển sang hệ điều hành khác. File conda ngắn gọn thì dễ mang đi hơn, nhưng bỏ sót mọi thứ bạn cài bằng pip, nên hãy giữ cả hai file.

Nếu trong file có một bản build CUDA như `torch==2.5.1+cu121`, hãy thêm `--extra-index-url https://download.pytorch.org/whl/cu121` vào lệnh cài, vì PyPI không có bản build đó.

**Lock file** là công cụ tốt hơn. Bạn chỉ ghi vài package mà mình trực tiếp phụ thuộc (`pyproject.toml` hoặc `requirements.in`). Sau đó một công cụ tìm ra mọi package khác mà chúng cần và ghi lại phiên bản chính xác của từng cái, thường kèm mã hash của file để lần cài sau kiểm tra được rằng nó nhận đúng file đó. `uv.lock` (từ `uv add` / `uv lock`), `pip-compile` của pip-tools và `conda-lock` làm việc này.

Hãy lưu môi trường cùng với mỗi **lần chạy**, chứ không chỉ cùng với code. Khi bắt đầu huấn luyện, ghi commit git, kết quả `pip freeze` và thông tin GPU/driver vào thư mục output của lần chạy đó:

```bash
mkdir -p runs/exp42
git rev-parse HEAD                  > runs/exp42/git_commit.txt
python -m pip freeze                > runs/exp42/requirements.txt
nvidia-smi --query-gpu=name,driver_version --format=csv > runs/exp42/gpu.txt
```

Nhờ vậy, một con số trong bảng của bài báo luôn có thể truy ngược về đúng code và phần mềm đã tạo ra nó.

Môi trường và cache rất lớn (một môi trường PyTorch nặng vài GB). Trên server có hạn mức (quota) thư mục home nhỏ, hãy đặt môi trường và cache lên một ổ đĩa lớn hơn: thiết lập `envs_dirs` của conda, `UV_CACHE_DIR`, `PIP_CACHE_DIR` và `HF_HOME` (cache mô hình của Hugging Face) đều nhận một đường dẫn. Dọn cache bằng `pip cache purge`, `conda clean --all` hoặc `uv cache clean`.

## Container {#containers}

Một môi trường tách biệt các package Python, nhưng không tách biệt các thư viện của hệ điều hành bên dưới. Một **container** đóng gói mọi thứ phía trên kernel: phần userland của Ubuntu, CUDA runtime và các thư viện, Python và các package của bạn, vào một file **image** duy nhất. Nó chạy giống hệt nhau trên mọi máy có driver tương thích. Driver GPU là thứ duy nhất nằm ngoài: kernel driver của máy host được dùng chung, và **NVIDIA Container Toolkit** mount `libcuda.so` của máy host vào container khi container khởi động. Vì vậy quy tắc tương thích vẫn áp dụng: driver của host phải đủ mới so với bản CUDA bên trong image.

### Docker {#docker}

```bash
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi   # container có thấy GPU không?

docker run --rm -it --gpus '"device=0,1"' \
    --shm-size=16g \
    -v "$HOME/proj:/workspace" -w /workspace \
    nvcr.io/nvidia/pytorch:24.05-py3 \
    python train.py
```

- `--gpus all` cho thấy mọi GPU; `--gpus '"device=0,1"'` chỉ cho thấy GPU 0 và 1 (cách đặt dấu nháy kỳ quặc này là bắt buộc vì có dấu phẩy).
- `--shm-size=16g` tăng vùng bộ nhớ dùng chung mà các worker của DataLoader dùng để chuyển batch; mức mặc định 64 MB của Docker gây ra các lỗi crash "bus error" hoặc "DataLoader worker killed". (`--ipc=host` là cách thay thế.)
- `-v host:container` mount một thư mục của host vào container; mọi thứ ghi ở chỗ khác bên trong container sẽ mất khi container thoát (`--rm` xóa container).
- `nvcr.io/nvidia/pytorch:YY.MM-py3` là các image PyTorch hằng tháng của NVIDIA (NGC), với phiên bản đã được tinh chỉnh của mọi thứ; các image `pytorch/pytorch` trên Docker Hub là lựa chọn chính thức gọn nhẹ hơn.

Ở trong nhóm `docker` tương đương với có quyền root trên máy (một container có thể mount bất kỳ thư mục nào của host với quyền root), nên nhiều server dùng chung không cấp quyền này. Đó là lý do các cluster dùng Apptainer.

### Apptainer (Singularity) trên cluster {#apptainer-singularity-on-clusters}

**Apptainer**, trước đây là Singularity, chạy container dưới tài khoản *của chính bạn*, không cần daemon chạy quyền root, và đọc trực tiếp được image Docker:

```bash
apptainer pull pytorch.sif docker://nvcr.io/nvidia/pytorch:24.05-py3   # chuyển một image Docker thành một file .sif
apptainer exec --nv pytorch.sif python -c "import torch; print(torch.cuda.is_available())"
apptainer exec --nv --bind /data:/data pytorch.sif python train.py
```

`--nv` cho bên trong container dùng được driver NVIDIA và các GPU của host, giống `--gpus` trong Docker. Thư mục home và thư mục hiện tại của bạn được mount tự động; các đường dẫn khác cần `--bind`. File `.sif` là một file bình thường: chép nó để cạnh code của bạn, thế là môi trường của một bài báo được "đóng băng" trong một file duy nhất. Trên các cluster cũ, lệnh này vẫn mang tên `singularity`.

### Environment module {#environment-modules}

Nhiều cluster còn cung cấp phần mềm qua **environment module**, công cụ sửa `PATH` và `LD_LIBRARY_PATH` của bạn theo yêu cầu:

```bash
module avail cuda          # cluster có sẵn những CUDA toolkit nào
module load cuda/12.1      # đưa nvcc và các thư viện của toolkit đó vào đường dẫn của bạn
module list                # những gì đang được nạp
```

Bạn cần cái này chủ yếu để biên dịch extension với một bản `nvcc` cụ thể; dù sao thì wheel PyTorch cũng đã mang theo CUDA của riêng nó.

## Các lỗi thường gặp và ý nghĩa của chúng {#common-errors-and-what-they-mean}

Hầu hết lỗi khi thiết lập CUDA rơi vào vài nhóm. Tìm thông báo lỗi, rồi tìm nguyên nhân.

**`torch.cuda.is_available()` trả về False.** Kiểm tra theo thứ tự: `nvidia-smi` có chạy không (nếu không, lỗi nằm ở driver, hãy hỏi quản trị viên)? `CUDA_VISIBLE_DEVICES` có bị đặt thành giá trị rỗng hoặc sai không ([[Monitoring GPUs]])? pip có cài nhầm bản chỉ có CPU không (`torch.__version__` kết thúc bằng `+cpu`, hoặc `torch.version.cuda` là `None`)? Driver có quá cũ so với bản CUDA của PyTorch không? PyTorch thường in ra cảnh báo nói rõ là trường hợp nào.

**`The NVIDIA driver on your system is too old (found version 12020)`.** Con số đó là phiên bản CUDA mà driver hỗ trợ: 12020 nghĩa là 12.2. PyTorch của bạn được build cho một phiên bản chính mới hơn, thường là CUDA 13 sau một lệnh `pip install torch` không kèm gì thêm. Hãy cài bản build cho đúng phiên bản chính của driver (`cu126` với driver 12.x, hoặc `cu128` nếu là card Blackwell; `cu118` với 11.x), hoặc xin nâng cấp driver.

**`Failed to initialize NVML: Driver/library version mismatch`** từ nvidia-smi. Gói driver đã được nâng cấp (thường do cập nhật tự động) nhưng module kernel cũ vẫn đang được nạp, nên thư viện user-mode và module kernel không khớp nhau. Không gì trong môi trường của bạn sửa được lỗi này; máy cần khởi động lại (hoặc quản trị viên nạp lại module).

**`CUDA error: no kernel image is available for execution on the device`.** File nhị phân không chứa code cho compute capability của GPU này: một bản PyTorch cũ trên GPU mới, một bản build CUDA 13 trên GPU cũ như V100, hoặc một extension tự viết được biên dịch cho card khác. Hãy cài một bản build PyTorch mà `torch.cuda.get_arch_list()` có card của bạn, hoặc build lại extension cho card đó, ví dụ `TORCH_CUDA_ARCH_LIST="8.0;8.6;9.0" pip install --no-build-isolation .` để có code cho A100, A6000 và H100.

**`ImportError: libcudart.so.11.0: cannot open shared object file`.** Một package đã biên dịch cần một thư viện CUDA runtime ở phiên bản chưa được cài, hoặc không nằm trên đường dẫn tìm thư viện. Thường là package đó được build cho bản CUDA khác với PyTorch của bạn; hãy cài biến thể build cho đúng bản CUDA của bạn. Để xem một file đã biên dịch cần những thư viện nào và thiếu những cái nào:

```bash
ldd path/to/extension.so | grep "not found"
```

**`undefined symbol: ...` khi import một extension** (flash-attn, xformers, một op tự viết). Extension được biên dịch với một phiên bản PyTorch khác với bản đang cài. Hãy cài lại nó sau khi cài PyTorch, đúng các phiên bản mà tài liệu của nó liệt kê.

**`CUDA error: device-side assert triggered`.** Một phép kiểm tra bên trong kernel GPU bị thất bại, thường gặp nhất là chỉ số vượt phạm vi: một nhãn lớp ≥ số lớp trong cross-entropy, hoặc một token ID ≥ kích thước embedding. Vì kernel chạy bất đồng bộ, traceback của Python sẽ chỉ vào một dòng phía sau, vô can. Hãy chạy lại với `CUDA_LAUNCH_BLOCKING=1 python train.py` (mỗi kernel chờ kernel trước xong, chậm nhưng traceback giờ sẽ đúng), hoặc chạy cùng batch đó trên CPU để có thông báo lỗi dễ đọc. Sau một device-side assert, CUDA context đã hỏng; hãy khởi động lại tiến trình.

**Job nhiều GPU bị treo** ở phép collective đầu tiên (hoặc sau vài bước). Collective là một phép mà mọi tiến trình huấn luyện, gọi là các rank, phải cùng gọi, chẳng hạn phép all-reduce cộng gradient của chúng lại ([[Collective Communication]]). NCCL, thư viện thực hiện phép đó, đang chờ một rank không bao giờ tới, và PyTorch chỉ dừng job sau một khoảng timeout (mặc định 10 phút). Trước hết hãy bật log:

```bash
NCCL_DEBUG=INFO torchrun --nproc_per_node=4 train.py 2>&1 | tee nccl.log
```

Log cho thấy NCCL đã chọn kênh truyền nào (NVLink/P2P, bộ nhớ dùng chung, socket, InfiniBand; xem [[NVLink, PCIe and Interconnects]]) và nó dừng ở đâu. Các nguyên nhân thường gặp:

- Một rank bỏ qua một phép collective mà các rank khác đã gọi, vì có nhánh code phụ thuộc vào rank. Ví dụ, chỉ rank 0 chạy đánh giá và gọi một all-reduce. `TORCH_DISTRIBUTED_DEBUG=DETAIL` khiến PyTorch kiểm tra xem mọi rank có gọi cùng các phép collective hay không.
- Việc chép trực tiếp giữa các GPU (peer-to-peer) bị lỗi, như trên một số máy workstation PCIe. Hãy thử với `NCCL_P2P_DISABLE=1`, biến này tắt cách chép đó.
- Với job nhiều node, NCCL chọn sai card mạng. Hãy chỉ định card đúng bằng `NCCL_SOCKET_IFNAME=eth0`, dùng tên mà `ip addr` hiện ra.
- Với job nhiều node, một tường lửa chặn lưu lượng giữa các node.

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
| `uv lock` | ghi lock file của mọi dependency đã giải |
| `docker run --rm --gpus all IMAGE nvidia-smi` | kiểm tra container có truy cập được GPU không |
| `apptainer exec --nv image.sif python train.py` | chạy trong container trên cluster, có GPU |
| `module load cuda/12.1` | nạp một CUDA toolkit do cluster cung cấp |
| `CUDA_LAUNCH_BLOCKING=1 python train.py` | tìm đúng dòng gây ra lỗi CUDA |
| `NCCL_DEBUG=INFO` | bắt NCCL giải thích cách nó thiết lập và nó treo ở đâu |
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

`CUDA_LAUNCH_BLOCKING=1 python train.py`. Các kernel chạy bất đồng bộ nên lỗi chỉ lộ ra ở một lệnh gọi sau đó; với biến này, mỗi kernel chờ kernel trước chạy xong và traceback sẽ đúng. Nguyên nhân thường gặp là chỉ số vượt phạm vi, chẳng hạn một nhãn ≥ số lớp.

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

(a) Với bản 2.5.1, phiên bản dùng trong các ví dụ của bài này: wheel torch nặng 906 MB, còn CUDA runtime và các thư viện mà nó phụ thuộc, dưới dạng các package <code>nvidia-\*</code> riêng, cộng thêm 1.88 GB, nhiều nhất là cuDNN (665 MB) và cuBLAS (363 MB); tính cả trình biên dịch Triton thì tổng là 3.00 GB. Đây chính là các lớp màu xanh lá trong Hình 1, và không lớp nào cần CUDA toolkit trên máy. Bản build mặc định trên PyPI của 2.5.1 đóng gói kèm CUDA 12.4; bản build <code>+cu121</code> trong các ví dụ ở trên lấy từ package index riêng của PyTorch và đóng gói kèm CUDA 12.1.

(b) Cùng cách tra cứu cho mọi bản phát hành 2.y.0. Một môi trường mới tốn 2.3 GB với bản 2.0 (CUDA 11.7) và 3.9 đến 4.1 GB với các bản build CUDA 12.8 của 2.8 đến 2.10, rồi còn 2.7 GB khi 2.11 chuyển sang CUDA 13.0, và 3.0 GB với 2.15. Với mỗi dự án một môi trường, con số này nhân lên theo số dự án; đó là một lý do để đặt cache và môi trường trên ổ đĩa lớn và xóa những môi trường cũ.

</div>
