---
title: Containers and Docker
subtitle: "Container và Docker"
updated: 2027-01-02
order: 6
tags: [gpu-server, containers]
aliases: [Container, Docker, Docker Image, Dockerfile, Apptainer, Singularity]
---
> **Vì sao quan trọng?** Một môi trường Python ghi cố định phiên bản các package Python của bạn, nhưng không ghi cố định những thứ khác mà chương trình cần: các thư viện của hệ điều hành và những chương trình như `git`. Vì thế cùng một đoạn code có thể chạy được trên máy trạm của bạn mà lại lỗi trên server. *Image* là một gói chứa tất cả những thứ đó: các file của một hệ thống Linux nhỏ, Python, các thư viện CUDA, các package và code của bạn. *Container* là một chương trình chạy từ một image như vậy, và nó thấy cùng những file đó dù chạy trên máy trạm của bạn, trên một máy cloud đi thuê hay trên cluster. Bài này chỉ cách build một image và chạy nó trên GPU, và cách tránh những rắc rối thường gặp: image nặng 20 GB, build lại quá chậm, checkpoint không xóa được vì thuộc về root, và GPU mà container không nhìn thấy.

**Cần biết trước:** [[CUDA, Drivers and Python Environments]] · [[Processes and Resources]] · [[Users, Permissions and Scripts]] · [[Job Schedulers and Slurm]]<br>**Đọc tiếp:** [[Inference Serving]] · [[Experiments and Statistics]] · [[Git on the Command Line]]
{: .nb-path}

## Container là gì {#what-a-container-is}

Một **container** là một tiến trình (process) Linux bình thường (hoặc một nhóm tiến trình) mà kernel, phần lõi của hệ điều hành, giữ tách biệt với các tiến trình khác. Hai tính năng của kernel làm việc này:

- **Namespace** cho tiến trình một góc nhìn riêng về hệ thống: cây file riêng (mount namespace), dãy số tiến trình riêng, trong đó chương trình của bạn là tiến trình đầu tiên, PID 1 (PID namespace), tên máy (hostname) riêng, kết nối mạng riêng và, nếu muốn, cả user ID riêng.
- **Control group** (cgroup) giới hạn những gì nó được dùng: bao nhiêu nhân CPU, bao nhiêu bộ nhớ, và những thiết bị nào, chẳng hạn GPU.

Hệ thống file mà tiến trình nhìn thấy đến từ một **image**: một cây thư mục được đóng gói, chứa phần *userland* của Ubuntu hoặc một bản Linux khác (mọi thứ trừ kernel: shell, các lệnh như `ls`, các thư viện hệ thống), Python, các thư viện CUDA runtime, các package và code của bạn. Bên trong container, `ls /` cho thấy cây thư mục đó, chứ không phải cây thư mục của máy **host**, tức máy mà container đang chạy trên đó.

Nhìn từ máy host, container vẫn chỉ là một tiến trình. `ps aux` trên host liệt kê nó (với một PID khác), `nvidia-smi` cho thấy bộ nhớ GPU nó dùng, và `docker stop` dừng nó bằng hai tín hiệu đã gặp trong [[Processes and Resources]]: trước hết là SIGTERM, yêu cầu nó dừng lại, và sau 10 giây là SIGKILL, buộc nó phải kết thúc. Không có phần cứng nào bị giả lập bằng phần mềm và không có hệ điều hành nào phải khởi động. Vì thế code bên trong chạy nhanh gần như ở bên ngoài, và một container khởi động trong khoảng một giây.

### Không phải máy ảo {#not-a-virtual-machine}

**Máy ảo** (virtual machine, VM) là một ý tưởng khác. Một chương trình gọi là hypervisor giả lập phần cứng của cả một máy tính, và trên phần cứng ảo này mỗi VM khởi động một hệ điều hành đầy đủ của riêng nó, kể cả kernel. Hình 1 đặt hai cách này cạnh nhau.

<figure class="nb-fig">
<svg viewBox="0 0 640 306" width="640" role="img" aria-label="Mỗi máy ảo chạy kernel khách riêng trên một hypervisor; các container là những tiến trình bị cô lập dùng chung kernel của máy host">
<text class="tb tc" x="160" y="20">Máy ảo</text>
<text class="ts tc" x="160" y="40">phần cứng ảo, mỗi VM một OS đầy đủ</text>
<text class="tb tc" x="480" y="20">Container</text>
<text class="ts tc" x="480" y="40">tiến trình cô lập: namespace + cgroup</text>
<rect class="cm dash" x="20" y="64" width="135" height="142" rx="4"/>
<text class="ts tc" x="87.5" y="80">VM 1</text>
<rect class="f3" fill-opacity="0.25" x="28" y="90" width="119" height="32" rx="4"/>
<text class="t tc" x="87.5" y="110">Ứng dụng</text>
<rect class="f3" fill-opacity="0.25" x="28" y="128" width="119" height="32" rx="4"/>
<text class="t tc" x="87.5" y="148">Thư viện, Python</text>
<rect class="f1" fill-opacity="0.25" x="28" y="166" width="119" height="32" rx="4"/>
<text class="t tc" x="87.5" y="186">Kernel khách</text>
<rect class="cm dash" x="165" y="64" width="135" height="142" rx="4"/>
<text class="ts tc" x="232.5" y="80">VM 2</text>
<rect class="f3" fill-opacity="0.25" x="173" y="90" width="119" height="32" rx="4"/>
<text class="t tc" x="232.5" y="110">Ứng dụng</text>
<rect class="f3" fill-opacity="0.25" x="173" y="128" width="119" height="32" rx="4"/>
<text class="t tc" x="232.5" y="148">Thư viện, Python</text>
<rect class="f1" fill-opacity="0.25" x="173" y="166" width="119" height="32" rx="4"/>
<text class="t tc" x="232.5" y="186">Kernel khách</text>
<rect class="f2" fill-opacity="0.25" x="20" y="212" width="280" height="32" rx="4"/>
<text class="t tc" x="160" y="232">Kernel của host + hypervisor</text>
<rect class="fm" x="20" y="250" width="280" height="32" rx="4"/>
<text class="t tc" x="160" y="270">Phần cứng: CPU, RAM, GPU</text>
<rect class="cm dash" x="340" y="104" width="135" height="102" rx="4"/>
<text class="ts tc" x="407.5" y="120">container 1</text>
<rect class="f3" fill-opacity="0.25" x="348" y="128" width="119" height="32" rx="4"/>
<text class="t tc" x="407.5" y="148">Ứng dụng</text>
<rect class="f3" fill-opacity="0.25" x="348" y="166" width="119" height="32" rx="4"/>
<text class="t tc" x="407.5" y="186">Thư viện, Python</text>
<rect class="cm dash" x="485" y="104" width="135" height="102" rx="4"/>
<text class="ts tc" x="552.5" y="120">container 2</text>
<rect class="f3" fill-opacity="0.25" x="493" y="128" width="119" height="32" rx="4"/>
<text class="t tc" x="552.5" y="148">Ứng dụng</text>
<rect class="f3" fill-opacity="0.25" x="493" y="166" width="119" height="32" rx="4"/>
<text class="t tc" x="552.5" y="186">Thư viện, Python</text>
<rect class="f2" fill-opacity="0.25" x="340" y="212" width="280" height="32" rx="4"/>
<text class="t tc" x="480" y="232">Kernel Linux của host + driver GPU</text>
<rect class="fm" x="340" y="250" width="280" height="32" rx="4"/>
<text class="t tc" x="480" y="270">Phần cứng: CPU, RAM, GPU</text>
<text class="ts tc" x="160" y="300">mỗi VM khởi động kernel riêng</text>
<text class="ts tc" x="480" y="300">mọi container dùng chung kernel của host</text>
</svg>
<figcaption>Hình 1. Máy ảo và container. Một VM mang theo cả một hệ điều hành, kể cả kernel, chạy trên phần cứng ảo. Một container chỉ mang phần userland (thư viện, Python, code của bạn) và chạy như một tiến trình bị cô lập trên kernel của máy host. Với GPU, điều này có nghĩa là mọi container đều dùng kernel driver của máy host.</figcaption>
</figure>

Việc dùng chung kernel có ba hệ quả:

- **Chỉ Linux, cùng một kernel.** Một container Linux chạy trên kernel Linux. macOS và Windows có kernel khác, nên ở đó Docker Desktop khởi động một máy ảo Linux nhỏ và chạy các container bên trong nó.
- **Cô lập yếu hơn máy ảo.** Mọi container dùng cùng một kernel, nên một lỗi trong kernel có thể cho phép một tiến trình thoát khỏi container của nó và chạm tới máy host. Đừng chỉ dựa vào container để chạy những đoạn code mà bạn không tin tưởng.
- **Driver GPU đến từ máy host.** Image có thể mang theo CUDA runtime, nhưng không mang được kernel driver, vì driver này là một phần của kernel đang chạy. Đó là lý do driver của host phải đủ mới so với image (xem [GPU trong container](#gpus-in-containers)).

## Image và container {#images-and-containers}

Hai từ này rất dễ bị lẫn:

- Một **image** là một tập file chỉ đọc, dùng để khởi động các container. Nó gồm các **layer**, sẽ giải thích ở dưới, và một ít thiết lập, gọi là metadata (biến môi trường, thư mục làm việc, lệnh mặc định). Nó có một cái tên và, sau dấu hai chấm, một **tag** cho biết đó là phiên bản nào. Trong `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`, tag ghi phiên bản của PyTorch, CUDA và cuDNN. Image được lưu trong một **registry**, một server để bạn tải chúng về (gọi là "pull"). Ví dụ như Docker Hub, NGC của NVIDIA tại `nvcr.io`, `ghcr.io` của GitHub, hoặc registry riêng của cơ quan bạn.
- Một **container** là một phiên bản đang chạy (hoặc đã dừng) của một image: các layer của image, một **layer ghi được** (writable layer) mỏng ở trên cùng, và một tiến trình. Mười container có thể chạy cùng lúc từ một image; mỗi container có layer ghi được riêng.

Nói theo Python, image giống như một class, còn container giống như một object tạo ra từ class đó. Bạn cũng có thể đưa một thư mục của host vào container, việc này gọi là *mount*. Mọi thứ container ghi ra ngoài các thư mục được mount như vậy đều nằm trong layer ghi được của nó và biến mất khi container bị xóa. Nhờ đó mỗi container mới đều bắt đầu từ cùng một trạng thái sạch. Nhưng một checkpoint ghi ở đó cũng biến mất theo, và vì thế [dữ liệu và checkpoint](#bind-mounts-and-volumes) phải nằm trong các thư mục được mount.

### Layer và build cache {#layers-and-the-build-cache}

Một image được build từ một file văn bản chứa các lệnh, gọi là **Dockerfile**. Nó bắt đầu từ một image có sẵn, gọi là **base image**. Mỗi lệnh làm thay đổi file (`RUN` chạy một câu lệnh, `COPY` và `ADD` chép file vào) tạo ra một layer mới, chỉ ghi lại phần khác biệt so với layer bên dưới. Mỗi layer được nhận diện bằng *hash* của nội dung, một mã ngắn tính từ toàn bộ các byte của nó, nên các layer giống nhau có hash giống nhau. Vì thế hai image build trên cùng một base dùng chung các layer của base đó: chúng chỉ được tải về và lưu một lần.

Hình 2 cho thấy các layer của image sẽ được build trong mục tiếp theo. Ba layer dưới cùng đến từ base image; kích thước của chúng là con số mà Docker Hub ghi cho `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`.

<figure class="nb-fig">
<svg viewBox="0 0 640 316" width="640" role="img" aria-label="Các layer của image một dự án: ba layer của base image, bốn layer từ Dockerfile của dự án và một layer ghi được của container ở trên cùng">
<rect class="cm dash" x="110" y="30" width="330" height="30" rx="4"/>
<text class="t" x="120" y="50">Layer ghi được của container</text>
<text class="ts" x="450" y="49">bị xóa cùng container</text>
<rect class="f3" fill-opacity="0.25" x="110" y="64" width="330" height="30" rx="4"/>
<text class="t" x="120" y="84">COPY . .   (code của bạn)</text>
<text class="ts" x="450" y="83">build lại khi code thay đổi</text>
<rect class="f3" fill-opacity="0.25" x="110" y="98" width="330" height="30" rx="4"/>
<text class="t" x="120" y="118">RUN pip install -r requirements.txt</text>
<text class="ts" x="450" y="117">cache tới khi requirements đổi</text>
<rect class="f3" fill-opacity="0.25" x="110" y="132" width="330" height="30" rx="4"/>
<text class="t" x="120" y="152">COPY requirements.txt .</text>
<text class="ts" x="450" y="151">khóa theo checksum của file</text>
<rect class="f3" fill-opacity="0.25" x="110" y="166" width="330" height="30" rx="4"/>
<text class="t" x="120" y="186">RUN apt-get install git</text>
<text class="ts" x="450" y="185">dùng cache trừ khi dòng này đổi</text>
<rect class="f1" fill-opacity="0.25" x="110" y="208" width="330" height="30" rx="4"/>
<text class="t" x="120" y="228">/opt/conda: Python, PyTorch, thư viện CUDA</text>
<text class="ts" x="450" y="227">3,300 MB đã nén</text>
<rect class="f1" fill-opacity="0.25" x="110" y="242" width="330" height="30" rx="4"/>
<text class="t" x="120" y="262">các gói apt của base image</text>
<text class="ts" x="450" y="261">7 MB</text>
<rect class="f1" fill-opacity="0.25" x="110" y="276" width="330" height="30" rx="4"/>
<text class="t" x="120" y="296">Ubuntu 22.04 gốc</text>
<text class="ts" x="450" y="295">30 MB</text>
<line class="ax" x1="100" y1="64" x2="100" y2="196"/>
<line class="ax" x1="100" y1="208" x2="100" y2="306"/>
<text class="tb" x="92" y="126" text-anchor="end">Dockerfile</text>
<text class="tb" x="92" y="142" text-anchor="end">của bạn</text>
<text class="tb" x="92" y="254" text-anchor="end">base</text>
<text class="tb" x="92" y="270" text-anchor="end">image</text>
</svg>
<figcaption>Hình 2. Một image là một chồng các layer chỉ đọc; một container đang chạy thêm một layer ghi được lên trên cùng. Các lệnh metadata (<code>ENV</code>, <code>WORKDIR</code>, <code>CMD</code>) không thêm file nào nên không được vẽ. Các layer của base image chỉ tải về một lần và được dùng chung bởi mọi image build <code>FROM</code> nó. Một layer thay đổi sẽ buộc mọi layer phía trên nó phải build lại, nên các layer hay thay đổi nhất phải nằm trên cùng.
<span class="nb-credit">Dữ liệu: danh sách layer và kích thước đã nén của <code>pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime</code> (linux/amd64) từ Docker Hub API, lấy ngày 8 tháng 12 năm 2026. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

Khi bạn build lại, Docker đi qua Dockerfile từ trên xuống và dùng lại (đánh dấu `CACHED`) mỗi layer có lệnh và đầu vào không đổi. Với `COPY`, nó so sánh checksum của các file được chép, một hash thay đổi khi bất kỳ file nào thay đổi; với `RUN`, nó chỉ so sánh nội dung câu lệnh. Tại bước **đầu tiên** có khác biệt, cache dừng lại: bước đó và mọi bước sau nó đều chạy lại, kể cả khi chúng không đổi.

Thiết kế theo layer dẫn tới hai hệ quả. Thứ nhất, **thứ tự rất quan trọng**: đặt những bước chậm và ít thay đổi (gói hệ thống, `pip install`) trước những bước nhanh và hay thay đổi (code của bạn). Thứ hai, **xóa một file ở layer sau không làm image nhỏ đi**: file đó vẫn nằm ở layer bên dưới, chỉ bị che đi. Vì vậy hãy xóa các file tạm ngay trong *cùng* lệnh `RUN` đã tạo ra chúng.

**Tính tay.** Lấy Dockerfile của mục tiếp theo, theo thứ tự của Hình 2, và giả sử `pip install` mất 6 phút, mọi bước khác chỉ vài giây.

1. Bạn sửa `train.py`. Các bước cho tới `RUN pip install` đều dùng cache, vì cả nội dung lệnh lẫn `requirements.txt` đều không đổi. Chỉ `COPY . .` chạy lại: build mất vài giây.
2. Bạn thêm `einops` vào `requirements.txt`. Checksum của `COPY requirements.txt .` thay đổi, nên bước đó, `pip install` và `COPY . .` đều chạy lại: 6 phút.
3. Bây giờ giả sử Dockerfile làm `COPY . .` *trước* `pip install`. Mỗi lần sửa code đều làm đổi checksum của các file được chép, cache dừng lại ở bước đó, và `pip install` chạy lại. Mười lần sửa nhỏ trong một ngày tốn 10 × 6 = 60 phút chờ đợi, cho một image có cùng nội dung.

## Một Dockerfile cho dự án PyTorch {#a-dockerfile-for-a-pytorch-project}

Một thư mục dự án có `train.py`, `configs/` và `requirements.txt` chỉ cần vài dòng. Hãy bắt đầu từ một image đã có sẵn PyTorch và các thư viện CUDA, để bạn không phải tự cài khoảng 3 GB package:

```dockerfile
# Base image: Ubuntu 22.04, Python, PyTorch 2.5.1 và các thư viện CUDA 12.4 runtime
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

# In output của Python ngay lập tức để docker logs thấy được
ENV PYTHONUNBUFFERED=1

# Gói hệ thống trong một RUN; danh sách gói của apt được xóa ngay trong cùng layer
RUN apt-get update \
 && apt-get install -y --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Dependency trước code, để layer chậm này vẫn dùng cache khi code thay đổi
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bản thân code, đặt cuối cùng
COPY . .

CMD ["python", "train.py", "--config", "configs/base.yaml"]
```

Từng dòng một:

- `FROM` chọn base image, với một tag phiên bản chính xác. Bản `-runtime` có các thư viện CUDA cần để chạy PyTorch; bản `-devel` có thêm trình biên dịch CUDA `nvcc` và các file mà nó cần. Bạn chỉ cần bản này khi có package chứa code CUDA phải biên dịch lúc cài đặt. Trên Docker Hub, bản này nặng 7.4 GB đã nén, còn bản `-runtime` nặng 3.3 GB. Các image NGC của NVIDIA (`nvcr.io/nvidia/pytorch:YY.MM-py3`, lấy năm và tháng làm phiên bản) và các image CUDA thuần (`nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04`, trên đó bạn tự cài PyTorch) là những lựa chọn thay thế phổ biến.
- `ENV` đặt một biến môi trường cho quá trình build và cho mọi container. Khi không ghi ra terminal, Python gom output trong bộ nhớ trước (bộ đệm, buffer) và chỉ ghi ra khi bộ đệm đầy. Vì thế nếu thiếu `PYTHONUNBUFFERED=1`, các dòng log của bạn có thể xuất hiện trễ vài phút.
- `RUN` chạy một lệnh shell trong lúc build. `apt-get update` tải về danh sách các gói có sẵn, thứ không ai cần nữa sau khi cài xong. Việc tải, cài đặt và xóa danh sách tạo thành một lệnh, do đó là một layer, nên các danh sách này không bị lưu trong image.
- `WORKDIR` đặt (và tạo) thư mục mà các lệnh tiếp theo và tiến trình của container bắt đầu chạy trong đó.
- `COPY src dest` chép file từ **build context** (thư mục bạn đưa cho `docker build`) vào image. Trong `COPY . .`, dấu chấm thứ nhất là toàn bộ build context, dấu chấm thứ hai là thư mục hiện tại trong image, ở đây là `/workspace`.
- `--no-cache-dir` bảo pip đừng giữ lại các package đã tải về, vì chúng chỉ làm layer lớn thêm.
- `CMD` là lệnh mặc định khi container khởi động. Mọi lệnh bạn đưa cho `docker run` sẽ thay thế nó. Dạng danh sách (`["python", ...]`) chạy Python trực tiếp làm PID 1, nên Python nhận được tín hiệu mà `docker stop` gửi.

`docker stop` trước hết gửi SIGTERM, và sau 10 giây thì kill container. Trong 10 giây đó `train.py` làm gì là tùy nó có hàm xử lý SIGTERM hay không, tức một hàm trong chương trình của bạn được chạy khi tín hiệu tới. Bình thường SIGTERM kết thúc một chương trình không có hàm xử lý, nhưng với PID 1 thì trong trường hợp này Linux bỏ qua tín hiệu:

- Nếu không có hàm xử lý, chương trình cứ chạy tiếp cho tới khi bị kill. Nếu bạn khởi động container bằng `docker run --init`, một chương trình phụ nhỏ sẽ làm PID 1 và chuyển tín hiệu tới chương trình của bạn. Khi đó chương trình của bạn không còn là PID 1, nên nó dừng ngay dù không có hàm xử lý.
- Nếu có hàm xử lý, `train.py` có thể lưu checkpoint trước khi thoát (bài [[Processes and Resources]] có sẵn đoạn code). Nếu việc lưu mất hơn 10 giây, hãy cho nó thêm thời gian: `docker stop -t 300 NAME`.

Đừng đưa `torch` vào `requirements.txt`: base image đã có sẵn một bản build CUDA của nó. Một dòng `torch` không kèm phiên bản thì không thay đổi gì, nhưng một dòng ghi phiên bản khác như `torch==2.6.0` khiến pip thay bản build đó bằng bản trên PyPI, nguồn package mặc định của pip. Dòng như vậy rất dễ lọt vào khi bạn chép output của `pip freeze`, lệnh liệt kê mọi package của một môi trường kèm phiên bản. Comment trong Dockerfile phải nằm trên dòng riêng; một dấu `#` đặt sau một lệnh sẽ được truyền cho lệnh đó như một tham số.

Bên cạnh Dockerfile, hãy đặt một file `.dockerignore`. File này liệt kê những gì Docker phải bỏ ra ngoài build context. `COPY . .` chép mọi thứ trong build context, nên nếu thiếu file này, một thư mục `data/` 50 GB sẽ nằm gọn trong image của bạn:

```text
.git
data/
runs/
checkpoints/
**/*.pt
**/__pycache__
.env
```

`**/` nghĩa là "trong mọi thư mục con". Khác với `.gitignore`, một pattern không có nó chỉ khớp ở ngay thư mục gốc của build context: nếu chỉ viết `*.pt` thì file `models/old.pt` vẫn bị chép vào image.

## Build và chạy {#building-and-running}

```bash
docker build -t proj:v1 .        # build từ Dockerfile trong . và đặt tên image là proj:v1
docker images proj               # liệt kê các image cục bộ tên proj, kèm kích thước
docker history proj:v1           # các layer, lệnh đã tạo ra mỗi layer, và kích thước của nó
```

Hãy chọn một tag cho biết image chứa code nào, như một số phiên bản hay Git commit. `docker build -t proj:$(git rev-parse --short HEAD) .` lấy ID ngắn của commit hiện tại làm tag. Nhờ vậy sau này bạn tìm lại được đúng image đã tạo ra một kết quả.

Lệnh đầu tiên dưới đây thử xem PyTorch trong container có thấy các GPU không. Lệnh cuối khởi động một lần huấn luyện thật chạy nền, trên GPU 0:

```bash
docker run --rm --gpus all proj:v1 \
    python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"

mkdir -p runs   # nếu chưa có, Docker sẽ tự tạo và nó thuộc về root
docker run -d --name exp42 --gpus '"device=0"' --shm-size=16g \
    -v /data/cifar10:/data:ro \
    -v "$PWD/runs:/workspace/runs" \
    proj:v1 python train.py --data /data --out runs/exp42
```

- `--rm` xóa container khi nó kết thúc; `-d` (detach) chạy nó ở chế độ nền; `--name` đặt tên cho nó thay vì một tên ngẫu nhiên; `-it` (không dùng ở đây) gắn terminal của bạn vào để có một shell tương tác.
- `--gpus` cho biết container được dùng những GPU nào ([ở dưới](#gpus-in-containers)).
- `--shm-size=16g` đặt kích thước của vùng bộ nhớ chia sẻ, nơi các worker của DataLoader chuyển batch cho tiến trình huấn luyện. Mức mặc định của Docker là 64 MB. Chỉ một batch gồm 256 ảnh, mỗi ảnh 3 × 224 × 224 số, mỗi số 4 byte, đã là 154 MB, và khi hết chỗ, việc nạp dữ liệu bị crash với lỗi "bus error".
- `-v host:container` mount một đường dẫn của host vào container (mục tiếp theo). Ở đây chương trình thấy tập dữ liệu `/data/cifar10` của host tại `/data`.
- Các từ đứng sau tên image, `python train.py ...`, sẽ thay thế `CMD`.

Sau đó bạn theo dõi và dừng nó bằng các lệnh sau:

```bash
docker ps                        # các container đang chạy (thêm -a để thấy cả container đã dừng)
docker logs -f exp42             # theo dõi stdout và stderr của nó, giống tail -f
docker exec -it exp42 bash       # mở một shell thứ hai bên trong container đang chạy
docker stop exp42                # SIGTERM, rồi SIGKILL sau 10 giây
docker rm exp42                  # xóa container đã dừng cùng layer ghi được của nó
```

Một container đã dừng mà không được khởi động với `--rm` vẫn giữ layer ghi được cho tới khi bạn `docker rm`, nên bạn vẫn chép ra được một file nó ghi ngoài mount, bằng `docker cp exp42:/workspace/out.pt .`.

## Bind mount và volume {#bind-mounts-and-volumes}

Tập dữ liệu không nên nằm trong image: chúng lớn, và giấy phép của chúng có thể không cho bạn phát tán kèm theo image. Output thì phải còn lại khi container đã mất. Vì thế cả hai đều được để bên ngoài container rồi mount vào:

- Một **bind mount**, `-v /host/path:/container/path`, làm một thư mục của host xuất hiện bên trong container. Container đọc và ghi trực tiếp lên các file thật của host. Với tập dữ liệu, hãy thêm `:ro` (read-only, chỉ đọc), để một bug trong chương trình không thể xóa hay sửa dữ liệu của bạn. Hãy dùng đường dẫn tuyệt đối trên host; dạng dài hơn `--mount type=bind,source=...,target=...` làm điều tương tự, nhưng nếu thư mục trên host không tồn tại, chẳng hạn do gõ nhầm, nó dừng lại và báo lỗi. `-v` thì lại tạo ra một thư mục rỗng.
- Một **named volume**, `-v hfcache:/cache`, là vùng lưu trữ do chính Docker quản lý (trong `/var/lib/docker/volumes` trên host). Ở đây volume có tên `hfcache` và xuất hiện trong container tại `/cache`. Nó vẫn còn khi container bị xóa. Nó hợp với những file như trọng số mô hình đã tải về, thứ mà mọi container mới đều dùng lại được và bạn hiếm khi cần xem từ phía host.

Một cách chia điển hình: tập dữ liệu là bind mount chỉ đọc, output của các lần chạy (checkpoint, log, metric) là bind mount ghi được vào thư mục dự án của bạn, còn cache là một named volume hoặc một bind mount trên một ổ đĩa lớn.

### User ID và quyền sở hữu file {#user-ids-and-file-ownership}

Linux kiểm tra quyền theo số của người dùng, tức UID, chứ không theo tên ([[Users, Permissions and Scripts]]). Trừ khi image quy định khác, tiến trình trong một container Docker chạy với quyền **root, UID 0**. Vì thế các file nó ghi vào một bind mount cũng thuộc về UID 0 trên host, và nếu không có `sudo`, bạn không thể xóa chính checkpoint của mình.

Cách sửa thông thường là chạy container với số người dùng (UID) và số nhóm (GID) của chính bạn, do `id -u` và `id -g` in ra:

```bash
mkdir -p runs   # phải có sẵn và thuộc về bạn, nếu không container không ghi được vào đó
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
    -e HOME=/workspace/runs \
    -v "$PWD/runs:/workspace/runs" \
    proj:v1 python train.py --out runs/exp43
```

Giờ thì các file trên host thuộc về bạn. UID của bạn thường không có trong `/etc/passwd` của image, file liệt kê các người dùng. Vì thế shell trong container có thể hiện "I have no name!", và không có thư mục home nào mà bạn ghi được. pip và các thư viện khác lại lưu các file tải về ở đó. Do đó `-e HOME=/workspace/runs` đặt thư mục home vào một thư mục được mount. Cách còn lại là tạo trong Dockerfile một user có UID của bạn và chuyển sang user đó bằng `USER`. Khi đó image chỉ hợp với người có đúng UID này.

## GPU trong container {#gpus-in-containers}

Mặc định một container không thấy GPU nào. **NVIDIA Container Toolkit**, do admin cài một lần trên host, nối hai bên lại: khi một container khởi động với `--gpus`, nó thêm vào container các file mà chương trình dùng để truy cập GPU (`/dev/nvidia0`, ...). Nó cũng mount vào đó `libcuda.so` của host, phần driver mà các chương trình gọi tới, cùng các công cụ như `nvidia-smi`.

```bash
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi   # mọi GPU
docker run --rm --gpus 2 proj:v1 nvidia-smi                                 # luôn là GPU 0 và 1, dù đang bận hay không
docker run --rm --gpus '"device=2,3"' proj:v1 nvidia-smi                    # chỉ GPU 2 và 3
```

Dấu nháy kép nằm trong dấu nháy đơn ở dòng cuối là bắt buộc vì có dấu phẩy: thiếu nó, Docker sẽ hiểu `3` là một tùy chọn riêng. Bên trong container đó, hai GPU được đánh số 0 và 1, nên code dùng `cuda:0` và `cuda:1` bất kể số thứ tự của chúng trên host.

Image mang theo CUDA runtime và các thư viện (cuBLAS cho phép nhân ma trận, cuDNN cho các tầng của mạng nơ-ron, NCCL cho việc truyền dữ liệu giữa các GPU), nhưng driver là của host. Vì vậy quy tắc trong [[CUDA, Drivers and Python Environments]] vẫn đúng: **driver của host phải đủ mới so với phiên bản CUDA bên trong image**. Hai ví dụ:

- Một image có CUDA 12.4 chạy được trên host có `nvidia-smi` báo 12.4 hoặc mới hơn. Nó thường cũng chạy được trên host báo 12.2, vì cùng phiên bản chính.
- Một image có CUDA 13 không chạy được trên cả hai driver CUDA 12 này: nó cần driver 580 trở lên. (Trên GPU trung tâm dữ liệu, gói `cuda-compat`, có sẵn trong các image `nvidia/cuda`, có thể gỡ giới hạn này.)

Khi driver quá cũ, bạn thấy gì là tùy phiên bản của Docker và của toolkit NVIDIA:

- Với Docker hoặc toolkit đời cũ, image build trên `nvidia/cuda` có thể từ chối khởi động, ví dụ trên một card GeForce (GPU dành cho người dùng phổ thông), kèm một thông báo như `unsatisfied condition: cuda>=13.0`.
- Với Docker từ 29.2 và toolkit từ 1.18, bước kiểm tra này thường bị bỏ qua. Container vẫn khởi động như các image khác, rồi mới lỗi khi PyTorch chạm vào GPU lần đầu, kèm cảnh báo rằng driver quá cũ.

Cách sửa giống nhau cho cả hai trường hợp: dùng một image có CUDA cũ hơn (ví dụ một tag `cuda12.6`) hoặc nâng cấp driver trên host. Cài driver vào trong image không giúp được gì.

## Apptainer trên cluster dùng chung {#apptainer-on-shared-clusters}

Docker có một vấn đề trên máy dùng chung. Lệnh `docker` chỉ chuyển yêu cầu của bạn tới Docker daemon, một chương trình luôn chạy nền với quyền root. Bất kỳ ai được dùng nó (thành viên của nhóm `docker`) đều có thể khởi động một container mount toàn bộ ổ đĩa của host, `/`, rồi sửa bất kỳ file nào với quyền root. Vì vậy ai được dùng Docker thì có quyền như root, và phần lớn cluster không cung cấp nó.

**Apptainer** (đến cuối năm 2021 còn có tên Singularity; vài cluster vẫn còn lệnh cũ `singularity`) được thiết kế cho tình huống này. Nó không có daemon root, chạy container dưới tên **chính bạn**, với UID của bạn, và lưu một image thành một file `.sif` chỉ đọc duy nhất. Nó đọc trực tiếp các image Docker:

```bash
apptainer pull proj.sif docker://pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime   # image Docker -> một file .sif
apptainer exec --nv proj.sif python -c "import torch; print(torch.cuda.is_available())"
apptainer exec --nv --bind /scratch/$USER/data:/data proj.sif python train.py --data /data
apptainer shell --nv proj.sif                                                    # một shell tương tác bên trong
```

Những điểm khác với Docker:

- `--nv` đóng vai trò của `--gpus`: nó gắn các thư viện NVIDIA của host và những GPU mà tiến trình được dùng vào container.
- Thư mục home, thư mục hiện tại và `/tmp` được mount tự động; các đường dẫn khác cần `--bind`. File bạn ghi ra thuộc về bạn, nên vấn đề checkpoint thuộc về root không xảy ra.
- Image là chỉ đọc. Bạn không thể `pip install` vào một container đang chạy; hãy sửa image.
- Mặc định các biến môi trường của host được truyền vào container. Với `CUDA_VISIBLE_DEVICES` thì đây đúng là điều bạn muốn, nhưng các biến khác có thể gây lỗi, như mô tả ngay sau đây.

Các lỗi này đến từ những package Python trên host. Nếu ở đó có đặt `PYTHONPATH`, danh sách các thư mục bổ sung mà Python tìm package, hoặc bạn có package trong `~/.local` (từ `pip install --user`), Python bên trong container có thể nạp chúng thay vì các package của image. Khi nghi ngờ điều này:

1. Chạy với `--cleanenv`, tùy chọn này bỏ gần hết các biến của host.
2. Đặt lại những biến cần giữ bằng tiền tố `APPTAINERENV_`. Ví dụ, `export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"` giữ lựa chọn GPU của bạn. Chỉ dùng dòng này khi biến đã được đặt trên host. Nếu chưa, dòng này gán cho biến một giá trị rỗng, và giá trị rỗng che mất mọi GPU.
3. Khiến Python bỏ qua `~/.local` bằng `export APPTAINERENV_PYTHONNOUSERSITE=1`.

Apptainer cũng build được image từ một loại Dockerfile của riêng nó, gọi là definition file (`apptainer build proj.sif proj.def`). Quá trình build cài các gói hệ thống, việc này thường cần quyền root. Khi không có quyền root, Apptainer dùng chế độ `--fakeroot`, trong đó quá trình build chỉ có vẻ như đang chạy với quyền root. Chế độ này thường cần user namespace (các user ID riêng đã nói ở đầu bài), và không phải cluster nào cũng cho phép. Nếu không được, hãy build bằng Docker trên một máy có Docker, lưu image ra file, chép sang cluster rồi chuyển đổi ở đó.

```bash
docker save proj:v1 -o proj-v1.tar                              # trên máy trạm của bạn
apptainer build proj-v1.sif docker-archive://proj-v1.tar         # trên cluster
```

Việc pull và chuyển đổi mất vài phút và tốn nhiều chỗ tạm; hãy đặt hai biến `APPTAINER_CACHEDIR` và `APPTAINER_TMPDIR` thành các thư mục trên một ổ đĩa lớn, để những file này không làm đầy thư mục home của bạn. Một số cluster, nhất là những cluster do NVIDIA dựng, dùng một chương trình khác là enroot, cùng với Pyxis, một phần mở rộng của Slurm. Ở đó bạn ghi tên image ngay trong lệnh của Slurm, `srun --container-image=...`.

### Dùng với Slurm {#with-slurm}

Bên trong một batch job ([[Job Schedulers and Slurm]]), bạn khởi động container bằng `apptainer exec`, như mọi lệnh khác. Job này xin một GPU, 8 nhân CPU và 32 GB RAM trong 12 giờ:

```bash
#!/bin/bash
#SBATCH --job-name=exp42
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

srun apptainer exec --nv \
    --bind /scratch/$USER/data:/data \
    $HOME/images/proj-v1.sif \
    python train.py --data /data --out runs/$SLURM_JOB_ID
```

Slurm giữ chỗ GPU và đặt `CUDA_VISIBLE_DEVICES`; Apptainer truyền biến đó vào, nên code thấy đúng những GPU mà job được cấp. Nếu giữ file `.sif` cùng với kết quả, sau này bạn chạy lại được đúng phần mềm đó, vì file này chứa tất cả, trừ driver.

## Những cái bẫy {#pitfalls}

- **Image khổng lồ.** Một image 20 GB mất nhiều phút để pull trên mỗi máy mới và làm đầy ổ đĩa. Hãy dùng base `-runtime` trừ khi bạn biên dịch code CUDA, loại dữ liệu và checkpoint ra bằng `.dockerignore`, dùng `--no-cache-dir` cho pip và xóa danh sách apt trong cùng `RUN`. Nếu chỉ cần trình biên dịch trong lúc build, hãy dùng multi-stage build. Một Dockerfile như vậy có hai dòng `FROM`: image thứ nhất biên dịch code, rồi `COPY --from=` chỉ chép kết quả sang image thứ hai, nên trình biên dịch không có trong image cuối. Chính image PyTorch cũng được build theo cách này, vì thế `/opt/conda` của nó là một layer duy nhất trong Hình 2.
- **Bí mật nằm trong image.** Mật khẩu và khóa truy cập không được nằm trong image, vì ai pull image cũng đọc được chúng. Một giá trị đặt bằng `ENV WANDB_API_KEY=...` (khóa của một dịch vụ theo dõi thí nghiệm) hay bằng `ARG`, một biến dùng lúc build, được lưu trong metadata của image, và `docker history` cho thấy nó. Một file khóa được chép vào rồi xóa ở layer sau vẫn còn trong layer trước. Thay vào đó, hãy truyền bí mật khi khởi động container: `-e WANDB_API_KEY` chép giá trị từ shell của bạn, còn `--env-file` đọc một file không nằm trong Git. Nếu chính quá trình build cần một bí mật, chẳng hạn mật khẩu của một server package riêng, hãy dùng `docker build --secret` cùng với `RUN --mount=type=secret`, cách này không lưu nó trong image.
- **Tag `latest`.** `FROM pytorch/pytorch:latest` nghĩa là sau mỗi bản phát hành mới bạn lại có một PyTorch khác, vì khi đó tag `latest` được chuyển sang image mới. Cùng một Dockerfile, tháng sau có thể build ra một image khác. Hãy ghi một tag chính xác. Để chắc chắn hoàn toàn, hãy ghi digest (`image@sha256:...`), tức hash của chính image, vì ngay cả một tag chính xác cũng có thể bị chuyển sang image khác. Cũng đừng gọi image của chính bạn là `latest`, vì cái tên này không cho biết bên trong là code nào.
- **Chạy với quyền root.** Khi đó các file trong dự án của bạn thuộc về root, và kẻ tấn công nào chiếm được chương trình sẽ là root bên trong container. Hãy dùng `--user` hoặc một dòng `USER`, và nhớ rằng thành viên của nhóm `docker` có quyền như root trên host.
- **Ghi ra ngoài mount.** Một checkpoint ghi vào `/workspace/ckpt.pt` trong khi chỉ `/workspace/runs` được mount sẽ mất khi dùng `--rm`, vì nó nằm trong layer ghi được. Hãy in đường dẫn output lúc khởi động và kiểm tra rằng nó nằm dưới một mount.
- **Dung lượng đĩa.** Image, container đã dừng và build cache nằm trong `/var/lib/docker`, thường là trên ổ hệ thống. (Nếu Docker được cài mới từ bản 29 trở đi, image và container lại nằm trong `/var/lib/containerd`.) `docker system df` cho biết chúng chiếm bao nhiêu. Trên server dùng chung, chỉ xóa những gì của bạn (`docker rm`, `docker rmi`). `docker builder prune` dọn build cache của mọi người dùng trên máy, khiến lần build sau của họ chậm hơn, còn `docker system prune` xóa cả container đã dừng của người khác.

## Tóm tắt nhanh {#cheat-sheet}

| lệnh | tác dụng |
|---|---|
| `docker build -t NAME:TAG .` | build một image từ `./Dockerfile` |
| `docker images` / `docker history IMAGE` | liệt kê image / xem các layer của một image |
| `docker run --rm -it IMAGE bash` | shell tương tác trong một container mới |
| `docker run -d --name N --gpus '"device=0"' IMAGE CMD` | chạy nền trên GPU 0 |
| `-v /host:/ctr:ro`, `--shm-size=16g`, `--user "$(id -u):$(id -g)"` | mount chỉ đọc, bộ nhớ chia sẻ cho DataLoader, UID của bạn |
| `docker ps -a` | container đang chạy và đã dừng |
| `docker logs -f N` | theo dõi output của một container |
| `docker exec -it N bash` | shell thứ hai trong một container đang chạy |
| `docker stop N` / `docker rm N` | dừng / xóa một container |
| `docker cp N:/path .` | chép một file ra khỏi container |
| `docker system df` | dung lượng image, container, cache đang chiếm |
| `apptainer pull X.sif docker://IMAGE` | chuyển image Docker thành file Apptainer |
| `apptainer exec --nv --bind /a:/b X.sif CMD` | chạy với GPU và một mount thêm |
| `apptainer build X.sif docker-archive://X.tar` | chuyển đổi một file từ `docker save` |

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một đồng nghiệp nói container là "một máy ảo nhẹ". Câu đó đúng ở đâu và sai ở đâu?</summary>

Đúng: nó cho một môi trường cô lập với hệ thống file, tiến trình và mạng riêng. Chữ "nhẹ" cũng đúng, vì không có hệ điều hành nào phải khởi động và nó bắt đầu chạy trong khoảng một giây. Sai: không có phần cứng ảo và không có kernel khách. Container là một tiến trình trên kernel của host, được cô lập bằng namespace và giới hạn bằng cgroup, nên nó phải là một userland Linux trên kernel Linux và nó dùng driver GPU của host.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Dockerfile của bạn chạy `COPY . .` rồi mới `RUN pip install -r requirements.txt`. Mỗi lần sửa code nhỏ, build lại mất 8 phút. Vì sao, và sửa thế nào?</summary>

Mọi thay đổi trong code đều làm đổi checksum của các file trong `COPY . .`, nên cache dừng lại ở bước đó và mọi bước sau, kể cả `pip install`, đều chạy lại. Hãy chép riêng `requirements.txt` và cài từ nó trước, rồi mới `COPY . .` ở cuối (xem [Layer và build cache](#layers-and-the-build-cache)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">`nvidia-smi` trên host báo "CUDA Version: 12.2". Một image build `FROM pytorch/pytorch:2.11.0-cuda13.0-cudnn9-runtime` có dùng được GPU không?</summary>

Không. Image mang theo CUDA 13.0 runtime, nhưng driver đến từ host, và CUDA 13 cần driver 580 trở lên. Hãy dùng một image có CUDA 12, hoặc nhờ admin nâng cấp driver. (Image `2.5.1-cuda12.4` của bài này thường chạy được trên host đó, vì cùng phiên bản chính.) Cài driver vào trong image không giúp được gì, vì kernel driver là của host.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Sau một lần chạy Docker, `rm runs/exp42/ckpt.pt` báo "Permission denied", dù `runs/` nằm trong thư mục home của bạn. Chuyện gì đã xảy ra?</summary>

Container chạy với quyền root (UID 0), nên thư mục `runs/exp42` do nó tạo ra và các file trong đó thuộc về root trên host, mà muốn xóa một file thì bạn phải có quyền ghi trên thư mục chứa nó. Hãy chạy container với `--user "$(id -u):$(id -g)"` (hoặc một dòng `USER` trong Dockerfile). Để lấy lại các file đã có, phải có ai đó với quyền root đổi chủ của chúng bằng `chown`. Một container chạy với quyền root cũng làm được việc này.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn thêm `ENV HF_TOKEN=hf_...` vào Dockerfile, build, rồi xóa dòng đó và build lại. Token đã an toàn chưa?</summary>

Trong image mới thì có, nhưng image cũ vẫn chứa nó trong metadata, và ai đã pull hay nhận được image cũ đều đọc được nó bằng `docker history` hoặc `docker inspect`. Hãy hủy (revoke) token trên trang web đã cấp nó rồi tạo token mới. Truyền bí mật lúc chạy bằng `-e` hoặc `--env-file`, hoặc lúc build bằng `docker build --secret`, không bao giờ bằng `ENV`, `ARG` hay `COPY`.

</details>

## Tìm hiểu thêm {#learn-more}

- [Dockerfile reference](https://docs.docker.com/reference/dockerfile/): mọi lệnh của Dockerfile, kể cả `RUN --mount=type=secret` và multi-stage build.
- [Docker build cache](https://docs.docker.com/build/cache/): cache key được tính thế nào và sắp xếp Dockerfile ra sao để tận dụng chúng.
- [Docker documentation, Get started](https://docs.docker.com/get-started/): image, container, volume và bind mount, kèm bài tập.
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/index.html): cài đặt, tùy chọn `--gpus` và các biến môi trường điều khiển quyền truy cập GPU.
- [Apptainer user documentation](https://apptainer.org/docs/user/latest/): chạy image Docker trên cluster, `--nv`, đường dẫn bind, cách xử lý biến môi trường và build file `.sif`.
