---
title: Experiment Tracking and Reproducibility
subtitle: "Theo dõi thí nghiệm và khả năng tái lập"
updated: 2027-01-01
order: 4
tags: [experiments, reproducibility, tools]
aliases: [Reproducibility, Experiment Tracking, Seeding, Determinism]
---

> **Vì sao quan trọng?** Ba tháng sau một lần chạy, bạn sẽ cần trả lời: code nào, dữ liệu nào, thiết lập nào và phần mềm nào đã tạo ra con số này, và có lấy lại được nó không? Không có ghi chép thì câu trả lời thật lòng là "không", và một kết quả không chạy lại được thì không thể xây tiếp, không thể debug và không thể bảo vệ. Khả năng tái lập (reproducibility) phần lớn là những thói quen rẻ tiền: đặt seed cho mọi thứ có thể đặt, giữ cấu hình trong một file, ghi log các chỉ số và sản phẩm (artifact), và ghi phiên bản code, phiên bản dữ liệu và môi trường vào mỗi lần chạy. Bài này giải thích vì sao các lần chạy lại khác nhau, việc đặt seed đảm bảo được gì và không đảm bảo được gì, và cách tổ chức thí nghiệm để mọi con số đều truy ngược được về nguồn gốc của nó.

**Cần biết trước:** [[Experiments and Statistics]] · [[Git on the Command Line]] · [[CUDA, Drivers and Python Environments]] · [[PyTorch Essentials]]<br>**Đọc tiếp:** [[Hyperparameter Tuning]] · [[Debugging Training]] · [[Job Schedulers and Slurm]] · [[tmux and Long-Running Jobs]]
{: .nb-path}

## Vì sao hai lần chạy cho kết quả khác nhau {#why-two-runs-differ}

Chạy cùng một script huấn luyện hai lần, accuracy cuối cùng thường khác nhau. Các nguyên nhân chia thành vài nhóm, từ dễ kiểm soát nhất tới khó nhất.

- **Các lựa chọn ngẫu nhiên trong code.** Khởi tạo trọng số, thứ tự data loader xáo trộn các mẫu, augmentation ngẫu nhiên (cắt, lật, che token), mask của dropout, và việc lấy mẫu ngẫu nhiên các mẫu âm hoặc tập con. Mỗi thứ đến từ một bộ sinh số giả ngẫu nhiên, và mỗi bộ sinh bắt đầu từ một **seed**. Cùng seed thì cùng dãy số "ngẫu nhiên".
- **Kernel không tất định.** Kernel là một chương trình nhỏ chạy trên GPU. Một số kernel cộng cùng những con số ấy theo thứ tự khác nhau ở mỗi lần chạy, và thứ tự cộng làm thay đổi cách làm tròn, như giải thích bên dưới danh sách này.
- **Phiên bản phần mềm.** Một bản PyTorch, CUDA hay cuDNN mới có thể thay đổi một kernel, một tham số mặc định, hoặc dòng số ngẫu nhiên đằng sau một hàm. Một phiên bản mới của thư viện xử lý dữ liệu có thể đổi cách resize ảnh hoặc cách tokenize văn bản.
- **Phần cứng và song song.** Một mẫu GPU khác, một số lượng GPU khác (làm đổi batch trên mỗi thiết bị và thứ tự all-reduce gradient), hay thậm chí một số luồng CPU khác cũng làm đổi cách chia các tổng, và kéo theo đó là cách làm tròn.
- **Đầu vào thay đổi âm thầm.** Dataset có thêm hoặc mất file, một cache tiền xử lý được dựng lại, một giá trị mặc định trong code bị đổi. Những thứ này hoàn toàn không phải ngẫu nhiên, nhưng chúng là lý do phổ biến nhất khiến một con số không thể tái lập sau vài tháng.

**Vì sao thứ tự cộng lại quan trọng.** Trên giấy, thứ tự cộng không làm thay đổi điều gì. Máy tính chỉ giữ một số chữ số có hạn và làm tròn sau mỗi phép cộng ([[Floating-Point Numbers]] giải thích cách làm tròn), nên thứ tự khác cho kết quả làm tròn khác. Hai ví dụ:

- Với float64, $$(0.1 + 0.2) + 0.3 = 0.6000000000000001$$ nhưng $$0.1 + (0.2 + 0.3) = 0.6$$.
- Với float32 hiệu ứng còn lớn hơn. $$((10^8 + 1) - 10^8) + 1 = 1$$, vì $$10^8 + 1$$ bị làm tròn về $$10^8$$ và số 1 đầu tiên bị mất. Theo thứ tự khác, $$(10^8 - 10^8) + (1 + 1) = 2$$.

GPU thường tính một tổng bằng hàng nghìn luồng, và mỗi luồng cộng số của mình vào ngay khi chạy xong ("phép cộng nguyên tử", atomic). Thứ tự phụ thuộc vào thời điểm, nên vài bit cuối của gradient có thể đổi giữa các lần chạy ngay cả khi seed cố định. cuDNN, thư viện mà PyTorch dùng cho phép tích chập trên GPU NVIDIA, là nguồn thứ hai. Bộ tự tinh chỉnh của nó (`torch.backends.cudnn.benchmark = True`) có thể chọn một thuật toán tích chập khác ở mỗi lần chạy, với thứ tự cộng khác.

Hình 1 đo các nhóm đầu tiên trên một bài toán nhỏ: một mạng hai lớp được huấn luyện 30 lần trên tập digits của scikit-learn, trên CPU. Accuracy trên tập test có độ lệch chuẩn 0.31 điểm giữa các seed (panel a), và chỉ thay đổi khởi tạo (0.34) hoặc chỉ thay đổi thứ tự dữ liệu (0.30) cũng cho độ phân tán gần bằng khi thay đổi cả hai (panel b): riêng một nguồn thôi đã đủ tạo ra toàn bộ độ dao động giữa các lần chạy. Với cùng seed, 30 lần chạy lại cho trọng số giống hệt nhau đến từng bit. Chạy cùng seed với 2 hoặc 8 luồng CPU thay vì 1 làm trọng số cuối cùng lệch tới $$6 \times 10^{-7}$$: một ví dụ thật, đo được, về tác động của thứ tự cộng. Ở đây nó không làm đổi dự đoán nào.

Một khác biệt nhỏ như vậy quan trọng tới đâu tùy vào động lực học của quá trình huấn luyện. Panel c cho hai lần chạy bắt đầu từ các trọng số giống hệt nhau, trừ một trọng số bị xê dịch $$10^{-7}$$, cỡ một sai số làm tròn float32. Với learning rate 0.05, khoảng cách ở quanh $$10^{-6}$$. Với learning rate 0.2, nó tăng năm triệu lần trong vòng 500 bước, thành khoảng cách 0.5 giữa hai vector trọng số, bằng một phần hai mươi khoảng cách do một thứ tự dữ liệu khác gây ra. Với các mạng sâu hơn, từ những ResNet nhỏ trên CIFAR-10 đến một mô hình ngôn ngữ dùng RNN, chỉ đổi một bit lúc khởi tạo đã làm mô hình cuối cùng dao động gần ngang với khi dùng một random seed mới (Summers và Dinneen, 2021). Đó là lý do "cùng seed" trên GPU không có nghĩa là "cùng kết quả", trừ khi các kernel cũng tất định.

<figure class="nb-fig">
<img src="/assets/img/notebook/reproducibility-seed-spread.png" alt="Ba panel. a: accuracy trên tập test theo epoch cho 30 seed của cùng một script huấn luyện, mỗi seed một đường xanh mảnh, trung bình màu đen; các đường tăng từ khoảng 82% lên khoảng 97.1% đến 98.3% sau 30 epoch. b: accuracy cuối cùng trên tập test của 30 lần chạy trong mỗi điều kiện: cả hai seed thay đổi (độ lệch chuẩn 0.31 điểm), chỉ seed khởi tạo thay đổi (0.34), chỉ seed thứ tự dữ liệu thay đổi (0.30), và cùng seed cho cả 30 lần chạy (0, tất cả đều 97.36%). c: khoảng cách L2 giữa vector tham số của hai lần chạy theo bước huấn luyện, thang log. Với thứ tự dữ liệu khác, khoảng cách tăng nhanh lên khoảng 2.3 ở learning rate 0.05 và khoảng 11.6 ở learning rate 0.2. Với một trọng số bị xê dịch 1e-7, khoảng cách ở dưới 1e-5 với learning rate 0.05, nhưng với learning rate 0.2 nó nhảy vọt sau 150 đến 250 bước rồi đi ngang gần 0.5." width="680" loading="lazy">
<figcaption>Hình 1. Cùng một mạng nhỏ được huấn luyện nhiều lần trên ảnh chữ số. (a) 30 seed: các đường cong tách ra và kết thúc trong khoảng 97.1% đến 98.3%. (b) Chỉ đổi khởi tạo, hoặc chỉ đổi thứ tự dữ liệu, đã cho toàn bộ độ phân tán; cố định cả hai thì các lần chạy giống hệt nhau. (c) Hai lần chạy trôi xa nhau tới đâu, ở learning rate nhỏ (nét đứt) và lớn (nét liền): khi đổi thứ tự dữ liệu (xanh lá), hoặc khi một trọng số đổi 10⁻⁷ (đỏ). <a href="#figure-1-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Optical Recognition of Handwritten Digits, Alpaydin và Kaynak (1998), UCI Machine Learning Repository, CC BY 4.0, bản đi kèm scikit-learn. Hình vẽ riêng cho notebook này (mô hình được huấn luyện trên CPU của máy chủ).</span></figcaption>
</figure>

Chữ "tái lập" ẩn chứa hai mục tiêu khác nhau, và nên tách chúng ra:

- **Tái lập đến từng bit**: cùng code, dữ liệu, môi trường và phần cứng cho ra đúng các trọng số đó. Hữu ích khi debug (một bug xuất hiện ở bước 31,415 sẽ luôn xuất hiện ở đó) và khi kiểm tra rằng một lần tái cấu trúc code không làm thay đổi gì.
- **Tái lập về mặt thống kê**: người khác chạy lại phương pháp của bạn, với seed của họ và có thể trên phần cứng khác, và nhận được kết quả nằm trong độ phân tán mà bạn báo cáo. Đây là điều mà một khẳng định khoa học cần, và nó đòi hỏi báo cáo độ phân tán đó qua nhiều seed, như [[Experiments and Statistics]] giải thích. Một khẳng định chỉ đúng với seed 42 thì không phải là một kết quả.

## Đặt seed cho mọi thứ {#seeding-everything}

Một script huấn luyện dùng nhiều bộ sinh số ngẫu nhiên độc lập, và bộ nào cũng phải được đặt seed: `random` của Python, bộ sinh toàn cục của NumPy, bộ sinh CPU của PyTorch và một bộ cho mỗi GPU. Một hàm nhỏ làm việc đó một lần ở đầu chương trình:

```python
import os, random
import numpy as np
import torch

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)              # seeds the CPU generator and every GPU's generator
    os.environ["PYTHONHASHSEED"] = str(seed)   # only affects subprocesses started after this line

seed_everything(config["seed"])
```

`PYTHONHASHSEED` điều khiển việc băm ngẫu nhiên các chuỗi, và qua đó là thứ tự duyệt của các tập (set) chuỗi. Nó chỉ có tác dụng khi trình thông dịch Python khởi động, nên hãy đặt nó trong shell (`PYTHONHASHSEED=0 python train.py`) nếu code của bạn duyệt qua các set, chẳng hạn khi dựng bộ từ vựng.

Data loader cần thêm hai thứ. Việc xáo trộn của nó dùng bộ sinh của PyTorch, và mỗi tiến trình worker của nó ([[PyTorch Essentials]]) nhận một seed riêng suy ra từ đó. PyTorch đặt seed cho `torch` và `random` của Python trong mỗi worker, và các phiên bản gần đây làm cả với NumPy; ghi chú về tái lập của PyTorch khuyên nên đặt seed cho chúng một cách tường minh:

```python
def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32     # differs per worker, derived from the loader's seed
    np.random.seed(worker_seed)
    random.seed(worker_seed)

g = torch.Generator()
g.manual_seed(config["seed"])
loader = DataLoader(train_set, batch_size=64, shuffle=True, num_workers=8,
                    worker_init_fn=seed_worker, generator=g)
```

Truyền một `generator` riêng còn tách thứ tự dữ liệu khỏi việc khởi tạo: thêm một lớp vào mô hình, vốn lấy thêm số ngẫu nhiên từ bộ sinh toàn cục, sẽ không còn làm đổi thứ tự các batch nữa. Dùng các bộ sinh riêng cho các mục đích riêng (khởi tạo, thứ tự dữ liệu, augmentation) giúp ablation sạch hơn, vì thay đổi một phần của hệ thống không xáo trộn lại tính ngẫu nhiên của các phần khác. Hình 1b thay đổi từng nguồn một theo đúng cách này.

**Đặt seed đảm bảo được gì.** Trên cùng một máy, với cùng phần mềm, cùng dữ liệu và cùng số worker và số luồng, các lần rút ngẫu nhiên là như nhau. Trên CPU, điều đó thường khiến cả lần chạy giống hệt đến từng bit, như ở Hình 1.

**Điều nó không đảm bảo.** Kết quả giống hệt khi có kernel GPU không tất định, trên phần cứng khác, với phiên bản thư viện khác, với số worker hoặc số GPU khác, hoặc sau khi tiếp tục từ checkpoint mà không khôi phục trạng thái ngẫu nhiên. Và nó không nói gì về việc kết quả có còn đúng với seed khác hay không.

### Chế độ tất định trên GPU {#deterministic-mode-on-gpus}

Để các lần chạy trên GPU lặp lại được đến từng bit, PyTorch có một công tắc chọn các cài đặt tất định và báo lỗi ở chỗ không có cài đặt như vậy:

```python
torch.use_deterministic_algorithms(True)       # error on any op without a deterministic version
torch.backends.cudnn.benchmark = False         # do not autotune: the chosen algorithm could change
torch.backends.cudnn.deterministic = True      # deterministic cuDNN convolutions only
# cuBLAS also needs this environment variable, set before CUDA is initialized:
#   export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

Cái giá phải trả thì tùy. Một số phép toán chậm đi (phiên bản tất định của scatter-add hay của backward cho embedding có thể phải tuần tự hóa phần việc vốn chạy song song), tắt `cudnn.benchmark` có thể làm chậm mạng tích chập, và một số ít phép toán hoàn toàn không có phiên bản tất định, nên công tắc sẽ dừng chương trình với thông báo lỗi nêu tên chúng. Bạn có thể truyền `warn_only=True` để chỉ nhận cảnh báo, nhưng khi đó không còn gì bảo đảm lần chạy lặp lại được: chẳng hạn các kernel attention gộp (fused) của PyTorch chỉ cảnh báo một lần rồi vẫn dùng backward pass không tất định. Một cách dung hòa thường gặp: phát triển và debug ở chế độ tất định trên một cấu hình nhỏ, huấn luyện các lần chạy lớn bằng kernel nhanh, và dựa vào nhiều seed cho phần thống kê.

Ngay cả chế độ tất định cũng chỉ hứa cùng kết quả trên cùng phần cứng và phần mềm. Đổi mẫu GPU, phiên bản CUDA hoặc số GPU, và các bit lại thay đổi. Vì vậy khả năng tái lập lâu dài dựa vào các ghi chép mô tả bên dưới, chứ không dựa vào từng bit.

## Cấu hình nằm trong file {#configs-as-files}

Mọi con số ảnh hưởng tới một lần chạy đều thuộc về cấu hình (config), và config thuộc về một file: **một nguồn sự thật duy nhất** cho learning rate, batch size, độ rộng mô hình, đường dẫn dữ liệu, seed. Hằng số rải rác trong code ("mình đổi dropout thành 0.3 trong `model.py` cho lần chạy đó") là lý do phổ biến nhất khiến một kết quả không chạy lại được.

```yaml
# configs/text_cls_base.yaml
seed: 0
data:
  name: ag_news
  max_length: 256
model:
  dim: 256
  layers: 4
  dropout: 0.1
train:
  lr: 3.0e-4 # PyYAML reads 3e-4, without the dot, as a string
  batch_size: 64
  epochs: 10
  warmup_steps: 500
```

Vài quy tắc giúp config đáng tin cậy:

- **Nạp file, cho phép ghi đè từ dòng lệnh** (`python train.py --config configs/text_cls_base.yaml train.lr=1.0e-4`), rồi **lưu config đã được giải đầy đủ**, với mọi giá trị mặc định đã điền và mọi ghi đè đã áp dụng, vào thư mục của lần chạy. File bạn bắt đầu là chưa đủ: các giá trị mặc định trong code thay đổi theo thời gian.
- **Báo lỗi với key lạ.** Một lỗi gõ như `learnig_rate` nên làm dừng lần chạy, chứ không bị âm thầm bỏ qua trong khi giá trị mặc định được dùng.
- **Suy ra, đừng lặp lại.** Nếu số bước suy ra được từ số epoch và kích thước dataset, hãy tính nó; đừng lưu cả hai.
- **Giữ các config gốc trong Git** cạnh code. Các thư viện như Hydra hay OmegaConf lo việc ghép và ghi đè config, nhưng một file YAML, `argparse` và một từ điển cũng đã đủ dùng cho nhiều việc.

## Ghi log chỉ số và artifact {#logging-metrics-and-artifacts}

Một lần chạy nên để lại đủ thông tin để trả lời cả những câu hỏi bạn chưa nghĩ tới. Cần ghi log những gì:

- **Config** (đã giải đầy đủ) và danh tính của lần chạy: tên, thời điểm bắt đầu, máy, loại GPU.
- **Các giá trị vô hướng theo thời gian**: loss huấn luyện sau mỗi vài bước, learning rate (lịch learning rate cũng có bug), chuẩn (norm) của gradient, các chỉ số validation ở mỗi lần đánh giá, thông lượng (số mẫu mỗi giây) và bộ nhớ GPU. [[Debugging Training]] giải thích tín hiệu nào cho thấy vấn đề nào.
- **Artifact**: checkpoint, dự đoán trên tập validation và tập test (để sau này tính chỉ số mới mà không phải chạy lại), ma trận nhầm lẫn và các ví dụ đầu ra, và đầu ra trên console (`python train.py 2>&1 | tee runs/<name>/train.log`, như trong [[tmux and Long-Running Jobs]]).

Ghi **step** kèm mỗi giá trị vô hướng, không chỉ epoch, để căn chỉnh được đường cong của các lần chạy có batch size hoặc kích thước dataset khác nhau. Và hãy ghi log ra đĩa ngay cả khi bạn dùng một công cụ theo dõi, để thư mục của lần chạy tự đầy đủ.

Một **công cụ theo dõi thí nghiệm** (experiment tracker) gom tất cả những thứ này qua các lần chạy và cho bạn so sánh đường cong và bảng. Ba công cụ được dùng rộng rãi, mô tả trung lập:

- **TensorBoard** ghi các file sự kiện vào một thư mục cục bộ; một web server nhỏ vẽ chúng ra. Không cần tài khoản, không cần server từ xa, chạy được khi không có mạng, nhưng việc so sánh nhiều lần chạy và config của chúng còn hạn chế.
- **Weights & Biases** là một dịch vụ được lưu trữ sẵn (có tùy chọn tự host), lưu config, chỉ số, thống kê hệ thống và artifact, tự ghi lại commit Git, và có bảng, báo cáo và sweep. Dữ liệu rời khỏi máy bạn trừ khi bạn tự host, điều này quan trọng với các dự án nhạy cảm.
- **MLflow** là mã nguồn mở; nó ghi tham số, chỉ số và artifact ngay trên đĩa của bạn (mặc định là một file SQLite cục bộ, `mlflow.db`, và một thư mục artifact) hoặc vào một server do bạn chạy, và có thêm một model registry.

Code của cả ba khá giống nhau:

```python
# TensorBoard
from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter(log_dir=run_dir)
writer.add_scalar("train/loss", loss.item(), global_step=step)

# Weights & Biases
import wandb
wandb.init(project="text-cls", name=run_name, config=config)
wandb.log({"train/loss": loss.item()}, step=step)

# MLflow
import mlflow
mlflow.log_params(flat_config)
mlflow.log_metric("train/loss", loss.item(), step=step)
```

Chọn cái nào không quan trọng bằng việc dùng nó một cách nhất quán. Hãy xóa hoặc đánh dấu các lần chạy thất bại và bị bug, để bảng so sánh chỉ chứa những lần chạy bạn tin tưởng.

## Quản lý phiên bản code, dữ liệu và môi trường {#versioning-code-data-and-environment}

Config cho biết *bạn đã yêu cầu gì*. Để chạy lại, bạn còn cần đúng **code**, **dữ liệu** và **phần mềm** mà lần chạy đã dùng.

**Code.** Ghi lại commit Git và việc thư mục làm việc có thay đổi chưa commit hay không, nếu có thì lưu cả diff ([[Git on the Command Line]] có các lệnh). `git diff HEAD` bỏ sót những file mà Git chưa theo dõi, nên hãy chạy `git add -N` cho các file mới trước đã. Tốt hơn nữa: commit trước khi chạy, để chỉ riêng mã hash đã xác định được code. Gắn tag cho các commit đứng sau những bảng kết quả đã công bố.

**Dữ liệu.** Dataset thay đổi: file được thêm vào, nhãn được sửa, tiền xử lý được chạy lại. Hãy ghi một phiên bản cho mỗi dataset mà lần chạy dùng tới: tên bản phát hành, hoặc một **hash nội dung**. Băm từng file của một dataset lớn thì chậm, nên hãy băm một **manifest**: danh sách đã sắp xếp các đường dẫn tương đối cùng kích thước file (hoặc hash riêng của chúng), cộng với các file chia tập. Kích thước cho biết file nào được thêm, bị mất hay bị cắt cụt, nhưng không cho biết một nhãn đã được sửa mà file vẫn dài như cũ, nên hãy băm theo nội dung các file nhỏ như file nhãn và file chia tập. Lưu đúng danh sách mẫu của tập huấn luyện, validation và test cùng với lần chạy; nếu việc chia tập do code tính ra, seed của nó là một phần của config. Các công cụ như DVC hay lakeFS quản lý phiên bản dữ liệu lớn song song với Git; với nhiều dự án, một hash manifest là đủ.

**Môi trường.** Lưu phiên bản các gói (`pip freeze` hoặc `conda env export`), phiên bản Python, PyTorch, CUDA và cuDNN, driver và mẫu GPU. Một container image, xác định bằng digest của nó, ghim lại mọi thứ phía trên driver của kernel ([[CUDA, Drivers and Python Environments]] trình bày về môi trường và container).

Vài dòng ở đầu quá trình huấn luyện ghi tất cả những thứ này vào thư mục của lần chạy:

```python
import hashlib, json, platform, subprocess, sys, torch

def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()

def manifest_hash(root, paths):              # root: a pathlib.Path; paths: files relative to it
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(f"{p}\t{(root / p).stat().st_size}\n".encode())
    return h.hexdigest()[:16]

def file_hash(path):                         # hashes the content: for small files
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]

meta = {
    "git_commit": sh("git", "rev-parse", "HEAD"),
    "git_dirty": sh("git", "status", "--porcelain") != "",
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "cudnn": torch.backends.cudnn.version(),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "host": platform.node(),
    "data_manifest": manifest_hash(data_root, train_files + val_files + test_files),
    "labels": file_hash(data_root / "labels.csv"), "splits": file_hash(data_root / "splits.json"),
    "command": " ".join(sys.argv),
}
(run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
(run_dir / "requirements.txt").write_text(sh(sys.executable, "-m", "pip", "freeze"))
if meta["git_dirty"]:
    # raw bytes and --binary: a lost newline, a changed line ending or an image would make "git apply" reject the patch
    diff = subprocess.run(["git", "diff", "--binary", "HEAD"], capture_output=True).stdout
    (run_dir / "uncommitted.diff").write_bytes(diff)
```

## Checkpoint để tiếp tục huấn luyện {#checkpoints-for-resuming}

Các job dài thì hay bị gián đoạn: giới hạn thời gian trên cluster ([[Job Schedulers and Slurm]]), bị chiếm quyền (preemption), một node bị sập. Một lần chạy biết tiếp tục thì chỉ mất vài phút thay vì vài ngày. Để chạy tiếp *như thể chưa có gì xảy ra*, checkpoint phải chứa toàn bộ trạng thái huấn luyện, không chỉ trọng số:

- trọng số mô hình và **trạng thái optimizer** (các ước lượng moment của Adam; thiếu chúng, những bước đầu sau khi tiếp tục sẽ bị co giãn sai);
- **bộ lập lịch learning rate** và, với [[Mixed-Precision Training]] dùng float16, bộ co giãn gradient (gradient scaler);
- các bộ đếm **step và epoch**, cùng điểm validation tốt nhất cho tới lúc đó nếu bạn giữ một checkpoint "tốt nhất";
- **trạng thái ngẫu nhiên** của Python, NumPy, PyTorch (CPU và GPU) và bộ sinh của data loader, cộng với vị trí trong epoch nếu bạn tiếp tục giữa epoch.

```python
state = {
    "model": model.state_dict(), "optimizer": optimizer.state_dict(),
    "scheduler": scheduler.state_dict(), "step": step, "epoch": epoch,
    "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "loader": g.get_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
}
tmp = run_dir / "last.pt.tmp"
torch.save(state, tmp)
tmp.replace(run_dir / "last.pt")       # atomic rename: a crash mid-save leaves the old file intact
```

Khi khởi động, script tìm `last.pt` trong thư mục lần chạy của nó và, nếu có, nạp mọi thứ rồi tiếp tục từ bước đã lưu:

```python
# Since PyTorch 2.6, torch.load accepts only tensors and plain Python values by default.
# NumPy's state is neither, so this needs weights_only=False: only for files you wrote yourself.
state = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
model.load_state_dict(state["model"])
optimizer.load_state_dict(state["optimizer"])
scheduler.load_state_dict(state["scheduler"])
step, epoch, rng = state["step"], state["epoch"], state["rng"]
random.setstate(rng["python"])
np.random.set_state(rng["numpy"])
torch.set_rng_state(rng["torch"])      # must be a CPU tensor, hence map_location="cpu"
g.set_state(rng["loader"])
if rng["cuda"] is not None:
    torch.cuda.set_rng_state_all(rng["cuda"])
```

Khôi phục các trạng thái ngẫu nhiên giúp một lần chạy tiếp tục ở ranh giới epoch đi theo đúng thứ tự dữ liệu như một lần chạy không bị gián đoạn. Ở giữa epoch thì chưa đủ: loader rút ra toàn bộ thứ tự ngay khi epoch bắt đầu, nên hãy lưu trạng thái của bộ sinh tại thời điểm đó rồi bỏ qua các batch đã dùng. Phần lớn dự án tiếp tục ở ranh giới epoch, cách này đơn giản hơn và thường là đủ. Giữ checkpoint cuối cùng và checkpoint tốt nhất (theo điểm validation), xóa phần còn lại, hoặc giữ một checkpoint sau mỗi N bước nếu sau này bạn có thể cần nghiên cứu động lực học huấn luyện. [[PyTorch Essentials]] trình bày về `state_dict` và việc nạp qua các device.

## Đặt tên và tổ chức các lần chạy {#naming-and-organizing-runs}

Khi bạn có hàng trăm lần chạy, câu hỏi khó nhất trở thành "lần chạy đó là cái nào?". Vài quy ước giúp trả lời:

- **Một lần chạy, một thư mục, không bao giờ dùng lại.** Mọi thứ lần chạy tạo ra đều vào đó: config, metadata, log, chỉ số, checkpoint, dự đoán. Chạy lại thì có thư mục mới.
- **Tên sắp xếp được và nói lên điều gì đó**: ngày giờ, tên ngắn của thí nghiệm và những khác biệt chính, ví dụ `2026-03-14_1532_textcls_lr3e-4_drop0.1_s0`. Để chi tiết đầy đủ trong config, không phải trong tên, và đặt seed ở cuối để các seed của cùng một thiết lập đứng cạnh nhau.
- **Gom các lần chạy theo thí nghiệm.** Một thí nghiệm (một câu hỏi, như "label smoothing có giúp ích không?") là một tập các lần chạy: một baseline và các biến thể, mỗi cái vài seed. Các công cụ theo dõi có nhóm và tag cho việc này; trên đĩa, mỗi thí nghiệm một thư mục là được.
- **Viết câu hỏi ra trước khi chạy**, và câu trả lời sau khi chạy, trong một ghi chú ngắn cho mỗi thí nghiệm: so sánh cái gì, những lần chạy nào, kết luận gì. Nhiều tháng sau, đây sẽ là file quý giá nhất của bạn.
- **Giữ một bảng kết quả** (file CSV hoặc một báo cáo trên công cụ theo dõi) trỏ tới các thư mục lần chạy, và làm sao để mọi con số trong bài báo hay báo cáo đều truy ngược được về một hàng của bảng đó.

Một cách bố trí dùng tốt:

```text
runs/
  label-smoothing/                       # one experiment = one question
    NOTES.md                             # hypothesis, runs, conclusion
    2026-03-14_1532_base_s0/
      config.yaml   meta.json   requirements.txt   train.log
      metrics.jsonl   last.pt   best.pt   val_predictions.csv
    2026-03-14_1533_ls0.1_s0/
    ...
```

## Danh sách kiểm tra khả năng tái lập {#a-reproducibility-checklist}

Trước một lần chạy:

- code đã được commit (hoặc diff đã được lưu), và config là một file trong repository;
- mọi nguồn ngẫu nhiên đều được đặt seed từ seed trong config, với các bộ sinh riêng ở chỗ có lợi;
- phiên bản dữ liệu và các file chia tập đã cố định và được ghi lại;
- môi trường đã được ghim (lock file, `environment.yml` hoặc container image).

Trong và sau một lần chạy:

- config đã giải đầy đủ, commit Git, hash manifest dữ liệu, phiên bản các gói, phần cứng và dòng lệnh đều được lưu trong thư mục lần chạy;
- các chỉ số được ghi kèm step, ra đĩa và lên công cụ theo dõi;
- checkpoint chứa toàn bộ trạng thái huấn luyện và được ghi một cách nguyên tử (atomic);
- dự đoán trên các tập đánh giá được lưu lại.

Với một kết quả bạn báo cáo:

- nhiều seed, có báo cáo độ phân tán (trung bình ± độ lệch chuẩn qua $$n$$ seed, hoặc một khoảng tin cậy), như trong [[Experiments and Statistics]];
- các baseline được tinh chỉnh với cùng ngân sách ([[Hyperparameter Tuning]]);
- commit được gắn tag, và lệnh tạo lại từng bảng hay hình được ghi lại;
- một bản clone mới, với môi trường đã ghi lại, chạy lại trọn vẹn một cấu hình và cho kết quả nằm trong độ phân tán đã báo cáo.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn đặt `torch.manual_seed(0)` và huấn luyện cùng một mô hình hai lần trên cùng một GPU. Loss khớp nhau trong 200 bước đầu rồi từ từ lệch ra. Nguyên nhân có thể là gì, và bạn xác nhận thế nào?</summary>

Kernel GPU không tất định: một phép rút gọn nào đó (cộng nguyên tử, hoặc một thuật toán cuDNN được tự tinh chỉnh) cộng theo thứ tự khác ở mỗi lần chạy, và các khác biệt làm tròn rất nhỏ lớn dần trong quá trình huấn luyện (Hình 1c). Xác nhận bằng cách đặt `torch.use_deterministic_algorithms(True)`, `cudnn.benchmark = False` và `CUBLAS_WORKSPACE_CONFIG`, rồi chạy lại: hai lần chạy giờ phải khớp hoàn toàn, hoặc công tắc sẽ nêu tên phép toán không có phiên bản tất định.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn thêm một lớp vào mô hình, và thứ tự dữ liệu của các lần chạy thay đổi dù seed vẫn như cũ. Vì sao, và làm sao ngăn điều đó?</summary>

Cả việc khởi tạo lẫn việc xáo trộn của data loader đều lấy số từ bộ sinh toàn cục của PyTorch. Lớp mới tiêu thụ thêm số ngẫu nhiên lúc khởi tạo, nên việc xáo trộn bắt đầu từ một điểm khác trong dòng số. Hãy cho data loader một `torch.Generator` riêng, đặt seed từ config, để thứ tự dữ liệu không còn phụ thuộc vào mô hình.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao phải lưu config đã giải đầy đủ vào thư mục lần chạy, khi file config bạn bắt đầu đã nằm trong Git?</summary>

Vì thiết lập của lần chạy là file đó *cộng* các ghi đè từ dòng lệnh *cộng* các giá trị mặc định trong code tại thời điểm đó. Các ghi đè không có trong file, và giá trị mặc định thay đổi ở các commit sau. Chỉ có config đã giải, ghi ra lúc bắt đầu chạy, mới nói chính xác lần chạy đã dùng gì.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một job bị dừng sau 30 trong 90 epoch và được tiếp tục từ một checkpoint chỉ chứa trọng số mô hình và số epoch. Nêu hai điều sẽ khác so với một lần chạy không bị gián đoạn.</summary>

Optimizer khởi động lại với trạng thái rỗng (với Adam, ước lượng moment bằng 0, nên các bước cập nhật đầu bị co giãn sai), và bộ lập lịch learning rate bắt đầu lại từ bước 0 (lặp lại warm-up hoặc dùng sai learning rate). Các trạng thái ngẫu nhiên cũng mất, nên thứ tự dữ liệu và augmentation của các epoch còn lại sẽ khác. Hãy lưu cả optimizer, scheduler, step và trạng thái ngẫu nhiên.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bài báo của đồng nghiệp báo cáo 91.4% từ một seed với kernel tất định, và nói kết quả "tái lập được hoàn toàn". Nó tái lập được theo nghĩa nào, và còn thiếu gì?</summary>

Nó tái lập được đến từng bit: trên cùng phần cứng và phần mềm, cùng lần chạy đó lại cho 91.4%. Nhưng đó chỉ là một lần rút từ phân phối theo seed; một seed khác có thể cho 90.9% hoặc 91.8%. Để khẳng định phương pháp đạt khoảng 91.4%, hay vượt một baseline, bài báo cần nhiều seed và độ phân tán, như trong [[Experiments and Statistics]].

</details>

## Tìm hiểu thêm {#learn-more}

- [PyTorch: Reproducibility](https://pytorch.org/docs/stable/notes/randomness.html): ghi chú chính thức về đặt seed, `use_deterministic_algorithms`, các cờ cuDNN, `CUBLAS_WORKSPACE_CONFIG` và worker của data loader.
- Pineau et al., [Improving Reproducibility in Machine Learning Research (A Report from the NeurIPS 2019 Reproducibility Program)](https://arxiv.org/abs/2003.12206) (JMLR 2021): danh sách kiểm tra khả năng tái lập trong học máy và những gì rút ra khi áp dụng nó ở một hội nghị lớn.
- Summers và Dinneen, [Nondeterminism and Instability in Neural Network Optimization](https://arxiv.org/abs/2103.04514) (ICML 2021): mọi nguồn không tất định, kể cả chỉ một bit bị lật lúc khởi tạo, đều tạo ra độ dao động giữa các lần chạy tương tự nhau.
- Bouthillier et al., [Accounting for Variance in Machine Learning Benchmarks](https://arxiv.org/abs/2103.03098) (MLSys 2021): việc lấy mẫu dữ liệu, khởi tạo và thứ tự dữ liệu mỗi thứ đóng góp bao nhiêu vào phương sai của benchmark, và cách so sánh các phương pháp khi có phương sai đó.
- [The Turing Way](https://book.the-turing-way.org/): một cẩm nang mở về nghiên cứu có thể tái lập, với các chương về quản lý phiên bản, quản lý dữ liệu, môi trường tính toán và container.

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Hình 1: toàn bộ số đo.** Độ phân tán giữa các lần chạy, đo thực tế. Một MLP PyTorch (64 đầu vào, 128 đơn vị ẩn, 10 lớp; SGD với momentum 0.9, learning rate 0.05, batch 32, 30 epoch) trên 1,078 ảnh huấn luyện và 719 ảnh test chữ số viết tay, chỉ dùng CPU, một luồng. Khởi tạo và thứ tự xáo trộn có seed riêng.

(a) 30 seed: các đường cong tách ra và kết thúc trong khoảng 97.1% đến 98.3% (trung bình 97.7%).

(b) Accuracy cuối cùng khi cả hai seed thay đổi, khi chỉ một trong hai thay đổi, và khi cả hai cố định: riêng một nguồn đã cho toàn bộ độ phân tán, còn seed cố định cho các lần chạy giống hệt nhau. Một ảnh test bằng 0.14 điểm, nên các giá trị nằm trên những mức rời rạc.

(c) Hai lần chạy trôi xa nhau tới đâu: cùng khởi tạo nhưng thứ tự dữ liệu khác (xanh lá), hoặc một trọng số đổi 10⁻⁷ (đỏ), ở learning rate của panel a và b (nét đứt) và ở 0.2 (nét liền).

</div>
