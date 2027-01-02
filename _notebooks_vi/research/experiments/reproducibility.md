---
title: Experiment Tracking and Reproducibility
subtitle: "Theo dõi thí nghiệm và khả năng tái lập"
updated: 2027-01-02
order: 4
tags: [experiments, reproducibility, tools]
aliases: [Reproducibility, Experiment Tracking, Seeding, Determinism]
---

> **Vì sao quan trọng?** Ba tháng sau một lần chạy, bạn sẽ cần trả lời: code nào, dữ liệu nào, thiết lập nào và phần mềm nào đã tạo ra con số này, và có lấy lại được nó không? Không có ghi chép thì câu trả lời thường là "không", và khi đó bạn không thể xây tiếp trên kết quả, không thể tìm bug trong nó, cũng không thể bảo vệ nó khi có người hỏi. Để có khả năng tái lập (reproducibility), phần lớn chỉ cần vài thói quen tốn ít thời gian: cố định điểm xuất phát của các bộ sinh số ngẫu nhiên (đặt seed), giữ mọi thiết lập trong một file, ghi log các điểm số và lưu những file mà lần chạy tạo ra, và ghi lại phiên bản của code, của dữ liệu và của phần mềm đã cài cùng với mỗi lần chạy. Bài này giải thích vì sao các lần chạy lại khác nhau, việc đặt seed đảm bảo được gì và không đảm bảo được gì, và cách tổ chức thí nghiệm để mọi con số đều truy ngược được về nguồn gốc của nó.

**Cần biết trước:** [[Experiments and Statistics]] · [[Git on the Command Line]] · [[CUDA, Drivers and Python Environments]] · [[PyTorch Essentials]]<br>**Đọc tiếp:** [[Hyperparameter Tuning]] · [[Debugging Training]] · [[Job Schedulers and Slurm]] · [[tmux and Long-Running Jobs]]
{: .nb-path}

## Vì sao hai lần chạy cho kết quả khác nhau {#why-two-runs-differ}

Chạy cùng một script huấn luyện hai lần, accuracy cuối cùng thường khác nhau. Các nguyên nhân chia thành vài nhóm, từ dễ kiểm soát nhất tới khó nhất.

- **Các lựa chọn ngẫu nhiên trong code.** Khởi tạo trọng số, thứ tự data loader xáo trộn các mẫu, các biến đổi ngẫu nhiên trên mẫu (augmentation, như cắt, lật hay che từ), dropout tắt những đơn vị nào, và mọi lần chọn ngẫu nhiên một tập con của dữ liệu. Mỗi lựa chọn đến từ một bộ sinh số giả ngẫu nhiên, tức một hàm tính ra một dãy số trông như ngẫu nhiên. Dãy này hoàn toàn do con số khởi đầu của nó, gọi là **seed**, quyết định: cùng seed thì cùng dãy.
- **Kernel không tất định.** Kernel là một chương trình nhỏ chạy trên GPU, chẳng hạn chương trình nhân hai ma trận. Nó là tất định (deterministic) nếu cùng đầu vào luôn cho đúng cùng đầu ra. Một số kernel thì không: chúng cộng cùng những con số ấy theo thứ tự khác nhau ở mỗi lần chạy, và thứ tự cộng làm thay đổi cách làm tròn, như giải thích bên dưới danh sách này.
- **Phiên bản phần mềm.** PyTorch chạy trên nền CUDA, phần mềm của NVIDIA để tính toán trên GPU của hãng, và cuDNN, thư viện các phép toán mạng nơ-ron của NVIDIA. Một phiên bản mới của bất kỳ cái nào trong số này cũng có thể thay đổi một kernel, một thiết lập mặc định, hoặc cách một hàm rút số ngẫu nhiên. Một phiên bản mới của thư viện xử lý dữ liệu có thể đổi cách resize ảnh hoặc cách tokenize văn bản.
- **Phần cứng và song song.** Các tổng lớn được chia thành nhiều phần, tính cùng lúc rồi cộng lại. Một mẫu GPU khác, hay một số luồng CPU khác (các đơn vị làm việc song song của bộ xử lý), làm đổi cách chia, và kéo theo đó là cách làm tròn. Đổi số lượng GPU cũng vậy, vì khi đó mỗi GPU tính gradient cho một phần khác của batch trước khi các gradient được cộng lại.
- **Đầu vào thay đổi âm thầm.** Dataset có thêm hoặc mất file, dữ liệu tiền xử lý đã lưu được tính lại bằng code mới hơn, hoặc một giá trị mặc định trong code bị đổi. Không có gì ở đây là ngẫu nhiên, và không seed nào giúp tránh được. Những ghi chép được mô tả ở phần sau của bài thì giúp được.

**Vì sao thứ tự cộng lại quan trọng.** Trên giấy, thứ tự cộng không làm thay đổi điều gì. Máy tính chỉ giữ một số chữ số có hạn và làm tròn sau mỗi phép cộng ([[Floating-Point Numbers]] giải thích cách làm tròn), nên thứ tự khác cho kết quả làm tròn khác. Hai ví dụ:

- Với float64, định dạng 64 bit có khoảng 16 chữ số, $$(0.1 + 0.2) + 0.3 = 0.6000000000000001$$ nhưng $$0.1 + (0.2 + 0.3) = 0.6$$.
- Với float32, định dạng 32 bit có khoảng 7 chữ số mà phần lớn việc huấn luyện sử dụng, sai khác còn lớn hơn. Gần $$10^8$$, hai số float32 kề nhau cách nhau 8, nên $$10^8 + 1$$ bị làm tròn về $$10^8$$ và số 1 bị mất. Vì vậy $$((10^8 + 1) - 10^8) + 1 = 0 + 1 = 1$$. Theo thứ tự khác, $$(10^8 - 10^8) + (1 + 1) = 2$$.

GPU thường tính một tổng bằng hàng nghìn luồng, tức các đơn vị nhỏ làm việc cùng lúc, và mỗi luồng cộng số của mình vào tổng ngay khi chạy xong ("phép cộng nguyên tử", atomic). Luồng nào xong trước thì tùy thời điểm. Vì vậy vài chữ số cuối của gradient có thể đổi giữa các lần chạy ngay cả khi seed cố định. Phép tích chập là nguồn thứ hai. Với thiết lập `torch.backends.cudnn.benchmark = True`, cuDNN đo thời gian của vài thuật toán tích chập lúc bắt đầu rồi giữ cái nhanh nhất. Ở lần chạy sau, một thuật toán khác có thể thắng, và nó cộng các số theo thứ tự khác.

Hình 1 đo tác động của các lựa chọn ngẫu nhiên và của việc làm tròn trên một bài toán nhỏ: một mạng hai lớp phân loại các ảnh nhỏ chụp chữ số viết tay đi kèm thư viện Python scikit-learn, huấn luyện trên CPU. Qua 30 seed, accuracy trên tập test có độ lệch chuẩn 0.31 điểm (điểm phần trăm, panel a). Panel b thay đổi từng nguồn một. Chỉ đổi khởi tạo cho 0.34 điểm và chỉ đổi thứ tự dữ liệu cho 0.30, gần bằng khi đổi cả hai. Vậy riêng một nguồn thôi đã đủ tạo ra toàn bộ độ dao động.

Với cùng seed, 30 lần chạy lại cho trọng số giống hệt nhau đến từng bit. Chạy cùng seed với 2 hoặc 8 luồng CPU thay vì 1 làm trọng số cuối cùng lệch tới $$6 \times 10^{-7}$$. Giữa các lần chạy này chỉ có thứ tự cộng là khác nhau. Ở đây thay đổi đó quá nhỏ để làm đổi dự đoán nào.

Một khác biệt nhỏ như vậy có thể vẫn nhỏ hoặc lớn dần trong lúc huấn luyện. Panel c cho hai lần chạy bắt đầu từ cùng các trọng số, chỉ khác một trọng số bị đổi $$10^{-7}$$, cỡ sai số làm tròn của một số float32 gần 1. Sau đó nó đo khoảng cách giữa hai lần chạy, tức độ dài của hiệu hai vector trọng số. Với learning rate 0.05, khoảng cách ở quanh $$10^{-6}$$. Với learning rate 0.2, nó đạt 0.5 trong vòng 500 bước, tức gấp năm triệu lần $$10^{-7}$$. Để so sánh, hai lần chạy có thứ tự dữ liệu khác nhau cách nhau 11.6 ở learning rate này, xa gấp khoảng 20 lần. Với các mạng sâu hơn, tác động có thể lớn hơn. Summers và Dinneen (2021) chỉ đổi một bit trong trọng số ban đầu của vài mạng, từ những mạng tích chập nhỏ cho tập ảnh CIFAR-10 đến một mô hình ngôn ngữ hồi quy (RNN). Các mô hình cuối cùng khi đó dao động gần ngang với khi dùng một random seed mới. Đó là lý do "cùng seed" trên GPU không có nghĩa là "cùng kết quả", trừ khi các kernel cũng tất định.

<figure class="nb-fig">
<img src="/assets/img/notebook/reproducibility-seed-spread.png" alt="Ba panel. a: accuracy trên tập test theo epoch cho 30 seed của cùng một script huấn luyện, mỗi seed một đường xanh mảnh, trung bình màu đen; các đường tăng từ khoảng 82% lên khoảng 97.1% đến 98.3% sau 30 epoch. b: accuracy cuối cùng trên tập test của 30 lần chạy trong mỗi điều kiện: cả hai seed thay đổi (độ lệch chuẩn 0.31 điểm), chỉ seed khởi tạo thay đổi (0.34), chỉ seed thứ tự dữ liệu thay đổi (0.30), và cùng seed cho cả 30 lần chạy (0, tất cả đều 97.36%). c: khoảng cách L2 giữa vector tham số của hai lần chạy theo bước huấn luyện, thang log. Với thứ tự dữ liệu khác, khoảng cách tăng nhanh lên khoảng 2.3 ở learning rate 0.05 và khoảng 11.6 ở learning rate 0.2. Với một trọng số bị xê dịch 1e-7, khoảng cách ở dưới 1e-5 với learning rate 0.05, nhưng với learning rate 0.2 nó nhảy vọt sau 150 đến 250 bước rồi đi ngang gần 0.5." width="680" loading="lazy">
<figcaption>Hình 1. Cùng một mạng nhỏ được huấn luyện nhiều lần trên ảnh chữ số. (a) 30 seed: các đường cong tách ra và kết thúc trong khoảng 97.1% đến 98.3%. (b) Chỉ đổi khởi tạo, hoặc chỉ đổi thứ tự dữ liệu, đã cho toàn bộ độ phân tán; cố định cả hai thì các lần chạy giống hệt nhau. (c) Hai lần chạy trôi xa nhau tới đâu, ở learning rate 0.05 (nét đứt) và 0.2 (nét liền): khi đổi thứ tự dữ liệu (xanh lá), hoặc khi một trọng số đổi 10⁻⁷ (đỏ). <a href="#figure-1-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Optical Recognition of Handwritten Digits, Alpaydin và Kaynak (1998), UCI Machine Learning Repository, CC BY 4.0, bản đi kèm scikit-learn. Hình vẽ riêng cho notebook này (mô hình được huấn luyện trên CPU của máy chủ).</span></figcaption>
</figure>

Chữ "tái lập" được dùng cho hai mục tiêu khác nhau:

- **Tái lập đến từng bit**: cùng code, dữ liệu, môi trường và phần cứng cho ra đúng các trọng số đó, đến tận bit cuối cùng. Điều này hữu ích khi debug, vì một lỗi xuất hiện ở bước 31,415 chẳng hạn sẽ luôn xuất hiện ở đó. Nó cũng giúp bạn kiểm tra rằng việc sắp xếp lại code không làm thay đổi gì.
- **Tái lập về mặt thống kê**: người khác chạy lại phương pháp của bạn, với seed của họ và có thể trên phần cứng khác, và nhận được kết quả nằm trong độ phân tán mà bạn báo cáo. Một khẳng định khoa học nói về phương pháp, không phải về một lần chạy, nên nó cần kiểu tái lập này. Bạn phải báo cáo độ phân tán qua nhiều seed, như [[Experiments and Statistics]] giải thích. Nếu phương pháp chỉ thắng với seed 42, thì chính seed tạo ra khác biệt, chứ không phải phương pháp.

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

Bộ sinh toàn cục của một thư viện là bộ sinh mà các hàm của nó dùng khi bạn không truyền vào bộ nào khác.

Cần `PYTHONHASHSEED` là vì các set (tập hợp) của Python. Python biến mỗi chuỗi thành một con số, gọi là hash, và vòng lặp qua một set chuỗi đi theo thứ tự phụ thuộc vào các hash này. Mặc định, mỗi lần Python khởi động thì các hash lại khác, nên thứ tự của vòng lặp cũng đổi. Đặt `PYTHONHASHSEED` sẽ cố định chúng. Nó chỉ có tác dụng khi trình thông dịch Python khởi động, nên hãy đặt nó trong shell (`PYTHONHASHSEED=0 python train.py`) nếu code của bạn lặp qua các set, chẳng hạn để đánh số từng từ trong bộ từ vựng.

Data loader cần thêm hai thứ. Việc xáo trộn của nó dùng bộ sinh của PyTorch, và các worker của nó, tức những tiến trình riêng nạp mẫu song song ([[PyTorch Essentials]]), mỗi cái nhận một seed riêng tính từ đó. PyTorch đặt seed cho `torch` và `random` của Python trong mỗi worker. Chỉ các phiên bản gần đây mới làm cả với NumPy, nên ghi chú về tái lập của PyTorch khuyên bạn tự đặt seed cho cả hai. Trong code dưới đây, `% 2**32` giữ cho seed nhỏ hơn $$2^{32}$$, vì NumPy không nhận seed lớn hơn:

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

Giờ loader có `generator` riêng, và điều này còn một lợi ích nữa. Giả sử bạn thêm một lớp vào mô hình. Trọng số ban đầu của lớp đó lấy thêm số ngẫu nhiên từ bộ sinh toàn cục. Nếu loader cũng dùng bộ sinh ấy, việc xáo trộn sẽ bắt đầu từ một điểm muộn hơn trong dãy số, và các batch sẽ đến theo thứ tự khác. Với bộ sinh riêng, thứ tự vẫn giữ nguyên. Vì vậy hãy dùng mỗi bộ sinh cho một mục đích (khởi tạo, thứ tự dữ liệu, augmentation). Khi đó, nếu bạn đổi một phần của hệ thống, các lựa chọn ngẫu nhiên của những phần khác vẫn như cũ, và phép so sánh chỉ cho thấy tác động của thay đổi đó. Hình 1b thay đổi từng nguồn một theo cách này.

**Đặt seed đảm bảo được gì.** Trên cùng một máy, với cùng phần mềm, cùng dữ liệu và cùng số worker và số luồng, các lần rút ngẫu nhiên là như nhau. Trên CPU, điều đó thường khiến cả lần chạy giống hệt đến từng bit, như ở Hình 1.

**Điều nó không đảm bảo.** Kết quả giống hệt khi có kernel GPU không tất định, trên phần cứng khác, với phiên bản thư viện khác, với số worker hoặc số GPU khác, hoặc sau khi chạy tiếp từ một checkpoint đã lưu mà không khôi phục trạng thái của các bộ sinh số ngẫu nhiên (xem [bên dưới](#checkpoints-for-resuming)). Và nó không cho biết một seed khác có cho kết quả tương tự hay không.

### Chế độ tất định trên GPU {#deterministic-mode-on-gpus}

Để các lần chạy trên GPU lặp lại được đến từng bit, PyTorch có một công tắc chọn phiên bản tất định của mỗi phép toán và báo lỗi khi không có phiên bản như vậy. cuBLAS, xuất hiện ở dòng chú thích cuối, là thư viện nhân ma trận của NVIDIA:

```python
torch.use_deterministic_algorithms(True)       # error on any op without a deterministic version
torch.backends.cudnn.benchmark = False         # do not autotune: the chosen algorithm could change
torch.backends.cudnn.deterministic = True      # deterministic cuDNN convolutions only
# cuBLAS also needs this environment variable, set before CUDA is initialized:
#   export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

Cái giá phải trả tùy vào mô hình. Một số phép toán chậm đi. Một ví dụ là gradient của bảng embedding: nhiều token có thể cùng cộng vào một hàng, và phiên bản tất định có thể phải làm các phép cộng này lần lượt thay vì song song. Tắt `cudnn.benchmark` có thể làm chậm mạng tích chập, vì thuật toán nhanh nhất không còn được dò tìm nữa. Một số ít phép toán hoàn toàn không có phiên bản tất định, và khi đó công tắc sẽ dừng chương trình với thông báo lỗi nêu tên chúng. Bạn có thể truyền `warn_only=True` để chỉ nhận cảnh báo, nhưng khi đó không còn gì bảo đảm lần chạy lặp lại được. Chẳng hạn các kernel attention nhanh của PyTorch, vốn tính cả bước attention trong một kernel, chỉ cảnh báo một lần rồi vẫn tính gradient theo cách không tất định.

Một cách dung hòa thường gặp là phát triển và debug một cấu hình nhỏ ở chế độ tất định, còn các lần chạy lớn thì huấn luyện bằng kernel nhanh. Với các lần chạy lớn, bạn lặp lại việc huấn luyện với vài seed rồi báo cáo độ phân tán.

Ngay cả chế độ tất định cũng chỉ hứa cùng kết quả trên cùng phần cứng và phần mềm. Đổi mẫu GPU, phiên bản CUDA hoặc số GPU, và những chữ số cuối lại thay đổi. Vài năm nữa có lẽ bạn không còn đúng máy và phần mềm đó. Thứ bạn giữ được là các ghi chép mô tả bên dưới, nhờ đó bạn chạy lại được phương pháp và kiểm tra rằng kết quả nằm trong độ phân tán đã báo cáo.

## Cấu hình nằm trong file {#configs-as-files}

Hãy đặt mọi thiết lập ảnh hưởng tới một lần chạy vào một file, gọi là file cấu hình hay **config**: learning rate, batch size, độ rộng mô hình, đường dẫn dữ liệu, seed. Khi đó chỉ có một chỗ duy nhất để tra xem lần chạy đã dùng gì. Nếu các thiết lập nằm rải rác trong code, thông tin này sẽ mất. Giả sử bạn đổi dropout thành 0.3 trong `model.py` cho một lần chạy rồi đổi lại như cũ: không có gì ghi lại rằng lần chạy đó dùng 0.3. Dưới đây là config cho một bộ phân loại văn bản nhỏ, viết theo định dạng YAML (AG News là một tập bài báo thuộc bốn chủ đề):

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

- **Nạp file, cho phép ghi đè từ dòng lệnh** (`python train.py --config configs/text_cls_base.yaml train.lr=1.0e-4`), rồi **lưu config hoàn chỉnh** (resolved) vào thư mục của lần chạy: danh sách thiết lập cuối cùng, với mọi giá trị mặc định đã điền và mọi thay đổi từ dòng lệnh đã áp dụng. Trong ví dụ này, file được lưu phải ghi `lr: 1.0e-4`, dù file gốc ghi `3.0e-4`. Những thiết lập mà file không nhắc tới lấy giá trị mặc định trong code, và các giá trị mặc định này thay đổi theo thời gian.
- **Báo lỗi với key lạ.** Một lỗi gõ như `learnig_rate` nên làm dừng lần chạy, chứ không bị âm thầm bỏ qua trong khi giá trị mặc định được dùng.
- **Mỗi thông tin chỉ lưu một lần.** Số bước suy ra được từ số epoch, kích thước dataset và batch size. Với 120,000 mẫu và batch 64, một epoch có 1,875 bước và 10 epoch có 18,750 bước. Hãy để code tính con số này. Nếu bạn ghi thêm 18,750 vào config, nó sẽ sai ngay khi có người đổi batch size.
- **Giữ các config gốc trong Git** cạnh code. Các thư viện như Hydra hay OmegaConf ghép nhiều file config và áp dụng các thay đổi từ dòng lệnh. Với một dự án nhỏ, bạn không cần đến chúng: đọc một file YAML vào một dictionary và nhận các thay đổi bằng `argparse`, module có sẵn của Python cho các tùy chọn dòng lệnh.

## Ghi log chỉ số và artifact {#logging-metrics-and-artifacts}

Chạy lại một mô hình chỉ để lấy thêm một con số thì tốn kém, nên hãy lưu nhiều hơn mức bạn cần hôm nay. Cần ghi log những gì:

- **Config** (bản hoàn chỉnh) và những thứ nhận diện lần chạy: tên, thời điểm bắt đầu, máy đã chạy, loại GPU.
- **Các con số đơn lẻ theo thời gian**, gọi là giá trị vô hướng (scalar): loss huấn luyện sau mỗi vài bước, learning rate (để thấy lịch learning rate chạy đúng ý bạn), chuẩn của gradient (độ lớn tổng thể của nó), điểm validation ở mỗi lần đánh giá, tốc độ tính bằng số mẫu mỗi giây, và bộ nhớ GPU đang dùng. [[Debugging Training]] giải thích tín hiệu nào cho thấy vấn đề nào.
- **Artifact**, tức các file mà lần chạy tạo ra: checkpoint (các bản mô hình lưu lại trong lúc huấn luyện), dự đoán trên tập validation và tập test (để sau này tính chỉ số mới mà không phải chạy lại), ma trận nhầm lẫn (mỗi lớp bị dự đoán thành từng lớp khác bao nhiêu lần) và các ví dụ đầu ra, và mọi thứ in ra màn hình. Lệnh `python train.py 2>&1 | tee runs/<name>/train.log` vừa hiện phần chữ này vừa ghi nó vào file, kể cả thông báo lỗi ([[tmux and Long-Running Jobs]]).

Ghi **step** kèm mỗi giá trị vô hướng, không chỉ epoch. Một epoch ứng với số bước khác nhau khi batch size hoặc dataset thay đổi, và nhờ có step (cùng batch size trong config) bạn vẽ được đường cong của các lần chạy như vậy trên một trục chung. Cũng hãy ghi các con số ra đĩa, ngay cả khi bạn dùng một trong các công cụ dưới đây. Khi đó thư mục của lần chạy chứa đủ mọi thứ, kể cả nếu sau này bạn không còn truy cập được công cụ.

Một **công cụ theo dõi thí nghiệm** (experiment tracker) gom tất cả những thứ này qua các lần chạy và cho bạn so sánh đường cong và bảng. Ba công cụ được dùng rộng rãi:

- **TensorBoard** ghi các con số vào file trên đĩa của bạn, và một chương trình nhỏ trên máy bạn vẽ chúng trong trình duyệt. Nó không cần tài khoản và chạy được khi không có mạng. Nó được làm để xem đường cong, nên hỗ trợ ít hơn khi cần so sánh config của nhiều lần chạy.
- **Weights & Biases** là một dịch vụ web lưu config, chỉ số, mức sử dụng phần cứng và artifact. Nó tự ghi lại commit Git, và có bảng, báo cáo cùng chức năng tự động tìm siêu tham số ("sweep"). Dữ liệu của bạn được gửi lên server của công ty này, trừ khi bạn chạy dịch vụ trên server của chính mình. Nếu dự án có dữ liệu mật, hãy kiểm tra xem điều đó có được phép không.
- **MLflow** là mã nguồn mở; nó ghi tham số, chỉ số và artifact ngay trên đĩa của bạn (mặc định là một file cơ sở dữ liệu nhỏ, `mlflow.db`, và một thư mục artifact) hoặc vào một server do bạn chạy. Nó còn có một model registry, tức danh sách các mô hình đã huấn luyện kèm phiên bản của chúng.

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

Dùng cái nào cũng được, miễn là mọi lần chạy của một dự án nằm trong cùng một công cụ, vì bạn chỉ so sánh được những lần chạy ở cùng một chỗ. Hãy xóa hoặc đánh dấu các lần chạy thất bại và bị bug, để bảng so sánh chỉ chứa những lần chạy bạn tin tưởng.

## Quản lý phiên bản code, dữ liệu và môi trường {#versioning-code-data-and-environment}

Config cho biết *bạn đã yêu cầu gì*. Để chạy lại, bạn còn cần đúng **code**, **dữ liệu** và **phần mềm** mà lần chạy đã dùng.

**Code.** Một commit Git là một phiên bản code đã lưu, và hash của nó là chuỗi chữ và số dài dùng để nhận diện commit đó. Hãy ghi lại hash của commit hiện tại. Cũng hãy ghi lại có file nào mang thay đổi chưa commit hay không, và nếu có thì lưu các thay đổi này, tức đầu ra của `git diff HEAD` ([[Git on the Command Line]] có các lệnh). Đầu ra đó bỏ sót những file mới mà Git chưa theo dõi, nên hãy chạy `git add -N` cho chúng trước. Đơn giản hơn là commit trước khi bắt đầu chạy, vì khi đó chỉ riêng hash đã xác định được code. Khi một bảng kết quả được công bố, hãy đặt tên cho commit đứng sau nó bằng một tag của Git để sau này tìm lại được.

**Dữ liệu.** Dataset thay đổi: file được thêm vào, nhãn được sửa, tiền xử lý được chạy lại. Hãy ghi một phiên bản cho mỗi dataset mà lần chạy dùng tới: tên bản phát hành, hoặc một **hash nội dung**. Một hàm băm như SHA-256 biến toàn bộ nội dung của một file thành một chuỗi ngắn, và chỉ cần một byte của file thay đổi là chuỗi này đổi hoàn toàn. Vì vậy hash giống nhau nghĩa là file giống nhau.

Tính hash cho mọi file của một dataset lớn thì chậm, vì phải đọc từng byte. Thay vào đó, hãy băm một **manifest**: danh sách đã sắp xếp tên của mọi file cùng kích thước của chúng. Nó cho biết khi có file được thêm, bị mất hay bị cắt cụt. Nó không cho biết một thay đổi giữ nguyên kích thước, chẳng hạn một nhãn được sửa từ 3 thành 5. Vì vậy hãy băm theo nội dung các file nhỏ, trước hết là file nhãn và các danh sách cho biết mẫu nào thuộc tập huấn luyện, validation hay test. Lưu đúng danh sách mẫu của tập huấn luyện, validation và test cùng với lần chạy; nếu việc chia tập do code tính ra, seed của nó là một phần của config. Các công cụ như DVC hay lakeFS giữ lại những phiên bản cũ của dataset lớn, như Git làm với code. Hash của manifest chỉ cho biết dữ liệu đã thay đổi chứ không lấy lại được phiên bản cũ. Nếu dữ liệu của bạn hầu như không thay đổi thì như vậy là đủ.

**Môi trường.** Lưu phiên bản các gói (`pip freeze` hoặc `conda env export`), phiên bản Python, PyTorch, CUDA và cuDNN, driver và mẫu GPU. Một container image còn đi xa hơn. Đó là một file chứa toàn bộ phần mềm đã cài, từ thư viện hệ thống đến các gói Python, và digest của nó (cũng là một hash) xác định chính xác image đó. Chỉ driver GPU nằm ngoài, vì nó thuộc về máy ([[CUDA, Drivers and Python Environments]] trình bày về môi trường và container).

Vài dòng ở đầu quá trình huấn luyện ghi tất cả những thứ này vào thư mục của lần chạy. Trong code, `data_root` là thư mục của dataset, `run_dir` là thư mục của lần chạy này, còn `train_files`, `val_files` và `test_files` là danh sách file của từng tập:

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

Các job dài thì hay bị gián đoạn. Một cluster dùng chung dừng job khi hết giới hạn thời gian ([[Job Schedulers and Slurm]]) hoặc để nhường chỗ cho một job gấp hơn (preemption), và máy cũng có thể bị sập. Nếu lần chạy lưu một **checkpoint**, tức một file chứa trạng thái hiện tại, chẳng hạn mỗi nửa giờ, thì một lần gián đoạn chỉ làm mất nhiều nhất nửa giờ cuối chứ không mất cả lần chạy. Để chạy tiếp *như thể chưa có gì xảy ra*, checkpoint phải chứa toàn bộ trạng thái huấn luyện, không chỉ trọng số:

- trọng số mô hình và **trạng thái optimizer** (với [[Momentum and Adam|Adam]] là các trung bình trượt của gradient và của bình phương gradient, vốn quyết định độ lớn mỗi bước; thiếu chúng, Adam phải dựng lại các trung bình này từ vài batch đầy nhiễu);
- **bộ lập lịch learning rate**, vốn biết lần chạy đã đi đến đâu trong lịch, và, với [[Mixed-Precision Training]] dùng float16, bộ co giãn gradient (gradient scaler) cùng hệ số co giãn hiện tại của nó;
- các bộ đếm **step và epoch**, cùng điểm validation tốt nhất cho tới lúc đó nếu bạn giữ một checkpoint "tốt nhất";
- **trạng thái ngẫu nhiên** của Python, NumPy, PyTorch (CPU và GPU) và bộ sinh của data loader, cộng với vị trí trong epoch nếu bạn tiếp tục giữa epoch.

Trong code, `state_dict()` trả về trạng thái hiện tại của mỗi đối tượng, `g` là bộ sinh của data loader ở trên, và "rng" là viết tắt của random number generator (bộ sinh số ngẫu nhiên). Checkpoint được ghi vào một file tạm trước rồi mới đổi tên. Việc đổi tên hoặc hoàn tất trọn vẹn hoặc không xảy ra (gọi là **nguyên tử**, atomic), nên máy sập giữa lúc lưu cũng không để lại cho bạn một checkpoint dở dang:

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

Nếu checkpoint được lưu giữa hai epoch, việc khôi phục các trạng thái ngẫu nhiên cho các epoch còn lại cùng thứ tự dữ liệu như trong một lần chạy không bị gián đoạn. Ở giữa một epoch thì chưa đủ, vì loader rút ra thứ tự cho cả epoch ngay khi epoch bắt đầu. Khi đó bạn phải lưu trạng thái của bộ sinh tại thời điểm ấy, rút lại đúng thứ tự đó rồi bỏ qua các batch đã dùng. Đơn giản hơn là chỉ lưu và chạy tiếp ở chỗ nối giữa hai epoch, nếu một epoch đủ ngắn để bạn chấp nhận được việc chạy lại nó.

Checkpoint là những file lớn. Hãy giữ checkpoint cuối cùng để chạy tiếp, và checkpoint tốt nhất theo điểm validation để dùng về sau, rồi xóa phần còn lại. Chỉ giữ một checkpoint sau mỗi vài nghìn bước nếu sau này bạn muốn nghiên cứu mô hình thay đổi ra sao trong lúc huấn luyện. [[PyTorch Essentials]] trình bày về `state_dict` và việc nạp checkpoint trên một thiết bị khác, chẳng hạn nạp checkpoint của GPU trên CPU.

## Đặt tên và tổ chức các lần chạy {#naming-and-organizing-runs}

Khi có hàng trăm lần chạy, việc tìm ra đúng lần chạy bạn cần trở nên khó. Vài quy ước sẽ giúp:

- **Một lần chạy, một thư mục, không bao giờ dùng lại.** Mọi thứ lần chạy tạo ra đều vào đó: config, metadata, log, chỉ số, checkpoint, dự đoán. Chạy lại thì có thư mục mới.
- **Tên sắp xếp được và nói lên điều gì đó**: ngày giờ, tên ngắn của thí nghiệm và những khác biệt chính, ví dụ `2026-03-14_1532_textcls_lr3e-4_drop0.1_s0`. Lần chạy này bắt đầu ngày 14 tháng 3 năm 2026 lúc 15:32, là bộ phân loại văn bản với learning rate 0.0003, dropout 0.1 và seed 0. Vì ngày đứng đầu, danh sách xếp theo bảng chữ cái cũng là xếp theo thời gian. Để chi tiết đầy đủ trong config, không phải trong tên, và đặt seed ở cuối, để dễ nhận ra những tên chỉ khác nhau ở seed.
- **Gom các lần chạy theo thí nghiệm.** Một thí nghiệm (một câu hỏi, như "label smoothing có giúp ích không?") là một tập các lần chạy: một baseline và các biến thể, mỗi cái vài seed. Các công cụ theo dõi có nhóm và tag cho việc này; trên đĩa, mỗi thí nghiệm một thư mục là được.
- **Viết câu hỏi ra trước khi chạy**, và câu trả lời sau khi chạy, trong một ghi chú ngắn cho mỗi thí nghiệm: so sánh cái gì, những lần chạy nào, kết luận gì. Log cho biết điều gì đã xảy ra, nhưng chỉ ghi chú này cho biết vì sao bạn chạy thí nghiệm đó và rút ra được gì.
- **Giữ một bảng kết quả** (file CSV hoặc một báo cáo trên công cụ theo dõi) trỏ tới các thư mục lần chạy, và làm sao để mọi con số trong bài báo hay báo cáo đều truy ngược được về một hàng của bảng đó.

Một ví dụ về cách bố trí, trong đó `base` là baseline và `ls0.1` là biến thể với label smoothing 0.1:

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
- mọi nguồn ngẫu nhiên đều được đặt seed từ seed trong config, với bộ sinh riêng cho từng mục đích, như khởi tạo và thứ tự dữ liệu;
- phiên bản dữ liệu và các file chia tập đã cố định và được ghi lại;
- môi trường đã được ghim: một file liệt kê đúng phiên bản của mọi gói (lock file hoặc `environment.yml`), hoặc một container image chứa sẵn chúng.

Trong và sau một lần chạy:

- config hoàn chỉnh, commit Git, hash manifest dữ liệu, phiên bản các gói, phần cứng và dòng lệnh đều được lưu trong thư mục lần chạy;
- các chỉ số được ghi kèm step, ra đĩa và lên công cụ theo dõi;
- checkpoint chứa toàn bộ trạng thái huấn luyện và được ghi một cách nguyên tử (ghi vào file tạm rồi đổi tên);
- dự đoán trên các tập đánh giá được lưu lại.

Với một kết quả bạn báo cáo:

- nhiều seed, có báo cáo độ phân tán (trung bình ± độ lệch chuẩn qua $$n$$ seed, hoặc một khoảng tin cậy), như trong [[Experiments and Statistics]];
- các baseline được tinh chỉnh với cùng ngân sách ([[Hyperparameter Tuning]]);
- commit được gắn tag, và lệnh tạo lại từng bảng hay hình được ghi lại;
- bạn đã thử: một bản sao mới của repository, với môi trường đã ghi lại, chạy lại một cấu hình từ đầu đến cuối và cho kết quả nằm trong độ phân tán đã báo cáo.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn đặt `torch.manual_seed(0)` và huấn luyện cùng một mô hình hai lần trên cùng một GPU. Loss khớp nhau trong 200 bước đầu rồi từ từ lệch ra. Nguyên nhân có thể là gì, và bạn xác nhận thế nào?</summary>

Kernel GPU không tất định. Một tổng nào đó được cộng theo thứ tự khác ở mỗi lần chạy, hoặc vì các luồng song song xong việc theo thứ tự khác, hoặc vì cuDNN chọn một thuật toán tích chập khác. Điều này làm đổi cách làm tròn, và các khác biệt rất nhỏ lớn dần trong quá trình huấn luyện (Hình 1c). Xác nhận bằng cách đặt `torch.use_deterministic_algorithms(True)`, `cudnn.benchmark = False` và `CUBLAS_WORKSPACE_CONFIG`, rồi chạy lại: hai lần chạy giờ phải khớp hoàn toàn, hoặc công tắc sẽ nêu tên phép toán không có phiên bản tất định.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn thêm một lớp vào mô hình, và thứ tự dữ liệu của các lần chạy thay đổi dù seed vẫn như cũ. Vì sao, và làm sao ngăn điều đó?</summary>

Cả việc khởi tạo lẫn việc xáo trộn của data loader đều lấy số từ bộ sinh toàn cục của PyTorch. Lớp mới tiêu thụ thêm số ngẫu nhiên lúc khởi tạo, nên việc xáo trộn bắt đầu từ một điểm muộn hơn trong dãy số của bộ sinh. Hãy cho data loader một `torch.Generator` riêng, đặt seed từ config, để thứ tự dữ liệu không còn phụ thuộc vào mô hình.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao phải lưu config hoàn chỉnh (resolved) vào thư mục lần chạy, khi file config bạn bắt đầu đã nằm trong Git?</summary>

Vì thiết lập của lần chạy là file đó *cộng* các ghi đè từ dòng lệnh *cộng* các giá trị mặc định trong code tại thời điểm đó. Các ghi đè không có trong file, và giá trị mặc định thay đổi ở các commit sau. Chỉ có config hoàn chỉnh, tức danh sách thiết lập cuối cùng được ghi ra lúc bắt đầu chạy, mới cho biết chính xác lần chạy đã dùng gì.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một job bị dừng sau 30 trong 90 epoch và được tiếp tục từ một checkpoint chỉ chứa trọng số mô hình và số epoch. Nêu hai điều sẽ khác so với một lần chạy không bị gián đoạn.</summary>

Optimizer khởi động lại với trạng thái rỗng: Adam mất các trung bình trượt của những gradient trước đó, nên các bước cập nhật đầu chỉ dựa vào vài batch đầy nhiễu. Và bộ lập lịch learning rate bắt đầu lại từ bước 0 (lặp lại warm-up hoặc dùng sai learning rate). Các trạng thái ngẫu nhiên cũng mất, nên thứ tự dữ liệu và augmentation của các epoch còn lại sẽ khác. Hãy lưu cả optimizer, scheduler, step và trạng thái ngẫu nhiên.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bài báo của đồng nghiệp báo cáo 91.4% từ một seed với kernel tất định, và nói kết quả "tái lập được hoàn toàn". Nó tái lập được theo nghĩa nào, và còn thiếu gì?</summary>

Nó tái lập được đến từng bit: trên cùng phần cứng và phần mềm, cùng lần chạy đó lại cho 91.4%. Nhưng đó là kết quả của một seed; một seed khác có thể cho 90.9% hoặc 91.8% chẳng hạn. Để khẳng định phương pháp đạt khoảng 91.4%, hay vượt một baseline, bài báo cần nhiều seed và độ phân tán của các kết quả, như trong [[Experiments and Statistics]].

</details>

## Tìm hiểu thêm {#learn-more}

- [PyTorch: Reproducibility](https://pytorch.org/docs/stable/notes/randomness.html): ghi chú chính thức về đặt seed, `use_deterministic_algorithms`, các cờ cuDNN, `CUBLAS_WORKSPACE_CONFIG` và worker của data loader.
- Pineau et al., [Improving Reproducibility in Machine Learning Research (A Report from the NeurIPS 2019 Reproducibility Program)](https://arxiv.org/abs/2003.12206) (JMLR 2021): danh sách kiểm tra khả năng tái lập trong học máy và những gì rút ra khi áp dụng nó ở một hội nghị lớn.
- Summers và Dinneen, [Nondeterminism and Instability in Neural Network Optimization](https://arxiv.org/abs/2103.04514) (ICML 2021): mọi nguồn không tất định, kể cả chỉ một bit bị lật lúc khởi tạo, đều tạo ra độ dao động giữa các lần chạy tương tự nhau.
- Bouthillier et al., [Accounting for Variance in Machine Learning Benchmarks](https://arxiv.org/abs/2103.03098) (MLSys 2021): việc lấy mẫu dữ liệu, khởi tạo và thứ tự dữ liệu mỗi thứ đóng góp bao nhiêu vào phương sai của benchmark, và cách so sánh các phương pháp khi có phương sai đó.
- [The Turing Way](https://book.the-turing-way.org/): một cẩm nang mở về nghiên cứu có thể tái lập, với các chương về quản lý phiên bản, quản lý dữ liệu, môi trường tính toán và container.

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Hình 1: toàn bộ số đo.** Độ phân tán giữa các lần chạy, đo thực tế. Một MLP PyTorch, tức mạng gồm các lớp kết nối đầy đủ (64 đầu vào, mỗi pixel một cái, 128 đơn vị ẩn, 10 lớp phân loại; SGD với momentum 0.9, learning rate 0.05, batch 32, 30 epoch) trên 1,078 ảnh huấn luyện và 719 ảnh test chữ số viết tay, chỉ dùng CPU, một luồng. Khởi tạo và thứ tự xáo trộn có seed riêng.

(a) 30 seed: các đường cong tách ra và kết thúc trong khoảng 97.1% đến 98.3% (trung bình 97.7%).

(b) Accuracy cuối cùng khi cả hai seed thay đổi, khi chỉ một trong hai thay đổi, và khi cả hai cố định: riêng một nguồn đã cho toàn bộ độ phân tán, còn seed cố định cho các lần chạy giống hệt nhau. Mỗi ảnh trong 719 ảnh test ứng với 100/719 = 0.14 điểm, nên các accuracy nằm trên những mức tách rời, cách nhau 0.14 điểm.

(c) Hai lần chạy trôi xa nhau tới đâu: cùng khởi tạo nhưng thứ tự dữ liệu khác (xanh lá), hoặc một trọng số đổi 10⁻⁷ (đỏ), ở learning rate của panel a và b (nét đứt) và ở 0.2 (nét liền).

</div>
