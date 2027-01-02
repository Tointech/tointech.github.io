---
title: Job Schedulers and Slurm
subtitle: "Bộ lập lịch job và Slurm"
updated: 2027-01-02
order: 5
tags: [gpu-server, slurm]
aliases: [Slurm, sbatch, srun, Cluster]
---

> **Vì sao quan trọng?** Cluster là một nhóm server được nhiều người dùng chung, chẳng hạn tất cả mọi người trong một trường đại học. Bạn không đăng nhập vào một máy GPU của nó rồi chạy Python. Thay vào đó, bạn ghi ra chương trình cần gì (bao nhiêu GPU và nhân CPU, bao nhiêu bộ nhớ, chạy trong bao lâu) rồi nộp nó dưới dạng một **job**. Một chương trình gọi là bộ lập lịch (scheduler) quyết định job chạy khi nào và ở đâu. Slurm là bộ lập lịch trên hầu hết các cluster của trường đại học. Bài này chỉ cách viết một job, cách chọn các con số để job sớm được chạy, cách khởi động 50 lần chạy với các thiết lập khác nhau bằng một lệnh, cách huấn luyện trên nhiều máy cùng lúc, và cách hoàn tất một lần chạy 3 ngày khi mỗi job chỉ được kéo dài 24 giờ.

**Cần biết trước:** [[tmux and Long-Running Jobs]] · [[Users, Permissions and Scripts]] · [[CUDA, Drivers and Python Environments]] · [[Data Parallelism]] · [[Collective Communication]]<br>**Đọc tiếp:** [[Hyperparameter Tuning]] · [[Experiments and Statistics]] · [[Git on the Command Line]] · [[Containers and Docker]]
{: .nb-path}

## Vì sao cluster cần bộ lập lịch {#why-clusters-use-a-scheduler}

Hãy hình dung một server của phòng lab có 8 GPU và năm sinh viên, không có quy tắc nào. Hai bạn cùng lúc chạy job trên GPU 0 và cả hai đều hết bộ nhớ. Một bạn khởi động 8 lần chạy vào chiều thứ Sáu và chiếm mọi GPU suốt cuối tuần. Một job tạm dừng giữa hai epoch để ghi checkpoint, `nvidia-smi` hiện GPU của nó ở mức 0%, và một bạn khác tưởng GPU đó trống nên chạy job của mình lên đó. Có năm người thì còn nói chuyện với nhau để giải quyết được. Có hàng trăm người dùng không quen biết nhau thì không.

**Bộ lập lịch** ngăn những chuyện này. Mọi job đều đi qua nó, và nó là bên phân phát GPU:

- **Đặt chỗ.** Mỗi job khai báo nó cần gì. Trong lúc job chạy, các GPU, nhân CPU và bộ nhớ đó chỉ thuộc về riêng nó. Slurm bắt buộc điều này: job của bạn chỉ thấy các GPU của chính nó (Slurm đặt `CUDA_VISIBLE_DEVICES`, và trên đa số cluster thì cgroup, một tính năng của kernel Linux giới hạn những gì một tiến trình được dùng, giấu các GPU còn lại). Job nào dùng nhiều bộ nhớ hơn mức đã xin sẽ bị kill, để nó không làm chậm các job khác trên cùng máy.
- **Xếp hàng.** Nếu tài nguyên đang bận, job sẽ chờ chứ không thất bại. Bạn có thể gửi job lúc nửa đêm rồi đi ngủ.
- **Chia sẻ công bằng** (fair share). Mỗi job đang chờ có một độ ưu tiên, và job có độ ưu tiên cao hơn được chạy trước. Độ ưu tiên giảm với những người dùng và nhóm gần đây đã dùng nhiều, và tăng với những ai dùng ít, nên không ai chiếm cluster được lâu.
- **Giới hạn.** Một job chỉ được chạy trong một thời gian tối đa, thường từ 24 đến 72 giờ, để GPU liên tục được trả lại. Thường còn có giới hạn về số GPU hay số job đang chạy của mỗi người dùng.

Đổi lại, bạn phải nói trước mình cần gì, và có thể phải chờ.

## Các thành phần của một cluster Slurm {#the-pieces-of-a-slurm-cluster}

<figure class="nb-fig">
<svg viewBox="0 0 640 270" width="640" role="img" aria-label="Một cluster Slurm: người dùng đăng nhập vào login node, gửi job vào hàng đợi của controller, và controller khởi chạy chúng trên các compute node thuộc các partition">
<defs><marker id="slurm-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path class="f1" d="M0,0 L10,5 L0,10 Z"/></marker></defs>
<rect class="fm" x="20" y="40" width="130" height="90" rx="6"/><rect class="c1" x="20" y="40" width="130" height="90" rx="6"/>
<text class="tb tc" x="85" y="62">login node</text>
<text class="ts tc" x="85" y="82">sửa, git, sbatch,</text>
<text class="ts tc" x="85" y="98">squeue; không train</text>
<text class="ts tc" x="85" y="114">ssh từ laptop của bạn</text>
<rect class="fm" x="200" y="40" width="160" height="150" rx="6"/><rect class="cm" x="200" y="40" width="160" height="150" rx="6"/>
<text class="tb tc" x="280" y="62">controller (slurmctld)</text>
<text class="ts tc" x="280" y="80">hàng đợi theo ưu tiên</text>
<rect class="f2" x="215" y="90" width="130" height="18" rx="3" fill-opacity="0.35"/><text class="ts" x="221" y="103">101 bob 2×gpu:8 PD</text>
<rect class="f2" x="215" y="112" width="130" height="18" rx="3" fill-opacity="0.35"/><text class="ts" x="221" y="125">102 alice gpu:2 PD</text>
<rect class="f3" x="215" y="134" width="130" height="18" rx="3" fill-opacity="0.35"/><text class="ts" x="221" y="147">97 carol gpu:4 R</text>
<rect class="f3" x="215" y="156" width="130" height="18" rx="3" fill-opacity="0.35"/><text class="ts" x="221" y="169">99 alice gpu:1 R</text>
<line class="c1 thick" x1="150" y1="85" x2="198" y2="85" marker-end="url(#slurm-arrow)"/>
<text class="ts tc" x="174" y="76">sbatch</text>
<rect class="fm" x="410" y="20" width="210" height="110" rx="6"/><rect class="c3" x="410" y="20" width="210" height="110" rx="6"/>
<text class="tb" x="420" y="38">partition gpu (tối đa 24 h)</text>
<rect class="fb" x="420" y="48" width="90" height="34" rx="4"/><rect class="cm" x="420" y="48" width="90" height="34" rx="4"/><text class="ts tc" x="465" y="62">gpu01 8 GPU</text><text class="ts tc" x="465" y="76">job 97 + trống</text>
<rect class="fb" x="520" y="48" width="90" height="34" rx="4"/><rect class="cm" x="520" y="48" width="90" height="34" rx="4"/><text class="ts tc" x="565" y="62">gpu02 8 GPU</text><text class="ts tc" x="565" y="76">job 99 + trống</text>
<rect class="fb" x="420" y="88" width="90" height="34" rx="4"/><rect class="cm" x="420" y="88" width="90" height="34" rx="4"/><text class="ts tc" x="465" y="102">gpu03 8 GPU</text><text class="ts tc" x="465" y="116">down</text>
<rect class="fb" x="520" y="88" width="90" height="34" rx="4"/><rect class="cm" x="520" y="88" width="90" height="34" rx="4"/><text class="ts tc" x="565" y="102">gpu04 8 GPU</text><text class="ts tc" x="565" y="116">idle</text>
<rect class="fm" x="410" y="150" width="210" height="70" rx="6"/><rect class="c3" x="410" y="150" width="210" height="70" rx="6"/>
<text class="tb" x="420" y="168">partition debug (tối đa 1 h)</text>
<rect class="fb" x="420" y="178" width="90" height="34" rx="4"/><rect class="cm" x="420" y="178" width="90" height="34" rx="4"/><text class="ts tc" x="465" y="199">dbg01 2 GPU</text>
<line class="c1 thick" x1="360" y1="100" x2="408" y2="80" marker-end="url(#slurm-arrow)"/>
<line class="c1 thick" x1="360" y1="150" x2="408" y2="180" marker-end="url(#slurm-arrow)"/>
<text class="ts tc" x="384" y="140">chạy</text>
<text class="ts" x="20" y="240">PD = pending (đang chờ trong hàng đợi), R = running (đang chạy).</text>
<text class="ts" x="20" y="256">Controller khởi chạy một job khi tài nguyên nó cần đã trống và không có job ưu tiên cao hơn nào đang chờ chúng.</text>
</svg>
<figcaption>Hình 1. Bạn làm việc trên login node và gửi job; controller, phần đưa ra quyết định trong Slurm, xếp chúng theo độ ưu tiên rồi cho từng job chạy trên các compute node của partition mà job đó yêu cầu. (Node là một máy; partition là một nhóm node.) Ở đây job 101 đứng đầu hàng đợi. Nó xin 2 node, mỗi node 8 GPU, nhưng chỉ <code>gpu04</code> có đủ 8 GPU trống, nên nó phải chờ. Job 102 chỉ cần 2 GPU. <code>gpu01</code> còn 4 GPU trống (job 97 dùng 4 cái kia). Slurm có thể cho job 102 chạy ở đó trước job 101, miễn là việc này không làm job 101 bị chậm lại. Cách làm này gọi là backfill và được giải thích <a href="#choosing-the-numbers">ở dưới</a>.</figcaption>
</figure>

Những từ sau xuất hiện trong mọi tài liệu và thông báo lỗi của Slurm:

- **Login node**: máy bạn SSH vào ([[SSH and Remote Servers]]). Mọi người dùng chung máy này. Ở đây bạn sửa code, chạy git, gửi job, xem log. Đừng bao giờ huấn luyện hay tiền xử lý dữ liệu lớn ở đây: việc đó làm chậm tất cả những người dùng khác, và quản trị viên sẽ kill các tiến trình (process) như vậy.
- **Compute node**: các máy có GPU (`gpu01`, `gpu02`, ...). Bình thường bạn chỉ tới được chúng thông qua Slurm.
- **Partition**: một nhóm node có tên, với các giới hạn riêng. Bạn chọn partition khi gửi job. Tên thường gặp: `gpu`, `debug` (giới hạn thời gian ngắn, bắt đầu nhanh), `long`, hoặc mỗi loại GPU một partition (`a100`, `h100`).
- **Job**: một lần gửi, có một ID như `4815162`. Khi đang chạy, job giữ một **allocation** (phần tài nguyên được cấp): các node, GPU, nhân CPU và bộ nhớ mà Slurm đã dành riêng cho nó trong một khoảng thời gian giới hạn.
- **Job step**: `srun` là lệnh của Slurm để chạy một chương trình bên trong một allocation, và mỗi lệnh `srun` trong một job là một step. Một job có thể chạy nhiều step nối tiếp nhau trên cùng một allocation.
- **Task**: một tiến trình được `srun` khởi chạy. Một job nhiều GPU thường chạy mỗi GPU một task, hoặc mỗi node một task.
- **GRES** (generic resource, tài nguyên tổng quát): cách Slurm đếm GPU. `--gres=gpu:2` xin hai GPU trên mỗi node; `--gres=gpu:a100:2` xin hai GPU thuộc một loại cụ thể (tên loại do cluster của bạn đặt).
- **Account và QOS**: account cho biết job dùng vào phần của ai trên cluster, thường là của phòng lab bạn. QOS (quality of service, chất lượng dịch vụ) là một loại job có giới hạn và độ ưu tiên riêng. Tài liệu của cluster cho biết khi gửi job bạn có phải khai báo chúng hay không.

## Xem cluster bằng sinfo, squeue và sacct {#checking-the-cluster-with-sinfo-squeue-and-sacct}

Trước khi gửi bất cứ thứ gì, hãy xem tình hình cluster:

```bash
sinfo                                  # các partition, giới hạn thời gian, trạng thái node (idle, mix, alloc, down, drain)
sinfo -p gpu -N -o "%N %G %t %C"       # từng node trong partition gpu: tên, GPU (GRES), trạng thái, CPU alloc/idle/other/total
squeue -u $USER                        # các job của bạn
squeue -p gpu                          # job của mọi người trong partition gpu
squeue -u $USER --start                # Slurm ước tính khi nào các job đang chờ của bạn sẽ bắt đầu
```

Trong output của `sinfo`, node `idle` là đang trống, `alloc` là đã kín, còn `mix` là được dùng một phần. Node `down` là đang hỏng, còn node `drain` không nhận job mới, thường là vì quản trị viên muốn sửa chữa nó.

`squeue` hiện các cột `JOBID PARTITION NAME USER ST TIME NODES NODELIST(REASON)`. `ST` là trạng thái: `PD` đang chờ (pending), `R` đang chạy (running), `CG` đang kết thúc (completing: job đã xong và Slurm đang dọn dẹp). Với job đang chờ, cột cuối cho biết lý do nó phải chờ:

- `(Priority)`: có các job khác đứng trước bạn trong hàng đợi.
- `(Resources)`: bạn là người kế tiếp, nhưng tài nguyên chưa trống.
- `(QOSMaxGRESPerUser)` hoặc các lý do tương tự có dạng `...Limit`: các job đang chạy của bạn đã dùng hết số GPU (GRES) mà mỗi người được phép dùng; job này sẽ bắt đầu khi một trong các job đó kết thúc.
- `(ReqNodeNotAvail)`: một node bạn yêu cầu đang hỏng hoặc đã được đặt trước, thường là để bảo trì.

Sau khi job kết thúc, `squeue` không hiện nó nữa. Slurm lưu thông tin về các job đã xong trong một cơ sở dữ liệu, và `sacct` đọc cơ sở dữ liệu đó. `seff` so sánh những gì job đã xin với những gì nó đã dùng:

```bash
sacct -j 4815162 --format=JobID,JobName,State,Elapsed,MaxRSS,ExitCode   # chuyện gì đã xảy ra và job dùng bao nhiêu bộ nhớ
sacct -u $USER -S 2026-12-01 --format=JobID,JobName,State,Elapsed     # mọi job của bạn kể từ một ngày
seff 4815162                                                           # hiệu suất dùng CPU và bộ nhớ (nếu có cài)
scontrol show job 4815162                                              # mọi chi tiết của một job đang chờ hoặc đang chạy
scancel 4815162                                                        # hủy một job
```

`State` cho biết job đã kết thúc thế nào: `COMPLETED` (mã thoát 0, chương trình không báo lỗi), `FAILED` (mã thoát khác 0, hãy đọc log), `TIMEOUT` (chạm giới hạn thời gian), `OUT_OF_MEMORY` (dùng nhiều RAM hơn mức `--mem`), `CANCELLED` (bị bạn hoặc quản trị viên hủy) hay `NODE_FAIL` (máy bị hỏng). `MaxRSS` là lượng RAM lớn nhất mà job đã dùng ở một thời điểm nào đó. Nó cho biết lần sau nên xin bao nhiêu bộ nhớ.

`scancel -u $USER` hủy *tất cả* job của bạn, cả đang chạy lẫn đang chờ, mà không hỏi lại. Nếu chỉ muốn hủy các job đang chờ, hãy thêm `--state=PENDING`.

## Viết một script sbatch {#writing-an-sbatch-script}

Một batch script là một bash script bình thường ([[Users, Permissions and Scripts]]) với các dòng `#SBATCH` ở đầu. Với bash, các dòng này chỉ là chú thích; còn `sbatch` đọc chúng như các tùy chọn. Chúng phải nằm trước lệnh thật đầu tiên; các dòng `#SBATCH` nằm sau lệnh đó sẽ bị bỏ qua. Ví dụ này xin hai GPU, 16 nhân CPU và 64 GB RAM trên một node, trong tối đa 12 giờ:

```bash
#!/bin/bash
#SBATCH --job-name=vit-base            # hiện trong squeue; là %x trong tên file bên dưới
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1                     # một tiến trình (tự nó dùng cả hai GPU, hoặc khởi chạy torchrun)
#SBATCH --gres=gpu:2                   # hai GPU trên node này
#SBATCH --cpus-per-task=16             # số nhân CPU cho việc nạp dữ liệu
#SBATCH --mem=64G                      # RAM của host cho cả job trên node này (không phải bộ nhớ GPU)
#SBATCH --time=12:00:00                # giới hạn thời gian HH:MM:SS, tính theo đồng hồ từ lúc bắt đầu (D-HH:MM:SS nếu có ngày)
#SBATCH --output=logs/%x-%j.out        # %x = tên job, %j = ID job; stdout ghi vào đây
#SBATCH --error=logs/%x-%j.err         # stderr ghi vào đây (bỏ dòng này để gộp vào --output)

set -euo pipefail                      # dừng ở lỗi đầu tiên (giải thích trong bài về script)

source ~/projects/vit/.venv/bin/activate   # môi trường Python mà bạn đã dùng để chạy thử code
cd ~/projects/vit

echo "job $SLURM_JOB_ID on $(hostname), GPUs: $CUDA_VISIBLE_DEVICES"
echo "git commit: $(git rev-parse HEAD)"   # ghi lại chính xác code nào đã chạy
nvidia-smi                                  # ghi thông tin phần cứng vào log

python -u train.py --config configs/vit_base.yaml --num-workers "$SLURM_CPUS_PER_TASK"
```

Lưu script thành `train.sbatch`, gửi nó từ login node rồi theo dõi:

```bash
mkdir -p logs                   # trước bản 23.02, Slurm không tự tạo thư mục này; nếu thiếu, job thất bại mà không có log nào
sbatch train.sbatch             # in ra "Submitted batch job 4815162"
squeue -u $USER                 # PD, rồi R
tail -f logs/vit-base-4815162.out
```

Job bắt đầu trong thư mục mà bạn gửi nó đi, với một bản sao các biến môi trường của bạn tại thời điểm gửi (theo mặc định). Tùy chọn trên dòng lệnh sẽ ghi đè các dòng `#SBATCH`: `sbatch --time=1:00:00 --partition=debug train.sbatch` chạy thử chính script đó, với 1 giờ thay vì 12 giờ và trên partition `debug`.

### Chọn các con số {#choosing-the-numbers}

Xin quá ít thì job thất bại hoặc chạy chậm. Xin quá nhiều thì job phải chờ lâu hơn, vì bộ lập lịch phải tìm được đủ chừng ấy tài nguyên cùng trống một lúc:

- **`--gres=gpu:N`**: chỉ xin đúng số mà code thật sự dùng. Một job xin 8 GPU phải chờ đến khi có một node trống đủ 8; một job xin 1 GPU thường được chạy ngay. Trước hết hãy đo xem thêm GPU thì huấn luyện nhanh hơn bao nhiêu ([[Data Parallelism]]). Giả sử một lần chạy mất 10 giờ trên một GPU và 8 giờ trên hai GPU. Khi đó GPU thứ hai giúp bạn bớt được 2 giờ, nhưng lần chạy tốn 2 × 8 = 16 giờ GPU thay vì 10.
- **`--cpus-per-task`**: việc nạp dữ liệu chạy trên CPU. Điểm khởi đầu thường gặp là 4 đến 8 nhân mỗi GPU, và đặt `num_workers` của DataLoader bằng đúng con số đó. Script ở trên truyền `SLURM_CPUS_PER_TASK`, số nhân mà Slurm đã cấp cho job, vào `--num-workers`, nên hai con số này luôn bằng nhau. Nếu GPU hay phải chờ dữ liệu ([[Monitoring GPUs]]), hãy thử thêm nhân CPU.
- **`--mem`**: RAM của host trên mỗi node (dùng `--mem-per-cpu` nếu muốn tính theo từng nhân). Xem `MaxRSS` của lần chạy trước rồi cộng thêm khoảng 20%: nếu nó là 50 GB thì xin 60 GB. Xin quá ít thì job chết với `OUT_OF_MEMORY`. Xin quá nhiều thì job phải chờ một node có ngần ấy RAM trống. Đây không phải bộ nhớ GPU; bộ nhớ GPU đi kèm với GPU, bạn không phải xin.
- **`--time`**: một ước lượng thực tế cộng thêm một khoảng dư, đừng bao giờ "xin tối đa cho chắc". Lý do là **backfill** (lấp chỗ trống). Giả sử job đầu hàng đợi cần trọn hai node. Một node đang trống, node kia 3 giờ nữa mới trống. Slurm giữ chỗ cả hai, nên node thứ nhất sẽ bỏ không trong 3 giờ. Vì vậy Slurm cho một job nhỏ hơn chạy trên đó ngay bây giờ, *nếu giới hạn thời gian của job này cho thấy nó sẽ xong trong vòng 3 giờ đó*. Giả sử job của bạn thật ra cần khoảng 1.5 giờ. Với `--time=2:00:00`, nó có thể chạy ngay. Với `--time=72:00:00`, nó phải chờ, vì Slurm không thể biết rằng nó sẽ xong sớm.

Hình 2 cho thấy điều này trên một cluster mô phỏng nhỏ: backfill rút ngắn thời gian chờ bao nhiêu, và lợi ích đó giảm đi thế nào khi các job xin nhiều thời gian hơn hẳn mức chúng cần.

<figure class="nb-fig">
<img src="/assets/img/notebook/slurm-backfill-simulation.png" alt="Ba panel. a và b: biểu đồ Gantt của cùng 60 job trên 16 GPU trong 80 giờ, mỗi GPU một hàng, mỗi job là một thanh có màu theo số GPU nó dùng (1, 2, 4, 8 hoặc 16). Với FIFO (a) có những khoảng trắng dài trong khi hàng đợi chờ một job lớn, job cuối kết thúc ở giờ thứ 78, thời gian chờ trung bình 22.9 giờ. Với backfill (b) các job nhỏ lấp vào các khoảng trống và mọi thứ xong ở giờ thứ 64, thời gian chờ trung bình 8.9 giờ. c: thời gian chờ trung bình theo phần trăm số job xin mức tối đa 72 giờ thay vì một giới hạn sát với thời gian chạy thật; FIFO giữ ở 20.5 giờ, backfill tăng từ 7.1 giờ ở 0% lên 17.4 giờ ở 100%, và với job 1 đến 2 GPU thì từ 4.8 lên 15.6 giờ." loading="lazy">
<figcaption>Hình 2. Sáu mươi job mô phỏng trên 16 GPU. Trong (a) và (b), mỗi hàng là một GPU, mỗi thanh là một job, và màu trắng là lúc GPU rảnh. (a) Vào trước, ra trước (FIFO), không có backfill: khi job đầu hàng cần nhiều GPU hơn số đang trống, mọi job phía sau đều phải chờ (trung bình 22.9 h). (b) Backfill: các job nhỏ chạy vào khoảng trống trong khi job lớn vẫn được giữ chỗ (8.9 h). (c) Thời gian chờ trung bình trên 200 bộ job ngẫu nhiên như vậy. Càng nhiều job xin mức tối đa 72 giờ thay vì một thời gian sát thực tế, backfill càng ít tác dụng: thời gian chờ tăng từ 7.1 h lên 17.4 h, gần bằng mức 20.5 h khi không có backfill. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Hình vẽ riêng cho notebook này (mô phỏng với random seed cố định; một bộ lập lịch đơn giản hóa, không phải bản thân Slurm).</span></figcaption>
</figure>

## Job array cho nhiều seed và các đợt quét {#job-arrays-for-seeds-and-sweeps}

Bạn thường muốn chạy cùng một script nhiều lần với các thiết lập khác nhau (một đợt quét, *sweep*), chẳng hạn với vài learning rate, và mỗi learning rate với vài random seed, tức con số cố định các lựa chọn ngẫu nhiên của một lần chạy. Thay vì tự tay gửi từng lần chạy, hãy gửi một **job array**. Khi đó Slurm chạy script một lần cho mỗi chỉ số của array, mỗi lần là một job riêng, và script đọc chỉ số của mình trong biến `SLURM_ARRAY_TASK_ID`. Script dưới đây chạy 3 learning rate × 3 seed = 9 lần, với các chỉ số từ 0 đến 8:

```bash
#!/bin/bash
#SBATCH --job-name=lr-sweep
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-8%4                  # 9 task, chỉ số 0..8, tối đa 4 task chạy cùng lúc
#SBATCH --output=logs/%x-%A_%a.out     # %A = ID của job array, %a = chỉ số task

set -euo pipefail
source ~/projects/vit/.venv/bin/activate

LRS=(1e-4 3e-4 1e-3)                   # mảng trong bash
SEEDS=(0 1 2)
i=$SLURM_ARRAY_TASK_ID
LR=${LRS[$(( i / 3 ))]}                # chỉ số 0..8 -> chỉ số lr 0,0,0,1,1,1,2,2,2
SEED=${SEEDS[$(( i % 3 ))]}            #            -> seed      0,1,2,0,1,2,0,1,2

python -u train.py --lr "$LR" --seed "$SEED" --run-name "lr${LR}-s${SEED}"
```

Hai dòng `LR=` và `SEED=` đổi chỉ số thành một cặp giá trị. Trong bash, `5 / 3` bằng 1, vì chỉ giữ phần nguyên, còn `5 % 3` bằng 2, là số dư. Các danh sách được đếm từ 0. Vậy task 5 lấy learning rate số 1, tức 3e-4, và seed số 2, tức 2. Mỗi cặp xuất hiện đúng một lần.

Nếu các lần chạy của bạn không phải là mọi tổ hợp của vài giá trị như ở đây, hãy ghi tham số của mỗi lần chạy trên một dòng của một file văn bản, ở đây là `sweep.txt`. Task 0 lấy dòng thứ nhất, task 1 lấy dòng thứ hai, và cứ thế. `sed -n "3p"` in ra dòng 3 của một file, nên task `i` lấy dòng `i + 1`:

```bash
ARGS=$(sed -n "$(( SLURM_ARRAY_TASK_ID + 1 ))p" sweep.txt)   # dòng i+1 của sweep.txt
python -u train.py $ARGS                                       # cố ý không đặt trong dấu nháy: để tách thành các tham số riêng
```

Phần `%4` trong `--array=0-8%4` là để nhường cho người khác: mỗi lúc chỉ có tối đa 4 task chạy, nên đợt quét không bao giờ chiếm quá 4 GPU, còn các task khác của nó thì chờ. Khi gửi bằng `sbatch`, cả array có một ID job, chẳng hạn 4815170. `scancel 4815170` hủy cả array; `scancel 4815170_3` chỉ hủy task 3. Bài [[Experiments and Statistics]] giải thích cần bao nhiêu seed và so sánh các lần chạy thế nào, còn bài [[Hyperparameter Tuning]] nói nên thử những giá trị nào.

Các job cũng có thể phụ thuộc vào nhau: `sbatch --dependency=afterok:4815162 eval.sbatch` chỉ bắt đầu bước đánh giá sau khi job 4815162 hoàn tất thành công (`afterany` thì chờ job kết thúc theo bất kỳ cách nào, thành công hay không).

## Phiên tương tác với srun {#interactive-sessions-with-srun}

Khi tìm lỗi, bạn thường muốn tự gõ lệnh trên một node GPU thay vì gửi một script rồi chờ log của nó. `srun` có thể cho bạn một shell ở đó:

```bash
srun --partition=debug --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=1:00:00 --pty bash
# dấu nhắc đổi sang compute node; nvidia-smi hiện đúng một GPU của bạn
python train.py --max-steps 50        # thử nghiệm
exit                                  # trả lại allocation ngay lập tức
```

`--pty` nối shell với terminal của bạn để bạn gõ lệnh được. Bạn giữ GPU cho đến khi thoát hoặc hết thời gian. Toàn bộ thời gian này được tính là phần bạn đã dùng và làm giảm độ ưu tiên của các job sau, dù bạn có gõ phím hay không, và không ai khác dùng được GPU đó. Hãy chạy `srun` bên trong tmux trên login node để rớt kết nối không làm mất phiên, và thoát ngay khi làm xong. (Một lệnh gần giống là `salloc`. Nó giữ chỗ tài nguyên rồi cho bạn một shell, và mỗi lệnh `srun` bạn gõ ở đó sẽ chạy trên các node đã giữ. Mặc định shell này nằm trên login node; một số cluster cấu hình để nó mở ngay trên compute node.)

Nhiều cluster còn cho phép SSH vào một compute node *khi bạn đang có job chạy trên đó*, nhờ đó bạn xem được một batch job đang chạy bằng `nvidia-smi`, hoặc bằng `py-spy`, một công cụ cho biết một chương trình Python đang chạy tới dòng nào. Khi job kết thúc, bạn bị đăng xuất.

## Huấn luyện nhiều node với torchrun {#multi-node-training-with-torchrun}

Huấn luyện phân tán ([[Data Parallelism]], [[Collective Communication]]) cần mỗi GPU một tiến trình. Với 2 node, mỗi node 8 GPU, ta có 16 tiến trình. Mỗi tiến trình phải biết bốn điều:

- **world size**, tức tổng số tiến trình: 2 × 8 = 16;
- **local rank** (rank cục bộ), tức số thứ tự của nó trên node của mình, từ 0 đến 7. Số này quyết định tiến trình dùng GPU nào;
- **global rank** (rank toàn cục), tức số thứ tự của nó trong tất cả các tiến trình, từ 0 đến 15. Ví dụ, local rank 3 trên node thứ hai là global rank 8 + 3 = 11;
- địa chỉ của một **điểm hẹn** (rendezvous): một máy và một cổng trên máy đó, nơi mọi tiến trình kết nối tới khi khởi động để tìm thấy nhau.

Slurm biết những node nào thuộc về job; bạn chỉ cần chuyển thông tin này cho PyTorch. Việc này thường làm bằng `torchrun`, chương trình của PyTorch để khởi chạy huấn luyện phân tán. Bạn chạy **mỗi node một `torchrun`**, và mỗi `torchrun` khởi chạy một tiến trình cho mỗi GPU trên node của nó:

```bash
#!/bin/bash
#SBATCH --job-name=vit-large-2n
#SBATCH --partition=gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1            # mỗi node một torchrun
#SBATCH --gres=gpu:8                   # 8 GPU trên mỗi node
#SBATCH --cpus-per-task=64             # nhân CPU cho torchrun và 8 tiến trình mà nó khởi chạy
#SBATCH --mem=0                        # trên nhiều cluster: toàn bộ bộ nhớ của node
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source ~/projects/vit/.venv/bin/activate

HEAD=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)   # node đầu tiên làm điểm hẹn
export NCCL_DEBUG=WARN                                              # đổi thành INFO khi debug mạng

srun --cpus-per-task="$SLURM_CPUS_PER_TASK" torchrun \
    --nnodes="$SLURM_NNODES" \
    --nproc_per_node=8 \
    --rdzv_id="$SLURM_JOB_ID" \
    --rdzv_backend=c10d \
    --rdzv_endpoint="$HEAD:29500" \
    train.py --config configs/vit_large.yaml
```

Từng phần làm gì:

- `SLURM_JOB_NODELIST` là một dạng viết gọn như `gpu[01-02]`. `scontrol show hostnames` viết nó ra đầy đủ, mỗi dòng một tên, `gpu01` và `gpu02`, rồi `head -n 1` lấy tên đầu tiên. Vậy `HEAD` là `gpu01`.
- `srun` chạy lệnh một lần cho mỗi task, nên với `--ntasks-per-node=1` thì mỗi node chạy một lần. Tùy phiên bản Slurm, `srun` có thể bỏ qua dòng `--cpus-per-task` ở đầu script, và khi đó các tiến trình của bạn nhận được ít nhân hơn. Ghi lại nó sau `srun` thì phiên bản nào cũng chạy đúng.
- Các tùy chọn `--rdzv` mô tả điểm hẹn. Điểm hẹn là cổng 29500 trên node đầu tiên (cổng trống nào cũng được). `--rdzv_id` là tên của cuộc hẹn này, ở đây dùng ID job để hai job không bị lẫn vào nhau, còn `c10d` là phương thức có sẵn trong PyTorch.
- Tại điểm hẹn, hai chương trình `torchrun` thống nhất các rank. Sau đó mỗi chương trình khởi chạy 8 tiến trình huấn luyện, gọi là các *worker*, và cho chúng biết số của mình qua các biến môi trường `RANK` (global rank), `LOCAL_RANK` và `WORLD_SIZE`, ở đây là 16. Trong `train.py`, lời gọi `torch.distributed.init_process_group()` đọc các biến này.

Bạn cũng có thể không dùng `torchrun` mà để Slurm khởi chạy mọi tiến trình, với `--ntasks-per-node=8`, `--gres=gpu:8` và `srun python train.py`. Slurm cho mỗi tiến trình biết số của nó dưới những tên khác. Khi đó code Python của bạn lấy global rank từ `SLURM_PROCID`, local rank từ `SLURM_LOCALID` và world size từ `SLURM_NTASKS`, còn điểm hẹn thì bạn tự đặt trong `MASTER_ADDR` (node đầu tiên) và `MASTER_PORT`. (Đừng kết hợp cách này với `--gpus-per-task=1`: khi đó mỗi tiến trình chỉ thấy GPU của riêng nó, dưới tên `cuda:0`, và dùng local rank làm số thiết bị sẽ báo lỗi "invalid device ordinal".) PyTorch Lightning, một thư viện đảm nhận thay vòng lặp huấn luyện, tự đọc những biến này. Cả hai cách đều chạy được, nhưng đừng trộn chúng với nhau: 8 task mỗi node, task nào cũng chạy `torchrun --nproc_per_node=8`, sẽ khởi chạy 8 × 8 = 64 tiến trình trên một node chỉ có 8 GPU.

Khi một job nhiều node bị treo lúc khởi động, nguyên nhân gần như luôn là mạng giữa các node chứ không phải mô hình của bạn. NCCL là thư viện gửi dữ liệu giữa các GPU. Hãy đặt `NCCL_DEBUG=INFO` rồi đọc trong log xem nó đã chọn kết nối mạng nào của máy (xem [[NVLink, PCIe and Interconnects]]). Cũng hãy kiểm tra xem các node khác có tìm được node đầu tiên qua tên của nó không, chẳng hạn bằng `ping gpu01`.

## Giới hạn thời gian và requeue {#time-limits-and-requeueing}

Giả sử partition cho phép 24 giờ mà lần chạy của bạn cần 70 giờ. Khi đó hãy chia nó thành ba job, 24 + 24 + 22 giờ, job sau chạy tiếp từ chỗ job trước dừng lại. Muốn vậy, việc huấn luyện phải **tiếp tục được** (resumable):

1. Lưu checkpoint đều đặn, chẳng hạn 30 phút một lần. Checkpoint phải chứa mọi thứ mà việc huấn luyện cần để chạy tiếp: các trọng số, trạng thái của optimizer, lịch learning rate, số thứ tự của bước, trạng thái của các bộ sinh số ngẫu nhiên (RNG) và vị trí trong tập dữ liệu. Trước hết hãy ghi nó vào một file tạm, rồi đổi tên file này thành tên của checkpoint cũ. Nếu job bị kill trong lúc đang ghi, chỉ có file tạm bị hỏng. Bản thân việc đổi tên không thể dừng giữa chừng, miễn là hai tên nằm trên cùng một hệ thống file; vì thế nó được gọi là thao tác *nguyên tử* (atomic).
2. Khi khởi động, nếu đã có checkpoint thì nạp nó và chạy tiếp từ bước đã lưu. Như vậy bạn dùng được cùng một lệnh cho job đầu tiên và cho mọi job sau đó.

Khi một job bị kill, phần việc làm từ checkpoint cuối cùng đến lúc đó sẽ mất. Với checkpoint mỗi 30 phút, bạn mất tối đa 30 phút, trung bình là 15 phút. 30 phút của một job 24 giờ là 0.5 / 24, khoảng 2%.

Bạn có thể tránh được cả phần mất mát đó, vì Slurm có thể báo trước cho job khi sắp hết giờ. `--signal=B:USR1@300` gửi tín hiệu SIGUSR1 vào lúc 300 giây (5 phút) trước khi hết thời gian. Chữ `B` nghĩa là tín hiệu được gửi tới chính batch script. SIGUSR1 không có ý nghĩa cố định; nó được dành sẵn để các chương trình tự dùng theo ý mình. Script bắt tín hiệu, bảo Python lưu checkpoint, rồi đưa job trở lại hàng đợi bằng `scontrol requeue`:

```bash
#!/bin/bash
#SBATCH --job-name=vit-long
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@300            # gửi SIGUSR1 tới batch shell 5 phút trước giới hạn
#SBATCH --requeue                      # cho phép đưa job này trở lại hàng đợi
#SBATCH --output=logs/%x-%j.out
#SBATCH --open-mode=append             # tiếp tục ghi nối vào cùng file log sau khi requeue

source ~/projects/vit/.venv/bin/activate

python -u train.py --resume auto &     # chạy nền để shell có thể phản ứng với tín hiệu
PID=$!

on_usr1() {
    echo "time limit close: checkpoint and requeue"
    kill -USR1 "$PID"                  # train.py bắt SIGUSR1, lưu checkpoint, rồi thoát
    wait "$PID"
    scontrol requeue "$SLURM_JOB_ID"   # cùng ID job đó quay lại hàng đợi
}
trap on_usr1 USR1

wait "$PID"                            # trả về sớm khi tín hiệu tới, rồi trap chạy
```

Năm phút trước giới hạn, những việc sau xảy ra: tín hiệu tới, lệnh `wait` cuối cùng trả về, trap chạy `on_usr1`, Python lưu checkpoint rồi thoát, và job quay lại hàng đợi. `trap on_usr1 USR1` bảo bash chạy hàm `on_usr1` khi SIGUSR1 tới. Có hai chi tiết giúp cách này hoạt động:

1. Python phải chạy ở chế độ nền. Bash chỉ chạy trap giữa hai lệnh, nên nếu Python chạy ở tiền cảnh, trap sẽ phải chờ đến khi Python chạy xong, lúc đó đã quá muộn. Với `&`, Python chạy nền, `$!` cho biết PID của nó, còn chính bash thì đứng chờ ở `wait`. Tín hiệu ngắt `wait` ngay lập tức.
2. `train.py` phải tự xử lý SIGUSR1. Ví dụ, một callback `signal.signal(signal.SIGUSR1, handler)` đặt một cờ. Vòng lặp huấn luyện kiểm tra cờ này sau mỗi bước, và nếu cờ đã được đặt thì lưu checkpoint rồi thoát gọn gàng (bài [[Processes and Resources]] có sẵn đoạn code như vậy).

Năm phút đó phải đủ để làm xong bước hiện tại và ghi checkpoint. Hãy đo xem checkpoint của bạn mất bao lâu, và tăng con số 300 giây nếu cần.

Nếu bạn khởi chạy huấn luyện bằng `torchrun` trên một node, `$PID` là chính `torchrun` chứ không phải code huấn luyện của bạn. SIGUSR1 sẽ kết thúc `torchrun` trước khi worker nào kịp lưu. Thay vào đó, hãy gửi tín hiệu tới các tiến trình con của nó, tức các worker: `pkill -USR1 -P "$PID"`. Các worker cũng phải dừng ở cùng một bước. Nếu một worker thấy tín hiệu sớm hơn các worker khác một bước rồi thoát, các worker kia sẽ chờ gradient của nó mãi mãi. Vì vậy sau mỗi bước, hãy để các worker gộp cờ của mình bằng một phép all-reduce, phép toán cho tất cả cùng một kết quả ([[Collective Communication]]): chỉ cần một cờ được đặt thì tất cả cùng lưu rồi dừng.

Nếu cluster của bạn không cho requeue, hãy nối chuỗi các job: `sbatch --dependency=afterany:<previous job ID> train.sbatch` gửi phần tiếp theo để nó bắt đầu khi phần trước kết thúc, và `--resume auto` sẽ nhặt checkpoint mới nhất.

## Làm người dùng tử tế trên cluster dùng chung {#being-a-good-citizen-on-a-shared-cluster}

Trong lúc bạn giữ một GPU, có thể người khác đang chờ nó. Phần lớn các quy tắc sau xuất phát từ đó:

- **Không chạy gì nặng trên login node.** Không huấn luyện, không cài những package phải biên dịch lâu khi `pip install`, không tiền xử lý cả một tập dữ liệu. Hãy dùng một job tương tác cho những việc này.
- **Xin đúng những gì bạn dùng.** Kiểm tra bằng `seff` hoặc `sacct` sau lần chạy đầu tiên, rồi thu nhỏ bộ nhớ, số nhân và thời gian về con số thực cộng một khoảng dư. Bộ nhớ và nhân CPU bạn giữ mà không dùng không làm job nhanh hơn, và mọi người phải chờ lâu hơn, kể cả chính bạn.
- **Thử nhỏ trước khi gửi lớn.** Chạy một job ngắn trên partition `debug` với `--time=0:15:00` trước khi gửi một array 50 task, để một lỗi gõ nhầm lộ ra sau hai phút, thay vì lộ ra năm mươi lần sau nhiều giờ xếp hàng.
- **Giới hạn số task chạy đồng thời của array** bằng `%N`, và đừng gửi hàng nghìn job rất ngắn. Bộ lập lịch phải xử lý từng job một, nên nó chậm đi với tất cả mọi người. Hãy gom nhiều lần chạy ngắn vào một job.
- **Để ý các hệ thống file.** Thư mục home thường nhỏ và có sao lưu; hệ thống file scratch hay project, dành cho tập dữ liệu và checkpoint, thì lớn và không được sao lưu. Cả hai đều được truy cập qua mạng. Bản thân các node thường có ổ đĩa cục bộ nhanh (đôi khi được cấp cho job dưới dạng `$TMPDIR` hoặc nằm trong `/scratch`). Với tập dữ liệu gồm nhiều file nhỏ, hãy chép nó vào ổ cục bộ khi job bắt đầu, thay vì đọc hàng triệu file qua hệ thống file mạng, việc làm chậm hệ thống đó với tất cả mọi người. Hãy xóa những gì bạn không cần. Tên gọi và quy định mỗi cluster một khác, nên hãy đọc tài liệu của cluster bạn dùng.
- **Trả lại phiên tương tác** ngay khi bạn ngừng làm việc, và hủy những job bạn biết là đã hỏng.

## Tóm tắt nhanh {#cheat-sheet}

Các lệnh dưới đây bao quát công việc hằng ngày với Slurm; thay 4815162 bằng ID job của bạn.

| lệnh | tác dụng |
|---|---|
| `sinfo` | các partition, giới hạn và trạng thái node |
| `squeue -u $USER` | các job đang chờ và đang chạy của bạn, kèm lý do |
| `squeue -u $USER --start` | thời điểm bắt đầu ước tính của các job đang chờ |
| `sbatch train.sbatch` | gửi một batch script |
| `sbatch --partition=debug --time=0:15:00 train.sbatch` | chạy thử nhanh cùng script đó |
| `scancel 4815162` | hủy một job (hoặc cả một array) |
| `scancel -u $USER --state=PENDING` | hủy mọi job đang chờ của bạn |
| `scontrol show job 4815162` | toàn bộ chi tiết của một job |
| `sacct -j 4815162 --format=JobID,State,Elapsed,MaxRSS` | một job đã xong kết thúc thế nào và bộ nhớ đỉnh của nó |
| `seff 4815162` | hiệu suất dùng CPU và bộ nhớ của một job đã xong |
| `srun --gres=gpu:1 --time=1:00:00 --pty bash` | shell tương tác trên một node GPU |
| `#SBATCH --array=0-9%4` | 10 task trong array, mỗi lúc 4 task; chỉ số nằm trong SLURM_ARRAY_TASK_ID |
| `sbatch --dependency=afterok:4815162 eval.sbatch` | bắt đầu sau khi một job khác thành công |
| `scontrol show hostnames "$SLURM_JOB_NODELIST"` | khai triển danh sách node của một job |
| `#SBATCH --signal=B:USR1@300` | báo cho script 5 phút trước khi hết giờ |
| `scontrol requeue 4815162` | đưa một job trở lại hàng đợi |

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Script đánh giá của bạn chỉ được bắt đầu sau khi job huấn luyện 4815162 kết thúc thành công. Bạn gõ lệnh gì?</summary>

`sbatch --dependency=afterok:4815162 eval.sbatch`. Job đánh giá chờ trong hàng đợi và chỉ chạy nếu job huấn luyện kết thúc với exit code 0; nếu dùng `afterany` thì nó chạy bất kể job huấn luyện kết thúc ra sao.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong đợt quét learning rate ở bài này, với `LRS=(1e-4 3e-4 1e-3)` và `SEEDS=(0 1 2)`, task 7 của job array chạy cấu hình nào?</summary>

`7 / 3 = 2` (chia lấy phần nguyên) và `7 % 3 = 1`, nên nó chạy `lr=1e-3` với `seed=1` (xem [Job array cho nhiều seed và các đợt quét](#job-arrays-for-seeds-and-sweeps)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">`squeue -u $USER` cho thấy job của bạn ở trạng thái `PD` với lý do `(QOSMaxGRESPerUser)`. Điều đó nghĩa là gì, và cứ chờ thì có được không?</summary>

Bạn đã chạm giới hạn số GPU cho mỗi người dùng, nên job đang bị chính các job khác của bạn chặn lại, chứ không phải do thiếu GPU trống. Nó sẽ tự chạy khi một job khác của bạn kết thúc; muốn nhanh hơn thì chỉ có cách hủy hoặc chờ xong một trong các job đó.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn nộp một script mới, vài giây sau nó biến mất khỏi `squeue` và không hề có file log nào. Bạn kiểm tra gì trước tiên?</summary>

Kiểm tra thư mục trong `--output` có tồn tại và ghi được không. Trước bản 23.02, Slurm không tự tạo thư mục này, và một job không mở được file log sẽ thất bại mà không ghi lại gì. Hãy chạy `mkdir -p logs` trước `sbatch`, và dùng `sacct -j JOBID` để xem job đã kết thúc ở trạng thái nào.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao một job khai `--time` trung thực là 2 giờ thường được chạy sớm hơn chính job đó khi xin 72 giờ?</summary>

Nhờ backfill. Khi bộ lập lịch đang giữ trống các node cho một job lớn sẽ chạy sau, nó cho các job nhỏ chạy ngay trên đó nếu giới hạn thời gian của chúng cho thấy chúng sẽ xong trước lúc giữ chỗ ấy. Giới hạn 2 giờ lọt vừa khoảng trống như vậy; giới hạn 72 giờ thì không, nên job đó phải chờ đến lượt (Hình 2).

</details>

## Tìm hiểu thêm {#learn-more}

- [Slurm documentation](https://slurm.schedmd.com/): "Quick Start User Guide" cho các khái niệm, và các trang man của `sbatch`, `srun`, `squeue` và `sacct`, liệt kê mọi tùy chọn và định dạng output dùng trong bài (trên cluster cũng có `man sbatch`).
- [Slurm job arrays](https://slurm.schedmd.com/job_array.html): cú pháp array, giới hạn số task đồng thời, mẫu tên file và cách hủy từng task riêng.
- [PyTorch: torchrun (Elastic Launch)](https://pytorch.org/docs/stable/elastic/run.html): các tùy chọn rendezvous và các biến môi trường mà mỗi worker nhận được.
- Hướng dẫn sử dụng của chính cluster bạn dùng: tên partition, account, loại GPU, đường dẫn scratch và chính sách mỗi nơi một khác, và đó là nguồn chính thức duy nhất cho những thông tin này.
- [The Missing Semester of Your CS Education](https://missing.csail.mit.edu/): bài giảng mở đầu về shell trình bày phần bash bạn cần cho batch script.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** FIFO so với backfill trên một partition 16 GPU mô phỏng. Sáu mươi job đến ngẫu nhiên trong 36 giờ, xin từ 1 đến 16 GPU (phần lớn là 1 hoặc 2), chạy từ 15 phút đến 24 giờ (một nửa số job chạy dưới khoảng 3 giờ) và đặt <code>--time</code> bằng 1.3 lần thời gian chạy thật, nên một job 10 giờ xin 13 giờ.

Mọi giá trị trung bình trong (a) và (b) là của riêng bộ job này.

(a) Vào trước, ra trước (FIFO) nghiêm ngặt: khi job ở đầu hàng đợi cần nhiều GPU hơn số đang trống, mọi job phía sau đều phải chờ, và GPU ngồi không (màu trắng). Thời gian chờ trung bình 22.9 h; job cuối kết thúc ở 78 h; GPU bận 63% thời gian.

(b) Backfill trên cùng các job đó: bộ lập lịch vẫn giữ chỗ GPU cho job ở đầu hàng, nhưng cho các job phía sau chạy vào các khoảng trống khi giới hạn thời gian của chúng cho thấy chúng sẽ xong trước thời điểm đã giữ chỗ. Thời gian chờ trung bình 8.9 h; xong ở 64 h; GPU bận 75% thời gian.

(c) Cùng phép so sánh, lấy trung bình trên 200 tổ hợp job ngẫu nhiên, khi ngày càng nhiều job xin mức tối đa 72 giờ của partition. Backfill chỉ tận dụng được một khoảng trống nếu giới hạn của job vừa với nó, nên thời gian chờ trung bình tăng từ 7.1 h khi không job nào xin thừa (FIFO: 20.5 h) lên 17.4 h khi mọi job đều xin 72 giờ, và thời gian chờ trung bình của các job 1 đến 2 GPU, chính là những job được backfill giúp nhiều nhất, tăng từ 4.8 h lên 15.6 h.

</div>
