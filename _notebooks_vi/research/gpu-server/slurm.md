---
title: Job Schedulers and Slurm
subtitle: "Bộ lập lịch job và Slurm"
updated: 2027-01-01
order: 5
tags: [gpu-server, slurm]
aliases: [Slurm, sbatch, srun, Cluster]
---

> **Vì sao quan trọng?** Trên cluster của trường đại học hay công ty, hàng trăm người dùng chung vài trăm GPU. Bạn không đăng nhập vào một máy GPU rồi chạy Python; bạn mô tả job (bao nhiêu GPU, bao nhiêu CPU, bao nhiêu bộ nhớ, chạy trong bao lâu) và một bộ lập lịch (scheduler) quyết định job chạy khi nào và ở đâu. Slurm là bộ lập lịch trên hầu hết các cluster học thuật. Nắm vững nó thì job của bạn bắt đầu sớm hơn, một đợt quét 50 lần chạy chỉ cần một lệnh, huấn luyện nhiều node khởi động đúng cách, và giới hạn thời gian 24 giờ không còn giết chết một lần chạy kéo dài 3 ngày.

**Cần biết trước:** [[tmux and Long-Running Jobs]] · [[Users, Permissions and Scripts]] · [[CUDA, Drivers and Python Environments]] · [[Data Parallelism]] · [[Collective Communication]]<br>**Đọc tiếp:** [[Hyperparameter Tuning]] · [[Experiments and Statistics]] · [[Git on the Command Line]] · [[Containers and Docker]]
{: .nb-path}

## Vì sao cluster cần bộ lập lịch {#why-clusters-use-a-scheduler}

Hãy hình dung một server của phòng lab có 8 GPU và năm sinh viên, không có quy tắc nào. Hai bạn cùng lúc chạy job trên GPU 0 và cả hai đều hết bộ nhớ. Một bạn khởi động 8 lần chạy vào chiều thứ Sáu và chiếm mọi GPU suốt cuối tuần. Job của ai đó đang dùng GPU 3 trong khi `nvidia-smi` lại hiện GPU đó trống, vì job đang ở giữa hai epoch. Trên một cluster có hàng trăm người dùng thì cách này hoàn toàn không chạy nổi.

**Bộ lập lịch** thay cảnh "ai nhanh thì được" bằng một hàng đợi:

- **Đặt chỗ.** Mỗi job khai báo nó cần gì. Trong lúc job chạy, các GPU, nhân CPU và bộ nhớ đó chỉ thuộc về riêng nó. Slurm bắt buộc điều này: job của bạn chỉ thấy các GPU của chính nó (Slurm đặt `CUDA_VISIBLE_DEVICES`, và trên đa số cluster thì cgroup, một tính năng của kernel Linux giới hạn những gì một tiến trình được dùng, giấu các GPU còn lại), còn job nào dùng quá bộ nhớ đã xin sẽ bị giết, thay vì làm chậm các job bên cạnh.
- **Xếp hàng.** Nếu tài nguyên đang bận, job sẽ chờ chứ không thất bại. Bạn có thể gửi job lúc nửa đêm rồi đi ngủ.
- **Chia sẻ công bằng** (fair share). Độ ưu tiên giảm với những người dùng và nhóm gần đây đã dùng nhiều, và tăng với những ai chưa dùng, nên không ai độc chiếm cluster được lâu.
- **Giới hạn.** Mỗi partition có thời gian chạy tối đa (thường từ 24 đến 72 giờ) để hàng đợi luôn di chuyển, cộng thêm hạn mức cho mỗi người dùng về số GPU hay số job đang chạy.

Cái giá phải trả là bạn phải nói trước mình cần gì, và phải chờ trong hàng đợi. Phần còn lại của bài này nói về cách trả cái giá đó một cách khôn ngoan.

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
<figcaption>Hình 1. Bạn làm việc trên login node và gửi job; controller giữ một hàng đợi theo độ ưu tiên và khởi chạy mỗi job trên các compute node của partition mà job đó yêu cầu, giữ chỗ đúng số GPU, nhân CPU và bộ nhớ đã xin. Ở đây job 101 xin trọn hai node nên phải chờ dù <code>gpu04</code> đang trống. Job 102 chỉ cần hai GPU, nên backfill (ở dưới) có thể cho nó chạy trước, trên một node mà job 101 không chờ tới.</figcaption>
</figure>

Các thuật ngữ:

- **Login node**: máy bạn SSH vào ([[SSH and Remote Servers]]). Mọi người dùng chung máy này. Ở đây bạn sửa code, chạy git, gửi job, xem log. Đừng bao giờ huấn luyện hay tiền xử lý dữ liệu lớn ở đây: việc đó làm chậm tất cả những người dùng khác, và quản trị viên sẽ giết các tiến trình (process) như vậy.
- **Compute node**: các máy có GPU (`gpu01`, `gpu02`, ...). Bình thường bạn chỉ tới được chúng thông qua Slurm.
- **Partition**: một nhóm node có tên, với các giới hạn riêng; thực chất nó chính là một hàng đợi, chỉ khác tên gọi. Tên thường gặp: `gpu`, `debug` (giới hạn thời gian ngắn, bắt đầu nhanh), `long`, hoặc mỗi loại GPU một partition (`a100`, `h100`).
- **Job**: một lần gửi, có một ID như `4815162`. Job giữ một **allocation** (phần tài nguyên được cấp): một tập node, GPU, nhân CPU và bộ nhớ trong một khoảng thời gian.
- **Job step**: mỗi lệnh `srun` bên trong một job là một step. Một job có thể chạy nhiều step nối tiếp nhau trên cùng một allocation.
- **Task**: một tiến trình được `srun` khởi chạy. Một job nhiều GPU thường chạy mỗi GPU một task, hoặc mỗi node một task.
- **GRES** (generic resource, tài nguyên tổng quát): cách Slurm đếm GPU. `--gres=gpu:2` xin hai GPU trên mỗi node; `--gres=gpu:a100:2` xin hai GPU thuộc một loại cụ thể (tên loại do cluster của bạn đặt).
- **Account và QOS**: ai bị tính phí cho phần sử dụng (thường là phòng lab của bạn), và một lớp chất lượng dịch vụ (quality of service) có giới hạn riêng. Tài liệu của cluster sẽ cho bạn biết phải khai báo những gì.

## Xem cluster bằng sinfo, squeue và sacct {#checking-the-cluster-with-sinfo-squeue-and-sacct}

Trước khi gửi bất cứ thứ gì, hãy xem tình hình cluster:

```bash
sinfo                                  # các partition, giới hạn thời gian, trạng thái node (idle, mix, alloc, down, drain)
sinfo -p gpu -N -o "%N %G %t %C"       # từng node trong partition gpu: tên, GPU (GRES), trạng thái, CPU alloc/idle/other/total
squeue -u $USER                        # các job của bạn
squeue -p gpu                          # job của mọi người trong partition gpu
squeue -u $USER --start                # Slurm ước tính khi nào các job đang chờ của bạn sẽ bắt đầu
```

`squeue` hiện các cột `JOBID PARTITION NAME USER ST TIME NODES NODELIST(REASON)`. `ST` là trạng thái: `PD` đang chờ (pending), `R` đang chạy (running), `CG` đang kết thúc (completing). Với job đang chờ, cột cuối cho biết lý do nó phải chờ:

- `(Priority)`: có các job khác đứng trước bạn trong hàng đợi.
- `(Resources)`: bạn là người kế tiếp, nhưng tài nguyên chưa trống.
- `(QOSMaxGRESPerUser)` hoặc các lý do tương tự có dạng `...Limit`: bạn đã chạm hạn mức của mỗi người dùng; job sẽ bắt đầu khi một job khác của bạn kết thúc.
- `(ReqNodeNotAvail)`: một node bạn yêu cầu đang hỏng hoặc đã được đặt trước, thường là để bảo trì.

Sau khi job kết thúc, `squeue` quên nó; cơ sở dữ liệu kế toán (accounting) thì vẫn nhớ:

```bash
sacct -j 4815162 --format=JobID,JobName,State,Elapsed,MaxRSS,ExitCode   # chuyện gì đã xảy ra và job dùng bao nhiêu bộ nhớ
sacct -u $USER -S 2026-12-01 --format=JobID,JobName,State,Elapsed     # mọi job của bạn kể từ một ngày
seff 4815162                                                           # hiệu suất dùng CPU và bộ nhớ (nếu có cài)
scontrol show job 4815162                                              # mọi chi tiết của một job đang chờ hoặc đang chạy
scancel 4815162                                                        # hủy một job
```

`State` cho biết job đã kết thúc thế nào: `COMPLETED` (mã thoát 0), `FAILED` (mã thoát khác 0, hãy đọc log), `TIMEOUT` (chạm giới hạn thời gian), `OUT_OF_MEMORY` (dùng quá `--mem`), `CANCELLED`, `NODE_FAIL`. `MaxRSS` là lượng bộ nhớ thường trú (resident memory) đỉnh, con số nên dùng để chọn `--mem` cho lần sau.

`scancel -u $USER` hủy *tất cả* job của bạn, cả đang chạy lẫn đang chờ, mà không hỏi xác nhận. Chỉ dùng khi bạn thật sự muốn vậy; muốn chỉ hủy các job đang chờ thì thêm `--state=PENDING`.

## Viết một script sbatch {#writing-an-sbatch-script}

Một batch script là một bash script bình thường ([[Users, Permissions and Scripts]]) với các dòng `#SBATCH` ở đầu. Với bash, các dòng này chỉ là chú thích; còn `sbatch` đọc chúng như các tùy chọn. Chúng phải nằm trước lệnh thật đầu tiên; các dòng `#SBATCH` nằm sau lệnh đó sẽ bị bỏ qua.

```bash
#!/bin/bash
#SBATCH --job-name=vit-base            # hiện trong squeue; là %x trong tên file bên dưới
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1                     # một tiến trình (tự nó dùng cả hai GPU, hoặc khởi chạy torchrun)
#SBATCH --gres=gpu:2                   # hai GPU trên node này
#SBATCH --cpus-per-task=16             # số nhân CPU cho việc nạp dữ liệu
#SBATCH --mem=64G                      # RAM của host cho cả job trên node này (không phải bộ nhớ GPU)
#SBATCH --time=12:00:00                # giới hạn thời gian thực HH:MM:SS (D-HH:MM:SS nếu tính theo ngày)
#SBATCH --output=logs/%x-%j.out        # %x = tên job, %j = ID job; stdout ghi vào đây
#SBATCH --error=logs/%x-%j.err         # stderr ghi vào đây (bỏ dòng này để gộp vào --output)

set -euo pipefail                      # dừng ở lỗi đầu tiên (giải thích trong bài về script)

source ~/projects/vit/.venv/bin/activate   # đúng môi trường bạn đã thử khi chạy tương tác
cd ~/projects/vit

echo "job $SLURM_JOB_ID on $(hostname), GPUs: $CUDA_VISIBLE_DEVICES"
echo "git commit: $(git rev-parse HEAD)"   # ghi lại chính xác code nào đã chạy
nvidia-smi                                  # ghi thông tin phần cứng vào log

python -u train.py --config configs/vit_base.yaml --num-workers "$SLURM_CPUS_PER_TASK"
```

Gửi nó từ login node rồi theo dõi:

```bash
mkdir -p logs                   # trước bản 23.02, Slurm không tự tạo thư mục này; nếu thiếu, job thất bại mà không có log nào
sbatch train.sbatch             # in ra "Submitted batch job 4815162"
squeue -u $USER                 # PD, rồi R
tail -f logs/vit-base-4815162.out
```

Job bắt đầu trong thư mục mà bạn gửi nó đi, với một bản sao các biến môi trường của bạn tại thời điểm gửi (theo mặc định). Tùy chọn trên dòng lệnh sẽ ghi đè các dòng `#SBATCH`: `sbatch --time=1:00:00 --partition=debug train.sbatch` là một lần chạy thử nhanh với chính script đó.

### Chọn các con số {#choosing-the-numbers}

Mỗi yêu cầu là một sự đánh đổi giữa nhu cầu của job và việc nó được bắt đầu sớm đến đâu:

- **`--gres=gpu:N`**: chỉ xin đúng số mà code thật sự dùng. Một job xin 8 GPU phải chờ đến khi có một node trống đủ 8; một job xin 1 GPU thường được chạy ngay. Hãy đo khả năng mở rộng trước ([[Data Parallelism]]): hai GPU mỗi cái dùng 60% thì tệ hơn cho mọi người so với một GPU dùng 100%.
- **`--cpus-per-task`**: việc nạp dữ liệu chạy trên CPU. Điểm khởi đầu thường gặp là 4 đến 8 nhân mỗi GPU, và đặt `num_workers` của DataLoader bằng đúng con số đó. Đọc `SLURM_CPUS_PER_TASK` trong script như ở trên giúp hai con số này luôn khớp nhau. Nếu [[Monitoring GPUs]] cho thấy GPU được dùng ít, thêm nhân CPU là một trong những việc nên thử đầu tiên.
- **`--mem`**: RAM của host trên mỗi node (dùng `--mem-per-cpu` nếu muốn tính theo từng nhân). Xem `MaxRSS` của lần chạy trước rồi cộng thêm khoảng 20%. Xin quá ít thì job chết với `OUT_OF_MEMORY`; xin quá nhiều thì job phải chờ một node có ngần ấy RAM trống. Lưu ý đây không phải bộ nhớ GPU; bộ nhớ GPU đi kèm với GPU.
- **`--time`**: một ước lượng thực tế cộng thêm một khoảng dư, đừng bao giờ "xin tối đa cho chắc". Lý do là **backfill**: khi bộ lập lịch đang giữ trống vài node cho một job lớn sẽ bắt đầu sau 3 giờ nữa, nó cho các job nhỏ hơn chạy trên những node đó ngay bây giờ, *nếu chúng hứa sẽ xong trong vòng 3 giờ*. Một job khai thật giới hạn 2 giờ sẽ được backfill và chạy ngay; cũng job đó mà khai giới hạn 72 giờ thì phải chờ đến lượt.

Hình 2 cho thấy cả hai hiệu ứng trên một cluster mô phỏng nhỏ: backfill làm gì với hàng đợi, và xin thừa thời gian làm mất tác dụng của nó ra sao.

<figure class="nb-fig">
<img src="/assets/img/notebook/slurm-backfill-simulation.png" alt="Ba panel. a và b: biểu đồ Gantt của cùng 60 job trên 16 GPU trong 80 giờ, mỗi GPU một hàng, mỗi job là một thanh có màu theo số GPU nó dùng (1, 2, 4, 8 hoặc 16). Với FIFO (a) có những khoảng trắng dài trong khi hàng đợi chờ một job lớn, job cuối kết thúc ở giờ thứ 78, thời gian chờ trung bình 22.9 giờ. Với backfill (b) các job nhỏ lấp vào các khoảng trống và mọi thứ xong ở giờ thứ 64, thời gian chờ trung bình 8.9 giờ. c: thời gian chờ trung bình theo phần trăm số job xin mức tối đa 72 giờ thay vì một giới hạn sát với thời gian chạy thật; FIFO giữ ở 20.5 giờ, backfill tăng từ 7.1 giờ ở 0% lên 17.4 giờ ở 100%, và với job 1 đến 2 GPU thì từ 4.8 lên 15.6 giờ." loading="lazy">
<figcaption>Hình 2. Sáu mươi job mô phỏng trên 16 GPU; màu trắng là GPU rảnh. (a) Vào trước, ra trước: khi job đầu hàng cần nhiều GPU hơn số đang trống, mọi job phía sau đều phải chờ (trung bình 22.9 h). (b) Backfill: các job nhỏ chạy vào khoảng trống trong khi job lớn vẫn được giữ chỗ (8.9 h). (c) Backfill cần giới hạn thời gian trung thực: càng nhiều job xin mức tối đa 72 giờ, mọi job càng phải chờ lâu, nhất là các job nhỏ. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Hình vẽ riêng cho notebook này (mô phỏng với random seed cố định; một bộ lập lịch đơn giản hóa, không phải bản thân Slurm).</span></figcaption>
</figure>

## Job array cho nhiều seed và các đợt quét {#job-arrays-for-seeds-and-sweeps}

Để chạy cùng một script với năm seed, hoặc trên một lưới các giá trị learning rate, hãy gửi một **job array** thay vì năm mươi job riêng lẻ. Mỗi phần tử là một job bình thường, có chỉ số riêng trong `SLURM_ARRAY_TASK_ID`:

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

Hãy tự tính tay phép toán chỉ số một lần: task 5 có `5 / 3 = 1` (chia lấy phần nguyên) và `5 % 3 = 2`, nên nó chạy `lr=3e-4, seed=2`. Mỗi cặp (lr, seed) xuất hiện đúng một lần.

Với một tập cấu hình không đều đặn, hãy ghi mỗi lần chạy một dòng tham số vào một file văn bản, rồi lấy dòng số `i + 1`:

```bash
ARGS=$(sed -n "$(( SLURM_ARRAY_TASK_ID + 1 ))p" sweep.txt)   # dòng i+1 của sweep.txt
python -u train.py $ARGS                                       # cố ý không đặt trong dấu nháy: để tách thành các tham số riêng
```

Phần `%4` là phần "lịch sự": đợt quét không bao giờ chiếm quá 4 GPU, phần còn lại của array chờ trong hàng đợi. `scancel 4815170` hủy cả array; `scancel 4815170_3` chỉ hủy task 3. Chuyện seed, cần bao nhiêu lần chạy và so sánh chúng thế nào nằm trong bài [[Experiments and Statistics]]; cách chọn lưới tìm kiếm nằm trong [[Hyperparameter Tuning]].

Các job cũng có thể phụ thuộc vào nhau: `sbatch --dependency=afterok:4815162 eval.sbatch` chỉ bắt đầu bước đánh giá sau khi job 4815162 hoàn tất thành công (`afterany` thì chờ job kết thúc theo bất kỳ cách nào, thành công hay không).

## Phiên tương tác với srun {#interactive-sessions-with-srun}

Khi debug, bạn muốn có một shell trên node GPU chứ không phải một batch job:

```bash
srun --partition=debug --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=1:00:00 --pty bash
# dấu nhắc đổi sang compute node; nvidia-smi hiện đúng một GPU của bạn
python train.py --max-steps 50        # thử nghiệm
exit                                  # trả lại allocation ngay lập tức
```

`--pty` gắn một terminal vào để shell có thể tương tác. Allocation kéo dài đến khi bạn thoát hoặc hết thời gian, và nó bị tính vào phần fair share của bạn trong suốt thời gian đó, dù bạn có gõ phím hay không. Để một GPU tương tác ngồi không cả buổi chiều là cách lãng phí cluster phổ biến nhất. Hãy chạy `srun` bên trong tmux trên login node để rớt kết nối không làm mất phiên, và thoát ngay khi làm xong. (`salloc` là lệnh liên quan: nó cấp phát tài nguyên rồi cho bạn một shell, từ đó `srun` khởi chạy các step trên allocation. Mặc định shell này nằm trên login node; một số cluster cấu hình để nó mở ngay trên compute node.)

Nhiều cluster còn cho phép SSH vào một compute node *khi bạn đang có job chạy trên đó*, rất tiện để chạy `nvidia-smi` hay `py-spy` bên cạnh một batch job. Quyền truy cập hết khi job kết thúc.

## Huấn luyện nhiều node với torchrun {#multi-node-training-with-torchrun}

Huấn luyện phân tán ([[Data Parallelism]], [[Collective Communication]]) cần mỗi GPU một tiến trình. Với 2 node, mỗi node 8 GPU, ta có 16 tiến trình. Mỗi tiến trình phải biết bốn điều:

- **world size**, tức tổng số tiến trình: 2 × 8 = 16;
- **local rank** (rank cục bộ), tức số thứ tự của nó trên node của mình, từ 0 đến 7. Số này quyết định tiến trình dùng GPU nào;
- **global rank** (rank toàn cục), tức số thứ tự của nó trong tất cả các tiến trình, từ 0 đến 15. Ví dụ, local rank 3 trên node thứ hai là global rank 8 + 3 = 11;
- địa chỉ của một **điểm hẹn** (rendezvous), nơi các tiến trình gặp nhau khi khởi động.

Slurm biết những node nào thuộc về job; bạn chỉ cần chuyển thông tin này cho PyTorch. Cách làm thường gặp là chạy **mỗi node một `torchrun`**, và mỗi `torchrun` khởi chạy mỗi GPU một tiến trình:

```bash
#!/bin/bash
#SBATCH --job-name=vit-large-2n
#SBATCH --partition=gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1            # mỗi node một launcher torchrun
#SBATCH --gres=gpu:8                   # 8 GPU trên mỗi node
#SBATCH --cpus-per-task=64             # mọi nhân CPU cho launcher và 8 worker của nó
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

- `SLURM_JOB_NODELIST` là một danh sách nén kiểu `gpu[01-02]`; `scontrol show hostnames` khai triển nó ra mỗi dòng một tên, và `head -n 1` lấy tên đầu tiên.
- `srun` chạy lệnh một lần cho mỗi task, nên với `--ntasks-per-node=1` thì mỗi node chạy một lần. Tùy phiên bản Slurm, `srun` có thể không kế thừa `--cpus-per-task` từ batch script; truyền nó một cách tường minh thì luôn an toàn.
- Mỗi `torchrun` gặp các torchrun khác tại `HEAD:29500` (cổng trống nào cũng được), chúng thống nhất các rank, rồi mỗi torchrun khởi chạy 8 worker với `RANK`, `LOCAL_RANK` và `WORLD_SIZE` được đặt sẵn trong môi trường, để `torch.distributed.init_process_group()` đọc. Ở đây world size là 2 × 8 = 16.

Cách thay thế là để Slurm khởi chạy mọi tiến trình: `--ntasks-per-node=8` cùng `--gres=gpu:8`, `srun python train.py`, và trong Python đặt rank từ `SLURM_PROCID`, local rank từ `SLURM_LOCALID`, world size từ `SLURM_NTASKS`, cộng thêm `MASTER_ADDR` và `MASTER_PORT`. (Đừng kết hợp cách này với `--gpus-per-task=1`: khi đó mỗi tiến trình chỉ thấy GPU của riêng nó, dưới tên `cuda:0`, và dùng local rank làm số thiết bị sẽ báo lỗi "invalid device ordinal".) Các thư viện như PyTorch Lightning tự nhận ra những biến này. Cả hai cách đều ổn; chỉ đừng trộn chúng với nhau (`srun` với 8 task mỗi node, mà task nào cũng chạy `torchrun --nproc_per_node=8`, sẽ khởi chạy 64 tiến trình trên mỗi node).

Khi một job nhiều node bị treo lúc khởi động, nguyên nhân gần như luôn là mạng giữa các node chứ không phải mô hình của bạn: hãy đặt `NCCL_DEBUG=INFO` rồi đọc xem NCCL đã chọn card mạng nào (xem [[NVLink, PCIe and Interconnects]]), và kiểm tra xem các node khác có phân giải được tên của node đầu tiên không.

## Giới hạn thời gian và requeue {#time-limits-and-requeueing}

Partition cho phép 24 giờ; lần chạy của bạn cần 70 giờ. Cách giải không bao giờ là xin ngoại lệ, mà là làm cho việc huấn luyện **tiếp tục được** (resumable) và để nó chạy thành một chuỗi job:

1. Lưu một checkpoint (mô hình, optimizer, LR scheduler, bộ đếm bước, trạng thái RNG, vị trí của data loader) sau mỗi N phút. Ghi nó vào một file tạm rồi đổi tên đè lên file cũ, để một job bị giết giữa chừng lúc đang ghi không bao giờ để lại một checkpoint "mới nhất" bị hỏng: trên cùng một hệ thống file, đổi tên là thao tác nguyên tử (atomic).
2. Khi khởi động, nếu đã có checkpoint thì nạp nó và chạy tiếp từ bước đã lưu. Như vậy chạy lại đúng lệnh đó luôn cho kết quả đúng, dù đó là lần khởi động đầu tiên hay lần thứ năm.

Bạn mất bao nhiêu? Nếu job chết vào một thời điểm ngẫu nhiên, trung bình mất nửa khoảng cách giữa hai checkpoint; tối đa là một khoảng. Với checkpoint mỗi 30 phút, bạn mất tối đa 30 phút của một job 24 giờ, khoảng 2%.

Bạn có thể tránh được cả phần mất mát đó: Slurm có thể báo trước cho job khi sắp hết giờ. `--signal=B:USR1@300` gửi tín hiệu SIGUSR1 tới batch script 300 giây trước khi hết thời gian. Script bắt tín hiệu, bảo Python lưu checkpoint, rồi đưa job trở lại hàng đợi bằng `scontrol requeue`:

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

Năm phút trước giới hạn, những việc sau xảy ra: tín hiệu tới, lệnh `wait` cuối cùng trả về, trap chạy `on_usr1`, Python lưu checkpoint rồi thoát, và job quay lại hàng đợi. Có hai chi tiết giúp cách này hoạt động:

1. Python phải chạy ở chế độ nền. Bash chỉ chạy trap giữa hai lệnh, nên nếu Python chạy ở tiền cảnh, trap sẽ phải chờ đến khi Python chạy xong, lúc đó đã quá muộn. Với `&`, Python chạy nền, `$!` cho biết PID của nó, còn chính bash thì đứng chờ ở `wait`. Tín hiệu ngắt `wait` ngay lập tức.
2. `train.py` phải tự xử lý SIGUSR1. Ví dụ, một callback `signal.signal(signal.SIGUSR1, handler)` đặt một cờ. Vòng lặp huấn luyện kiểm tra cờ này sau mỗi bước, và nếu cờ đã được đặt thì lưu checkpoint rồi thoát gọn gàng (bài [[Processes and Resources]] có sẵn đoạn code như vậy).

Năm phút là khoảng dư để ghi một checkpoint lớn; hãy tăng lên với các mô hình lớn trên hệ thống file chậm.

Nếu bạn khởi chạy huấn luyện bằng `torchrun` trên một node, `$PID` là tiến trình launcher, và SIGUSR1 sẽ giết nó trước khi worker nào kịp lưu. Thay vào đó, hãy gửi tín hiệu tới các tiến trình con của nó, tức các worker: `pkill -USR1 -P "$PID"`. Các worker cũng phải dừng ở cùng một bước, nên hãy để chúng thống nhất cờ dừng bằng một phép all-reduce; nếu không, một số worker sẽ bị treo trong một collective mà các worker khác đã rời đi.

Nếu cluster của bạn không cho requeue, hãy nối chuỗi các job: `sbatch --dependency=afterany:<previous job ID> train.sbatch` gửi phần tiếp theo để nó bắt đầu khi phần trước kết thúc, và `--resume auto` sẽ nhặt checkpoint mới nhất.

## Làm người dùng tử tế trên cluster dùng chung {#being-a-good-citizen-on-a-shared-cluster}

Phần lớn phép lịch sự trên cluster đều xuất phát từ một thực tế: mỗi tài nguyên bạn đang giữ là thứ mà người khác đang phải chờ:

- **Không chạy gì nặng trên login node.** Không huấn luyện, không chạy những lần `pip install` phải build lâu, không tiền xử lý cả một tập dữ liệu. Hãy dùng một job tương tác.
- **Xin đúng những gì bạn dùng.** Kiểm tra bằng `seff` hoặc `sacct` sau lần chạy đầu tiên, rồi thu nhỏ bộ nhớ, số nhân và thời gian về con số thực cộng một khoảng dư. Xin thừa không làm job của bạn nhanh hơn; nó chỉ khiến mọi người chờ lâu hơn, kể cả chính bạn.
- **Thử nhỏ trước khi gửi lớn.** Chạy một job ngắn trên partition `debug` với `--time=0:15:00` trước khi gửi một array 50 task, để một lỗi gõ nhầm lộ ra sau hai phút, thay vì lộ ra năm mươi lần sau nhiều giờ xếp hàng.
- **Giới hạn số task chạy đồng thời của array** bằng `%N`, và đừng gửi hàng nghìn job tí hon; hãy gom nhiều lần chạy ngắn vào một job.
- **Để ý các hệ thống file.** Thư mục home thường nhỏ và có sao lưu; hệ thống file scratch hay project thì lớn và không được sao lưu; các node thường có ổ đĩa cục bộ nhanh (đôi khi được cấp cho job dưới dạng `$TMPDIR` hoặc nằm trong `/scratch`). Với tập dữ liệu gồm nhiều file nhỏ, hãy chép nó vào ổ cục bộ khi job bắt đầu, thay vì đọc hàng triệu file qua hệ thống file mạng, việc làm chậm hệ thống đó với tất cả mọi người. Xóa những gì bạn không cần; tên gọi và chính sách mỗi nơi một khác, nên hãy đọc tài liệu của cluster bạn dùng.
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

**Hình 2: toàn bộ số đo.** FIFO so với backfill trên một partition 16 GPU mô phỏng. Sáu mươi job đến ngẫu nhiên trong 36 giờ, xin từ 1 đến 16 GPU (phần lớn là 1 hoặc 2), chạy từ 15 phút đến 24 giờ (trung vị 3 giờ) và đặt <code>--time</code> bằng 1.3 lần thời gian chạy thật.

(a) Vào trước, ra trước (FIFO) nghiêm ngặt: khi job ở đầu hàng đợi cần nhiều GPU hơn số đang trống, mọi job phía sau đều phải chờ, và GPU ngồi không (màu trắng). Thời gian chờ trung bình 22.9 h; job cuối kết thúc ở 78 h; GPU bận 63% thời gian.

(b) Backfill trên cùng các job đó: bộ lập lịch vẫn giữ chỗ GPU cho job ở đầu hàng, nhưng cho các job phía sau chạy vào các khoảng trống khi giới hạn thời gian của chúng cho thấy chúng sẽ xong trước thời điểm đã giữ chỗ. Thời gian chờ trung bình 8.9 h; xong ở 64 h; GPU bận 75% thời gian.

(c) Cùng phép so sánh, lấy trung bình trên 200 tổ hợp job ngẫu nhiên, khi ngày càng nhiều job xin mức tối đa 72 giờ của partition. Backfill chỉ tận dụng được một khoảng trống nếu giới hạn của job vừa với nó, nên thời gian chờ trung bình tăng từ 7.1 h (FIFO: 20.5 h) lên 17.4 h khi mọi job đều xin thừa, và thời gian chờ trung bình của các job 1 đến 2 GPU, chính là những job được backfill giúp nhiều nhất, tăng từ 4.8 h lên 15.6 h.

</div>
