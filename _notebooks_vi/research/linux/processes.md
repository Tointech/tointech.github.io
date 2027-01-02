---
title: Processes and Resources
subtitle: "Tiến trình và tài nguyên"
updated: 2027-01-02
order: 3
tags: [linux, processes]
aliases: [Processes, Signals, kill, htop]
---

> **Vì sao quan trọng?** Tiến trình là một chương trình đang chạy. Job huấn luyện của bạn là một tiến trình, các worker của data loader chuẩn bị dữ liệu cho nó cũng là tiến trình, và mọi thứ khác đang dùng CPU, RAM, ổ đĩa và GPU của server cũng vậy. Nhiều lỗi khó hiểu trên một GPU server đến từ các tiến trình. Job chết khi laptop của bạn chuyển sang chế độ ngủ, vì server báo cho nó rằng terminal của bạn không còn nữa. Một lần chạy biến mất mà không có thông báo lỗi, vì kernel đã dừng nó khi RAM đầy. Bộ nhớ GPU vẫn bị chiếm sau khi bạn dừng job, vì một trong các tiến trình worker của nó vẫn còn sống. Bài này giải thích tiến trình là gì, cách xem và cách dừng nó, rồi nguyên nhân của từng lỗi kể trên.

**Cần biết trước:** [[The Shell and the Filesystem]] · [[Pipes and Text Processing]]<br>**Đọc tiếp:** [[Users, Permissions and Scripts]] · [[tmux and Long-Running Jobs]] · [[Monitoring GPUs]] · [[Job Schedulers and Slurm]]
{: .nb-path}

## Tiến trình là gì {#what-a-process-is}

Chương trình là một file trên đĩa (`/usr/bin/python3`). **Tiến trình** (process) là một lần chạy cụ thể của chương trình đó: bản ghi mà kernel giữ về một chương trình đang thực thi. Chạy `python train.py` trong ba terminal, bạn có một chương trình và ba tiến trình. Với mỗi tiến trình, kernel lưu:

- một **PID**, con số định danh tiến trình trong lúc nó chạy;
- một **tiến trình cha** (PPID của nó): tiến trình đã khởi động nó. Shell của bạn là cha của mọi lệnh bạn gõ;
- một **chủ sở hữu**: người dùng mà tiến trình chạy dưới danh nghĩa, quyết định nó được động tới những file nào;
- **bộ nhớ** riêng, chứa code của chương trình và dữ liệu của nó, chẳng hạn các tensor trên CPU;
- một **môi trường** (environment): các thiết lập có tên như `PATH`, được sao chép từ tiến trình cha lúc nó khởi động ([[Users, Permissions and Scripts]]);
- một **thư mục làm việc hiện tại** và một bảng các **file descriptor đang mở**, tức các con số đại diện cho stdin, stdout, stderr, các file đang mở và các kết nối mạng ([[Pipes and Text Processing]]);
- một **trạng thái**: đang chạy, đang ngủ (chờ một điều gì đó), bị dừng, hoặc đã kết thúc.

Tiến trình mới được tạo qua hai bước. Khi bạn gõ `ls`, trước hết shell yêu cầu kernel tạo một bản sao của chính shell (`fork`). Bản sao đó là tiến trình con, có PID riêng. Sau đó tiến trình con yêu cầu kernel thay chương trình nó đang chạy bằng `ls` (`exec`). Vì bắt đầu là một bản sao, tiến trình con có cùng môi trường, thư mục làm việc và các file đang mở như shell. Và vì đó chỉ là bản sao, những gì tiến trình con thay đổi trong đó không tới được shell.

Tất cả những thứ này đều xem được trong thư mục `/proc/<PID>/`, trong đó `<PID>` là số của một tiến trình (12345 trong các ví dụ):

```bash
echo "$BASHPID"             # PID của shell hiện tại
ls -l /proc/self/cwd         # thư mục làm việc của tiến trình đang đọc nó
tr '\0' '\n' < /proc/12345/environ   # môi trường của tiến trình 12345 (nếu nó là của bạn)
ls -l /proc/12345/fd         # các file nó đang mở, ví dụ file log nó đang ghi
```

### Cây tiến trình {#the-process-tree}

Mọi tiến trình, trừ tiến trình đầu tiên, đều có cha, nên chúng tạo thành một cây. Ở gốc là PID 1, tiến trình đầu tiên mà kernel khởi động; trên Ubuntu đó là `systemd`, và nó khởi động mọi dịch vụ khác. Hình 1 cho thấy phần cây mà bạn tạo ra khi đăng nhập và bắt đầu huấn luyện, một lần trực tiếp và một lần bên trong tmux, chương trình giữ cho các terminal vẫn mở trên server khi bạn vắng mặt.

<figure class="nb-fig">
<svg viewBox="0 0 600 250" width="600" role="img" aria-label="Cây tiến trình: systemd, sshd, bash của bạn, python train.py và các worker của data loader; một tmux server nằm ngay dưới systemd">
<rect class="fm" x="230" y="10" width="140" height="32" rx="5"/>
<text class="t tc" x="300" y="31">systemd (PID 1)</text>
<rect class="fm" x="60" y="70" width="150" height="32" rx="5"/>
<text class="t tc" x="135" y="91">sshd (đăng nhập)</text>
<rect class="fb" x="390" y="70" width="150" height="32" rx="5"/>
<rect class="c3" x="390" y="70" width="150" height="32" rx="5"/>
<text class="t tc" x="465" y="91">tmux server</text>
<rect class="fb" x="60" y="125" width="150" height="32" rx="5"/>
<rect class="c2" x="60" y="125" width="150" height="32" rx="5"/>
<text class="t tc" x="135" y="146">bash (TTY /dev/pts/3)</text>
<rect class="fb" x="390" y="125" width="150" height="32" rx="5"/>
<rect class="c3" x="390" y="125" width="150" height="32" rx="5"/>
<text class="t tc" x="465" y="146">bash (pane tmux)</text>
<rect class="fb" x="60" y="180" width="150" height="32" rx="5"/>
<rect class="c1" x="60" y="180" width="150" height="32" rx="5"/>
<text class="t tc" x="135" y="201">python train.py</text>
<rect class="fb" x="390" y="180" width="150" height="32" rx="5"/>
<rect class="c1" x="390" y="180" width="150" height="32" rx="5"/>
<text class="t tc" x="465" y="201">python train.py</text>
<line class="ax" x1="300" y1="42" x2="135" y2="70"/>
<line class="ax" x1="300" y1="42" x2="465" y2="70"/>
<line class="ax" x1="135" y1="102" x2="135" y2="125"/>
<line class="ax" x1="465" y1="102" x2="465" y2="125"/>
<line class="ax" x1="135" y1="157" x2="135" y2="180"/>
<line class="ax" x1="465" y1="157" x2="465" y2="180"/>
<line class="ax" x1="100" y1="212" x2="80" y2="232"/>
<line class="ax" x1="135" y1="212" x2="135" y2="232"/>
<line class="ax" x1="170" y1="212" x2="190" y2="232"/>
<text class="ts tc" x="135" y="246">worker của data loader</text>
<text class="ts" x="222" y="118">mất mạng: SIGHUP</text>
<text class="ts" x="222" y="132">tới bash, bash gửi</text>
<text class="ts" x="222" y="146">tiếp cho các job</text>
<line class="c2 dash" x1="215" y1="141" x2="215" y2="196"/>
<text class="ts tc" x="465" y="229">sống qua logout</text>
</svg>
<figcaption>Hình 1. Cây tiến trình sau khi đăng nhập. Một job khởi động từ shell đăng nhập (bên trái) thuộc về phiên SSH đó và nhận tín hiệu hang-up khi kết nối bị ngắt. Một job khởi động trong tmux (bên phải) thuộc về tmux server, vốn không gắn với phiên SSH, nên nó vẫn chạy tiếp.</figcaption>
</figure>

```bash
pstree -p alice           # các tiến trình của bạn dạng cây, kèm PID
ps -ef --forest           # mọi tiến trình, thụt lề theo tiến trình cha
```

## Xem các tiến trình {#seeing-processes}

`ps` liệt kê các tiến trình tại đúng thời điểm này, còn `pgrep` tìm chúng theo tên:

```bash
ps aux                    # mọi tiến trình trên máy, kèm chủ sở hữu
ps -u alice -o pid,ppid,stat,etime,%cpu,%mem,rss,cmd   # các tiến trình của bạn, với các cột bạn chọn
pgrep -a -u alice python  # PID và dòng lệnh của các tiến trình python của bạn
```

Ý nghĩa các cột của `ps aux`:

| Cột | Ý nghĩa |
|---|---|
| USER, PID | chủ sở hữu và mã tiến trình |
| %CPU | mức dùng CPU, tính trung bình từ lúc tiến trình bắt đầu (`top` hiện giá trị hiện tại); 100 nghĩa là một lõi bận hoàn toàn, nên một tiến trình làm việc trên bốn lõi cùng lúc sẽ hiện 400 |
| %MEM, RSS | tỉ lệ và lượng (tính bằng KiB) RAM vật lý mà nó dùng |
| VSZ | kích thước bộ nhớ ảo: các địa chỉ bộ nhớ mà tiến trình đã đặt trước, phần lớn không có RAM thật đằng sau |
| TTY | terminal mà nó gắn vào; `?` nghĩa là không có, như với các dịch vụ hệ thống chạy ở hậu cảnh |
| STAT | trạng thái: R đang chạy, S đang ngủ (chờ), D đang chờ đĩa hoặc mạng theo cách không thể ngắt, T bị dừng, Z zombie (đã kết thúc, xem [bên dưới](#zombies-orphans-and-gpu-memory-that-will-not-go-away)) |
| START, TIME | thời điểm bắt đầu; tổng thời gian CPU đã dùng |
| COMMAND | dòng lệnh |

`top` là phiên bản trực tiếp, cứ vài giây làm mới một lần. Bên trong nó, `P` sắp theo CPU, `M` theo bộ nhớ, `1` hiện riêng từng lõi, `u` lọc theo người dùng, `c` hiện đầy đủ dòng lệnh, và `q` để thoát. Các dòng trên cùng cho biết máy đã chạy bao lâu, load average ([bên dưới](#cpu-cores-load-and-nice)), số tiến trình ở mỗi trạng thái và lượng bộ nhớ đang dùng. Chúng cũng chia thời gian CPU thành phần làm việc cho các chương trình (`us`), phần việc của kernel (`sy`), phần chờ đĩa (`wa`) và phần rảnh (`id`). **htop** (không bắt buộc, thường được cài sẵn) hiện cùng thông tin đó với một thanh cho mỗi lõi, chế độ xem dạng cây (F5) và tìm kiếm (F3). **btop** tương tự và còn vẽ đồ thị theo thời gian. Với GPU, `nvidia-smi` cho một ảnh chụp tức thời giống `ps`, còn `nvtop` cho chế độ xem trực tiếp giống `top` ([[Monitoring GPUs]]).

## Tiền cảnh, hậu cảnh và điều khiển job {#foreground-background-and-job-control}

Khi bạn chạy một lệnh, shell chờ đến khi lệnh đó xong: lệnh đang ở **tiền cảnh** (foreground), và những gì bạn gõ đi tới nó. Thêm `&` vào cuối, shell sẽ chạy lệnh ở **hậu cảnh** (background) và trả lại dấu nhắc cho bạn ngay. Shell đánh số các lệnh nó đã khởi động, gọi là các **job**.

```bash
python preprocess.py > prep.log 2>&1 &   # chạy ở hậu cảnh; in ra ví dụ [1] 48213 (job 1, PID 48213)
jobs -l                                   # liệt kê các job của shell này kèm PID
fg %1                                     # đưa job 1 lên tiền cảnh
# bấm Ctrl-Z                              # tạm dừng job ở tiền cảnh (nó bị dừng, không chết)
bg %1                                     # cho job đang dừng chạy tiếp ở hậu cảnh
kill %1                                   # gửi SIGTERM tới job 1
wait                                      # chờ đến khi mọi job hậu cảnh đều xong
```

Hãy chuyển hướng output của các job hậu cảnh, nếu không những gì chúng in ra sẽ chen vào giữa dòng bạn đang gõ. Job thuộc về shell đã khởi động nó: lệnh `jobs` ở một terminal khác không thấy chúng, và chúng có thể bị dừng khi shell đó kết thúc; các tín hiệu ở phần tiếp theo giải thích vì sao.

## Dừng tiến trình bằng tín hiệu {#stopping-processes-with-signals}

**Tín hiệu** (signal) là một thông báo ngắn mà kernel gửi tới một tiến trình: một con số kèm một cái tên. Với phần lớn tín hiệu, tiến trình được chọn điều gì xảy ra: chạy một hàm của chính nó, gọi là *handler* (nó "bắt" tín hiệu), bỏ qua tín hiệu, hoặc không làm gì đặc biệt, và khi đó hành động mặc định xảy ra, thường là tiến trình kết thúc. Dưới đây là những tín hiệu bạn sẽ gặp. Số hiệu là của Linux trên các bộ xử lý thông dụng, x86 (Intel, AMD) và ARM. `scancel` dừng một job trên cluster, còn `docker stop` dừng một container.

| Tín hiệu | Số | Do ai gửi | Mặc định | Bắt được không? |
|---|---|---|---|---|
| SIGHUP | 1 | terminal biến mất (đóng cửa sổ, SSH bị ngắt) | kết thúc | có |
| SIGINT | 2 | Ctrl-C trong terminal | kết thúc | có (Python ném ra `KeyboardInterrupt`) |
| SIGKILL | 9 | `kill -9`, kernel khi RAM đầy | kết thúc ngay lập tức | **không** |
| SIGTERM | 15 | `kill` không kèm tùy chọn, `scancel`, `docker stop`, tắt máy | kết thúc | có |
| SIGTSTP | 20 | Ctrl-Z | dừng (tạm treo) | có |
| SIGSTOP / SIGCONT | 19 / 18 | `kill -STOP`, `kill -CONT` | tạm dừng / chạy tiếp | không / có |
| SIGUSR1 | 10 | dành cho mục đích tùy ý; scheduler của cluster có thể gửi nó làm cảnh báo | kết thúc | có |

```bash
kill 48213          # SIGTERM: "làm ơn thoát"; mặc định lịch sự
kill -INT 48213     # tín hiệu mà Ctrl-C gửi, nhưng chỉ tới tiến trình này (Ctrl-C tới cả job)
kill -9 48213       # SIGKILL: không handler nào chạy, không dọn dẹp, chết ngay lập tức
pkill -u alice -f 'train.py --exp a3'   # gửi tín hiệu tới mọi tiến trình của bạn có dòng lệnh khớp mẫu
kill -0 48213 && echo alive             # tín hiệu 0 chỉ kiểm tra tiến trình còn tồn tại hay không
```

**`kill -9` là phương án cuối cùng, không phải đầu tiên.** Sau SIGTERM hoặc SIGINT, một script huấn luyện có handler có thể lưu checkpoint, ghi nốt các dòng log còn chờ trong bộ nhớ và dừng các worker của data loader. SIGKILL bỏ qua tất cả những bước đó. Một checkpoint đang ghi sẽ dở dang và không nạp lại được, các dòng log đang chờ bị mất, và các tiến trình con có thể vẫn chạy tiếp (các tiến trình mồ côi [bên dưới](#zombies-orphans-and-gpu-memory-that-will-not-go-away)). Thói quen an toàn là: `kill PID`, chờ mười giây, kiểm tra bằng `ps`, rồi mới `kill -9 PID`. Cũng hãy cẩn thận với `pkill -f`: mẫu được so khớp với toàn bộ dòng lệnh, nên `pkill -f python` sẽ kill mọi tiến trình Python của bạn, kể cả Jupyter server và một lần chạy không liên quan trong một window tmux khác (người dùng thường chỉ gửi tín hiệu được tới tiến trình của chính mình, nên job của người khác vẫn an toàn). Hãy xem trước những gì khớp bằng `pgrep -a -f pattern`.

Trong Python, SIGINT trở thành exception `KeyboardInterrupt`, nên các khối `finally` vẫn chạy. (Python chạy khối `finally` ngay cả khi một lỗi làm dừng phần code trước nó, nên đó là chỗ đặt code dọn dẹp.) Còn SIGTERM, theo mặc định, kết thúc Python ngay lập tức mà không chạy các khối này. Điều này quan trọng trên một cluster, tức một nhóm server được chia sẻ qua một *scheduler*, chương trình quyết định job của ai được chạy ở đâu và trong bao lâu. Khi một job hết giờ, scheduler gửi SIGTERM trước, rồi một lúc sau mới gửi SIGKILL. Script dưới đây dùng khoảng thời gian đó để lưu checkpoint:

```python
import signal
stop = False
def on_term(signum, frame):        # chạy khi SIGTERM hoặc SIGUSR1 tới
    global stop
    stop = True                    # chỉ đặt một cờ; xử lý nó ở một thời điểm an toàn
signal.signal(signal.SIGTERM, on_term)
signal.signal(signal.SIGUSR1, on_term)   # lời báo trước mà scheduler có thể gửi

for step in range(start_step, total_steps):
    train_step()
    if stop:
        save_checkpoint(step)      # thoát gọn gàng; sau này chạy tiếp từ đây
        break
```

Tín hiệu có thể tới bất cứ lúc nào, kể cả giữa lúc đang cập nhật trọng số. Vì vậy handler `on_term` chỉ đặt `stop` thành `True`, và vòng lặp kiểm tra nó sau mỗi step đã xong. `start_step` là 0 với lần chạy mới, hoặc là step của checkpoint cuối cùng. [[Job Schedulers and Slurm]] dùng cách này để một lần chạy dài dừng lại khi hết giờ, quay lại hàng đợi rồi chạy tiếp từ chỗ đã dừng.

### Vì sao job chết khi bạn đăng xuất {#why-your-job-dies-when-you-log-out}

Giả sử bạn khởi động một lần huấn luyện kéo dài ba ngày bằng `python train.py &`, rồi kết nối SSH bị cắt: Wi-Fi rớt, laptop chuyển sang chế độ ngủ, hoặc bạn đóng cửa sổ terminal. Trên server, những việc sau xảy ra:

1. `sshd` đóng terminal giả (pseudo-terminal).
2. Kernel gửi **SIGHUP** ("hang-up", tức gác máy, một cái tên từ thời terminal còn nối qua đường điện thoại) tới shell đăng nhập của bạn, vì terminal đó thuộc về nó.
3. Trước khi thoát, bash gửi lại SIGHUP cho mọi job của nó, dù đang chạy hay đang dừng.
4. Hành động mặc định của SIGHUP là kết thúc, nên lần huấn luyện của bạn chết theo kết nối.

Nếu bạn thoát bằng `exit`, bash không gửi SIGHUP tới các job đang chạy, trừ khi tùy chọn `huponexit` của nó được bật. Nhưng ngay cả một job không nhận SIGHUP vẫn có thể chết sau đó. stdout và stderr của nó vẫn trỏ vào terminal đã đóng, nên lệnh `print` tiếp theo thất bại với lỗi vào/ra (input/output error) và làm script dừng lại. Vì vậy mọi cách khắc phục phải làm được hai việc: che chắn job khỏi SIGHUP và gửi output của nó vào một file. Dưới đây là ba cách làm cả hai:

```bash
nohup python train.py > train.log 2>&1 &   # nohup: bỏ qua SIGHUP; tự chuyển hướng output
python train.py > train.log 2>&1 &         # khởi động bình thường ...
disown %1                                  # ... rồi gỡ job 1 khỏi bảng job của shell: không SIGHUP nào được gửi
setsid python train.py > train.log 2>&1 < /dev/null &   # chạy trong một phiên hoàn toàn mới, tách khỏi terminal
```

Mỗi cách trên đều giữ cho job sống nhưng không để lại cho bạn terminal nào để xem; bạn theo dõi nó bằng `tail -f train.log`. tmux tránh được điều này vì nó giữ cho chính terminal sống trên server: bạn có thể ngắt kết nối, đăng xuất, rồi sau đó quay lại đúng màn hình cũ ([[tmux and Long-Running Jobs]]). Trên cluster, scheduler chạy job của bạn mà không cần terminal nào ([[Job Schedulers and Slurm]]). Một số ít hệ thống được thiết lập để dừng mọi tiến trình của người dùng khi họ đăng xuất (thiết lập `KillUserProcesses` của systemd), và khi đó không cách nào ở trên có tác dụng. Mặc định Ubuntu không làm vậy. Nếu job của bạn vẫn chết, hãy hỏi quản trị viên.

## Mã thoát {#exit-codes}

Mọi tiến trình đều kết thúc với một **trạng thái thoát** (exit status), một số từ 0 đến 255. Số 0 nghĩa là thành công; mọi số khác là thất bại, với ý nghĩa tùy chương trình. Shell lưu trạng thái của lệnh cuối cùng trong biến `$?`:

```bash
python -c 'import torch'; echo $?     # 0 nếu import thành công, 1 nếu có exception
ls /nonexistent; echo $?              # 2: mã của ls cho một lỗi nghiêm trọng
```

Một số giá trị có ý nghĩa chuẩn:

| Trạng thái | Ý nghĩa |
|---|---|
| 0 | thành công |
| 1 | lỗi chung (một exception Python không được bắt cho ra 1) |
| 2 | lỗi cách dùng, với nhiều công cụ |
| 126 / 127 | tìm thấy nhưng không thực thi được / không tìm thấy lệnh |
| 128 + n | bị kill bởi tín hiệu n: 130 = SIGINT (Ctrl-C), 137 = SIGKILL, 143 = SIGTERM |

**Nếu bạn thấy 137 mà không có traceback, rất có thể tiến trình đã bị kill bằng SIGKILL**, vì 137 = 128 + 9. Nếu bạn không gửi nó thì có lẽ kernel đã gửi, vì RAM đầy (phần tiếp theo). Shell cũng có thể hành động theo trạng thái thoát. `&&` ("và") chỉ chạy lệnh thứ hai nếu lệnh đầu thành công, còn hai dấu gạch đứng ("hoặc") chỉ chạy nó nếu lệnh đầu thất bại:

```bash
python train.py && python eval.py       # chỉ đánh giá nếu huấn luyện thoát với mã 0
./make_data.sh || echo 'data step failed'   # chỉ chạy vế phải nếu vế trái thất bại
```

Trong một pipeline, `$?` chỉ là trạng thái của lệnh cuối cùng. Sau `python train.py | tee train.log`, nó là 0 dù quá trình huấn luyện đã crash, vì `tee` thành công. [[Users, Permissions and Scripts]] giới thiệu `set -o pipefail`, tùy chọn giúp báo lỗi đó ra.

## RAM, page cache và OOM killer {#ram-the-page-cache-and-the-oom-killer}

```bash
free -h
```

```text
               total        used        free      shared  buff/cache   available
Mem:           503Gi        61Gi       180Gi        12Gi       262Gi       430Gi
Swap:          8.0Gi       512Mi       7.5Gi
```

Server này có 503 GiB RAM (`Gi` là GiB, tức 1,024 MiB). Để biết một chương trình mới dùng được bao nhiêu, hãy đọc cột **available**, ở đây là 430 GiB, chứ không phải `free`, ở đây là 180 GiB. Chênh lệch là do **page cache** (`buff/cache`, 262 GiB): Linux dùng phần RAM không chương trình nào cần để giữ bản sao các file bạn vừa đọc. Vì vậy nếu tập dữ liệu nằm vừa trong RAM, epoch thứ hai sẽ đọc nó từ bộ nhớ chứ không phải từ đĩa. Khi các chương trình cần bộ nhớ, kernel trả lại phần lớn cache này. Do đó giá trị `free` thấp là chuyện bình thường trên một server đã chạy được một thời gian.

**Swap** là dung lượng đĩa mà kernel dùng khi RAM đầy: nó chuyển bớt một phần bộ nhớ của các chương trình sang đó. Đĩa chậm hơn RAM rất nhiều, nên một máy liên tục làm việc này sẽ chậm với tất cả mọi người.

Với mỗi tiến trình, có hai con số được báo cáo:

- **RSS** (resident set size) là lượng RAM vật lý tiến trình đang dùng ngay lúc này. Hãy dùng con số này để biết một tiến trình lớn đến đâu. Phần bộ nhớ mà nhiều tiến trình dùng chung được tính trọn cho từng tiến trình. Nếu tám worker dùng chung 4 GB, RSS của mỗi worker đều gồm 4 GB đó, và tổng sẽ là 32 GB trong khi thực tế chỉ dùng 4 GB. Vì vậy đừng cộng RSS của các worker data loader lại với nhau.
- **VSZ** hay VIRT là dải địa chỉ bộ nhớ mà nó đã đặt trước. Đặt trước địa chỉ không tốn RAM cho tới khi có thứ gì được lưu vào đó. Một tiến trình PyTorch dùng GPU thường hiện hàng chục hoặc hàng trăm GB ở đây, vì CUDA, phần mềm của NVIDIA để tính toán trên GPU, đặt trước một dải địa chỉ lớn. Bạn có thể bỏ qua con số này.

Khi cả RAM và swap đều đầy, một phần của kernel gọi là **OOM killer** (out-of-memory killer, bộ diệt tiến trình khi hết bộ nhớ) chọn một tiến trình (thường là tiến trình lớn nhất) và gửi cho nó SIGKILL. Không có traceback Python nào, vì Python không bao giờ được chạy thêm lần nào nữa. Bằng chứng duy nhất là trạng thái thoát 137 và một dòng trong log của kernel:

```bash
dmesg -T | grep -i -E 'out of memory|killed process'   # có thể cần sudo trên Ubuntu bản mới
journalctl -k --since '1 hour ago' | grep -i oom       # cùng log kernel đó, xem qua systemd
```

Nếu nạn nhân là một worker của data loader, tiến trình chính vẫn sống và báo lỗi: đến hết Python 3.13 là `DataLoader worker (pid 12345) is killed by signal: Killed`, còn từ Python 3.14 chỉ là `DataLoader worker (pid(s) 12345) exited unexpectedly`. Trên cluster (Slurm là một scheduler phổ biến) hay trong một container, tức một môi trường khép kín như Docker cung cấp, job của bạn có giới hạn bộ nhớ riêng. Khi đó OOM killer ra tay lúc job chạm giới hạn ấy, dù `free -h` cho thấy máy vẫn còn rất nhiều bộ nhớ ([[Job Schedulers and Slurm]]).

Các nguyên nhân thường gặp khi huấn luyện: quá nhiều worker của data loader, mỗi worker giữ một bản sao riêng của một list Python lớn chứa tên file hay annotation; tập dữ liệu được cache trong RAM ở mỗi worker; một vòng lặp đánh giá giữ lại mọi tensor dự đoán trên CPU. Để phát hiện sớm, hãy chạy `free -h` vài lần trong epoch đầu tiên và xem `available` có giảm mãi không.

Nguyên nhân đầu tiên cần một ví dụ. Nếu list chiếm 4 GB và có 8 worker, sẽ có một bản trong tiến trình chính và một bản trong mỗi worker, tổng cộng 4 + 8 × 4 = 36 GB. List bị sao chép theo cách nào thì tùy phiên bản Python:

- **Từ Python 3.14**, một worker trên Linux mặc định nhận dataset qua pickle, tức là biến một đối tượng thành các byte rồi dựng lại nó ở tiến trình kia ([[PyTorch Essentials]]). Worker có trọn một bản sao ngay từ đầu.
- **Đến hết Python 3.13**, worker khởi động như một bản sao của tiến trình chính, tạo bằng `fork`. Lúc đó kernel chưa thực sự chép bộ nhớ; cả hai tiến trình dùng chung một list. Nhưng trong mỗi đối tượng, Python lưu số tham chiếu tới đối tượng đó, và cập nhật con số này mỗi khi đối tượng được dùng. Mỗi lần cập nhật là một lần ghi, và khi một tiến trình ghi vào vùng nhớ dùng chung, kernel cấp cho nó một bản sao riêng của khối nhớ đó (gọi là một *trang*, page). Vì vậy list dần dần bị sao chép, ngay cả khi code của bạn chỉ đọc nó.

RSS của các worker không cho thấy việc sao chép dần này, vì ngay từ đầu nó đã tính trọn các trang nhớ dùng chung. Dòng `Pss` trong `/proc/12345/smaps_rollup` thì có: nó chia mỗi trang dùng chung cho số tiến trình cùng dùng trang đó. Khi chín tiến trình (tiến trình chính và 8 worker) dùng chung 4 GB, mỗi tiến trình được tính 4 / 9 ≈ 0.44 GB trong `Pss`, và con số này tăng lên khi có các bản sao thật.

Cách khắc phục giống nhau cho cả hai trường hợp: lưu các danh sách dài, như tên file và nhãn, trong một vài tensor PyTorch lớn thay vì trong một list các đối tượng Python, vì các worker dùng chung vùng nhớ của tensor. Tên file cần hai tensor: một tensor chứa các byte của mọi tên nối tiếp nhau (kiểu `uint8`, số nguyên từ 0 đến 255), và một tensor chứa vị trí bắt đầu của từng tên. Với `a.png` và `bc.png`, tensor đầu chứa 11 byte và tensor sau chứa các vị trí 0 và 5. Mảng NumPy chỉ được dùng chung đến hết Python 3.13.

Một lỗi có liên quan đến từ `/dev/shm`, thư mục có các file nằm trong RAM. PyTorch đặt ở đó những tensor mà nhiều tiến trình cùng dùng, chẳng hạn các batch (nhóm mẫu huấn luyện) mà worker chuyển cho tiến trình chính. Bên trong một container Docker, vùng này mặc định chỉ có 64 MB. Khi các batch không vừa, data loader dừng với "bus error" hoặc một thông báo về bộ nhớ dùng chung. Hãy khởi động container với `--shm-size` lớn hơn, ví dụ `--shm-size=16g` ([[CUDA, Drivers and Python Environments]]).

## Lõi CPU, tải và nice {#cpu-cores-load-and-nice}

```bash
nproc                     # số lõi CPU logic bạn được dùng, ví dụ 64
uptime                    # ... load average: 23.10, 18.52, 12.07
```

**Load average** (tải trung bình) là số tiến trình trung bình đang chạy hoặc đang chờ một lõi (trên Linux, tính cả các tiến trình ở trạng thái `D`, đang chờ đĩa hoặc mạng). Ba giá trị là trung bình trong 1, 5 và 15 phút gần nhất, nên ở đây tải đang tăng, từ 12 lên 23. Hãy so nó với `nproc`. Tải 23 trên 64 lõi nghĩa là còn khoảng 41 lõi rảnh. Với tải 130 trên 64 lõi, khoảng hai tiến trình tranh nhau mỗi lõi, nên mỗi tiến trình được khoảng một nửa lõi, và việc nạp dữ liệu trong job huấn luyện của tất cả mọi người sẽ chậm đi.

Có hai nguyên nhân gây quá tải CPU đặc thù của ML:

- **Quá nhiều luồng (thread oversubscription).** Một *luồng* (thread) là một dòng công việc bên trong một tiến trình, và một tiến trình có thể chạy nhiều luồng cùng lúc trên các lõi khác nhau. PyTorch, NumPy và thư viện ảnh OpenCV (`cv2`), mỗi thư viện đều khởi tạo một nhóm luồng, mỗi lõi của máy một luồng. Trên một máy 64 lõi, tám worker của data loader, mỗi worker khởi động 64 luồng, tạo ra 8 × 64 = 512 luồng. Chúng tranh nhau 64 lõi và chạy chậm hơn so với khi mỗi worker chỉ có một luồng. Hãy đặt `OMP_NUM_THREADS` (và `torch.set_num_threads`) thành một số nhỏ cho mỗi tiến trình. `OMP_NUM_THREADS` là biến môi trường mà nhiều thư viện tính toán đọc để biết cần khởi động bao nhiêu luồng. Cũng vì lý do này mà `torchrun`, chương trình của PyTorch để chạy huấn luyện trên nhiều GPU, đặt `OMP_NUM_THREADS=1` khi nó khởi động nhiều tiến trình và bạn chưa tự đặt biến này. Bên trong một worker của data loader, PyTorch đã tự giới hạn ở một luồng, nhưng OpenCV cài bằng pip có nhóm luồng riêng mà `OMP_NUM_THREADS` không điều khiển được: hãy gọi `cv2.setNumThreads(1)` trong worker.
- **Quá nhiều worker trên một máy dùng chung.** `num_workers` là số tiến trình worker mà một data loader khởi động. Với `num_workers=32` cho mỗi GPU, một máy tám GPU chạy 8 × 32 = 256 worker, tức bốn worker cho mỗi lõi của một server 64 lõi.

Những việc không gấp, như tiền xử lý, không nên làm chậm người khác. Hãy hạ độ ưu tiên của chúng bằng `nice`. Mức **niceness** đi từ 0, giá trị bình thường, đến 19, và số càng cao thì tiến trình càng nhường người khác:

```bash
nice -n 19 python preprocess.py         # chạy với độ ưu tiên CPU thấp nhất (người dùng thường: niceness từ 0 đến 19)
renice -n 10 -p 48213                   # làm một tiến trình đang chạy "nhã nhặn" hơn
ionice -c 3 rsync -a src/ dst/          # chỉ dùng đĩa khi không ai khác dùng (không phải hệ thống nào cũng hỗ trợ)
```

`rsync`, ở dòng cuối, dùng để chép các thư mục. Một tiến trình có niceness 19 vẫn dùng trọn một lõi đang rảnh; nó chỉ nhường khi người khác cần lõi đó. Người dùng thường có thể tăng niceness của một tiến trình nhưng không thể hạ nó xuống lại.

Hình 2 đo cả hai hiệu ứng, niceness và quá nhiều luồng. Vài tiến trình ngắn chỉ được phép chạy trên các lõi chọn sẵn (bằng lệnh `taskset`), nên chúng phải chia nhau các lõi đó.

<figure class="nb-fig">
<img src="/assets/img/notebook/processes-nice-threads.png" alt="Hai panel. a: phần của một lõi mà một vòng lặp bận ở mức niceness n nhận được khi tranh với một vòng lặp ở niceness 0, với n từ 0 đến 19; các điểm đo nằm trên đường cong mà trọng số của bộ lập lịch Linux dự đoán, từ 50% ở n = 0, qua 24.5% ở n = 5 và 9.7% ở n = 10, xuống 1.5% ở n = 19; khi chạy một mình trên lõi, vòng lặp nice-19 nhận được 98%. b: thời gian để 4 tiến trình NumPy trên 4 lõi hoàn thành cùng một loạt phép nhân ma trận, theo số luồng BLAS mỗi tiến trình từ 1 đến 32; 0.54 s với một luồng mỗi tiến trình, 1.7 s với hai luồng, rồi khoảng 19 đến 21 s từ bốn luồng mỗi tiến trình (tổng cộng 16 luồng) trở lên." loading="lazy">
<figcaption>Hình 2. Chia sẻ lõi CPU, đo thực tế. (a) Hai chương trình tính toán không ngừng chia nhau một lõi. Chương trình thứ hai có niceness càng cao thì phần lõi của nó càng nhỏ, từ 50% ở niceness 0 xuống còn 1.5% ở 19. Khi chạy một mình trên lõi, nó vẫn nhận được 98%. (b) Bốn tiến trình làm cùng các phép nhân ma trận trên bốn lõi: với một luồng mỗi tiến trình, chúng mất 0.54 s; với bốn luồng trở lên mỗi tiến trình, chúng cản trở nhau và mất 19 đến 21 s, lâu hơn tới 40×. Đó là lý do nên đặt <code>OMP_NUM_THREADS</code> cho từng tiến trình. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Hình vẽ riêng cho notebook này (đo trên CPU của máy chủ).</span></figcaption>
</figure>

## Dung lượng ổ đĩa và inode {#disk-space-and-inodes}

```bash
df -h                     # dung lượng trống của từng hệ thống file
df -i                     # số inode trống của từng hệ thống file
du -sh ~/runs             # tổng kích thước một thư mục
du -sh -- * | sort -h     # kích thước từng mục không ẩn ở đây, từ nhỏ đến lớn
ncdu ~                    # không bắt buộc: trình duyệt tương tác xem dung lượng đĩa
```

`du -sh -- *` liệt kê từng mục trong thư mục hiện tại, trừ các mục ẩn, vì `*` bỏ qua những tên bắt đầu bằng dấu chấm; `sort -h` hiểu các hậu tố K, M và G. `du -ah -d 1 ~ | sort -h` tính cả các mục ẩn. Với thư mục home, điều này quan trọng: mục lớn nhất thường là `~/.cache`, nơi Hugging Face, PyTorch và pip mặc định lưu những gì đã tải về. Khi ổ đĩa đầy, quá trình huấn luyện crash ở lần ghi checkpoint tiếp theo, và trên ổ đĩa dùng chung thì job của mọi người đều như vậy. Có hai kiểu hết chỗ dễ bị bỏ sót:

- **Inode.** Inode là bản ghi mà hệ thống file dùng để lưu chủ sở hữu, kích thước và vị trí trên đĩa của một file. Mỗi file dùng một inode, và nhiều hệ thống file, trong đó có ext4, có số inode cố định, được định sẵn từ lúc tạo hệ thống file. Giải nén hàng triệu ảnh crop nhỏ hoặc khung hình video thành các file PNG riêng lẻ có thể dùng cạn inode trong khi `df -h` vẫn báo còn chỗ trống; khi đó mọi thao tác ghi đều thất bại với "No space left on device". Để tránh chuyện này, hãy gói các ảnh vào vài file lớn; đọc chúng cũng nhanh hơn vì phải mở ít file hơn. Các định dạng thường dùng là HDF5, LMDB và WebDataset, định dạng chứa nhiều ảnh trong mỗi file `tar`. Zarr cũng dùng được nếu bạn bật *sharding*; nếu không, Zarr ghi mỗi khối dữ liệu nhỏ (một chunk) thành một file riêng.
- **Đã xóa nhưng vẫn đang mở.** Xóa một file log 200 GB mà một tiến trình đang chạy vẫn ghi vào sẽ không giải phóng dung lượng cho tới khi tiến trình đó đóng file. `lsof +L1` liệt kê những file như vậy.

Hãy dọn dẹp `/tmp` và vùng scratch sau khi job chạy xong, và chỉ giữ checkpoint của những lần chạy thất bại khi bạn còn cần đến chúng.

## Zombie, tiến trình mồ côi và bộ nhớ GPU không chịu giải phóng {#zombies-orphans-and-gpu-memory-that-will-not-go-away}

**Zombie** (trạng thái `Z`) là tiến trình đã kết thúc nhưng tiến trình cha chưa hỏi lấy trạng thái thoát của nó. Kernel giữ trạng thái đó cho tới khi tiến trình cha đọc. Zombie không dùng bộ nhớ hay CPU, chỉ chiếm một mục trong bảng tiến trình, và không thể kill được vì nó đã chết rồi; nó biến mất khi tiến trình cha đọc trạng thái hoặc thoát. Vài zombie thì vô hại.

**Tiến trình mồ côi** (orphan) là một tiến trình còn sống nhưng cha của nó đã chết. Kernel cho PID 1 (hoặc một tiến trình khác được chọn cho việc này) làm cha mới của nó, và nó vẫn tiếp tục chạy. Trên GPU server, chuyện này có thể làm bạn mất một GPU. Huấn luyện trên nhiều GPU chạy mỗi GPU một tiến trình, và một launcher như `torchrun` khởi động chúng. Nếu launcher hoặc tiến trình huấn luyện chính bị kill bằng `kill -9`, các tiến trình còn lại hoặc các worker của data loader có thể sống sót dưới dạng mồ côi và tiếp tục giữ bộ nhớ GPU. Khi đó `nvidia-smi` cho thấy bộ nhớ đang bị dùng, và có thể không có tiến trình nào bạn nhận ra.

Tìm thứ đang giữ GPU và kill nó:

```bash
nvidia-smi --query-compute-apps=pid,used_memory --format=csv   # các PID đang dùng GPU, và bộ nhớ GPU của mỗi PID
ps -o pid,ppid,user,etime,cmd -p 48213                         # PID đó của ai và là gì
fuser -v /dev/nvidia*                                          # mọi tiến trình đang mở một thiết bị GPU (của người khác thì cần sudo)
lsof /dev/nvidia0                                              # tương tự, cho GPU 0
pkill -u alice -f train.py                                     # rồi gửi SIGTERM tới những tiến trình còn sót của bạn; chỉ dùng -9 khi cần
```

`fuser` và `lsof` đặt một câu hỏi khác với `nvidia-smi`: những tiến trình nào đang mở file `/dev/nvidia0` của GPU? Vì vậy chúng tìm được cả những tiến trình mà `nvidia-smi` không liệt kê, chẳng hạn các worker mồ côi. Chúng cũng có ích bên trong container, nơi các tiến trình có PID khác với PID trên chính máy đó và `nvidia-smi` thường không hiện được chúng. Không có `sudo`, chúng chỉ liệt kê tiến trình của chính bạn. Bạn chỉ có thể gửi tín hiệu tới tiến trình của chính mình; nếu một tiến trình mồ côi của người khác đang giữ GPU, hãy nhắn cho họ hoặc cho quản trị viên. Một tiến trình kẹt ở trạng thái `D` (ví dụ đang chờ một hệ thống file mạng không còn trả lời) sẽ không phản ứng ngay cả với SIGKILL cho tới khi có câu trả lời. [[Monitoring GPUs]] chỉ cách đọc `nvidia-smi` và cách biết một GPU có thực sự đang làm việc không.

<figure class="nb-fig">
<div class="nb-widget" data-widget="terminal" data-config='{"tasks":[{"prompt":"Liệt kê mọi tiến trình trên máy, kèm chủ sở hữu và mức dùng tài nguyên.","hint":"ps aux","check":[{"type":"command_matches","regex":"^\\s*ps\\s+(aux|-ef|-e)"},{"type":"output_contains","text":"48213"}]},{"prompt":"Hiện các GPU. PID nào đang dùng GPU 1?","hint":"nvidia-smi, rồi đọc bảng Processes ở phía dưới","check":[{"type":"command_matches","regex":"^\\s*nvidia-smi"},{"type":"output_contains","text":"48213"}]},{"prompt":"Tiến trình đó của ai? Lọc ps aux theo PID của nó.","hint":"ps aux | grep 48213","check":[{"type":"command_matches","regex":"^\\s*ps\\b.*\\|\\s*grep"},{"type":"output_contains","text":"bob "}]},{"prompt":"Còn bao nhiêu bộ nhớ khả dụng? Hiện bằng đơn vị dễ đọc.","hint":"free -h (xem cột available)","check":{"type":"command_matches","regex":"^\\s*free\\s+-h"}},{"prompt":"Hệ thống file nào sắp đầy nhất?","hint":"df -h (xem cột Use%)","check":{"type":"command_matches","regex":"^\\s*df\\s+-h"}}]}'></div>
<figcaption>Thử xem: một GPU server dùng chung được mô phỏng. Hãy tìm xem ai đang dùng GPU 1, và còn lại bao nhiêu bộ nhớ và dung lượng đĩa.</figcaption>
</figure>

## Tóm tắt nhanh {#cheat-sheet}

Các lệnh trong bài, để tra cứu nhanh.

| Lệnh | Ý nghĩa |
|---|---|
| `ps -u alice -o pid,stat,etime,rss,cmd` | các tiến trình của bạn với trạng thái, thời gian chạy và bộ nhớ |
| `pgrep -a -f pattern` | PID và dòng lệnh khớp mẫu (xem trước khi pkill) |
| `pstree -p alice` | các tiến trình của bạn dạng cây |
| `top`, `htop` | xem trực tiếp; sắp theo CPU (P) hoặc bộ nhớ (M) |
| `cmd &`, `jobs`, `fg`, `bg`, Ctrl-Z | điều khiển job trong một shell |
| `kill PID` | SIGTERM: yêu cầu thoát gọn gàng |
| `kill -9 PID` | SIGKILL: không dọn dẹp; phương án cuối cùng |
| `nohup cmd > log 2>&1 &` | sống qua lần đăng xuất mà không có terminal (tmux tốt hơn) |
| `echo $?` | trạng thái thoát của lệnh cuối cùng (137 = bị kill bằng SIGKILL) |
| `free -h` | RAM; đọc cột available |
| `dmesg -T` rồi grep tìm killed process | tìm nạn nhân của OOM killer |
| `nproc`, `uptime` | số lõi và load average |
| `nice -n 19 cmd`, `ionice -c 3 cmd` | chạy với độ ưu tiên thấp, nhường các job khác |
| `df -h`, `df -i` | dung lượng đĩa và inode |
| `du -sh -- *` pipe vào `sort -h` | cái gì đang chiếm chỗ ở đây (không tính mục ẩn) |
| `lsof +L1` | các file đã xóa nhưng vẫn đang bị giữ mở |
| `fuser -v /dev/nvidia*` | các tiến trình của bạn đang mở một GPU (của mọi người nếu có `sudo`) |

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một lần huấn luyện biến mất qua đêm, không có traceback Python nào, và shell báo trạng thái thoát 137. Nhiều khả năng chuyện gì đã xảy ra, và bạn chạy lệnh gì để kiểm chứng?</summary>

137 là 128 + 9, nên tiến trình đã bị kill bằng SIGKILL, tín hiệu không handler nào bắt được; nếu bạn không gửi nó thì nhiều khả năng OOM killer đã làm. Hãy tìm dấu vết trong log của kernel bằng `dmesg -T | grep -i -E 'out of memory|killed process'` (xem [Bộ nhớ](#ram-the-page-cache-and-the-oom-killer)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn cần dừng lần huấn luyện của chính mình, PID 48213. Nên bắt đầu bằng `kill 48213` hay `kill -9 48213`, và vì sao?</summary>

`kill 48213`. Lệnh này gửi SIGTERM, tín hiệu mà script huấn luyện có thể xử lý để lưu checkpoint, đẩy log ra và tắt các worker của data loader. `kill -9` gửi SIGKILL, bỏ qua mọi bước dọn dẹp và có thể để lại một checkpoint ghi dở cùng các worker mồ côi; chỉ dùng nó nếu vài giây sau tiến trình vẫn còn.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn chạy `python train.py &` trong một phiên SSH, laptop chuyển sang chế độ ngủ, và lần chạy biến mất. Vì sao nó chết, và lần sau nên khởi động nó thế nào?</summary>

Khi kết nối rớt, shell đăng nhập nhận SIGHUP và chuyển tiếp cho các job của nó, mà hành động mặc định của SIGHUP là kết thúc tiến trình. Hãy chạy các job dài bên trong tmux, vì tmux server không gắn với phiên SSH, hoặc ít nhất dùng `nohup ... > train.log 2>&1 &` (xem [Vì sao job chết khi bạn đăng xuất](#why-your-job-dies-when-you-log-out)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trên một server 503 GiB, `free -h` báo free 180 GiB và available 430 GiB. Một job mới dùng được bao nhiêu bộ nhớ, và phần còn lại đã đi đâu?</summary>

Khoảng 430 GiB: hãy đọc cột available. Phần chênh lệch chủ yếu là page cache (`buff/cache`), tức các file vừa đọc mà kernel giữ trong RAM và trả lại ngay khi chương trình cần bộ nhớ.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Sau khi bạn kill một lần huấn luyện bằng `kill -9`, `nvidia-smi` vẫn báo bộ nhớ GPU đang bị dùng. Nguyên nhân thường gặp là gì và bạn kiểm tra gì?</summary>

Các tiến trình con mồ côi, như worker của data loader hay các tiến trình của một launcher đa GPU, sống lâu hơn tiến trình chính và vẫn giữ GPU. `fuser -v /dev/nvidia*` (hoặc `lsof /dev/nvidia0`) liệt kê mọi tiến trình của bạn đang mở một thiết bị GPU, kể cả những tiến trình `nvidia-smi` không hiện; kiểm tra chúng bằng `ps` rồi gửi SIGTERM.

</details>

## Tìm hiểu thêm {#learn-more}

- [The Missing Semester of Your CS Education (MIT)](https://missing.csail.mit.edu/): bài giảng "Command-line Environment" trình bày điều khiển job, tín hiệu và terminal multiplexer.
- [William Shotts, The Linux Command Line](https://linuxcommand.org/tlcl.php): chương "Processes" (ps, top, jobs, tín hiệu, kill).
- `man 7 signal` liệt kê mọi tín hiệu kèm số hiệu và hành động mặc định trên hệ thống của bạn; `man ps` giải thích tất cả các mã STAT.
- `man proc` giải thích mọi file trong `/proc`, gồm cả `status`, `fd` và `environ`.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Niceness và số luồng, đo trên CPU của máy chủ với các tiến trình chỉ được phép chạy trên một lõi (a) hoặc trên bốn lõi (b).

(a) Hai vòng lặp tính toán không ngừng chia nhau một lõi trong 3 s, vòng thứ nhất ở niceness 0, vòng thứ hai ở niceness n. Phần của kernel Linux chia thời gian CPU gán cho mỗi tiến trình một trọng số, giảm khoảng 1.25 lần với mỗi mức nice, và mỗi tiến trình được phần bằng trọng số của nó chia cho tổng hai trọng số. Ở nice 5, trọng số thứ hai bằng 1 / 1.25⁵ ≈ 0.33 trọng số thứ nhất, nên phần của nó sẽ là 0.33 / (1 + 0.33) ≈ 25%. Các phần đo được khớp với quy tắc này: 24.5% ở nice 5, 9.7% ở nice 10, 1.5% ở nice 19. Khi chạy một mình trên lõi, vòng lặp nice-19 vẫn nhận được 98%: niceness chỉ có tác dụng khi có cạnh tranh.

(b) Bốn tiến trình làm cùng các phép nhân ma trận NumPy trên bốn lõi. BLAS là thư viện thực hiện phép nhân ma trận cho NumPy và khởi động các luồng. Với một luồng BLAS mỗi tiến trình (một luồng mỗi lõi), chúng xong trong 0.54 s; với hai luồng mỗi tiến trình, 1.7 s; từ bốn luồng mỗi tiến trình (16 luồng trên 4 lõi) là khoảng 19 đến 21 s, chậm hơn tới 40×, và thời gian CPU, cộng trên mọi lõi, tăng từ 2.2 s lên khoảng 75 đến 85 s, vì các luồng thừa vẫn chiếm lõi trong khi chỉ chờ nhau. Đó là lý do nên đặt <code>OMP\_NUM\_THREADS</code> cho từng tiến trình.

</div>
