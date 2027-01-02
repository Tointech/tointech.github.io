---
title: Pipes and Text Processing
subtitle: "Pipe và xử lý văn bản"
updated: 2027-01-02
order: 2
tags: [linux, shell]
aliases: [Pipes, grep, sed, awk]
---

> **Vì sao quan trọng?** Một lần chạy huấn luyện sinh ra rất nhiều văn bản: log, chỉ số, file cấu hình, thông báo lỗi. Phần lớn câu hỏi bạn đặt ra về một lần chạy ("loss có bị NaN không?", NaN là "not a number", kết quả của một phép tính bị hỏng; "epoch nào có validation accuracy tốt nhất?", "trong 40 lần chạy của tôi, lần nào bị crash?") đều có thể trả lời bằng một dòng lệnh trong terminal, trong vài giây, mà không cần mở notebook hay chép file về laptop. Làm được vậy là vì mỗi chương trình đọc vào một luồng văn bản và ghi ra một luồng khác, và shell có thể đưa đầu ra của chương trình này vào đầu vào của chương trình kế tiếp.

**Cần biết trước:** [[The Shell and the Filesystem]]<br>**Đọc tiếp:** [[Processes and Resources]] · [[Users, Permissions and Scripts]] · [[tmux and Long-Running Jobs]] · [[Debugging Training]]
{: .nb-path}

Mọi ví dụ trong bài đều dùng chung một file log huấn luyện nhỏ, để bạn tự kiểm tra được từng kết quả. Hãy tạo nó trên bất kỳ máy Linux nào bằng cách dán khối lệnh sau (lệnh `cat` ghi mọi thứ cho tới dòng `EOF` vào file):

```bash
cat > train.log <<'EOF'
[2026-12-06 10:00:37] train epoch=1 step=100 loss=2.4176 lr=3.0e-04
[2026-12-06 10:01:14] train epoch=1 step=200 loss=2.1135 lr=3.0e-04
[2026-12-06 10:01:51] train epoch=1 step=300 loss=1.8403 lr=3.0e-04
[2026-12-06 10:02:28] train epoch=1 step=400 loss=1.6164 lr=3.0e-04
[2026-12-06 10:02:48] val epoch=1 loss=0.9820 acc=0.6412
[2026-12-06 10:03:25] train epoch=2 step=500 loss=1.4503 lr=3.0e-04
[2026-12-06 10:04:02] train epoch=2 step=600 loss=1.2904 lr=3.0e-04
[2026-12-06 10:04:39] train epoch=2 step=700 loss=1.1833 lr=3.0e-04
[2026-12-06 10:05:16] train epoch=2 step=800 loss=1.0445 lr=3.0e-04
[2026-12-06 10:05:36] val epoch=2 loss=0.7714 acc=0.7290
[2026-12-06 10:06:13] train epoch=3 step=900 loss=0.9618 lr=3.0e-04
[2026-12-06 10:06:50] train epoch=3 step=1000 loss=0.8894 lr=3.0e-04
[2026-12-06 10:07:27] train epoch=3 step=1100 loss=nan lr=3.0e-04
[2026-12-06 10:08:04] train epoch=3 step=1200 loss=0.7616 lr=3.0e-04
[2026-12-06 10:08:24] val epoch=3 loss=0.7031 acc=0.7521
[2026-12-06 10:09:01] train epoch=4 step=1300 loss=0.7004 lr=3.0e-04
[2026-12-06 10:09:38] train epoch=4 step=1400 loss=0.6884 lr=3.0e-04
[2026-12-06 10:10:15] train epoch=4 step=1500 loss=0.6459 lr=3.0e-04
[2026-12-06 10:10:52] train epoch=4 step=1600 loss=0.5948 lr=3.0e-04
[2026-12-06 10:11:12] val epoch=4 loss=0.7102 acc=0.7488
EOF
```

Lần chạy này ghi một dòng `train` sau mỗi 100 step (một step là một lần cập nhật mô hình) và một dòng `val`, tức validation trên dữ liệu không dùng để huấn luyện, sau mỗi epoch (một lượt đi qua dữ liệu huấn luyện). `loss` là sai số mà việc huấn luyện cố làm giảm, `acc` là accuracy, tức tỉ lệ câu trả lời đúng, còn `lr` là learning rate, trong đó `3.0e-04` nghĩa là 0.0003. Ở step 1100, loss là `nan`. Một step như vậy có thể xảy ra trong một lần chạy mixed precision, tức làm một phần phép tính bằng số 16 bit để tiết kiệm thời gian và bộ nhớ; phần ví dụ thực hành bên dưới sẽ quay lại chuyện này.

## stdin, stdout và stderr {#stdin-stdout-and-stderr}

Mỗi tiến trình khi khởi động đều có sẵn ba **file descriptor** đang mở. File descriptor (fd) là một số nguyên nhỏ đại diện cho một thứ mà chương trình đang mở. Khi ghi, chương trình nói với kernel "hãy ghi đoạn văn bản này vào số 1". Với mỗi tiến trình, kernel giữ một bảng cho biết mỗi số nghĩa là gì: một file, một terminal, một kết nối mạng hay một pipe (giải thích bên dưới). Ba số đầu tiên có vai trò cố định:

| fd | Tên | Mặc định trong shell tương tác |
|---|---|---|
| 0 | đầu vào chuẩn (stdin) | bàn phím của bạn, thông qua TTY |
| 1 | đầu ra chuẩn (stdout) | terminal |
| 2 | lỗi chuẩn (stderr) | cũng là terminal |

Dù đằng sau các con số này là gì, chương trình vẫn hoạt động như nhau. `print()` trong Python ghi vào fd 1. Traceback, thông báo Python in ra khi dừng vì lỗi, đi vào fd 2. Bình thường cả hai đều ra terminal nên trên màn hình chúng trông như nhau. Nhưng đó là hai luồng riêng, và shell có thể gửi mỗi luồng đi một nơi khác, chẳng hạn dữ liệu vào file còn lỗi vẫn hiện trên màn hình.

Bạn có thể xem bảng này của bất kỳ tiến trình nào trong `/proc`:

```bash
ls -l /proc/self/fd    # các fd của chính tiến trình ls này: 0, 1, 2 trỏ tới TTY của bạn, ví dụ /dev/pts/3
```

## Chuyển hướng một luồng vào file {#redirecting-a-stream-to-a-file}

```bash
python train.py > out.log           # stdout vào out.log (file bị xóa trắng trước!)
python train.py >> out.log          # stdout ghi nối vào cuối out.log
python train.py 2> err.log          # stderr vào err.log
python train.py > out.log 2>&1      # stdout vào out.log, rồi stderr đi theo nơi stdout đang trỏ tới
python train.py &> all.log          # cách viết tắt của bash cho dòng trên
python eval.py < inputs.txt         # stdin đọc từ một file
python train.py > /dev/null 2>&1    # vứt bỏ mọi thứ
```

Phần lớn lỗi ở đây đến từ hai chi tiết sau.

**`>` xóa trắng file trước khi lệnh chạy.** `sort data.txt > data.txt` không sắp xếp file tại chỗ: shell cắt `data.txt` về 0 byte, rồi mới khởi động `sort`, và `sort` đọc một file rỗng. Hãy ghi ra một file mới rồi đổi tên, hoặc dùng tùy chọn của chính chương trình, ở đây là `sort -o data.txt data.txt`, lệnh này đọc hết rồi mới ghi. Thêm `set -o noclobber` vào `~/.bashrc` sẽ khiến `>` từ chối ghi đè lên file đã có.

**`2>&1` nghĩa là "cho fd 2 trỏ tới đúng nơi fd 1 đang trỏ tới ngay lúc này", và shell xử lý các chuyển hướng từ trái sang phải.** Vì vậy thứ tự rất quan trọng:

```bash
cmd > log 2>&1   # 1 -> log, rồi 2 -> (nơi 1 đang trỏ) = log.       Cả hai đều vào file.
cmd 2>&1 > log   # 2 -> (nơi 1 đang trỏ) = terminal, rồi 1 -> log.  Lỗi vẫn hiện trên màn hình.
```

`/dev/null` là một thiết bị nhận mọi thứ ghi vào rồi vứt đi. Chương trình nào đọc từ nó sẽ được báo ngay là đã hết file. Hãy gửi vào đó những output bạn không cần giữ.

## Nối các chương trình bằng pipe {#connecting-programs-with-pipes}

Pipe (ống), viết bằng một dấu gạch đứng giữa hai lệnh, nối stdout của tiến trình này vào stdin của tiến trình kế tiếp:

```bash
grep ' val ' train.log | wc -l     # đếm số dòng validation: in ra 4
```

Shell khởi động cả hai chương trình cùng lúc và tạo một **pipe**, tức một bộ đệm nhỏ trong kernel, một vùng nhớ nơi văn bản nằm chờ được lấy đi (mặc định 64 KiB trên Linux, khoảng 1,000 dòng của log này). `grep` ghi vào đó; `wc` đọc ra từ đó. Nếu `wc` chậm, bộ đệm đầy và `grep` phải tạm dừng cho tới khi có chỗ trống; nếu `grep` chậm, `wc` phải chờ. Không có gì được ghi xuống đĩa. Các lệnh nối với nhau như vậy gọi là một **pipeline**. Pipeline này gần như không tốn bộ nhớ ngay cả với file 50 GB, vì `grep` và `wc` xử lý xong mỗi dòng là quên dòng đó (Hình 1).

<figure class="nb-fig">
<svg viewBox="0 0 600 170" width="600" role="img" aria-label="Một pipeline: train.log đi vào grep, stdout của grep đi qua một pipe tới wc; stderr của cả hai đi ra terminal">
<rect class="fm" x="10" y="45" width="90" height="40" rx="5"/>
<text class="t tc" x="55" y="70">train.log</text>
<rect class="fb" x="160" y="40" width="120" height="50" rx="6"/>
<rect class="c1" x="160" y="40" width="120" height="50" rx="6"/>
<text class="t tc" x="220" y="62">grep ' val '</text>
<text class="ts tc" x="220" y="79">tiến trình 1</text>
<rect class="fb" x="390" y="40" width="100" height="50" rx="6"/>
<rect class="c1" x="390" y="40" width="100" height="50" rx="6"/>
<text class="t tc" x="440" y="62">wc -l</text>
<text class="ts tc" x="440" y="79">tiến trình 2</text>
<line class="c3 thick" x1="100" y1="65" x2="160" y2="65"/>
<text class="ts tc" x="130" y="58">fd 3</text>
<rect class="f3" fill-opacity="0.25" x="300" y="55" width="70" height="20" rx="3"/>
<text class="ts tc" x="335" y="69">pipe buffer</text>
<line class="c3 thick" x1="280" y1="65" x2="300" y2="65"/>
<line class="c3 thick" x1="370" y1="65" x2="390" y2="65"/>
<text class="ts tc" x="290" y="50">fd 1</text>
<text class="ts tc" x="380" y="50">fd 0</text>
<line class="c3 thick" x1="490" y1="65" x2="530" y2="65"/>
<rect class="fm" x="530" y="45" width="60" height="40" rx="5"/>
<text class="t tc" x="560" y="70">TTY</text>
<line class="c2 dash" x1="220" y1="90" x2="220" y2="135"/>
<line class="c2 dash" x1="440" y1="90" x2="440" y2="135"/>
<line class="c2 dash" x1="220" y1="135" x2="560" y2="135"/>
<line class="c2 dash" x1="560" y1="135" x2="560" y2="85"/>
<text class="ts" x="250" y="155">fd 2 (stderr) của cả hai tiến trình vẫn đi ra terminal</text>
</svg>
<figcaption>Hình 1. Một pipeline hai chặng. Màu xanh lá: đường đi của dữ liệu. <code>grep</code> tự mở train.log (fd 3, số còn trống tiếp theo) và ghi ra stdout của nó (fd 1); bộ đệm pipe của kernel chuyển các dòng tới stdin (fd 0) của <code>wc</code>. Màu cam: stderr không đi qua pipe, nên thông báo lỗi từ bất kỳ chặng nào vẫn hiện lên màn hình của bạn.</figcaption>
</figure>

Vì stderr không nằm trong pipe, khi bạn pipe `python train.py` vào `grep loss`, traceback vẫn hiện trên màn hình nhưng `grep` không nhìn thấy chúng. Muốn pipe cả hai luồng, hãy chuyển hướng stderr vào stdout trước:

```bash
python train.py 2>&1 | grep loss    # giờ traceback cũng đi qua grep
python train.py |& grep loss        # cách viết tắt của bash cho cùng việc đó
```

### Triết lý Unix {#the-unix-philosophy}

Mỗi công cụ dưới đây chỉ làm một việc nhỏ trên các dòng văn bản: chọn dòng (`grep`), cắt cột (`cut`, `awk`), viết lại (`sed`), sắp xếp, đếm. Không công cụ nào biết gì về log huấn luyện, nhưng khi nối lại bằng pipe, chúng trả lời được các câu hỏi về một file log. Hãy dựng pipeline từng chặng một: viết lệnh đầu tiên, xem output, pipe vào `head` để chỉ xem 10 dòng đầu, thêm lệnh tiếp theo, rồi lặp lại. Bấm phím mũi tên lên và viết nối vào dòng cũ; đừng cố viết cả pipeline một lần.

### Vừa xem vừa lưu bằng tee {#watching-and-saving-with-tee}

```bash
python train.py 2>&1 | tee train.log        # hiện output trên màn hình VÀ ghi vào train.log
python train.py 2>&1 | tee -a train.log     # ghi nối vào cuối thay vì ghi đè
```

`tee` sao chép stdin của nó ra stdout và vào một file, giống một khớp nối chữ T trên đường ống. Hãy dùng nó khi bạn vừa theo dõi một lần chạy trên màn hình vừa muốn giữ lại log, như trong [[tmux and Long-Running Jobs]].

### Vì sao log trống trơn {#why-the-log-is-empty}

Bạn chạy `python train.py > train.log`, rồi chạy `tail -f train.log`, lệnh in các dòng mới của một file ngay khi chúng tới, nhưng nó không hiện gì suốt mấy phút, thậm chí mấy giờ. Chương trình vẫn chạy bình thường. Output của nó đang nằm chờ trong một **bộ đệm** (buffer), tức một vùng nhớ gom văn bản lại trước khi ghi ra.

Khi stdout là terminal, Python đẩy hết bộ đệm ra (flush) sau mỗi dòng. Khi stdout là file hoặc pipe, Python chờ đến khi bộ đệm đầy rồi mới ghi tất cả cùng một lúc. Cách này nhanh hơn, vì một lần ghi lớn tốn ít công hơn nhiều lần ghi nhỏ, nhưng làm bạn thấy kết quả muộn.

Muộn bao lâu thì tùy kích thước bộ đệm. Trên ổ đĩa cục bộ, nó chứa khoảng 8 KiB cho tới Python 3.13 và 128 KiB từ bản 3.14; trên hệ thống file qua mạng (NFS), nó có thể lên tới 1 MiB ở mọi phiên bản. Một dòng của log ở trên dài khoảng 66 ký tự, mỗi ký tự một byte, nên 128 KiB, tức 131,072 byte, chứa được 131,072 / 66 ≈ 2,000 dòng. Lần chạy này khoảng 34 giây in một dòng, và 2,000 · 34 = 68,000 giây là gần 19 giờ. Vậy với Python 3.14 trên ổ cục bộ, file sẽ trống trơn suốt hơn 18 giờ huấn luyện. Sửa bằng một trong các cách sau:

```bash
python -u train.py > train.log              # -u: stdout và stderr không dùng bộ đệm
PYTHONUNBUFFERED=1 python train.py > train.log
```

hoặc dùng `print(..., flush=True)` trong code. Thanh tiến độ của `tqdm`, một package Python cho thấy vòng lặp đã chạy tới đâu, ghi vào stderr, và Python đẩy stderr ra sau mỗi dòng ngay cả khi nó được chuyển hướng. Vấn đề này cũng xuất hiện ở giữa một pipeline, vì `grep` cũng dùng bộ đệm khi output của nó là một pipe (`cut -c1-40` giữ lại 40 ký tự đầu của mỗi dòng):

```bash
tail -f train.log | grep val | cut -c1-40                   # có thể không in gì trong một lúc lâu
tail -f train.log | grep --line-buffered val | cut -c1-40   # in từng dòng val ngay khi nó tới
```

## Đọc file và theo dõi log {#reading-files-and-following-logs}

```bash
less train.log        # xem file từng trang; less không nạp cả file nên dùng tốt với log rất lớn
head -n 5 train.log   # 5 dòng đầu
tail -n 5 train.log   # 5 dòng cuối
tail -f train.log     # in phần cuối và tiếp tục in các dòng mới khi chúng được ghi; Ctrl-C để dừng
tail -F train.log     # như -f, nhưng vẫn chạy tiếp khi file bị xóa rồi tạo lại (xoay vòng log, khởi động lại)
wc -l train.log       # số dòng: 20 train.log
```

Xoay vòng log (log rotation), trong chú thích của `tail -F`, nghĩa là thỉnh thoảng hệ thống đổi tên file log cũ và mở một file mới mang tên ban đầu. Chỉ dùng `-f` thì bạn vẫn theo dõi file cũ.

Trong `less`: Space và `b` để lật trang xuống và lên, `g` và `G` nhảy về đầu và cuối file, `/nan` tìm xuôi (rồi `n` tới kết quả tiếp theo, `N` về kết quả trước), `F` chuyển sang chế độ theo dõi giống `tail -f` (Ctrl-C để quay lại xem từng trang như thường), và `q` để thoát. `less -S` không cho dòng dài tự xuống dòng, tiện khi xem các file CSV có nhiều cột. Đừng `cat` một file log 2 GB ra terminal: terminal sẽ mất mấy phút để vẽ ra những dòng chữ bạn không thể đọc kịp.

## Tìm dòng bằng grep {#finding-lines-with-grep}

`grep PATTERN FILE...` in ra mọi dòng khớp với một mẫu (pattern).

```bash
grep nan train.log              # các dòng chứa "nan"
grep -n 'loss=nan' train.log    # kèm số dòng: 13:[2026-12-06 10:07:27] train epoch=3 ...
grep -c 'loss=nan' train.log    # đếm số dòng khớp: 1
grep -i error *.log             # không phân biệt hoa thường, trên nhiều file (mỗi dòng có tên file đứng trước)
grep -v ' train ' train.log     # đảo ngược: các dòng KHÔNG khớp (ở đây là 4 dòng val)
grep -r 'lr:' configs/          # tìm đệ quy trong cả thư mục
grep -rl 'loss=nan' runs/       # chỉ in tên các file có chứa dòng khớp
grep -w step train.log          # chỉ khớp nguyên từ: "step" nhưng không khớp "steps"
grep -A 3 Traceback err.log     # mỗi dòng khớp kèm 3 dòng phía sau (After; -B phía trước, -C cả hai)
grep -o 'acc=[0-9.]*' train.log # chỉ in phần khớp, mỗi phần một dòng
```

Mẫu ở đây là một **biểu thức chính quy** (regular expression, regex): một ngôn ngữ nhỏ để mô tả văn bản. Nó không giống glob của shell. Trong glob, `*` là một đoạn văn bản bất kỳ; trong biểu thức chính quy, nó nghĩa là "lặp lại thứ đứng trước", nên "đoạn văn bản bất kỳ" được viết là `.*`. Những thành phần bạn cần nhiều nhất:

| Mẫu | Khớp với |
|---|---|
| `.` | một ký tự bất kỳ |
| `*` | phần tử đứng trước, lặp lại từ 0 lần trở lên (`a*` khớp với chuỗi rỗng, `a`, `aa`, ...) |
| `^` / `$` ở hai đầu | đầu / cuối dòng (`^\[2026` khớp với các dòng bắt đầu bằng `[2026`; phải có dấu gạch chéo ngược vì một dấu `[` trần sẽ mở một tập) |
| `[0-9]`, `[a-z_]`, `[^ ]` | một ký tự trong một tập: một chữ số, một chữ thường hoặc `_`, bất cứ gì trừ dấu cách (`^` nằm trong ngoặc vuông nghĩa là "không phải") |
| `+`, `?`, `{2,4}` | phần tử đứng trước lặp lại một lần trở lên, không hoặc một lần, từ 2 đến 4 lần; cần dùng `grep -E` (regex mở rộng) |
| `\.` | đúng một dấu chấm |

```bash
grep -E 'loss=(nan|inf)' train.log     # dấu gạch đứng trong ( ) nghĩa là "hoặc": loss bằng NaN hoặc vô cùng
grep -E 'step=[0-9]+000 ' train.log    # các step 1000, 2000, ...
grep -F '[2026-12-06 10:0' train.log   # -F: chuỗi cố định, không phải regex; [ và . được hiểu đúng như ký tự
```

Ở lệnh thứ hai, `[0-9]+` là một hoặc nhiều chữ số và `000` là ba số 0, nên nó khớp với `step=1000 ` nhưng không khớp với `step=1100 `.

Luôn đặt mẫu trong dấu nháy đơn, để shell không tự khai triển các ký tự `*`, `$` hay `[` trong đó trước.

**ripgrep** (`rg`, không bắt buộc, trên Ubuntu là gói `ripgrep`) làm công việc của `grep -r`. Nó mặc định tìm trong mọi thư mục con, và bỏ qua các file nhị phân (file không phải văn bản, như ảnh và checkpoint) cùng các file liệt kê trong `.gitignore`. Nó cũng dùng nhiều lõi CPU cùng lúc. Vì vậy trên một dự án lớn, nó đọc ít hơn `grep -r` rất nhiều và xong sớm hơn: `rg 'def forward'` tìm mọi hàm `forward` trong code mà không lục thư mục dữ liệu, nếu thư mục đó có trong `.gitignore`. Hãy giữ `grep` thường cho script, vì máy Linux nào cũng có nó.

## Sắp xếp, đếm và cắt cột {#sorting-counting-and-cutting-columns}

Lệnh đầu tiên ở đây dùng `awk`, công cụ có phần riêng ở bên dưới. `awk '{print $3}'` in ra từ thứ ba của mỗi dòng, mà trong log này là `train` hoặc `val`.

```bash
awk '{print $3}' train.log | sort | uniq -c     # mỗi loại có bao nhiêu dòng
```

```text
     16 train
      4 val
```

`uniq` chỉ so mỗi dòng với dòng ngay trước nó, nên nó chỉ bỏ được các dòng trùng khi chúng nằm cạnh nhau. Vì thế phải có `sort` trước: nó đưa các dòng giống nhau về một chỗ. `uniq -c` còn ghi số lần xuất hiện vào đầu mỗi dòng. Thêm `sort -rn` ở cuối để số đếm lớn nhất lên đầu. Ba lệnh này đếm được mọi danh sách từ hay dòng: thông báo lỗi, mỗi job chạy trên GPU nào, các nhãn trong một file CSV.

```bash
sort -n file              # sắp theo giá trị số (nếu không, "10" sẽ đứng trước "9")
sort -rn file             # theo số, lớn nhất lên đầu
sort -t, -k3 -n data.csv  # tách trường theo dấu phẩy, sắp theo trường 3 dạng số
sort -h sizes.txt         # kích thước dạng dễ đọc: 512K < 3M < 2G (dùng sau du -sh)
sort -u file              # sắp xếp và bỏ các dòng trùng
cut -d, -f1,3 data.csv    # trường 1 và 3 của một file phân tách bằng dấu phẩy
cut -d' ' -f3 train.log   # trường thứ ba, phân tách bằng dấu cách: train, train, ..., val
column -t -s, data.csv    # căn một file CSV thành các cột dễ đọc
wc -l                     # đếm dòng (-w đếm từ, -c đếm byte)
tr ',' '\t' < a.csv       # thay ký tự: dấu phẩy thành tab
```

Một **trường** (field) là một cột của dòng. `cut` mở một trường mới tại mỗi dấu phân cách, tức ký tự ngăn giữa các cột. Với `a  b` có hai dấu cách, nó thấy một trường rỗng ở giữa, và `b` thành trường 3. `awk` (bên dưới) coi bao nhiêu dấu cách liền nhau cũng là một chỗ ngăn, nên hãy dùng nó cho những log căn cột bằng nhiều dấu cách.

Ba lệnh đó cũng dùng được cho một văn bản lớn hơn nhiều. Pipeline sau đếm số lần xuất hiện của mỗi từ trong văn bản:

```bash
tr -cs 'A-Za-z' '\n' < text.txt | tr 'A-Z' 'a-z' | sort | uniq -c | sort -rn
```

1. Lệnh `tr` đầu tiên thay mỗi chuỗi ký tự không phải chữ cái bằng một dấu xuống dòng, nên mỗi từ nằm trên một dòng riêng. `-c` nghĩa là "mọi thứ trừ các ký tự này", còn `-s` gộp các dấu xuống dòng lặp lại thành một.
2. Lệnh `tr` thứ hai đổi mọi chữ cái thành chữ thường, để "The" và "the" được tính là cùng một từ.
3. `sort` đưa các từ giống nhau về cạnh nhau, và `uniq -c` đếm chúng.
4. `sort -rn` đưa từ xuất hiện nhiều nhất lên đầu.

Hình 2 chạy pipeline này trên văn bản thật và đo thời gian cùng bộ nhớ tăng thế nào theo kích thước đầu vào, đặt cạnh một chương trình awk một dòng và một script Python làm cùng việc.

<figure class="nb-fig">
<img src="/assets/img/notebook/pipes-text-word-count.png" alt="Ba panel. a: biểu đồ cột ngang của mười hai từ xuất hiện nhiều nhất trong tiny-shakespeare theo kết quả đếm của pipeline, đứng đầu là the (6,287), and, i và to; tổng 208,503 từ, 11,455 từ khác nhau. b: đồ thị log-log của thời gian chạy theo kích thước đầu vào từ 5.6 đến 178 MB; pipeline dùng sort và Python cùng tăng lên khoảng 14 và 12 giây, awk lên 6 giây, còn grep -c, vốn chỉ đọc file, mất 0.3 giây. c: đồ thị log-log của bộ nhớ đỉnh theo kích thước đầu vào; awk và grep giữ quanh 3 MiB, pipeline quanh 8 MiB và Python quanh 12 MiB ở mọi kích thước, trong khi sort khi được đưa một file chứa các từ (nét đứt) tăng từ khoảng 100 MiB lên 3,200 MiB." loading="lazy">
<figcaption>Hình 2. Đếm từ trong văn bản của Shakespeare. (a) Mười hai từ xuất hiện nhiều nhất mà pipeline in ra, kèm số lần. (b) Thời gian khi văn bản lớn dần tới 178 MB: pipeline và script Python gần bằng nhau (14.2 s và 12.4 s), còn một chương trình awk nhanh gấp đôi (6.0 s) vì nó không phải sắp xếp. (c) Bộ nhớ đỉnh, tức lượng nhiều nhất từng dùng tại một thời điểm. Các công cụ xử lý từng dòng một cần một lượng như nhau với mọi kích thước văn bản; <code>sort</code> phải thấy toàn bộ đầu vào trước, và dùng khoảng 3,200 MiB khi được đưa một file. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: tiny-shakespeare từ repository char-rnn của Karpathy (2015, giấy phép MIT), văn bản các vở kịch của Shakespeare (phạm vi công cộng). Hình vẽ riêng cho notebook này (đo trên CPU của máy chủ).</span></figcaption>
</figure>

## Sửa một luồng bằng sed {#editing-a-stream-with-sed}

`sed` áp các lệnh chỉnh sửa lên từng dòng khi dòng đó đi qua. Gần như mọi cách dùng hằng ngày đều là lệnh thay thế `s/old/new/`:

```bash
sed 's/val/VAL/' train.log           # thay chỗ khớp đầu tiên trên mỗi dòng
sed 's/=/ /g' train.log              # g: thay mọi chỗ khớp trên dòng
sed -E 's/[a-z_]+=//g' train.log     # xóa mọi "key=": chỉ giữ lại các giá trị
sed -n '10,15p' train.log            # chỉ in dòng 10 đến 15 (-n: không in gì trừ khi được yêu cầu)
sed '/^#/d' config.txt               # xóa các dòng chú thích
sed 's#/old/path#/new/path#g' f.sh   # ký tự nào cũng làm dấu phân cách được; dùng # để khỏi phải escape /
```

Ở dòng thứ ba, `[a-z_]+=` nghĩa là một hoặc nhiều chữ thường hay dấu gạch dưới, theo sau là `=`, còn khoảng trống giữa hai dấu gạch chéo cuối nghĩa là "thay bằng không có gì". Nó biến `[2026-12-06 10:00:37] train epoch=1 step=100 loss=2.4176 lr=3.0e-04` thành `[2026-12-06 10:00:37] train 1 100 2.4176 3.0e-04`, một bảng có dấu cách giữa các cột, `awk` và `cut` đọc được ngay. Ở dòng thứ năm, `/^#/` chọn các dòng bắt đầu bằng `#`, và `d` xóa chúng.

`sed -i` sửa file **tại chỗ**, và đây là thao tác phá hủy: một mẫu sai sẽ thay đổi file và không có cách hoàn tác. Hãy chạy lệnh không có `-i` trước và đọc output, hoặc để `sed` giữ một bản sao lưu bằng `sed -i.bak 's/lr: 3e-4/lr: 1e-4/' config.yaml` (bản gốc được lưu thành `config.yaml.bak`). macOS dùng một phiên bản `sed` khác (từ BSD, một họ Unix khác), bắt buộc phải có một đối số sau `-i`, là phần đuôi của file sao lưu. Đối số rỗng `''` nghĩa là không sao lưu: `sed -i '' 's/a/b/' file`.

## Cột và phép tính với awk {#columns-and-arithmetic-with-awk}

`awk` đọc đầu vào từng dòng một, tách mỗi dòng thành các trường theo khoảng trắng (`$1`, `$2`, ..., trong đó `$NF` là trường cuối và `$0` là cả dòng) rồi chạy một chương trình nhỏ trên mỗi dòng. Một chương trình là danh sách các cặp `condition { action }` (điều kiện và hành động): với mỗi dòng thỏa điều kiện, awk thực hiện hành động. Trong `$3 == "val" {print $4, $6}`, điều kiện là "trường 3 là `val`" và hành động là in trường 4 và trường 6. Không có điều kiện thì hành động chạy trên mọi dòng, còn không có hành động thì cả dòng được in ra. Khối `END { }` chạy sau dòng cuối cùng. Hãy viết chương trình awk trong dấu nháy đơn, vì `$3` với awk là "trường 3", còn với shell lại là "đối số thứ ba".

```bash
awk '{print $3}' train.log                         # trường 3: train hoặc val
awk '$3 == "val" {print $4, $6}' train.log         # epoch và acc của mọi dòng val
awk -F, '$2 > 0.9 {print $1}' preds.csv            # -F đặt ký tự phân cách: CSV, cột 2 lớn hơn 0.9
awk 'NR % 100 == 0' big.log                        # NR là số thứ tự dòng, % là phép lấy số dư: cứ 100 dòng lấy một
```

Trong log của chúng ta, trường 6 chứa `loss=2.4176` ở dòng train và `acc=0.6412` ở dòng val. Để lấy riêng con số, hãy dùng `split(s, a, "=")`. Hàm này cắt đoạn văn bản `s` tại mỗi dấu `=` và cất các mảnh vào mảng `a`. Với văn bản `acc=0.6412`, `a[1]` là `acc` và `a[2]` là `0.6412`.

## Ví dụ thực hành trên log huấn luyện {#worked-examples-on-the-training-log}

**Trích đường cong loss** dưới dạng step và loss, sẵn sàng để vẽ đồ thị:

```bash
awk '$3 == "train" { split($5, s, "="); split($6, l, "="); print s[2], l[2] }' train.log > loss.txt
head -3 loss.txt
```

```text
100 2.4176
200 2.1135
300 1.8403
```

Hãy đọc chương trình awk từ trái sang phải:

1. `$3 == "train"` chọn các dòng train.
2. `split($5, s, "=")` cắt `step=100` tại dấu `=`. Từ `step` vào `s[1]`, còn số `100` vào `s[2]`.
3. `split($6, l, "=")` làm y như vậy với `loss=2.4176`, nên `l[2]` là `2.4176`.
4. `print s[2], l[2]` in ra hai con số đó.

Một file văn bản hai cột như thế này nạp được bằng một dòng NumPy (`np.loadtxt("loss.txt")`), hoặc vẽ ngay trong terminal bằng các công cụ không bắt buộc như `gnuplot`.

**Đếm và tìm vị trí các loss NaN:**

```bash
grep -c 'loss=nan' train.log      # 1
grep -n 'loss=nan' train.log      # 13:[2026-12-06 10:07:27] train epoch=3 step=1100 loss=nan lr=3.0e-04
```

Hãy nhìn các dòng sau dòng NaN. Ở đây loss tiếp theo là 0.7616, một giá trị bình thường, nên lần chạy đã hồi phục. Đây là chuyện thường gặp khi huấn luyện bằng fp16 (số 16 bit, giá trị lớn nhất là 65,504): thỉnh thoảng một gradient trở nên quá lớn để lưu, gọi là tràn số (overflow), và *gradient scaler* nhận ra điều đó rồi bỏ qua đúng lần cập nhật ấy. Nếu mọi dòng sau dòng NaN đầu tiên cũng là NaN, thì chính các trọng số của mô hình đã thành NaN và lần chạy không thể hồi phục ([[Debugging Training]] và [[Mixed-Precision Training]] giải thích cả hai trường hợp).

**Tìm validation accuracy tốt nhất và epoch tương ứng.** Có hai cách, cả hai đều in ra dòng của epoch 3:

```bash
grep ' val ' train.log | sort -t= -k4 -n -r | head -1
awk '$3 == "val" { split($6, a, "="); if (a[2] > best) { best = a[2]; line = $0 } } END { print line }' train.log
```

```text
[2026-12-06 10:08:24] val epoch=3 loss=0.7031 acc=0.7521
```

Cách dùng `sort` tách mỗi dòng tại các dấu `=` (`-t=`). Một dòng validation có ba dấu như vậy, nên nó tách thành bốn mảnh: `[2026-12-06 10:08:24] val epoch`, `3 loss`, `0.7031 acc` và `0.7521`. Mảnh thứ tư là accuracy. `-k4 -n -r` sắp theo mảnh đó dưới dạng số, lớn nhất lên đầu, và `head -1` giữ dòng đầu tiên.

Cách dùng `awk` giữ lại accuracy tốt nhất tính tới lúc đó. Biến `best` ban đầu rỗng, và ở đây được tính là 0. Mỗi khi gặp một dòng có accuracy lớn hơn, `best` nhận con số đó và `line` nhận cả dòng (`$0`). Sau dòng cuối cùng, `END` in ra dòng đã lưu.

Epoch cuối (0.7488) không phải epoch tốt nhất (0.7521 ở epoch 3). Vì vậy, nếu bạn chọn mô hình theo validation accuracy, checkpoint lưu lúc kết thúc huấn luyện không phải là cái để báo cáo; bạn cần checkpoint của epoch 3.

**Loss huấn luyện trung bình, bỏ qua NaN:**

```bash
awk '$3 == "train" && $6 != "loss=nan" { split($6, kv, "="); s += kv[2]; n++ }
     END { printf "mean train loss %.4f over %d steps\n", s / n, n }' train.log
```

```text
mean train loss 1.2132 over 15 steps
```

Với mỗi dòng train không phải NaN, `s += kv[2]` cộng loss vào một tổng dồn và `n++` cộng 1 vào bộ đếm. Cuối cùng, `s / n` là giá trị trung bình: 18.1986 / 15 ≈ 1.2132. `printf` in ra một đoạn văn bản có chỗ trống để điền: `%.4f` nhận số đầu tiên với 4 chữ số thập phân, `%d` nhận số thứ hai dưới dạng số nguyên, còn `\n` kết thúc dòng.

Bạn phải tự loại dòng NaN ra. Tùy phiên bản awk, chuỗi `nan` được đọc thành 0 hoặc thành NaN. Nếu đọc thành 0, nó không thêm gì vào tổng nhưng vẫn được đếm là dòng thứ 16, và trung bình thành 18.1986 / 16 ≈ 1.1374, tức quá thấp. Nếu đọc thành NaN, nó làm cả tổng thành NaN.

**Tóm tắt nhiều lần chạy cùng lúc.** Giả sử mỗi lần chạy có một thư mục riêng (`runs/seed0/train.log`, `runs/seed1/train.log`, ...). Một vòng lặp `for` chạy cùng những lệnh đó một lần cho mỗi file, với tên file nằm trong biến `f` ([[Users, Permissions and Scripts]] nói thêm về vòng lặp):

```bash
for f in runs/*/train.log; do
  printf '%s ' "$f"                                       # tên file, không xuống dòng
  grep ' val ' "$f" | sort -t= -k4 -n -r | head -1        # dòng val tốt nhất của file đó
done
grep -L ' val epoch=4 ' runs/*/train.log                  # -L: các lần chạy chưa bao giờ tới epoch 4 (bị crash?)
```

<figure class="nb-fig">
<div class="nb-widget" data-widget="terminal" data-config='{"files":{"~/projects/vit/logs/train.log":"[2026-12-06 10:00:37] train epoch=1 step=100 loss=2.4176 lr=3.0e-04\n[2026-12-06 10:01:14] train epoch=1 step=200 loss=2.1135 lr=3.0e-04\n[2026-12-06 10:01:51] train epoch=1 step=300 loss=1.8403 lr=3.0e-04\n[2026-12-06 10:02:28] train epoch=1 step=400 loss=1.6164 lr=3.0e-04\n[2026-12-06 10:02:48] val epoch=1 loss=0.9820 acc=0.6412\n[2026-12-06 10:03:25] train epoch=2 step=500 loss=1.4503 lr=3.0e-04\n[2026-12-06 10:04:02] train epoch=2 step=600 loss=1.2904 lr=3.0e-04\n[2026-12-06 10:04:39] train epoch=2 step=700 loss=1.1833 lr=3.0e-04\n[2026-12-06 10:05:16] train epoch=2 step=800 loss=1.0445 lr=3.0e-04\n[2026-12-06 10:05:36] val epoch=2 loss=0.7714 acc=0.7290\n[2026-12-06 10:06:13] train epoch=3 step=900 loss=0.9618 lr=3.0e-04\n[2026-12-06 10:06:50] train epoch=3 step=1000 loss=0.8894 lr=3.0e-04\n[2026-12-06 10:07:27] train epoch=3 step=1100 loss=nan lr=3.0e-04\n[2026-12-06 10:08:04] train epoch=3 step=1200 loss=0.7616 lr=3.0e-04\n[2026-12-06 10:08:24] val epoch=3 loss=0.7031 acc=0.7521\n[2026-12-06 10:09:01] train epoch=4 step=1300 loss=0.7004 lr=3.0e-04\n[2026-12-06 10:09:38] train epoch=4 step=1400 loss=0.6884 lr=3.0e-04\n[2026-12-06 10:10:15] train epoch=4 step=1500 loss=0.6459 lr=3.0e-04\n[2026-12-06 10:10:52] train epoch=4 step=1600 loss=0.5948 lr=3.0e-04\n[2026-12-06 10:11:12] val epoch=4 loss=0.7102 acc=0.7488\n"},"cwd":"~/projects/vit/logs","tasks":[{"prompt":"Hiện 5 dòng cuối của train.log.","hint":"tail -n 5 train.log","check":[{"type":"command_matches","regex":"^\\s*tail\\b"},{"type":"output_contains","text":"acc=0.7488"},{"type":"output_not_contains","text":"step=1200 "}]},{"prompt":"In dòng có NaN kèm số thứ tự dòng của nó.","hint":"grep -n nan train.log","check":{"type":"output_contains","text":"13:[2026-12-06 10:07:27]"}},{"prompt":"Chỉ trích cột loss của các dòng train.","hint":"grep train train.log | cut -d\" \" -f6 (trường thứ 6, các trường tách nhau bởi dấu cách)","check":[{"type":"command_matches","regex":"(cut|awk)"},{"type":"output_contains","text":"2.4176"},{"type":"output_not_contains","text":"epoch="}]},{"prompt":"Chỉ in dòng validation có accuracy tốt nhất.","hint":"grep \" val \" train.log | sort -t= -k4 -n -r | head -1","check":[{"type":"command_matches","regex":"sort"},{"type":"output_contains","text":"acc=0.7521"},{"type":"output_not_contains","text":"acc=0.7488"}]},{"prompt":"Đếm số dòng validation.","hint":"grep \" val \" train.log | wc -l, hoặc grep -c \" val \" train.log","check":[{"type":"command_matches","regex":"(wc\\s+-l|grep\\s+-c)"},{"type":"output_contains","text":"4"}]}]}'></div>
<figcaption>Thử xem: file log ở trên trong một shell luyện tập. Hãy giải các bài tập bằng grep, cut, sort, head, tail, wc hoặc awk; phím mũi tên lên gọi lại dòng lệnh vừa gõ để bạn sửa tiếp.</figcaption>
</figure>

## xargs và parallel {#xargs-and-parallel}

Có những chương trình không đọc stdin; chúng muốn nhận tên file qua đối số. Chẳng hạn `rm` bỏ qua những gì bạn pipe vào nó. `xargs` đọc các tên từ stdin và viết chúng vào cuối một lệnh. Nếu `find` in ra `runs/a/train.log` và `runs/b/train.log`, thì `xargs grep -l 'loss=nan'` chạy `grep -l 'loss=nan' runs/a/train.log runs/b/train.log`.

```bash
find runs -name train.log | xargs grep -l 'loss=nan'      # log nào có chứa NaN
find runs -name '*.log' -print0 | xargs -0 grep -l nan    # -print0/-0: an toàn khi tên file có dấu cách
find videos -name '*.mp4' -print0 | xargs -0 -n 1 -P 8 python extract_frames.py   # mỗi lần 8 video
```

Mặc định `xargs` tách đầu vào tại các dấu cách, nên một tên file có dấu cách sẽ thành hai tên. `-print0` và `-0` dùng một ký tự số không đặc biệt để ngăn giữa các tên. `-n 1` truyền một file cho mỗi lệnh, còn `-P 8` chạy tối đa 8 lệnh cùng lúc, nhờ đó việc tiền xử lý dùng được 8 lõi mà không phải sửa script Python. Trên server dùng chung, hãy chừa đủ lõi cho người khác; [[Processes and Resources]] chỉ cách xem còn bao nhiêu lõi rảnh. **GNU parallel** (không bắt buộc, gói `parallel`) làm việc tương tự nhưng kiểm soát được nhiều hơn, ví dụ `parallel -j 8 python extract_frames.py ::: videos/*.mp4`, và giữ cho output của các job khác nhau không bị trộn lẫn.

## Đọc log JSON bằng jq {#reading-json-logs-with-jq}

JSON là một định dạng văn bản lưu các giá trị kèm theo tên. Nhiều chương trình huấn luyện ghi chỉ số của chúng dưới dạng **JSON lines** (JSONL), mỗi dòng một đối tượng JSON, ví dụ `{"split": "val", "epoch": 3, "loss": 0.7031, "acc": 0.7521}`. `jq` (không bắt buộc, gói `jq`) chọn bản ghi và trường từ những file như vậy, giống như `grep`, `cut` và `awk` làm với văn bản thường.

```bash
jq -c 'select(.split == "val")' metrics.jsonl                   # các bản ghi val, mỗi bản ghi một dòng (-c gọn)
jq -r 'select(.split == "val") | "\(.epoch) \(.acc)"' metrics.jsonl   # epoch và acc dạng văn bản thường (-r raw)
jq -s 'map(select(.split == "val")) | max_by(.acc)' metrics.jsonl     # -s: đọc mọi dòng vào một mảng
jq '.' config.json                                              # in đẹp bất kỳ file JSON nào
```

Trong các bộ lọc này, `.split` nghĩa là trường `split` của bản ghi hiện tại, và `select(...)` chỉ giữ một bản ghi nếu điều kiện trong ngoặc là đúng. Dấu gạch đứng chuyển kết quả cho bộ lọc tiếp theo, giống như pipe của shell.

- Ở lệnh thứ hai, mỗi `\(...)` đặt một giá trị vào văn bản được in ra.
- Ở lệnh thứ ba, `-s` trước hết gom mọi bản ghi vào một mảng. Sau đó `map` áp dụng `select` cho từng bản ghi, và `max_by(.acc)` trả về bản ghi có accuracy cao nhất.

Trên cùng dữ liệu với log dạng văn bản, lệnh thứ ba in ra bản ghi của epoch 3. Với JSON, bạn lấy một trường theo tên, nên các lệnh vẫn chạy đúng khi chương trình thêm trường hoặc đổi thứ tự. Với log dạng văn bản, chỉ cần thêm một từ trước `loss` là mọi số cột đều bị lệch. Có một cái bẫy: `json.dumps` của Python ghi NaN thành `NaN` trần, vốn không phải JSON hợp lệ, và những chương trình tuân thủ chặt tiêu chuẩn sẽ từ chối dòng đó. Thay vào đó, hãy ghi `null` (hoặc một chuỗi).

## Tóm tắt nhanh {#cheat-sheet}

Các lệnh trong bài, gom lại một chỗ.

| Lệnh | Ý nghĩa |
|---|---|
| `cmd > f`, `cmd >> f` | stdout vào file (ghi đè, ghi nối) |
| `cmd > f 2>&1` | stdout và stderr vào cùng một file (thứ tự quan trọng) |
| `cmd 2> /dev/null` | bỏ đi các thông báo lỗi |
| `a pipe b` (viết bằng dấu gạch đứng) | stdout của `a` trở thành stdin của `b` |
| `cmd 2>&1 pipe tee log` | vừa hiện output vừa lưu lại |
| `python -u train.py` | output không qua bộ đệm, nên log hiện ra ngay |
| `less f` (rồi `/`, `n`, `F`, `q`) | xem từng trang và tìm trong file |
| `tail -f log`, `tail -F log` | theo dõi một log đang dài ra |
| `grep -n -i pat f` | các dòng khớp, kèm số dòng, không phân biệt hoa thường |
| `grep -rl pat dir` | các file trong `dir` có chứa `pat` |
| `grep -E 'step=[0-9]+'` | biểu thức chính quy mở rộng |
| `sort -n`, `sort -rn`, `sort -h` | theo số, theo số giảm dần, theo kích thước dễ đọc |
| `sort pipe uniq -c pipe sort -rn` | đếm số lần xuất hiện, nhiều nhất lên đầu |
| `cut -d, -f2` | trường 2 của một file CSV |
| `sed 's/a/b/g'` | thay văn bản trong một luồng (`-i.bak` để sửa tại chỗ kèm bản sao lưu) |
| `awk '{print $3}'` | in một cột phân tách bằng khoảng trắng |
| `awk '{s += $2} END {print s / NR}'` | trung bình của cột 2 |
| `xargs -0 -P 8 -n 1 cmd` | chạy `cmd` trên từng đầu vào, mỗi lần 8 lệnh |
| `jq -c 'select(.split == "val")'` | lọc các dòng JSON |

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn muốn cả output lẫn traceback của `python train.py` nằm chung trong file `all.log`. Bạn gõ gì, và vì sao `python train.py 2>&1 > all.log` vẫn để lỗi hiện trên màn hình?</summary>

`python train.py > all.log 2>&1` (hoặc `&> all.log` trong bash). Shell xử lý các chuyển hướng từ trái sang phải, và `2>&1` chép lại nơi fd 1 đang trỏ tới ngay lúc đó: nếu viết sai thứ tự thì nơi đó vẫn là terminal, còn stdout chỉ được chuyển vào file sau đó (xem [Chuyển hướng](#redirecting-a-stream-to-a-file)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Sau khi chạy `sort data.txt > data.txt`, trong `data.txt` còn lại gì?</summary>

Không còn gì: file rỗng. Shell cắt `data.txt` về 0 byte trước khi khởi động `sort`, nên `sort` đọc một file rỗng. Hãy ghi ra file mới rồi đổi tên, hoặc dùng `sort -o data.txt data.txt`.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn chạy `python train.py > train.log`, job vẫn đang chạy nhưng `tail -f train.log` không hiện gì suốt mấy phút. Nguyên nhân thường gặp là gì và sửa thế nào?</summary>

Do bộ đệm output. Khi stdout là file chứ không phải terminal, Python gom output vào một bộ đệm (128 KiB từ Python 3.14, có khi 1 MiB trên NFS) rồi mới ghi theo từng cục. Hãy chạy `python -u train.py`, đặt `PYTHONUNBUFFERED=1`, hoặc dùng `print(..., flush=True)`.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với file `train.log` trong bài, lệnh `awk '{print $3}' train.log | sort | uniq -c` in ra gì, và vì sao cần `sort`?</summary>

Hai dòng, `16 train` và `4 val`. `uniq` chỉ gộp các dòng giống nhau *nằm liền kề*; không có `sort` thì mỗi khối dòng train và val xen kẽ nhau sẽ bị đếm riêng.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao một pipeline gồm `grep`, `awk` và `wc` chạy được trên log 50 GB mà gần như không tốn bộ nhớ, và chặng quen thuộc nào phá vỡ điều đó?</summary>

Các chặng chạy cùng lúc và chuyền từng dòng qua một bộ đệm pipe nhỏ trong kernel (64 KiB), nên mỗi chặng chỉ giữ vài dòng và không có gì bị ghi xuống đĩa. Ngoại lệ là `sort`: nó phải thấy toàn bộ input rồi mới in ra được, nên phải giữ nhiều văn bản trong bộ nhớ hoặc ghi bớt ra file tạm (Hình 2).

</details>

## Tìm hiểu thêm {#learn-more}

- [The Missing Semester of Your CS Education (MIT), "Data Wrangling"](https://missing.csail.mit.edu/2020/data-wrangling/): một bài giảng của bản 2020, làm đúng kiểu phân tích log này bằng `grep`, `sed`, `awk`, `sort` và `uniq`.
- [William Shotts, The Linux Command Line](https://linuxcommand.org/tlcl.php): các chương "Redirection" (Phần 1), "Regular Expressions" và "Text Processing" (đều ở Phần 3).
- `man 7 regex` cho cú pháp biểu thức chính quy, và tài liệu GNU awk (`info gawk`, hoặc `man awk` cho bản awk trên máy bạn) cho các hàm có sẵn của awk.
- [Tài liệu hướng dẫn của jq](https://jqlang.org/manual/), có rất nhiều ví dụ về bộ lọc (filter).

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Đếm từ trên tiny-shakespeare, lặp lại từ 5 đến 160 lần (5.6 đến 178 MB), đo trên CPU của máy chủ với 4 lõi và file đã nằm sẵn trong page cache (một bản sao trong RAM), nên tốc độ ổ đĩa không ảnh hưởng.

(a) Các từ xuất hiện nhiều nhất mà pipeline in ra với văn bản gốc 1.1 MB.

(b) Với cả ba cách, thời gian tăng tỉ lệ với đầu vào: văn bản dài gấp đôi thì mất khoảng gấp đôi thời gian. Ở 178 MB, pipeline mất 14.2 s, script Python dùng <code>collections.Counter</code> mất 12.4 s và chương trình awk một dòng mất 6.0 s, vì awk giữ cho mỗi từ một bộ đếm trong bảng băm (hash table), giống dictionary của Python, và không bao giờ phải sắp xếp 33 triệu từ. Chỉ đọc file (<code>grep -c</code>) mất 0.3 s, nên gần như toàn bộ thời gian là để tách, sắp xếp và đếm.

(c) Bộ nhớ đỉnh của tiến trình lớn nhất. Các công cụ xử lý theo luồng giữ mức bộ nhớ không đổi. <code>sort</code> là chặng duy nhất phải nhìn thấy toàn bộ đầu vào trước khi in ra bất cứ thứ gì: khi đọc từ pipe, nó giữ khoảng 8 MiB và ghi 329 MB file tạm, còn khi nhận cùng các từ đó dưới dạng file, nó đặt bộ đệm theo kích thước file và lên tới khoảng 3,200 MiB. Cả hai đều ổn trên một server lớn; trên máy nhỏ hoặc khi <code>/tmp</code> đã đầy, <code>sort -S</code> (kích thước bộ đệm) và <code>-T</code> (thư mục tạm) giúp đặt giới hạn.

</div>
