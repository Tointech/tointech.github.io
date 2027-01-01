---
title: Pipes and Text Processing
subtitle: "Pipe và xử lý văn bản"
updated: 2027-01-01
order: 2
tags: [linux, shell]
aliases: [Pipes, grep, sed, awk]
---

> **Vì sao quan trọng?** Một lần chạy huấn luyện sinh ra rất nhiều văn bản: log, chỉ số, file cấu hình, thông báo lỗi. Phần lớn câu hỏi bạn đặt ra về một lần chạy ("loss có bị NaN không?", "epoch nào có validation accuracy tốt nhất?", "trong 40 lần chạy của tôi, lần nào bị crash?") đều có thể trả lời bằng một dòng lệnh trong terminal, trong vài giây, mà không cần mở notebook hay chép file về laptop. Làm được vậy là vì mỗi chương trình đọc vào một luồng văn bản và ghi ra một luồng khác, và shell có thể nối đầu ra của chương trình này vào đầu vào của chương trình kế tiếp.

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

Đây là kiểu log mà một lần chạy mixed precision có thể ghi ra: cứ 100 step có một dòng train, mỗi epoch có một dòng validation, và có một step mà loss trở thành `nan`.

## stdin, stdout và stderr {#stdin-stdout-and-stderr}

Mỗi tiến trình khi khởi động đều có sẵn ba **file descriptor** đang mở. File descriptor chỉ là một số nguyên nhỏ mà chương trình dùng để nói "cái thứ đang mở này" khi đọc hoặc ghi; kernel giữ một bảng ánh xạ mỗi số tới một file thật, một terminal, một pipe hay một kết nối mạng. Theo quy ước:

| fd | Tên | Mặc định trong shell tương tác |
|---|---|---|
| 0 | đầu vào chuẩn (stdin) | bàn phím của bạn, thông qua TTY |
| 1 | đầu ra chuẩn (stdout) | terminal |
| 2 | lỗi chuẩn (stderr) | cũng là terminal |

Chương trình không biết, và cũng không cần biết, đằng sau các con số này là gì. `print()` trong Python ghi vào fd 1; traceback đi vào fd 2. Vì cả hai mặc định đều là terminal nên trên màn hình chúng trông như nhau, nhưng thực ra đó là hai luồng riêng, và shell có thể gửi mỗi luồng đi một nơi khác. Nhờ vậy mới có chuyện "lỗi hiện ra màn hình, dữ liệu ghi vào file".

Bạn có thể xem bảng này của bất kỳ tiến trình nào trong `/proc`:

```bash
ls -l /proc/self/fd    # các fd của chính tiến trình ls này: 0, 1, 2 trỏ tới /dev/pts/N (TTY của bạn)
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

Có hai chi tiết mà ai cũng từng vấp phải.

**`>` xóa trắng file trước khi lệnh chạy.** `sort data.txt > data.txt` không sắp xếp file tại chỗ: shell cắt `data.txt` về 0 byte, rồi mới khởi động `sort`, và `sort` đọc một file rỗng. Hãy ghi ra một file mới rồi đổi tên, hoặc dùng tùy chọn sửa tại chỗ của chính công cụ đó. Thêm `set -o noclobber` vào `~/.bashrc` sẽ khiến `>` từ chối ghi đè lên file đã có.

**`2>&1` nghĩa là "cho fd 2 trỏ tới đúng nơi fd 1 đang trỏ tới ngay lúc này", và shell xử lý các chuyển hướng từ trái sang phải.** Vì vậy thứ tự rất quan trọng:

```bash
cmd > log 2>&1   # 1 -> log, rồi 2 -> (nơi 1 đang trỏ) = log.       Cả hai đều vào file.
cmd 2>&1 > log   # 2 -> (nơi 1 đang trỏ) = terminal, rồi 1 -> log.  Lỗi vẫn hiện trên màn hình.
```

`/dev/null` là một thiết bị nhận mọi thứ ghi vào rồi vứt đi, và khi đọc thì trả về hết file (end-of-file) ngay. Đây là chỗ chuẩn để gửi những output bạn không cần.

## Nối các chương trình bằng pipe {#connecting-programs-with-pipes}

Pipe (ống), viết bằng một dấu gạch đứng giữa hai lệnh, nối stdout của tiến trình này vào stdin của tiến trình kế tiếp:

```bash
grep ' val ' train.log | wc -l     # đếm số dòng validation: in ra 4
```

Shell khởi động cả hai chương trình cùng lúc và tạo một **pipe**, tức một bộ đệm nhỏ trong kernel (mặc định 64 KiB trên Linux). `grep` ghi vào đó; `wc` đọc ra từ đó. Nếu `wc` chậm, bộ đệm đầy và `grep` phải tạm dừng cho tới khi có chỗ trống; nếu `grep` chậm, `wc` phải chờ. Không có gì được ghi xuống đĩa, và một pipeline chạy trên file 50 GB gần như không tốn bộ nhớ, vì mỗi chương trình chỉ giữ vài dòng tại một thời điểm (Hình 1).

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

Mỗi công cụ dưới đây chỉ làm một việc nhỏ trên các dòng văn bản: chọn dòng (`grep`), cắt cột (`cut`, `awk`), viết lại (`sed`), sắp xếp, đếm. Không công cụ nào biết gì về log huấn luyện. Nhưng khi ghép lại bằng pipe, chúng trả lời được những câu hỏi mà tác giả của chúng chưa từng nghĩ tới. Thói quen nên tập là làm từng bước: viết chặng đầu tiên, xem output, pipe vào `head` cho ngắn gọn, thêm chặng tiếp theo, rồi lặp lại. Bấm phím mũi tên lên và viết nối vào dòng cũ; đừng cố viết cả pipeline một lần.

### Vừa xem vừa lưu bằng tee {#watching-and-saving-with-tee}

```bash
python train.py 2>&1 | tee train.log        # hiện output trên màn hình VÀ ghi vào train.log
python train.py 2>&1 | tee -a train.log     # ghi nối vào cuối thay vì ghi đè
```

`tee` sao chép stdin của nó ra stdout và vào một file, giống một khớp nối chữ T trên đường ống. Đây là cách chuẩn để giữ log của một lần chạy tương tác trong [[tmux and Long-Running Jobs]].

### Vì sao log trống trơn {#why-the-log-is-empty}

Bạn chạy `python train.py > train.log`, rồi chạy `tail -f train.log`, lệnh in các dòng mới của một file ngay khi chúng tới, nhưng nó không hiện gì suốt mấy phút, thậm chí mấy giờ. Chương trình vẫn chạy bình thường. Output của nó đang nằm chờ trong một **bộ đệm** (buffer), tức một vùng nhớ gom văn bản lại trước khi ghi ra.

Khi stdout là terminal, Python đẩy hết bộ đệm ra (flush) sau mỗi dòng. Khi stdout là file hoặc pipe, Python chờ đến khi bộ đệm đầy rồi mới ghi tất cả cùng một lúc. Cách này nhanh hơn nhưng làm bạn thấy kết quả muộn.

Muộn bao lâu thì tùy kích thước bộ đệm. Trên ổ đĩa cục bộ, nó chứa khoảng 8 KiB cho tới Python 3.13 và 128 KiB từ bản 3.14; trên hệ thống file qua mạng (NFS), nó có thể lên tới 1 MiB ở mọi phiên bản. Một dòng của log ở trên dài khoảng 66 ký tự, nên 128 KiB chứa được khoảng 2,000 dòng. Lần chạy này trung bình 34 giây mới in một dòng, nên với Python 3.14 trên ổ cục bộ, file sẽ trống trơn suốt 18 giờ huấn luyện đầu tiên. Sửa bằng một trong các cách sau:

```bash
python -u train.py > train.log              # -u: stdout và stderr không dùng bộ đệm
PYTHONUNBUFFERED=1 python train.py > train.log
```

hoặc dùng `print(..., flush=True)` trong code. Thanh tiến độ của `tqdm` ghi vào stderr, và Python đẩy stderr ra sau mỗi dòng ngay cả khi nó được chuyển hướng. Vấn đề này cũng xuất hiện ở giữa một pipeline, vì `grep` cũng dùng bộ đệm khi output của nó là một pipe:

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

Mẫu ở đây là một **biểu thức chính quy** (regular expression, regex): một ngôn ngữ nhỏ để mô tả văn bản. Những thành phần bạn cần nhiều nhất:

| Mẫu | Khớp với |
|---|---|
| `.` | một ký tự bất kỳ |
| `*` | phần tử đứng trước, lặp lại từ 0 lần trở lên (`a*`) |
| `^` / `$` ở hai đầu | đầu / cuối dòng (`^\[2026` là các dòng bắt đầu bằng ngày tháng) |
| `[0-9]`, `[a-z_]`, `[^ ]` | một ký tự trong một tập; `^` nằm trong ngoặc vuông nghĩa là phủ định tập đó |
| `+`, `?`, `{2,4}` | một lần trở lên, có hoặc không, từ 2 đến 4 lần (regex mở rộng, dùng `grep -E`) |
| `\.` | đúng một dấu chấm |

```bash
grep -E 'loss=(nan|inf)' train.log     # dấu gạch đứng trong ( ) nghĩa là "hoặc": loss bằng NaN hoặc vô cùng
grep -E 'step=[0-9]+000 ' train.log    # các step 1000, 2000, ...
grep -F '[2026-12-06 10:0' train.log   # -F: chuỗi cố định, không phải regex; [ và . được hiểu đúng như ký tự
```

Luôn đặt mẫu trong dấu nháy đơn, để shell không tự khai triển các ký tự `*`, `$` hay `[` trong đó trước.

**ripgrep** (`rg`, không bắt buộc, trên Ubuntu là gói `ripgrep`) là bản thay thế hiện đại cho `grep -r`. Nó mặc định tìm đệ quy, bỏ qua các file liệt kê trong `.gitignore` và các file nhị phân, dùng tất cả các lõi CPU, và nhanh hơn nhiều trên một codebase lớn: `rg 'def forward'` trong một dự án cho kết quả tức thì. Hãy giữ `grep` thường cho pipe và script, vì nó luôn được cài sẵn.

## Sắp xếp, đếm và cắt cột {#sorting-counting-and-cutting-columns}

```bash
awk '{print $3}' train.log | sort | uniq -c     # mỗi loại có bao nhiêu dòng
```

```text
     16 train
      4 val
```

`uniq` loại bỏ các dòng trùng nhau *nằm liền kề*, vì thế nó gần như luôn đi sau `sort`; `uniq -c` thêm số lần xuất hiện vào đầu mỗi dòng. Kết thúc một pipeline bằng `sort`, `uniq -c` và `sort -rn` (đếm, rồi sắp theo số đếm, lớn nhất lên đầu) chính là phiên bản dòng lệnh của biểu đồ tần suất (histogram), và dùng được cho mọi thứ: thông báo lỗi, mỗi job chạy trên GPU nào, các nhãn trong một file CSV.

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

`cut` tách theo đúng một ký tự phân cách, nên một chuỗi nhiều dấu cách liên tiếp sẽ làm nó rối; `awk` (bên dưới) tách theo bất kỳ chuỗi khoảng trắng nào, và thường là lựa chọn tốt hơn cho log.

Cách làm histogram này vẫn hiệu quả với dữ liệu lớn hơn nhiều so với một file log đồ chơi. Pipeline sau đếm số lần xuất hiện của mỗi từ trong một văn bản:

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
<figcaption>Hình 2. Đếm từ trong văn bản của Shakespeare. (a) Kết quả pipeline in ra: một histogram ngay trên dòng lệnh. (b) Thời gian khi văn bản lớn dần tới 178 MB: pipeline và script Python gần bằng nhau (14.2 s và 12.4 s), còn một chương trình awk nhanh gấp đôi (6.0 s) vì nó không phải sắp xếp. (c) Bộ nhớ đỉnh: các công cụ xử lý theo luồng giữ mức không đổi; <code>sort</code> phải thấy toàn bộ đầu vào trước, và dùng khoảng 3,200 MiB khi được đưa một file. <a href="#figure-2-numbers">Toàn bộ số đo</a>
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

Dòng thứ ba biến `[2026-12-06 10:00:37] train epoch=1 step=100 loss=2.4176 lr=3.0e-04` thành `[2026-12-06 10:00:37] train 1 100 2.4176 3.0e-04`, một bảng phân tách bằng khoảng trắng, sẵn sàng cho các công cụ khác.

`sed -i` sửa file **tại chỗ**, và đây là thao tác phá hủy: một mẫu sai sẽ thay đổi file và không có cách hoàn tác. Hãy chạy lệnh không có `-i` trước và đọc output, hoặc để `sed` giữ một bản sao lưu bằng `sed -i.bak 's/lr: 3e-4/lr: 1e-4/' config.yaml` (bản gốc được lưu thành `config.yaml.bak`). Trên macOS, `sed` của BSD bắt buộc phải có một đối số sau `-i`: `sed -i '' 's/a/b/' file`.

## Cột và phép tính với awk {#columns-and-arithmetic-with-awk}

`awk` đọc đầu vào từng dòng một, tách mỗi dòng thành các trường theo khoảng trắng (`$1`, `$2`, ..., trong đó `$NF` là trường cuối và `$0` là cả dòng) rồi chạy một chương trình nhỏ trên mỗi dòng. Một chương trình là danh sách các cặp `condition { action }`; khối `END { }` chạy sau dòng cuối cùng. Hãy viết chương trình awk trong dấu nháy đơn, vì `$3` với awk là "trường 3", còn với shell lại là "đối số thứ ba".

```bash
awk '{print $3}' train.log                         # trường 3: train hoặc val
awk '$3 == "val" {print $4, $6}' train.log         # epoch và acc của mọi dòng val
awk -F, '$2 > 0.9 {print $1}' preds.csv            # -F đặt ký tự phân cách: CSV, cột 2 lớn hơn 0.9
awk 'NR % 100 == 0' big.log                        # NR là số thứ tự dòng: cứ 100 dòng lấy một
```

Trong log của chúng ta, trường 6 chứa `loss=2.4176` ở dòng train và `acc=0.6412` ở dòng val. `split(s, a, "=")` tách một chuỗi thành một mảng, nên `a[2]` là con số đứng sau dấu `=`.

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

Một step NaN đơn lẻ không lặp lại là chuyện thường gặp khi huấn luyện fp16 với gradient scaler, vốn bỏ qua những step có gradient bị tràn số; còn một lần chạy mà NaN xuất hiện rồi mọi dòng sau đó đều là NaN thì đã phân kỳ ([[Debugging Training]] và [[Mixed-Precision Training]] giải thích cả hai trường hợp).

**Tìm validation accuracy tốt nhất và epoch tương ứng.** Có hai cách, cả hai đều in ra dòng của epoch 3:

```bash
grep ' val ' train.log | sort -t= -k4 -n -r | head -1
awk '$3 == "val" { split($6, a, "="); if (a[2] > best) { best = a[2]; line = $0 } } END { print line }' train.log
```

```text
[2026-12-06 10:08:24] val epoch=3 loss=0.7031 acc=0.7521
```

Cách dùng `sort` tách mỗi dòng tại các dấu `=` (`-t=`), nên trường thứ tư là accuracy, rồi sắp theo giá trị số, lớn nhất lên đầu.

Cách dùng `awk` giữ lại accuracy tốt nhất tính tới lúc đó. Biến `best` ban đầu rỗng, và ở đây được tính là 0. Mỗi khi gặp một dòng có accuracy lớn hơn, `best` nhận con số đó và `line` nhận cả dòng (`$0`). Sau dòng cuối cùng, `END` in ra dòng đã lưu.

Lưu ý rằng epoch cuối (0.7488) không phải epoch tốt nhất: nếu bạn đánh giá checkpoint cuối cùng, bạn không báo cáo mô hình được chọn theo tập validation.

**Loss huấn luyện trung bình, bỏ qua NaN:**

```bash
awk '$3 == "train" && $6 != "loss=nan" { split($6, kv, "="); s += kv[2]; n++ }
     END { printf "mean train loss %.4f over %d steps\n", s / n, n }' train.log
```

```text
mean train loss 1.2132 over 15 steps
```

Với mỗi dòng train không phải NaN, `s += kv[2]` cộng loss vào một tổng dồn và `n++` cộng 1 vào bộ đếm. Cuối cùng, `s / n` là giá trị trung bình.

Việc loại NaN một cách tường minh là cần thiết: tùy phiên bản awk, chuỗi `nan` được đọc thành 0 hoặc thành NaN, và trường hợp nào thì giá trị trung bình cũng sai.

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

Có những chương trình không đọc stdin; chúng muốn nhận tên file qua đối số. `xargs` đọc các dòng (hoặc các từ) từ stdin và gắn chúng vào cuối một lệnh:

```bash
find runs -name train.log | xargs grep -l 'loss=nan'      # log nào có chứa NaN
find runs -name '*.log' -print0 | xargs -0 grep -l nan    # -print0/-0: an toàn khi tên file có dấu cách
find videos -name '*.mp4' -print0 | xargs -0 -n 1 -P 8 python extract_frames.py   # mỗi lần 8 video
```

`-n 1` truyền một file cho mỗi lệnh, còn `-P 8` chạy song song tối đa 8 lệnh, một cách rẻ tiền để tận dụng mọi lõi CPU cho việc tiền xử lý (trên server dùng chung, hãy chọn con số thấp hơn hẳn số lõi; xem [[Processes and Resources]]). **GNU parallel** (không bắt buộc, gói `parallel`) làm việc tương tự nhưng kiểm soát được nhiều hơn, ví dụ `parallel -j 8 python extract_frames.py ::: videos/*.mp4`, và giữ cho output của các job khác nhau không bị trộn lẫn.

## Đọc log JSON bằng jq {#reading-json-logs-with-jq}

Nhiều logger ghi ra **JSON lines** (JSONL): mỗi dòng một đối tượng JSON, ví dụ `{"split": "val", "epoch": 3, "loss": 0.7031, "acc": 0.7521}`. `jq` (không bắt buộc, gói `jq`) đóng vai `grep`, `cut` và `awk` cho JSON.

```bash
jq -c 'select(.split == "val")' metrics.jsonl                   # các bản ghi val, mỗi bản ghi một dòng (-c gọn)
jq -r 'select(.split == "val") | "\(.epoch) \(.acc)"' metrics.jsonl   # epoch và acc dạng văn bản thường (-r raw)
jq -s 'map(select(.split == "val")) | max_by(.acc)' metrics.jsonl     # -s: đọc mọi dòng vào một mảng
jq '.' config.json                                              # in đẹp bất kỳ file JSON nào
```

Trong các bộ lọc này, `.split` nghĩa là trường `split` của bản ghi hiện tại, và `select(...)` chỉ giữ một bản ghi nếu điều kiện trong ngoặc là đúng. Dấu gạch đứng chuyển kết quả cho bộ lọc tiếp theo, giống như pipe của shell.

- Ở lệnh thứ hai, mỗi `\(...)` đặt một giá trị vào văn bản được in ra.
- Ở lệnh thứ ba, `-s` trước hết gom mọi bản ghi vào một mảng. Sau đó `map` áp dụng `select` cho từng bản ghi, và `max_by(.acc)` trả về bản ghi có accuracy cao nhất.

Trên cùng dữ liệu với log dạng văn bản, lệnh thứ ba in ra bản ghi của epoch 3. Phân tích JSON chắc chắn hơn tách văn bản: các trường có thể đổi thứ tự hoặc được thêm vào mà không làm hỏng các lệnh một dòng của bạn. Có một cái bẫy: `json.dumps` của Python ghi NaN thành `NaN` trần, vốn không phải JSON hợp lệ và bị các parser nghiêm ngặt từ chối; thay vào đó, hãy ghi `null` (hoặc một chuỗi).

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

Các chặng chạy cùng lúc và chuyền từng dòng qua một bộ đệm pipe nhỏ trong kernel (64 KiB), nên mỗi chặng chỉ giữ vài dòng và không có gì bị ghi xuống đĩa. Ngoại lệ là `sort`: nó phải thấy toàn bộ input rồi mới in ra được, nên phải giữ một bộ đệm lớn hoặc ghi tạm ra file (Hình 2).

</details>

## Tìm hiểu thêm {#learn-more}

- [The Missing Semester of Your CS Education (MIT), "Data Wrangling"](https://missing.csail.mit.edu/2020/data-wrangling/): một bài giảng của bản 2020, làm đúng kiểu phân tích log này bằng `grep`, `sed`, `awk`, `sort` và `uniq`.
- [William Shotts, The Linux Command Line](https://linuxcommand.org/tlcl.php): các chương "Redirection" (Phần 1), "Regular Expressions" và "Text Processing" (đều ở Phần 3).
- `man 7 regex` cho cú pháp biểu thức chính quy, và tài liệu GNU awk (`info gawk`, hoặc `man awk` cho bản awk trên máy bạn) cho các hàm có sẵn của awk.
- [Tài liệu hướng dẫn của jq](https://jqlang.org/manual/), có rất nhiều ví dụ về bộ lọc (filter).

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Đếm từ trên tiny-shakespeare, lặp lại từ 5 đến 160 lần (5.6 đến 178 MB), đo trên CPU của máy chủ với 4 lõi và file đã nằm sẵn trong page cache.

(a) Kết quả pipeline in ra với văn bản gốc 1.1 MB: chính là histogram trên dòng lệnh.

(b) Cả ba cách đều tăng tuyến tính theo đầu vào; ở 178 MB, pipeline mất 14.2 s, script Python dùng <code>collections.Counter</code> mất 12.4 s và chương trình awk một dòng mất 6.0 s, vì awk đếm bằng bảng băm (hash table) và không bao giờ phải sắp xếp 33 triệu từ. Chỉ đọc file (<code>grep -c</code>) mất 0.3 s, nên chính khối lượng tính toán, chứ không phải ổ đĩa, quyết định tốc độ.

(c) Bộ nhớ đỉnh của tiến trình lớn nhất. Các công cụ xử lý theo luồng giữ mức bộ nhớ không đổi. <code>sort</code> là chặng duy nhất phải nhìn thấy toàn bộ đầu vào trước khi in ra bất cứ thứ gì: khi đọc từ pipe, nó giữ khoảng 8 MiB và ghi 329 MB file tạm, còn khi nhận cùng các từ đó dưới dạng file, nó đặt bộ đệm theo kích thước file và lên tới khoảng 3,200 MiB. Cả hai đều ổn trên một server lớn; trên máy nhỏ hoặc khi <code>/tmp</code> đã đầy, <code>sort -S</code> (kích thước bộ đệm) và <code>-T</code> (thư mục tạm) giúp đặt giới hạn.

</div>
