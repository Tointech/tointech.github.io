---
title: The Shell and the Filesystem
subtitle: "Shell và hệ thống thư mục"
updated: 2027-01-02
order: 1
tags: [linux, shell]
aliases: [Shell, Bash, Terminal, Filesystem]
---

> **Vì sao quan trọng?** Mọi GPU server mà bạn dùng để huấn luyện đều được truy cập qua một dấu nhắc dạng văn bản, tức một dòng trên màn hình để bạn gõ lệnh vào. Nếu bạn học các lệnh theo kiểu mỗi lần một câu trả lời trên Stack Overflow, shell có thể trông rất ngẫu nhiên: lệnh thì chạy được, lệnh thì thất bại vì những lý do bạn không nhìn thấy. Chỉ một vài ý tưởng (shell là một chương trình dùng để khởi động các chương trình khác, đường dẫn là một địa chỉ trong một cây lớn duy nhất, shell viết lại dòng lệnh của bạn trước khi chạy, một danh sách thư mục tên là PATH quyết định chương trình nào được chạy) đã giải thích gần như mọi tình huống bất ngờ, từ "command not found" cho tới một file bạn không xóa được vì tên của nó có dấu cách.

**Cần biết trước:** không cần gì, đây là bài mở đầu của [[Practice]]<br>**Đọc tiếp:** [[Pipes and Text Processing]] · [[Processes and Resources]] · [[Users, Permissions and Scripts]] · [[SSH and Remote Servers]] · [[Vim]]
{: .nb-path}

Hãy mở một terminal ngay bây giờ và gõ theo. Mọi thứ ở đây đều chạy được trong bash, shell thông dụng trên các server chạy Ubuntu (một bản Linux rất phổ biến). macOS mặc định dùng một shell tương tự tên là zsh, và những chỗ ít ỏi mà nó khác biệt đều được chỉ ra.

## Terminal, shell và TTY {#terminal-shell-and-tty}

Khi bạn gõ `ls` và thấy một danh sách file, có ba thành phần khác nhau cùng tham gia, và tên gọi của chúng thường bị nhầm lẫn với nhau.

- **Trình giả lập terminal** (terminal emulator) là cửa sổ: GNOME Terminal, iTerm2, Windows Terminal, bảng terminal trong VS Code. Nó vẽ ký tự và biến các phím bạn bấm thành byte. Nó không biết gì về file hay lệnh.
- **TTY** (từ chữ "teletypewriter", máy điện báo đánh chữ) là một thiết bị bên trong kernel, nối terminal với các chương trình. (**Kernel** là phần lõi của hệ điều hành: nó điều khiển phần cứng và quyết định chương trình nào được chạy lúc nào.) Ngày nay TTY gần như luôn là một *terminal giả* (pseudo-terminal), tức một cặp thiết bị ảo tạo bằng phần mềm, một đầu cho terminal và một đầu cho các chương trình. Đầu phía chương trình hiện ra như một file, ví dụ `/dev/pts/3`, trong đó 3 chỉ là con số để phân biệt các terminal đang mở. TTY cũng tự làm một ít việc: nó hiện lại những gì bạn gõ, cho phép bạn xóa bằng Backspace trước khi bấm Enter, và biến Ctrl-C thành một tín hiệu để dừng chương trình đang chạy (tín hiệu là chủ đề của [[Processes and Resources]]).
- **Shell** là một chương trình bình thường, thường là `bash` (`zsh` trên macOS). Nó đọc một dòng từ TTY, hiểu xem bạn muốn gì, khởi động các chương trình bạn yêu cầu, chờ chúng chạy xong, rồi in ra một dấu nhắc mới.

Để làm việc trên server, bạn đăng nhập bằng SSH (Secure Shell), thứ mang các phím bạn gõ và câu trả lời của server đi qua một kết nối mạng được mã hóa. Khi đó chuỗi có thêm hai mắt xích. Terminal trên máy bạn nói chuyện với `ssh`, chương trình chạy trên máy bạn. Nó kết nối tới `sshd`, một chương trình trên server luôn chờ người đăng nhập. `sshd` tạo một terminal giả trên server rồi khởi động shell của bạn gắn vào terminal đó (Hình 1).

<figure class="nb-fig">
<svg viewBox="0 0 620 200" width="620" role="img" aria-label="Bàn phím tới trình giả lập terminal tới ssh, qua mạng tới sshd, một terminal giả và bash, bash khởi động các chương trình như python và ls">
<rect class="fm" x="10" y="20" width="250" height="170" rx="8"/>
<text class="ts" x="20" y="38">laptop của bạn</text>
<rect class="fm" x="300" y="20" width="310" height="170" rx="8"/>
<text class="ts" x="310" y="38">gpu-server</text>
<rect class="fb" x="25" y="55" width="105" height="44" rx="5"/>
<rect class="c1" x="25" y="55" width="105" height="44" rx="5"/>
<text class="t tc" x="77.5" y="75">terminal</text>
<text class="ts tc" x="77.5" y="90">cửa sổ, phím</text>
<rect class="fb" x="150" y="55" width="95" height="44" rx="5"/>
<rect class="c1" x="150" y="55" width="95" height="44" rx="5"/>
<text class="t tc" x="197.5" y="75">ssh</text>
<text class="ts tc" x="197.5" y="90">client</text>
<line class="ax" x1="130" y1="77" x2="150" y2="77"/>
<line class="c2 thick dash" x1="245" y1="77" x2="315" y2="77"/>
<text class="ts tc" x="280" y="70">mạng</text>
<rect class="fb" x="315" y="55" width="80" height="44" rx="5"/>
<rect class="c1" x="315" y="55" width="80" height="44" rx="5"/>
<text class="t tc" x="355" y="75">sshd</text>
<text class="ts tc" x="355" y="90">server</text>
<rect class="fb" x="415" y="55" width="85" height="44" rx="5"/>
<rect class="c3" x="415" y="55" width="85" height="44" rx="5"/>
<text class="t tc" x="457.5" y="75">TTY</text>
<text class="ts tc" x="457.5" y="90">/dev/pts/3</text>
<rect class="fb" x="520" y="55" width="80" height="44" rx="5"/>
<rect class="c2" x="520" y="55" width="80" height="44" rx="5"/>
<text class="t tc" x="560" y="75">bash</text>
<text class="ts tc" x="560" y="90">shell</text>
<line class="ax" x1="395" y1="77" x2="415" y2="77"/>
<line class="ax" x1="500" y1="77" x2="520" y2="77"/>
<line class="ax" x1="545" y1="99" x2="470" y2="135"/>
<line class="ax" x1="575" y1="99" x2="575" y2="135"/>
<rect class="fb" x="420" y="135" width="100" height="36" rx="5"/>
<rect class="cm" x="420" y="135" width="100" height="36" rx="5"/>
<text class="t tc" x="470" y="158">python train.py</text>
<rect class="fb" x="540" y="135" width="60" height="36" rx="5"/>
<rect class="cm" x="540" y="135" width="60" height="36" rx="5"/>
<text class="t tc" x="570" y="158">ls</text>
<text class="ts" x="25" y="130">Trên máy bạn, chuỗi chỉ là</text>
<text class="ts" x="25" y="146">terminal → TTY → shell.</text>
<text class="ts" x="25" y="170">Qua SSH, TTY nằm trên server.</text>
</svg>
<figcaption>Hình 1. Những gì nằm giữa bàn phím của bạn và một chương trình đang chạy. Một chương trình đang chạy gọi là một tiến trình (process). Shell khởi động mỗi lệnh thành một tiến trình con, tức một tiến trình do tiến trình khác khởi động, nối với cùng TTY đó. Nếu mạng bị ngắt, sshd đóng TTY, và shell cùng các tiến trình con của nó được báo rằng terminal không còn nữa (tín hiệu hang-up, "gác máy"). Mặc định tín hiệu này làm chúng dừng lại, và [[tmux and Long-Running Jobs]] chỉ cách giữ cho một job vẫn chạy tiếp.</figcaption>
</figure>

Bạn có thể nhìn thấy các thành phần này ngay từ dấu nhắc:

```bash
tty              # shell này đang gắn với TTY nào, ví dụ /dev/pts/3
echo "$SHELL"    # shell đăng nhập của bạn, ví dụ /bin/bash
echo "$0"        # shell bạn thực sự đang chạy lúc này (bash, -bash hoặc zsh)
```

Một dấu gạch ngang ở đầu, như trong `-bash`, nghĩa là *login shell* (shell đăng nhập), tức shell khởi động khi bạn đăng nhập. Một shell bạn mở sau đó, chẳng hạn bằng cách gõ `bash`, không phải login shell. Sự phân biệt này quyết định file khởi động nào được đọc (xem phần về các file khởi động bên dưới).

## Dấu nhắc và cấu tạo của một lệnh {#the-prompt-and-the-anatomy-of-a-command}

Một dấu nhắc Ubuntu điển hình trông như `alice@gpu01:~/projects/mil$`. Nó cho biết người dùng (`alice`), host tức tên máy (`gpu01`), và thư mục hiện tại (`~/projects/mil`, trong đó `~` là thư mục home của bạn còn `mil` là tên một dự án). Dấu `$` ở cuối đổi thành `#` khi bạn là root, tài khoản quản trị viên có quyền thay đổi mọi thứ trên máy. Hãy đọc dấu nhắc trước khi bấm Enter. Nó cho bạn biết lệnh sẽ chạy trên laptop hay trên server, vì hai cửa sổ rất dễ bị nhầm với nhau.

Một dòng lệnh có ngữ pháp cố định:

```bash
ls -l -h --sort=time /data/runs
# ls            chương trình
# -l -h         hai tùy chọn ngắn
# --sort=time   một tùy chọn dài kèm giá trị
# /data/runs    đối số
```

Dòng này liệt kê (`ls`) những gì có trong thư mục `/data/runs`, kèm chi tiết (`-l`), với kích thước viết là 7.2K thay vì 7311 (`-h`, human-readable, dễ đọc cho người), và xếp thứ mới nhất lên đầu (`--sort=time`).

- Từ đầu tiên là **chương trình** (hoặc một lệnh có sẵn của shell, xem bên dưới).
- **Tùy chọn** (option, còn gọi là flag) thay đổi cách chương trình hoạt động. Tùy chọn ngắn gồm một dấu gạch và một chữ cái, và có thể gộp lại: `ls -l -h -a` giống hệt `ls -lha`. Tùy chọn dài gồm hai dấu gạch và một từ: `--human-readable`. Một số tùy chọn nhận giá trị: `--sort=time`, hoặc `-n 20` trong `head -n 20 train.log`, lệnh in ra 20 dòng đầu của file.
- **Đối số** (argument) là thứ chương trình xử lý, thường là file.
- Một `--` đứng riêng nghĩa là "hết phần tùy chọn". `rm -- -weird-name` xóa một file có tên bắt đầu bằng dấu gạch, thay vì hiểu tên đó là một tùy chọn.

Những quy tắc này chỉ là quy ước, vì mỗi chương trình tự đọc tùy chọn của mình. Trong `tar xzf archive.tgz`, lệnh giải nén một file nén, `xzf` là ba tùy chọn ngắn không có dấu gạch. Trong `find . -name x`, lệnh tìm các file tên `x`, tùy chọn `-name` là một từ dài chỉ có một dấu gạch. Nếu không chắc một chương trình nhận tùy chọn thế nào, hãy tra cứu theo cách ở phần tiếp theo.

## Xem trợ giúp mà không rời terminal {#getting-help-without-leaving-the-terminal}

```bash
man ls            # trang hướng dẫn (manual page); cuộn bằng space và b, tìm bằng /word, thoát bằng q
ls --help         # bản tóm tắt ngắn hơn, do hầu hết các chương trình GNU in ra
man -k partition  # tìm một từ khóa trong tiêu đề của mọi trang manual (giống apropos)
type cd           # nó là chương trình, alias, hàm hay lệnh có sẵn của shell?
help cd           # tài liệu cho các lệnh có sẵn của bash như cd, export, history
tldr tar          # tiện ích thêm, không bắt buộc: ví dụ từ cộng đồng cho các tác vụ thường gặp
```

GNU, trong chú thích của `--help`, là dự án đã viết phần lớn các lệnh Linux cơ bản, trong đó có `ls`, `cp` và `rm`.

`type` cho bạn biết phải tìm trợ giúp ở đâu, vì một lệnh có thể là một trong bốn thứ: một chương trình riêng, một **alias** (tên ngắn bạn tự đặt cho một lệnh dài hơn), một **hàm** (vài lệnh được cất dưới một cái tên), hoặc một **builtin**, tức lệnh nằm sẵn trong chính shell. `cd` là một builtin, và bắt buộc phải như vậy. Một chương trình riêng sẽ chạy như một tiến trình con có thư mục hiện tại của riêng nó, nên đổi thư mục đó thì shell vẫn đứng nguyên chỗ cũ. Vì thế trên nhiều hệ thống `man cd` không cho ra gì hữu ích, còn `help cd` thì có.

Các trang manual được chia thành các mục đánh số, vì một cái tên có thể có hai trang. Mục 1 dành cho các lệnh, mục 5 cho các định dạng file. Ví dụ, `crontab` vừa là một lệnh, vừa là file mà lệnh đó dùng để lưu các việc cần chạy vào những giờ cố định. `man crontab` cho xem lệnh, còn `man 5 crontab` cho xem định dạng của file. `tldr` ("too long; didn't read", dài quá không đọc) không được cài mặc định. Nó đưa ra vài ví dụ dùng được ngay thay cho cả cuốn hướng dẫn.

## Cấu trúc thư mục của Linux {#the-linux-directory-layout}

Linux không có ký tự ổ đĩa như C: hay D:. Mọi file trên mọi ổ đĩa, và cả nhiều thứ hoàn toàn không phải file trên đĩa, đều nằm trong một cây duy nhất bắt đầu từ `/` (thư mục *gốc*, root). Tầng trên cùng có cấu trúc gần như giống nhau trên mọi hệ thống Linux, và các thông báo lỗi cùng hướng dẫn cài đặt nhắc tới nó mà không giải thích. Các thư mục hữu ích nhất được liệt kê dưới đây.

| Thư mục | Chứa gì |
|---|---|
| `/home/alice` | thư mục home của bạn, còn viết là `~`; code, file cấu hình và dotfile (file thiết lập có tên bắt đầu bằng dấu chấm) của bạn |
| `/etc` | cấu hình hệ thống dưới dạng file văn bản (ví dụ `/etc/hosts`, `/etc/ssh/sshd_config`) |
| `/usr/bin`, `/usr/lib` | các chương trình và thư viện đã cài; `/usr/local` dành cho phần mềm do quản trị viên tự build |
| `/opt` | các gói lớn không đi kèm hệ thống; thường là nơi đặt conda (trình cài đặt Python và các package của nó) hoặc công cụ của hãng phần cứng |
| `/var/log` | log của hệ thống, tức các file mà chương trình hệ thống ghi lại những gì đã xảy ra |
| `/tmp` | vùng nháp cho mọi người, thường bị xóa khi khởi động lại |
| `/dev` | các thiết bị dưới dạng file: ổ đĩa (`/dev/nvme0n1`), GPU (`/dev/nvidia0`), và `/dev/null`, nơi vứt bỏ mọi thứ được ghi vào |
| `/dev/shm` | các file nằm trong RAM để nhiều tiến trình dùng chung; các worker của data loader trong PyTorch, tức những tiến trình phụ đọc và chuẩn bị dữ liệu, chuyển tensor cho tiến trình huấn luyện qua đây |
| `/proc`, `/sys` | thông tin về kernel, phần cứng và các tiến trình đang chạy, dưới dạng file; không lưu trên đĩa |
| `/mnt`, `/media` | nơi các ổ đĩa phụ và thư mục chia sẻ qua mạng thường được gắn vào |

Không thứ gì trong `/proc` được lưu ở đâu cả. Khi bạn đọc một file ở đây, kernel viết ra câu trả lời ngay lúc đó.

```bash
head -5 /proc/meminfo     # tổng số liệu bộ nhớ, nguồn dữ liệu cho free và top
grep -c processor /proc/cpuinfo   # số lõi CPU logic
ls /proc/self/            # thông tin về tiến trình đang đọc nó (ở đây là chính ls)
```

`free` và `top`, nhắc tới trong chú thích đầu tiên, là các lệnh cho xem lượng bộ nhớ đang dùng và các tiến trình đang chạy ([[Processes and Resources]]). Lõi *logic* là thứ hệ thống đếm là một CPU. Nhiều CPU trình bày mỗi lõi vật lý thành hai lõi logic.

### Mount {#mounts}

Một ổ đĩa nhập vào cây bằng cách được *mount* (gắn) vào một thư mục: từ lúc đó, các file của nó hiện ra bên trong thư mục ấy. Ví dụ, một ổ được mount ở `/scratch` chứa mọi thứ có đường dẫn bắt đầu bằng `/scratch/`. Trên một GPU server, cây thư mục thường kết hợp ba loại lưu trữ: một ổ hệ thống nhỏ, một ổ NVMe tốc độ cao (ổ thể rắn nằm ngay trong server) cho dữ liệu nháp (scratch) có thể bị xóa về sau, và một **hệ thống file mạng** cho các thư mục home. Hệ thống file mạng, thường là NFS, giữ file trên một máy khác và đọc chúng qua mạng, nhờ đó mọi server trong lab đều cho thấy cùng một thư mục home.

```bash
df -h            # từng hệ thống file đã mount: kích thước, dung lượng đã dùng, còn trống, và điểm mount
findmnt          # các điểm mount dạng cây, kèm loại (ext4, xfs, nfs, tmpfs ...)
lsblk            # các ổ đĩa vật lý và phân vùng của chúng
df -h .          # thư mục hiện tại nằm trên ổ nào
```

Cột `TYPE` mà `findmnt` in ra cho biết đó là loại lưu trữ nào: `ext4` và `xfs` là ổ cục bộ thông thường, `nfs` là hệ thống file mạng, còn `tmpfs` nằm trong RAM.

Chỗ đặt tập dữ liệu có thể quyết định tốc độ huấn luyện. Giả sử đó là một triệu file ảnh nhỏ trong thư mục home trên NFS. Để mở mỗi file, server phải gửi một yêu cầu qua mạng rồi chờ câu trả lời, và trong lúc đó GPU có thể không có gì để tính. Hãy chép tập dữ liệu một lần sang ổ NVMe cục bộ, và mỗi lượt đi qua toàn bộ dữ liệu (một epoch) không còn phải chờ mạng nữa. Ổ này thường được mount ở chỗ như `/scratch` hay `/mnt/nvme`; hãy hỏi quản trị viên. [[Monitoring GPUs]] chỉ cách nhận ra một job đang phải chờ dữ liệu.

File nhỏ vẫn chậm ngay cả trên ổ cục bộ, vì công mở và đóng một file tí hon cũng bằng công mở và đóng một file lớn. Hình 2 cho thấy một dự án thật có bao nhiêu file tí hon, và đọc chúng chậm hơn đến mức nào. Kích thước trong hình tính bằng KiB (1,024 byte) và MiB (1,024 KiB). **Trung vị** là giá trị nằm giữa: một nửa số file nhỏ hơn nó. Ổ đĩa cấp chỗ theo từng **block** trọn vẹn, ở đây là 4 KiB, nên một file 1 KiB vẫn chiếm 4 KiB.

<figure class="nb-fig">
<img src="/assets/img/notebook/shell-filesystem-file-sizes.png" alt="Ba panel. a: histogram kích thước file trên thang log cho 5,792 file của một bản checkout CPython, đỉnh nằm ngay trên 4 KiB, với một đường nét đứt ở kích thước block 4 KiB; trung vị 4.7 KiB, 47% số file nhỏ hơn 4 KiB. b: tỉ lệ tích lũy của số file và của số byte theo kích thước file; đường của số file đi lên ở bên trái rất xa so với đường của số byte, nên một nửa số file nhỏ nhất chỉ chứa 3.0% số byte; kích thước biểu kiến 130 MB, thành 144 MB khi mỗi file được làm tròn lên thành các block 4 KiB đầy đủ. c: thông lượng đọc và ghi trên thang log cho 64 MiB dữ liệu chia thành các file từ 1 KiB đến 64 MiB; tốc độ đọc tăng từ 48 MiB/s với 65,536 file 1 KiB lên khoảng 7,700 đến 9,800 MiB/s với file từ 1 MiB trở lên, tốc độ ghi từ 14 MiB/s lên khoảng 1,050 MiB/s." loading="lazy">
<figcaption>Hình 2. Kích thước file, và cái giá của file nhỏ. (a) 5,792 file trong mã nguồn của CPython, chương trình Python chuẩn: phần lớn rất nhỏ, trung vị là 4.7 KiB. (b) Một nửa số file nhỏ nhất chỉ chứa 3% số byte, còn 1% số file lớn nhất chứa 26%. (c) Đọc cùng 64 MiB dưới dạng các file có kích thước khác nhau: 48 MiB/s với file 1 KiB, từ 7,700 MiB/s trở lên với file ít nhất 1 MiB. Trường hợp chậm phải mở và đóng 65,536 file, và việc đó chiếm phần lớn thời gian. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: cây mã nguồn CPython (github.com/python/cpython, giấy phép PSF), commit c76d734c1d ngày 5 tháng 12 năm 2026. Hình vẽ riêng cho notebook này (kích thước file: tính toán; panel c: đo trên CPU của máy chủ).</span></figcaption>
</figure>

## Đường dẫn {#paths}

Đường dẫn là địa chỉ của một file trong cây, ví dụ `/home/alice/train.py`. Mỗi tiến trình (chương trình đang chạy) đều có một *thư mục làm việc hiện tại*, tức chỗ nó đang "đứng" trong cây. Trong shell, `cd` thay đổi chỗ này. Đường dẫn bắt đầu bằng `/` là đường dẫn **tuyệt đối**, và trỏ tới cùng một file dù bạn đang ở đâu. Mọi đường dẫn khác là **tương đối** so với thư mục hiện tại.

```bash
pwd                      # in ra thư mục làm việc, ví dụ /home/alice/projects/mil
cd /data/datasets        # đường dẫn tuyệt đối
cd ../runs               # tương đối: .. là thư mục cha, . là thư mục này
cd ~                     # về home; gõ cd không thôi cũng vậy
cd -                     # quay lại thư mục trước đó (rất tiện để qua lại giữa hai thư mục)
ls ~/projects/mil/configs   # ~ được khai triển thành /home/alice trước khi ls chạy
```

Script dùng đường dẫn tương đối sẽ phụ thuộc vào việc nó được khởi động từ đâu. `python train.py --data data/train` chạy được ở thư mục trên cùng của dự án, nơi có `train.py` và `data`, và thất bại ở mọi chỗ khác. Hãy dùng đường dẫn tuyệt đối trong file cấu hình và script chạy job, hoặc dựng đường dẫn từ vị trí của chính script. Trong Python, `Path(__file__).parent` của module `pathlib` là thư mục chứa script.

## Liệt kê file bằng ls {#listing-files-with-ls}

```bash
ls -la ~/projects/mil
```

```text
total 28
drwxr-xr-x  4 alice alice 4096 Dec  6 10:15 .
drwxr-xr-x 12 alice alice 4096 Dec  1 09:03 ..
drwxr-xr-x  8 alice alice 4096 Dec  6 10:15 .git
-rw-r--r--  1 alice alice  418 Dec  6 10:12 .gitignore
drwxr-xr-x  2 alice alice 4096 Dec  5 18:40 configs
lrwxrwxrwx  1 alice alice   29 Dec  6 10:15 data -> /mnt/shared/datasets/imagenet
-rw-r--r--  1 alice alice 7311 Dec  6 10:11 train.py
```

`-l` cho định dạng dài, `-a` hiện cả file ẩn (tên bắt đầu bằng dấu chấm). Dòng đầu, `total 28`, là chỗ trên đĩa mà các file được liệt kê đang chiếm, tính bằng KiB. Mỗi dòng sau đó đọc từ trái sang phải như sau:

1. Loại (`d` thư mục, `-` file thường, `l` liên kết tượng trưng) và chín ký tự như `rwxr-xr-x` cho biết ai được đọc, ghi và thực thi nó: trước hết là chủ sở hữu, rồi đến nhóm, rồi mọi người còn lại ([[Users, Permissions and Scripts]] giải mã chúng).
2. Số hard link, tức số cái tên mà cùng một file có trong cây. Hằng ngày bạn có thể bỏ qua nó.
3. Chủ sở hữu và nhóm.
4. Kích thước tính bằng byte: `train.py` có 7311 byte, và `ls -lh` in thành `7.2K`. Với thư mục, 4096 chỉ là chỗ chứa danh sách tên bên trong. Muốn biết kích thước của mọi thứ nằm trong đó, hãy dùng `du -sh dir`.
5. Thời điểm sửa đổi gần nhất, rồi đến tên.

Các biến thể hữu ích: `ls -lt` sắp theo thời gian, mới nhất lên đầu. `ls -ltr` đảo ngược lại, nên file mới nhất là dòng cuối, ngay trên dấu nhắc; hãy dùng nó để xem checkpoint (bản lưu của mô hình đang huấn luyện) nào được ghi gần đây nhất. `ls -lS` sắp theo kích thước, lớn nhất lên đầu.

### Liên kết tượng trưng {#symbolic-links}

Dòng `data -> /mnt/shared/datasets/imagenet` là một **liên kết tượng trưng** (symbolic link, symlink): một file rất nhỏ chứa một đường dẫn. Chương trình nào mở `data/train/img_0001.jpg` sẽ được chuyển tới vị trí thật. Đây là cách chuẩn để giữ một tập dữ liệu dùng chung lớn ở một chỗ mà vẫn có thư mục `data/` trong mỗi dự án:

```bash
ln -s /mnt/shared/datasets/imagenet data   # tạo liên kết "data" trỏ tới tập dữ liệu (đích trước, tên liên kết sau)
readlink -f data                       # nó thực sự trỏ tới đâu
```

Xóa liên kết (`rm data`, không có dấu gạch chéo ở cuối) chỉ xóa liên kết, không xóa tập dữ liệu. Dấu gạch chéo làm đổi ý nghĩa: `data/` là thư mục mà liên kết trỏ tới. Vì vậy `rm -r data/` sẽ đi qua liên kết và xóa các file của chính tập dữ liệu.

<figure class="nb-fig">
<div class="nb-widget" data-widget="terminal" data-config='{"tasks":[{"prompt":"In ra thư mục bạn đang đứng.","hint":"pwd (print working directory, in thư mục làm việc)","check":{"type":"command_matches","regex":"^\\s*pwd\\s*$"}},{"prompt":"Liệt kê mọi thứ trong thư mục home, kể cả file ẩn, ở định dạng dài.","hint":"ls -la","check":[{"type":"command_matches","regex":"^\\s*ls\\s+(-la|-al|-l\\s+-a|-a\\s+-l)\\b"},{"type":"output_contains","text":".bashrc"}]},{"prompt":"Đi vào dự án vit, nằm trong projects.","hint":"cd projects/vit (Tab giúp gõ nốt tên)","check":{"type":"cwd","path":"~/projects/vit"}},{"prompt":"Thư mục home của bạn có một liên kết tên data. Hãy tìm xem nó trỏ tới đâu.","hint":"ls -l ~/data hoặc readlink ~/data","check":{"type":"output_contains","text":"/mnt/shared/datasets/cifar10"}},{"prompt":"Trong dự án vit, tạo runs/exp1 chỉ bằng một lệnh (runs chưa tồn tại).","hint":"mkdir -p runs/exp1 (-p tạo luôn thư mục cha còn thiếu)","check":{"type":"exists","path":"~/projects/vit/runs/exp1","kind":"dir"}},{"prompt":"Tìm mọi file .py trong thư mục home của bạn.","hint":"find ~ -name \"*.py\" (đặt mẫu trong dấu nháy để shell không khai triển nó)","check":[{"type":"command_matches","regex":"^\\s*find\\b"},{"type":"output_contains","text":"train.py"}]}]}'></div>
<figcaption>Thử xem: một shell luyện tập trên một máy mô phỏng, phía sau không có gì thật cả. Hãy làm lần lượt các bài tập, hoặc gõ help để xem các lệnh có sẵn. Phím mũi tên lên/xuống gọi lại các dòng trước đó, và Tab giúp gõ nốt tên.</figcaption>
</figure>

## Tạo, sao chép, di chuyển và xóa {#creating-copying-moving-and-deleting}

```bash
mkdir -p runs/2026-12-06/seed0   # tạo thư mục và mọi thư mục cha còn thiếu; không báo lỗi nếu đã có
cp config.yaml runs/2026-12-06/  # chép một file vào một thư mục
cp -r configs/ backup_configs/   # chép một thư mục cùng mọi thứ bên trong (-r = recursive, đệ quy)
mv old_name.py new_name.py       # đổi tên (hoặc di chuyển) một file; ghi đè lên đích mà không hỏi
rm notes.txt                     # xóa một file
rm -r old_run/                   # xóa một thư mục và mọi thứ bên trong
```

**Không có thùng rác.** `rm` xóa file ngay lập tức, và trên một server dùng chung, không ai lấy lại được nó trừ khi có bản sao lưu. Thư mục home trên NFS đôi khi có *snapshot*, tức bản chụp một trạng thái trước đó mà hệ thống giữ lại; ổ scratch gần như không bao giờ có. `rm -rf` thêm chế độ "force" (`-f`): không hỏi gì và không báo lỗi với file không tồn tại.

Nguy hiểm nhất là những lệnh mà shell điền tên file giúp bạn. Lấy `rm -rf "$OUTDIR"/*` làm ví dụ. Shell thay `$OUTDIR` bằng giá trị của biến `OUTDIR`, và thay `*` bằng tên của mọi file ở đó (một mẫu như vậy gọi là glob, giải thích ở [phần dưới](#globbing)). Nếu `OUTDIR` tình cờ rỗng, trước dấu gạch chéo không còn gì và lệnh trở thành `rm -rf /*`, tức xóa mọi thứ bạn có quyền xóa trên cả máy. (Lệnh `rm` thông thường từ chối xóa một dấu `/` đứng một mình, nhưng ở đây shell đã biến `/*` thành `/bin`, `/home` và mọi thư mục còn lại.) Những thói quen an toàn:

- Chạy `ls` với đúng những đối số đó trước, rồi bấm mũi tên lên và thay `ls` bằng `rm`.
- Dùng `rm -i` (hỏi với từng file) hoặc `rm -I` (hỏi một lần nếu nhiều hơn ba file) khi xóa theo mẫu.
- Đừng bao giờ đặt `rm -rf` với một biến chưa được kiểm tra trong script; [[Users, Permissions and Scripts]] giới thiệu `set -u` và `"${OUTDIR:?}"`, hai cách làm cho script dừng lại khi biến không có giá trị.
- `mv` và `cp` cũng ghi đè một cách lặng lẽ; `-i` khiến chúng hỏi trước, `-n` khiến chúng không bao giờ ghi đè.

## Tìm file {#finding-files}

`find` đi qua cả một cây thư mục và kiểm tra từng mục theo các điều kiện:

```bash
find . -name '*.py'                       # mọi file Python bên dưới chỗ này (nhớ đặt mẫu trong dấu nháy!)
find ~/runs -name '*.ckpt' -size +1G      # các checkpoint lớn hơn 1 GiB
find ~/runs -name '*.ckpt' -mtime +30     # các checkpoint sửa lần cuối cách đây hơn 30 ngày
find . -maxdepth 2 -type d -name 'wandb'  # chỉ thư mục, sâu tối đa hai cấp
find . -name '*.pyc' -delete              # xóa những gì khớp (phá hủy: chạy không có -delete trước)
find /data/crops -type f -name '*.png' -exec du -ch {} + # chạy một lệnh trên tất cả kết quả cùng lúc
```

Trong `+1G` và `+30`, dấu cộng nghĩa là "nhiều hơn"; `-30` sẽ nghĩa là "ít hơn 30". `.ckpt` là đuôi thường gặp của file checkpoint, `wandb` là thư mục mà một công cụ theo dõi thí nghiệm dùng để lưu log, còn các file `.pyc` là mã Python đã biên dịch, Python sẽ tự tạo lại khi cần. Ở lệnh cuối, `-exec` chạy một chương trình khác trên các file mà `find` tìm được. `{}` đánh dấu chỗ đặt tên các file, còn `+` gom càng nhiều tên càng tốt vào một lần gọi. Chương trình ở đây là `du -ch`, in ra kích thước của từng file và tổng cộng (`-c`) theo đơn vị dễ đọc (`-h`).

Dấu nháy quanh `'*.py'` rất quan trọng: không có chúng, shell sẽ khai triển `*.py` thành các file Python trong thư mục hiện tại trước khi `find` kịp nhìn thấy mẫu (phần tiếp theo giải thích vì sao). Thứ tự cũng quan trọng: `find` áp dụng các điều kiện từ trái sang phải, nên hãy đặt `-delete` ở cuối. Nếu đứng trước `-name`, nó sẽ xóa mọi file trước khi tên được kiểm tra.

Có hai công cụ thay thế, không bắt buộc, với lệnh ngắn hơn. `fd` (trên Ubuntu là gói `fd-find` và lệnh tên là `fdfind`) bỏ qua các file được ghi trong `.gitignore` của dự án, tức danh sách những file mà Git không cần theo dõi. Mẫu của nó là biểu thức chính quy ([[Pipes and Text Processing]]) chứ không phải glob. `locate name` không đi qua cây thư mục. Nó tra tên trong một danh sách lập từ trước, gần như không mất thời gian, nhưng những file tạo ra sau đó thì không có trong danh sách.

## Shell làm gì với dòng lệnh của bạn trước khi chạy {#what-the-shell-does-to-your-line-before-running-it}

Khi bạn bấm Enter, bash không đưa nguyên văn những gì bạn gõ cho chương trình. Trước hết nó viết lại dòng lệnh, theo thứ tự sau:

1. Khai triển các mẫu ngoặc nhọn: `seed{0,1}` thành `seed0 seed1`.
2. Thay `~`, các biến như `$HOME` và các phép thay thế lệnh. Một phép thay thế lệnh như `$(date)` chạy lệnh nằm trong ngoặc rồi đặt output của nó vào dòng lệnh.
3. Tách các giá trị đến từ biến và phép thay thế thành các từ, tại những dấu cách.
4. Khai triển glob, tức các mẫu như `*.py`, thành tên của các file khớp với mẫu.
5. Bỏ đi các dấu nháy.

Chỉ đến lúc đó nó mới khởi động chương trình, với danh sách từ cuối cùng làm đối số.

Ví dụ, trong một thư mục có `a.py` và `b.py`, biến `d` có giá trị `out`. Bạn gõ `cp *.py "$d"`. Bước 2 biến `"$d"` thành `"out"`, bước 4 biến `*.py` thành `a.py b.py`, và bước 5 bỏ các dấu nháy. Vậy `cp` khởi động với ba đối số là `a.py`, `b.py` và `out`. Nó không hề thấy dấu `*` hay dấu `$`.

Phần lớn những bất ngờ khi dùng shell đều đến từ việc viết lại này. Để xem trước kết quả, hãy đặt `echo` ở đầu dòng: `echo cp *.py "$d"` in ra `cp a.py b.py out` và không chép gì cả.

### Globbing {#globbing}

```bash
echo *.py             # mọi tên trong thư mục này kết thúc bằng .py
echo seed?.log        # ? khớp đúng một ký tự: seed0.log ... seed9.log
echo run_[0-3].txt    # [ ] khớp một ký tự trong một tập hoặc một khoảng
echo ckpt_{best,last}.pt   # khai triển ngoặc nhọn: ckpt_best.pt ckpt_last.pt (dù các file đó có tồn tại hay không)
echo seed{0..4}       # seed0 seed1 seed2 seed3 seed4
```

Chương trình không bao giờ nhìn thấy dấu `*`: `rm *.log` nhận vào một danh sách tên file. Điều này dẫn tới ba hệ quả:

- `*` không khớp với những tên bắt đầu bằng dấu chấm, nên `rm *` không đụng tới `.env` và `.git` (một mặc định tốt).
- Nếu không có gì khớp, bash giữ nguyên mẫu và truyền đi, nên `ls *.xyz` sẽ phàn nàn rằng không tồn tại file nào có tên đúng là `*.xyz`. (zsh thì báo "no matches found".)
- Trong bash, `**` chỉ khớp xuyên qua nhiều thư mục sau khi chạy `shopt -s globstar`; zsh bật sẵn tính năng này.

Khai triển ngoặc nhọn khác với globbing: nó sinh ra các từ ngay cả khi không có file nào như vậy, nên bạn dùng được nó để tạo mới: `mkdir -p runs/seed{0..4}` tạo năm thư mục từ `runs/seed0` đến `runs/seed4`.

### Dấu nháy, và vì sao dấu cách trong tên file gây rắc rối {#quoting-and-why-spaces-in-names-hurt}

Bash tách dòng lệnh thành các từ tại các dấu cách, và cũng tách giá trị của một biến không có dấu nháy theo cách đó (zsh thì giữ nguyên giá trị). Vì vậy một file tên `my run.log` sẽ thành hai đối số, `my` và `run.log`, trừ khi bạn đặt nó trong dấu nháy. Những tên do glob sinh ra thì an toàn, vì glob được khai triển sau bước tách: `rm *.log` truyền `my run.log` thành một đối số.

```bash
f="my run.log"
rm $f          # SAI: cố xóa "my" và "run.log"
rm "$f"        # đúng: một đối số, là cả cái tên
echo '$HOME'   # nháy đơn: mọi thứ giữ nguyên văn, in ra $HOME
echo "$HOME"   # nháy kép: biến và $(...) được khai triển, dấu cách được giữ lại
echo "it\"s"   # dấu gạch chéo ngược giữ nguyên văn ký tự ngay sau nó, in ra it"s
```

Quy tắc chung: **đặt dấu nháy kép quanh mọi biến** (`"$f"`). Hãy dùng nháy đơn khi dấu `$` hay `*` dành cho chương trình chứ không dành cho shell: trong `find . -name '*.py'`, chính `find` phải nhận được dấu `*`, còn trong `awk '{print $3}'`, `$3` là cách awk viết "cột thứ ba" ([[Pipes and Text Processing]]). Tốt hơn nữa là tránh hẳn vấn đề: đừng bao giờ đặt tên có dấu cách, dấu ngoặc hay các ký tự đặc biệt khác của shell. Hãy dùng `seed0_lr3e-4.log`, đừng dùng `seed 0 (lr=3e-4).log`.

## Shell tìm một chương trình thế nào {#how-the-shell-finds-a-program}

`PATH` là một *biến môi trường*, tức một đoạn văn bản có tên mà shell lưu giữ và truyền cho các chương trình nó khởi động ([[Users, Permissions and Scripts]]). Nó chứa một danh sách thư mục, cách nhau bởi dấu hai chấm.

Khi bạn gõ `python`, trước hết shell tìm xem có lệnh có sẵn, alias hay hàm nào mang tên đó không. Nếu không có, nó tìm lần lượt trong các thư mục của `PATH`, theo đúng thứ tự, và chạy file đầu tiên tên `python` mà nó được phép thực thi.

```bash
echo "$PATH"        # ví dụ /home/alice/.local/bin:/usr/local/bin:/usr/bin:/bin
which python        # python đầu tiên trên PATH
type -a python      # mọi python trên PATH, theo thứ tự tìm kiếm, cùng các alias
command -v nvcc     # in đường dẫn nếu nvcc tồn tại, không in gì nếu không (tốt cho script)
```

`nvcc`, ở dòng cuối, là trình biên dịch của NVIDIA cho code chạy trên GPU. Ở đây nó đại diện cho một chương trình bất kỳ có thể đã cài hoặc chưa.

Thứ tự của các thư mục rất quan trọng. Các dự án Python thường dùng một *môi trường* (environment, tạo bằng conda hoặc `venv`), tức một thư mục có `python` riêng, `pip` riêng và các package riêng. Kích hoạt một môi trường là đặt thư mục `bin` của nó lên *đầu* `PATH`, nên `python` và `pip` của nó được tìm thấy trước những bản của hệ thống ([[CUDA, Drivers and Python Environments]]). Nếu `pip install` thành công mà `python` vẫn không import được package, thì `which python` và `which pip` thường cho thấy hai thư mục khác nhau: package được cài vào môi trường này còn Python lại tìm ở môi trường kia. Để thêm công cụ của riêng bạn:

```bash
mkdir -p ~/.local/bin
export PATH="$HOME/.local/bin:$PATH"   # thêm vào đầu; đặt dòng này trong ~/.bashrc để giữ lại lâu dài
```

Dòng thứ hai đặt `PATH` thành thư mục của bạn, một dấu hai chấm, rồi tới giá trị cũ `$PATH`, nên thư mục của bạn được tìm trước tiên. `export` khiến giá trị mới tới được các chương trình mà shell này khởi động.

Thư mục hiện tại không nằm trong `PATH` (cố ý như vậy: nếu không, một file độc hại tên `ls` trong một thư mục dùng chung sẽ chạy dưới quyền của bạn). Đó là lý do bạn chạy một script trong thư mục hiện tại bằng `./run.sh`. Bash cũng nhớ chỗ nó đã tìm thấy từng chương trình để khỏi phải tìm lại. Nếu bạn cài một bản thứ hai vào một thư mục đứng trước trong `PATH`, bash có thể vẫn chạy bản cũ; `hash -r` xóa bộ nhớ đó.

## Các file khởi động {#startup-files}

Các file có tên bắt đầu bằng dấu chấm (dotfile) trong thư mục home dùng để cấu hình các công cụ của bạn. Bash đọc hai loại file khởi động, và loại nào được chạy tùy vào kiểu shell:

- **Login shell** (shell đầu tiên sau khi đăng nhập SSH, hiển thị là `-bash`, và theo mặc định là shell trong mỗi window mới của tmux, chương trình giữ cho các shell tiếp tục chạy sau khi bạn ngắt kết nối) đọc `~/.bash_profile`, hoặc nếu file đó không có thì `~/.bash_login`, nếu không nữa thì `~/.profile`. Ubuntu tạo sẵn `~/.profile`.
- **Shell tương tác không phải login shell** đọc `~/.bashrc`. *Tương tác* (interactive) nghĩa là bạn gõ lệnh vào nó, khác với một shell chỉ chạy một script. Ví dụ là một tab terminal mới trên máy desktop Ubuntu, hoặc shell bạn có được khi gõ `bash`.

Trên Ubuntu, `~/.profile` nạp luôn cả `~/.bashrc`, nên trong thực tế bạn đặt mọi thứ vào `~/.bashrc`.

Điều này không còn đúng nếu bạn tự tạo một file `~/.bash_profile`. Khi đó bash thôi đọc `~/.profile`, nên `~/.bashrc` của bạn lặng lẽ không được nạp khi đăng nhập nữa. Cách sửa là thêm một dòng vào `~/.bash_profile`:

```bash
[ -f ~/.bashrc ] && . ~/.bashrc   # nạp cả .bashrc từ login shell
```

Hãy đọc dòng này từ trái sang phải. `[ -f ~/.bashrc ]` kiểm tra xem file có tồn tại không. `&&` chỉ chạy lệnh tiếp theo nếu phép kiểm tra thành công. Dấu chấm đứng một mình, cũng có thể viết là `source`, chạy file ngay bên trong shell hiện tại.

Trên macOS, shell mặc định là zsh, và zsh đọc `~/.zshrc` cho các shell tương tác.

Vài dòng đáng có trong `~/.bashrc`:

```bash
alias ll='ls -lh'                     # alias là một lối tắt bằng chữ cho một lệnh
alias gpus='nvidia-smi'
export PATH="$HOME/.local/bin:$PATH"
export HF_HOME=/scratch/alice/hf_cache   # để các cache lớn ngoài vùng home có hạn mức nhỏ (đường dẫn ví dụ)
```

`nvidia-smi` cho xem các GPU đang làm gì ([[Monitoring GPUs]]). `HF_HOME` cho các thư viện Hugging Face biết phải lưu mô hình và tập dữ liệu tải về ở đâu. Mặc định chúng nằm trong thư mục home, mà trên server dùng chung thư mục này thường có *hạn mức* (quota), tức giới hạn lượng dữ liệu một người dùng được lưu.

Thay đổi có hiệu lực ở các shell mới; để áp dụng cho shell hiện tại, hãy chạy `source ~/.bashrc` (hoặc `. ~/.bashrc`). `source` chạy file ngay bên trong shell hiện tại thay vì trong một tiến trình con, và đó là cách duy nhất để một file thay đổi được các biến của shell bạn đang dùng.

Một cái bẫy: `~/.bashrc` của Ubuntu mở đầu bằng một phép kiểm tra khiến bash ngừng đọc file nếu shell không phải shell tương tác. Vì vậy một lệnh gửi qua SSH, chẳng hạn `ssh gpu01 nvcc --version`, không bao giờ chạy tới những dòng bạn thêm ở cuối file. Nếu một dòng trong số đó đưa `nvcc` vào `PATH`, lệnh ấy sẽ trả lời "command not found", dù `nvcc` vẫn chạy được sau khi bạn đăng nhập. Hãy đặt các dòng export mà những lệnh đó cần lên trên phép kiểm tra, hoặc ghi đường dẫn đầy đủ của chương trình.

## Lịch sử, tự động hoàn thành và phím tắt {#history-completion-and-keyboard-shortcuts}

Bạn sẽ phải gõ đi gõ lại những lệnh dài giống nhau. Shell nhớ chúng giúp bạn.

```bash
history | tail -20     # 20 lệnh gần nhất, có đánh số
!!                     # lặp lại lệnh vừa chạy (sudo !! chạy lại nó với quyền root)
!$                     # đối số cuối cùng của lệnh trước, ví dụ cd !$ sau mkdir
!512                   # chạy lại lệnh số 512 trong lịch sử
```

Ở dòng đầu, dấu gạch đứng chuyển output của `history` cho `tail`, và `tail` chỉ giữ lại 20 dòng cuối ([[Pipes and Text Processing]]). `sudo`, ở dòng thứ hai, chạy một lệnh với quyền root, nếu quản trị viên cho phép bạn.

**Ctrl-R** tìm trong các lệnh cũ này, và là phím tắt nên học đầu tiên. Bấm nó, gõ một đoạn bất kỳ của lệnh, chẳng hạn `train`, và bash hiện lệnh gần nhất khớp với đoạn đó; bấm Ctrl-R lần nữa để xem các lệnh cũ hơn, Enter để chạy, hoặc một phím mũi tên để sửa trước khi chạy. Lịch sử được lưu vào `~/.bash_history` khi shell thoát. File `~/.bashrc` mặc định của Ubuntu đặt `HISTCONTROL=ignoreboth`, điều này cũng có nghĩa là một lệnh bắt đầu bằng dấu cách sẽ không được lưu lại. Hãy dùng cách này khi lệnh có chứa token, một chuỗi bí mật có tác dụng như mật khẩu, để nó không bị ghi vào file lịch sử.

**Tab** tự động hoàn thành tên lệnh, tên file, và với nhiều chương trình còn hoàn thành cả tùy chọn và lệnh con (gõ `git chec` rồi Tab sẽ được `git checkout`). Bấm Tab hai lần để liệt kê mọi khả năng. Gõ vài chữ cái rồi bấm Tab nhanh hơn gõ hết, và tránh gõ sai những tên checkpoint dài.

Các phím tắt sửa dòng lệnh có nguồn gốc từ trình soạn thảo Emacs và dùng được trong bash, zsh, dấu nhắc của Python và nhiều chương trình khác. Những phím hữu ích nhất được liệt kê dưới đây.

| Phím | Tác dụng |
|---|---|
| Ctrl-A / Ctrl-E | nhảy về đầu / cuối dòng |
| Alt-B / Alt-F | lùi / tiến một từ |
| Ctrl-W | xóa từ đứng trước con trỏ |
| Ctrl-U / Ctrl-K | cắt từ con trỏ tới đầu / cuối dòng |
| Ctrl-Y | dán lại thứ vừa cắt |
| Alt-. | chèn đối số cuối cùng của lệnh trước (bấm tiếp để lấy các lệnh cũ hơn) |
| Ctrl-L | xóa màn hình (giữ lại dòng hiện tại) |
| Ctrl-C | ngắt chương trình đang chạy, hoặc bỏ dòng đang gõ |
| Ctrl-D | hết đầu vào; ở dấu nhắc trống thì thoát shell |
| Ctrl-S / Ctrl-Q | đóng băng / bỏ đóng băng output của terminal (nếu màn hình có vẻ bị treo, thử Ctrl-Q) |

Trên các terminal của macOS, các phím tắt với Alt cần bật "Use Option as Meta key" trong phần cài đặt của terminal. Trong zsh, Ctrl-U cắt cả dòng.

## Tóm tắt nhanh {#cheat-sheet}

Các lệnh trong bài mà bạn sẽ dùng hằng ngày.

| Lệnh | Ý nghĩa |
|---|---|
| `pwd` | in ra thư mục hiện tại |
| `cd dir`, `cd ..`, `cd -`, `cd` | đổi thư mục; thư mục cha; thư mục trước đó; home |
| `ls -lah` | liệt kê mọi thứ, định dạng dài, kích thước dễ đọc |
| `ls -ltr` | liệt kê theo thời điểm sửa đổi, mới nhất ở cuối |
| `mkdir -p a/b/c` | tạo các thư mục lồng nhau |
| `cp -r src dst` | chép cả thư mục, đệ quy |
| `mv a b` | đổi tên hoặc di chuyển (ghi đè không báo) |
| `rm -r dir` | xóa vĩnh viễn cả một cây thư mục (kiểm tra bằng `ls` trước) |
| `ln -s target name` | tạo một liên kết tượng trưng |
| `find . -name '*.pt' -size +1G` | tìm file theo tên và kích thước |
| `df -h`, `findmnt` | các ổ đĩa đã mount và dung lượng trống |
| `man cmd`, `cmd --help`, `help builtin` | tài liệu |
| `type -a cmd`, `which cmd` | cái gì sẽ chạy khi bạn gõ `cmd` |
| `echo "$PATH"` | đường tìm kiếm chương trình |
| `source ~/.bashrc` | nạp lại cấu hình shell |
| Ctrl-R | tìm trong lịch sử lệnh |
| Tab, Tab Tab | hoàn thành, liệt kê các khả năng |
| `echo *.log` | xem trước một glob khai triển thành gì |

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Lệnh nào, chỉ trong một dòng, liệt kê các file `.ckpt` trong `~/runs` lớn hơn 1 GiB và được sửa lần cuối cách đây hơn 30 ngày?</summary>

`find ~/runs -name '*.ckpt' -size +1G -mtime +30`. Các điều kiện được ghép với nhau theo kiểu "và", còn dấu nháy ngăn shell khai triển `*.ckpt` trước khi `find` nhìn thấy nó.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với `f="my run.log"`, lệnh `rm $f` sẽ cố xóa những gì, và sửa thế nào?</summary>

Hai file, `my` và `run.log`: sau khi khai triển `$f`, bash tách kết quả thành các từ tại dấu cách. Hãy viết `rm "$f"`, và đặt dấu nháy kép quanh mọi biến (xem [Dấu nháy](#quoting-and-why-spaces-in-names-hurt)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">`pip install` báo thành công, nhưng sau đó `python -c 'import foo'` lại lỗi "No module named foo". Bạn kiểm tra gì đầu tiên?</summary>

Xem `pip` và `python` có cùng một chỗ không: `which python` và `which pip` (hoặc `type -a python`). Thường thì chúng trỏ tới hai môi trường khác nhau, vì với mỗi lệnh, một thư mục `bin` khác nhau đứng trước trên `PATH` (xem [PATH](#how-the-shell-finds-a-program)). `python -m pip install foo` cài đúng cho `python` mà bạn đang chạy.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn tạo `~/.bash_profile` để đặt một biến, và từ đó các alias trong `~/.bashrc` biến mất mỗi lần bạn đăng nhập qua SSH. Vì sao?</summary>

Login shell đọc `~/.bash_profile` nếu file này tồn tại, và khi đó không đọc `~/.profile` nữa, mà trên Ubuntu chính `~/.profile` là file nạp `~/.bashrc`. Hãy thêm `[ -f ~/.bashrc ] && . ~/.bashrc` vào `~/.bash_profile`.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao `cd` được xây sẵn trong shell chứ không phải một chương trình như `ls`, và vì sao phải `source ~/.bashrc` thay vì chạy `bash ~/.bashrc`?</summary>

Cả hai đều do cùng một quy tắc: tiến trình con nhận một bản sao thư mục làm việc và các biến của tiến trình cha, và không thể thay đổi những thứ đó của cha. Một chương trình `cd` riêng chỉ đổi được thư mục của chính nó rồi thoát; chạy `bash ~/.bashrc` thì mọi thiết lập nằm trong một shell con thoát ngay sau đó, còn `source` chạy file ngay bên trong shell hiện tại.

</details>

## Tìm hiểu thêm {#learn-more}

- [The Missing Semester of Your CS Education (MIT)](https://missing.csail.mit.edu/): bài giảng "Course Overview + Introduction to the Shell" (2026) và, từ bản 2020, ["Shell Tools and Scripting"](https://missing.csail.mit.edu/2020/shell-tools/); ngắn gọn, thực tế, có bài tập.
- [William Shotts, The Linux Command Line](https://linuxcommand.org/tlcl.php): một cuốn sách miễn phí; Phần 1 ("Learning the Shell") trình bày kỹ cách di chuyển giữa các thư mục, cây file, khai triển và dấu nháy.
- `man bash`: dài, nhưng các mục EXPANSION và QUOTING là tài liệu tham khảo chuẩn mực cho mọi thứ trong phần "Shell làm gì với dòng lệnh của bạn trước khi chạy".
- `man hier`: ý nghĩa chuẩn của từng thư mục cấp cao nhất trên chính hệ thống của bạn.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Kích thước file trong một cây mã nguồn thực tế, và cái giá của file nhỏ.

(a) Mọi file trong một bản checkout của repository CPython (5,792 file; 35 file rỗng không được vẽ): kích thước trải dài sáu bậc độ lớn, tức file lớn nhất gấp khoảng một triệu lần file nhỏ nhất, trung vị là 4.7 KiB.

(b) Cũng những file đó, sắp theo kích thước: một nửa số file nhỏ nhất chỉ chứa 3.0% số byte, còn 1% file lớn nhất chứa 26%. Vì mỗi file chiếm trọn các block 4 KiB, 130 MB mà <code>ls -l</code> cộng lại thực tế chiếm 144 MB tính theo block; <code>du</code> đếm theo block, nên nó báo nhiều hơn tổng kích thước các file.

(c) Ghi rồi đọc lại 64 MiB dưới dạng các file cùng một kích thước, đo trên hệ thống file cục bộ của một server, với dữ liệu nằm trong page cache, tức được đọc từ một bản sao trong RAM chứ không phải từ đĩa. Khi chia thành 65,536 file 1 KiB, tốc độ đọc là 48 MiB/s; với file từ 1 MiB trở lên là 7,700 đến 9,800 MiB/s, nhanh hơn 160 đến 200 lần cho cùng một lượng byte. Chi phí nằm ở việc mở, đóng và tra cứu từng file, và trên một hệ thống file mạng, mỗi bước đó là một lượt đi về qua mạng; đó là lý do các tập dữ liệu gồm hàng triệu file nhỏ được gói vào một vài file lớn, gọi là shard.

</div>
