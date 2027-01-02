---
title: tmux and Long-Running Jobs
subtitle: "tmux và các job chạy lâu"
updated: 2027-01-02
order: 2
tags: [gpu-server, tmux]
aliases: [tmux, screen, Long-Running Jobs]
---
> **Vì sao quan trọng?** Bạn chạy huấn luyện qua SSH, gập laptop lại, và sáng hôm sau thấy job đã biến mất: nó dừng khi kết nối bị ngắt. Terminal trên Linux được thiết kế để hoạt động như vậy. tmux là một chương trình giúp tránh chuyện đó. Nó chạy các shell của bạn bên trong một tiến trình nền trên máy từ xa, và tiến trình này vẫn chạy dù bạn còn kết nối hay không. tmux còn hiện được nhiều terminal trong một cửa sổ, cho phép tìm trong phần output đã trôi khỏi màn hình, và giữ các terminal của mỗi dự án chung một chỗ, để khi đăng nhập lại bạn thấy chúng y như lúc rời đi.

**Cần biết trước:** [[SSH and Remote Servers]] · [[Processes and Resources]] · [[Pipes and Text Processing]]<br>**Đọc tiếp:** [[Monitoring GPUs]] · [[Job Schedulers and Slurm]] · [[Vim]]
{: .nb-path}

## Vì sao job chết khi mất kết nối {#why-your-job-dies-when-the-connection-drops}

Hãy bắt đầu từ những gì xảy ra trên server khi bạn đăng nhập (xem [[Processes and Resources]] để hiểu chung về tiến trình và tín hiệu):

1. `sshd` nhận kết nối của bạn và tạo một **terminal giả** (pseudo-terminal, pty): hai thiết bị nối với nhau bên trong kernel, cùng nhau hoạt động như một màn hình và bàn phím thật. Một đầu do `sshd` giữ, nó chuyển các byte qua lại với laptop của bạn. Đầu còn lại trở thành terminal của shell đăng nhập.
2. Shell đăng nhập, ví dụ bash, được khởi động như một tiến trình con của `sshd`. Nó là *tiến trình điều khiển* (controlling process) của terminal đó, nghĩa là kernel sẽ báo cho nó khi terminal không còn nữa.
3. Khi bạn gõ `python train.py`, bash khởi động python như tiến trình con **của nó**, gắn với cùng terminal đó. Lệnh `print` của Python ghi ra terminal này.

Giờ Wi-Fi bị rớt hoặc bạn gập laptop:

1. `sshd` thấy kết nối đã mất và đóng đầu pty của mình.
2. Kernel gửi tín hiệu **SIGHUP** (hang-up) tới tiến trình điều khiển của terminal, tức bash. Cái tên này có từ thời modem quay số những năm 1970, khi mất kết nối nghĩa là đường dây đã "gác máy" (hung up).
3. Bash gửi SIGHUP tới mọi job mà nó đã khởi động.
4. Hành động mặc định khi nhận SIGHUP là kết thúc tiến trình, nên job huấn luyện của bạn bị kill. Không có exception nào được ném ra, không có gì được ghi vào log, và không có checkpoint nào được lưu.

Ngay cả một tiến trình bỏ qua SIGHUP cũng gặp rắc rối: terminal của nó không còn nữa, nên lần ghi tiếp theo ra stdout sẽ thất bại.

Vậy có hai vấn đề riêng biệt: tiến trình không được nhận (hoặc phải bỏ qua) tín hiệu gác máy, và output của nó phải đi tới một nơi vẫn còn tồn tại. `nohup` ([ở dưới](#nohup-tmux-or-a-scheduler)) khiến tiến trình bỏ qua tín hiệu gác máy và chuyển output của nó vào một file, nhưng bạn không quay lại được với chương trình đang chạy. Với tmux, job có một terminal không bị đóng khi bạn ngắt kết nối. Vì vậy không có tín hiệu gác máy nào được gửi, output vẫn có chỗ để đi tới, và bạn có thể quay lại với job.

<figure class="nb-fig">
<svg viewBox="0 0 640 260" width="640" role="img" aria-label="Cây tiến trình: không có tmux, python là con của phiên ssh và chết khi mất kết nối; có tmux, python là con của tmux server, vốn vẫn sống sót">
<text class="tb" x="20" y="24">không có tmux</text>
<rect class="fm" x="20" y="40" width="120" height="34" rx="5"/><rect class="cm" x="20" y="40" width="120" height="34" rx="5"/>
<text class="t tc" x="80" y="62">sshd (session)</text>
<rect class="fm" x="20" y="104" width="120" height="34" rx="5"/><rect class="cm" x="20" y="104" width="120" height="34" rx="5"/>
<text class="t tc" x="80" y="126">bash</text>
<rect class="fm" x="20" y="168" width="120" height="34" rx="5"/><rect class="c2 thick" x="20" y="168" width="120" height="34" rx="5"/>
<text class="t tc" x="80" y="190">python train.py</text>
<line class="ax" x1="80" y1="74" x2="80" y2="104"/><line class="ax" x1="80" y1="138" x2="80" y2="168"/>
<text class="ts" x="150" y="92">mất kết nối:</text>
<text class="ts" x="150" y="108">SIGHUP tới bash,</text>
<text class="ts" x="150" y="124">bash gửi tiếp</text>
<text class="ts" x="150" y="190">bị kill</text>
<text class="ts" x="20" y="232">job nằm bên trong phiên SSH</text>
<line class="cm dash" x1="290" y1="14" x2="290" y2="246"/>
<text class="tb" x="310" y="24">có tmux</text>
<rect class="fm" x="310" y="40" width="120" height="34" rx="5"/><rect class="cm" x="310" y="40" width="120" height="34" rx="5"/>
<text class="t tc" x="370" y="62">sshd (session)</text>
<rect class="fm" x="310" y="104" width="120" height="34" rx="5"/><rect class="cm" x="310" y="104" width="120" height="34" rx="5"/>
<text class="t tc" x="370" y="126">bash</text>
<rect class="fm" x="310" y="168" width="120" height="34" rx="5"/><rect class="cm dash" x="310" y="168" width="120" height="34" rx="5"/>
<text class="t tc" x="370" y="190">tmux client</text>
<line class="ax" x1="370" y1="74" x2="370" y2="104"/><line class="ax" x1="370" y1="138" x2="370" y2="168"/>
<rect class="fm" x="490" y="40" width="130" height="34" rx="5"/><rect class="c3" x="490" y="40" width="130" height="34" rx="5"/>
<text class="t tc" x="555" y="62">tmux server</text>
<rect class="fm" x="490" y="104" width="130" height="34" rx="5"/><rect class="c3" x="490" y="104" width="130" height="34" rx="5"/>
<text class="t tc" x="555" y="126">bash (trong pane)</text>
<rect class="fm" x="490" y="168" width="130" height="34" rx="5"/><rect class="c3 thick" x="490" y="168" width="130" height="34" rx="5"/>
<text class="t tc" x="555" y="190">python train.py</text>
<line class="ax" x1="555" y1="74" x2="555" y2="104"/><line class="ax" x1="555" y1="138" x2="555" y2="168"/>
<line class="c1 dash" x1="430" y1="185" x2="490" y2="72"/>
<text class="ts" x="436" y="112">socket</text>
<text class="ts" x="310" y="232">mất kết nối thì chỉ client chết; server,</text>
<text class="ts" x="310" y="248">các shell của nó và job vẫn chạy tiếp</text>
</svg>
<figcaption>Hình 1. Mỗi đường liền nối từ một tiến trình xuống tiến trình mà nó khởi động. Trái: phiên SSH khởi động bash, bash khởi động job huấn luyện, nên tín hiệu gác máy tới được job. Phải: job nằm dưới tmux server, vốn không phụ thuộc vào terminal SSH. Phiên SSH chỉ chạy một tmux client (ô nét đứt). Client nói chuyện với server qua một socket, tức một kênh giữa hai chương trình trên cùng một máy (đường nét đứt).</figcaption>
</figure>

## tmux là gì {#what-tmux-is}

tmux là viết tắt của "terminal multiplexer" (bộ ghép nhiều terminal): qua một terminal trên màn hình, bạn dùng được nhiều terminal. Lệnh `tmux` gồm hai chương trình:

- **tmux server** chạy nền trên máy từ xa. Khi khởi động, nó tự tách khỏi terminal của phiên SSH và không thuộc về terminal nào cả. Vì vậy khi terminal đó đóng, server không nhận tín hiệu gác máy. Server tự tạo các terminal giả riêng và khởi động một shell trong mỗi terminal. Các shell đó, cùng mọi thứ chúng chạy, đều là con của server.
- **tmux client** là thứ chạy trong terminal SSH của bạn khi bạn gõ `tmux`. Nó vẽ ra những gì server gửi tới và chuyển các phím bạn gõ về server. Hai bên tìm thấy nhau qua một file socket trong thư mục `/tmp/tmux-<your uid>/`, trong đó `<your uid>` là mã số người dùng của bạn, con số mà lệnh `id -u` in ra.

Khi kết nối bị ngắt, chỉ client chết. Server, các shell của nó và job huấn luyện của bạn không hề hay biết. Sau đó bạn đăng nhập lại, mở một client mới và gắn (attach) nó vào đúng server cũ: màn hình y nguyên như lúc bạn rời đi, kể cả những gì được in ra trong lúc bạn vắng mặt.

Những thứ mà một tmux server quản lý được tổ chức thành ba cấp:

- **Session** (phiên làm việc) là một không gian làm việc có tên, thường mỗi dự án một session. Tên do bạn đặt, chẳng hạn `vit` cho một dự án huấn luyện [[Vision Transformer|ViT]] hay `paper-figs` cho các hình của một bài báo. Bạn gắn vào (attach) và tách ra (detach) khỏi các session.
- Mỗi session có nhiều **window** (cửa sổ), giống các tab của trình duyệt, được liệt kê trên thanh trạng thái ở dưới cùng. Bạn có thể dùng một window cho trình soạn thảo, một cho huấn luyện và một để theo dõi GPU.
- Mỗi window được chia thành nhiều **pane** (ô), tức nhiều terminal hiện cạnh nhau.

Hình 2 cho thấy chúng trông như thế nào trong một terminal.

<figure class="nb-fig">
<img src="/assets/img/notebook/tmux-window-with-panes.png" alt="Ảnh chụp một cửa sổ terminal đang chạy tmux. Cửa sổ được chia thành ba pane: nửa trên chạy trình soạn thảo Emacs, pane dưới bên trái là một dấu nhắc shell trống, pane dưới bên phải hiện phần đầu trang hướng dẫn (manual) của tmux. Thanh trạng thái màu xanh lá ở dưới cùng hiện [0] và 0:emacs-26.3* ở bên trái, tên máy, giờ và ngày ở bên phải." width="640" loading="lazy">
<figcaption>Hình 2. Một window của tmux chia thành ba pane: trình soạn thảo ở trên, một shell ở dưới bên trái và một trang hướng dẫn ở dưới bên phải; mỗi pane là một terminal riêng chạy dưới tmux server. Thanh trạng thái ở dưới cùng hiện tên session trong ngoặc vuông ([0]), tiếp theo là danh sách window, trong đó dấu sao đánh dấu window hiện tại (0:emacs-26.3), và bên phải là tên máy và giờ.
<span class="nb-credit">Nguồn: tài liệu của dự án tmux, <a href="https://github.com/tmux/tmux/wiki/Getting-Started">tmux wiki: Getting Started</a>.</span></figcaption>
</figure>

`screen` là một chương trình cũ hơn, dựa trên cùng ý tưởng. Nếu server chỉ có screen: `screen -S name` để khởi động, Ctrl-a rồi d để tách ra, `screen -r name` để gắn lại. Phần còn lại của bài đều dùng tmux.

## Tạo, tách và gắn lại session {#starting-detaching-and-attaching-sessions}

Hãy thử ngay trên một server. Nếu chưa có tmux, hãy nhờ quản trị viên cài, còn trên máy Ubuntu của riêng bạn thì chạy `sudo apt install tmux`. Vòng lặp ở dòng thứ hai đóng vai một job huấn luyện: nó in `step 1`, `step 2` và cứ thế đến 1000, mỗi giây một dòng, nên chạy khoảng 17 phút.

```bash
tmux new -s vit          # session mới tên "vit"; một thanh trạng thái màu xanh lá hiện ở dưới cùng
for i in $(seq 1000); do echo "step $i"; sleep 1; done   # đóng vai một job huấn luyện
```

Giờ bấm **Ctrl-b**, thả ra, rồi bấm **d**. Bạn quay về shell bình thường; tmux in ra `[detached (from session vit)]`. Bộ đếm vẫn đang chạy.

```bash
tmux ls                  # liệt kê các session: "vit: 1 windows (created ...)"
tmux attach -t vit       # gắn lại; bộ đếm đã chạy thêm
tmux new -A -s vit       # gắn vào "vit" nếu đã có, nếu chưa thì tạo mới (tiện trong script và alias)
tmux kill-session -t vit # kết thúc session và mọi thứ đang chạy trong đó
```

Đóng kết nối SSH trong lúc đang gắn vào session (hoặc tắt hẳn cửa sổ terminal), đăng nhập lại, rồi `tmux attach -t vit`: bộ đếm vẫn chạy. Đây là lý do chính để dùng tmux.

<figure class="nb-fig">
<div class="nb-widget" data-widget="terminal" data-config='{"host":"laptop","files":{"~/.ssh/id_ed25519":"-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQAAAAAAAAABAAAAMwAAAAtzc2gtZW\n-----END OPENSSH PRIVATE KEY-----\n","~/.ssh/id_ed25519.pub":"ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIK7v2mQ9xLr4TfWb8nYc3DpHs6EaZu1gJo5NkVqRw0Ti alice@laptop\n","~/.ssh/known_hosts":"gpu01 ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIHq8w1Zr2b5nQ0k9pVtY3cUe7LxJm4sFhD6oRaGiN2Bw\n"},"remote_files":{"~/.ssh/authorized_keys":"ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIK7v2mQ9xLr4TfWb8nYc3DpHs6EaZu1gJo5NkVqRw0Ti alice@laptop\n"},"tasks":[{"prompt":"Đăng nhập vào gpu01 và chạy huấn luyện trực tiếp, không dùng tmux.","hint":"ssh gpu01, rồi cd projects/vit và python train.py","check":{"type":"job_running","in_tmux":false}},{"prompt":"Trong lúc job đang chạy, hãy đóng kết nối (như khi laptop chuyển sang chế độ ngủ).","hint":"gõ exit trong lúc các dòng epoch đang được in ra","check":[{"type":"host","value":"laptop"},{"type":"job_running","value":false}]},{"prompt":"Đăng nhập lại. train.py của bạn còn chạy không?","hint":"ssh gpu01, rồi ps aux | grep train.py (chỉ còn lại các job của bob)","check":[{"type":"host","value":"gpu01"},{"type":"command_matches","regex":"^\\s*ps\\b"}]},{"prompt":"Tạo một session tmux tên train và chạy huấn luyện bên trong nó.","hint":"tmux new -s train, rồi cd projects/vit và python train.py","check":[{"type":"tmux","name":"train"},{"type":"job_running","in_tmux":true}]},{"prompt":"Tách ra bằng Ctrl-b rồi d, sau đó liệt kê các session.","hint":"bấm Ctrl-b, thả ra, bấm d; rồi tmux ls","check":[{"type":"tmux","name":"train","attached":false},{"type":"command_matches","regex":"^\\s*tmux\\s+(ls|list-sessions)\\s*$"}]},{"prompt":"Đăng xuất khỏi gpu01, đăng nhập lại và gắn lại vào session: job huấn luyện vẫn chạy tiếp.","hint":"exit, ssh gpu01, rồi tmux attach -t train","check":[{"type":"tmux","name":"train","attached":true},{"type":"command_matches","regex":"^\\s*tmux\\s+(a|at|attach|attach-session)\\b"}]}]}'></div>
<figcaption>Thử xem: một laptop và một GPU server mô phỏng. Khóa SSH đã được cài sẵn, nên ssh gpu01 sẽ vào thẳng. Hãy xem một job chết theo kết nối, rồi xem nó sống sót khi chạy trong tmux. Cứ vài giây lại có một dòng epoch mới; Ctrl-C để dừng job.</figcaption>
</figure>

## Phím prefix và các lệnh cần biết {#the-prefix-key-and-the-commands-you-need}

Mọi lệnh bàn phím của tmux đều bắt đầu bằng **prefix** (phím tiền tố), mặc định là Ctrl-b: bấm Ctrl-b, thả cả hai phím ra, rồi bấm phím lệnh. Prefix tồn tại để tmux dùng chung bàn phím với các chương trình chạy bên trong nó; phím nào bạn gõ mà không có prefix đi trước thì đi tới chương trình trong pane đang được chọn, tức pane có con trỏ.

Window:

- `Ctrl-b c`: tạo window mới.
- `Ctrl-b n` và `Ctrl-b p`: sang window kế tiếp và window trước; `Ctrl-b 0` đến `Ctrl-b 9` nhảy tới window theo số.
- `Ctrl-b ,`: đổi tên window hiện tại (đặt tên như `train`, `gpu`, `edit`).
- `Ctrl-b w`: một cây tương tác gồm mọi session và window; chọn bằng các phím mũi tên và Enter.

Pane:

- `Ctrl-b %`: chia trái và phải. `Ctrl-b "`: chia trên và dưới.
- `Ctrl-b` rồi một phím mũi tên: chuyển sang pane theo hướng đó.
- `Ctrl-b z`: phóng to pane hiện tại ra toàn window và thu nhỏ lại (tiện khi đọc một traceback dài, tức bản báo lỗi của Python).
- `Ctrl-b x`: đóng pane hiện tại (tmux sẽ hỏi xác nhận; thao tác này kill luôn những gì đang chạy trong pane).

Session và trợ giúp:

- `Ctrl-b d`: tách ra (detach). `Ctrl-b s`: chọn session. `Ctrl-b $`: đổi tên session.
- `Ctrl-b ?`: liệt kê mọi tổ hợp phím (bấm q để thoát).
- `Ctrl-b :` mở dấu nhắc để gõ bất kỳ lệnh tmux nào, ví dụ `kill-window`, lệnh đóng window hiện tại cùng mọi thứ trong đó.

Để đóng một pane theo cách thông thường, hãy thoát shell của nó (`exit` hoặc Ctrl-d). Khi pane cuối cùng của window cuối cùng đóng lại, session kết thúc.

## Lịch sử cuộn và copy mode {#scrollback-and-copy-mode}

Thanh cuộn của terminal không dùng được bên trong tmux. Terminal trên laptop chỉ nhận hình ảnh hiện tại của màn hình do tmux vẽ, chứ không nhận những dòng đã trôi đi. tmux tự giữ các dòng đó, mỗi pane một lịch sử riêng, và bạn xem lại chúng trong **copy mode** (chế độ sao chép):

- `Ctrl-b [` vào copy mode. Cuộn bằng các phím mũi tên, Page Up và Page Down. Bấm q để thoát.
- Ở đây tmux dùng được cùng bộ phím với trình soạn thảo Vim ([[Vim]]), nếu bạn bật tùy chọn này trong [file cấu hình ở dưới](#a-minimal-tmuxconf). Khi đó `/` tìm xuôi, `?` tìm ngược, `n` lặp lại lần tìm; `g` và `G` nhảy lên đầu và xuống cuối lịch sử. Space bắt đầu vùng chọn, Enter sao chép vùng chọn. Bản sao được lưu bên trong tmux chứ không phải trong clipboard của laptop, và `Ctrl-b ]` dán nó vào một pane.

Tìm kiếm là phần hữu ích nhất: giữa hàng nghìn dòng output huấn luyện, bạn có thể nhảy thẳng tới một `Traceback` hay một `nan` (loss không còn là một con số). tmux còn có chế độ chuột, được bật bằng dòng đầu tiên của file cấu hình ở dưới. Khi đó lăn bánh xe chuột sẽ vào thẳng copy mode. Nếu muốn dùng chuột chọn chữ để chép vào clipboard của laptop trong khi chế độ chuột đang bật, hãy giữ Shift khi kéo (trên iTerm2 của macOS thì giữ Option).

Mặc định mỗi pane chỉ nhớ 2,000 dòng; file cấu hình ở dưới tăng con số này lên 50,000. Để lưu lịch sử của một pane ra file:

```bash
tmux capture-pane -p -S -50000 > pane-history.txt   # -p: in ra stdout, -S -50000: bắt đầu từ 50000 dòng trước
```

## Một file ~/.tmux.conf tối giản {#a-minimal-tmuxconf}

tmux đọc `~/.tmux.conf` khi server khởi động. Cấu hình nhỏ này sửa những mặc định hay gây vướng nhất: không có chuột, lịch sử ngắn và phím Esc chậm.

```bash
# ~/.tmux.conf
set -g mouse on                  # cuộn bằng bánh xe, click để chọn pane, kéo viền để đổi kích thước
set -g history-limit 50000       # số dòng lịch sử cuộn mỗi pane (mặc định 2000)
set -g base-index 1              # đánh số window từ 1, khớp với hàng phím số
setw -g pane-base-index 1        # tương tự cho pane
setw -g mode-keys vi             # phím vi trong copy mode (/ để tìm, Space và Enter để chép)
set -s escape-time 10            # chỉ chờ 10 ms sau phím Esc; trước tmux 3.5 mặc định là 500 ms, khiến Vim có cảm giác bị giật
bind '"' split-window -v -c "#{pane_current_path}"   # pane mới mở ở thư mục hiện tại
bind % split-window -h -c "#{pane_current_path}"
bind r source-file ~/.tmux.conf \; display "config reloaded"   # Ctrl-b r nạp lại file này
```

Cách đọc các lệnh trong file này:

- `set -g` đặt một tùy chọn cho mọi session, `setw -g` cho mọi window, và `set -s` cho cả server.
- `bind` quyết định một phím làm gì sau prefix. Hai dòng `split-window` giữ nguyên các phím quen thuộc và thêm `-c`, thư mục mà pane mới bắt đầu. `-v` đặt pane mới ở dưới pane hiện tại, còn `-h` đặt nó ở bên phải. tmux thay `#{pane_current_path}` bằng thư mục bạn đang đứng.
- Cần `escape-time` vì các phím đặc biệt, như phím mũi tên, được gửi đi dưới dạng một Esc rồi đến vài ký tự nữa. Do đó sau mỗi Esc, tmux chờ một chút xem có ký tự nào theo sau không. Trong Vim bạn bấm chính phím Esc liên tục, và lần nào cũng thấy độ trễ này.
- Ở dòng cuối, `source-file` đọc lại file, `\;` ngăn cách hai lệnh tmux, còn `display` hiện một thông báo ngắn trên thanh trạng thái.

Sau khi sửa, nạp lại cấu hình trong server đang chạy bằng `Ctrl-b :` rồi `source-file ~/.tmux.conf` (hoặc `Ctrl-b r` khi đã có tổ hợp phím đó). Một số người chuyển prefix sang Ctrl-a (`set -g prefix C-a`, `unbind C-b`, `bind C-a send-prefix`); việc này tùy sở thích.

Nếu bạn chạy tmux trên laptop *và* trên server, một tmux sẽ chạy bên trong tmux kia. Tmux bên ngoài, trên laptop, nhận mọi Ctrl-b. Hãy bấm Ctrl-b hai lần để chuyển prefix vào tmux bên trong, trên server.

## Ghi log output bằng tee {#logging-output-with-tee}

tmux giữ cho job sống, nhưng lịch sử cuộn của một pane không phải là log: nó mất khi pane đóng lại và có giới hạn kích thước. Với một lần chạy thật, hãy luôn ghi output ra file nữa. `tee` sao chép dữ liệu đầu vào của nó ra cả màn hình lẫn một file:

```bash
mkdir -p logs
python -u train.py --config configs/vit.yaml 2>&1 | tee -a logs/vit-$(date +%Y%m%d-%H%M).log
```

Hãy đọc từng phần:

- `2>&1` gửi output lỗi (stderr, nơi Python ghi traceback và nhiều thư viện ghi cảnh báo) vào cùng luồng với output bình thường, nhờ vậy thông báo lỗi khi crash cũng nằm trong log. Xem [[Pipes and Text Processing]] để hiểu về file descriptor và chuyển hướng (redirection).
- `tee -a` ghi nối vào cuối file và vẫn in ra pane, nên bạn có thể theo dõi trực tiếp.
- `-u` tắt bộ đệm của Python. Khi stdout là một pipe chứ không phải terminal, Python gom output vào một bộ đệm trong bộ nhớ (8 KiB, và 128 KiB từ Python 3.14) và chỉ ghi ra khi bộ đệm đầy. Lấy một lần chạy cứ 10 giây in một dòng dài 80 ký tự. 8 KiB là 8,192 ký tự, tức khoảng 102 dòng như vậy, nên log sẽ không có gì mới trong khoảng 17 phút. Nếu tiến trình bị kill trong lúc đó, các dòng còn trong bộ đệm sẽ mất. Đặt `export PYTHONUNBUFFERED=1` cũng có tác dụng tương tự.
- `$(date ...)` chèn ngày giờ hiện tại vào tên file, ví dụ `vit-20270102-0930.log`, để mỗi lần chạy có file riêng.

Giờ từ một pane khác hoặc một lần đăng nhập khác, bạn có thể theo dõi job bằng `tail -f logs/vit-*.log`, và có thể tìm trong log bằng grep rất lâu sau khi session đã mất. Nhiều chương trình huấn luyện còn ghi các chỉ số như loss vào một file riêng hoặc vào một tracker, tức công cụ thu thập và vẽ kết quả của nhiều lần chạy. Nhưng thông báo lỗi khi crash thì nằm trong log dạng văn bản, nên hãy giữ cả hai.

Một script cũng có thể chạy job trong một session mới mà không cần gắn vào nó. Trước hết tạo session, rồi để tmux gõ lệnh vào đó bằng `send-keys`. Session ở đây tên là `run-lr3e4` vì lần chạy này dùng learning rate 3e-4, còn `Enter` ở cuối là bấm phím Enter:

```bash
tmux new -d -s run-lr3e4                     # -d: tạo ở trạng thái detached
tmux send-keys -t run-lr3e4 'python -u train.py --lr 3e-4 2>&1 | tee -a logs/lr3e4.log' Enter
```

Cách này tốt hơn `tmux new -d -s name 'python train.py'`, vì với lệnh đó window sẽ đóng ngay khi python thoát, mang theo cả thông báo lỗi. Với `send-keys`, shell vẫn còn và traceback vẫn nằm trên màn hình.

## nohup, tmux hay scheduler? {#nohup-tmux-or-a-scheduler}

Có ba cách để job sống lâu hơn kết nối của bạn, và chúng giải quyết những vấn đề khác nhau.

**nohup** chạy một lệnh với SIGHUP bị bỏ qua, và nếu output đang là terminal thì chuyển hướng nó sang `nohup.out`:

```bash
nohup python -u train.py > logs/run.log 2>&1 &    # & chạy nền; in ra PID
```

Job sống sót qua các lần mất kết nối, nhưng bạn không quay lại với nó được. Bạn có thể đọc file log và dừng job bằng `kill <PID>`, nhưng không thể bấm Ctrl-c hay gõ gì vào nó, chẳng hạn để dùng trình gỡ lỗi (debugger). Như vậy là đủ cho một lệnh không cần nhập gì thêm và bạn không định theo dõi. (`disown` làm việc tương tự cho một job bạn đã chạy bằng `&`; xem [[Processes and Resources]].)

**tmux** sống sót qua các lần mất kết nối và giữ job ở dạng tương tác: bạn có thể theo dõi nó, bấm Ctrl-c, hoặc làm việc trong `pdb`, trình gỡ lỗi của Python, nơi bạn xem được các biến của một chương trình đang dừng. Khi job kết thúc, shell của nó vẫn còn đó, ở đúng thư mục cũ và với các thiết lập cũ. Đây là công cụ đúng cho một máy GPU của lab mà bạn đăng nhập trực tiếp. tmux không sống sót khi máy khởi động lại, và nó không giữ chỗ tài nguyên nào: không có gì ngăn người khác chạy job trên cùng GPU với bạn (xem [[Monitoring GPUs]] để kiểm tra trước).

**Một bộ lập lịch** (scheduler) là chương trình quyết định job nào chạy trên máy nào của cluster, và khi nào. Slurm là một bộ lập lịch được dùng rộng rãi. Bạn giao job cho nó và nói job cần gì, chẳng hạn một GPU trong 10 giờ. Nó dành riêng phần tài nguyên đó cho bạn rồi mới chạy job. Trong thời gian ấy không ai khác được cấp GPU này. Nếu mọi GPU đều bận, job xếp hàng chờ. Output tự động được ghi ra file, và bạn có thể giao một trăm lần chạy cùng lúc. Trên một cluster dùng chung, đây là cách đúng duy nhất. Đừng huấn luyện trong tmux trên login node: mọi người dùng chung máy đó để đăng nhập, soạn thảo và gửi job, và một lần huấn luyện sẽ làm tất cả chậm đi. Xem [[Job Schedulers and Slurm]].

Quy tắc thực tế: tmux cho công việc tương tác và các lần chạy trên máy không có scheduler; scheduler cho mọi thứ trên cluster; nohup cho một lệnh chạy nền khi máy không cài tmux.

Một lưu ý: một số hệ thống được cấu hình (qua thiết lập `KillUserProcesses` của systemd-logind, dịch vụ hệ thống quản lý việc đăng nhập) để kill *mọi* tiến trình của người dùng khi phiên đăng nhập cuối cùng kết thúc, kể cả tmux. Trên Ubuntu, thiết lập này mặc định tắt. Nếu các session tmux của bạn biến mất sau khi đăng xuất dù máy không khởi động lại, hãy hỏi quản trị viên về thiết lập này.

## Mỗi dự án một session {#one-session-per-project}

Dưới đây là một cách bố trí cho một dự án, mỗi loại việc một window. `nvidia-smi` và `nvtop` cho biết các GPU đang bận đến mức nào và được giải thích trong bài [[Monitoring GPUs]].

```bash
tmux new -A -s vit        # mỗi dự án một session; -A gắn lại nếu session đã tồn tại
# window 1 "edit":  vim hoặc một shell trong repository
# window 2 "train": job đang chạy, ghi log bằng tee
# window 3 "gpu":   watch -n 1 nvidia-smi   (hoặc nvtop)
# window 4 "sh":    một shell rảnh cho git, ls, các kiểm tra nhanh
```

Đổi tên từng window bằng `Ctrl-b ,` để thanh trạng thái hiện `1:edit 2:train 3:gpu 4:sh`. Khi đăng nhập, `tmux ls` cho bạn thấy các dự án, và `tmux attach -t vit` đưa bạn về đúng chỗ cũ. Một alias trong `~/.bashrc` như `alias tv='tmux new -A -s vit'` cho phép bạn chỉ cần gõ `tv`.

Hãy dọn dẹp trên máy dùng chung. Một chương trình bị bỏ quên trong session cũ sẽ giữ bộ nhớ GPU chừng nào nó còn chạy, và người khác không dùng được phần bộ nhớ đó. Hay gặp nhất là một tiến trình Python đang dừng trong trình gỡ lỗi và một Jupyter kernel, tức tiến trình Python đứng sau một notebook đang mở. Thỉnh thoảng hãy chạy `tmux ls` và kill những session không còn cần.

## Tóm tắt nhanh {#cheat-sheet}

Đây là các lệnh và phím đã dùng ở trên; "C-b" nghĩa là bấm Ctrl-b, thả ra, rồi bấm phím tiếp theo.

| lệnh hoặc phím | tác dụng |
|---|---|
| `tmux new -s name` | tạo một session mới có tên |
| `tmux new -A -s name` | gắn vào nếu đã có, nếu chưa thì tạo mới |
| `tmux ls` | liệt kê các session |
| `tmux attach -t name` | gắn lại vào một session |
| `tmux kill-session -t name` | kết thúc một session cùng mọi tiến trình trong đó |
| `C-b d` | tách ra (mọi thứ vẫn chạy tiếp) |
| `C-b c`, `C-b n`, `C-b p` | window mới, window kế tiếp, window trước |
| `C-b ,` | đổi tên window |
| `C-b %`, `C-b "` | chia trái phải, chia trên dưới |
| `C-b arrow` | chuyển giữa các pane (arrow là phím mũi tên) |
| `C-b z` | phóng to và thu nhỏ pane |
| `C-b [` | copy mode: cuộn và tìm trong lịch sử, q để thoát |
| `C-b w` | cây các session và window |
| `C-b ?` | liệt kê mọi tổ hợp phím |
| `tmux capture-pane -p -S -50000 > out.txt` | lưu lịch sử của một pane ra file |
| `tee -a run.log` | đặt sau một pipe: hiện output và ghi nối vào log |
| `tmux send-keys -t name 'cmd' Enter` | gõ một lệnh vào một session đang tách |

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Wi-Fi bị rớt trong lúc bạn đang gắn vào session tmux `vit`. Đăng nhập lại xong, bạn gõ gì để quay về session đó?</summary>

`tmux ls` để xem các session, rồi `tmux attach -t vit`. Lệnh `tmux new -A -s vit` làm cả hai việc một lúc: gắn vào `vit` nếu nó đã có, chưa có thì tạo mới.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một lần chạy khởi động bằng `python train.py` ngay trong shell SSH sẽ chết khi mất kết nối, còn cùng lần chạy đó trong tmux thì sống sót. Vì sao?</summary>

Khi kết nối đóng, kernel gửi SIGHUP tới shell đăng nhập, shell chuyển tiếp nó tới mọi job mà nó đã khởi động, và mặc định SIGHUP kết thúc các tiến trình đó. Trong tmux, job là con của tmux server, vốn không có terminal điều khiển nên không bao giờ nhận tín hiệu hang-up; chỉ có tmux client trong phiên SSH là chết (xem [Vì sao job chết khi mất kết nối](#why-your-job-dies-when-the-connection-drops)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn ghi log bằng `python train.py 2>&1 | tee -a run.log`. File log chậm hơn thực tế đến vài phút, và sau khi chương trình crash thì mất mấy dòng cuối. Bạn sửa gì?</summary>

Thêm `-u` (hoặc `export PYTHONUNBUFFERED=1`). Khi stdout là một pipe, Python gom output thành từng khối lớn (8 KiB, và 128 KiB từ Python 3.14), nên các dòng tới `tee` muộn, và phần còn trong bộ đệm sẽ mất khi tiến trình bị kill.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong `python -u train.py 2>&1 | tee -a run.log`, nếu bỏ `2>&1` thì log sẽ thiếu gì?</summary>

Mọi thứ được ghi ra stderr: traceback của Python và phần lớn cảnh báo của các thư viện. Không có `2>&1` thì chỉ stdout đi qua pipe vào `tee`, nên log kết thúc mà không cho biết vì sao lần chạy bị crash.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn khởi động một lần chạy bằng `tmux new -d -s run 'python train.py'`. Lúc sau gắn vào thì session đã biến mất, kèm theo mọi thông báo lỗi. Chuyện gì đã xảy ra, và nên làm thế nào?</summary>

Một session được tạo kèm lệnh sẽ đóng ngay khi lệnh đó kết thúc, mang theo cả output của nó. Hãy tạo session trống rồi gõ lệnh vào shell của nó: `tmux new -d -s run`, rồi `tmux send-keys -t run 'python -u train.py 2>&1 | tee -a logs/run.log' Enter`. Shell vẫn còn đó, và traceback cũng vậy.

</details>

## Tìm hiểu thêm {#learn-more}

- [tmux wiki: Getting Started](https://github.com/tmux/tmux/wiki/Getting-Started): phần giới thiệu chính thức về session, window, pane, copy mode và file cấu hình.
- `man tmux`: tài liệu tham khảo đầy đủ; hãy tìm trong đó "copy mode" và bất kỳ tùy chọn nào trong file cấu hình ở trên.
- [The Missing Semester of Your CS Education](https://missing.csail.mit.edu/): bài giảng "Command-line Environment" trình bày cách tạm dừng và chạy tiếp job, tín hiệu, các terminal multiplexer như tmux, và dotfile, tức những file cấu hình như `~/.tmux.conf` có tên bắt đầu bằng dấu chấm.
- [The Linux Command Line (William Shotts)](https://linuxcommand.org/tlcl.php): chương về tiến trình giải thích tín hiệu, job chạy nền và `kill` qua các ví dụ.
