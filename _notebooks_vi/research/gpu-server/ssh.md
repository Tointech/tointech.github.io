---
title: SSH and Remote Servers
subtitle: "SSH và máy chủ từ xa"
updated: 2027-01-01
order: 1
tags: [gpu-server, ssh]
aliases: [SSH, Port Forwarding, rsync, scp]
---
> **Vì sao quan trọng?** GPU bạn dùng để huấn luyện gần như không bao giờ nằm dưới gầm bàn của bạn. Mọi thao tác với chúng, từ gõ một lệnh, mở Jupyter đến chép một tập dữ liệu, đều đi qua một kết nối được mã hóa: SSH. Thiết lập cẩn thận một lần (dùng key thay cho mật khẩu, một file config với tên máy ngắn gọn, nhảy qua gateway, một đường hầm cho Jupyter và TensorBoard, rsync để chép file) thì server ở xa sẽ dùng thuận tay như máy mình. Thiết lập ẩu thì bạn sẽ gõ mật khẩu hai mươi lần mỗi ngày và mất việc đang làm mỗi khi rớt kết nối.

**Cần biết trước:** [[The Shell and the Filesystem]] · [[Users, Permissions and Scripts]] · [[Processes and Resources]]<br>**Đọc tiếp:** [[tmux and Long-Running Jobs]] · [[Monitoring GPUs]] · [[CUDA, Drivers and Python Environments]] · [[Job Schedulers and Slurm]]
{: .nb-path}

## SSH thực chất là gì {#what-ssh-actually-is}

Khi bạn gõ `ssh alice@gpu-server`, có hai chương trình nói chuyện với nhau. Trên laptop, **client** `ssh` mở một kết nối TCP tới cổng 22 của server. (*Cổng*, port, là con số cho một máy biết kết nối mạng này dành cho chương trình nào của nó.) Trên server, một chương trình chạy thường trực, gọi là **daemon** `sshd`, đang lắng nghe ở cổng đó. Hai bên thỏa thuận một khóa mã hóa mới (trao đổi khóa Diffie-Hellman: cả hai cùng tính ra một bí mật chung mà không bao giờ phải gửi nó đi), và từ đó mọi byte qua lại đều được mã hóa và được kiểm tra xem có bị sửa trên đường đi hay không.

Trước khi làm được gì có ích, phải trả lời xong hai câu hỏi:

1. **Đây có đúng là server mình muốn vào không?** Server chứng minh danh tính bằng *host key* của nó. Lần đầu kết nối, client của bạn chưa từng thấy key này nên sẽ hỏi:

   ```text
   The authenticity of host 'gpu-server (10.0.0.5)' can't be established.
   ED25519 key fingerprint is SHA256:3f9k...
   Are you sure you want to continue connecting (yes/no/[fingerprint])?
   ```

   Trả lời `yes` thì key được lưu vào `~/.ssh/known_hosts`. Mọi lần kết nối sau, client sẽ đối chiếu server với key đã lưu này. Cách làm này gọi là "tin ở lần dùng đầu" (trust on first use): nếu quản trị viên có công bố fingerprint, hãy so sánh cho chắc.

2. **Bạn có được phép vào không?** Bạn chứng minh mình là ai bằng mật khẩu, hoặc tốt hơn nhiều, bằng một **cặp key** (key pair).

Khi cả hai việc đã xong, `sshd` khởi động một tiến trình (process) cho phiên làm việc của bạn trên server: đó là login shell của bạn (thường là bash), gắn với một *pseudo-terminal*, tức một thiết bị terminal giả mà `sshd` nối vào kênh mã hóa. Những gì bạn gõ được gửi tới shell đó; những gì chương trình in ra được gửi ngược về. Shell này là tiến trình con của `sshd`. Chi tiết này sẽ rất quan trọng trong bài [[tmux and Long-Running Jobs]]: khi kết nối đứt, shell và mọi thứ được khởi động từ nó đều nhận lệnh "ngắt máy" (hang up).

Cùng một kênh mã hóa đó có thể chở nhiều thứ hơn một terminal: chép file (scp, rsync, sftp), chuyển tiếp cổng mạng (mở Jupyter trên trình duyệt của laptop), và server từ xa của VS Code. Bên dưới, tất cả đều là cùng một kết nối SSH.

## Dùng key thay cho mật khẩu {#keys-instead-of-passwords}

### Xác thực bằng key hoạt động thế nào {#how-key-authentication-works}

Mục tiêu là chứng minh bạn là ai mà không phải gửi bí mật nào qua mạng. Một cặp key làm được điều đó. Nó gồm hai file:

- **Private key** (khóa riêng) nằm trên laptop của bạn và không bao giờ rời khỏi đó.
- **Public key** (khóa công khai) thì cho ai xem cũng được. Bạn đặt nó lên server, trong file `~/.ssh/authorized_keys`.

Khi bạn kết nối, chúng được dùng như sau:

1. Bước trao đổi khóa cho cả hai bên một mã định danh chỉ thuộc về kết nối này.
2. Client của bạn dùng private key để ký lên mã đó rồi gửi chữ ký đi.
3. Server kiểm tra chữ ký bằng public key. Chỉ người giữ private key mới tạo được chữ ký hợp lệ.

Bản thân private key không bao giờ bị gửi đi. Vì vậy key an toàn hơn mật khẩu (nghe lén mạng cũng không lấy được gì, cũng không có gì để đoán). Key còn tiện hơn (không phải gõ gì cả).

### Tạo key và cài lên server {#making-a-key-and-installing-it}

Chạy các lệnh sau trên **laptop**, không phải trên server:

```bash
ssh-keygen -t ed25519 -C "alice laptop"      # tạo cặp key; ed25519 là loại mặc định hiện nay
ls -l ~/.ssh/                                # id_ed25519 (private) và id_ed25519.pub (public)
ssh-copy-id -i ~/.ssh/id_ed25519.pub alice@gpu-server   # thêm public key vào authorized_keys của server
ssh alice@gpu-server                         # giờ sẽ đăng nhập được mà không cần mật khẩu tài khoản
```

`ssh-keygen` sẽ hỏi một **passphrase**. Hãy đặt passphrase. Nó mã hóa file private key, nên lỡ bản sao lưu laptop bị đánh cắp thì kẻ trộm cũng không vào được mọi server bạn dùng. Phần chữ sau `-C` chỉ là ghi chú, giúp bạn nhận ra key này về sau khi xem `authorized_keys`.

Nếu máy không có `ssh-copy-id` (Windows, macOS đời cũ), hãy làm bằng tay: chép dòng duy nhất trong `id_ed25519.pub` rồi nối nó vào cuối `~/.ssh/authorized_keys` trên server.

Thói quen thường gặp là mỗi laptop một key. Nếu mất một laptop, bạn chỉ cần xóa đúng dòng đó trong `authorized_keys` trên từng server, còn các máy khác vẫn dùng bình thường.

### SSH agent {#the-ssh-agent}

Nếu lần kết nối nào cũng phải gõ passphrase thì rất phiền. **ssh-agent** là một chương trình nhỏ chạy nền, giữ key đã giải mã trong bộ nhớ suốt phiên làm việc và thay bạn tạo các chữ ký đó.

```bash
eval "$(ssh-agent -s)"        # khởi động một agent (đa số máy desktop đã có sẵn; lệnh này dành cho shell trần)
ssh-add ~/.ssh/id_ed25519     # mở khóa key một lần; sẽ hỏi passphrase
ssh-add -l                    # liệt kê các key agent đang giữ
```

Ở dòng đầu, `ssh-agent -s` khởi động agent và in ra các thiết lập mà chương trình khác cần để tìm thấy nó. `eval` áp dụng các thiết lập này cho shell hiện tại, nhờ đó `ssh-add` và `ssh` liên lạc được với agent.

Trên macOS, agent của hệ thống có thể nhớ passphrase trong keychain (`ssh-add --apple-use-keychain ~/.ssh/id_ed25519` trên macOS đời mới, cộng thêm `UseKeychain yes` trong file config ở phần dưới).

Ngoài ra còn có **agent forwarding** (`ssh -A`), cho phép server dùng agent trên laptop của bạn, chẳng hạn để `git pull` từ GitHub trên server bằng key của laptop. Cách này tiện nhưng rủi ro trên máy dùng chung: bất kỳ ai có quyền root trên server đó đều dùng được agent bạn chuyển tiếp sang, chừng nào bạn còn đang kết nối. Để nhảy giữa các server, hãy ưu tiên `ProxyJump` (ở dưới); còn với Git, nếu được thì dùng một deploy key riêng đặt trên server.

### Quyền truy cập mà sshd đòi hỏi {#permissions-that-sshd-insists-on}

`sshd` từ chối những key mà người dùng khác có thể sửa file, vì như thế người khác có thể chèn key của họ vào tài khoản của bạn. Thiết lập an toàn trên server (và cho private key trên laptop) như sau:

```bash
chmod 700 ~/.ssh                    # chỉ bạn vào được thư mục này
chmod 600 ~/.ssh/authorized_keys    # chỉ bạn đọc và ghi được
chmod 600 ~/.ssh/id_ed25519         # private key: chỉ mình bạn (trên laptop)
chmod 644 ~/.ssh/id_ed25519.pub     # public key thì cho đọc cũng được
```

Bản thân thư mục home của bạn cũng không được để nhóm hay người khác ghi vào (`chmod go-w ~`). Ý nghĩa của các con số này được giải thích trong bài [[Users, Permissions and Scripts]].

## File config {#the-config-file}

Lần nào cũng gõ `ssh -p 2222 -i ~/.ssh/id_ed25519 alice@10.0.0.5` thì rất dễ sai. File `~/.ssh/config` trên laptop cho mỗi server một tên ngắn và ghi nhớ các tùy chọn. Mọi công cụ dựa trên SSH (scp, rsync, VS Code, git) đều đọc file này.

Trong ví dụ dưới đây, laptop không với tới trực tiếp được hai máy GPU. Nó phải đi qua một máy thứ ba là gateway, và các dòng `ProxyJump` cho biết điều đó ([giải thích ở dưới](#why-proxyjump)).

```bash
# ~/.ssh/config trên laptop
Host gateway
    HostName gateway.example.edu
    User alice

Host gpu01
    # địa chỉ nhìn từ phía gateway
    HostName 10.0.0.5
    User alice
    # kết nối vào gateway trước, rồi nhảy sang gpu01 qua đó
    ProxyJump gateway

Host gpu02
    HostName 10.0.0.6
    User alice
    ProxyJump gateway

Host *
    IdentityFile ~/.ssh/id_ed25519
    # thêm key vào agent ở lần dùng đầu tiên
    AddKeysToAgent yes
    # gửi một tín hiệu keep-alive mỗi 60 s, và bỏ cuộc sau 3 tín hiệu không được trả lời
    ServerAliveInterval 60
    ServerAliveCountMax 3
```

Giờ chỉ cần `ssh gpu01` là xong mọi việc. Có hai quy tắc về file này:

- Với mỗi tùy chọn, **giá trị khớp đầu tiên sẽ thắng**, đọc từ trên xuống. Hãy đặt các khối `Host` cụ thể lên trước và khối bắt-tất-cả `Host *` ở cuối.
- `HostName` là địa chỉ thật; `Host` chỉ là biệt danh bạn đặt.

### Vì sao dùng ProxyJump {#why-proxyjump}

Nhiều phòng lab và cluster chỉ mở một **gateway** duy nhất ra Internet (còn gọi là bastion hay login host); các máy GPU nằm trong một mạng riêng (địa chỉ kiểu `10.0.0.x`) mà laptop của bạn không với tới trực tiếp được. Bạn có thể đăng nhập vào gateway rồi chạy `ssh gpu01` từ đó, nhưng khi ấy private key của bạn phải nằm trên gateway, và mỗi lần chép file phải làm hai bước.

`ProxyJump gateway` (hoặc `ssh -J alice@gateway alice@10.0.0.5` trên dòng lệnh) chỉ nhờ gateway chuyển tiếp một luồng TCP thô tới `gpu01`. Sau đó laptop của bạn mở một phiên SSH thứ hai, mã hóa từ đầu đến cuối, tới `gpu01` *đi xuyên qua* luồng đó. Gateway không bao giờ thấy key của bạn hay đọc được dữ liệu bạn gửi, và `scp file gpu01:` chạy được chỉ trong một bước.

### Dùng lại một kết nối (tùy chọn) {#reusing-one-connection-optional}

Nếu gateway đòi mã dùng một lần (đăng nhập hai lớp), thì mỗi terminal mới, mỗi lần scp hay rsync lại bị hỏi mã. Chia sẻ kết nối cho phép các phiên sau đi nhờ trên phiên đầu tiên:

```bash
# thêm vào trong "Host gateway" (hoặc Host *)
    ControlMaster auto
    # mỗi user@host:port một file socket
    ControlPath ~/.ssh/cm-%r@%h:%p
    # giữ kết nối chính thêm 10 phút sau khi phiên cuối đóng
    ControlPersist 10m
```

`ControlMaster auto` biến phiên đầu tiên thành phiên chính. Các phiên sau tìm thấy nó qua file socket ghi ở `ControlPath` và dùng lại kết nối của nó, nên không phải đăng nhập lại. Trong tên file, `%r` là người dùng, `%h` là host và `%p` là cổng.

## Chuyển tiếp cổng cho Jupyter và TensorBoard {#port-forwarding-for-jupyter-and-tensorboard}

Jupyter trên server lắng nghe ở một **cổng** (port) mạng (mặc định là 8888), và thường chỉ trên địa chỉ loopback `localhost` của chính server, nên từ bên ngoài không thấy được. Mở cổng đó ra mạng thì chẳng khác nào cho mọi người trong mạng một dịch vụ chạy code tùy ý. Thay vào đó, SSH có thể chở cổng này đi qua kết nối đã mã hóa.

<figure class="nb-fig">
<svg viewBox="0 0 640 250" width="640" role="img" aria-label="SSH từ laptop qua gateway tới server GPU, với một local port forward chở lưu lượng của trình duyệt tới Jupyter">
<defs><marker id="ssh-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path class="f1" d="M0,0 L10,5 L0,10 Z"/></marker></defs>
<rect class="fm" x="20" y="40" width="170" height="100" rx="6"/>
<rect class="c1" x="20" y="40" width="170" height="100" rx="6"/>
<text class="tb tc" x="105" y="62">laptop</text>
<text class="ts tc" x="105" y="84">trình duyệt mở</text>
<text class="ts tc" x="105" y="100">localhost:8888</text>
<text class="ts tc" x="105" y="124">ssh client</text>
<rect class="fm" x="245" y="40" width="150" height="100" rx="6"/>
<rect class="cm" x="245" y="40" width="150" height="100" rx="6"/>
<text class="tb tc" x="320" y="62">gateway</text>
<text class="ts tc" x="320" y="84">địa chỉ công khai</text>
<text class="ts tc" x="320" y="100">chỉ chuyển tiếp</text>
<text class="ts tc" x="320" y="116">một luồng TCP</text>
<rect class="fm" x="450" y="40" width="170" height="100" rx="6"/>
<rect class="c3" x="450" y="40" width="170" height="100" rx="6"/>
<text class="tb tc" x="535" y="62">gpu01 (10.0.0.5)</text>
<text class="ts tc" x="535" y="84">sshd</text>
<text class="ts tc" x="535" y="100">jupyter lab trên</text>
<text class="ts tc" x="535" y="116">localhost:8888</text>
<line class="c1 thick" x1="190" y1="90" x2="243" y2="90" marker-end="url(#ssh-arrow)"/>
<line class="c1 thick" x1="395" y1="90" x2="448" y2="90" marker-end="url(#ssh-arrow)"/>
<text class="ts tc" x="217" y="32">cổng 22</text>
<text class="ts tc" x="422" y="32">cổng 22</text>
<path class="c2 thick dash" d="M105,140 L105,180 L535,180 L535,140"/>
<text class="t tc" x="320" y="200">ssh -L 8888:localhost:8888 gpu01</text>
<text class="ts tc" x="320" y="220">yêu cầu của trình duyệt đi bên trong phiên đã mã hóa</text>
<text class="ts tc" x="320" y="236">và ra ở gpu01, nơi “localhost” chính là gpu01</text>
</svg>
<figcaption>Hình 1. ProxyJump nhảy qua gateway bằng một phiên duy nhất được mã hóa từ đầu đến cuối; một local port forward (màu cam) chở lưu lượng của cổng 8888 trên laptop tới cổng 8888 trên server GPU.</figcaption>
</figure>

### Chuyển tiếp cục bộ với -L {#local-forwarding-with--l}

Cú pháp là `-L local_port:target_host:target_port`. Hai số cổng có thể khác nhau, và khi đó dễ thấy từng phần làm gì hơn. Giả sử Jupyter lắng nghe ở cổng 8888 của `gpu01`, và trên laptop bạn chạy `ssh -L 8899:localhost:8888 gpu01`:

1. `ssh` lắng nghe ở cổng 8899 của laptop.
2. Bạn mở `http://localhost:8899` trong trình duyệt. Ở đây `localhost` là laptop, nên trình duyệt kết nối tới `ssh`.
3. `ssh` chở lưu lượng của trình duyệt qua kết nối mã hóa tới `gpu01`.
4. Trên `gpu01`, `sshd` kết nối tới `localhost:8888`. Địa chỉ đích được phân giải trên server, nên `localhost` này chính là `gpu01`, và lưu lượng tới được Jupyter.

Phần lớn trường hợp, bạn có thể dùng cùng một số ở cả hai phía:

```bash
# trên gpu01 (trong tmux để không bị mất khi rớt kết nối)
jupyter lab --no-browser --port 8888        # in ra một URL có ?token=...

# trên laptop, ở terminal thứ hai
ssh -N -L 8888:localhost:8888 gpu01         # -N: không mở shell từ xa, chỉ có đường hầm
# giờ mở http://localhost:8888 trên trình duyệt của laptop và dán token vào
```

TensorBoard cũng làm y như vậy, với cổng mặc định 6006:

```bash
tensorboard --logdir runs --port 6006       # trên gpu01
ssh -N -L 6006:localhost:6006 gpu01         # trên laptop; mở http://localhost:6006
```

Bạn có thể ghi các forward vào file config để lần nào `ssh gpu01` cũng tự mở chúng:

```bash
Host gpu01
    LocalForward 8888 localhost:8888
    LocalForward 6006 localhost:6006
```

Các lỗi thường gặp:

- `bind [127.0.0.1]:8888: Address already in use` nghĩa là trên laptop đã có thứ khác dùng cổng 8888 (thường là một Jupyter chạy cục bộ hoặc một đường hầm cũ). Hãy chọn cổng cục bộ khác: `-L 8899:localhost:8888`, rồi mở `localhost:8899`.
- Trên server dùng chung, Jupyter của người khác có thể đã chiếm 8888, nên Jupyter của bạn chạy ở 8889 (Jupyter có in ra cổng nó chọn). Hãy chuyển tiếp đúng cổng được in ra. Tự chọn một số cổng riêng (chẳng hạn 8800 cộng một số của riêng bạn) sẽ tránh được đụng độ.
- Trên cluster, job chạy ở một compute node, ví dụ `gpu07`, mà chỉ login node mới với tới được. Có hai cách để tới đó:
  1. Nếu bạn được phép SSH vào node đang chạy job của mình (nhiều cluster cho phép), hãy nhảy qua login node: `ssh -N -J login -L 8888:localhost:8888 alice@gpu07`.
  2. Nếu không, hãy để login node kết nối tới compute node: `ssh -N -L 8888:gpu07:8888 login`. Lúc này đích là một máy khác, và tên `gpu07` do login node phân giải. Cách này báo lỗi "Connection refused" khi Jupyter chỉ lắng nghe trên `localhost`, nên hãy khởi động Jupyter với `--ip=0.0.0.0` để nó nhận kết nối từ các máy khác. Khi đó người dùng khác trên cluster cũng với tới được cổng này, và chỉ có token bảo vệ nó.

Ngoài ra còn có **chuyển tiếp ngược** (remote forwarding, `-R`), là hình ảnh phản chiếu: một cổng trên server được chở ngược về laptop của bạn. Với công việc ML, bạn hiếm khi cần đến nó.

<figure class="nb-fig">
<div class="nb-widget" data-widget="terminal" data-config='{"host":"laptop","tasks":[{"prompt":"Bạn đang ở trên laptop. Hãy tạo một cặp key ed25519.","hint":"ssh-keygen -t ed25519 (rồi ls -l ~/.ssh để thấy cả hai file)","check":{"type":"exists","path":"~/.ssh/id_ed25519.pub","kind":"file","host":"laptop"}},{"prompt":"Cài public key lên gpu01 cho người dùng alice.","hint":"ssh-copy-id alice@gpu01, và trả lời yes khi ssh hỏi về host key","check":{"type":"file_contains","path":"~/.ssh/authorized_keys","text":"ssh-ed25519","host":"gpu01"}},{"prompt":"Đăng nhập vào gpu01 và kiểm tra xem bạn đang ở máy nào.","hint":"ssh alice@gpu01, rồi hostname","check":[{"type":"host","value":"gpu01"},{"type":"command_matches","regex":"^\\s*hostname\\s*$"}]},{"prompt":"Đăng xuất và quay về laptop.","hint":"exit (hoặc Ctrl-D trên một dòng trống)","check":[{"type":"host","value":"laptop"},{"type":"command_matches","regex":"^\\s*(exit|logout)\\s*$"}]},{"prompt":"Thêm một khối Host tên gpu vào ~/.ssh/config (HostName gpu01, User alice), rồi đăng nhập chỉ bằng ssh gpu.","hint":"printf \"Host gpu\\n    HostName gpu01\\n    User alice\\n\" >> ~/.ssh/config, rồi ssh gpu (hoặc viết file bằng vim ~/.ssh/config)","check":[{"type":"host","value":"gpu01"},{"type":"command_matches","regex":"^\\s*ssh\\s+gpu\\s*$"}]},{"prompt":"Quay lại laptop, mở một đường hầm cho Jupyter: cổng cục bộ 8888 tới cổng 8888 trên gpu01.","hint":"exit, rồi ssh -N -L 8888:localhost:8888 gpu (Ctrl-C để đóng đường hầm)","check":{"type":"forward","port":8888}}]}'></div>
<figcaption>Thử xem: một laptop và một server GPU mô phỏng, phía sau không có mạng thật. Hãy tạo key, cài key, đăng nhập, đặt tên ngắn cho server trong ~/.ssh/config và chuyển tiếp một cổng. Gõ help để xem các lệnh; scp và rsync cũng dùng được.</figcaption>
</figure>

## Chép file {#copying-files}

### scp cho những lần chép lẻ {#scp-for-one-off-copies}

`scp` chép file qua SSH với cú pháp giống `cp`. Dấu hai chấm đánh dấu đường dẫn ở máy xa; đường dẫn sau dấu hai chấm nếu không bắt đầu bằng `/` thì tính từ thư mục home của bạn trên máy xa.

```bash
scp results.csv gpu01:~/project/          # laptop -> server
scp gpu01:~/project/plots/loss.png .      # server -> thư mục hiện tại trên laptop
scp -r configs/ gpu01:~/project/          # -r chép cả thư mục, đệ quy
```

### rsync cho mọi thứ lớn hơn {#rsync-for-anything-bigger}

`rsync` là công cụ nên dùng mặc định. Nó so sánh nguồn và đích rồi chỉ gửi phần khác nhau: file có cùng kích thước và thời điểm sửa đổi thì bỏ qua, file đã thay đổi có thể chỉ gửi phần chênh lệch. Nếu một lần chép 50 GB chết ở 80%, chạy lại đúng lệnh đó sẽ chép tiếp chứ không làm lại từ đầu.

```bash
rsync -avP data/ gpu01:~/project/data/        # chép nội dung của data/ vào project/data/
rsync -avP --dry-run data/ gpu01:~/project/data/   # -n / --dry-run: cho xem sẽ làm gì, không thay đổi gì
rsync -avP --exclude 'checkpoints/' --exclude '*.pt' ./ gpu01:~/project/   # bỏ qua các file lớn
rsync -avP gpu01:~/project/runs/ ./runs/      # kéo kết quả về
```

Ý nghĩa các cờ: `-a` (archive) chép đệ quy và giữ nguyên quyền, mốc thời gian và symbolic link; `-v` liệt kê các file; `-P` hiện tiến độ và giữ lại các file mới chép dở để lần chạy lại có thể chép tiếp. Thêm `-z` để nén khi đường truyền chậm (nhưng nó tốn CPU vô ích với ảnh hay checkpoint vốn đã được nén).

**Dấu gạch chéo ở cuối rất quan trọng.** `rsync -a data/ dest/` chép *nội dung* của `data` vào `dest`. `rsync -a data dest/` thì tạo ra `dest/data`. Khi phân vân, hãy thêm `--dry-run` để chạy thử trước.

**Chép bình thường cũng có thể ghi đè bản mới hơn.** Nếu bạn đã sửa một file ở cả hai bên, rsync thay bản ở đích bằng bản ở nguồn, kể cả khi bản ở đích mới hơn. Hãy thêm `-u` để bỏ qua những file ở đích mới hơn, hoặc xem trước bằng `--dry-run`.

**`--delete` có thể xóa mất dữ liệu.** Nó xóa những file ở đích mà nguồn không có, biến đích thành bản sao y hệt nguồn. Lỡ đảo ngược nguồn và đích thì nó sẽ xóa kết quả của bạn. Luôn chạy nó với `--dry-run` một lần và đọc kỹ danh sách.

### Mount thư mục ở máy xa bằng sshfs {#mounting-a-remote-directory-with-sshfs}

`sshfs` (cần cài trước; trên macOS cần thêm macFUSE) làm cho một thư mục ở máy xa hiện ra như một thư mục trên máy mình, nhờ đó trình soạn thảo hay trình xem ảnh cục bộ có thể mở file ở máy xa:

```bash
mkdir -p ~/mnt/gpu01
sshfs gpu01:/home/alice/project ~/mnt/gpu01   # mount
fusermount -u ~/mnt/gpu01                     # unmount trên Linux (trên macOS dùng umount)
```

Mỗi lần truy cập file đều thành một lượt đi-về qua mạng, nên cách này ổn khi xem biểu đồ và log, nhưng rất tệ cho dữ liệu huấn luyện hay khi chạy `git status` trên một repository lớn. Đừng bao giờ cho job huấn luyện đọc dữ liệu từ một thư mục mount bằng sshfs.

## VS Code Remote-SSH {#vs-code-remote-ssh}

Extension **Remote-SSH** của VS Code đọc file `~/.ssh/config` của bạn, kết nối tới một máy, cài một VS Code server nhỏ vào `~/.vscode-server` trên máy xa, rồi chạy language server, extension Python và các terminal *ở đó*. Cửa sổ trình soạn thảo trên laptop chỉ là phần hiển thị. Bạn sửa file ở máy xa nhanh như sửa file trên máy mình, còn trình thông dịch Python, linting và debug đều dùng môi trường của server.

<figure class="nb-fig">
<img src="/assets/img/notebook/ssh-vscode-remote-architecture.png" alt="Hai khối. Bên trái, Local OS: VS Code chứa hai khối Theme/UI Extension. Bên phải, Remote Machine / VM: VS Code Server chứa hai khối Workspace Extension, có mũi tên tới Source Code, Terminal Processes, Running Application và Debugger. Một mũi tên ghi SSH Tunnel nối VS Code cục bộ với VS Code Server." width="600" loading="lazy">
<figcaption>Hình 2. Các thành phần của Remote-SSH chạy ở đâu. Chỉ có cửa sổ và các extension thuần giao diện (theme, phím tắt) ở lại trên laptop; VS Code server, các extension của workspace (Python, linter, debugger), các file, các terminal và chương trình đang chạy đều nằm trên máy xa, được nối tới qua một đường hầm SSH duy nhất.
<span class="nb-credit">Nguồn: Microsoft, <a href="https://code.visualstudio.com/docs/remote/ssh">Remote Development using SSH</a>, tài liệu Visual Studio Code. CC BY 3.0 US.</span></figcaption>
</figure>

Những điều cần biết:

- Nó cần đúng phần thiết lập SSH chạy tốt như ở trên (key, ProxyJump), nên trước hết hãy làm cho `ssh gpu01` chạy được trong terminal. Linux trên server cũng phải đủ mới: từ tháng 3/2025, VS Code server cần glibc 2.28 trở lên (Ubuntu 20.04, RHEL 8 hoặc mới hơn), mà CentOS 7 thì không có.
- VS Code server và các extension của nó chiếm vài trăm MB trong thư mục home, và có thể làm đầy hạn mức (quota) home nhỏ. Chúng cũng để lại các tiến trình chạy trên server; trên login node dùng chung, hãy đóng cửa sổ khi làm xong.
- Terminal của VS Code không phải chỗ an toàn cho một lần huấn luyện kéo dài 3 ngày: nó sẽ kết thúc khi cửa sổ hoặc kết nối bị đóng đủ lâu. Hãy khởi động job dài trong tmux hoặc qua bộ lập lịch, rồi theo dõi chúng từ VS Code.

## Giữ kết nối sống và xử lý lỗi {#keeping-connections-alive-and-recovering-from-errors}

### Kết nối bị rớt {#dropped-connections}

Đổi Wi-Fi, laptop ngủ, hay router NAT quên mất các kết nối đang rảnh đều có thể giết phiên SSH. `ServerAliveInterval 60` trong file config khiến client gửi một tín hiệu keep-alive nhỏ mỗi phút. Nhờ đó router không cắt kết nối đang rảnh, và một kết nối đã chết sẽ bị phát hiện trong khoảng ba phút thay vì treo mãi. Với kết nối thật sự di động (trên tàu, chuyển mạng liên tục), `mosh` là một lựa chọn thay thế (không bắt buộc) chịu được việc đổi địa chỉ IP.

Một phiên bị đơ (mạng đã chết, terminal không phản hồi nữa) có thể được tắt từ phía client bằng chuỗi thoát (escape sequence): nhấn Enter, rồi `~`, rồi `.`. Client sẽ đóng ngay lập tức.

Bất cứ thứ gì đang chạy trong shell đó đều đã nhận tín hiệu hangup. Cách chữa không phải là một kết nối tốt hơn, mà là chạy công việc bên trong tmux: xem bài [[tmux and Long-Running Jobs]].

### Đọc lỗi SSH {#reading-ssh-errors}

Hầu hết vấn đề sẽ rõ ra khi bật chế độ chi tiết: `ssh -v gpu01` in ra từng bước (đã áp dụng config nào, đã đưa ra những key nào, server trả lời gì). Các thông báo thường gặp:

- **`Permission denied (publickey)`**: server không chấp nhận key nào được đưa ra. Hãy kiểm tra public key đã có trong `authorized_keys` của server chưa, quyền truy cập có đúng như trên không, và trong output của `ssh -v` thì file key nào thực sự đã được đưa ra.
- **`WARNING: UNPROTECTED PRIVATE KEY FILE!`**: private key của bạn đang để người khác đọc được; ssh từ chối dùng nó. Sửa bằng `chmod 600 ~/.ssh/id_ed25519`.
- **`WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!`**: host key của server khác với key đã lưu trong `known_hosts`. Thường là do máy vừa được cài lại; hiếm hơn, có ai đó đang chặn bắt kết nối. Hãy nhờ quản trị viên xác nhận, rồi xóa mục cũ bằng `ssh-keygen -R 10.0.0.5` và kết nối lại. Hãy dùng địa chỉ thật của server (giá trị `HostName`), đúng như cảnh báo in ra: `known_hosts` không biết biệt danh `gpu01`. Đừng xóa nguyên cả file `known_hosts`.
- **`Too many authentication failures`**: agent đã đưa ra quá nhiều key và server dừng lại khi chạm giới hạn. Thêm `IdentitiesOnly yes` vào khối config của máy đó để chỉ thử đúng `IdentityFile` đã ghi.
- **`Connection timed out`** so với **`Connection refused`**: timeout nghĩa là không có gì trả lời cả (sai địa chỉ, bị tường lửa chặn, hoặc bạn cần đi qua gateway hay VPN); refused nghĩa là máy có trả lời nhưng không có gì lắng nghe ở cổng đó (sshd không chạy, hoặc dùng cổng khác).
- **`WARNING: connection is not using a post-quantum key exchange algorithm`**: OpenSSH từ bản 10.1 in cảnh báo này khi server không có kiểu trao đổi khóa mới, thường là vì nó chạy OpenSSH cũ hơn 8.9. Bạn vẫn đăng nhập được và kết nối vẫn được mã hóa như trước. Cảnh báo nói về nguy cơ ai đó ghi lại dữ liệu hôm nay để sau này giải mã bằng máy tính lượng tử. Cách sửa là nâng cấp OpenSSH trên server; trong lúc chờ, dòng `WarnWeakCrypto no-pq-kex` trong khối config của máy đó sẽ tắt cảnh báo.

## Tóm tắt nhanh {#cheat-sheet}

Các lệnh dưới đây bao gần hết công việc SSH hằng ngày; tên máy lấy theo file config ở trên.

| lệnh | tác dụng |
|---|---|
| `ssh-keygen -t ed25519` | tạo cặp key (nhớ đặt passphrase) |
| `ssh-copy-id gpu01` | cài public key của bạn lên server |
| `ssh-add ~/.ssh/id_ed25519` | mở khóa key trong agent, mỗi phiên một lần |
| `ssh gpu01` | đăng nhập theo mục trong file config |
| `ssh -J alice@gateway alice@10.0.0.5` | nhảy qua gateway mà không cần file config |
| `ssh -v gpu01` | chế độ chi tiết: xem vì sao đăng nhập thất bại |
| `ssh -N -L 8888:localhost:8888 gpu01` | chỉ mở đường hầm: cổng 8888 ở máy xa tới cổng 8888 trên laptop |
| Enter rồi `~.` | tắt một phiên bị đơ từ phía client |
| `scp file gpu01:~/dir/` | chép một file lên server |
| `rsync -avP src/ gpu01:~/dst/` | chép một thư mục, chép tiếp được khi bị ngắt và chỉ gửi phần thay đổi |
| `rsync -avP --dry-run ...` | xem trước rsync sẽ thay đổi những gì |
| `sshfs gpu01:/path ~/mnt/gpu01` | mount một thư mục ở máy xa vào máy mình |
| `fusermount -u ~/mnt/gpu01` | unmount thư mục đó (Linux) |
| `ssh-keygen -R 10.0.0.5` | quên host key đã thay đổi (sau khi đã xác nhận); dùng `HostName`, không dùng biệt danh |
| `chmod 700 ~/.ssh` | sửa quyền thư mục theo yêu cầu của sshd |
| `ssh gpu01 nvidia-smi` | chạy một lệnh trên máy xa rồi quay về |

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Jupyter đang chạy trên `gpu01` ở cổng 8888. Bạn gõ gì trên laptop để mở `http://localhost:8888` trong trình duyệt là vào được nó?</summary>

`ssh -N -L 8888:localhost:8888 gpu01`. `-L` chuyển cổng 8888 của laptop qua SSH tới `localhost:8888` theo góc nhìn của server, còn `-N` chỉ mở đường hầm, không mở shell trên máy xa (xem [Chuyển tiếp cục bộ với -L](#local-forwarding-with--l)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Khi mở đường hầm đó, máy báo `bind [127.0.0.1]:8888: Address already in use`. Có gì sai, và bạn xoay xở thế nào?</summary>

Trên laptop đã có thứ khác chiếm cổng 8888, thường là một Jupyter chạy cục bộ hoặc một đường hầm cũ. Hãy chọn cổng cục bộ khác, `ssh -N -L 8899:localhost:8888 gpu01`, rồi mở `localhost:8899`; phía server vẫn là 8888.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">`ssh gpu01` trả lời `Permission denied (publickey)`. Bạn chạy gì trước tiên, và tìm điều gì trong kết quả?</summary>

`ssh -v gpu01`. Kết quả chi tiết cho biết khối config nào được áp dụng và những file key nào đã được đưa ra, nên bạn thấy được key đúng có được thử hay không. Sau đó kiểm tra public key của nó đã nằm trong `~/.ssh/authorized_keys` trên server chưa, và quyền của `~/.ssh` có phải 700, của `authorized_keys` có phải 600 không.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">`rsync -a data/ gpu01:~/dst/` và `rsync -a data gpu01:~/dst/` khác nhau thế nào?</summary>

Có dấu gạch chéo ở cuối thì nội dung của `data` được chép vào `dst`; không có thì rsync tạo ra `dst/data`. Khi không chắc, hãy chạy lệnh với `--dry-run` trước và đọc danh sách.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Các máy GPU nằm sau một gateway. Vì sao `ProxyJump` tốt hơn việc đăng nhập vào gateway rồi chạy `ssh` thêm lần nữa từ đó?</summary>

Với `ProxyJump`, gateway chỉ chuyển tiếp một luồng TCP, còn laptop của bạn mở một phiên được mã hóa từ đầu đến cuối tới máy GPU xuyên qua luồng đó. Private key không bao giờ phải nằm trên gateway, gateway không thấy dữ liệu của bạn ở dạng rõ, và `scp` hay `rsync` tới thẳng máy GPU chỉ trong một bước.

</details>

## Tìm hiểu thêm {#learn-more}

- [The Missing Semester of Your CS Education](https://missing.csail.mit.edu/): bài giảng "Command-line Environment" nói về SSH key, file config và chép file, có kèm bài tập.
- [OpenSSH manual pages](https://www.openssh.com/manual.html): tài liệu tra cứu cho `ssh`, `ssh_config` (mọi tùy chọn config ở trên), `ssh-keygen` và `sshd`. Trên máy: `man ssh_config`.
- [VS Code: Remote Development using SSH](https://code.visualstudio.com/docs/remote/ssh): cách thiết lập và xử lý sự cố cho Remote-SSH.
- `man rsync`: các phần nói về dấu gạch chéo ở cuối và về `--delete` đáng đọc qua một lần.
- [The Linux Command Line (William Shotts)](https://linuxcommand.org/tlcl.php): sách miễn phí; chương về mạng giới thiệu ssh, scp và sftp.
