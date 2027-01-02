---
title: SSH and Remote Servers
subtitle: "SSH và máy chủ từ xa"
updated: 2027-01-02
order: 1
tags: [gpu-server, ssh]
aliases: [SSH, Port Forwarding, rsync, scp]
---
> **Vì sao quan trọng?** GPU bạn dùng để huấn luyện gần như không bao giờ nằm dưới gầm bàn của bạn. Chúng nằm ở một phòng khác hay một thành phố khác, trong một **server** (máy chủ), tức một máy tính mà bạn dùng qua mạng. Mọi thao tác với nó, từ gõ một lệnh, mở một notebook đến chép một tập dữ liệu, đều đi qua một kết nối được mã hóa: SSH, viết tắt của "secure shell". Nếu không thiết lập gì, bạn phải gõ mật khẩu cho mỗi terminal mới và mỗi lần chép file, và một lần rớt kết nối có thể làm dừng chương trình đang chạy. Bài này trình bày cách thiết lập để tránh những chuyện đó: đăng nhập không cần mật khẩu, đặt tên ngắn cho server, vào một server không nối trực tiếp ra Internet, mở trên trình duyệt của laptop một trang web đang chạy trên server, và chép file.

**Cần biết trước:** [[The Shell and the Filesystem]] · [[Users, Permissions and Scripts]] · [[Processes and Resources]]<br>**Đọc tiếp:** [[tmux and Long-Running Jobs]] · [[Monitoring GPUs]] · [[CUDA, Drivers and Python Environments]] · [[Job Schedulers and Slurm]]
{: .nb-path}

## SSH thực chất là gì {#what-ssh-actually-is}

Khi gõ `ssh alice@gpu-server`, bạn xin đăng nhập với tên người dùng `alice` vào máy có tên `gpu-server`. Lúc đó có hai chương trình nói chuyện với nhau. Trên laptop, **client** `ssh` mở một kết nối TCP tới cổng 22 của server. (*TCP* là cách thông dụng để hai chương trình trao đổi một dòng byte qua mạng, đúng thứ tự và không mất mát. *Cổng*, port, là con số cho một máy biết kết nối mạng này dành cho chương trình nào của nó; 22 là số dành riêng cho SSH.) Trên server, một chương trình luôn chạy nền, gọi là **daemon** `sshd`, đang chờ kết nối ở cổng đó. Ta nói nó đang *lắng nghe* (listen) ở cổng này.

Trước hết, hai bên thống nhất một khóa mã hóa mới, chỉ dùng cho kết nối này. Họ dùng phép trao đổi khóa Diffie-Hellman, một phương pháp giúp cả hai cùng tính ra một bí mật chung mà không bao giờ phải gửi nó đi. Từ đó mọi byte qua lại đều được mã hóa, và mỗi bên đều phát hiện được nếu có ai sửa dữ liệu trên đường đi.

Trước khi làm được gì có ích, phải trả lời xong hai câu hỏi:

1. **Đây có đúng là server mình muốn vào không?** Server chứng minh danh tính bằng *host key*, một key thuộc về riêng máy này. Lần đầu kết nối, client của bạn chưa từng thấy key này nên sẽ hỏi:

   ```text
   The authenticity of host 'gpu-server (10.0.0.5)' can't be established.
   ED25519 key fingerprint is SHA256:3f9k...
   Are you sure you want to continue connecting (yes/no/[fingerprint])?
   ```

   Ở đây `10.0.0.5` là địa chỉ mạng (địa chỉ IP) của server, `ED25519` là loại key, còn **fingerprint** ("dấu vân tay") là một mã ngắn được tính từ key để con người so sánh được. Trả lời `yes` thì key được lưu vào `~/.ssh/known_hosts`. Mọi lần kết nối sau, client sẽ đối chiếu server với key đã lưu này. Cách làm này gọi là "tin ở lần dùng đầu" (trust on first use), vì ở lần kết nối đầu tiên, ngoài bạn ra không có gì kiểm tra giúp cả. Nếu quản trị viên có công bố fingerprint, hãy so nó với fingerprint trên màn hình trước khi trả lời.

2. **Bạn có được phép vào không?** Bạn chứng minh mình là ai bằng mật khẩu hoặc bằng một **cặp key** (key pair). Cặp key an toàn hơn và đỡ phải gõ (xem phần sau).

Khi cả hai việc đã xong, `sshd` khởi động một tiến trình (process) cho phiên làm việc của bạn trên server: đó là login shell của bạn (thường là bash), gắn với một *pseudo-terminal*, tức một thiết bị terminal giả mà `sshd` nối vào kênh mã hóa. Những gì bạn gõ được gửi tới shell đó; những gì chương trình in ra được gửi ngược về. Shell này là tiến trình con của `sshd`, nghĩa là do `sshd` khởi động. Vì vậy khi kết nối đứt, shell mất terminal và nhận tín hiệu SIGHUP ("hang up", gác máy). Nó chuyển tiếp tín hiệu này cho các chương trình bạn đã chạy từ nó, và mặc định là chúng sẽ dừng. Bài [[tmux and Long-Running Jobs]] chỉ cách tránh điều này.

Một kết nối SSH không chỉ dùng cho terminal. Các chương trình như `scp`, `rsync` và `sftp` chép file qua nó. Nó có thể chở dữ liệu của một cổng khác, nhờ đó trình duyệt trên laptop mở được một trang chạy trên server. Trình soạn thảo VS Code dùng nó để làm việc với file ở máy xa. Cả ba đều được giải thích ở dưới.

## Dùng key thay cho mật khẩu {#keys-instead-of-passwords}

### Xác thực bằng key hoạt động thế nào {#how-key-authentication-works}

Mục tiêu là chứng minh bạn là ai mà không phải gửi bí mật nào qua mạng. Một cặp key làm được điều đó. Nó gồm hai file:

- **Private key** (khóa riêng) nằm trên laptop của bạn và không bao giờ rời khỏi đó.
- **Public key** (khóa công khai) thì cho ai xem cũng được. Bạn đặt nó lên server, trong file `~/.ssh/authorized_keys`.

Khi bạn kết nối, chúng được dùng như sau:

1. Bước trao đổi khóa Diffie-Hellman lúc đầu cho cả hai bên một mã định danh, tức một con số mà mỗi kết nối mỗi khác.
2. Client của bạn *ký* lên mã đó: từ mã định danh và private key, nó tính ra một con số khác, gọi là **chữ ký** (signature), rồi gửi đi.
3. Server kiểm tra chữ ký bằng public key. Chỉ người giữ private key mới tạo được chữ ký vượt qua bước kiểm tra này.

Bản thân private key không bao giờ bị gửi đi. Vì vậy key an toàn hơn mật khẩu. Mật khẩu được gửi tới server ở mỗi lần đăng nhập, nên một server giả có thể thu lấy nó, và mật khẩu ngắn thì có thể bị đoán ra. Còn chữ ký chỉ có giá trị cho một kết nối, và private key quá dài để đoán. Dùng key cũng đỡ phải gõ.

### Tạo key và cài lên server {#making-a-key-and-installing-it}

`ssh-keygen` tạo cặp key, còn `ssh-copy-id` đặt public key lên server. Chạy các lệnh sau trên **laptop**, không phải trên server:

```bash
ssh-keygen -t ed25519 -C "alice laptop"      # tạo cặp key; -t: loại key, hiện nay mặc định là ed25519
ls -l ~/.ssh/                                # id_ed25519 (private) và id_ed25519.pub (public)
ssh-copy-id -i ~/.ssh/id_ed25519.pub alice@gpu-server   # thêm public key vào authorized_keys của server
ssh alice@gpu-server                         # giờ sẽ đăng nhập được mà không cần mật khẩu tài khoản
```

`ssh-copy-id` sẽ hỏi mật khẩu tài khoản của bạn một lần cuối, vì lúc này key chưa có trên server.

`ssh-keygen` sẽ hỏi một **passphrase**, tức mật khẩu của riêng file key. Hãy đặt passphrase. File private key được mã hóa bằng nó, nên nếu có ai lấy cắp file này, chẳng hạn từ bản sao lưu của laptop, họ cũng không dùng nó để vào server của bạn được. Phần chữ sau `-C` chỉ là ghi chú, giúp bạn nhận ra key này về sau khi xem `authorized_keys`.

Nếu máy không có `ssh-copy-id` (Windows, macOS đời cũ), hãy làm bằng tay: chép dòng duy nhất trong `id_ed25519.pub` rồi nối nó vào cuối `~/.ssh/authorized_keys` trên server.

Người ta thường tạo một cặp key riêng trên mỗi máy tính mình dùng. Nếu mất một laptop, bạn xóa dòng chứa public key của nó trong `authorized_keys` trên từng server, và vẫn đăng nhập được từ các máy tính khác của mình.

### SSH agent {#the-ssh-agent}

Khi key có passphrase, lần kết nối nào bạn cũng phải gõ nó. **ssh-agent** giúp bạn khỏi phải làm vậy. Đó là một chương trình nhỏ chạy nền trên laptop. Bạn gõ passphrase một lần, agent giữ key đã giải mã trong bộ nhớ cho đến khi bạn đăng xuất khỏi laptop, và tính chữ ký mỗi khi `ssh` cần.

```bash
eval "$(ssh-agent -s)"        # khởi động một agent (đa số hệ thống desktop đã chạy sẵn; khi đó bỏ qua dòng này)
ssh-add ~/.ssh/id_ed25519     # mở khóa key một lần; sẽ hỏi passphrase
ssh-add -l                    # liệt kê các key agent đang giữ
```

Ở dòng đầu, `ssh-agent -s` khởi động agent và in ra các thiết lập mà chương trình khác cần để tìm thấy nó. `eval` áp dụng các thiết lập này cho shell hiện tại, nhờ đó `ssh-add` và `ssh` liên lạc được với agent.

Trên macOS, agent còn có thể lưu passphrase vào keychain, kho mật khẩu của chính hệ thống, để bạn không phải gõ lại sau khi khởi động lại máy (`ssh-add --apple-use-keychain ~/.ssh/id_ed25519` trên macOS đời mới, cộng thêm `UseKeychain yes` trong file config ở phần dưới).

Ngoài ra còn có **agent forwarding** (`ssh -A`), cho phép server dùng agent trên laptop của bạn. Khi đó bạn có thể chạy `git pull` trên server và đăng nhập GitHub bằng key của laptop. Cách này rủi ro trên máy dùng chung: bất kỳ ai có quyền root (quản trị) trên server đó đều dùng được agent bạn chuyển tiếp sang, tức đăng nhập được vào nơi khác dưới tên bạn, chừng nào bạn còn đang kết nối. Có hai cách an toàn hơn. Để vào một server qua một server khác, hãy dùng `ProxyJump` ([ở dưới](#why-proxyjump)), vốn không cần agent trên máy ở giữa. Với Git, nếu được thì hãy tạo một **deploy key**: một cặp key riêng đặt trên server và chỉ mở được một repository.

### Quyền truy cập mà sshd đòi hỏi {#permissions-that-sshd-insists-on}

`sshd` từ chối những key mà người dùng khác có thể sửa file, vì như thế người khác có thể chèn key của họ vào tài khoản của bạn. Các thiết lập an toàn được liệt kê dưới đây. Ba chữ số lần lượt là quyền của chủ sở hữu, của nhóm và của những người còn lại. Mỗi chữ số là tổng của 4 (đọc), 2 (ghi) và 1 (thực thi; với thư mục là đi vào). Vậy 700 cho bạn mọi quyền và không cho người khác quyền nào.

```bash
chmod 700 ~/.ssh                    # chỉ bạn vào được thư mục này
chmod 600 ~/.ssh/authorized_keys    # chỉ bạn đọc và ghi được
chmod 600 ~/.ssh/id_ed25519         # private key: chỉ mình bạn (trên laptop)
chmod 644 ~/.ssh/id_ed25519.pub     # public key thì cho đọc cũng được
```

Bản thân thư mục home của bạn cũng không được để nhóm hay người khác ghi vào (`chmod go-w ~` bỏ quyền ghi `w` của nhóm `g` và của những người khác `o`). Bài [[Users, Permissions and Scripts]] giải thích đầy đủ các quyền này.

## File config {#the-config-file}

Một lệnh SSH đầy đủ có thể khá dài. Trong `ssh -p 2222 -i ~/.ssh/id_ed25519 alice@10.0.0.5`, `-p 2222` là cổng, cần ghi khi `sshd` không dùng cổng 22 thông thường, `-i` chỉ ra file private key, và `10.0.0.5` là địa chỉ của server. Chỉ cần gõ nhầm một chỗ là lệnh không chạy. File `~/.ssh/config` trên laptop cho mỗi server một tên ngắn và ghi nhớ các tùy chọn. Những công cụ dùng SSH (`scp`, `rsync`, VS Code, `git`) cũng đọc file này, nên tên ngắn dùng được cả ở đó.

Ví dụ dưới đây mô tả ba máy: hai server GPU, ta gọi là `gpu01` và `gpu02`, và một **gateway** (cổng vào của mạng). Laptop không kết nối trực tiếp được tới hai server GPU. Nó phải đi qua gateway, và các dòng `ProxyJump` cho biết điều đó ([giải thích ở dưới](#why-proxyjump)). Các địa chỉ thật thì quản trị viên sẽ cho bạn. Khối cuối, `Host *`, áp dụng cho mọi server, vì `*` khớp với mọi tên.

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
    # private key dùng để đăng nhập
    IdentityFile ~/.ssh/id_ed25519
    # thêm key vào agent ở lần dùng đầu tiên
    AddKeysToAgent yes
    # gửi một tín hiệu keep-alive mỗi 60 s, và bỏ cuộc sau 3 tín hiệu không được trả lời
    ServerAliveInterval 60
    ServerAliveCountMax 3
```

*Keep-alive* là một tin nhắn nhỏ chỉ để cho thấy kết nối vẫn còn hoạt động; [phần về kết nối bị rớt](#dropped-connections) nói vì sao nó có ích.

Giờ chỉ cần gõ `ssh gpu01`: địa chỉ, người dùng, key và đường đi qua gateway đều lấy từ file này. Có hai quy tắc về nó:

- **Giá trị đầu tiên được dùng.** `ssh` đọc từ trên xuống, và với mỗi tùy chọn nó giữ giá trị đầu tiên tìm thấy. Nếu khối `Host *` có dòng `User bob` và nằm trên cùng, bạn sẽ đăng nhập vào `gpu01` với tên `bob`, còn dòng `User alice` ở dưới bị bỏ qua. Vì vậy hãy đặt các khối cho từng server lên trước và `Host *` ở cuối.
- `HostName` là địa chỉ thật; `Host` chỉ là tên ngắn do bạn tự đặt.

### Vì sao dùng ProxyJump {#why-proxyjump}

Ở nhiều lab, từ Internet chỉ vào được đúng một máy là gateway (còn gọi là bastion hay login host). Nhờ vậy chỉ cần bảo vệ một máy trước các cuộc tấn công từ bên ngoài. Các máy GPU nằm trong một mạng riêng, với những địa chỉ như `10.0.0.5` chỉ có tác dụng bên trong mạng đó, nên laptop của bạn không kết nối trực tiếp tới chúng được. Bạn có thể đăng nhập vào gateway rồi chạy `ssh gpu01` từ đó, nhưng khi ấy private key của bạn phải nằm trên gateway, và mỗi lần chép file phải làm hai bước.

`ProxyJump gateway` (hoặc `ssh -J alice@gateway alice@10.0.0.5` trên dòng lệnh) chỉ nhờ gateway mở một kết nối TCP tới `gpu01` và chuyển các byte qua lại. (Trong dạng `-J`, `gateway` cũng là tên ngắn lấy từ file config; không có file đó thì phải viết địa chỉ đầy đủ, ở đây là `gateway.example.edu`.) Sau đó laptop của bạn mở một phiên SSH thứ hai với `gpu01` *đi xuyên qua* kết nối đó. Phiên này được mã hóa trên laptop và chỉ được giải mã trên `gpu01`, gọi là mã hóa **đầu cuối** (end-to-end). Vì vậy gateway chỉ thấy các byte đã mã hóa, private key vẫn nằm trên laptop, và `scp file gpu01:` chép một file tới `gpu01` chỉ trong một bước.

### Dùng lại một kết nối (tùy chọn) {#reusing-one-connection-optional}

Một số gateway còn đòi mã dùng một lần, chẳng hạn lấy từ một ứng dụng trên điện thoại (đăng nhập hai lớp). Khi đó mỗi terminal mới và mỗi lần chép file đều bị hỏi một mã mới. Để tránh điều này, hãy cho các phiên sau dùng lại kết nối mà phiên đầu tiên đã mở:

```bash
# thêm vào trong "Host gateway" (hoặc Host *)
    ControlMaster auto
    # mỗi user@host:port một file socket
    ControlPath ~/.ssh/cm-%r@%h:%p
    # giữ kết nối chính thêm 10 phút sau khi phiên cuối đóng
    ControlPersist 10m
```

`ControlMaster auto` biến phiên đầu tiên thành *phiên chính* (master), tức phiên sở hữu kết nối. `ControlPath` đặt tên cho một **file socket**, một file đặc biệt để hai chương trình trên cùng một máy trao đổi với nhau. Các phiên sau tìm thấy phiên chính qua file này và gửi dữ liệu qua kết nối của nó, nên không phải đăng nhập lại. Trong tên file, `%r` là người dùng, `%h` là host và `%p` là cổng.

## Chuyển tiếp cổng cho Jupyter và TensorBoard {#port-forwarding-for-jupyter-and-tensorboard}

**Jupyter** là chương trình để viết và chạy code ngay trong một trang web, gọi là notebook. **TensorBoard** hiển thị đường loss và các log khác của những lần huấn luyện, cũng trong một trang web. Khi dùng server GPU, cả hai chạy trên server, nhưng bạn lại muốn xem trang của chúng trong trình duyệt trên laptop.

Jupyter chờ trình duyệt ở một cổng mạng, mặc định là 8888. Thông thường nó chỉ nhận kết nối ở địa chỉ `localhost`. Tên này luôn có nghĩa là "chính máy này", nên chỉ các chương trình trên server mới kết nối được. Mặc định như vậy là hợp lý: ai mở được trang Jupyter và đăng nhập vào đó thì chạy được mọi code dưới tài khoản của bạn. Thay vì mở cổng cho cả mạng, bạn có thể để SSH chở dữ liệu của cổng này qua kết nối đã mã hóa. Cách làm này gọi là **chuyển tiếp cổng** (port forwarding), hay đường hầm SSH (SSH tunnel).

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
<figcaption>Hình 1. Hai mũi tên ở trên là phiên SSH: nó bắt đầu ở laptop, đi qua gateway nhờ ProxyJump, và kết thúc ở server GPU. Đường nét đứt là cổng được chuyển tiếp: những gì trình duyệt gửi tới cổng 8888 trên laptop sẽ đi ra ở cổng 8888 trên server GPU.</figcaption>
</figure>

### Chuyển tiếp cục bộ với -L {#local-forwarding-with--l}

Tùy chọn `-L` (viết tắt của "local", cục bộ) mở một cổng trên máy của bạn rồi chuyển tiếp nó. Cú pháp là `-L local_port:target_host:target_port`, tức cổng trên máy bạn, máy đích và cổng đích. Hai số cổng có thể khác nhau, và khi đó dễ thấy từng phần làm gì hơn. Giả sử Jupyter lắng nghe ở cổng 8888 của `gpu01`, và trên laptop bạn chạy `ssh -L 8899:localhost:8888 gpu01`:

1. `ssh` lắng nghe ở cổng 8899 của laptop.
2. Bạn mở `http://localhost:8899` trong trình duyệt. Ở đây `localhost` là laptop, nên trình duyệt kết nối tới `ssh`.
3. `ssh` chở lưu lượng của trình duyệt qua kết nối mã hóa tới `gpu01`.
4. Trên `gpu01`, `sshd` kết nối tới `localhost:8888`. Địa chỉ đích được phân giải trên server, nên `localhost` này chính là `gpu01`, và lưu lượng tới được Jupyter.

Phần lớn trường hợp, bạn có thể dùng cùng một số ở cả hai phía. `--no-browser` bảo Jupyter đừng mở trình duyệt trên server. Khi khởi động, nó in ra một **token**, tức một mật khẩu dài, ngẫu nhiên mà trang web sẽ hỏi. Hãy chạy Jupyter bên trong tmux, chương trình giữ cho shell của bạn tiếp tục chạy khi rớt kết nối ([[tmux and Long-Running Jobs]]):

```bash
# trên gpu01 (trong tmux để không bị mất khi rớt kết nối)
jupyter lab --no-browser --port 8888        # in ra một URL có ?token=...

# trên laptop, ở terminal thứ hai
ssh -N -L 8888:localhost:8888 gpu01         # -N: không mở shell từ xa, chỉ có đường hầm
# giờ mở http://localhost:8888 trên trình duyệt của laptop và dán token vào
```

TensorBoard cũng làm như vậy. Cổng mặc định của nó là 6006, còn `--logdir` chỉ ra thư mục chứa log, ở đây là `runs`:

```bash
tensorboard --logdir runs --port 6006       # trên gpu01
ssh -N -L 6006:localhost:6006 gpu01         # trên laptop; mở http://localhost:6006
```

Bạn cũng có thể ghi các cổng chuyển tiếp vào `~/.ssh/config` để lần nào `ssh gpu01` cũng tự mở chúng. Hãy thêm hai dòng `LocalForward` vào khối `Host gpu01` đã có sẵn:

```bash
Host gpu01
    LocalForward 8888 localhost:8888
    LocalForward 6006 localhost:6006
```

Các lỗi thường gặp:

- `bind [127.0.0.1]:8888: Address already in use` nghĩa là `ssh` không mở được cổng 8888 trên laptop (`127.0.0.1` là địa chỉ dạng số của `localhost`), vì một chương trình khác đang dùng nó, thường là một Jupyter chạy trên laptop hoặc một đường hầm cũ. Hãy chọn cổng cục bộ khác: `-L 8899:localhost:8888`, rồi mở `localhost:8899`.
- Trên server dùng chung, Jupyter của người khác có thể đã chiếm 8888, nên Jupyter của bạn chạy ở 8889 (Jupyter có in ra cổng nó chọn). Hãy chuyển tiếp đúng cổng được in ra. Để tránh chuyện này, hãy thống nhất mỗi người một cổng, chẳng hạn người này 8801, người kia 8802.
- **Cluster** là một nhóm server (gọi là các *node*) được nhiều người dùng chung ([[Job Schedulers and Slurm]]). Bạn đăng nhập vào *login node*, còn chương trình của bạn chạy dưới dạng một *job* trên một máy khác, gọi là *compute node*, ví dụ `gpu07`, mà chỉ login node mới kết nối tới được. Giả sử `login` là tên ngắn bạn đặt cho login node trong `~/.ssh/config`. Có hai cách để tới Jupyter trên `gpu07`:
  1. Nếu bạn được phép SSH vào node đang chạy job của mình (nhiều cluster cho phép), hãy đi qua login node, giống như với gateway ở trên: `ssh -N -J login -L 8888:localhost:8888 alice@gpu07`.
  2. Nếu không, hãy để login node kết nối tới compute node: `ssh -N -L 8888:gpu07:8888 login`. Lúc này phiên SSH kết thúc ở login node, và từ đó dữ liệu đi tiếp tới cổng 8888 của `gpu07`. Với Jupyter, kết nối này đến từ một máy khác. Nếu Jupyter chỉ lắng nghe ở `localhost`, kết nối sẽ thất bại với lỗi "Connection refused", nên hãy khởi động Jupyter với `--ip=0.0.0.0` để nó nhận kết nối từ các máy khác. Khi đó người dùng khác trên cluster cũng kết nối được tới cổng này, và chỉ có token bảo vệ nó.

Ngoài ra còn có **chuyển tiếp ngược** (remote forwarding, `-R`), đi theo chiều ngược lại: nó mở một cổng trên server, và chương trình nào ở đó kết nối vào cổng này sẽ tới được một chương trình trên laptop của bạn. Với công việc ML, bạn hiếm khi cần đến nó.

<figure class="nb-fig">
<div class="nb-widget" data-widget="terminal" data-config='{"host":"laptop","tasks":[{"prompt":"Bạn đang ở trên laptop. Hãy tạo một cặp key ed25519.","hint":"ssh-keygen -t ed25519 (rồi ls -l ~/.ssh để thấy cả hai file)","check":{"type":"exists","path":"~/.ssh/id_ed25519.pub","kind":"file","host":"laptop"}},{"prompt":"Cài public key lên gpu01 cho người dùng alice.","hint":"ssh-copy-id alice@gpu01, và trả lời yes khi ssh hỏi về host key","check":{"type":"file_contains","path":"~/.ssh/authorized_keys","text":"ssh-ed25519","host":"gpu01"}},{"prompt":"Đăng nhập vào gpu01 và kiểm tra xem bạn đang ở máy nào.","hint":"ssh alice@gpu01, rồi hostname","check":[{"type":"host","value":"gpu01"},{"type":"command_matches","regex":"^\\s*hostname\\s*$"}]},{"prompt":"Đăng xuất và quay về laptop.","hint":"exit (hoặc Ctrl-D trên một dòng trống)","check":[{"type":"host","value":"laptop"},{"type":"command_matches","regex":"^\\s*(exit|logout)\\s*$"}]},{"prompt":"Thêm một khối Host tên gpu vào ~/.ssh/config (HostName gpu01, User alice), rồi đăng nhập chỉ bằng ssh gpu.","hint":"printf \"Host gpu\\n    HostName gpu01\\n    User alice\\n\" >> ~/.ssh/config, rồi ssh gpu (hoặc viết file bằng vim ~/.ssh/config)","check":[{"type":"host","value":"gpu01"},{"type":"command_matches","regex":"^\\s*ssh\\s+gpu\\s*$"}]},{"prompt":"Quay lại laptop, mở một đường hầm cho Jupyter: cổng cục bộ 8888 tới cổng 8888 trên gpu01.","hint":"exit, rồi ssh -N -L 8888:localhost:8888 gpu (Ctrl-C để đóng đường hầm)","check":{"type":"forward","port":8888}}]}'></div>
<figcaption>Thử xem: một laptop và một server GPU mô phỏng, phía sau không có mạng thật. Hãy tạo key, cài key, đăng nhập, đặt tên ngắn cho server trong ~/.ssh/config và chuyển tiếp một cổng. Gõ help để xem các lệnh; scp và rsync cũng dùng được.</figcaption>
</figure>

## Chép file {#copying-files}

### scp cho những lần chép lẻ {#scp-for-one-off-copies}

`scp` chép file qua SSH. Cách viết giống `cp`: nguồn trước, đích sau. Dấu hai chấm đánh dấu một đường dẫn trên server, như trong `gpu01:~/project/`; đường dẫn sau dấu hai chấm nếu không bắt đầu bằng `/` thì tính từ thư mục home của bạn trên máy xa.

```bash
scp results.csv gpu01:~/project/          # laptop -> server
scp gpu01:~/project/plots/loss.png .      # server -> thư mục hiện tại trên laptop
scp -r configs/ gpu01:~/project/          # -r chép cả thư mục cùng mọi thứ bên trong
```

### rsync cho mọi thứ lớn hơn {#rsync-for-anything-bigger}

Khi chép cả thư mục, hoặc khi sẽ chép đi chép lại nhiều lần, hãy dùng `rsync`. `scp` lần nào cũng gửi lại tất cả. `rsync` thì so sánh nguồn và đích trước, rồi chỉ gửi phần khác nhau. Nó bỏ qua những file có cùng kích thước và thời điểm sửa đổi ở cả hai bên. Với file đã thay đổi, nó có thể chỉ gửi những đoạn đã đổi. Giả sử một lần chép 50 GB bị đứt ở 80%, tức sau 40 GB. Chạy lại đúng lệnh đó, `rsync` bỏ qua những file đã tới nơi và gửi nốt 10 GB còn lại.

```bash
rsync -avP data/ gpu01:~/project/data/        # chép nội dung của data/ vào project/data/
rsync -avP --dry-run data/ gpu01:~/project/data/   # -n / --dry-run: cho xem sẽ làm gì, không thay đổi gì
rsync -avP --exclude 'checkpoints/' --exclude '*.pt' ./ gpu01:~/project/   # bỏ qua các file lớn
rsync -avP gpu01:~/project/runs/ ./runs/      # kéo kết quả về
```

Ý nghĩa các cờ: `-a` (archive) chép thư mục cùng mọi thư mục con và giữ nguyên quyền, thời điểm sửa đổi và symbolic link; `-v` liệt kê các file khi chúng được gửi; `-P` hiện tiến độ và giữ lại file mới gửi được một phần, để lần chạy sau gửi tiếp. `--exclude` bỏ ra ngoài mọi thứ khớp với một mẫu tên. Thêm `-z` để nén khi đường truyền chậm (với ảnh, vốn đã được nén, và với checkpoint, gồm những con số gần như không nén được, cờ này chỉ tốn thêm CPU).

**Dấu gạch chéo ở cuối rất quan trọng.** `rsync -a data/ dest/` chép *nội dung* của `data` vào `dest`. `rsync -a data dest/` thì tạo ra `dest/data`. Khi phân vân, hãy thêm `--dry-run` để chạy thử trước.

**Chép bình thường cũng có thể ghi đè bản mới hơn.** Nếu bạn đã sửa một file ở cả hai bên, rsync thay bản ở đích bằng bản ở nguồn, kể cả khi bản ở đích mới hơn. Hãy thêm `-u` để bỏ qua những file ở đích mới hơn, hoặc xem trước bằng `--dry-run`.

**`--delete` có thể xóa mất dữ liệu.** Nó xóa những file ở đích mà nguồn không có, để đích trở thành bản sao y hệt nguồn. Giả sử `runs/` trên server chứa các kết quả mới, còn `runs/` trên laptop vẫn trống. Nếu bạn lỡ đảo ngược nguồn và đích, `rsync` sẽ làm cho thư mục trên server cũng trống theo, và kết quả mất hết. Luôn chạy nó với `--dry-run` một lần và đọc kỹ danh sách.

### Mount thư mục ở máy xa bằng sshfs {#mounting-a-remote-directory-with-sshfs}

`sshfs` làm cho một thư mục ở máy xa hiện ra như một thư mục trên laptop, nhờ đó một chương trình trên laptop, chẳng hạn trình xem ảnh, mở được file ở máy xa mà không cần chép về trước. Gắn một thư mục vào như vậy gọi là *mount*, còn gỡ nó ra gọi là *unmount*. Bạn phải cài `sshfs` trước; trên macOS còn cần macFUSE, một phần mở rộng cho phép chương trình thêm những thư mục kiểu này.

```bash
mkdir -p ~/mnt/gpu01
sshfs gpu01:/home/alice/project ~/mnt/gpu01   # mount
fusermount -u ~/mnt/gpu01                     # unmount trên Linux (trên macOS dùng umount)
```

Mỗi lần một chương trình mở hay đọc một file, một yêu cầu phải đi qua mạng tới server rồi câu trả lời mới quay về. Như vậy không sao khi bạn xem vài biểu đồ và log. Nhưng nó rất chậm với những việc đụng tới hàng nghìn file, hết file này đến file khác, như đọc dữ liệu huấn luyện hay chạy `git status` trong một repository lớn. Đừng bao giờ cho job huấn luyện đọc dữ liệu từ một thư mục mount bằng sshfs.

## VS Code Remote-SSH {#vs-code-remote-ssh}

VS Code là một trình soạn thảo code được dùng rất rộng rãi. Extension **Remote-SSH** của nó cho phép cửa sổ trên laptop làm việc với các file nằm trên server. Nó đọc file `~/.ssh/config` của bạn, kết nối tới một máy, rồi cài một chương trình hỗ trợ, gọi là VS Code server, vào `~/.vscode-server` trên máy xa. Các terminal, trình thông dịch Python, trình gỡ lỗi (debugger) và các công cụ kiểm tra lỗi trong code khi đó đều chạy *ở đó*, với các gói đã cài trên server. Laptop chỉ hiển thị cửa sổ. Bạn gõ chữ không bị trễ, vì phần văn bản đang sửa được giữ trên laptop và chỉ những thay đổi mới được gửi đi.

<figure class="nb-fig">
<img src="/assets/img/notebook/ssh-vscode-remote-architecture.png" alt="Hai khối. Bên trái, Local OS: VS Code chứa hai khối Theme/UI Extension. Bên phải, Remote Machine / VM: VS Code Server chứa hai khối Workspace Extension, có mũi tên tới Source Code, Terminal Processes, Running Application và Debugger. Một mũi tên ghi SSH Tunnel nối VS Code cục bộ với VS Code Server." width="600" loading="lazy">
<figcaption>Hình 2. Các thành phần của Remote-SSH chạy ở đâu. Chỉ có cửa sổ và các extension thay đổi vẻ ngoài hay phím tắt của nó (theme, keymap) ở lại trên laptop. VS Code server, các extension làm việc với code của bạn (Python, debugger, và linter, tức công cụ chỉ ra những chỗ có thể sai), các file, các terminal và chương trình đang chạy đều nằm trên máy xa, được nối tới qua một đường hầm SSH duy nhất.
<span class="nb-credit">Nguồn: Microsoft, <a href="https://code.visualstudio.com/docs/remote/ssh">Remote Development using SSH</a>, tài liệu Visual Studio Code. CC BY 3.0 US.</span></figcaption>
</figure>

Những điều cần biết:

- Nó dùng key và file config ở các phần trên, nên trước hết hãy làm cho `ssh gpu01` chạy được trong terminal. Linux trên server cũng phải đủ mới: từ tháng 3/2025, VS Code server cần glibc từ bản 2.28 trở lên. glibc là thư viện C cơ bản mà gần như mọi chương trình Linux đều dùng. Ubuntu 20.04, RHEL 8 và các bản mới hơn đều có; CentOS 7 cũ hơn thì không.
- VS Code server và các extension của nó chiếm vài trăm MB trong thư mục home. Nhiều server đặt cho mỗi người dùng một **quota**, tức giới hạn dung lượng ổ đĩa của thư mục home, và quota nhỏ có thể bị đầy vì chuyện này. Chúng cũng để lại các tiến trình chạy trên server; trên login node dùng chung, hãy đóng cửa sổ khi làm xong.
- Terminal của VS Code không phải chỗ an toàn cho một lần huấn luyện kéo dài 3 ngày: sau khi bạn đóng cửa sổ hoặc mất kết nối, server chỉ giữ nó thêm một thời gian giới hạn rồi kết thúc nó. Hãy khởi động job dài trong tmux hoặc, trên cluster, qua bộ lập lịch ([[Job Schedulers and Slurm]]), rồi theo dõi chúng từ VS Code.

## Giữ kết nối sống và xử lý lỗi {#keeping-connections-alive-and-recovering-from-errors}

### Kết nối bị rớt {#dropped-connections}

Một phiên SSH sẽ kết thúc khi laptop chuyển sang mạng Wi-Fi khác, khi nó ngủ quá lâu, hoặc khi một router trên đường đi bỏ kết nối. Router ở nhà và ở văn phòng giữ một danh sách các kết nối đang mở, và thường xóa những kết nối đã im lặng một thời gian.

Hai dòng `ServerAlive` trong file config xử lý những kết nối im lặng như vậy. `ServerAliveInterval 60` khiến client gửi một tin keep-alive mỗi khi đã 60 giây không nhận được gì từ server, nên router không bao giờ thấy kết nối im lặng lâu. `ServerAliveCountMax 3` khiến client bỏ cuộc sau 3 tin không được trả lời. Vì vậy một kết nối đã chết sẽ bị phát hiện sau khoảng 3 × 60 giây = 3 phút, và terminal không bị treo mãi.

Nếu bạn hay đổi mạng, chẳng hạn khi đi tàu, bạn có thể thử `mosh`, một chương trình riêng phải cài trên cả hai máy. Nó giữ được phiên làm việc khi laptop nhận địa chỉ IP mới, còn phiên SSH thông thường thì sẽ đứt.

Một phiên bị đơ (mạng đã chết, terminal không phản hồi nữa) có thể được đóng từ laptop: nhấn Enter, rồi `~`, rồi `.`. Ở đầu một dòng, `ssh` không gửi `~.` tới server mà coi đó là lệnh dành cho chính nó: ngắt kết nối ngay.

Các chương trình đang chạy trong shell đó sẽ dừng, vì chúng nhận tín hiệu hang-up khi server nhận ra kết nối không còn nữa. Muốn chúng tiếp tục chạy, hãy chạy chúng bên trong tmux: xem bài [[tmux and Long-Running Jobs]].

### Đọc lỗi SSH {#reading-ssh-errors}

Khi đăng nhập thất bại, hãy chạy lại với `-v` ("verbose", chi tiết). `ssh -v gpu01` in ra từng bước: nó đã dùng những dòng config nào, đã đưa ra những key nào cho server, và server trả lời gì. Các thông báo thường gặp:

- **`Permission denied (publickey)`**: server không chấp nhận key nào được đưa ra. Hãy kiểm tra public key đã có trong `authorized_keys` của server chưa, quyền ở đó có đúng là 700 cho `~/.ssh` và 600 cho `authorized_keys` không, và trong output của `ssh -v` thì file key nào thực sự đã được đưa ra.
- **`WARNING: UNPROTECTED PRIVATE KEY FILE!`**: private key của bạn đang để người khác đọc được; ssh từ chối dùng nó. Sửa bằng `chmod 600 ~/.ssh/id_ed25519`.
- **`WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!`**: host key của server khác với key đã lưu trong `known_hosts`. Thường là do máy vừa được cài lại; hiếm hơn, có một máy khác đang giả làm server của bạn. Hãy nhờ quản trị viên xác nhận, rồi xóa mục cũ bằng `ssh-keygen -R 10.0.0.5` và kết nối lại. Hãy dùng địa chỉ thật của server (giá trị `HostName`), đúng như cảnh báo in ra: `known_hosts` không biết biệt danh `gpu01`. Đừng xóa nguyên cả file `known_hosts`.
- **`Too many authentication failures`**: server chỉ cho thử vài lần trong mỗi kết nối, và mỗi key mà agent đưa ra tính là một lần. Khi agent giữ nhiều key, giới hạn bị chạm trước khi đến lượt key đúng. Thêm `IdentitiesOnly yes` vào khối config của máy đó để chỉ key ghi ở `IdentityFile` được đưa ra.
- **`Connection timed out`** so với **`Connection refused`**: timeout nghĩa là không có gì trả lời cả. Có thể địa chỉ sai, có thể tường lửa (bộ lọc loại bỏ các kết nối không mong muốn) đang chặn bạn, hoặc bạn phải đi qua gateway hay VPN trước, trong đó VPN là chương trình nối laptop của bạn vào mạng riêng của lab. Refused nghĩa là máy có trả lời nhưng không có chương trình nào lắng nghe ở cổng đó: `sshd` không chạy, hoặc nó dùng cổng khác.
- **`WARNING: connection is not using a post-quantum key exchange algorithm`**: OpenSSH là bộ phần mềm cung cấp `ssh` và `sshd` trên hầu hết các máy. Từ bản 10.1, nó in cảnh báo này khi server không có kiểu trao đổi khóa *hậu lượng tử* (post-quantum) nào, tức những phương pháp mới được thiết kế để chống lại máy tính lượng tử. Thường là vì server chạy OpenSSH cũ hơn 8.9. Bạn vẫn đăng nhập được và kết nối vẫn được mã hóa như trước. Cảnh báo nói về tương lai: ai đó có thể ghi lại dữ liệu của bạn hôm nay rồi giải mã sau này, nếu máy tính lượng tử đủ mạnh để phá kiểu trao đổi khóa cũ. Cách sửa là nâng cấp OpenSSH trên server; trong lúc chờ, dòng `WarnWeakCrypto no-pq-kex` trong khối config của máy đó sẽ tắt cảnh báo.

## Tóm tắt nhanh {#cheat-sheet}

Các lệnh dưới đây bao gần hết công việc SSH hằng ngày; tên máy lấy theo file config ở trên.

| lệnh | tác dụng |
|---|---|
| `ssh-keygen -t ed25519` | tạo cặp key (nhớ đặt passphrase) |
| `ssh-copy-id gpu01` | cài public key của bạn lên server |
| `ssh-add ~/.ssh/id_ed25519` | mở khóa key trong agent, mỗi phiên một lần |
| `ssh gpu01` | đăng nhập theo mục trong file config |
| `ssh -J alice@gateway alice@10.0.0.5` | đi qua gateway mà không cần dòng `ProxyJump` trong file config |
| `ssh -v gpu01` | chế độ chi tiết: xem vì sao đăng nhập thất bại |
| `ssh -N -L 8888:localhost:8888 gpu01` | chỉ mở đường hầm, không mở shell: cổng 8888 trên laptop dẫn tới cổng 8888 trên `gpu01` |
| Enter rồi `~.` | tắt một phiên bị đơ từ phía client |
| `scp file gpu01:~/dir/` | chép một file lên server |
| `rsync -avP src/ gpu01:~/dst/` | chép một thư mục; chạy lần hai thì chỉ gửi phần còn thiếu hoặc đã thay đổi |
| `rsync -avP --dry-run ...` | xem trước rsync sẽ thay đổi những gì |
| `sshfs gpu01:/path ~/mnt/gpu01` | mount một thư mục ở máy xa vào máy mình |
| `fusermount -u ~/mnt/gpu01` | unmount thư mục đó (Linux) |
| `ssh-keygen -R 10.0.0.5` | quên host key đã thay đổi (sau khi đã xác nhận); dùng `HostName`, không dùng biệt danh |
| `chmod 700 ~/.ssh` | chỉ cho mình bạn vào thư mục, đúng như `sshd` đòi hỏi |
| `ssh gpu01 nvidia-smi` | chạy một lệnh trên máy xa rồi quay về |

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Jupyter đang chạy trên `gpu01` ở cổng 8888. Bạn gõ gì trên laptop để mở `http://localhost:8888` trong trình duyệt là vào được nó?</summary>

`ssh -N -L 8888:localhost:8888 gpu01`. `-L` chuyển cổng 8888 của laptop qua SSH tới `localhost:8888` theo góc nhìn của server, còn `-N` chỉ mở đường hầm, không mở shell trên máy xa (xem [Chuyển tiếp cục bộ với -L](#local-forwarding-with--l)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Khi mở đường hầm đó, máy báo `bind [127.0.0.1]:8888: Address already in use`. Có gì sai, và bạn xoay xở thế nào?</summary>

Trên laptop đã có thứ khác chiếm cổng 8888, thường là một Jupyter chạy cục bộ hoặc một đường hầm cũ. Hãy chọn cổng cục bộ khác, chẳng hạn 8899: chạy `ssh -N -L 8899:localhost:8888 gpu01` rồi mở `localhost:8899`. Số thứ hai vẫn là 8888, vì Jupyter trên server không đổi cổng.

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

Với `ProxyJump`, gateway chỉ chuyển các byte qua lại, còn laptop của bạn mở một phiên mã hóa riêng với máy GPU, đi xuyên qua gateway. Private key không bao giờ phải nằm trên gateway, gateway chỉ thấy các byte đã mã hóa, và `scp` hay `rsync` tới thẳng máy GPU chỉ trong một bước.

</details>

## Tìm hiểu thêm {#learn-more}

- [The Missing Semester of Your CS Education](https://missing.csail.mit.edu/): bài giảng "Command-line Environment" nói về SSH key, file config và chép file, có kèm bài tập.
- [OpenSSH manual pages](https://www.openssh.com/manual.html): tài liệu tra cứu cho `ssh`, `ssh_config` (mọi tùy chọn config ở trên), `ssh-keygen` và `sshd`. Trên máy: `man ssh_config`.
- [VS Code: Remote Development using SSH](https://code.visualstudio.com/docs/remote/ssh): cách thiết lập và xử lý sự cố cho Remote-SSH.
- `man rsync`: các phần nói về dấu gạch chéo ở cuối và về `--delete` đáng đọc qua một lần.
- [The Linux Command Line (William Shotts)](https://linuxcommand.org/tlcl.php): sách miễn phí; chương về mạng giới thiệu ssh, scp và sftp.
