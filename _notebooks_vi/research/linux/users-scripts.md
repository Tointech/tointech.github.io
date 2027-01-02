---
title: Users, Permissions and Scripts
subtitle: "Người dùng, quyền truy cập và script"
updated: 2027-01-02
order: 4
tags: [linux, scripting]
aliases: [Permissions, chmod, Bash Scripts, Environment Variables]
---
> **Vì sao quan trọng?** Một server GPU thường được nhiều người dùng chung. Linux quyết định ai được đọc, sửa hay chạy từng file thông qua một bộ quyền nhỏ. Hiểu các quyền này, bạn biết được vì sao một lệnh trả lời "Permission denied", vì sao bạn cùng lab không mở được tập dữ liệu bạn đã chuẩn bị, và vì sao chạy lệnh với tư cách quản trị viên (`sudo`) lại làm mọi chuyện tệ hơn. Bài này cũng nói về biến môi trường, tức các thiết lập có tên mà chương trình nhận được khi khởi động; một trong số đó, `CUDA_VISIBLE_DEVICES`, quyết định chương trình được nhìn thấy những GPU nào. Cuối bài là bash script, tức các file chứa lệnh, lần nào chạy cũng giống nhau. Script cuối cùng huấn luyện một mô hình với nhiều thiết lập và nhiều random seed, và ghi lại phiên bản code nào đã tạo ra kết quả.

**Cần biết trước:** [[The Shell and the Filesystem]] · [[Pipes and Text Processing]] · [[Processes and Resources]]<br>**Đọc tiếp:** [[SSH and Remote Servers]] · [[Job Schedulers and Slurm]] · [[CUDA, Drivers and Python Environments]] · [[Experiments and Statistics]]
{: .nb-path}

## Người dùng và nhóm {#users-and-groups}

Mọi tiến trình (process) đều chạy dưới danh nghĩa một **người dùng** (user), và mọi file đều thuộc về một người dùng và một **nhóm** (group). Nhóm là một tập người dùng có tên, ví dụ tất cả thành viên của một lab. Bản thân hệ thống làm việc với các con số: mã người dùng (UID) và mã nhóm (GID). Nó tra các tên tương ứng trong file `/etc/passwd` và `/etc/group`, hoặc ở nhiều trường và công ty, trong một danh bạ tập trung mà mọi server dùng chung (thường là dịch vụ LDAP). Trong các ví dụ này, bạn là Alice, số của bạn là 1001, và lab của bạn có một nhóm tên `mil-lab` với số 1005:

```bash
whoami                 # tên người dùng của bạn: alice
id                     # uid=1001(alice) gid=1001(alice) groups=1001(alice),1005(mil-lab)
groups bob             # các nhóm mà một người dùng khác thuộc về
getent passwd alice    # alice:x:1001:1001:Alice:/home/alice:/bin/bash
getent group mil-lab   # mil-lab:x:1005:alice,bob,carol
```

Dòng `getent passwd` có bảy trường, cách nhau bởi dấu hai chấm: tên, một chữ `x` thay cho mật khẩu (mật khẩu thật được lưu ở chỗ khác), UID, GID chính, một dòng ghi chú, thư mục home và shell đăng nhập. **Nhóm chính** (primary group) là nhóm mà các file mới của người dùng này thuộc về. Trên Ubuntu đó là một nhóm chỉ có đúng người dùng ấy, ở đây cũng tên là `alice`. UID 0 là **root**, tức quản trị viên, người đọc và sửa được mọi file, bất kể quyền của file ghi gì. Khi admin thêm bạn vào một nhóm, thay đổi chỉ có hiệu lực ở các phiên đăng nhập mới: hãy đăng xuất rồi đăng nhập lại (hoặc mở một kết nối SSH mới) thì `id` mới hiện nhóm đó.

## Các bit quyền {#permission-bits}

`ls -l` cho biết ai được làm gì:

```text
-rwxr-x--- 1 alice mil-lab 2154 Dec  6 11:02 sweep.sh
drwxrwsr-x 4 alice mil-lab 4096 Dec  6 09:40 shared_data
```

Cả hai đều thuộc về người dùng `alice` và nhóm `mil-lab`. Ký tự đầu là loại (`-` là file, `d` là thư mục). Sau nó là chín vị trí, chia thành ba bộ ba: `r` là đọc (read), `w` là ghi (write), `x` là thực thi (execute), còn `-` ở chỗ không có quyền. Chúng được gọi là các *bit* quyền, vì mỗi vị trí chỉ có bật hoặc tắt. Bộ ba thứ nhất áp dụng cho chủ sở hữu file, bộ ba thứ hai cho các thành viên trong nhóm của file, bộ ba thứ ba cho tất cả những người còn lại ("others").

Với `sweep.sh`, điều này nghĩa là: Alice có `rwx` nên làm được mọi thứ, một thành viên của `mil-lab` có `r-x` nên đọc và chạy được file nhưng không sửa được, còn mọi người khác có `---`, tức không được gì. Linux chỉ dùng đúng một bộ ba cho bạn: bộ thứ nhất nếu bạn là chủ sở hữu, nếu không thì bộ thứ hai nếu bạn thuộc nhóm, còn lại là bộ thứ ba. (Chữ `s` ở dòng thứ hai là một bit đặc biệt cho thư mục dùng chung, giải thích [bên dưới](#a-shared-project-directory-for-the-lab).)

<figure class="nb-fig">
<svg viewBox="0 0 560 190" width="560" role="img" aria-label="Chuỗi quyền rwxr-x--- được tách thành chủ sở hữu, nhóm và người khác; mỗi phần đổi thành một chữ số hệ bát phân: 7, 5, 0">
<text class="tb tc" x="120" y="24">chủ sở hữu</text>
<text class="tb tc" x="280" y="24">nhóm</text>
<text class="tb tc" x="440" y="24">người khác</text>
<rect class="f1" fill-opacity="0.25" x="45" y="36" width="50" height="40"/>
<rect class="f1" fill-opacity="0.25" x="95" y="36" width="50" height="40"/>
<rect class="f1" fill-opacity="0.25" x="145" y="36" width="50" height="40"/>
<rect class="f2" fill-opacity="0.25" x="205" y="36" width="50" height="40"/>
<rect class="fm" x="255" y="36" width="50" height="40"/>
<rect class="f2" fill-opacity="0.25" x="305" y="36" width="50" height="40"/>
<rect class="fm" x="365" y="36" width="50" height="40"/>
<rect class="fm" x="415" y="36" width="50" height="40"/>
<rect class="fm" x="465" y="36" width="50" height="40"/>
<text class="tb tc" x="70" y="62">r</text>
<text class="tb tc" x="120" y="62">w</text>
<text class="tb tc" x="170" y="62">x</text>
<text class="tb tc" x="230" y="62">r</text>
<text class="tb tc" x="280" y="62">-</text>
<text class="tb tc" x="330" y="62">x</text>
<text class="tb tc" x="390" y="62">-</text>
<text class="tb tc" x="440" y="62">-</text>
<text class="tb tc" x="490" y="62">-</text>
<text class="ts tc" x="70" y="94">4</text>
<text class="ts tc" x="120" y="94">2</text>
<text class="ts tc" x="170" y="94">1</text>
<text class="ts tc" x="230" y="94">4</text>
<text class="ts tc" x="280" y="94">2</text>
<text class="ts tc" x="330" y="94">1</text>
<text class="ts tc" x="390" y="94">4</text>
<text class="ts tc" x="440" y="94">2</text>
<text class="ts tc" x="490" y="94">1</text>
<text class="t tc" x="120" y="124">4+2+1 = 7</text>
<text class="t tc" x="280" y="124">4+0+1 = 5</text>
<text class="t tc" x="440" y="124">0+0+0 = 0</text>
<text class="tb tc" x="280" y="160">chmod 750 sweep.sh</text>
<text class="ts tc" x="280" y="180">chủ: đọc, ghi, chạy · nhóm: đọc, chạy · người khác: không có</text>
</svg>
<figcaption>Hình 1. Cách viết quyền ngắn gọn bằng số. Trong mỗi bộ ba, đọc tính 4, ghi tính 2, thực thi tính 1, và bạn cộng những quyền đang bật. Mỗi tổ hợp cho một chữ số khác nhau từ 0 đến 7, nên mỗi bộ ba chỉ cần một chữ số (gọi là chữ số hệ bát phân, octal), và rwxr-x--- là 750.</figcaption>
</figure>

### r, w và x có nghĩa gì với file và thư mục {#what-r-w-and-x-mean-for-files-and-directories}

Cùng các chữ cái đó nhưng trên thư mục lại mang nghĩa khác. Hãy hình dung thư mục là một danh sách các tên:

| Bit | Trên file | Trên thư mục |
|---|---|---|
| r | đọc nội dung | liệt kê các tên bên trong (`ls`) |
| w | sửa nội dung | tạo, xóa và đổi tên các mục bên trong |
| x | chạy nó như một chương trình | đi vào thư mục (`cd`) và truy cập file bên trong theo tên |

Từ đó có hai hệ quả. Thứ nhất, **xóa một file là thao tác ghi lên thư mục chứa nó**, không phải lên chính file đó, vì nó gạch một cái tên khỏi danh sách. Vì vậy bạn xóa được một file mà bạn chỉ có quyền đọc nếu nó nằm trong thư mục của mình, nhưng không xóa được file của chính bạn nếu bạn không có quyền ghi lên thư mục chứa nó. Thứ hai, để đọc `/data/shared/images/img1.jpg`, bạn cần quyền `x` trên mọi thư mục dọc theo đường dẫn và quyền `r` trên file; chỉ cần một thư mục thiếu `x` cho nhóm của bạn là mọi thứ bên dưới đều bị chặn.

### chmod, chown và chgrp {#chmod-chown-and-chgrp}

`chmod` đổi quyền, viết bằng số hoặc bằng chữ. Khi dùng chữ, bạn ghi ai (`u` là người dùng sở hữu file, `g` là nhóm, `o` là người khác), rồi `+` để thêm hoặc `-` để bỏ, rồi đến các quyền:

```bash
chmod 750 sweep.sh          # đặt tất cả các bit cùng lúc bằng số octal
chmod u+x sweep.sh          # dạng ký hiệu: thêm quyền thực thi cho user (chủ sở hữu)
chmod g+w,o-rwx notes.md    # nhóm được ghi; người khác mất hết quyền
chmod 600 ~/.ssh/id_ed25519 # khóa đăng nhập SSH bí mật: chỉ bạn được đọc hoặc ghi
chgrp mil-lab results/      # đổi nhóm (sang một nhóm mà bạn là thành viên)
sudo chown bob file         # đổi chủ sở hữu: chỉ root mới làm được
```

Các giá trị octal hay gặp là 644 (file: bạn ghi, mọi người đọc), 755 (chương trình và thư mục: mọi người được đọc và đi vào), 600 và 700 (riêng tư), 664 và 775 (chia sẻ với nhóm của bạn).

**Hãy cẩn thận với `chmod -R`**, lệnh đổi quyền của một thư mục và mọi thứ bên dưới nó. Trên mạng hay có gợi ý dùng `chmod -R 777 project/` để "sửa" lỗi quyền. Nó cho phép mọi người dùng trên máy sửa mọi file, và đánh dấu cả những file dữ liệu như ảnh là chương trình (`x`). `chmod -R 755` không cho người khác ghi, nhưng cũng đánh dấu mọi file là chương trình. Để mở một cây thư mục cho nhóm một cách an toàn, hãy dùng chữ `X` viết hoa: nó chỉ thêm quyền thực thi cho thư mục (và cho những file vốn đã thực thi được):

```bash
chmod -R g+rwX,o-rwx project/   # nhóm được đọc, ghi mọi thứ và đi vào mọi thư mục
```

### Vì sao không cứ dùng sudo cho xong {#why-not-just-use-sudo}

`sudo cmd` chạy `cmd` dưới quyền root, nếu admin cho phép bạn làm vậy (`sudo -l` liệt kê những gì bạn được chạy). Mọi lần dùng đều bị ghi log, và trên server dùng chung thì phần lớn người dùng không được phép dùng nó. Nếu bạn được phép, đừng dùng nó để vượt qua một lỗi, vì nó có thể tạo ra vấn đề lớn hơn:

- `sudo pip install` ghi vào bản Python hệ thống, thứ mà chính các công cụ của hệ điều hành đang dùng, và có thể làm hỏng chúng. Hãy cài vào một môi trường riêng thay vì vậy ([[CUDA, Drivers and Python Environments]]).
- File tạo ra bằng `sudo` thuộc về root. Chỉ cần chạy script huấn luyện một lần bằng `sudo`, thư mục output, cache và checkpoint của nó sẽ thuộc về root; lần chạy bình thường tiếp theo của bạn sẽ báo lỗi "Permission denied" khi cố ghi vào đó.
- Sai lầm khi đang là root không có giới hạn nào: `sudo rm -rf` ở nhầm thư mục sẽ xóa công việc của người khác và cả chính hệ thống.

Để sửa "Permission denied", hãy tìm ra bit nào đang thiếu. Chạy `ls -ld` trên file và trên từng thư mục phía trên nó (`-d` cho xem chính thư mục chứ không phải những gì bên trong), và `id` để xem các nhóm của bạn. Rồi bật đúng bit đó, hoặc nhờ chủ sở hữu làm.

### Quyền mặc định của file mới {#default-permissions-of-new-files}

Ai quyết định quyền của một file bạn vừa tạo? Chương trình tạo ra nó xin quyền 666 (đọc và ghi cho tất cả), hoặc 777 nếu đó là thư mục. Sau đó kernel bỏ đi những quyền được ghi trong **umask** của bạn, một thiết lập của shell:

```bash
umask          # thường là 0022 hoặc 0002
umask 002      # đặt cho shell hiện tại (ghi vào ~/.bashrc để giữ lâu dài)
```

Ba chữ số cuối của umask cho biết cần bỏ những bit nào của chủ file, của nhóm và của người khác. (Số 0 đứng đầu dành cho các bit đặc biệt ở phần tiếp theo.)

Với umask 022, một file mới bắt đầu từ 666. Chữ số của chủ file là 0, nên chủ file giữ nguyên 6 (đọc và ghi). Chữ số của nhóm là 2, nó bỏ quyền ghi và để lại 4 (đọc). Với người khác cũng vậy, nên file có quyền 644. Tương tự, một thư mục đi từ 777 xuống 755. Nhóm của bạn đọc được nhưng không ghi được.

Với umask 002, chỉ người khác mất quyền ghi. File là 664 và thư mục là 775, nên nhóm của bạn cũng ghi được.

### Một thư mục dự án dùng chung cho cả lab {#a-shared-project-directory-for-the-lab}

Giả sử cả lab dùng chung một tập dữ liệu đã tiền xử lý và một thư mục kết quả. Mục tiêu: mọi người trong `mil-lab` đều đọc và thêm file được, người ngoài không nhìn thấy, và file mới vẫn được chia sẻ mà không ai phải chạy lại `chmod`.

Có hai mặc định cản trở việc này:

1. Một file mới thuộc về nhóm chính của người tạo ra nó. File Bob tạo thuộc nhóm `bob`, nên không ai khác trong lab sửa được.
2. Với umask 022, nhóm hoàn toàn không được ghi vào file mới.

**Bit setgid** giải quyết vấn đề thứ nhất. Trên một thư mục, nó khiến file và thư mục con mới tạo thừa hưởng nhóm của thư mục đó, thay vì nhóm chính của người tạo. `ls -l` hiện nó thành `s` trong bộ ba của nhóm, như `drwxrwsr-x`. Viết bằng số là 2775: các bit đặc biệt có riêng một chữ số đứng đầu, và setgid tính 2. Umask 002 giải quyết vấn đề thứ hai.

Một người thiết lập thư mục:

```bash
mkdir -p /data/projects/mil
chgrp -R mil-lab /data/projects/mil         # nhóm của lab sở hữu cả cây thư mục
chmod -R g+rwX,o-rwx /data/projects/mil     # nhóm được đọc, ghi và đi vào; người khác không có quyền gì
find /data/projects/mil -type d -exec chmod g+s {} +   # bật setgid trên mọi thư mục
```

Dòng cuối dùng `find` để liệt kê mọi thư mục trong cây (`-type d`) rồi chạy `chmod g+s` trên tất cả.

Sau đó mỗi thành viên thêm `umask 002` vào `~/.bashrc` của mình.

Nếu muốn cấp quyền cho một người không thuộc nhóm, hãy dùng danh sách điều khiển truy cập (access control list, ACL), một danh sách phụ gồm tên và quyền đi kèm với file. `setfacl -m u:bob:rx file` cho Bob đọc và thực thi file, còn `getfacl file` hiện danh sách đó. Không phải hệ thống file nào cũng hỗ trợ.

`/tmp` cho thấy thêm một bit nữa: `ls -ld /tmp` in ra `drwxrwxrwt`. Ai cũng được tạo file ở đó, còn **sticky bit** (`t`) nghĩa là chỉ chủ của file (hoặc chủ của thư mục, hoặc root) mới được xóa hay đổi tên file đó, nên người dùng không xóa được file tạm của nhau.

## Biến môi trường {#environment-variables}

Mỗi tiến trình mang theo một danh sách các thiết lập dạng `NAME=value`, gọi là **môi trường** (environment) của nó, được sao chép từ tiến trình cha. Chương trình tìm ở đó những thiết lập không nằm trên dòng lệnh. Trong các ví dụ, `HOME` là thư mục home của bạn, `WANDB_MODE=offline` bảo công cụ theo dõi thí nghiệm Weights & Biases đừng tải gì lên, còn `OMP_NUM_THREADS=4` bảo các thư viện tính toán dùng 4 luồng (thread).

```bash
echo "$HOME"                  # đọc một biến
printenv PATH                 # tương tự, cho một biến môi trường
env                           # toàn bộ môi trường mà một tiến trình mới sẽ nhận
export WANDB_MODE=offline     # đặt một biến và đánh dấu để truyền cho các tiến trình con
unset WANDB_MODE              # xóa biến
OMP_NUM_THREADS=4 python train.py   # chỉ đặt biến cho đúng một lệnh này
```

Một phép gán thông thường như `RUN=a3` tạo ra một *biến shell*, chỉ thấy được bên trong shell hiện tại. `export` đánh dấu để biến đó được chép vào môi trường của mọi chương trình mà shell khởi chạy sau đó. Vì mỗi tiến trình con nhận một bản sao, tiến trình con không bao giờ thay đổi được môi trường của cha nó: một script chạy `export CUDA_VISIBLE_DEVICES=1` chỉ ảnh hưởng đến chính nó và các tiến trình con của nó. Muốn thay đổi shell hiện tại, hãy `source` file đó: khi ấy chính shell đọc và thực hiện từng dòng, không khởi động tiến trình con.

### CUDA_VISIBLE_DEVICES {#cuda_visible_devices}

CUDA là phần mềm của NVIDIA để tính toán trên GPU, và PyTorch dùng nó. Khi một tiến trình dùng GPU lần đầu tiên, CUDA đọc biến `CUDA_VISIBLE_DEVICES`, một danh sách các số GPU, và ẩn đi mọi GPU không có trong đó. Các GPU còn nhìn thấy được **đánh số lại từ 0**:

```bash
CUDA_VISIBLE_DEVICES=2,3 python train.py   # tiến trình thấy hai GPU, là cuda:0 và cuda:1
CUDA_VISIBLE_DEVICES= python train.py      # để trống: không thấy GPU nào (tiện để test chỉ chạy CPU)
export CUDA_DEVICE_ORDER=PCI_BUS_ID        # đánh số GPU theo cùng thứ tự với nvidia-smi
```

Trong tiến trình do dòng đầu khởi động, PyTorch đếm được hai GPU (`torch.cuda.device_count()` trả về 2). Thứ nó gọi là `cuda:0` chính là GPU số 2 của máy, và `cuda:1` là GPU số 3. Hãy dùng cách này để dùng chung một máy: xem GPU nào đang rảnh bằng `nvidia-smi`, rồi đưa số của chúng cho lần chạy của bạn.

Dòng thứ ba giúp tránh một cái bẫy trên những máy lắp nhiều loại GPU. Mặc định CUDA gán số 0 cho GPU nhanh nhất, còn `nvidia-smi` đánh số GPU theo vị trí trên bus PCI, đường nối giữa các GPU và phần còn lại của máy tính. Vì vậy GPU 2 có thể chỉ hai card khác nhau. Với `CUDA_DEVICE_ORDER=PCI_BUS_ID`, cả hai dùng chung một cách đánh số. Bạn cũng đặt được biến này bên trong Python, nhưng chỉ trước lần đầu dùng GPU, vì CUDA chỉ đọc nó một lần. Đặt trên dòng lệnh thì an toàn hơn. Bài [[Monitoring GPUs]] chỉ cách tìm GPU đang rảnh.

Ba biến sau chuyển các *cache*, tức những file đã tải về một lần và được giữ lại cho lần sau, ra khỏi thư mục home. Hãy đặt chúng trong `~/.bashrc` trên server:

```bash
export HF_HOME=/scratch/alice/hf          # cache mô hình và tập dữ liệu của Hugging Face (đường dẫn ví dụ)
export TORCH_HOME=/scratch/alice/torch    # trọng số huấn luyện sẵn mà PyTorch tải về
export PIP_CACHE_DIR=/scratch/alice/pip   # cache tải về của pip
```

Những cache này có thể phình lên tới hàng trăm gigabyte, và mặc định nằm trong thư mục home của bạn, mà trên nhiều server lại là một ổ mạng nhỏ có giới hạn dung lượng cho mỗi người dùng (quota).

Các thông tin bí mật như API token, thứ có tác dụng như mật khẩu cho một dịch vụ trực tuyến, nên để trong một file chỉ mình bạn đọc được (`chmod 600 ~/.env`), được code của bạn nạp vào hoặc nạp bằng `source`, tuyệt đối không để trong một script bạn commit lên Git ([[Git on the Command Line]]).

## Viết một bash script {#writing-a-bash-script}

Script là một file văn bản chứa các lệnh shell. Đây là một script ngắn, `hello.sh`. Nó in một lời chào kèm tên máy, rồi số thứ tự, tên loại và lượng bộ nhớ đang dùng của từng GPU:

```bash
#!/usr/bin/env bash
# hello.sh: in lời chào và danh sách GPU trên máy này
echo "hello from $(hostname)"
nvidia-smi --query-gpu=index,name,memory.used --format=csv
```

```bash
chmod +x hello.sh      # đánh dấu là thực thi được
./hello.sh             # chạy nó (cần ./ vì thư mục hiện tại không nằm trong PATH)
bash hello.sh          # cũng chạy được khi không có bit x: bash tự đọc file
```

Dòng đầu tiên, **shebang** `#!`, cho kernel biết chương trình nào sẽ đọc và thực hiện file. `#!/usr/bin/env bash` tìm `bash` trong `PATH`, nên script cũng chạy được trên những máy không đặt bash ở `/bin`. Hãy luôn viết dòng này và đừng chạy script bằng `sh script.sh`: trên Ubuntu `sh` là `dash`, một shell nhỏ hơn, không biết hết các tính năng của bash, chẳng hạn danh sách giá trị (mảng), và dừng ở đó với lỗi cú pháp. Script chạy trong một tiến trình con mới, nên lệnh `cd` và các biến của nó không làm thay đổi shell mà bạn đã chạy nó từ đó.

### Tham số {#arguments}

```bash
#!/usr/bin/env bash
echo "script name: $0"
echo "first argument: $1, second: $2"
echo "number of arguments: $#"
echo "all arguments: $@"
OUT=${1:-runs/default}         # $1 nếu có, nếu không thì dùng giá trị mặc định
EXP=${2:?need an experiment name}   # dừng với thông báo này nếu $2 thiếu hoặc rỗng
```

Nếu file này tên là `args.sh`, thì `./args.sh runs/a3 lr-test` đặt `$0` thành `./args.sh`, `$1` thành `runs/a3`, `$2` thành `lr-test` và `$#` thành 2.

Muốn chuyển nguyên vẹn tất cả tham số sang một chương trình khác, hãy viết `"$@"` có dấu ngoặc kép. Giả sử ai đó chạy script của bạn với `--name "my run"`, tức hai tham số. `python train.py "$@"` chuyển tiếp đúng hai tham số đó. Không có dấu ngoặc kép, bash sẽ tách tại dấu cách và chuyển đi ba: `--name`, `my` và `run`.

### Dừng khi có lỗi với set -euo pipefail {#stopping-on-errors-with-set--euo-pipefail}

Mặc định bash vẫn chạy tiếp sau khi một lệnh bị lỗi. Nếu một script không tạo được thư mục output, nó vẫn có thể huấn luyện suốt một ngày rồi mới sập lúc lưu kết quả. Nếu một lệnh `cd` thất bại, script vẫn đứng ở nhầm thư mục, và lệnh `rm` tiếp theo xóa nhầm file. Hãy mở đầu mọi script bằng:

```bash
set -euo pipefail
```

- `-e`: thoát ngay khi một lệnh thất bại, tức kết thúc với trạng thái thoát khác 0 ([[Processes and Resources]]). Các lệnh được kiểm tra bởi `if`, `while`, `&&` ("và") hay phép "hoặc" hai gạch đứng không làm script dừng, vì ở đó chính script đã nói phải làm gì khi chúng thất bại.
- `-u`: dùng một biến chưa được đặt sẽ là lỗi, thay vì được coi là chuỗi rỗng. Nhờ vậy bắt được lỗi gõ nhầm như `$OTUDIR`.
- `-o pipefail`: một pipeline thất bại nếu bất kỳ khâu nào thất bại, chứ không chỉ khâu cuối.

Với `-e`, hai lệnh vô hại có thể bất ngờ làm script dừng. `grep` kết thúc với trạng thái 1 khi không tìm thấy gì. Còn `((i++))`, lệnh cộng 1 vào biến `i`, kết thúc với trạng thái 1 khi giá trị trước khi cộng là 0, vì bash coi số 0 là "sai". Hãy viết chúng như sau:

```bash
n=$(grep -c nan train.log || true)   # không khớp cũng không sao: || true biến thất bại thành thành công
i=$(( i + 1 ))                       # dùng thay cho ((i++))
```

### Đặt biến trong dấu ngoặc kép {#quote-your-variables}

Mọi biến chứa đường dẫn hay tên đều phải nằm trong dấu ngoặc kép: `"$OUT"`, không phải `$OUT`. Nếu không có ngoặc kép, bash sẽ tách giá trị tại các dấu cách và khai triển mọi dấu `*` trong đó ([[The Shell and the Filesystem]]). Với các lệnh xóa, hãy viết thêm `:?` trong ngoặc nhọn. Nó dừng script nếu biến không có giá trị:

```bash
rm -rf "${OUT:?}/checkpoints"    # nếu OUT chưa đặt hoặc rỗng thì dừng, thay vì xóa /checkpoints
```

### Điều kiện và vòng lặp {#conditions-and-loops}

```bash
if [ -f "$OUT/done.txt" ]; then          # -f: file tồn tại; -d: thư mục tồn tại; -z "$x": chuỗi rỗng
  echo "already finished, skipping"
  exit 0
fi

for seed in 0 1 2 3 4; do                # lặp qua một danh sách
  python train.py --seed "$seed"
done

for cfg in configs/*.yaml; do            # lặp qua các file khớp một mẫu glob
  echo "$cfg"
done

while read -r f; do                      # lặp qua từng dòng của một file
  python preprocess.py "$f"
done < files.txt
```

Một vòng lặp như `for seed in 0 1 2 3 4` chạy các dòng nằm giữa `do` và `done` một lần cho mỗi giá trị, với giá trị đó nằm trong biến `seed`. Trong vòng lặp cuối, `read -r f` mỗi lần lấy một dòng của file `files.txt` và đặt vào `f`; `< files.txt` nối file đó với stdin của vòng lặp.

Các dấu cách bên trong `[ ]` là bắt buộc: `[ -f "$f" ]`, không phải `[-f "$f"]`, vì `[` chính là một lệnh và các phần đứng sau là tham số của nó. `bash -n script.sh` tìm lỗi cú pháp trong script mà không chạy nó. **shellcheck** (không bắt buộc, gói `shellcheck`) còn tìm được những lỗi như biến thiếu ngoặc kép.

## Một script chạy cả loạt thí nghiệm (sweep) {#a-script-that-launches-a-sweep}

Một **sweep** huấn luyện cùng một mô hình nhiều lần với các thiết lập khác nhau để xem thiết lập nào tốt nhất. Ở đây ta thử ba learning rate, mỗi learning rate với ba random seed, vì một lần chạy đơn lẻ có thể tốt hay xấu do may rủi. Tổng cộng là 3 × 3 = 9 lần chạy. Mỗi lần chạy dùng một GPU và có log riêng. Script dưới đây làm việc này qua bốn bước:

1. Kiểm tra rằng thư mục output chưa tồn tại, tạo nó, và ghi vào đó phiên bản code đang dùng (commit Git, tức một trạng thái đã lưu của dự án, có mã riêng).
2. Bảo đảm rằng các lần huấn luyện cũng bị dừng nếu chính script bị dừng sớm.
3. Lặp qua cả 9 cặp learning rate và seed. Mỗi lần chạy khởi động ở chế độ nền, trên GPU tiếp theo, với file log riêng.
4. Cứ sau `NGPU` lần chạy (số GPU, mặc định là 4), chờ cho chúng xong rồi mới bắt đầu đợt tiếp theo.

```bash
#!/usr/bin/env bash
# sweep.sh: huấn luyện mọi cặp (lr, seed), mỗi đợt NGPU lần chạy, mỗi lần chạy một GPU.
set -euo pipefail

NGPU=${NGPU:-4}                    # số GPU dùng; thay đổi bằng NGPU=2 ./sweep.sh runs/x
OUT=${1:?usage: sweep.sh OUTDIR}   # tham số đầu tiên; dừng với thông báo này nếu thiếu
[ ! -e "$OUT" ] || { echo "$OUT already exists" >&2; exit 1; }   # không bao giờ ghi đè lần chạy cũ
LRS=(1e-4 3e-4 1e-3)
SEEDS=(0 1 2)

mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/git_commit.txt"   # code nào đã tạo ra các lần chạy này
git diff HEAD > "$OUT/uncommitted.diff"      # cùng mọi thay đổi chưa nằm trong commit nào

trap 'kill $(jobs -p) 2>/dev/null || true' EXIT   # nếu script dừng sớm, dừng luôn các lần chạy của nó
i=0
for lr in "${LRS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    gpu=$(( i % NGPU ))
    name="lr${lr}_seed${seed}"
    echo "starting $name on GPU $gpu"
    CUDA_VISIBLE_DEVICES=$gpu python train.py --lr "$lr" --seed "$seed" \
      --out "$OUT/$name" > "$OUT/$name.log" 2>&1 &
    i=$(( i + 1 ))
    if (( i % NGPU == 0 )); then
      wait                                   # chờ đợt này xong rồi mới bắt đầu đợt tiếp theo
    fi
  done
done
wait
echo "all $i runs ended; check the logs for failures"
```

Hãy chạy nó bên trong tmux để nó không bị dừng khi bạn đăng xuất ([[tmux and Long-Running Jobs]]): `NGPU=4 ./sweep.sh runs/2026-12-06_lr`. Script hoạt động như sau:

- `NGPU=${NGPU:-4}` giữ giá trị của `NGPU` nếu bạn đã đặt, như trong lệnh ở trên, nếu không thì dùng 4.
- Dòng có `[ ! -e "$OUT" ]` kiểm tra rằng `$OUT` chưa tồn tại. Nếu nó đã tồn tại, phần trong ngoặc nhọn sẽ chạy: in một thông báo ra stderr (`>&2`) rồi dừng script với trạng thái 1.
- `LRS=(...)` là một mảng bash, tức một danh sách giá trị, và `"${LRS[@]}"` là mọi phần tử của nó, ở đây là `1e-4 3e-4 1e-3`. Vòng lặp lần lượt đặt từng giá trị vào `lr`. Vì vậy lần chạy đầu tiên có tên `lr1e-4_seed0`.
- `gpu=$(( i % NGPU ))` tính số dư của `i` chia cho `NGPU`. Với 4 GPU, các lần chạy 0, 1, 2, 3 vào GPU 0, 1, 2, 3, và lần chạy 4 lại vào GPU 0.
- Dấu `&` ở cuối khởi chạy mỗi lần chạy ở chế độ nền (background); `wait` dừng lại cho tới khi mọi tiến trình nền đã xong. Vậy script khởi chạy bốn lần, chờ cả bốn xong, khởi chạy bốn lần tiếp theo, lại chờ, rồi khởi chạy lần thứ chín. Nếu một lần chạy trong đợt lâu hơn, ba GPU phải ngồi không cho tới khi nó xong. `wait -n`, chỉ chờ tới khi một lần chạy bất kỳ kết thúc, tránh được điều này, nhưng khi đó script phải tự theo dõi GPU nào vừa rảnh.
- `wait` không có tham số luôn trả về 0, nên `set -e` không nhận ra một lần chạy bị crash, và dòng cuối vẫn được in ra dù cả chín lần chạy đều thất bại. Hãy tìm những lần chạy chưa tới epoch cuối bằng `grep -L`, như trong [[Pipes and Text Processing]].
- `trap '...' EXIT` chạy một lệnh khi script kết thúc: bình thường, sau một lỗi, hay vì Ctrl-C hoặc `kill` (chỉ `kill -9` là bỏ qua nó). Lệnh ở đây là `kill $(jobs -p)`, trong đó `jobs -p` in ra PID của các lần chạy nền. Nó quan trọng vì các lệnh mà script khởi chạy với `&` sẽ phớt lờ Ctrl-C (SIGINT): nếu thiếu dòng này, Ctrl-C sẽ dừng script nhưng để lại bốn lần chạy vẫn huấn luyện trên GPU.
- `\` ở cuối dòng nghĩa là lệnh còn tiếp ở dòng sau; sau nó không được có gì cả, kể cả một dấu cách.
- Mã hash Git và bản diff chưa commit giúp sau này bạn tìm lại đúng đoạn code đã tạo ra mỗi kết quả, đúng như điều [[Experiments and Statistics]] yêu cầu với mọi con số bạn báo cáo. (Mã của commit, một chuỗi dài gồm chữ và số, gọi là hash, còn diff là danh sách các dòng đã thay đổi.) Bản diff bỏ sót những file mới mà Git chưa từng thấy, nên hãy chạy `git add -N` với chúng trước ([[Git on the Command Line]]).

Script này giả định GPU 0 tới `NGPU`-1 đang rảnh. Trên server dùng chung, hãy kiểm tra trước, hoặc dùng một danh sách GPU rảnh thay cho `i % NGPU`. Khi vượt ra ngoài một máy, hoặc khi nhiều người dùng chung GPU, một bộ lập lịch (scheduler) quyết định lần chạy nào được GPU nào và vào lúc nào. Khi đó bạn nộp chín lần chạy thành một *job array*, tức một job được khởi động chín lần với các con số khác nhau ([[Job Schedulers and Slurm]]).

## Job định kỳ với cron {#periodic-jobs-with-cron}

`cron` chạy lệnh theo lịch: cứ 30 phút một lần, mỗi đêm lúc 3:00. Mỗi người dùng có một crontab, tức một bảng gồm các lệnh và thời điểm chạy, chỉnh sửa bằng:

```bash
crontab -e      # sửa crontab của bạn (mở $EDITOR, thường là nano hoặc vim)
crontab -l      # in crontab ra
```

Mỗi dòng gồm năm trường thời gian (phút, giờ, ngày trong tháng, tháng, thứ trong tuần), theo sau là một lệnh:

```text
# m    h  dom mon dow  command
*/30   *  *   *   *    df -h /scratch > /home/alice/logs/disk.txt 2>&1
0      3  *   *   *    /home/alice/bin/backup_ckpts.sh >> /home/alice/logs/backup.log 2>&1
0      9  *   *   1    /home/alice/bin/cleanup_tmp.sh
```

`*` nghĩa là mọi giá trị, `*/30` là cứ mỗi 30 đơn vị (ở trường phút: phút 0 và phút 30), và thứ trong tuần bằng 1 là thứ Hai. Dòng đầu ghi lại dung lượng ổ đĩa mỗi nửa giờ, dòng thứ hai chạy script sao lưu mỗi đêm lúc 3:00, dòng thứ ba dọn dẹp vào 9:00 mỗi thứ Hai. Nếu một lệnh chạy được bằng tay nhưng không chạy được từ cron, nguyên nhân thường là một trong các điều sau:

- cron chỉ cấp cho lệnh vài biến môi trường. Nó không đọc `~/.bashrc`, `PATH` chỉ có các thư mục của chính hệ thống, và môi trường conda của bạn không được kích hoạt. Hãy dùng đường dẫn tuyệt đối cho script và cho trình thông dịch Python, hoặc đặt các biến ở đầu script.
- Output không được chuyển hướng sẽ bị gửi vào mail của bạn hoặc mất luôn. Hãy luôn chuyển hướng vào một file log.
- `%` có nghĩa đặc biệt trong dòng crontab (nó kết thúc lệnh). Vì vậy `date +%F`, lệnh in ngày dưới dạng 2026-12-06, phải viết thành `date +\%F`.

Nhiều cluster tắt cron đối với người dùng và muốn các việc định kỳ đi qua bộ lập lịch; hãy hỏi trước khi dựa vào nó.

## Tóm tắt nhanh {#cheat-sheet}

Các lệnh trong bài này, để tra cứu nhanh.

| Lệnh | Ý nghĩa |
|---|---|
| `id`, `groups` | người dùng của bạn, các nhóm và mã số của chúng |
| `ls -ld dir` | quyền của chính thư mục đó |
| `chmod 750 f`, `chmod u+x f` | đặt quyền, dạng octal hoặc dạng ký hiệu |
| `chmod -R g+rwX,o-rwx dir` | chia sẻ một cây thư mục với nhóm một cách an toàn (X viết hoa) |
| `chgrp -R lab dir` | giao một cây thư mục cho một nhóm |
| `chmod g+s dir` | file mới thừa hưởng nhóm của thư mục |
| `umask 002` | file mới thì nhóm của bạn ghi được |
| `sudo -l` | những gì bạn được phép chạy dưới quyền root |
| `export VAR=value` | đặt một biến môi trường cho các tiến trình con |
| `VAR=value cmd` | chỉ đặt cho một lệnh |
| `env`, `printenv VAR` | xem môi trường |
| `CUDA_VISIBLE_DEVICES=2,3 cmd` | cho tiến trình chỉ thấy GPU 2 và 3, đánh số lại thành 0 và 1 |
| `source file` | chạy một file trong shell hiện tại (để thay đổi biến của shell) |
| `#!/usr/bin/env bash` | dòng đầu tiên của một bash script |
| `set -euo pipefail` | dừng script ở lỗi đầu tiên, biến chưa đặt hoặc khâu pipe thất bại |
| `"$var"`, `"$@"`, `"${OUT:?}"` | đặt biến trong ngoặc kép; dạng cuối dừng lại nếu `OUT` không có giá trị |
| `bash -n script.sh`, `shellcheck script.sh` | kiểm tra script trước khi chạy |
| `crontab -e` | lên lịch các lệnh định kỳ |

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn muốn `results.csv` thì bạn đọc và ghi được, nhóm của bạn chỉ đọc được, còn những người khác không thấy gì. Bạn đưa cho `chmod` giá trị octal nào?</summary>

**640.** Chủ sở hữu có rw là 4 + 2 = 6, nhóm có r là 4, người khác được 0, nên `chmod 640 results.csv`, và khi đó `ls -l` hiện `-rw-r-----`.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn chạy `CUDA_VISIBLE_DEVICES=2,3 python train.py`. Bên trong tiến trình đó, `torch.cuda.device_count()` trả về gì, và `cuda:0` là GPU vật lý nào?</summary>

Nó trả về 2, và `cuda:0` là GPU vật lý số 2 (`cuda:1` là GPU 3): các GPU được thấy sẽ được đánh số lại từ 0. Nếu máy có nhiều loại GPU khác nhau, hãy đặt `CUDA_DEVICE_ORDER=PCI_BUS_ID` để số vật lý khớp với cách đánh số của `nvidia-smi`.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một bạn cùng nhóm bị "Permission denied" khi mở `/data/shared/images/img1.jpg`, dù bản thân file có quyền `-rw-r--r--`. Bạn kiểm tra gì?</summary>

Các thư mục trên đường dẫn. Muốn truy cập một file theo tên thì cần quyền `x` trên mọi thư mục dọc đường, nên hãy chạy `ls -ld` cho `/data`, `/data/shared` và `/data/shared/images`, và nhờ bạn ấy chạy `id` để xem các nhóm của mình. Chỉ cần một thư mục thiếu `x` với họ là mọi thứ bên dưới đều bị chặn (xem [r, w và x có nghĩa gì](#what-r-w-and-x-mean-for-files-and-directories)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một script dọn dẹp chạy tốt khi bạn tự khởi động bằng tay, nhưng chạy từ cron thì báo "python: command not found". Vì sao, và sửa thế nào?</summary>

cron khởi động lệnh với một môi trường tối thiểu: nó không đọc `~/.bashrc`, `PATH` rất ngắn và không có môi trường conda nào được kích hoạt. Hãy dùng đường dẫn tuyệt đối, kể cả đường dẫn đầy đủ tới `python` của môi trường, hoặc đặt các biến ở đầu script, và chuyển hướng output của nó vào một file log.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một script có dòng `rm -rf "$OUTDIR"/checkpoints`, và một lỗi gõ ở chỗ khác khiến `OUTDIR` chưa được đặt. Chuyện gì xảy ra khi không có và khi có `set -u`?</summary>

Khi không có, `$OUTDIR` khai triển thành chuỗi rỗng và lệnh trở thành `rm -rf /checkpoints`. Khi có `set -u`, dùng biến chưa đặt là một lỗi, và script dừng lại trước khi `rm` kịp chạy. Viết `"${OUTDIR:?}"` cũng bảo vệ riêng dòng này theo cách đó, và còn dừng lại khi biến đã được đặt nhưng rỗng.

</details>

## Tìm hiểu thêm {#learn-more}

- [The Missing Semester of Your CS Education (MIT)](https://missing.csail.mit.edu/): bài giảng "Command-line Environment" về biến môi trường và dotfile, và ["Shell Tools and Scripting"](https://missing.csail.mit.edu/2020/shell-tools/) của bản 2020 về script.
- [William Shotts, The Linux Command Line](https://linuxcommand.org/tlcl.php): các chương "Permissions" và "The Environment", cùng Phần 4 ("Writing Shell Scripts"), nơi xây dựng một script từng bước một.
- `man bash`, các mục "Parameter Expansion" (các dạng `${var:-default}` và `${var:?message}`) và "SHELL BUILTIN COMMANDS" (`set`, `export`, `wait`).
- `man 5 crontab` cho định dạng crontab, kể cả các chuỗi đặc biệt như `@reboot` và `@daily`.
