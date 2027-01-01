---
title: Git on the Command Line
subtitle: "Dùng Git trên dòng lệnh"
updated: 2027-01-01
order: 2
tags: [tools, git]
aliases: [Git, Branches, Commits]
---
> **Vì sao quan trọng?** Muốn tin một kết quả, bạn cần tái lập được nó. Git ghi lại chính xác code nào đã tạo ra mỗi lần chạy, cho bạn thử một ý tưởng trên một branch mà không làm hỏng phiên bản đang chạy tốt, và lấy lại code của thứ Ba tuần trước khi thay đổi hôm nay làm accuracy tụt xuống. Nhiều người chỉ biết vài lệnh Git. Những lệnh còn lại sẽ dễ học hơn khi bạn biết ba thứ mà Git làm việc với: các ảnh chụp (snapshot), các con trỏ tới snapshot, và một vùng đệm (staging area) ở giữa.

**Cần biết trước:** [[The Shell and the Filesystem]] · [[SSH and Remote Servers]] · [[Vim]] · [[Experiments and Statistics]]<br>**Đọc tiếp:** [[Job Schedulers and Slurm]] · [[CUDA, Drivers and Python Environments]] · [[PyTorch Essentials]] · [[Experiment Tracking and Reproducibility]]
{: .nb-path}

## Git lưu lịch sử thế nào {#how-git-stores-history}

Git dễ gây rối nếu bạn nghĩ nó là một danh sách các thay đổi. Thực ra nó đơn giản hơn thế. Một repository (kho chứa) Git là một cơ sở dữ liệu nhỏ nằm trong thư mục ẩn `.git` của dự án, và nó lưu ba loại đối tượng:

- Một **commit** là ảnh chụp (snapshot) của mọi file được theo dõi trong dự án tại một thời điểm, kèm một ít thông tin mô tả: tác giả, thời gian, một lời nhắn, và ID của commit **cha** (parent), tức snapshot mà nó được tạo ra từ đó. Git chỉ lưu mỗi file không đổi đúng một lần, nên snapshot của một dự án lớn vẫn rẻ.
- Mỗi commit được đặt tên bằng một **hash**: một ID hệ thập lục phân dài 40 ký tự, ví dụ `3f9a1c2…` (64 ký tự trong những repository dùng định dạng SHA-256 mới hơn, dự kiến là mặc định từ Git 3.0), được tính từ nội dung của commit và hash của commit cha. Nếu bất cứ thứ gì trong lịch sử thay đổi, mọi hash phía sau cũng thay đổi theo. Vì thế hash là một dấu vân tay đáng tin cậy cho "đúng đoạn code này", và đó chính là tính chất ta sẽ dùng để làm cho thí nghiệm tái lập được. Thường thì 7 ký tự đầu là đủ để gọi tên một commit.
- Một **branch** chỉ là một cái tên trỏ tới một commit. `main` không chứa các commit. Nó chỉ đánh dấu commit mới nhất của nhánh công việc đó, như một mẩu giấy nhớ. Khi bạn commit trên một branch, commit mới nhận đầu nhánh cũ làm cha, và mẩu giấy nhớ được dời lên commit mới.

Hình 1 so sánh hai cách mà một hệ thống quản lý phiên bản có thể lưu lịch sử.

<figure class="nb-fig">
<img src="/assets/img/notebook/git-cli-deltas-vs-snapshots.png" alt="Hai sơ đồ về năm phiên bản của một dự án gồm các file A, B và C, xếp dọc theo một mũi tên thời gian. Trên (a): mỗi file có chuỗi thay đổi riêng, delta 1, delta 2, chỉ gắn vào những phiên bản mà file đó thay đổi. Dưới (b): mỗi phiên bản là một cột liệt kê cả ba file; những file không đổi so với phiên bản trước được vẽ viền nét đứt, nghĩa là một liên kết tới bản sao đã lưu chứ không phải một bản mới." width="600" loading="lazy">
<figcaption>Hình 1. Hai cách ghi lại lịch sử. (a) Lưu mỗi file thành một chuỗi thay đổi (delta), mô hình của các hệ thống cũ như Subversion: muốn dựng lại phiên bản 5 thì phải áp lại lần lượt các delta. (b) Mô hình của Git: mỗi phiên bản là một snapshot đầy đủ của dự án, và file không thay đổi (nét đứt) không được lưu lại lần nữa mà trỏ tới bản sao giống hệt đã có trong cơ sở dữ liệu.
<span class="nb-credit">Nguồn: Scott Chacon và Ben Straub, <a href="https://git-scm.com/book/en/v2/Getting-Started-What-is-Git%3F">Pro Git</a> (bản 2), Mục 1.3, Hình 4 và 5 (xếp chồng). CC BY-NC-SA 3.0.</span></figcaption>
</figure>

Vì mỗi commit trỏ tới cha của nó, các commit tạo thành một đồ thị chỉ lớn thêm chứ không bớt: một *đồ thị có hướng không chu trình* (directed acyclic graph, DAG). Một branch tách ra tạo một ngã rẽ trong đồ thị, còn một lần merge nối hai nhánh lại bằng một commit có hai cha. **HEAD** là thêm một con trỏ nữa: nó cho biết bạn đang đứng ở branch nào (và do đó ở commit nào). Hình 2 cho thấy một lịch sử nhỏ.

<figure class="nb-fig">
<svg viewBox="0 0 560 200" width="560" role="img" aria-label="Một đồ thị commit: main có các commit A tới D, branch exp-lr tách ra sau B với các commit E và F, HEAD trỏ tới exp-lr, và một tag đánh dấu C">
<line class="cm" x1="125.0" y1="70.0" x2="73.0" y2="70.0"/>
<polygon class="t" fill-opacity="0.45" points="65.0,70.0 73.0,66.0 73.0,74.0"/>
<line class="cm" x1="215.0" y1="70.0" x2="163.0" y2="70.0"/>
<polygon class="t" fill-opacity="0.45" points="155.0,70.0 163.0,66.0 163.0,74.0"/>
<line class="cm" x1="305.0" y1="70.0" x2="253.0" y2="70.0"/>
<polygon class="t" fill-opacity="0.45" points="245.0,70.0 253.0,66.0 253.0,74.0"/>
<line class="cm" x1="218.8" y1="140.0" x2="157.2" y2="85.3"/>
<polygon class="t" fill-opacity="0.45" points="151.2,80.0 159.8,82.3 154.5,88.3"/>
<line class="cm" x1="305.0" y1="150.0" x2="253.0" y2="150.0"/>
<polygon class="t" fill-opacity="0.45" points="245.0,150.0 253.0,146.0 253.0,154.0"/>
<circle class="f1" cx="50" cy="70" r="15" fill-opacity="0.3"/><circle class="c1" cx="50" cy="70" r="15"/><text class="tb tc" x="50" y="75">A</text>
<circle class="f1" cx="140" cy="70" r="15" fill-opacity="0.3"/><circle class="c1" cx="140" cy="70" r="15"/><text class="tb tc" x="140" y="75">B</text>
<circle class="f1" cx="230" cy="70" r="15" fill-opacity="0.3"/><circle class="c1" cx="230" cy="70" r="15"/><text class="tb tc" x="230" y="75">C</text>
<circle class="f1" cx="320" cy="70" r="15" fill-opacity="0.3"/><circle class="c1" cx="320" cy="70" r="15"/><text class="tb tc" x="320" y="75">D</text>
<circle class="f3" cx="230" cy="150" r="15" fill-opacity="0.3"/><circle class="c3" cx="230" cy="150" r="15"/><text class="tb tc" x="230" y="155">E</text>
<circle class="f3" cx="320" cy="150" r="15" fill-opacity="0.3"/><circle class="c3" cx="320" cy="150" r="15"/><text class="tb tc" x="320" y="155">F</text>
<rect class="fb" x="380" y="58" width="64" height="24" rx="4"/><rect class="c1" x="380" y="58" width="64" height="24" rx="4"/><text class="t tc" x="412" y="75">main</text>
<line class="cm" x1="380.0" y1="70.0" x2="343.0" y2="70.0"/>
<polygon class="t" fill-opacity="0.45" points="335.0,70.0 343.0,66.0 343.0,74.0"/>
<rect class="fb" x="380" y="138" width="64" height="24" rx="4"/><rect class="c3" x="380" y="138" width="64" height="24" rx="4"/><text class="t tc" x="412" y="155">exp-lr</text>
<line class="cm" x1="380.0" y1="150.0" x2="343.0" y2="150.0"/>
<polygon class="t" fill-opacity="0.45" points="335.0,150.0 343.0,146.0 343.0,154.0"/>
<rect class="fb" x="484" y="138" width="64" height="24" rx="4"/><rect class="c2" x="484" y="138" width="64" height="24" rx="4"/><text class="t tc" x="516" y="155">HEAD</text>
<line class="cm" x1="484.0" y1="150.0" x2="452.0" y2="150.0"/>
<polygon class="t" fill-opacity="0.45" points="444.0,150.0 452.0,146.0 452.0,154.0"/>
<line class="cm dash" x1="230" y1="86" x2="230" y2="93"/><text class="ts tc" x="230" y="106">tag: paper-v1</text>
<text class="ts" x="20" y="25">Mỗi commit trỏ tới commit cha; branch hay tag chỉ là tên gọi của một commit.</text>
</svg>
<figcaption>Hình 2. Một đồ thị commit. Các mũi tên đi từ mỗi commit tới commit cha của nó. <code>main</code> trỏ tới D; branch <code>exp-lr</code> tách ra sau B và trỏ tới F; HEAD cho biết ta đang ở <code>exp-lr</code>, nên commit tiếp theo sẽ là con của F và <code>exp-lr</code> sẽ dời lên commit đó. Tag <code>paper-v1</code> là một con trỏ không bao giờ di chuyển, ở đây đánh dấu commit đứng sau các con số trong một bài báo.</figcaption>
</figure>

Gần như mọi lệnh Git đều thuộc một trong ba loại: tạo một commit mới, di chuyển một con trỏ (một branch hoặc HEAD), hoặc chép file qua lại giữa một commit và thư mục của bạn. Nhớ điều đó thì bạn sẽ dễ đoán được các lệnh bên dưới làm gì.

## Ba nơi chứa thay đổi của bạn {#three-places-your-changes-live}

Giữa các file của bạn và lịch sử có một bước trung gian, gọi là **staging area** (còn gọi là **index**). Nó chứa những gì *commit tiếp theo* sẽ có. Vì vậy một thay đổi đi qua ba nơi, như Hình 3:

1. **Working tree**: các file bình thường trong thư mục của bạn, nơi bạn chỉnh sửa.
2. **Staging area**: bạn chép thay đổi vào đây bằng `git add`.
3. **Repository**: `git commit` biến nội dung staging area thành một commit mới.

<figure class="nb-fig">
<svg viewBox="0 0 620 175" width="620" role="img" aria-label="Working tree, staging area và repository, với git add, git commit và git restore chuyển thay đổi qua lại giữa chúng">
<rect class="fm" x="10" y="40" width="160" height="70" rx="6"/>
<rect class="c1" x="10" y="40" width="160" height="70" rx="6"/>
<text class="tb tc" x="90" y="61">Working tree</text>
<text class="ts tc" x="90" y="77">các file trên đĩa,</text>
<text class="ts tc" x="90" y="90">nơi bạn chỉnh sửa</text>
<rect class="fm" x="230" y="40" width="160" height="70" rx="6"/>
<rect class="c2" x="230" y="40" width="160" height="70" rx="6"/>
<text class="tb tc" x="310" y="61">Staging area</text>
<text class="ts tc" x="310" y="77">(index): những gì</text>
<text class="ts tc" x="310" y="90">commit tới sẽ chứa</text>
<rect class="fm" x="450" y="40" width="160" height="70" rx="6"/>
<rect class="c3" x="450" y="40" width="160" height="70" rx="6"/>
<text class="tb tc" x="530" y="61">Repository</text>
<text class="ts tc" x="530" y="77">(.git): mọi commit,</text>
<text class="ts tc" x="530" y="90">giữ lại lâu dài</text>
<line class="c1" x1="170.0" y1="58.0" x2="222.0" y2="58.0"/>
<polygon class="f1" points="230.0,58.0 222.0,62.0 222.0,54.0"/>
<text class="ts tc" x="200" y="51">add</text>
<line class="c2" x1="390.0" y1="58.0" x2="442.0" y2="58.0"/>
<polygon class="f2" points="450.0,58.0 442.0,62.0 442.0,54.0"/>
<text class="ts tc" x="420" y="51">commit</text>
<line class="cm" x1="230.0" y1="94.0" x2="178.0" y2="94.0"/>
<polygon class="t" fill-opacity="0.45" points="170.0,94.0 178.0,90.0 178.0,98.0"/>
<line class="cm" x1="450.0" y1="94.0" x2="398.0" y2="94.0"/>
<polygon class="t" fill-opacity="0.45" points="390.0,94.0 398.0,90.0 398.0,98.0"/>
<text class="ts tc" x="200" y="132">git restore f</text><text class="ts tc" x="200" y="146">(bỏ hẳn chỉnh sửa)</text>
<text class="ts tc" x="420" y="132">git restore --staged f</text><text class="ts tc" x="420" y="146">(bỏ stage, giữ sửa)</text>
<text class="ts tc" x="310" y="20">git diff so trái với giữa;  git diff --staged so giữa với phải</text>
</svg>
<figcaption>Hình 3. Working tree, staging area và repository. <code>git add</code> chép một thay đổi vào staging area, còn <code>git commit</code> lưu staging area thành một snapshot mới. Theo chiều ngược lại, <code>git restore --staged</code> đưa file ra khỏi staging area (chỉnh sửa của bạn vẫn còn), còn <code>git restore</code> không kèm gì thì ghi đè file trên đĩa bằng phiên bản trong staging area và vứt bỏ chỉnh sửa của bạn.</figcaption>
</figure>

Vậy cần staging area để làm gì? Nó giúp mỗi commit chứa đúng một ý. Sau một ngày làm việc, thư mục của bạn có thể có cùng lúc một bản sửa bug, một kiểu augmentation mới và vài dòng in ra để debug. Bạn stage và commit riêng bản sửa bug, rồi tới augmentation, và để các dòng in ra bên ngoài. Về sau, khi lục lịch sử để tìm "bản sửa được đưa vào lúc nào", bạn sẽ có đúng một commit gọn gàng để tìm và, nếu cần, để hoàn tác.

## Khởi tạo và commit {#starting-and-committing}

Hãy cho Git biết bạn là ai, mỗi máy làm một lần. Mọi commit đều ghi lại tên và email này:

```bash
git config --global user.name  "Alice Example"
git config --global user.email "alice@example.com"
git config --global init.defaultBranch main    # đặt tên branch đầu tiên là "main" trong các repository mới
git config --global core.editor vim            # trình soạn thảo cho lời nhắn commit (xem bài Vim)
```

Tạo một repository mới, hoặc chép một repository có sẵn:

```bash
git init                                       # biến thư mục hiện tại thành repository (tạo .git/)
git clone git@github.com:alice/my-project.git     # hoặc: tải một repository cùng toàn bộ lịch sử của nó
cd my-project
```

Vòng lặp hằng ngày là status, add, commit. Hãy chạy `git status` liên tục: nó cho biết bạn đang ở branch nào, cái gì đã được stage, cái gì đã sửa nhưng chưa stage, và những file nào Git chưa theo dõi.

```bash
git status                     # tôi đang ở đâu, cái gì đã thay đổi?
git add train.py               # stage một file
git add src/                   # stage mọi thay đổi bên trong src/
git add -p                     # duyệt từng đoạn thay đổi (hunk), trả lời y/n: chỉ stage những gì đi cùng nhau
git commit -m "Fix off-by-one in patch sampler"    # commit những gì đã stage, kèm lời nhắn
git commit                     # không có -m: Git mở trình soạn thảo để bạn viết lời nhắn dài hơn
```

Tránh dùng `git add .` cho tới khi file `.gitignore` của bạn đã ổn (xem bên dưới): lệnh này stage mọi thứ trong thư mục, kể cả cái checkpoint 2 GB mà bạn quên là đang nằm ở đó. `git commit -a` thì có nhược điểm ngược lại: nó commit mọi thay đổi trên các file Git đã theo dõi, nhưng không bao giờ thêm file mới, nên module bạn vừa tạo sẽ nằm ngoài commit.

Một lời nhắn commit tốt có dòng đầu ngắn (khoảng 50 ký tự) nói commit đó làm gì, viết ở thể mệnh lệnh ("Add focal loss", chứ không phải "added stuff"), sau đó là một dòng trống và, nếu cần, một đoạn giải thích *vì sao*. Chính phần "vì sao" là thứ bạn sẽ cần sau sáu tháng.

## Đọc lịch sử và diff {#reading-the-history-and-diffs}

```bash
git log --oneline                     # mỗi commit một dòng: hash rút gọn và lời nhắn
git log --oneline --graph --all       # đồ thị commit của mọi branch, vẽ bằng chữ (giống Hình 2)
git log -p --follow -- src/model.py   # các thay đổi của một file kèm diff, kể cả trước khi đổi tên (có thể sót commit từ các branch đã merge)
git show 3f9a1c2                      # một commit: lời nhắn và các thay đổi của nó
git blame src/model.py                # ai sửa mỗi dòng gần nhất, và trong commit nào
```

`git diff` trả lời câu hỏi "cái gì đã thay đổi?", và nó trả lời câu hỏi nào còn tùy vào tham số, theo ba nơi trong Hình 3:

```bash
git diff                  # working tree so với staging area: những sửa đổi bạn CHƯA stage
git diff --staged         # staging area so với commit cuối: những gì commit tiếp theo sẽ chứa
git diff HEAD             # working tree so với commit cuối: mọi thứ kể từ lần commit gần nhất
git diff main exp-lr      # giữa hai branch (hoặc hai commit bất kỳ)
git diff --stat main      # chỉ tóm tắt: những file nào thay đổi và bao nhiêu dòng
```

Một nhầm lẫn thường gặp: bạn `git add` một file và `git diff` bỗng không hiện gì nữa. Thay đổi không biến mất; nó đã chuyển vào staging area, và `git diff --staged` sẽ hiện nó ra.

## Branch {#branches}

Một branch gần như không tốn gì (nó là một file 41 byte chứa một hash), nên hãy dùng một branch cho mỗi thí nghiệm hay mỗi tính năng:

```bash
git switch -c exp-focal-loss     # tạo branch tại commit hiện tại và chuyển sang nó
git branch                       # liệt kê các branch cục bộ; dấu * đánh dấu branch hiện tại
git switch main                  # quay về main: Git ghi lại working tree theo snapshot của main
git branch -d exp-focal-loss     # xóa một branch đã merge (-D để ép xóa; các commit có thể bị mất)
```

`git switch` và `git restore` (Git 2.23, năm 2019) chia nhau công việc của lệnh đa năng cũ hơn là `git checkout`, lệnh mà bạn vẫn sẽ thấy trong các bài hướng dẫn: `git checkout -b name` tương đương `git switch -c name`, và `git checkout -- file` tương đương `git restore file`.

Nếu bạn chuyển branch khi còn thay đổi chưa commit, Git sẽ mang chúng theo khi có thể, và từ chối nếu việc chuyển branch sẽ ghi đè lên chúng. Khi đó, hoặc commit chúng, hoặc tạm cất chúng đi bằng `git stash` (xem bên dưới).

**Đừng chuyển branch khi một job đang chạy.** Python đọc file nguồn của bạn lúc import, và có những đoạn code được import muộn: một module chỉ được nạp lúc đánh giá, hay các tiến trình worker của data loader import lại code của bạn khi chúng khởi động. Nếu bạn `git switch` trong lúc một lần chạy kéo dài ba ngày đang diễn ra, những lần import muộn đó sẽ đọc code của branch *kia*. Thói quen an toàn là dùng một thư mục làm việc thứ hai cho cùng repository:

```bash
git worktree add ../my-project-exp exp-focal-loss    # một thư mục thứ hai đang ở branch exp-focal-loss
cd ../my-project-exp && python train.py ...          # chạy ở đó; tiếp tục sửa main trong thư mục thứ nhất
git worktree remove ../my-project-exp                # khi thí nghiệm đã xong
```

Có hai điều cần biết về thư mục thứ hai này. Lúc mới tạo, nó chỉ có các file được theo dõi, nên những thứ đã ignore như `data/` và `.env` không có ở đó: hãy truyền đường dẫn đầy đủ, hoặc tạo symlink tới chúng (khi đó hãy viết mẫu ignore là `/data`, không có dấu gạch chéo ở cuối, nếu không Git coi symlink là một file mới). Và `git worktree remove` xóa luôn cả thư mục. Lệnh này từ chối nếu còn file đã sửa hoặc chưa được theo dõi, nhưng không nói gì về những file bị ignore, nên một thư mục `checkpoints/` nằm trong `.gitignore` sẽ mất mà không có cảnh báo nào. Hãy ghi output ra một đường dẫn bên ngoài worktree, hoặc chép chúng ra trước.

## Merge và rebase {#merge-and-rebase}

Khi một branch thí nghiệm chạy tốt, các commit của nó cần được đưa vào `main`. Có hai cách, và khác biệt chỉ nằm ở hình dạng của đồ thị.

**Merge** nối hai lịch sử bằng một commit mới có hai cha:

```bash
git switch main
git merge exp-lr            # tạo một merge commit có hai cha là D và F (Hình 2)
```

Nếu `main` chưa di chuyển kể từ lúc branch tách ra thì không có gì để nối: Git chỉ việc dời con trỏ `main` lên đầu branch. Đây gọi là **fast-forward**, và không có merge commit nào được tạo ra.

**Rebase** áp lại các commit của branch bạn lên trên một commit khác, như thể bạn bắt đầu branch đó muộn hơn:

```bash
git switch exp-lr
git rebase main             # E và F được tạo lại thành E' và F' nằm trên D: thành một đường thẳng
```

Rebase tạo ra các commit mới (với hash mới, vì cha của chúng đã đổi) và bỏ lại các commit cũ. Kết quả là một lịch sử gọn gàng, thẳng hàng, nhưng có một quy tắc vàng: **không bao giờ rebase những commit mà người khác đã có**, tức là những commit bạn đã push lên một branch dùng chung.

Giả sử một đồng nghiệp đã pull E và F về, rồi bạn rebase và push E' và F'. Nội dung thay đổi vẫn vậy, nhưng với Git đây là bốn commit khác nhau. Bản của đồng nghiệp vẫn giữ E và F, nên hai lịch sử đã rẽ nhánh, và khi merge chúng lại, mỗi thay đổi bị ghi hai lần. Hãy thoải mái rebase phần việc chưa push của riêng bạn; còn thứ gì đã dùng chung thì merge.

Hình 4 đặt hai kết quả cạnh nhau cho một branch `experiment` tách ra tại C2 trong khi `master` có thêm C3.

<figure class="nb-fig">
<img src="/assets/img/notebook/git-cli-merge-vs-rebase.png" alt="Hai đồ thị commit với các commit C0, C1, C2 nằm trên một đường, rồi C3 trên nhánh master và C4 trên một branch tên experiment, cả hai đều là con của C2. Trên (a): một commit mới C5 có hai cha là C3 và C4, và master trỏ tới C5. Dưới (b): C4 bị tô xám; một commit mới C4-phẩy nằm sau C3 trên một đường thẳng, experiment trỏ tới C4-phẩy và master vẫn trỏ tới C3." width="600" loading="lazy">
<figcaption>Hình 4. Cùng một lịch sử đã rẽ nhánh, được gộp lại theo hai cách. (a) Merge: một commit mới C5 có hai cha là C3 và C4; chỗ rẽ nhánh vẫn hiện rõ trên đồ thị. (b) Rebase: thay đổi của C4 được áp lại lên trên C3 thành một commit mới C4′ với hash mới, tạo thành một đường thẳng; C4 cũ (màu xám) bị bỏ lại, và một lần fast-forward <code>master</code> lên C4′ là xong việc.
<span class="nb-credit">Nguồn: Scott Chacon và Ben Straub, <a href="https://git-scm.com/book/en/v2/Git-Branching-Rebasing">Pro Git</a> (bản 2), Mục 3.6, Hình 36 và 37 (xếp chồng). CC BY-NC-SA 3.0.</span></figcaption>
</figure>

**Xung đột (conflict).** Nếu cả hai bên cùng sửa những dòng giống nhau, Git dừng lại và đánh dấu trong file:

```text
<<<<<<< HEAD
lr = 3e-4
=======
lr = 1e-3
>>>>>>> exp-lr
```

Cách xử lý:

1. **Xác định phía nào là của bạn.** Khi merge, phần phía trên `=======` là của branch hiện tại, phần phía dưới là của branch đang được đưa vào. Khi rebase thì hai phía đổi chỗ cho nhau: `HEAD` là branch mà bạn đang rebase lên, còn phần phía dưới là commit của chính bạn, vì Git đang áp lại lần lượt từng commit của bạn lên trên branch đó.
2. **Sửa file** thành phiên bản bạn muốn, và xóa ba dòng đánh dấu. Ở đây bạn sẽ giữ lại một trong hai dòng `lr`.
3. **Báo cho Git là đã xong**: `git add` file đó, rồi chạy `git commit` (nếu đang merge) hoặc `git rebase --continue` (nếu đang rebase).

Nếu bị rối, `git merge --abort` hoặc `git rebase --abort` sẽ đưa bạn về commit gần nhất. Hãy commit hoặc stash những sửa đổi của mình trước khi bắt đầu: một sửa đổi hay một file mới mà bạn đã `git add` trong lúc xử lý xung đột sẽ bị lệnh abort xóa mất.

## Làm việc với remote {#working-with-remotes}

Một **remote** là một bản sao khác của repository, thường nằm trên GitHub hoặc GitLab, mặc định có tên `origin`. Git giữ các *remote-tracking branch* chỉ-đọc như `origin/main`, ghi lại vị trí các branch của remote vào lần cuối bạn liên lạc với nó.

```bash
git remote -v                    # có những remote nào, và URL của chúng
git fetch                        # tải các commit mới về; cập nhật origin/main, không bao giờ đụng vào file của bạn
git log --oneline main..origin/main    # các commit trên remote mà bạn chưa có
git pull                         # fetch, rồi merge origin/main vào branch của bạn
git pull --rebase                # fetch, rồi rebase các commit chưa push của bạn lên trên thay vì merge
git push                         # đẩy commit của bạn lên và dời branch trên remote tới trước
git push -u origin exp-lr        # lần push đầu của một branch mới: -u ghi nhớ origin/exp-lr là "upstream" của nó
```

`git pull` gồm hai bước, fetch và merge, và tách riêng hai bước khi làm trên server là một thói quen tốt: `git fetch`, xem những gì vừa về, rồi mới merge. Các phiên bản Git gần đây yêu cầu bạn chọn `pull` sẽ làm gì khi hai lịch sử đã rẽ nhánh; `git config --global pull.ff only` là một lựa chọn an toàn, vì nó từ chối merge nếu không phải fast-forward và để bạn tự quyết định.

Nếu `git push` bị từ chối với thông báo "Updates were rejected because the remote contains work that you do not have", nghĩa là ai đó (có thể chính bạn, từ laptop) đã push trước. Lúc này hai lịch sử đã rẽ nhánh, nên một lệnh `git pull` không kèm gì sẽ dừng lại và báo lỗi, cả khi bạn đặt `pull.ff only` lẫn khi để Git ở cấu hình mặc định. Hãy nói rõ muốn gộp thế nào, rồi push lại:

- `git pull --rebase` áp lại các commit chưa push của bạn lên trên các commit mới;
- `git pull --no-rebase` tạo một merge commit.

Đừng vội dùng `git push --force`: lệnh này thay branch trên remote bằng branch của bạn và xóa các commit khác ở đó. Nếu thật sự phải ghi đè (ví dụ sau khi rebase branch của riêng bạn), hãy dùng `git push --force-with-lease`, lệnh này sẽ từ chối nếu remote có commit bạn chưa fetch về.

GitHub không còn chấp nhận mật khẩu tài khoản cho Git qua HTTPS. Hãy dùng SSH key ([[SSH and Remote Servers]]) với URL dạng `git@github.com:...`, hoặc một personal access token.

## Hoàn tác một cách an toàn {#undoing-things-safely}

Git hoàn tác được gần như mọi thứ đã được commit. Nó không thể hoàn tác những gì chưa bao giờ được commit. Mỗi lệnh hoàn tác dưới đây an toàn hay nguy hiểm đều theo đúng quy tắc đó.

| tình huống | lệnh | tác dụng |
|---|---|---|
| bỏ stage một file, giữ chỉnh sửa | `git restore --staged f` | an toàn: staging area chép f từ commit cuối |
| vứt bỏ chỉnh sửa trên một file | `git restore f` | **phá hủy**: chỉnh sửa chưa commit trên f mất vĩnh viễn |
| sửa lời nhắn của commit cuối hoặc thêm một file bị quên | `git commit --amend` | thay thế commit cuối; chỉ dùng trước khi push |
| hoàn tác một commit đã push | `git revert 3f9a1c2` | an toàn: thêm một commit mới làm điều ngược lại |
| lùi branch về trước, giữ thay đổi ở trạng thái đã stage | `git reset --soft HEAD~1` | an toàn: hủy commit, thay đổi vẫn được stage |
| lùi branch về trước, giữ thay đổi trong file | `git reset HEAD~1` | an toàn: chế độ mặc định, `--mixed` |
| lùi branch về trước và xóa mọi thay đổi | `git reset --hard HEAD~1` | **phá hủy** với phần việc chưa commit |

`HEAD~1` nghĩa là "cha của commit hiện tại" (`HEAD~3` lùi lại ba commit). Cả ba chế độ của `reset` đều dời con trỏ của branch hiện tại tới một commit khác; chúng chỉ khác nhau ở chỗ làm cho bao nhiêu phần còn lại khớp theo commit đó:

- `--soft` chỉ dời con trỏ branch. Staging area và các file của bạn giữ nội dung mới hơn, nên trông như thể bạn vừa stage lại mọi thứ.
- `--mixed` (mặc định) đặt lại cả staging area. Các file của bạn vẫn giữ thay đổi, ở trạng thái chưa stage.
- `--hard` ghi đè luôn cả working tree. **Mọi thay đổi chưa commit trong bất kỳ file được theo dõi nào sẽ bị xóa mà không hỏi lại, và Git không khôi phục được.** Trước khi gõ lệnh này, hãy chạy `git status`, và nếu có gì đáng giữ thì `git stash` hoặc commit nó vào một branch tạm trước.

`git clean -fd` xóa các file và thư mục chưa được theo dõi (những thứ Git chưa từng thấy, như các script mới mà bạn chưa add). Việc này cũng không khôi phục được. Hãy chạy `git clean -nd` trước: lệnh này chỉ liệt kê những gì sẽ bị xóa. Đừng bỏ chữ `d`: nếu chỉ gõ `git clean -n`, danh sách sẽ thiếu các thư mục chưa được theo dõi mà `-fd` sẽ xóa.

### Reflog {#the-reflog}

Giả sử bạn đã chạy `git reset --hard HEAD~3` rồi mới nhận ra ba commit đó vẫn cần. Chúng chưa mất đâu. Git giữ một nhật ký mọi vị trí mà HEAD từng đứng, gọi là **reflog**:

```bash
git reflog                       # mọi chỗ HEAD từng đứng, mới nhất trước, ví dụ  a1b2c3d HEAD@{1}: commit: Add focal loss
git switch -c rescue a1b2c3d     # tạo một branch tại commit bị mất: nó đã trở lại
git reset --hard a1b2c3d         # hoặc dời branch hiện tại về đó
```

Các commit không có branch nào trỏ tới vẫn nằm trong cơ sở dữ liệu và trong reflog một thời gian (mặc định khoảng 30 ngày với commit không còn truy cập được, 90 ngày với phần còn lại) trước khi bộ dọn rác (garbage collection) xóa chúng. Vì vậy quy tắc thực tế là: **commit thường xuyên, kể cả phần việc còn dang dở và lộn xộn**. Một trạng thái đã commit gần như luôn tìm lại được; trạng thái chưa commit thì không.

### Tạm cất thay đổi bằng stash {#stashing-changes}

```bash
git stash                 # cất các thay đổi chưa commit trên file được theo dõi và dọn sạch working tree
git stash -u              # như trên, kể cả các file chưa được theo dõi
git stash list            # các stash đã cất
git stash pop             # áp lại stash mới nhất rồi bỏ nó đi (nếu có xung đột, stash được giữ lại)
```

Cách dùng điển hình: bạn đang sửa dở một thay đổi và cần chạy bản `main` sạch để kiểm tra một con số. Stash, chuyển branch, chạy, chuyển về, pop. Stash rất dễ bị quên; với việc gì kéo dài hơn một giờ, một commit trên một branch sẽ rõ ràng hơn.

## .gitignore cho dự án ML {#a-gitignore-for-ml-projects}

Git được thiết kế cho các file văn bản thay đổi bằng những diff nhỏ. Dữ liệu và trọng số mô hình phá vỡ điều đó theo hai cách. Chúng lớn, và mọi phiên bản đều được lưu *vĩnh viễn*: xóa một checkpoint 2 GB ở commit tiếp theo không làm repository nhỏ lại, vì commit cũ vẫn chứa nó, và ai clone dự án cũng phải tải nó về. Các dịch vụ lưu trữ cũng có giới hạn; GitHub từ chối các file lớn hơn 100 MB.

File `.gitignore` ở thư mục gốc của repository liệt kê các mẫu (pattern) mà Git không bao giờ được theo dõi. Một điểm khởi đầu cho dự án deep learning:

```bash
# .gitignore
# dữ liệu và output: để chúng bên ngoài Git, hoặc trên bộ lưu trữ dùng chung
/data/
/outputs/
/checkpoints/
*.pt
*.pth
*.ckpt
*.safetensors
*.h5
*.npy
# công cụ theo dõi thí nghiệm và log
wandb/
runs/
lightning_logs/
# Python và notebook
__pycache__/
*.pyc
.ipynb_checkpoints/
.venv/
# thông tin bí mật
.env
*.key
```

Dấu `/` ở đầu gắn một mẫu với đúng thư mục chứa file `.gitignore`. Nếu không có nó, `data/` khớp với thư mục tên đó ở mọi độ sâu, nên code trong `src/data/` cũng bị bỏ qua: `git status` không bao giờ hiện các file mới ở đó, và ai clone dự án về cũng thiếu chúng.

`git check-ignore -v path/to/file` cho bạn biết dòng nào của file ignore nào đang khớp, rất tiện khi một file bị bỏ qua một cách khó hiểu.

**Nếu file đã được commit**, thêm nó vào `.gitignore` không thay đổi gì, vì việc ignore chỉ ảnh hưởng đến các file chưa được theo dõi. Thay vào đó hãy làm như sau:

1. Giữ một bản sao của file ở ngoài repository. Các bước sau cho thấy vì sao.
2. Thêm file vào `.gitignore`, chạy `git rm --cached file` để ngừng theo dõi nó, rồi commit. Bản trên đĩa của bạn tạm thời vẫn còn.
3. Cẩn thận với các commit cũ. Checkout một commit còn theo dõi file này sẽ ghi đè bản của bạn mà không có cảnh báo, và khi quay lại thì file bị xóa.
4. File sẽ biến mất ở những nơi khác. Lần `git pull` tiếp theo xóa nó ở mọi bản clone khác, kể cả bản trên server.

Làm gì với những thứ bạn đã ignore:

- **Dữ liệu**: ghi lại trong repository nơi dữ liệu nằm và cách nó được tạo ra (một script, một đường dẫn trên bộ lưu trữ dùng chung, một checksum), chứ không lưu chính dữ liệu. Với những tập dữ liệu nhiều gigabyte, đây là lựa chọn duy nhất.
- **File lớn cần quản lý phiên bản**: Git LFS lưu file lớn bên ngoài repository và chỉ giữ các file con trỏ nhỏ bên trong; DVC (Data Version Control) quản lý phiên bản tập dữ liệu và pipeline song song với Git. Cả hai đều đáng xem khi bạn cần nhiều phiên bản của dữ liệu, chứ không chỉ một đường dẫn.
- **Thông tin bí mật** (API key, `WANDB_API_KEY`, thông tin đăng nhập cloud): giữ chúng trong một file `.env` đã được ignore hoặc trong biến môi trường ([[Users, Permissions and Scripts]]). Nếu một thông tin bí mật từng bị push lên, hãy coi như nó đã bị lộ: thu hồi và thay nó *trước tiên*. Xóa nó trong một commit mới không gỡ nó khỏi lịch sử, và viết lại lịch sử (bằng công cụ như `git filter-repo`) cũng không với tới những bản sao mà người khác và các dịch vụ khác đã có.
- **Notebook**: file `.ipynb` lưu cả output, kể cả hình ảnh, bên trong JSON, nên diff rất rối và file cứ phình to. Hãy xóa output trước khi commit, hoặc dùng công cụ như `nbstripout` để làm việc này tự động.

## Một quy trình làm nghiên cứu {#a-research-workflow}

Git sẽ trở thành cuốn sổ ghi chép thí nghiệm nếu bạn giữ vài thói quen. Không thói quen nào mất quá một phút.

**Mỗi thí nghiệm một branch.** Bắt đầu mỗi ý tưởng từ `main` bằng `git switch -c exp/focal-loss`. Commit dần trong lúc làm, với lời nhắn nói rõ bạn đã thử gì. Nếu ý tưởng hiệu quả, merge nó vào `main`; nếu không, giữ branch lại làm hồ sơ, hoặc xóa nó.

**Ghi lại commit trong mỗi lần chạy.** Khi bắt đầu huấn luyện, hãy lưu chính xác hash của commit và việc có thay đổi chưa commit hay không, đặt cạnh config và các metric của lần chạy đó:

```bash
git rev-parse HEAD                  # hash đầy đủ của commit đang được checkout
git rev-parse --short HEAD          # bản rút gọn 7 ký tự
git describe --always --long --dirty  # tag annotated gần nhất (nếu có), số commit từ đó, hash rút gọn; đuôi "-dirty" nếu file được theo dõi đã đổi
git status --porcelain              # không in gì nếu working tree sạch (dễ kiểm tra trong script)
```

Trong Python, cũng làm được như vậy với vài dòng, ghi vào log hoặc config của lần chạy:

```python
import subprocess

def git_state():
    run = lambda *a: subprocess.check_output(["git", *a], text=True).strip()
    return {"commit": run("rev-parse", "HEAD"),
            "dirty": run("status", "--porcelain") != ""}

print(git_state())   # ví dụ {'commit': '3f9a1c2e...', 'dirty': False}
```

Một lần chạy "dirty" không thể tái lập chỉ từ hash, vì hash không bao gồm những chỉnh sửa chưa commit. Có hai cách giải quyết:

- **Commit trước khi chạy.** Một commit tạm cho phần việc dang dở cũng được.
- **Lưu các chỉnh sửa cùng lần chạy**: ghi output của `git diff HEAD` vào thư mục của lần chạy. Diff đó không có những file Git chưa từng thấy (các dòng `??` của `git status --porcelain`), nên hãy chạy `git add -N new_loss.py` cho từng file như vậy trước. Lệnh này chỉ báo cho Git biết là có file, chứ chưa stage nội dung của nó, và nhờ vậy diff sẽ có cả file đó.

Các công cụ theo dõi thí nghiệm như Weights & Biases có thể tự ghi lại commit, nhưng tự log nó cũng chẳng tốn gì.

Nhiều tháng sau, `git switch --detach 3f9a1c2` (hoặc một branch mới tại hash đó) sẽ đưa về đúng code của lần chạy ấy. Detached HEAD chỉ có nghĩa là HEAD trỏ thẳng vào một commit thay vì vào một branch; hãy tạo một branch nếu bạn muốn commit tiếp từ đó.

**Gắn tag cho các commit đứng sau những kết quả đã báo cáo.** Khi một bảng số liệu được đưa vào bài báo, hãy gắn tag cho commit đó:

```bash
git tag -a paper-v1-table2 -m "Numbers in Table 2 of the conference submission"
git push origin paper-v1-table2      # git push thông thường không đẩy tag lên
git tag                              # liệt kê các tag
```

Khi reviewer yêu cầu thêm một ablation, bạn có thể bắt đầu từ đúng đoạn code đó, chứ không phải từ `main` của hôm nay. Thói quen này đi đôi với các thói quen báo cáo trong [[Experiments and Statistics]]: seed, config và commit gộp lại làm cho một lần chạy lặp lại được.

**Tìm commit đã làm hỏng một thứ gì đó.** Nếu validation accuracy ba tuần trước là 0.91 mà giờ chỉ còn 0.86, và ở giữa có bốn mươi commit, `git bisect` sẽ tìm ra thủ phạm bằng tìm kiếm nhị phân, chỉ với khoảng sáu lần chạy thử ($$\lceil \log_2 40 \rceil = 6$$) thay vì bốn mươi:

```bash
git bisect start
git bisect bad                   # commit hiện tại là commit hỏng
git bisect good paper-v1-table2  # commit này từng tốt
# Git checkout một commit ở giữa; kiểm tra nó (một lần eval ngắn), rồi báo cho Git:
git bisect good                  # hoặc: git bisect bad
# ... lặp lại cho tới khi Git in ra "<hash> is the first bad commit"
git bisect run ../quick_eval.sh  # hoặc để Git tự làm các bước: script thoát với mã 0 là tốt, 1 là hỏng
git bisect reset                 # quay về chỗ bạn đã bắt đầu
```

Bài kiểm tra nên nhanh và tất định (deterministic: seed cố định, một tập đánh giá nhỏ cố định); nếu không, nhiễu giữa các lần chạy có thể dẫn việc tìm kiếm đi sai hướng.

**Đồng bộ bản trên server thông qua remote.** Sửa trên laptop, commit, push; trên server thì `git pull`. Tránh sửa cùng một branch ở hai nơi mà không push, và tránh chép code bằng `scp` vòng qua Git: bạn sẽ mất dấu phiên bản nào đã chạy ở đâu. Nếu bạn sửa nhanh gì đó trên server, hãy commit ngay ở đó và push lên, để nó không bị mất khi thư mục scratch bị xóa sạch.

## Tóm tắt nhanh {#cheat-sheet}

Các lệnh dưới đây bao quát gần như mọi việc dùng Git hằng ngày; lệnh nào ghi là phá hủy thì có thể làm mất phần việc chưa commit.

| lệnh | ý nghĩa |
|---|---|
| `git status` | branch, thay đổi đã stage và chưa stage, file chưa được theo dõi |
| `git add -p` | stage từng đoạn thay đổi |
| `git commit -m "msg"` | lưu snapshot đã stage thành một commit |
| `git log --oneline --graph --all` | đồ thị commit của mọi branch |
| `git diff` / `git diff --staged` | thay đổi chưa stage / thay đổi đã stage |
| `git switch -c name` | tạo một branch và chuyển sang nó |
| `git switch name` | chuyển sang một branch đã có |
| `git merge name` | nối một branch vào branch hiện tại |
| `git rebase main` | áp lại các commit chưa push của bạn lên trên main |
| `git fetch` rồi `git pull` | tải các commit mới / tải về và merge chúng |
| `git push -u origin name` | lần push đầu tiên của một branch mới |
| `git restore --staged f` | bỏ stage f, giữ chỉnh sửa |
| `git restore f` | vứt bỏ chỉnh sửa trên f (phá hủy) |
| `git revert hash` | hoàn tác một commit đã push bằng một commit mới |
| `git reset --hard hash` | dời branch và xóa phần việc chưa commit (phá hủy) |
| `git reflog` | mọi vị trí gần đây của HEAD: tìm lại commit bị mất |
| `git stash` / `git stash pop` | tạm cất thay đổi / lấy chúng ra lại |
| `git rev-parse --short HEAD` | hash của commit hiện tại, để ghi vào log lần chạy |
| `git tag -a name -m "msg"` | đánh dấu một commit, ví dụ code đứng sau một bảng trong bài báo |
| `git bisect start` | tìm kiếm nhị phân commit đã làm hỏng một thứ gì đó |

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn sửa `train.py`, chạy `git add train.py`, và giờ `git diff` không in ra gì. Thay đổi của bạn đang ở đâu, và lệnh nào cho thấy nó?</summary>

Nó đang ở staging area. `git diff` không kèm gì so sánh working tree với staging area, mà hai nơi này giờ đã giống nhau; `git diff --staged` so sánh staging area với commit cuối và cho thấy thay đổi đó.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn đã chạy `git reset --hard HEAD~3` rồi mới nhận ra vẫn cần ba commit đó. Làm sao lấy lại chúng?</summary>

Chạy `git reflog`, tìm dòng mà HEAD đứng ở commit mới nhất trong ba commit đó, rồi tạo một branch tại đó bằng `git switch -c rescue <hash>` (hoặc `git reset --hard <hash>` để dời branch hiện tại về đó). Phần việc đã commit còn nằm trong reflog nhiều tuần (xem [Reflog](#the-reflog)); chỉ những chỉnh sửa chưa commit bị `--hard` ghi đè mới mất hẳn.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">`git push` bị từ chối với thông báo "Updates were rejected because the remote contains work that you do not have". Bạn nên làm gì, và không nên làm gì?</summary>

Có người đã push trước, nên hai lịch sử đã rẽ nhánh: hãy `git pull --rebase` (hoặc `git fetch`, xem qua, rồi merge hoặc rebase), giải quyết xung đột nếu có, rồi push lại. Đừng dùng `git push --force`, vì lệnh này thay branch trên remote bằng branch của bạn và xóa các commit bạn chưa thấy.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Accuracy bị tụt ở đâu đó trong 200 commit gần nhất. `git bisect` cần khoảng bao nhiêu lần chạy thử để tìm ra commit hỏng đầu tiên?</summary>

Khoảng 8, vì mỗi lần thử chia đôi khoảng tìm kiếm và $$2^7 = 128 < 200 \le 256 = 2^8$$, nên $$\lceil \log_2 200 \rceil = 8$$. Thử lần lượt từng commit thì có thể mất tới 200 lần chạy.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao chỉ ghi lại `git rev-parse HEAD` là chưa đủ để tái lập một lần chạy được khởi động khi còn chỉnh sửa chưa commit?</summary>

Hash chỉ gọi tên snapshot đã commit; các chỉnh sửa chưa commit không nằm trong đó, nên sau này checkout lại hash ấy sẽ được code khác. Hãy ghi `git status --porcelain` để biết lần chạy đó "dirty" (đuôi `-dirty` của `git describe` bỏ sót các file mới), và hoặc commit trước khi chạy, hoặc lưu `git diff HEAD` cùng lần chạy, sau khi đã `git add -N` các file mới (xem [Một quy trình làm nghiên cứu](#a-research-workflow)).

</details>

## Tìm hiểu thêm {#learn-more}

- [Pro Git](https://git-scm.com/book) của Scott Chacon và Ben Straub, đọc miễn phí trên mạng: chương 2 (cơ bản), chương 3 (branch, gồm cả rebase) và mục 7.7 ("Reset Demystified", phần giải thích rõ ràng nhất về ba chế độ của reset).
- [The Missing Semester of Your CS Education, "Version Control and Git"](https://missing.csail.mit.edu/2026/version-control/): mô hình dữ liệu của Git (blob, tree, commit, reference) trước, rồi mới tới các lệnh, giống như bài này.
- [Git reference manual](https://git-scm.com/docs): tài liệu của mọi lệnh; cũng các trang đó có thể đọc offline bằng `git help <command>`, ví dụ `git help reset`.
- [gitignore documentation](https://git-scm.com/docs/gitignore): các quy tắc viết mẫu (`/`, `*`, `**` và `!` nghĩa là gì), cùng bộ sưu tập mẫu `.gitignore` [github/gitignore](https://github.com/github/gitignore) (mẫu cho Python là một nền tốt để bắt đầu).
