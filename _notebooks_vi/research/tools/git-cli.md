---
title: Git on the Command Line
subtitle: "Dùng Git trên dòng lệnh"
updated: 2027-01-02
order: 2
tags: [tools, git]
aliases: [Git, Branches, Commits]
---
> **Vì sao quan trọng?** Muốn tin một kết quả, bạn cần tạo lại được nó, và để làm vậy bạn cần đúng code cũ. Git là một chương trình giữ lại mọi phiên bản đã lưu của một dự án. Nhờ nó, bạn tìm được code đã tạo ra một lần chạy, thử một ý tưởng trên một *branch* (một nhánh phiên bản riêng) mà không làm hỏng phiên bản đang chạy tốt, và lấy lại code của thứ Ba tuần trước khi một thay đổi hôm nay làm accuracy tụt xuống. Nhiều người chỉ biết vài lệnh Git. Những lệnh còn lại sẽ dễ học hơn khi bạn biết ba thứ mà Git làm việc với: snapshot (ảnh chụp, tức phiên bản đã lưu của cả dự án), con trỏ (cái tên trỏ tới một snapshot), và staging area (nơi bạn chuẩn bị snapshot tiếp theo).

**Cần biết trước:** [[The Shell and the Filesystem]] · [[SSH and Remote Servers]] · [[Vim]] · [[Experiments and Statistics]]<br>**Đọc tiếp:** [[Job Schedulers and Slurm]] · [[CUDA, Drivers and Python Environments]] · [[PyTorch Essentials]] · [[Experiment Tracking and Reproducibility]]
{: .nb-path}

## Git lưu lịch sử thế nào {#how-git-stores-history}

Nhiều người nghĩ Git là một danh sách các thay đổi. Sẽ dễ hơn nếu bạn nghĩ nó là một danh sách các phiên bản đã lưu. Một dự án được Git theo dõi gọi là một **repository** (kho chứa). Đó là một thư mục bình thường, bên trong có một thư mục ẩn `.git`, nơi Git lưu tất cả các phiên bản. Ba từ sau được dùng trong toàn bộ phần còn lại:

- Một **commit** là ảnh chụp (snapshot) của mọi file *được theo dõi* trong dự án (mọi file bạn đã bảo Git theo dõi) tại một thời điểm. Kèm theo đó, Git lưu tác giả, thời gian, một lời nhắn, và ID của commit **cha** (parent), tức snapshot đứng ngay trước nó. File nào không đổi thì không được lưu lại lần nữa, nên nếu bạn sửa một file trong dự án có 1,000 file, commit mới chỉ thêm một file, không phải 1,000.
- Một **hash** là tên của một commit: 40 ký tự, mỗi ký tự là một chữ số hoặc một chữ cái từ a đến f, ví dụ `3f9a1c2…`. (Nó dài 64 ký tự trong những repository dùng định dạng SHA-256 mới hơn, dự kiến là mặc định từ Git 3.0.) Git tính nó từ nội dung của commit và hash của commit cha. Nếu bạn đổi một chữ trong một commit cũ, hash của nó sẽ đổi, nên hash của commit con cũng đổi, và cứ thế tới commit mới nhất. Vì vậy một hash luôn chỉ đúng một phiên bản code, và ta sẽ dùng nó để làm cho thí nghiệm tái lập được. Thường thì 7 ký tự đầu là đủ để gọi tên một commit.
- Một **branch** là một cái tên trỏ tới một commit, commit mới nhất của một nhánh công việc. Branch đầu tiên thường có tên là `main`. Khi bạn tạo một commit mới trên một branch, cha của nó là commit mà branch đang trỏ tới, và cái tên được dời lên commit mới.

Hình 1 so sánh hai cách mà một hệ thống quản lý phiên bản có thể lưu lịch sử.

<figure class="nb-fig">
<img src="/assets/img/notebook/git-cli-deltas-vs-snapshots.png" alt="Hai sơ đồ về năm phiên bản của một dự án gồm các file A, B và C, xếp dọc theo một mũi tên thời gian. Trên (a): mỗi file có chuỗi thay đổi riêng, delta 1, delta 2, chỉ gắn vào những phiên bản mà file đó thay đổi. Dưới (b): mỗi phiên bản là một cột liệt kê cả ba file; những file không đổi so với phiên bản trước được vẽ viền nét đứt, nghĩa là một liên kết tới bản sao đã lưu chứ không phải một bản mới." width="600" loading="lazy">
<figcaption>Hình 1. Hai cách ghi lại lịch sử. (a) Lưu mỗi file thành một chuỗi thay đổi (delta), mô hình của các hệ thống cũ như Subversion: file A được lưu một lần, sau đó chỉ lưu những gì thay đổi trong nó, nên muốn dựng lại phiên bản 5 thì phải áp lần lượt mọi delta của nó. (b) Mô hình của Git: mỗi phiên bản là một snapshot đầy đủ của dự án, và file không thay đổi (nét đứt) không được lưu lại lần nữa mà trỏ tới bản sao giống hệt đã có trong cơ sở dữ liệu.
<span class="nb-credit">Nguồn: Scott Chacon và Ben Straub, <a href="https://git-scm.com/book/en/v2/Getting-Started-What-is-Git%3F">Pro Git</a> (bản 2), Mục 1.3, Hình 4 và 5 (xếp chồng). CC BY-NC-SA 3.0.</span></figcaption>
</figure>

Vì mỗi commit trỏ tới cha của nó, các commit tạo thành một đồ thị: các điểm nối với nhau bằng mũi tên. Đi theo mũi tên luôn dẫn tới những commit cũ hơn và không bao giờ quay lại chỗ xuất phát. Đồ thị như vậy gọi là *đồ thị có hướng không chu trình* (directed acyclic graph, DAG), một cái tên bạn sẽ gặp trong tài liệu của Git. Nếu hai commit có cùng một cha, lịch sử tách thành hai nhánh tại điểm đó. Một lần *merge* nối hai nhánh lại, bằng một commit có hai cha. **HEAD** là thêm một con trỏ nữa: nó cho biết bạn đang ở branch nào, và do đó các file trong thư mục của bạn đến từ commit nào. Commit đó được gọi là đang *checkout*. Hình 2 cho thấy một lịch sử nhỏ, có branch `exp-lr` để thử một learning rate khác.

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
<figcaption>Hình 2. Một đồ thị commit. Các mũi tên đi từ mỗi commit tới commit cha của nó. <code>main</code> trỏ tới D; branch <code>exp-lr</code> tách ra sau B và trỏ tới F; HEAD cho biết ta đang ở <code>exp-lr</code>, nên commit tiếp theo sẽ là con của F và <code>exp-lr</code> sẽ dời lên commit đó. Tag là một cái tên không di chuyển khi bạn commit, khác với branch; ở đây <code>paper-v1</code> đánh dấu commit C, có code đã tạo ra các con số trong một bài báo.</figcaption>
</figure>

Gần như mọi lệnh Git đều thuộc một trong ba loại: tạo một commit mới, di chuyển một con trỏ (một branch hoặc HEAD), hoặc chép file qua lại giữa một commit và thư mục của bạn. Một số lệnh làm hai việc: `git commit` tạo một commit rồi dời branch lên đó. Với mỗi lệnh bên dưới, hãy tự hỏi nó làm việc nào trong ba việc này.

## Ba nơi chứa thay đổi của bạn {#three-places-your-changes-live}

Giữa các file của bạn và lịch sử có một bước trung gian, gọi là **staging area** (còn gọi là **index**). Nó chứa những gì *commit tiếp theo* sẽ có. *Stage* một thay đổi nghĩa là đưa nó vào đó. Vì vậy một thay đổi đi qua ba nơi, như Hình 3:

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

Staging area cho bạn chọn những gì đi vào một commit, nhờ vậy mỗi commit có thể chứa đúng một ý. Sau một ngày làm việc, thư mục của bạn có thể có cùng lúc một bản sửa bug, một kiểu data augmentation mới (một thay đổi ngẫu nhiên trên ảnh huấn luyện, như lật ảnh) và vài dòng in ra để debug. Bạn stage và commit riêng bản sửa bug, rồi tới augmentation, và để các dòng in ra bên ngoài. Nếu về sau augmentation hóa ra làm giảm accuracy, bạn hoàn tác riêng commit đó và bản sửa bug vẫn còn.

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

Những lệnh bạn sẽ dùng nhiều nhất là `git status`, `git add` và `git commit`, theo thứ tự đó. Hãy chạy `git status` trước mỗi lần add và mỗi lần commit: nó cho biết bạn đang ở branch nào, cái gì đã được stage, cái gì đã sửa nhưng chưa stage, và những file nào Git chưa theo dõi.

```bash
git status                     # tôi đang ở đâu, cái gì đã thay đổi?
git add train.py               # stage một file
git add src/                   # stage mọi thay đổi bên trong src/
git add -p                     # hiện từng đoạn dòng thay đổi (một "hunk") và hỏi y/n: chỉ stage những gì đi cùng nhau
git commit -m "Fix off-by-one in patch sampler"    # commit những gì đã stage, kèm lời nhắn
git commit                     # không có -m: Git mở trình soạn thảo để bạn viết lời nhắn dài hơn
```

Tránh dùng `git add .` cho tới khi bạn có file `.gitignore`, danh sách những file Git không nên đụng tới (xem [.gitignore cho dự án ML](#a-gitignore-for-ml-projects)). Lệnh này stage mọi thứ trong thư mục, kể cả cái checkpoint 2 GB (trọng số đã lưu của một mô hình) mà bạn quên là đang nằm ở đó. `git commit -a` bỏ qua bước stage và có thể bỏ sót: nó commit mọi thay đổi trên các file Git đã theo dõi, nhưng không bao giờ thêm file mới, nên nếu bạn vừa tạo `losses.py`, file đó sẽ nằm ngoài commit.

Một lời nhắn commit tốt có dòng đầu ngắn (khoảng 50 ký tự) nói commit đó làm gì, viết như một mệnh lệnh ("Add focal loss", chứ không phải "added stuff"), sau đó là một dòng trống và, nếu cần, một đoạn giải thích *vì sao*. Cái gì đã đổi thì luôn đọc lại được từ chính các file. Lý do thì không, nên hãy viết nó ra.

## Đọc lịch sử và diff {#reading-the-history-and-diffs}

Một *diff* là danh sách các dòng khác nhau giữa hai phiên bản. Git in những dòng bị bỏ với dấu `-` ở đầu và những dòng được thêm với dấu `+`. Ví dụ, đổi một learning rate sẽ hiện thành `-lr = 3e-4` rồi tới `+lr = 1e-3`.

```bash
git log --oneline                     # mỗi commit một dòng: hash rút gọn và lời nhắn
git log --oneline --graph --all       # đồ thị commit của mọi branch, vẽ bằng chữ (giống Hình 2)
git log -p --follow -- src/model.py   # các thay đổi của một file kèm diff, kể cả trước khi đổi tên (có thể sót commit từ các branch đã merge)
git show 3f9a1c2                      # một commit: lời nhắn và các thay đổi của nó
git blame src/model.py                # ai sửa mỗi dòng gần nhất, và trong commit nào
```

`git diff` so sánh hai phiên bản. Hai phiên bản nào thì tùy vào những gì bạn viết phía sau. Ba dạng đầu so sánh ba nơi trong Hình 3 (`HEAD` ở đây là commit cuối):

```bash
git diff                  # working tree so với staging area: những sửa đổi bạn CHƯA stage
git diff --staged         # staging area so với commit cuối: những gì commit tiếp theo sẽ chứa
git diff HEAD             # working tree so với commit cuối: mọi thứ kể từ lần commit gần nhất
git diff main exp-lr      # giữa hai branch (hoặc hai commit bất kỳ)
git diff --stat main      # chỉ tóm tắt: những file nào thay đổi và bao nhiêu dòng
```

Nếu bạn `git add` một file, `git diff` không còn hiện thay đổi của nó nữa. Thay đổi vẫn còn đó: working tree và staging area giờ giữ cùng một phiên bản, nên không có gì khác nhau để hiện. `git diff --staged` sẽ hiện nó ra.

## Branch {#branches}

Tạo một branch không chép file nào của bạn cả. Git chỉ ghi một file nhỏ 41 byte: 40 ký tự của một hash và một dấu xuống dòng. Vì vậy bạn có thể dùng một branch mới cho mỗi thí nghiệm hay mỗi tính năng. Ở đây, ta thử focal loss, một hàm loss đặt trọng số lớn hơn lên những mẫu mà mô hình đoán sai:

```bash
git switch -c exp-focal-loss     # tạo branch tại commit hiện tại và chuyển sang nó
git branch                       # liệt kê các branch cục bộ; dấu * đánh dấu branch hiện tại
git switch main                  # quay về main: Git ghi lại working tree theo snapshot của main
git branch -d exp-focal-loss     # xóa một branch đã merge (-D để ép xóa; các commit có thể bị mất)
```

`git switch` và `git restore` (Git 2.23, năm 2019) làm hai việc mà trước đây một mình `git checkout` đảm nhận: chuyển giữa các branch và khôi phục file. Bạn vẫn sẽ thấy lệnh cũ trong các bài hướng dẫn: `git checkout -b name` tương đương `git switch -c name`, và `git checkout -- file` tương đương `git restore file`.

Giả sử bạn đã sửa `train.py` mà chưa commit, rồi chuyển sang branch khác. Nếu `train.py` giống nhau ở cả hai branch, Git để nguyên file bạn đã sửa, và chỗ sửa đi theo bạn. Nếu hai branch có hai phiên bản khác nhau của nó, việc chuyển sẽ ghi đè lên chỗ sửa, nên Git từ chối. Khi đó, hoặc commit các thay đổi, hoặc tạm cất chúng đi bằng `git stash` (xem bên dưới).

**Đừng chuyển branch khi một job đang chạy.** Python đọc file nguồn của bạn lúc import, và có những đoạn code được import muộn. Một module có thể chỉ được nạp khi lần đánh giá đầu tiên bắt đầu, và các worker của data loader (tiến trình phụ đọc dữ liệu huấn luyện) có thể import lại code của bạn mỗi lần khởi động. Nếu bạn `git switch` trong lúc một lần chạy kéo dài ba ngày đang diễn ra, những lần import muộn đó sẽ đọc code của branch *kia*, và lần chạy trở thành hỗn hợp của hai phiên bản. Để tránh điều này, hãy dùng một thư mục làm việc thứ hai cho cùng repository:

```bash
git worktree add ../my-project-exp exp-focal-loss    # một thư mục thứ hai đang ở branch exp-focal-loss
cd ../my-project-exp && python train.py ...          # chạy ở đó; tiếp tục sửa main trong thư mục thứ nhất
git worktree remove ../my-project-exp                # khi thí nghiệm đã xong
```

Có hai điều cần biết về thư mục thứ hai này. Lúc mới tạo, nó chỉ có các file được theo dõi, nên những file mà Git được bảo bỏ qua, như `data/` và `.env`, không có ở đó. Hãy đưa cho script đường dẫn đầy đủ của dữ liệu, hoặc đặt một symlink trỏ tới dữ liệu trong thư mục thứ hai. (Với symlink, hãy viết dòng trong `.gitignore` là `/data`, không có dấu gạch chéo ở cuối: `/data/` chỉ khớp với thư mục thật, nên Git sẽ coi symlink là một file mới.) Và `git worktree remove` xóa luôn cả thư mục. Lệnh này từ chối nếu còn file đã sửa hoặc chưa được theo dõi, nhưng không nói gì về những file bị ignore, nên một thư mục `checkpoints/` nằm trong `.gitignore` sẽ mất mà không có cảnh báo nào. Hãy ghi output ra một đường dẫn bên ngoài worktree, hoặc chép chúng ra trước.

## Merge và rebase {#merge-and-rebase}

Khi một branch thí nghiệm chạy tốt, các commit của nó cần được đưa vào `main`. Có hai cách, merge và rebase. Thông thường cả hai cho ra cùng các file; chỉ có lịch sử trông khác nhau.

**Merge** nối hai lịch sử bằng một commit mới có hai cha:

```bash
git switch main
git merge exp-lr            # tạo một merge commit có hai cha là D và F (Hình 2)
```

Nếu `main` không có commit mới nào kể từ lúc branch tách ra thì không có gì để nối. Trong Hình 2, đó là trường hợp C và D không tồn tại và `main` vẫn trỏ tới B. Khi đó Git chỉ dời `main` từ B lên F. Việc này gọi là **fast-forward**, và không có merge commit nào được tạo ra.

**Rebase** lấy các thay đổi trong những commit của branch bạn và áp lại từng cái một, bắt đầu từ một commit khác, như thể bạn bắt đầu branch đó muộn hơn:

```bash
git switch exp-lr
git rebase main             # E và F được tạo lại thành E' và F' nằm trên D: thành một đường thẳng
```

Rebase tạo ra các commit mới. E' chứa cùng thay đổi như E, nhưng cha của nó là D thay vì B, và vì hash được tính từ cả hash của commit cha, E' có một hash mới. E và F cũ bị bỏ lại. Lịch sử trở thành một đường thẳng, dễ đọc hơn, nhưng có một quy tắc phải giữ: **không bao giờ rebase những commit mà người khác đã có**, ví dụ những commit bạn đã push (tải lên) vào một branch mà người khác cũng dùng.

Giả sử một đồng nghiệp đã tải E và F về, rồi bạn rebase và push E' và F'. Nội dung thay đổi vẫn vậy, nhưng với Git đây là bốn commit khác nhau. Bản của đồng nghiệp vẫn giữ E và F, nên hai lịch sử đã *rẽ nhánh* (diverge): mỗi bên có những commit mà bên kia không có. Khi merge chúng lại, lịch sử chứa cả E, F, E' và F', tức mỗi thay đổi hai lần. Vì vậy chỉ rebase những commit bạn chưa push, còn lại thì dùng merge.

Hình 4 cho thấy cả hai kết quả với một branch `experiment` tách ra tại C2 trong khi `master` có thêm C3. (`master` là tên thường dùng trước đây của `main`.)

<figure class="nb-fig">
<img src="/assets/img/notebook/git-cli-merge-vs-rebase.png" alt="Hai đồ thị commit với các commit C0, C1, C2 nằm trên một đường, rồi C3 trên nhánh master và C4 trên một branch tên experiment, cả hai đều là con của C2. Trên (a): một commit mới C5 có hai cha là C3 và C4, và master trỏ tới C5. Dưới (b): C4 bị tô xám; một commit mới C4-phẩy nằm sau C3 trên một đường thẳng, experiment trỏ tới C4-phẩy và master vẫn trỏ tới C3." width="600" loading="lazy">
<figcaption>Hình 4. Cùng một lịch sử đã rẽ nhánh, được gộp lại theo hai cách. (a) Merge: một commit mới C5 có hai cha là C3 và C4; chỗ rẽ nhánh vẫn hiện rõ trên đồ thị. (b) Rebase: thay đổi của C4 được áp lại sau C3 thành một commit mới C4′ với hash mới, tạo thành một đường thẳng. C4 cũ (màu xám) bị bỏ lại. <code>master</code> vẫn trỏ tới C3; một lần fast-forward sẽ dời nó lên C4′.
<span class="nb-credit">Nguồn: Scott Chacon và Ben Straub, <a href="https://git-scm.com/book/en/v2/Git-Branching-Rebasing">Pro Git</a> (bản 2), Mục 3.6, Hình 36 và 37 (xếp chồng). CC BY-NC-SA 3.0.</span></figcaption>
</figure>

**Xung đột (conflict).** Nếu hai branch sửa cùng những dòng đó theo hai cách khác nhau, Git không thể biết bạn muốn phiên bản nào. Nó dừng lại và ghi cả hai vào file. Ở đây bạn đang ở `main`, nơi learning rate được đặt là 3e-4, và merge `exp-lr`, nơi nó được đặt là 1e-3:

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

Nếu bị rối, `git merge --abort` hoặc `git rebase --abort` sẽ đưa bạn về commit gần nhất. Hãy commit hoặc stash những sửa đổi của mình trước khi bắt đầu merge. Lệnh abort đưa các file về đúng như trong commit gần nhất, nên một sửa đổi hay một file mới mà bạn đã `git add` trong lúc xử lý xung đột sẽ bị xóa.

## Làm việc với remote {#working-with-remotes}

Một **remote** là một bản sao khác của repository, thường nằm trên một trang web như GitHub hoặc GitLab. Bản mà bạn đã clone về có tên là `origin`. Bản trên máy bạn không tự chạy theo remote. Nó chỉ nhớ những gì đã thấy trong lần liên lạc gần nhất: cái tên `origin/main` đánh dấu commit mà `main` trên remote trỏ tới vào lúc đó. Một cái tên như vậy gọi là *remote-tracking branch*. Bạn không commit lên nó được; chỉ Git mới dời nó.

```bash
git remote -v                    # có những remote nào, và URL của chúng
git fetch                        # tải các commit mới về; cập nhật origin/main, không bao giờ đụng vào file của bạn
git log --oneline main..origin/main    # A..B nghĩa là "có trong B mà không có trong A": các commit mới trên remote
git pull                         # fetch, rồi merge origin/main vào branch của bạn
git pull --rebase                # fetch, rồi rebase các commit chưa push của bạn lên trên thay vì merge
git push                         # đẩy commit của bạn lên và dời branch trên remote tới trước
git push -u origin exp-lr        # lần push đầu của một branch mới: -u nối nó với origin/exp-lr, "upstream" của nó, cho các lần pull và push sau
```

`git pull` gồm hai bước, fetch và merge. Bạn cũng có thể làm từng bước, để xem sẽ có gì thay đổi trước khi nó đụng tới file của bạn: `git fetch`, rồi dòng `git log` ở trên, rồi `git merge origin/main`. Nếu cả bạn lẫn remote đều có commit mới, `git pull` phải merge hoặc rebase, và các phiên bản Git gần đây yêu cầu bạn chọn. Với `git config --global pull.ff only`, pull chỉ chạy khi fast-forward được. Trong mọi trường hợp khác nó dừng lại, và bạn tự quyết định từng lần.

Nếu `git push` bị từ chối với thông báo "Updates were rejected because the remote contains work that you do not have", nghĩa là ai đó (có thể chính bạn, từ laptop) đã push trước. Lúc này hai lịch sử đã rẽ nhánh, nên một lệnh `git pull` không kèm gì sẽ dừng lại và báo lỗi, cả khi bạn đặt `pull.ff only` lẫn khi để Git ở cấu hình mặc định. Hãy nói rõ muốn gộp thế nào, rồi push lại:

- `git pull --rebase` đặt các commit chưa push của bạn sau các commit mới, trên một đường thẳng;
- `git pull --no-rebase` nối hai bên bằng một merge commit.

Đừng dùng `git push --force` để vượt qua thông báo này: lệnh này thay branch trên remote bằng branch của bạn và xóa các commit khác ở đó. Nếu thật sự phải ghi đè (ví dụ sau khi rebase branch của riêng bạn), hãy dùng `git push --force-with-lease`, lệnh này sẽ từ chối nếu remote có commit bạn chưa fetch về.

GitHub không còn chấp nhận mật khẩu tài khoản cho Git qua HTTPS. Hãy dùng SSH key ([[SSH and Remote Servers]]) với URL dạng `git@github.com:...`, hoặc một personal access token: một chuỗi ngẫu nhiên dài mà bạn tạo trên trang GitHub và dùng thay cho mật khẩu.

## Hoàn tác một cách an toàn {#undoing-things-safely}

Git lấy lại được gần như mọi thứ đã được commit, vì nó giữ snapshot. Nó không lấy lại được một chỗ sửa chưa bao giờ được commit, vì nó không có bản sao nào. Trong bảng, *an toàn* nghĩa là không có gì bạn đã viết bị mất, còn *phá hủy* nghĩa là các chỉnh sửa chưa commit bị mất. `HEAD~1` nghĩa là "cha của commit hiện tại", còn `HEAD~3` lùi lại ba commit.

| tình huống | lệnh | tác dụng |
|---|---|---|
| bỏ stage một file, giữ chỉnh sửa | `git restore --staged f` | an toàn: staging area chép f từ commit cuối |
| vứt bỏ chỉnh sửa trên một file | `git restore f` | **phá hủy**: chỉnh sửa chưa commit trên f mất vĩnh viễn |
| sửa lời nhắn của commit cuối hoặc thêm một file bị quên | `git commit --amend` | thay commit cuối bằng một commit mới có hash mới; chỉ dùng trước khi push |
| hoàn tác một commit đã push | `git revert 3f9a1c2` | an toàn: thêm một commit mới gỡ bỏ các thay đổi của `3f9a1c2` |
| lùi branch về trước, giữ thay đổi ở trạng thái đã stage | `git reset --soft HEAD~1` | an toàn: hủy commit, thay đổi vẫn được stage |
| lùi branch về trước, giữ thay đổi trong file | `git reset HEAD~1` | an toàn: chế độ mặc định, `--mixed` |
| lùi branch về trước và xóa mọi thay đổi | `git reset --hard HEAD~1` | **phá hủy** với phần việc chưa commit |

Cả ba chế độ của `reset` đều dời branch hiện tại tới một commit khác. Chúng khác nhau ở chỗ còn đưa những gì về commit đó nữa, staging area và các file trong thư mục của bạn:

- `--soft` chỉ dời con trỏ branch. Staging area và các file của bạn giữ nội dung mới hơn, nên các thay đổi của commit vừa hủy đang được stage và sẵn sàng để commit lại.
- `--mixed` (mặc định) đặt lại cả staging area. Các file của bạn vẫn giữ thay đổi, ở trạng thái chưa stage.
- `--hard` ghi đè luôn cả working tree. **Mọi thay đổi chưa commit trong bất kỳ file được theo dõi nào sẽ bị xóa mà không hỏi lại, và Git không khôi phục được.** Trước khi gõ lệnh này, hãy chạy `git status`, và nếu có gì đáng giữ thì `git stash` hoặc commit nó vào một branch tạm trước.

`git clean -fd` xóa các file và thư mục chưa được theo dõi (những thứ Git chưa từng thấy, như các script mới mà bạn chưa add). Việc này cũng không khôi phục được. Hãy chạy `git clean -nd` trước: lệnh này chỉ liệt kê những gì sẽ bị xóa. Đừng bỏ chữ `d`: nếu chỉ gõ `git clean -n`, danh sách sẽ thiếu các thư mục chưa được theo dõi mà `-fd` sẽ xóa.

### Reflog {#the-reflog}

Giả sử bạn đã chạy `git reset --hard HEAD~3` rồi mới nhận ra ba commit đó vẫn cần. Chúng vẫn tồn tại; chỉ là branch không còn trỏ tới chúng nữa. Git giữ một danh sách mọi commit mà HEAD từng trỏ tới, gọi là **reflog**, và bạn tìm được hash của chúng ở đó:

```bash
git reflog                       # mọi chỗ HEAD từng đứng, mới nhất trước, ví dụ  a1b2c3d HEAD@{1}: commit: Add focal loss
git switch -c rescue a1b2c3d     # tạo một branch tại commit bị mất: nó đã trở lại
git reset --hard a1b2c3d         # hoặc dời branch hiện tại về đó
```

Git không giữ những commit như vậy mãi mãi. Mặc định, mục ghi về một commit không còn đi tới được từ branch nằm trong reflog khoảng 30 ngày, còn các mục khác 90 ngày. Sau đó, việc dọn dẹp của Git (gọi là garbage collection) có thể xóa commit đó. Vì vậy hãy **commit thường xuyên, kể cả phần việc còn dang dở**. Thứ bạn đã commit tuần trước thì tìm lại được; thứ bạn chưa bao giờ commit thì không.

### Tạm cất thay đổi bằng stash {#stashing-changes}

*Stash* là cất tạm các thay đổi sang một bên mà không tạo commit trên branch của bạn:

```bash
git stash                 # cất các thay đổi chưa commit trên file được theo dõi và dọn sạch working tree
git stash -u              # như trên, kể cả các file chưa được theo dõi
git stash list            # các stash đã cất
git stash pop             # áp lại stash mới nhất rồi bỏ nó đi (nếu có xung đột, stash được giữ lại)
```

Ví dụ, bạn đang sửa dở một thay đổi và cần chạy bản `main` sạch để kiểm tra một con số: stash, chuyển sang `main`, chạy, chuyển về, pop. `git status` và `git log --oneline` không nhắc bạn rằng đang có stash, nên rất dễ quên. Nếu chưa quay lại thay đổi đó sớm, hãy tạo một commit trên một branch.

## .gitignore cho dự án ML {#a-gitignore-for-ml-projects}

Git được làm cho các file văn bản như code, vốn nhỏ. Dữ liệu và trọng số mô hình thì lớn, và mọi phiên bản bạn commit đều nằm trong lịch sử *vĩnh viễn*. Xóa một checkpoint 2 GB ở commit tiếp theo không làm repository nhỏ lại, vì commit cũ vẫn chứa nó, và ai clone dự án cũng phải tải nó về. Các dịch vụ lưu trữ cũng có giới hạn; GitHub từ chối các file lớn hơn 100 MB.

File `.gitignore` ở thư mục gốc của repository liệt kê các mẫu (pattern), và Git bỏ qua mọi file mới khớp với một trong các mẫu đó. Ví dụ, `*.pt` khớp với mọi file có tên kết thúc bằng `.pt`. Một điểm khởi đầu cho dự án deep learning:

```bash
# .gitignore
# dữ liệu, output, trọng số mô hình (.pt, .pth, .ckpt, .safetensors) và mảng số (.h5, .npy)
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

- **Dữ liệu**: ghi lại trong repository nơi dữ liệu nằm và cách nó được tạo ra (một script, một đường dẫn trên bộ lưu trữ dùng chung, một checksum), chứ không lưu chính dữ liệu. Checksum là một chuỗi ngắn được tính từ nội dung của file; nếu sang năm nó vẫn vậy thì file cũng vẫn vậy.
- **File lớn cần quản lý phiên bản**: nếu bạn cần nhiều phiên bản của dữ liệu chứ không chỉ đường dẫn, có hai công cụ làm việc cùng Git. Git LFS (Large File Storage) giữ các file lớn trong một kho riêng và đặt trong repository một file văn bản nhỏ trỏ tới chúng. DVC (Data Version Control) làm điều tương tự cho cả tập dữ liệu, và còn ghi lại các bước đã tạo ra nó.
- **Thông tin bí mật** (mật khẩu, và API key như `WANDB_API_KEY`, tức chuỗi ký tự cho phép một chương trình đăng nhập vào một dịch vụ thay bạn): giữ chúng trong một file `.env` đã được ignore hoặc trong biến môi trường ([[Users, Permissions and Scripts]]). Nếu một thông tin bí mật từng bị push lên, hãy coi như nó đã bị lộ: thu hồi và thay nó *trước tiên*. Xóa nó trong một commit mới không gỡ nó khỏi lịch sử, và viết lại lịch sử (bằng công cụ như `git filter-repo`) cũng không với tới những bản sao mà người khác và các dịch vụ khác đã có.
- **Notebook**: file `.ipynb` là một file văn bản chứa code cùng với output của nó, kể cả hình ảnh. Nếu bạn chạy lại notebook mà không sửa code, file vẫn thay đổi, nên diff đầy output thay vì code. Hãy xóa output trước khi commit, hoặc dùng công cụ như `nbstripout` để làm việc này tự động.

## Một quy trình làm nghiên cứu {#a-research-workflow}

Với các thói quen dưới đây, lịch sử Git cũng trở thành bản ghi chép các thí nghiệm của bạn.

**Mỗi thí nghiệm một branch.** Bắt đầu mỗi ý tưởng từ `main` bằng `git switch -c exp/focal-loss`. Commit dần trong lúc làm, với lời nhắn nói rõ bạn đã thử gì. Nếu ý tưởng hiệu quả, merge nó vào `main`; nếu không, giữ branch lại làm hồ sơ, hoặc xóa nó.

**Ghi lại commit trong mỗi lần chạy.** Khi bắt đầu huấn luyện, hãy lưu chính xác hash của commit và việc có thay đổi chưa commit hay không, đặt cạnh config (các thiết lập, như learning rate) và các metric (kết quả, như accuracy) của lần chạy đó:

```bash
git rev-parse HEAD                  # hash đầy đủ của commit đang được checkout
git rev-parse --short HEAD          # bản rút gọn 7 ký tự
git describe --always --long --dirty  # ví dụ v1.0-3-g3f9a1c2-dirty: 3 commit sau tag v1.0, commit 3f9a1c2 (chữ g nghĩa là git), file được theo dõi đã bị sửa
git status --porcelain              # không in gì nếu working tree sạch (dễ kiểm tra trong script)
```

Một script huấn luyện có thể làm điều tương tự từ Python. Hàm dưới đây chạy hai lệnh Git ở trên và trả về hash cùng việc working tree có thay đổi chưa commit hay không. Hãy ghi kết quả của nó vào log hoặc config của lần chạy:

```python
import subprocess

def git_state():
    run = lambda *a: subprocess.check_output(["git", *a], text=True).strip()
    return {"commit": run("rev-parse", "HEAD"),
            "dirty": run("status", "--porcelain") != ""}

print(git_state())   # ví dụ {'commit': '3f9a1c2e...', 'dirty': False}
```

Một lần chạy được gọi là *dirty* nếu nó bắt đầu khi còn chỉnh sửa chưa commit. Chỉ hash thôi thì không đủ để tái lập nó, vì hash không bao gồm những chỉnh sửa đó. Bạn có thể làm một trong hai việc:

- **Commit trước khi chạy.** Một commit tạm cho phần việc dang dở cũng được.
- **Lưu các chỉnh sửa cùng lần chạy**: ghi output của `git diff HEAD` vào thư mục của lần chạy. Diff đó không có những file Git chưa từng thấy (các dòng `??` của `git status --porcelain`), nên hãy chạy `git add -N new_loss.py` cho từng file như vậy trước. Lệnh này chỉ báo cho Git biết là có file, chứ chưa stage nội dung của nó, và nhờ vậy diff sẽ có cả file đó.

Các công cụ theo dõi thí nghiệm như Weights & Biases (dịch vụ gom các thiết lập và kết quả của những lần chạy) có thể tự ghi lại commit. Bạn cũng nên tự log nó, để hash có mặt ngay trong thư mục của lần chạy.

Nhiều tháng sau, `git switch --detach 3f9a1c2` sẽ đưa về đúng code của lần chạy ấy. Khi đó Git báo "detached HEAD": HEAD trỏ thẳng vào một commit chứ không vào một branch. Bạn có thể xem và chạy code. Nếu muốn commit, hãy tạo một branch trước bằng `git switch -c name`; nếu không, sẽ không có branch nào trỏ tới các commit mới của bạn.

**Gắn tag cho các commit đứng sau những kết quả đã báo cáo.** Khi một bảng số liệu được đưa vào bài báo, hãy gắn tag cho commit đó:

```bash
git tag -a paper-v1-table2 -m "Numbers in Table 2 of the conference submission"
git push origin paper-v1-table2      # git push thông thường không đẩy tag lên
git tag                              # liệt kê các tag
```

Về sau, reviewer có thể yêu cầu thêm một ablation, tức một lần chạy bỏ đi một phần của phương pháp. Khi đó bạn bắt đầu được từ đúng code của bảng, chứ không phải từ `main` của hôm nay, vốn đã thay đổi. Chỉ commit thôi thì chưa lặp lại được một lần chạy. Bạn còn cần config và random seed của nó, con số cố định các lựa chọn ngẫu nhiên ([[Experiments and Statistics]]).

**Tìm commit đã làm hỏng một thứ gì đó.** Nếu validation accuracy ba tuần trước là 0.91 mà giờ chỉ còn 0.86, và ở giữa có bốn mươi commit, thì một trong bốn mươi commit đó đã gây ra chuyện này. `git bisect` tìm ra nó mà không cần thử hết. Nó chọn một commit ở giữa để bạn thử. Nếu commit đó vẫn tốt, nguyên nhân nằm trong 20 commit phía sau; nếu đã hỏng, nguyên nhân nằm trong 20 commit đầu. Mỗi lần thử chia đôi phần còn lại: 40, 20, 10, 5, 3, 2, 1. Như vậy là sáu lần thử thay vì có thể tới bốn mươi. Tổng quát, $$n$$ commit cần khoảng $$\lceil \log_2 n \rceil$$ lần thử, tức số lần chia đôi cho tới khi còn một commit, làm tròn lên, và $$\lceil \log_2 40 \rceil = 6$$:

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

Bài kiểm tra nên nhanh và lần nào cũng cho cùng kết quả (seed cố định, một tập đánh giá nhỏ cố định). Nếu accuracy lên xuống giữa các lần chạy, một commit tốt có thể trông như hỏng, và từ đó trở đi việc tìm kiếm diễn ra trong nửa sai.

**Đồng bộ bản trên server thông qua remote.** Sửa trên laptop, commit, push; trên server thì `git pull`. Tránh sửa cùng một branch ở hai nơi mà không push, và tránh chép code lên server bằng `scp`: khi đó Git không biết phiên bản nào đã chạy ở đó. Nếu bạn sửa nhanh gì đó trên server, hãy commit ngay ở đó và push lên. Nhiều cluster thường xuyên xóa các file cũ trong thư mục scratch (vùng đĩa lớn, tạm thời), và một chỗ sửa chỉ có ở đó sẽ bị mất.

## Tóm tắt nhanh {#cheat-sheet}

Các lệnh trong bài, gom lại một chỗ. Lệnh nào ghi là phá hủy thì có thể làm mất phần việc chưa commit.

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
| `git rebase main` | áp lại các commit chưa push của bạn sau commit mới nhất của main |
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

Khoảng 8, vì mỗi lần thử chia đôi số commit còn lại, nên $$k$$ lần thử đủ cho $$2^k$$ commit. Bảy lần thì thiếu còn tám lần thì đủ: $$2^7 = 128 < 200 \le 256 = 2^8$$, nên $$\lceil \log_2 200 \rceil = 8$$. Thử lần lượt từng commit thì có thể mất tới 200 lần chạy.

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
