---
title: Vim
updated: 2027-01-01
order: 1
tags: [tools, vim]
aliases: [Vi, Neovim, Vim Motions]
---

> **Vì sao quan trọng?** Sớm hay muộn bạn cũng sẽ phải sửa một file trên một server không có trình soạn thảo đồ họa: một file cấu hình trong `/etc`, một script huấn luyện trên một compute node, hay lời nhắn mà `git commit` mở ra cho bạn. Gần như máy Linux nào cũng có cài sẵn một bản `vi`, và trên nhiều máy, Vim chính là trình soạn thảo mà `git` mở ra. Chỉ cần mười phút học Vim là bạn có thể vào và ra khỏi bất kỳ file nào một cách an toàn. Vài tuần luyện tập sẽ biến "ngôn ngữ soạn thảo" nhỏ gọn của nó thành cách nhanh nhất để sửa code qua SSH.

**Cần biết trước:** [[The Shell and the Filesystem]] · [[SSH and Remote Servers]]<br>**Đọc tiếp:** [[Git on the Command Line]] · [[tmux and Long-Running Jobs]]
{: .nb-path}

## Vì sao cần một trình soạn thảo trong terminal {#why-an-editor-in-the-terminal}

Qua SSH, bạn chỉ có một terminal: một lưới ký tự và một bàn phím. Không có cửa sổ nào để mở bằng chuột. Bạn có ba lựa chọn: sửa trên laptop rồi chép file sang (chậm, và dễ bị lệch phiên bản), dùng một công cụ sửa từ xa như VS Code Remote-SSH (rất tốt khi chạy được, nhưng nó cần một tiến trình server trên máy từ xa và thường bị chặn trên các compute node), hoặc dùng một trình soạn thảo chạy *ngay bên trong* terminal. Vim là lựa chọn tiêu chuẩn cho cách cuối cùng này.

- `vi` được Bill Joy viết năm 1976. Nó là một phần của chuẩn POSIX, nên gần như hệ Unix nào cũng có một phiên bản của nó.
- Vim ("Vi IMproved", Bram Moolenaar, 1991) là thứ bạn thường nhận được khi gõ `vi` hoặc `vim` trên Linux ngày nay.
- Neovim (2014) là một nhánh (fork) hiện đại của Vim, có cùng các phím, cấu hình mặc định tốt hơn và hỗ trợ viết script bằng Lua. Mọi thứ trong bài này đều dùng được trên cả hai.

Trên một server Ubuntu mới cài, `vi` có thể là một bản rút gọn tên là vim-tiny (không tô màu cú pháp, undo hạn chế). Nếu bạn có quyền admin, `sudo apt install vim` sẽ cho bạn bản đầy đủ; nếu không, hãy nhờ admin, hoặc cứ dùng bản đang có, vì các phím cốt lõi vẫn giống nhau.

Lý do thứ hai để học Vim là tốc độ. Phần lớn trình soạn thảo được thiết kế xoay quanh việc gõ chữ. Vim được thiết kế xoay quanh việc *sửa* văn bản đã có sẵn, mà đó lại là phần lớn công việc của lập trình viên. Thay vì bôi đen văn bản bằng chuột, bạn mô tả thay đổi bằng vài phím: `ci"` nghĩa là "sửa phần bên trong dấu ngoặc kép", `dap` nghĩa là "xóa một đoạn". Ý tưởng đó, một ngôn ngữ nhỏ để mô tả các thao tác sửa, là thứ khiến Vim đáng để bỏ công học, và cũng là chủ đề chính của bài này.

## Mở, sửa, lưu và thoát {#opening-editing-saving-and-quitting}

Hãy bắt đầu với năm điều giúp bạn thoát khỏi rắc rối. Mở một file:

```bash
vim train.py          # mở (hoặc tạo) train.py
vim +42 train.py      # mở và đặt con trỏ ở dòng 42 (tiện khi có số dòng từ một traceback)
view config.yaml      # mở ở chế độ chỉ đọc, để bạn không lỡ tay sửa nó
```

Bạn sẽ ở **chế độ Normal** (Normal mode), nơi mỗi phím là một lệnh chứ không phải là chữ. Đó là lý do lần đầu gõ vào Vim, mọi thứ diễn ra rất lạ: `d`, `x` và `u` xóa và undo thay vì hiện lên màn hình. Để gõ chữ:

1. Nhấn `i`. Dòng dưới cùng hiện `-- INSERT --`. Lúc này các phím sẽ chèn chữ vào.
2. Nhấn `Esc` để quay về chế độ Normal. Khi không chắc chắn, cứ nhấn `Esc`. Nhấn hai lần cũng không sao.
3. Gõ `:w` rồi Enter để ghi (lưu). Dấu `:` mở một dòng lệnh ở cuối màn hình.
4. Gõ `:q` rồi Enter để thoát. `:wq` (hoặc `:x`, hoặc `ZZ`) lưu rồi thoát.
5. Gõ `:q!` rồi Enter để thoát và bỏ hết các thay đổi. Hãy dùng nó mỗi khi bạn bị lạc.

Nếu Vim không chịu thoát và báo `E37: No write since last change`, nghĩa là bạn còn chỉnh sửa chưa lưu: chọn `:wq` hoặc `:q!`. Nếu bạn đã mở nhiều file, `:qa!` thoát tất cả.

Ba cái bẫy chẳng liên quan gì đến các chế độ của Vim:

- **Màn hình bị đơ.** Nếu bạn nhấn `Ctrl-s` theo thói quen, nhiều terminal sẽ ngừng hiển thị output (một tính năng điều khiển luồng cũ gọi là XOFF). Không có gì hỏng cả: nhấn `Ctrl-q` để tiếp tục.
- **Cảnh báo swap file.** Vim giữ các thay đổi chưa lưu trong một swap file ẩn (`.train.py.swp`). Nếu bạn mở một file và thấy `E325: ATTENTION Found a swap file`, thì hoặc file đó đang được mở trong một Vim khác (có thể trong một cửa sổ tmux bị bỏ quên, xem [[tmux and Long-Running Jobs]]), hoặc một phiên làm việc trước đã bị sập. Nhấn `q` để thoát rồi đi tìm cái Vim kia, hoặc `r` để khôi phục các thay đổi chưa lưu. Vim chỉ đưa ra lựa chọn `d` để xóa swap file khi tiến trình đã tạo ra nó không còn nữa. Đừng chọn bừa "Edit anyway" trong một dự án dùng chung: hai trình soạn thảo trên một file nghĩa là lần lưu của người này sẽ lặng lẽ ghi đè lên lần lưu của người kia.
- **Phím mũi tên lại gõ ra chữ.** Trong vim-tiny được mở bằng lệnh `vi`, nhấn một phím mũi tên ở chế độ Insert sẽ mở ra một dòng mới có một chữ cái lạ (`A` tới `D`) thay vì di chuyển con trỏ, vì trình soạn thảo này đang bắt chước `vi` nguyên bản. Nhấn `Esc` rồi gõ `:set nocompatible` để tắt kiểu đó đi, hoặc chỉ di chuyển trong chế độ Normal, nơi phím mũi tên vẫn dùng được.

## Vì sao Vim có các chế độ {#why-vim-has-modes}

Một trình soạn thảo thông thường chỉ có một chế độ: phím nào cũng gõ ra một ký tự, còn các lệnh thì cần phím bổ trợ (`Ctrl-Shift-K`) hoặc chuột. Vim dành cả bàn phím cho các lệnh trong chế độ Normal, nên những thao tác hay dùng nhất chỉ là một phím đơn, không cần Shift: `w` nhảy một từ, `x` xóa một ký tự, `.` lặp lại thay đổi vừa rồi. Bạn gõ chữ trong những đợt ngắn, rồi quay về chế độ Normal để di chuyển và sửa. Hình 1 cho thấy bốn chế độ bạn sẽ dùng.

<figure class="nb-fig">
<svg viewBox="0 0 560 265" width="560" role="img" aria-label="Các chế độ của Vim: Normal ở giữa, Insert, Visual và Command-line xung quanh, cùng các phím để chuyển qua lại giữa chúng">
<rect class="fm" x="10" y="80" width="120" height="50" rx="6"/>
<rect class="c2" x="10" y="80" width="120" height="50" rx="6"/>
<text class="tb tc" x="70" y="101">Insert</text>
<text class="ts tc" x="70" y="117">gõ chữ</text>
<rect class="fm" x="220" y="80" width="120" height="50" rx="6"/>
<rect class="c1" x="220" y="80" width="120" height="50" rx="6"/>
<text class="tb tc" x="280" y="101">Normal</text>
<text class="ts tc" x="280" y="117">di chuyển, xóa, chép</text>
<rect class="fm" x="430" y="80" width="120" height="50" rx="6"/>
<rect class="c3" x="430" y="80" width="120" height="50" rx="6"/>
<text class="tb tc" x="490" y="101">Visual</text>
<text class="ts tc" x="490" y="117">chọn rồi thao tác</text>
<rect class="fm" x="190" y="200" width="180" height="50" rx="6"/>
<rect class="cm" x="190" y="200" width="180" height="50" rx="6"/>
<text class="tb tc" x="280" y="221">Command-line</text>
<text class="ts tc" x="280" y="237">:w  :q  :%s  /search</text>
<line class="c1" x1="220.0" y1="96.0" x2="138.0" y2="96.0"/>
<polygon class="f1" points="130.0,96.0 138.0,92.0 138.0,100.0"/>
<text class="ts tc" x="175" y="89">i  a  A  o</text>
<line class="c2" x1="130.0" y1="116.0" x2="212.0" y2="116.0"/>
<polygon class="f2" points="220.0,116.0 212.0,120.0 212.0,112.0"/>
<text class="ts tc" x="175" y="133">Esc</text>
<line class="c1" x1="340.0" y1="96.0" x2="422.0" y2="96.0"/>
<polygon class="f1" points="430.0,96.0 422.0,100.0 422.0,92.0"/>
<text class="ts tc" x="385" y="89">v  V  Ctrl-v</text>
<line class="c3" x1="430.0" y1="116.0" x2="348.0" y2="116.0"/>
<polygon class="f3" points="340.0,116.0 348.0,112.0 348.0,120.0"/>
<text class="ts tc" x="385" y="133">Esc, hoặc d y &gt;</text>
<line class="c1" x1="265.0" y1="130.0" x2="265.0" y2="192.0"/>
<polygon class="f1" points="265.0,200.0 261.0,192.0 269.0,192.0"/>
<text class="ts" x="257" y="170" text-anchor="end">:  /  ?</text>
<line class="cm" x1="295.0" y1="200.0" x2="295.0" y2="138.0"/>
<polygon class="t" fill-opacity="0.45" points="295.0,130.0 299.0,138.0 291.0,138.0"/>
<text class="ts" x="303" y="170">Enter hoặc Esc</text>
<text class="ts tc" x="280" y="40">Bạn bắt đầu ở chế độ Normal, và mọi chế độ khác đều quay về đó.</text>
</svg>
<figcaption>Hình 1. Các chế độ chính của Vim. Chế độ Normal là "nhà": chế độ Insert để gõ chữ, chế độ Visual để chọn một vùng trước khi thao tác trên nó, còn Command-line (dòng lệnh) dành cho các lệnh ex (<code>:w</code>, <code>:%s</code>) và tìm kiếm. <code>Esc</code> luôn đưa bạn về nhà.</figcaption>
</figure>

Các cách thông dụng để vào chế độ Insert chỉ khác nhau ở chỗ con trỏ được đặt ở đâu trước:

```text
i    insert before the cursor          a    append after the cursor
I    insert at the first non-blank     A    append at the end of the line
o    open a new line below             O    open a new line above
```

`i` chèn trước con trỏ, `a` chèn sau con trỏ; `I` chèn ở ký tự đầu tiên không phải khoảng trắng của dòng, `A` chèn ở cuối dòng; `o` mở một dòng mới bên dưới, `O` mở một dòng mới bên trên. Nên học ngay `A` và `o`: "thêm gì đó vào cuối dòng này" và "thêm một dòng sau dòng này" là những thao tác sửa hay gặp nhất khi viết code.

## Di chuyển {#moving-around}

Trong chế độ Normal, con trỏ di chuyển bằng các *motion*. Những motion nên học trước tiên:

```text
h j k l        left, down, up, right (the arrow keys also work)
w  b  e        next word start, back to a word start, end of the word
W  B  E        the same, but a "WORD" is anything between spaces (x.shape[0] is one WORD)
0  ^  $        start of line, first non-blank character, end of line
gg  G          first line, last line;  42G  goes to line 42
f(  t(         jump onto / just before the next "(" on this line;  ;  repeats the jump
%              jump to the matching bracket: ( ) [ ] { }
/loss          search forward for "loss";  n  next match,  N  previous;  ?  searches backward
*              search for the word under the cursor
Ctrl-d Ctrl-u  half a page down / up
```

Nói ngắn gọn: `h j k l` là trái, xuống, lên, phải (phím mũi tên cũng dùng được); `w b e` nhảy tới đầu từ kế tiếp, lùi về đầu từ, tới cuối từ; `W B E` cũng vậy nhưng tính theo "WORD", tức mọi thứ nằm giữa hai dấu cách; `0 ^ $` là đầu dòng, ký tự đầu tiên không phải khoảng trắng, cuối dòng; `gg G` là dòng đầu, dòng cuối, còn `42G` tới dòng 42; `f(` nhảy lên, `t(` nhảy tới ngay trước dấu "(" kế tiếp trên dòng, và `;` lặp lại cú nhảy; `%` nhảy tới dấu ngoặc tương ứng; `/loss` tìm "loss" về phía trước, `n` tới kết quả kế tiếp, `N` về kết quả trước, còn `?` tìm ngược lại; `*` tìm từ đang nằm dưới con trỏ; `Ctrl-d Ctrl-u` cuộn xuống / lên nửa trang.

Vì sao lại là `hjkl`? Terminal của Bill Joy, chiếc ADM-3A, in các mũi tên lên chính những phím đó. Chúng được giữ lại vì nằm ngay dưới tay phải của bạn: bạn không bao giờ phải rời hàng phím cơ sở. Bạn không bắt buộc phải dùng chúng; phím mũi tên vẫn chạy. Nhưng tốc độ thật sự nằm ở các motion theo từ và theo tìm kiếm. Muốn tới `learning_rate` ở ba dòng phía dưới, bạn chỉ cần gõ `/lea` và Enter, chứ không phải nhấn mũi tên hai mươi lần.

Với `w`, `b` và `e`, thế nào được tính là một "từ"? Một chuỗi liên tiếp các chữ cái, chữ số và dấu gạch dưới, hoặc một chuỗi liên tiếp các ký tự còn lại không phải khoảng trắng. Vì vậy `model.train()` gồm bốn từ: `model`, `.`, `train`, `()`. Một dòng trống cũng được tính là một từ. Các phiên bản viết hoa (`W`, `B`, `E`) coi mọi thứ giữa hai dấu cách là một WORD, và trong code đó thường là điều bạn muốn.

Phần lớn motion nhận một **số đếm** (count): `5j` đi xuống năm dòng, `3w` đi ba từ. Với `:set relativenumber` (có trong file vimrc bên dưới), lề trái hiện khoảng cách từ mỗi dòng tới con trỏ, nên bạn đọc được ngay số đếm trên màn hình.

Motion tiết kiệm được bao nhiêu? Hình 2 đếm thử trên một file thật: số phím ít nhất để đưa con trỏ tới một từ đích, khi có và khi không dùng motion.

<figure class="nb-fig">
<img src="/assets/img/notebook/vim-keystrokes.png" alt="Hai panel. a: phân phối tích lũy của số phím cần cho 600 lần di chuyển ngẫu nhiên từ một vị trí con trỏ tới đầu một từ cách xa tối đa 30 dòng, trong một script huấn luyện Python dài 336 dòng. Có motion, mọi lần di chuyển mất từ 1 đến 7 phím và trung vị là 4; chỉ dùng h j k l, mỗi lần mất từ 2 đến 138 phím và trung vị là 25. b: số phím trung vị theo số dòng giữa con trỏ và đích: với h j k l, trung vị tăng từ 10 khi cùng dòng lên 34 khi cách 26 đến 30 dòng; với motion, nó luôn nằm trong khoảng 2 đến 5." loading="lazy">
<figcaption>Hình 2. Số phím ít nhất để tới một từ, với 600 lần di chuyển ngẫu nhiên trong một file Python 336 dòng. (a) Chỉ với <code>h j k l</code>, lần di chuyển trung vị mất 25 phím; thêm số đếm, motion theo từ và <code>f</code>/<code>t</code> thì chỉ còn 4. (b) Số phím mũi tên tăng theo khoảng cách, tới 34 phím khi cách 26 đến 30 dòng, còn motion chỉ ở mức 2 đến 5: có số đếm thì nhảy 20 dòng (<code>20j</code>) mất 3 phím. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: train.py từ nanoGPT của Karpathy (2022, giấy phép MIT). Hình vẽ riêng cho notebook này (tính toán).</span></figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="vim-motions" data-config='{}'></div>
<figcaption>Thử xem: bấm vào đoạn văn bản (hoặc dùng Tab để tới đó) rồi gõ phím Vim; ô này chỉ nhận phím khi đang được chọn. Di chuyển bằng w, b, e, 0 và $, rồi thử 3w, dw, d2w, cw (gõ một từ, rồi Esc), x, dd, u để undo, Ctrl-r để redo, và . để lặp lại thay đổi vừa rồi. Dòng bên dưới ghi tên từng lệnh theo cách Vim hiểu nó. Trên điện thoại, các nút bấm gửi đúng những phím đó.</figcaption>
</figure>

## Kết hợp operator và motion {#combining-operators-and-motions}

Đây là ý tưởng làm nên sự khác biệt của Vim. Các lệnh sửa được ghép lại giống như những câu ngắn:

$$
\text{operator} \; + \; \text{count} \; + \; \text{motion or text object}
$$

Operator (toán tử) là động từ. Motion cho biết động từ đó tác động xa tới đâu. Các operator thông dụng:

```text
d    delete (the text goes into a register, so it is really "cut")
c    change: delete, then enter Insert mode
y    yank (copy)
>    indent          <    unindent          =    re-indent
gU   uppercase       gu   lowercase
```

Tức là: `d` xóa (văn bản bị xóa được đưa vào một register, nên thực chất là "cắt"); `c` sửa, nghĩa là xóa rồi vào chế độ Insert; `y` là yank (chép); `>` thụt lề, `<` bỏ thụt lề, `=` căn lại thụt lề; `gU` đổi thành chữ hoa, `gu` đổi thành chữ thường.

Ghép bất kỳ operator nào với bất kỳ motion nào:

```text
dw     delete to the start of the next word
d2w    delete two words (2dw is the same)
d$     delete to the end of the line (D is short for it)
cw     change to the end of the word, then type the replacement
dt)    delete up to, but not including, the next ")"
y3j    copy this line and the three below
>G     indent from here to the end of the file
```

`dw` xóa tới đầu từ kế tiếp; `d2w` xóa hai từ (`2dw` cũng vậy); `d$` xóa tới cuối dòng (`D` là cách viết tắt); `cw` sửa tới cuối từ rồi gõ nội dung thay thế; `dt)` xóa tới ngay trước dấu ")" kế tiếp (không xóa dấu đó); `y3j` chép dòng hiện tại và ba dòng bên dưới; `>G` thụt lề từ đây tới cuối file.

Một operator gõ hai lần sẽ tác động lên cả dòng: `dd` xóa dòng, `yy` chép dòng, `cc` sửa dòng, `>>` thụt lề dòng, còn `3dd` xóa ba dòng. `x` xóa ký tự dưới con trỏ, và `p` đặt (dán) thứ bạn vừa xóa hoặc yank vào sau con trỏ (`P` thì dán vào trước). Vậy `ddp` đổi chỗ hai dòng, còn `xp` đổi chỗ hai ký tự.

Cái lợi là mỗi khi học thêm một motion mới, bạn có ngay một lệnh mới cho *mọi* operator. Học `}` (nhảy tới dòng trống kế tiếp) là bạn có luôn `d}`, `y}`, `c}` và `>}` mà không tốn thêm công. Đó là lý do người dùng Vim nói rằng họ "nói" Vim, chứ không phải học thuộc phím tắt.

### Text object {#text-objects}

Motion đo từ vị trí con trỏ. **Text object** chọn cả một "thứ" bao quanh con trỏ, dù con trỏ đang nằm ở đâu bên trong nó. Chúng chỉ dùng được sau một operator (hoặc trong chế độ Visual). `i` nghĩa là "inner" (phần nội dung bên trong), `a` nghĩa là "a" (nội dung cộng với dấu ngoặc kép, ngoặc đơn hoặc khoảng trắng bao quanh):

```text
iw  aw     a word (aw includes the space after it)
i"  a"     inside / around double quotes;  also i'  i`
i(  a(     inside / around parentheses;  also i[  i{  i<   (ib = i(, iB = i{)
ip  ap     a paragraph: lines up to the next blank line
it  at     inside / around an HTML or XML tag
```

Cụ thể: `iw aw` là một từ (`aw` tính cả khoảng trắng phía sau); `i" a"` là bên trong / bao quanh dấu ngoặc kép, tương tự có `i'` và `` i` ``; `i( a(` là bên trong / bao quanh dấu ngoặc đơn, tương tự có `i[`, `i{`, `i<`; `ip ap` là một đoạn, tức các dòng cho tới dòng trống kế tiếp; `it at` là bên trong / bao quanh một thẻ HTML hoặc XML.

Giả sử con trỏ đang ở đâu đó bên trong `optimizer = AdamW(params, lr=3e-4)`. Khi đó `ci(` xóa `params, lr=3e-4` và đưa bạn vào chế độ Insert, ngay giữa hai dấu ngoặc. `di"` làm rỗng một chuỗi, `yap` chép một đoạn (ví dụ một hàm được ngăn cách bằng các dòng trống), còn `dap` xóa đoạn đó. Bạn không bao giờ cần di chuyển tới đầu của "thứ" đó trước.

### Undo, redo và dấu chấm {#undo-redo-and-the-dot}

- `u` hoàn tác thay đổi vừa rồi; nhấn tiếp để lùi xa hơn. `Ctrl-r` làm lại (redo).
- Cả một lượt gõ trong chế độ Insert (từ `i` tới `Esc`) là một thay đổi, nên chỉ một lần `u` là xóa hết lượt đó.
- `.` lặp lại thay đổi vừa rồi tại vị trí con trỏ.

Dấu chấm là phím mạnh nhất trong Vim, và chính ngữ pháp ở trên làm cho nó hữu ích: vì `cw` + `new_name` + `Esc` là một thay đổi, nên `.` có thể phát lại nó. Một cách kinh điển để đổi tên một biến ở vài chỗ: tìm nó bằng `/old_name`, gõ `cw`, rồi `new_name` và `Esc`, sau đó nhấn `n` để nhảy tới chỗ khớp tiếp theo và `.` để lặp lại thay đổi. Gặp chỗ nào muốn giữ nguyên thì nhấn thêm `n` để bỏ qua.

### Chế độ Visual {#visual-mode}

Khi bạn muốn nhìn thấy trước thứ mình sắp sửa, hãy chọn trước. `v` bắt đầu chọn theo ký tự, `V` chọn theo dòng, còn `Ctrl-v` chọn một *khối* hình chữ nhật. Mở rộng vùng chọn bằng bất kỳ motion nào, rồi áp một operator: `d`, `y`, `c`, `>`, `gU`.

Chế độ khối rất tiện khi làm việc với cột. Để comment năm dòng Python:

```text
Ctrl-v     start a block selection on the first line
4j         extend it down four lines (the block is one column wide)
I          insert before the block
#          type the comment character and a space
Esc        Vim copies what you typed onto every selected line
```

Từng bước: `Ctrl-v` bắt đầu chọn khối ở dòng đầu tiên; `4j` kéo khối xuống thêm bốn dòng (khối rộng một cột); `I` chèn vào trước khối; gõ `#` cùng một dấu cách; `Esc` để Vim chép những gì bạn vừa gõ lên mọi dòng đã chọn.

`gv` chọn lại vùng chọn gần nhất, nên sau khi thụt lề một khối bằng `>`, bạn có thể gõ `gv>` để thụt lề thêm lần nữa.

## Tìm và thay thế {#search-and-replace}

Lệnh `:s` của Vim chính là lệnh thay thế của sed (xem [[Pipes and Text Processing]]) chạy bên trong trình soạn thảo:

```text
:s/old/new/          replace the first "old" on the current line
:s/old/new/g         every "old" on the current line (g = global within the line)
:%s/old/new/g        every line in the file (% = the range "all lines")
:%s/old/new/gc       the same, but ask y/n at each match (c = confirm)
:10,20s/old/new/g    only lines 10 to 20
:%s/\<lr\>/learning_rate/g    whole word only: \< and \> match word boundaries
```

Lần lượt: thay chữ "old" đầu tiên trên dòng hiện tại; thay mọi chữ "old" trên dòng hiện tại (`g` = toàn bộ trong dòng); thay trên mọi dòng của file (`%` là phạm vi "tất cả các dòng"); như trên nhưng hỏi y/n ở từng chỗ khớp (`c` = confirm, xác nhận); chỉ thay từ dòng 10 tới 20; chỉ thay khi khớp nguyên từ, vì `\<` và `\>` khớp với ranh giới của từ.

Dạng `/gc` là thói quen an toàn khi sửa code: nó cho bạn xem từng chỗ khớp trong ngữ cảnh trước khi thay, nhờ vậy `lr` bên trong `clr_scheduler` được giữ nguyên. Nếu bạn chọn các dòng trong chế độ Visual trước rồi mới nhấn `:`, Vim sẽ tự điền phạm vi `:'<,'>`, nên lệnh thay thế chỉ áp dụng cho vùng chọn. Sau khi tìm kiếm, `:noh` tắt phần tô sáng các chỗ khớp.

Mẫu tìm kiếm là biểu thức chính quy (regular expression) theo kiểu riêng của Vim: `.` `*` `^` `$` hoạt động như bình thường, nhưng `+`, `?`, `|` và dấu ngoặc nhóm cần thêm dấu gạch chéo ngược. Mở đầu mẫu bằng `\v` ("very magic") sẽ làm nó hoạt động giống regex mở rộng mà bạn đã biết từ `grep -E`. Ví dụ, `/\(train\|val\)_loss` và `/\v(train|val)_loss` đều tìm ra `train_loss` và `val_loss`.

<figure class="nb-fig">
<div class="nb-widget" data-widget="terminal" data-config='{"cwd":"/home/alice/projects/vit","tasks":[{"prompt":"Mở config.yaml bằng vim.","hint":"vim config.yaml (vi config.yaml cũng được)","check":{"type":"editor_open","path":"/home/alice/projects/vit/config.yaml"}},{"prompt":"Đổi lr từ 3e-4 thành 1e-4, rồi lưu bằng :w (vẫn ở lại trong trình soạn thảo).","hint":"/3e rồi Enter đưa con trỏ tới chữ số 3 của 3e-4; r1 thay nó bằng số 1. Sau đó gõ :w và nhấn Enter.","check":[{"type":"file_contains","path":"/home/alice/projects/vit/config.yaml","text":"lr: 1e-4"},{"type":"file_not_contains","path":"/home/alice/projects/vit/config.yaml","text":"3e-4"}]},{"prompt":"Xóa dòng debug: true bằng dd rồi lưu.","hint":"G nhảy tới dòng cuối (debug: true), dd xóa dòng đó, rồi :w và Enter.","check":[{"type":"file_not_contains","path":"/home/alice/projects/vit/config.yaml","text":"debug"},{"type":"file_contains","path":"/home/alice/projects/vit/config.yaml","text":"lr: 1e-4"}]},{"prompt":"Sửa một chỗ bất kỳ (x xóa một ký tự), thử :q, rồi thoát mà không lưu.","hint":"x, rồi :q và Enter: Vim từ chối với lỗi E37 vì buffer đã thay đổi. :q! và Enter sẽ thoát và bỏ thay đổi đó.","check":[{"type":"editor_closed"},{"type":"vim_ex","regex":"^q!$"}]},{"prompt":"Mở lại config.yaml, đổi tên batch_size thành bs bằng :%s, rồi lưu và thoát.","hint":"vim config.yaml, rồi :%s/batch_size/bs/g và Enter, sau đó :wq và Enter.","check":[{"type":"file_contains","path":"/home/alice/projects/vit/config.yaml","text":"bs: 128"},{"type":"file_not_contains","path":"/home/alice/projects/vit/config.yaml","text":"batch_size"},{"type":"editor_closed"}]},{"prompt":"Quay lại shell, in file ra để kiểm tra cả ba chỗ đã sửa.","hint":"cat config.yaml","check":[{"type":"command_matches","regex":"^\\s*cat\\s+.*config\\.yaml"},{"type":"output_contains","text":"lr: 1e-4"},{"type":"output_contains","text":"bs: 128"},{"type":"output_not_contains","text":"debug"}]}]}'></div>
<figcaption>Thử xem: một shell luyện tập có kèm một Vim thu nhỏ. Làm lần lượt các nhiệm vụ trên config.yaml: mở file, sửa, lưu bằng :w, bị từ chối rồi ép thoát, thay thế bằng :%s, rồi cat kết quả. Phím chỉ được gửi tới trình soạn thảo khi nó đang được chọn (bấm vào nó); Esc vẫn ở lại trong trình soạn thảo. Dòng bên dưới ghi tên từng lệnh Vim khi nó chạy, và trên điện thoại, các nút bấm gửi Esc, :, các phím mũi tên, i, dd và u.</figcaption>
</figure>

## Register và clipboard {#registers-and-the-clipboard}

Mọi lần xóa và yank đều đi vào một **register**, tên Vim gọi một ô clipboard. Có nhiều loại register:

```text
""        the unnamed register: what p pastes by default
"0        the last yank (deletes do not overwrite it)
"1 .. "9  the last nine line-wise deletes, newest first
"a .. "z  named registers you fill on purpose:  "ayy  copies a line into a,  "ap  pastes it
"_        the black hole: "_dd deletes without touching any register
"+  "*    the system clipboard (only in a Vim built with clipboard support)
:reg      shows what every register holds
```

Nghĩa là: `""` là register không tên, thứ mà `p` dán ra theo mặc định; `"0` là lần yank gần nhất (các lần xóa không ghi đè lên nó); `"1` tới `"9` là chín lần xóa theo dòng gần nhất, mới nhất trước; `"a` tới `"z` là các register có tên mà bạn chủ động ghi vào, ví dụ `"ayy` chép một dòng vào `a`, `"ap` dán nó ra; `"_` là "hố đen": `"_dd` xóa mà không động tới register nào; `"+` và `"*` là clipboard của hệ thống (chỉ có ở bản Vim được build kèm hỗ trợ clipboard); `:reg` cho xem nội dung của mọi register.

Tình huống bất ngờ hay gặp: bạn yank một dòng, xóa một dòng khác, nhấn `p`, và nhận được dòng vừa xóa. Lần xóa đã ghi đè lên register không tên. Thứ bạn yank vẫn nằm trong `"0`, nên `"0p` sẽ dán nó ra.

**Clipboard qua SSH** là một nỗi bực mình thường gặp, và lý do rất đơn giản: register `"+` làm việc với clipboard của máy mà Vim đang chạy trên đó. Qua SSH thì đó là server, một máy không có màn hình và không có clipboard. Hãy chạy `vim --version` và tìm `+clipboard` hoặc `-clipboard`; trên server, tính năng này thường không có, hoặc có nhưng vô dụng. Những cách dùng được:

- **Chọn bằng terminal.** Trình giả lập terminal (terminal emulator) trên laptop của bạn chép được mọi thứ đang hiện trên màn hình. Nếu Vim đang bật hỗ trợ chuột, hãy giữ `Shift` (trên macOS thường là `Option`) trong lúc chọn để terminal, chứ không phải Vim, xử lý chuột. Hãy tắt số dòng trước (`:set nonu nornu`) để chúng không bị chép theo.
- **OSC 52.** Nhiều terminal hiện đại chấp nhận một chuỗi escape đặc biệt cho phép một chương trình ở máy từ xa ghi vào clipboard *cục bộ* của bạn. Neovim từ bản 0.10 trở đi tự bật cách này qua SSH nếu terminal báo là có hỗ trợ và bạn chưa đặt tùy chọn `clipboard`. Bên trong tmux, bước kiểm tra này có thể thất bại; từ bản 0.11, `let g:clipboard = 'osc52'` buộc dùng nó. Vim 9.2 (2026) có kèm sẵn một package tùy chọn tên `osc52` (`:help package-osc52`); các bản cũ hơn thì cần một plugin nhỏ. tmux cũng có thể chuyển tiếp chuỗi này.
- **Dán vào.** Khi bạn dán một khối code vào chế độ Insert, các bản Vim cũ sẽ tự thụt lề lại từng dòng và code cứ trôi dần sang phải. Vim và Neovim gần đây nhận ra được thao tác dán từ terminal (bracketed paste) và tránh được chuyện này. Nếu vẫn thấy code bị xếp thành hình bậc thang, hãy chạy `:set paste` trước khi dán và `:set nopaste` sau đó.

## File, buffer, window và tab {#files-buffers-windows-and-tabs}

Bạn có thể làm việc với nhiều file trong cùng một phiên Vim, đỡ phải khởi động lại Vim qua SSH. Các thuật ngữ ở đây có nghĩa rất chính xác:

- **Buffer** là một file đã được nạp vào bộ nhớ. `:e utils.py` mở một file (Tab để tự hoàn thành tên); `:ls` liệt kê các buffer; `:b 2` hoặc `:b util` chuyển sang một buffer; `:bn` và `:bp` đi vòng qua lần lượt.
- **Window** (cửa sổ) là một khung nhìn vào một buffer. `:sp file` chia màn hình theo chiều ngang, `:vsp file` theo chiều dọc. `Ctrl-w` rồi `h`, `j`, `k` hoặc `l` để di chuyển giữa các window; `Ctrl-w w` đi vòng qua lần lượt; `:q` đóng window hiện tại. Hai window có thể hiển thị hai phần khác nhau của cùng một file dài.
- **Tab page** là một bố cục gồm nhiều window: `:tabnew file`, rồi `gt` và `gT` để chuyển qua lại. Trong Vim, một tab là một không gian làm việc, không phải mỗi file một tab, và điều này hay làm người quen trình soạn thảo khác bất ngờ.

Một vài lệnh nối Vim với shell:

```text
:!python train.py --dry-run     run a shell command, see its output, return to Vim
:r !date                         read a command's output into the file below the cursor
:w                               write first: the shell sees the file on disk, not Vim's buffer
```

`:!lệnh` chạy một lệnh shell, cho bạn xem output rồi quay lại Vim; `:r !date` đọc output của một lệnh vào file, ngay dưới con trỏ; và nhớ `:w` trước: shell nhìn thấy file trên đĩa, chứ không phải buffer của Vim.

Để so sánh hai file cấu hình cạnh nhau, chạy `vimdiff a.yaml b.yaml` (hoặc `vim -d a.yaml b.yaml`). `]c` và `[c` nhảy qua lại giữa các chỗ khác nhau.

Sửa một file thuộc về root như `/etc/hosts`: thay vì chạy cả trình soạn thảo dưới quyền root bằng `sudo vim`, việc này sẽ chạy luôn các plugin và vimrc của bạn dưới quyền root, hãy dùng `sudoedit /etc/hosts`. Lệnh này chép file ra, mở bản sao bằng trình soạn thảo của bạn dưới chính người dùng của bạn, và chỉ ghi ngược lại bằng quyền root khi bạn thoát. Đặt `export EDITOR=vim` trong `~/.bashrc` để `sudoedit`, `git commit` và `crontab -e` đều chọn Vim (xem [[Users, Permissions and Scripts]]).

## Ghi một macro {#recording-a-macro}

Khi cùng một thao tác sửa phải làm trên nhiều dòng và `.` không đủ (vì thao tác có nhiều bước), hãy ghi nó lại. `qa` bắt đầu ghi vào register `a` (dòng trạng thái hiện `recording @a`), bạn thực hiện thao tác một lần, rồi `q` để dừng. `@a` phát lại nó, `@@` phát lại macro vừa dùng, còn `10@a` phát lại mười lần.

Ví dụ, một file liệt kê mỗi dòng một cái tên, và bạn muốn biến mỗi dòng, chẳng hạn `batch_size`, thành một phần tử của list Python, `"batch_size",`. Đặt con trỏ ở dòng đầu rồi gõ:

```text
qa         start recording into register a
I"         insert a quote at the start of the line, then press Esc
A",        append a quote and a comma at the end, then press Esc
j0         move to the start of the next line
q          stop recording
10@a       do the same on the next ten lines
```

Lần lượt: bắt đầu ghi vào register `a`; chèn dấu nháy ở đầu dòng rồi nhấn `Esc`; thêm dấu nháy và dấu phẩy ở cuối dòng rồi nhấn `Esc`; xuống đầu dòng tiếp theo; dừng ghi; làm y như vậy cho mười dòng tiếp theo. Bước `j0` rất quan trọng: nó kết thúc lần ghi ở đúng chỗ cần sửa tiếp theo, để mỗi lần phát lại chuẩn bị sẵn cho lần sau.

Nếu bạn thấy `recording` ở dòng trạng thái mà không hề định ghi, tức là bạn đã lỡ nhấn `q`: nhấn `q` lần nữa để dừng. Tương tự, `q:` mở một "command-line window" liệt kê các lệnh cũ; `:q` để đóng nó.

## Một file vimrc tối giản {#a-minimal-vimrc}

Vim đọc `~/.vimrc` khi khởi động (Neovim đọc `~/.config/nvim/init.vim` hoặc `init.lua`). Cấu hình mặc định khá dè dặt, và chỉ chục dòng là đủ để Vim dễ chịu hơn nhiều khi viết Python. Hãy đặt đoạn này vào `~/.vimrc` trên mọi server bạn dùng; nó chỉ là một file nhỏ, chép đi bằng `scp` hoặc giữ trong một repository Git chứa dotfile ([[Git on the Command Line]]).

```vim
" ~/.vimrc: a small, safe starting point
set nocompatible              " Vim behaviour, not 1976 vi behaviour
syntax on                     " syntax colours
filetype plugin indent on     " per-language settings and indentation

set number relativenumber     " line numbers; others shown relative to the cursor (for counts like 5j)
set ruler showcmd             " cursor position, and the keys of a half-typed command
set scrolloff=5               " keep 5 lines visible above and below the cursor

set ignorecase smartcase      " search ignores case, unless the pattern has a capital
set incsearch hlsearch        " show matches while typing; highlight them (clear with :noh)

set expandtab                 " Tab inserts spaces: Python's style guide asks for 4 spaces
set tabstop=4 shiftwidth=4 softtabstop=4
set autoindent                " a new line keeps the indentation of the previous one

set backspace=indent,eol,start  " Backspace can delete anything in Insert mode
set wildmenu                  " a menu for Tab completion of :e filenames and commands
set hidden                    " allow switching buffers without saving first
set mouse=a                   " optional: click to move, scroll with the wheel (Shift-select to copy)
```

Trong file vimrc, dấu ngoặc kép mở đầu một comment. Mỗi dòng `set` là một lệnh bình thường, nên bạn có thể thử từng dòng trong Vim đang chạy trước (`:set relativenumber`) và giữ lại nếu thấy thích. `:set tabstop?` cho xem giá trị hiện tại của một tùy chọn, còn `:help 'tabstop'` giải thích nó. Đừng vội thêm plugin khi chưa nắm các lệnh có sẵn; một trình quản lý plugin cộng hai mươi plugin sẽ khiến server mới nào cũng có cảm giác như bị hỏng.

Vì sao `expandtab` đặc biệt quan trọng với Python: Python 3 từ chối code trộn tab với dấu cách theo kiểu làm thụt lề trở nên mơ hồ (`TabError: inconsistent use of tabs and spaces`), và một tab trông như 4 hay 8 dấu cách là tùy vào ai hiển thị nó. Với `expandtab`, mọi lần thụt lề đều chỉ là dấu cách. Để tìm các tab lạc trong một file, tìm bằng `/\t`; `:retab` chuyển các tab có sẵn theo thiết lập hiện tại.

## Học thế nào, và Vim còn có ở đâu nữa {#how-to-learn-it-and-where-else-it-lives}

- **`vimtutor`.** Chạy `vimtutor` trong terminal. Đó là một bài học tương tác 30 phút ngay bên trong Vim, có sẵn trong mọi bản cài Vim đầy đủ (Neovim có `:Tutor`). Làm một lần, rồi làm lại một tuần sau.
- **Dùng nó cho việc nhỏ trước.** Lời nhắn commit, sửa file cấu hình, sửa nhanh trên server. Giữ trình soạn thảo quen thuộc cho các việc lớn cho tới khi Vim trở nên tự nhiên.
- **Mỗi tuần học một thứ mới.** Một motion (`f`, `%`), một text object (`ci(`), phím dấu chấm. Nhờ có ngữ pháp, mỗi thứ mới học lại nhân lên với những gì bạn đã biết.
- **Chế độ Vim ở nơi khác.** Một khi các motion đã thành phản xạ, bạn có thể mang chúng đi khắp nơi: VS Code có extension VSCodeVim (và một extension chạy bằng Neovim), các IDE của JetBrains có IdeaVim, JupyterLab và nhiều trình duyệt có extension dùng phím Vim, còn Obsidian có sẵn tùy chọn này trong phần cài đặt. Bản thân Bash cũng có chế độ vi (`set -o vi` trong `~/.bashrc`): nhấn `Esc` trên dòng lệnh và sửa nó bằng motion của Vim. Còn `less` và `man` vốn đã dùng `j`, `k`, `/` và `n`, như bạn đã thấy trong [[Pipes and Text Processing]]. Không phải chương trình terminal nào cũng vậy: trong `htop`, gõ một chữ `k` sẽ mở menu để kill một tiến trình.

## Tóm tắt nhanh {#cheat-sheet}

Các lệnh dưới đây bao quát gần như mọi thao tác sửa hằng ngày; năm dòng đầu là bộ đồ nghề sống sót.

| phím | ý nghĩa |
|---|---|
| `i` / `Esc` | vào chế độ Insert / quay về chế độ Normal |
| `:w` / `:q` / `:wq` / `:q!` | lưu / thoát / lưu rồi thoát / thoát không lưu |
| `u` / `Ctrl-r` | undo / redo |
| `.` | lặp lại thay đổi vừa rồi |
| `h j k l` | trái, xuống, lên, phải |
| `w b e` | từ kế tiếp, lùi một từ, cuối từ |
| `0 ^ $` | đầu dòng, ký tự đầu tiên không phải khoảng trắng, cuối dòng |
| `gg` / `G` / `42G` | dòng đầu / dòng cuối / dòng 42 |
| `/text` rồi `n N` | tìm về phía trước, chỗ khớp kế tiếp và trước đó |
| `f(` / `%` | nhảy tới dấu "(" kế tiếp trên dòng / tới dấu ngoặc tương ứng |
| `x` / `dd` / `D` | xóa một ký tự / một dòng / tới cuối dòng |
| `dw` / `cw` / `d2w` | xóa một từ / sửa một từ / xóa hai từ |
| `ci(` / `di"` / `dap` | sửa bên trong ngoặc / làm rỗng một chuỗi / xóa một đoạn |
| `yy` / `p` / `P` | chép một dòng / dán sau / dán trước |
| `o` / `A` | mở một dòng bên dưới / thêm vào cuối dòng |
| `v` / `V` / `Ctrl-v` | chọn theo ký tự / theo dòng / theo khối |
| `>>` / `<<` | thụt lề / bỏ thụt lề một dòng |
| `:%s/old/new/gc` | thay thế ở mọi chỗ, xác nhận từng chỗ khớp |
| `:e file` / `:ls` / `:b N` | mở một file / liệt kê buffer / chuyển sang buffer N |
| `:sp` / `:vsp` / `Ctrl-w w` | chia ngang / chia dọc / window kế tiếp |

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn gõ gì để đổi tên biến `lr` thành `learning_rate` trong cả file, không đụng tới `lr` nằm trong `clr_scheduler`, và được xem từng chỗ khớp trước khi thay?</summary>

`:%s/\<lr\>/learning_rate/gc`. `%` áp dụng cho mọi dòng, `\<` và `\>` khớp ranh giới của từ nên `clr_scheduler` được bỏ qua, `g` thay mọi chỗ khớp trên một dòng, còn `c` hỏi y/n ở từng chỗ.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Con trỏ đang ở đâu đó bên trong cặp ngoặc của `optimizer = AdamW(params, lr=3e-4)`. Ba phím nào xóa `params, lr=3e-4` và để bạn gõ ngay phần thay thế?</summary>

`ci(`: operator `c` (change, sửa) đi với text object `i(` (bên trong ngoặc đơn). Nó dùng được dù con trỏ ở bất cứ đâu trong cặp ngoặc, nên bạn không cần di chuyển về đầu trước.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn yank một dòng bằng `yy`, xóa một dòng khác bằng `dd`, nhấn `p`, và dòng vừa xóa hiện ra thay cho dòng đã yank. Vì sao, và làm sao dán được dòng đã yank?</summary>

Lần xóa đã ghi đè register không tên (unnamed register), thứ mà `p` dán ra theo mặc định. Lần yank gần nhất vẫn nằm trong register `0`, nên `"0p` sẽ dán nó (xem [Register và clipboard](#registers-and-the-clipboard)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Mở `train.py` thì gặp `E325: ATTENTION Found a swap file`. Thông báo này nghĩa là gì, và bạn nên làm gì trước khi sửa?</summary>

Hoặc file đang được mở trong một Vim khác, có thể trong một cửa sổ tmux bị bỏ quên, hoặc một phiên trước đã sập và để lại các thay đổi chưa lưu. Nhấn `q`, tìm và đóng Vim kia, hoặc mở lại và nhấn `r` để khôi phục thay đổi; đừng chọn "Edit anyway", nếu không lần lưu này sẽ lặng lẽ ghi đè lần lưu kia.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao chỉ cần học thêm một motion `}` (nhảy tới dòng trống kế tiếp) là bạn có ngay nhiều lệnh soạn thảo mới?</summary>

Các lệnh được ghép theo dạng operator + số đếm + motion, và operator nào cũng đi được với motion nào. Vậy là `}` cho bạn ngay `d}`, `y}`, `c}` và `>}`, cùng các dạng có số đếm như `d2}` (xem [Ngữ pháp](#combining-operators-and-motions)).

</details>

## Tìm hiểu thêm {#learn-more}

- `vimtutor` (có sẵn): bài học tương tác 30 phút. Trong Vim, `:help user-manual` mở toàn bộ sách hướng dẫn sử dụng; các chương đầu đi theo đúng lộ trình của bài này.
- [The Missing Semester of Your CS Education, "Editors (Vim)"](https://missing.csail.mit.edu/2020/editors/): bài giảng của MIT về các chế độ của Vim, ngôn ngữ soạn thảo và cách tùy biến, có kèm bài tập.
- [Vim](https://www.vim.org/) và [Neovim](https://neovim.io/): các trang chính thức, có tài liệu và bản tải về.
- Drew Neil, *Practical Vim*: một cuốn sách gồm các "công thức" ngắn, dạy đặc biệt tốt ngữ pháp operator + motion và lệnh dấu chấm.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Số phím cần để tới một từ, tính trên <code>train.py</code> của nanoGPT (336 dòng Python). Với 600 lần di chuyển ngẫu nhiên từ một vị trí con trỏ tới đầu một từ cách xa tối đa 30 dòng, một thuật toán tìm đường ngắn nhất trên mọi vị trí con trỏ tìm ra số phím ít nhất, mỗi phím được tính một lần. Con trỏ di chuyển đúng như trong Vim: khi đi qua một dòng ngắn hơn, <code>j</code> và <code>k</code> vẫn nhớ cột ban đầu.

(a) Chỉ với <code>h j k l</code>, lần di chuyển trung vị mất 25 phím và cứ mười lần thì có một lần mất từ 54 phím trở lên. Thêm số đếm (<code>12j</code>, <code>3w</code>), các motion theo từ, <code>0 ^ $</code> và <code>f</code>/<code>t</code> đưa trung vị xuống 4 và những lần tệ nhất chỉ còn 7.

(b) Số phím mũi tên tăng theo khoảng cách, từ 10 phím khi cùng dòng tới 34 khi cách 26 đến 30 dòng; với motion, nó chỉ ở mức 2 đến 5, vì có số đếm thì nhảy 20 dòng (<code>20j</code>, 3 phím) cũng rẻ gần bằng nhảy 2 dòng. Tìm kiếm bằng <code>/</code> chỉ ngắn hơn nữa ở 6% số lần di chuyển này; nó có lợi với những đích mà bạn gọi được tên nhưng khó đếm tới. Mô hình đã được đơn giản hóa (không có <code>H M L</code>, <code>gg</code>, mark hay motion theo WORD), nên trong thực tế số phím khi dùng motion còn có thể thấp hơn.

</div>
