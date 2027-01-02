---
title: Vim
updated: 2027-01-02
order: 1
tags: [tools, vim]
aliases: [Vi, Neovim, Vim Motions]
---

> **Vì sao quan trọng?** Sớm hay muộn bạn cũng sẽ phải sửa một file trên một server không có trình soạn thảo đồ họa: một file cấu hình trong `/etc`, một script huấn luyện trên một compute node (máy trong cluster dùng để chạy job), hay đoạn mô tả một commit khi bạn chạy `git commit`. Vim là một trình soạn thảo văn bản chạy trong terminal. Gần như máy Linux nào cũng cài sẵn một bản của nó, hoặc của người họ hàng lâu đời hơn là `vi`, và trên nhiều máy đó chính là thứ mà `git` mở ra. Mười phút là đủ để học cách mở một file, sửa, lưu rồi thoát ra. Luyện thêm nữa, các lệnh ngắn của nó cho phép bạn làm phần lớn việc sửa mà không cần chạm vào chuột hay giữ phím mũi tên.

**Cần biết trước:** [[The Shell and the Filesystem]] · [[SSH and Remote Servers]]<br>**Đọc tiếp:** [[Git on the Command Line]] · [[tmux and Long-Running Jobs]]
{: .nb-path}

## Vì sao cần một trình soạn thảo trong terminal {#why-an-editor-in-the-terminal}

Qua SSH, bạn chỉ có một terminal: một lưới ký tự và một bàn phím. Không có cửa sổ nào để mở bằng chuột. Bạn có ba lựa chọn:

- Sửa trên laptop rồi chép file sang. Mỗi thay đổi cần một bước chép, và nếu quên, server sẽ chạy một phiên bản cũ hơn bản bạn đang nhìn.
- Dùng một công cụ sửa từ xa như VS Code Remote-SSH, có cửa sổ nằm trên laptop còn file vẫn ở trên server. Nó phải chạy một chương trình phụ trên server, và các compute node thường không cho phép điều đó.
- Dùng một trình soạn thảo chạy *ngay bên trong* terminal. Nó không cần gì ngoài kết nối SSH.

Trong các trình soạn thảo chạy trong terminal, Vim hoặc người họ hàng `vi` của nó là cái bạn dễ gặp sẵn trên máy nhất. Lý do nằm ở lịch sử của nó:

- `vi` được Bill Joy viết năm 1976. Nó nằm trong POSIX, bộ tiêu chuẩn mô tả một hệ Unix (họ mà Linux thuộc về) cần có những gì, nên gần như hệ nào như vậy cũng có một phiên bản của nó.
- Vim ("Vi IMproved", Bram Moolenaar, 1991) là thứ bạn thường nhận được khi gõ `vi` hoặc `vim` trên Linux ngày nay.
- Neovim (2014) là một phiên bản riêng phát triển từ code của Vim. Nó có cùng các phím, bật sẵn nhiều thiết lập hữu ích hơn, và có thể mở rộng bằng ngôn ngữ lập trình Lua. Mọi thứ trong bài này đều dùng được trên cả hai.

Trên một server Ubuntu mới cài, `vi` có thể là một bản nhỏ hơn tên là vim-tiny, không tô màu code và chỉ undo được rất ít. Nếu bạn có quyền admin, `sudo apt install vim` sẽ cài bản đầy đủ. Nếu không, hãy nhờ admin, hoặc cứ dùng bản đang có: các phím để di chuyển, sửa và lưu vẫn giống nhau.

Lý do thứ hai để học Vim là cách nó sửa văn bản. Trong phần lớn trình soạn thảo, bạn bôi đen văn bản bằng chuột rồi gõ. Trong Vim, bạn mô tả thay đổi bằng vài chữ cái, mỗi chữ thay cho một từ tiếng Anh: `ci"` là "**c**hange **i**nside" (sửa phần bên trong dấu ngoặc kép `"`), còn `dap` là "**d**elete **a** **p**aragraph" (xóa một đoạn). Khi đã biết vài từ như vậy, bạn có thể ghép chúng lại, và đó là chủ đề chính của bài này.

## Mở, sửa, lưu và thoát {#opening-editing-saving-and-quitting}

Hãy bắt đầu với những bước lần nào cũng cần. Mở một file:

```bash
vim train.py          # mở (hoặc tạo) train.py
vim +42 train.py      # mở và đặt con trỏ ở dòng 42 (tiện khi một thông báo lỗi nhắc tới dòng 42)
view config.yaml      # mở ở chế độ chỉ đọc, để bạn không lỡ tay sửa nó
```

Bạn sẽ ở **chế độ Normal** (Normal mode), nơi mỗi phím là một lệnh chứ không phải là chữ. Nếu bạn gõ ngay, các chữ cái không hiện lên màn hình: `x` xóa một ký tự, `u` hoàn tác thay đổi vừa rồi, còn `d` chờ bạn cho biết cần xóa gì. Để gõ chữ:

1. Nhấn `i`. Dòng dưới cùng hiện `-- INSERT --`. Lúc này các phím sẽ chèn chữ vào.
2. Nhấn `Esc` để quay về chế độ Normal. Nếu không biết mình đang ở chế độ nào, cứ nhấn `Esc`; ở chế độ Normal, nó không làm gì cả.
3. Gõ `:w` rồi Enter để ghi (lưu). Dấu `:` mở một dòng lệnh ở cuối màn hình.
4. Gõ `:q` rồi Enter để thoát. `:wq` (hoặc `:x`, hoặc `ZZ`) lưu rồi thoát.
5. Gõ `:q!` rồi Enter để thoát và bỏ mọi thay đổi kể từ lần lưu gần nhất. Hãy dùng nó khi bạn lỡ tay sửa nhầm.

Nếu Vim không chịu thoát và báo `E37: No write since last change`, nghĩa là bạn còn chỉnh sửa chưa lưu: chọn `:wq` hoặc `:q!`. Nếu bạn đã mở nhiều file, `:qa!` thoát tất cả.

Còn ba chuyện khác có thể làm bạn bối rối lúc đầu:

- **Màn hình bị đơ.** Nếu bạn nhấn `Ctrl-s` theo thói quen, nhiều terminal sẽ ngừng hiện mọi thứ mới, và Vim trông như bị treo. Trong terminal, `Ctrl-s` là một lệnh cũ có nghĩa "tạm dừng output". Nhấn `Ctrl-q` để tiếp tục.
- **Cảnh báo swap file.** Vim giữ các thay đổi chưa lưu trong một swap file ẩn (`.train.py.swp`). Nếu bạn mở một file và thấy `E325: ATTENTION Found a swap file`, thì hoặc file đó đang được mở trong một Vim khác (có thể trong một cửa sổ tmux bị bỏ quên, xem [[tmux and Long-Running Jobs]]), hoặc một phiên làm việc trước đã bị sập. Nhấn `q` để thoát rồi đi tìm cái Vim kia, hoặc `r` để khôi phục các thay đổi chưa lưu. Vim chỉ đưa ra lựa chọn `d` để xóa swap file khi tiến trình đã tạo ra nó không còn nữa. Đừng chọn "Edit anyway" khi Vim kia vẫn còn mở. Mỗi bên giữ một bản sao riêng của file, và bên nào lưu sau cùng sẽ ghi đè lên thay đổi của bên kia.
- **Phím mũi tên lại gõ ra chữ.** Trong vim-tiny được mở bằng lệnh `vi`, nhấn một phím mũi tên ở chế độ Insert sẽ mở ra một dòng mới có một chữ cái lạ (`A` tới `D`) thay vì di chuyển con trỏ, vì trình soạn thảo này đang bắt chước `vi` nguyên bản. Terminal gửi một phím mũi tên dưới dạng ba ký tự: `Esc`, `O` và một chữ từ `A` đến `D`. Đọc từng ký tự một, chúng có nghĩa là: rời chế độ Insert, mở một dòng mới, gõ chữ đó. Nhấn `Esc` rồi gõ `:set nocompatible` để tắt kiểu đó đi, hoặc chỉ di chuyển trong chế độ Normal, nơi phím mũi tên vẫn dùng được.

## Vì sao Vim có các chế độ {#why-vim-has-modes}

Trong phần lớn trình soạn thảo, phím chữ luôn gõ ra chữ đó, nên lệnh nào cũng cần chuột hoặc phải giữ thêm phím khác cùng lúc, như `Ctrl-Shift-K`. Trong chế độ Normal của Vim, các phím chữ được dành cho lệnh, nên những lệnh hay dùng nhất chỉ cần một phím: `w` tiến một từ, `x` xóa một ký tự, `.` lặp lại thay đổi vừa rồi. Cái giá là bạn phải chuyển sang chế độ Insert khi muốn gõ chữ, rồi quay lại chế độ Normal. Hình 1 cho thấy bốn chế độ bạn sẽ dùng.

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
<figcaption>Hình 1. Các chế độ chính của Vim. Bạn bắt đầu ở chế độ Normal. Chế độ Insert để gõ chữ, chế độ Visual để chọn một vùng trước khi thao tác trên nó, còn Command-line (dòng lệnh) dành cho tìm kiếm và các lệnh bắt đầu bằng dấu hai chấm (<code>:w</code>, <code>:%s</code>). <code>Esc</code> luôn đưa bạn về chế độ Normal. Các phím ghi cạnh mũi tên được giải thích bên dưới.</figcaption>
</figure>

Các cách thông dụng để vào chế độ Insert chỉ khác nhau ở chỗ con trỏ được đặt ở đâu trước:

```text
i    insert before the cursor          a    append after the cursor
I    insert at the first non-blank     A    append at the end of the line
o    open a new line below             O    open a new line above
```

`i` chèn trước con trỏ, `a` chèn sau con trỏ; `I` chèn ở ký tự đầu tiên không phải khoảng trắng của dòng, `A` chèn ở cuối dòng; `o` mở một dòng mới bên dưới, `O` mở một dòng mới bên trên. Nên học ngay `A` và `o`: "thêm gì đó vào cuối dòng này" và "thêm một dòng sau dòng này" là những thao tác sửa hay gặp nhất khi viết code.

## Di chuyển {#moving-around}

Trong chế độ Normal, con trỏ di chuyển bằng các *motion*, mỗi phím là một cách di chuyển. Trong danh sách, *blank* là một dấu cách hoặc tab. Những motion nên học trước tiên:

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

Vì sao lại là `hjkl`? Terminal của Bill Joy, chiếc ADM-3A, in các mũi tên lên chính những phím đó. Chúng được giữ lại vì khi gõ, tay phải của bạn vốn đặt ở đó, nên không phải với tới các phím mũi tên. Bạn không bắt buộc phải dùng chúng; phím mũi tên vẫn chạy. Các motion theo từ và theo tìm kiếm tiết kiệm được nhiều hơn hẳn. Nếu từ `learning_rate` nằm dưới ba dòng và lệch phải 17 ký tự, phím mũi tên cần 3 + 17 = 20 lần nhấn. `/lea` và Enter chỉ cần 5, miễn là không có chữ "lea" nào khác đứng trước.

Với `w`, `b` và `e`, thế nào được tính là một "từ"? Một chuỗi liên tiếp các chữ cái, chữ số và dấu gạch dưới, hoặc một chuỗi liên tiếp các ký tự còn lại không phải khoảng trắng. Vì vậy `model.train()` gồm bốn từ: `model`, `.`, `train`, `()`. Một dòng trống cũng được tính là một từ. Các phiên bản viết hoa (`W`, `B`, `E`) coi mọi thứ giữa hai dấu cách là một WORD, nên `model.train()` chỉ là một bước với `W` nhưng là bốn bước với `w`.

Phần lớn motion nhận một **số đếm** (count): `5j` đi xuống năm dòng, `3w` đi ba từ. Với `:set relativenumber` (có trong file cấu hình ở cuối bài), lề trái cho biết mỗi dòng cách con trỏ bao nhiêu dòng. Nếu cạnh dòng bạn muốn tới có số 8, hãy gõ `8j`.

Motion tiết kiệm được bao nhiêu? Hình 2 đếm thử trên một file thật: số phím ít nhất để đưa con trỏ tới một từ đích, một lần chỉ dùng bốn phím `h j k l` và một lần dùng thêm số đếm cùng các motion khác.

<figure class="nb-fig">
<img src="/assets/img/notebook/vim-keystrokes.png" alt="Hai panel. a: phân phối tích lũy của số phím cần cho 600 lần di chuyển ngẫu nhiên từ một vị trí con trỏ tới đầu một từ cách xa tối đa 30 dòng, trong một script huấn luyện Python dài 336 dòng. Có motion, mọi lần di chuyển mất từ 1 đến 7 phím và trung vị là 4; chỉ dùng h j k l, mỗi lần mất từ 2 đến 138 phím và trung vị là 25. b: số phím trung vị theo số dòng giữa con trỏ và đích: với h j k l, trung vị tăng từ 10 khi cùng dòng lên 34 khi cách 26 đến 30 dòng; với motion, nó luôn nằm trong khoảng 2 đến 5." loading="lazy">
<figcaption>Hình 2. Số phím ít nhất để tới một từ, với 600 lần di chuyển ngẫu nhiên trong một file Python 336 dòng. (a) Chỉ với <code>h j k l</code>, lần di chuyển trung vị mất 25 phím, nghĩa là một nửa số lần cần nhiều hơn thế; thêm số đếm, motion theo từ và <code>f</code>/<code>t</code> thì chỉ còn 4. (b) Trung vị theo khoảng cách. Với <code>h j k l</code>, nó tăng tới 34 phím với những từ cách 26 đến 30 dòng. Với motion, nó chỉ ở mức 2 đến 5, vì số đếm làm cho cú nhảy xa trở nên ngắn: xuống 20 dòng là <code>20j</code>, 3 phím. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: train.py từ nanoGPT của Karpathy (2022, giấy phép MIT). Hình vẽ riêng cho notebook này (tính toán).</span></figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="vim-motions" data-config='{}'></div>
<figcaption>Thử xem: bấm vào đoạn văn bản (hoặc dùng Tab để tới đó) rồi gõ phím Vim; ô này chỉ nhận phím khi đang được chọn. Di chuyển bằng w, b, e, 0 và $, rồi thử 3w, dw, d2w, cw (gõ một từ, rồi Esc), x, dd, u để undo, Ctrl-r để redo, và . để lặp lại thay đổi vừa rồi. Dòng bên dưới ghi tên từng lệnh theo cách Vim hiểu nó. Trên điện thoại, các nút bấm gửi đúng những phím đó.</figcaption>
</figure>

## Kết hợp operator và motion {#combining-operators-and-motions}

Các lệnh sửa của Vim được ghép từ nhiều phần, giống như những câu ngắn:

$$
\text{operator} \; + \; \text{count} \; + \; \text{motion or text object}
$$

Operator (toán tử) là động từ: làm gì. Motion cho biết làm tới đâu, từ con trỏ tới chỗ mà motion sẽ đưa bạn đến. Số đếm (count) thì có cũng được, không có cũng được. Ví dụ, `d` nghĩa là xóa và `w` nhảy tới từ kế tiếp, nên `dw` xóa từ con trỏ tới từ kế tiếp, còn `d2w` xóa hai từ. Các operator thông dụng (*register* là chỗ Vim giữ văn bản đã chép hoặc đã xóa, còn *yank* là cách Vim gọi việc chép):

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

Một operator gõ hai lần sẽ tác động lên cả dòng: `dd` xóa dòng, `yy` chép dòng, `cc` sửa dòng, `>>` thụt lề dòng, còn `3dd` xóa ba dòng. `x` xóa ký tự dưới con trỏ, và `p` đặt (dán) thứ bạn vừa xóa hoặc yank vào sau con trỏ (`P` thì dán vào trước). Vậy `ddp` đổi chỗ hai dòng: `dd` lấy dòng hiện tại đi, con trỏ khi đó nằm ở dòng kế tiếp, và `p` đặt dòng vừa lấy xuống dưới nó. Tương tự, `xp` đổi chỗ hai ký tự: đặt con trỏ ở chữ `e`, nó biến `teh` thành `the`.

Vì operator nào cũng dùng được với motion nào, một motion mới cho bạn nhiều lệnh mới. Học `}` (nhảy tới dòng trống kế tiếp) là bạn dùng được luôn `d}`, `y}`, `c}` và `>}`.

### Text object {#text-objects}

Motion đo từ vị trí con trỏ. **Text object** chọn cả một "thứ" bao quanh con trỏ, dù con trỏ đang nằm ở đâu bên trong nó. Chúng chỉ dùng được sau một operator (hoặc trong chế độ Visual). `i` nghĩa là "inner", chỉ phần nội dung bên trong, còn `a` nghĩa là "a whole one", nội dung cộng với dấu ngoặc kép, ngoặc đơn hoặc khoảng trắng bao quanh. Với `name = "adam"`, `di"` để lại `name = ""`, còn `da"` xóa luôn cả dấu ngoặc kép:

```text
iw  aw     a word (aw includes the space after it)
i"  a"     inside / around double quotes;  also i'  i`
i(  a(     inside / around parentheses;  also i[  i{  i<   (ib = i(, iB = i{)
ip  ap     a paragraph: lines up to the next blank line
it  at     inside / around an HTML or XML tag
```

Cụ thể: `iw aw` là một từ (`aw` tính cả khoảng trắng phía sau); `i" a"` là bên trong / bao quanh dấu ngoặc kép, tương tự có `i'` và `` i` ``; `i( a(` là bên trong / bao quanh dấu ngoặc đơn, tương tự có `i[`, `i{`, `i<`; `ip ap` là một đoạn, tức các dòng cho tới dòng trống kế tiếp; `it at` là bên trong / bao quanh một thẻ HTML hoặc XML.

Giả sử con trỏ đang ở đâu đó giữa hai dấu ngoặc của `optimizer = AdamW(params, lr=3e-4)`. Khi đó `ci(` xóa `params, lr=3e-4` và đưa bạn vào chế độ Insert, ngay giữa hai dấu ngoặc. `di"` làm rỗng một chuỗi, `yap` chép một đoạn (ví dụ một hàm được ngăn cách bằng các dòng trống), còn `dap` xóa đoạn đó. Bạn không bao giờ cần di chuyển tới đầu của "thứ" đó trước.

### Undo, redo và dấu chấm {#undo-redo-and-the-dot}

- `u` hoàn tác thay đổi vừa rồi; nhấn tiếp để lùi xa hơn. `Ctrl-r` làm lại (redo).
- Cả một lượt gõ trong chế độ Insert (từ `i` tới `Esc`) là một thay đổi, nên chỉ một lần `u` là xóa hết lượt đó.
- `.` lặp lại thay đổi vừa rồi tại vị trí con trỏ.

Dấu chấm lặp lại cả một lệnh, kể cả chữ bạn đã gõ: `cw`, rồi `new_name`, rồi `Esc` là một thay đổi, nên `.` làm lại toàn bộ. Nhờ vậy có một cách nhanh để đổi tên một biến ở vài chỗ: tìm nó bằng `/old_name`, gõ `cw`, rồi `new_name` và `Esc`, sau đó nhấn `n` để nhảy tới chỗ khớp tiếp theo và `.` để lặp lại thay đổi. Gặp chỗ nào muốn giữ nguyên thì nhấn thêm `n` để bỏ qua.

### Chế độ Visual {#visual-mode}

Khi bạn muốn nhìn thấy trước thứ mình sắp sửa, hãy chọn trước. `v` bắt đầu chọn theo ký tự, `V` chọn theo dòng, còn `Ctrl-v` chọn một *khối* hình chữ nhật. Mở rộng vùng chọn bằng bất kỳ motion nào, rồi áp một operator: `d`, `y`, `c`, `>`, `gU`.

Hãy dùng chế độ khối để sửa cùng một cột trên nhiều dòng. Để comment năm dòng Python:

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

Lệnh `:s` của Vim dùng để thay văn bản. Nó được viết giống lệnh thay thế của `sed` ([[Pipes and Text Processing]]): chữ `s`, rồi văn bản cũ và văn bản mới nằm giữa các dấu gạch chéo:

```text
:s/old/new/          replace the first "old" on the current line
:s/old/new/g         every "old" on the current line (g = global within the line)
:%s/old/new/g        every line in the file (% = the range "all lines")
:%s/old/new/gc       the same, but ask y/n at each match (c = confirm)
:10,20s/old/new/g    only lines 10 to 20
:%s/\<lr\>/learning_rate/g    whole word only: \< and \> match word boundaries
```

Lần lượt: thay chữ "old" đầu tiên trên dòng hiện tại; thay mọi chữ "old" trên dòng hiện tại (`g` = toàn bộ trong dòng); thay trên mọi dòng của file (`%` là phạm vi "tất cả các dòng"); như trên nhưng hỏi y/n ở từng chỗ khớp (`c` = confirm, xác nhận); chỉ thay từ dòng 10 tới 20; chỉ thay khi khớp nguyên từ, vì `\<` và `\>` khớp với ranh giới của từ.

Khi sửa code, hãy dùng dạng `/gc`. Nó dừng ở từng chỗ khớp và cho bạn thấy cả dòng đó, nên bạn có thể trả lời `n` ở chữ `lr` bên trong `clr_scheduler`. Nếu bạn chọn các dòng trong chế độ Visual trước rồi mới nhấn `:`, Vim sẽ tự viết `:'<,'>`, nghĩa là "từ dòng được chọn đầu tiên tới dòng được chọn cuối cùng", nên lệnh thay thế chỉ áp dụng cho vùng chọn. Sau khi tìm kiếm, `:noh` tắt phần tô sáng các chỗ khớp.

Mẫu tìm kiếm là biểu thức chính quy (regular expression), ngôn ngữ nhỏ để mô tả văn bản trong [[Pipes and Text Processing]]. Trong Vim, `.` `*` `^` `$` có nghĩa giống như trong `grep`. Các dấu `+`, `?`, `|` và dấu ngoặc nhóm cần một dấu gạch chéo ngược đứng trước; không có nó, chúng chỉ là chính ký tự đó. Nếu mẫu bắt đầu bằng `\v`, bạn bỏ được các dấu gạch chéo ngược này, như trong `grep -E`. Ví dụ, "train hoặc val, theo sau là _loss" được viết là `/\(train\|val\)_loss` hoặc ngắn hơn là `/\v(train|val)_loss`. Cả hai đều tìm ra `train_loss` và `val_loss`.

<figure class="nb-fig">
<div class="nb-widget" data-widget="terminal" data-config='{"cwd":"/home/alice/projects/vit","tasks":[{"prompt":"Mở config.yaml bằng vim.","hint":"vim config.yaml (vi config.yaml cũng được)","check":{"type":"editor_open","path":"/home/alice/projects/vit/config.yaml"}},{"prompt":"Đổi lr từ 3e-4 thành 1e-4, rồi lưu bằng :w (vẫn ở lại trong trình soạn thảo).","hint":"/3e rồi Enter đưa con trỏ tới chữ số 3 của 3e-4; r1 thay nó bằng số 1. Sau đó gõ :w và nhấn Enter.","check":[{"type":"file_contains","path":"/home/alice/projects/vit/config.yaml","text":"lr: 1e-4"},{"type":"file_not_contains","path":"/home/alice/projects/vit/config.yaml","text":"3e-4"}]},{"prompt":"Xóa dòng debug: true bằng dd rồi lưu.","hint":"G nhảy tới dòng cuối (debug: true), dd xóa dòng đó, rồi :w và Enter.","check":[{"type":"file_not_contains","path":"/home/alice/projects/vit/config.yaml","text":"debug"},{"type":"file_contains","path":"/home/alice/projects/vit/config.yaml","text":"lr: 1e-4"}]},{"prompt":"Sửa một chỗ bất kỳ (x xóa một ký tự), thử :q, rồi thoát mà không lưu.","hint":"x, rồi :q và Enter: Vim từ chối với lỗi E37 vì buffer đã thay đổi. :q! và Enter sẽ thoát và bỏ thay đổi đó.","check":[{"type":"editor_closed"},{"type":"vim_ex","regex":"^q!$"}]},{"prompt":"Mở lại config.yaml, đổi tên batch_size thành bs bằng :%s, rồi lưu và thoát.","hint":"vim config.yaml, rồi :%s/batch_size/bs/g và Enter, sau đó :wq và Enter.","check":[{"type":"file_contains","path":"/home/alice/projects/vit/config.yaml","text":"bs: 128"},{"type":"file_not_contains","path":"/home/alice/projects/vit/config.yaml","text":"batch_size"},{"type":"editor_closed"}]},{"prompt":"Quay lại shell, in file ra để kiểm tra cả ba chỗ đã sửa.","hint":"cat config.yaml","check":[{"type":"command_matches","regex":"^\\s*cat\\s+.*config\\.yaml"},{"type":"output_contains","text":"lr: 1e-4"},{"type":"output_contains","text":"bs: 128"},{"type":"output_not_contains","text":"debug"}]}]}'></div>
<figcaption>Thử xem: một shell luyện tập có kèm một Vim thu nhỏ. Làm lần lượt các nhiệm vụ trên config.yaml: mở file, sửa, lưu bằng :w, bị từ chối rồi ép thoát, thay thế bằng :%s, rồi cat kết quả. Phím chỉ được gửi tới trình soạn thảo khi nó đang được chọn (bấm vào nó); Esc vẫn ở lại trong trình soạn thảo. Dòng bên dưới ghi tên từng lệnh Vim khi nó chạy, và trên điện thoại, các nút bấm gửi Esc, :, các phím mũi tên, i, dd và u.</figcaption>
</figure>

## Register và clipboard {#registers-and-the-clipboard}

Mọi văn bản bị xóa hoặc được yank (chép) đều đi vào một **register**. Phần lớn chương trình chỉ có một clipboard, chỉ giữ thứ bạn chép gần nhất. Vim có nhiều register, mỗi cái có một tên bắt đầu bằng `"`:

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

Điều này giải thích một chuyện làm nhiều người mới dùng bất ngờ: bạn yank một dòng, xóa một dòng khác, nhấn `p`, và nhận được dòng vừa xóa. Lần xóa đã ghi đè lên register không tên. Thứ bạn yank vẫn nằm trong `"0`, nên `"0p` sẽ dán nó ra.

**Clipboard qua SSH.** Bạn có thể nghĩ `"+y` sẽ chép văn bản từ server về laptop. Không phải vậy, vì register `"+` là clipboard của máy mà Vim đang chạy trên đó. Qua SSH thì đó là server, một máy không có màn hình và không có clipboard. (`vim --version` hiện `+clipboard` nếu bản Vim này có hỗ trợ clipboard, `-clipboard` nếu không.) Có ba cách dùng được:

- **Chọn bằng terminal.** Trình giả lập terminal (terminal emulator) trên laptop của bạn chép được mọi thứ đang hiện trên màn hình. Nếu Vim đang bật hỗ trợ chuột, hãy giữ `Shift` (trên macOS thường là `Option`) trong lúc chọn để terminal, chứ không phải Vim, xử lý chuột. Hãy tắt số dòng trước (`:set nonu nornu`) để chúng không bị chép theo.
- **OSC 52.** Đây là tên của một chuỗi ký tự đặc biệt. Khi một chương trình trên server in nó ra, nhiều terminal không hiện nó lên mà đặt đoạn văn bản bên trong nó vào clipboard trên *laptop* của bạn. Neovim từ bản 0.10 trở đi tự bật cách này qua SSH nếu terminal báo là có hỗ trợ và bạn chưa đặt tùy chọn `clipboard`. Bên trong tmux, bước kiểm tra này có thể thất bại; từ bản 0.11, `let g:clipboard = 'osc52'` buộc dùng nó. Vim 9.2 (2026) có kèm sẵn một package tùy chọn tên `osc52` (`:help package-osc52`); các bản cũ hơn thì cần một plugin nhỏ. Nếu bạn làm việc trong tmux, nó có thể chuyển tiếp chuỗi này tới terminal của bạn.
- **Dán vào.** Để đưa văn bản từ laptop vào Vim, hãy vào chế độ Insert rồi dùng phím tắt dán của terminal. Các bản Vim cũ coi đoạn dán như thể bạn tự gõ và thêm thụt lề của chúng vào từng dòng, nên dòng sau cứ lùi sang phải hơn dòng trước. Vim và Neovim gần đây phân biệt được dán với gõ và tránh được chuyện này. Nếu vẫn gặp, hãy chạy `:set paste` trước khi dán và `:set nopaste` sau đó.

## File, buffer, window và tab {#files-buffers-windows-and-tabs}

Bạn có thể làm việc với nhiều file trong cùng một phiên Vim, không phải thoát trình soạn thảo mỗi lần. Ba từ sau có nghĩa riêng trong Vim:

- **Buffer** là một file đã được nạp vào bộ nhớ. `:e utils.py` mở một file (Tab để tự hoàn thành tên); `:ls` liệt kê các buffer; `:b 2` hoặc `:b util` chuyển sang một buffer; `:bn` và `:bp` đi vòng qua lần lượt.
- **Window** (cửa sổ) là một khung nhìn vào một buffer. `:sp file` chia màn hình theo chiều ngang, `:vsp file` theo chiều dọc. `Ctrl-w` rồi `h`, `j`, `k` hoặc `l` để di chuyển giữa các window; `Ctrl-w w` đi vòng qua lần lượt; `:q` đóng window hiện tại. Hai window có thể hiển thị hai phần khác nhau của cùng một file dài.
- **Tab page** là một bố cục gồm nhiều window: `:tabnew file`, rồi `gt` và `gT` để chuyển qua lại. Trong phần lớn trình soạn thảo khác, mỗi file đang mở có một tab riêng. Trong Vim, một tab chứa cả một cách sắp xếp các window, ví dụ script ở bên trái và file cấu hình của nó ở bên phải.

Một vài lệnh nối Vim với shell:

```text
:!python train.py --dry-run     run a shell command, see its output, return to Vim
:r !date                         read a command's output into the file below the cursor
:w                               write first: the shell sees the file on disk, not Vim's buffer
```

`:!lệnh` chạy một lệnh shell, cho bạn xem output rồi quay lại Vim; `:r !date` đọc output của một lệnh vào file, ngay dưới con trỏ; và nhớ `:w` trước: shell nhìn thấy file trên đĩa, chứ không phải buffer của Vim.

Để so sánh hai file cấu hình cạnh nhau, chạy `vimdiff a.yaml b.yaml` (hoặc `vim -d a.yaml b.yaml`). `]c` và `[c` nhảy qua lại giữa các chỗ khác nhau.

Một file như `/etc/hosts` thuộc về root, tức quản trị viên, và người dùng thường không được sửa. `sudo vim /etc/hosts` sẽ chạy cả trình soạn thảo dưới quyền root, cùng với cấu hình và mọi plugin bạn đã cài, và khi đó một sai sót hay một plugin xấu có thể sửa bất kỳ file nào trên hệ thống. Thay vào đó, hãy dùng `sudoedit /etc/hosts`. Lệnh này chép file ra, mở bản sao bằng trình soạn thảo của bạn dưới chính người dùng của bạn, và chỉ ghi ngược lại bằng quyền root khi bạn thoát. Đặt `export EDITOR=vim` trong `~/.bashrc` để `sudoedit`, `git commit` và `crontab -e` đều chọn Vim (xem [[Users, Permissions and Scripts]]).

## Ghi một macro {#recording-a-macro}

Dấu chấm chỉ lặp lại một thay đổi. Nếu một thao tác có nhiều bước và phải làm trên nhiều dòng, hãy ghi lại các phím thành một *macro* rồi phát lại. `qa` bắt đầu ghi vào register `a` (dòng trạng thái hiện `recording @a`), bạn thực hiện thao tác một lần, rồi `q` để dừng. `@a` phát lại nó, `@@` phát lại macro vừa dùng, còn `10@a` phát lại mười lần.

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

Vim đọc `~/.vimrc` khi khởi động (Neovim đọc `~/.config/nvim/init.vim` hoặc `init.lua`). File này gọi là *vimrc* và chứa các thiết lập của bạn. Không có nó, Vim không hiện số dòng và thụt lề bằng tab. Các dòng dưới đây thay đổi điều này và vài thứ khác để viết Python. Hãy đặt chúng vào `~/.vimrc` trên mọi server bạn dùng. Bạn có thể chép file bằng `scp`, lệnh chép file qua SSH, hoặc giữ nó trong một repository Git cùng với các file cấu hình khác ([[Git on the Command Line]]).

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

Trong file vimrc, dấu ngoặc kép mở đầu một comment. Mỗi dòng `set` là một lệnh bình thường, nên bạn có thể thử từng dòng trong Vim đang chạy trước (`:set relativenumber`) và giữ lại nếu thấy thích. `:set tabstop?` cho xem giá trị hiện tại của một tùy chọn, còn `:help 'tabstop'` giải thích nó. Hãy học các lệnh có sẵn trước khi thêm plugin. Nếu phụ thuộc vào hai mươi plugin, bạn sẽ thấy thiếu chúng trên mọi server mới chưa cài.

Dòng `set expandtab` đặc biệt quan trọng với Python, vì Python dựa vào thụt lề để biết những dòng nào thuộc về nhau. Một tab trông rộng bằng 4 hay 8 dấu cách là tùy trình soạn thảo. Nếu một dòng thụt lề bằng tab còn dòng sau bằng dấu cách, với bạn chúng có thể trông như nhau, nhưng Python không biết chúng có bằng nhau không, và nó dừng với `TabError: inconsistent use of tabs and spaces`. Với `expandtab`, mọi lần thụt lề đều chỉ là dấu cách. Để tìm các tab đã có sẵn trong một file, hãy tìm bằng `/\t`, trong đó `\t` là một tab; `:retab` thay chúng bằng dấu cách.

## Học thế nào, và Vim còn có ở đâu nữa {#how-to-learn-it-and-where-else-it-lives}

- **`vimtutor`.** Chạy `vimtutor` trong terminal. Đó là một bài học tương tác 30 phút ngay bên trong Vim, có sẵn trong mọi bản cài Vim đầy đủ (Neovim có `:Tutor`). Làm một lần, rồi làm lại một tuần sau.
- **Dùng nó cho việc nhỏ trước.** Lời nhắn commit, sửa file cấu hình, sửa nhanh trên server. Giữ trình soạn thảo quen thuộc cho các việc lớn cho tới khi Vim trở nên tự nhiên.
- **Mỗi tuần học một thứ mới.** Một motion (`f`, `%`), một text object (`ci(`), phím dấu chấm. Mỗi motion hay text object mới đều dùng được với mọi operator bạn đã biết.
- **Chế độ Vim ở nơi khác.** Bạn dùng được cùng những phím này trong nhiều chương trình khác: VS Code có extension VSCodeVim (và một extension chạy bằng Neovim), các IDE của JetBrains có IdeaVim, JupyterLab và nhiều trình duyệt có extension dùng phím Vim, còn Obsidian có sẵn tùy chọn này trong phần cài đặt. Bản thân Bash cũng có chế độ vi (`set -o vi` trong `~/.bashrc`): nhấn `Esc` trên dòng lệnh và sửa nó bằng motion của Vim. Còn `less` và `man` vốn đã dùng `j`, `k`, `/` và `n`, như bạn đã thấy trong [[Pipes and Text Processing]]. Không phải chương trình terminal nào cũng vậy: trong `htop`, gõ một chữ `k` sẽ mở menu để kill một tiến trình.

## Tóm tắt nhanh {#cheat-sheet}

Các lệnh trong bài, gom lại một chỗ. Hãy học bốn dòng đầu trước.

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

Hoặc file đang được mở trong một Vim khác, có thể trong một cửa sổ tmux bị bỏ quên, hoặc một phiên trước đã sập và để lại các thay đổi chưa lưu. Nhấn `q`, tìm và đóng Vim kia, hoặc mở lại và nhấn `r` để khôi phục thay đổi; đừng chọn "Edit anyway": mỗi bên sẽ có bản sao riêng của file, và bên lưu sau cùng sẽ ghi đè lên thay đổi của bên kia.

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

**Hình 2: toàn bộ số đo.** Số phím cần để tới một từ, tính trên <code>train.py</code> của nanoGPT (336 dòng Python). Với 600 lần di chuyển ngẫu nhiên từ một vị trí con trỏ tới đầu một từ cách xa tối đa 30 dòng, một chương trình thử các chuỗi phím có thể có từ mọi vị trí con trỏ (tìm đường ngắn nhất) và giữ lại chuỗi ngắn nhất. Mỗi lần nhấn phím tính là một, nên <code>20j</code> tính là 3. Con trỏ di chuyển đúng như trong Vim: khi đi qua một dòng ngắn hơn, <code>j</code> và <code>k</code> vẫn nhớ cột ban đầu.

(a) Chỉ với <code>h j k l</code>, lần di chuyển trung vị mất 25 phím và cứ mười lần thì có một lần mất từ 54 phím trở lên. Thêm số đếm (<code>12j</code>, <code>3w</code>), các motion theo từ, <code>0 ^ $</code> và <code>f</code>/<code>t</code> đưa trung vị xuống 4 và những lần tệ nhất chỉ còn 7.

(b) Trung vị với <code>h j k l</code> tăng theo khoảng cách, từ 10 phím khi cùng dòng tới 34 khi cách 26 đến 30 dòng; với motion, nó chỉ ở mức 2 đến 5, vì có số đếm thì nhảy 20 dòng (<code>20j</code>, 3 phím) cũng rẻ gần bằng nhảy 2 dòng. Tìm kiếm bằng <code>/</code> chỉ ngắn hơn nữa ở 6% số lần di chuyển này; nó có lợi khi bạn biết từ cần tới nhưng không biết nó ở đâu. Một số motion không được đưa vào phép tính (<code>gg</code>, các motion theo WORD, <code>H M L</code> để tới đầu, giữa và cuối màn hình, và mark, tức các vị trí đã lưu), nên trong thực tế số phím khi dùng motion còn có thể thấp hơn.

</div>
