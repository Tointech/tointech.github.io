---
title: Positional Encoding
subtitle: "Mã hóa vị trí"
updated: 2027-01-02
order: 5
tags: [deep-learning, nlp]
---

> **Vì sao quan trọng?** [[Attention]] coi đầu vào là một *tập hợp*: xáo trộn các token thì đầu ra cũng bị xáo trộn đúng theo cách đó, ngoài ra không có gì thay đổi. Vì vậy, nếu không có thêm trợ giúp, câu "dog bites man" (chó cắn người) và "man bites dog" (người cắn chó) trông y hệt nhau đối với nó. Positional encoding (mã hóa vị trí) giúp mô hình nhìn thấy thứ tự. Cách gốc cộng vào embedding của mỗi token một vector khác nhau cho từng vị trí. Phần lớn mô hình ngôn ngữ hiện nay thì xoay vector query và key một góc phụ thuộc vào vị trí.

**Cần biết trước:** [[Vectors]] · [[Dot Product]] · [[Embeddings]] · [[Attention]]<br>**Đọc tiếp:** [[Transformer]] · [[Language Models]] · [[Long Context]]
{: .nb-path}

## Một mã vạch cho mỗi vị trí {#a-barcode-for-every-position}

Ta muốn cho mỗi vị trí một vector riêng, giống như một mã vạch, mà mạng đọc được. Nếu ghi chính số thứ tự (1, 2, 3, ..., 4000) vào một tọa độ của vector token thì không ổn. Các thành phần của embedding thường nhỏ, hay dưới 1, nên một con số 4000 đặt cạnh chúng sẽ lấn át mọi tích vô hướng.

Thay vào đó, **mã hóa hình sin** (sinusoidal encoding) của Transformer gốc dùng nhiều kim đồng hồ quay với tốc độ khác nhau. Cứ qua một vị trí, mỗi kim quay thêm một chút. Kim nhanh nhất quay hết một vòng sau khoảng 6 vị trí, kim tiếp theo chậm hơn một chút, còn kim chậm nhất cần hàng chục nghìn vị trí mới quay hết một vòng. Vị trí của một kim được ghi lại bằng hai con số, là sin và cos của góc của nó.

Cách này có ba ưu điểm. Tất cả các kim cộng lại phân biệt được các vị trí, giống như giờ, phút và giây cùng nhau cho biết thời điểm trong ngày. Mọi con số đều nằm giữa −1 và 1. Và các vị trí gần nhau có những con số giống nhau, vì không kim nào quay xa trong một bước so với cả vòng.

## Mã hóa hình sin {#the-sinusoidal-encoding}

Gọi $$d$$ là số thành phần của một vector token, một số chẵn. Mã hóa $$PE(pos)$$ của vị trí $$pos = 0, 1, 2, \dots$$ cũng có $$d$$ thành phần. Chúng tạo thành $$d/2$$ cặp, mỗi cặp ứng với một kim đồng hồ, đánh số $$i = 0, 1, \dots, d/2 - 1$$. Thành phần $$2i$$ là sin và thành phần $$2i + 1$$ là cos của góc của kim $$i$$:

$$
\begin{aligned}
PE(pos, 2i) &= \sin(\omega_i \, pos), \\
PE(pos, 2i+1) &= \cos(\omega_i \, pos),
\end{aligned}
\qquad \omega_i = \frac{1}{10000^{2i/d}} .
$$

- $$\omega_i$$, gọi là **tần số**, là góc tính bằng radian mà kim $$i$$ quay thêm ở mỗi vị trí. Cả vòng là $$2\pi$$ radian, nên cần $$2\pi / \omega_i$$ vị trí, gọi là **bước sóng**.
- Kim nhanh nhất có $$\omega_0 = 1$$ và bước sóng $$2\pi \approx 6.3$$ vị trí. Kim chậm nhất có $$i = d/2 - 1$$ và bước sóng $$2\pi \cdot 10000^{(d-2)/d}$$, gần bằng $$2\pi \cdot 10000 \approx 63{,}000$$ vị trí khi $$d$$ lớn. Từ kim này sang kim kế tiếp, bước sóng được nhân với cùng một hệ số, $$10000^{2/d}$$.
- Mã hóa vị trí được **cộng** vào embedding của token: đầu vào của lớp đầu tiên tại vị trí $$pos$$ là $$x_{pos} = E[\text{token}] + PE(pos)$$, trong đó $$E[\text{token}]$$ là hàng của token trong bảng embedding. Phép cộng không làm hai thứ lẫn lộn đến mức không tách được: trong không gian hàng trăm chiều, vector token và vector vị trí có thể nằm theo những hướng gần vuông góc, nên một ma trận học được vẫn đọc được thứ này mà không dính thứ kia.
- Thứ tự các thành phần có thể khác nhau. Có code xen kẽ sin và cos như ở đây. Có code đặt tất cả sin trước rồi đến tất cả cos. Hai cách chứa cùng những con số, nhưng trọng số huấn luyện theo thứ tự này sẽ không dùng được với thứ tự kia.

<figure class="nb-fig">
<div class="nb-widget" data-widget="positional" data-config='{"d":32,"n":50}'></div>
<figcaption>Thử xem: mỗi hàng là vector mã hóa của một vị trí, gồm d = 32 con số (xanh là dương, cam là âm). Các kim nhanh ở bên trái, nơi màu thay đổi từ hàng này sang hàng khác. Các kim chậm ở bên phải, nơi màu gần như không đổi. Di chuột lên một hàng: đường cong bên phải là tích vô hướng của hàng đó với mọi vị trí khác. Nó đạt đỉnh tại chính hàng đó, bằng d/2 = 16, vì mỗi cặp trong d/2 cặp đóng góp sin² + cos² = 1. Hình dạng giữ nguyên dù bạn di chuột tới đâu, vì tích vô hướng chỉ phụ thuộc vào khoảng cách.</figcaption>
</figure>

Công thức này cũng được dùng ngoài ngôn ngữ. [[Diffusion Models]] tạo ra một bức ảnh bằng cách khử nhiễu qua nhiều bước có đánh số, và chúng cho mạng biết số thứ tự của bước hiện tại bằng chính các hàm sin và cos này.

## Vị trí tương đối là phép xoay {#relative-positions-are-rotations}

Thứ tự thường quan trọng dưới dạng khoảng cách: "từ ngay trước từ này", "từ cách đây 3 token về trước". Sẽ có ích nếu cách mã hóa xử lý một khoảng cách như vậy giống nhau ở mọi chỗ trong văn bản.

Các kim đồng hồ làm được điều này. Một kim có tần số $$\omega = 0.5$$ quay 0.5 radian mỗi vị trí. Từ vị trí 2 đến vị trí 5, góc của nó đi từ $$0.5 \cdot 2 = 1$$ đến $$0.5 \cdot 5 = 2.5$$. Từ vị trí 10 đến vị trí 13, góc đi từ 5 đến 6.5. Cả hai lần nó đều quay 1.5: ba bước luôn ứng với cùng một góc quay.

Tổng quát, tiến thêm $$k$$ bước làm kim quay một góc $$\omega k$$, dù xuất phát từ vị trí $$pos$$ nào. Viết cho một cặp tọa độ, đó là một ma trận xoay không chứa $$pos$$. Nó suy ra từ các công thức cộng $$\sin(a + b) = \sin a \cos b + \cos a \sin b$$ và $$\cos(a + b) = \cos a \cos b - \sin a \sin b$$, với $$a = \omega \, pos$$ và $$b = \omega k$$:

$$
\begin{pmatrix} \sin(\omega (pos+k)) \\ \cos(\omega (pos+k)) \end{pmatrix} = \begin{pmatrix} \cos \omega k & \sin \omega k \\ -\sin \omega k & \cos \omega k \end{pmatrix} \begin{pmatrix} \sin(\omega \, pos) \\ \cos(\omega \, pos) \end{pmatrix} .
$$

Từ đó có hai điều hữu ích:

- **Tích vô hướng giữa hai vector mã hóa chỉ phụ thuộc vào khoảng cách giữa chúng:** $$PE(p)^\top PE(p+k) = \sum_i \cos(\omega_i k)$$. Mỗi cặp đóng góp $$\sin a \sin b + \cos a \cos b$$, chính là $$\cos(b - a)$$, tức cos của góc mà kim đã quay giữa hai vị trí. Tổng lớn nhất khi $$k = 0$$, lúc mọi cos đều bằng 1.
- **"Nhìn lùi lại 3 token" trở nên dễ biểu diễn.** Trong [[Attention]], ma trận query $$W_Q$$ chỉ cần chứa một phép xoay cố định, ứng với $$-3$$ bước. Phép xoay này biến $$PE(p)$$ thành $$PE(p-3)$$. Nếu $$W_K$$ chuyển các mã hóa đi nguyên vẹn, thì theo ý thứ nhất, query này khớp nhất với key ở vị trí $$p - 3$$. Cùng một ma trận đó dùng được ở mọi $$p$$.

## Tính tay các hàm sin với d = 4 {#the-sinusoids-for-d--4-by-hand}

Lấy $$d = 4$$, khi đó có hai tần số: $$\omega_0 = 1$$ và $$\omega_1 = 1/10000^{2/4} = 1/100$$. Mã hóa là $$PE(pos) = \big(\sin pos,\ \cos pos,\ \sin(pos/100),\ \cos(pos/100)\big)$$.

| vị trí | $$\sin pos$$ | $$\cos pos$$ | $$\sin(pos/100)$$ | $$\cos(pos/100)$$ |
|---|---|---|---|---|
| 0 | 0 | 1 | 0 | 1 |
| 1 | 0.8415 | 0.5403 | 0.0100 | 1.0000 |
| 2 | 0.9093 | −0.4161 | 0.0200 | 0.9998 |

**Duy nhất và bị chặn.** Mỗi hàng đều khác nhau, mọi phần tử đều nằm trong $$[-1, 1]$$, và mọi vector đều có độ dài $$\sqrt{2}$$, vì mỗi cặp trong hai cặp đóng góp $$\sin^2 + \cos^2 = 1$$ vào tổng bình phương.

**Chỉ phụ thuộc khoảng cách.** Các vị trí liền kề có cùng tích vô hướng dù chúng nằm ở đâu:

- $$PE(0)^\top PE(1) = 0 \cdot 0.8415 + 1 \cdot 0.5403 + 0 \cdot 0.0100 + 1 \cdot 1.0000 = 1.5403$$.
- $$PE(1)^\top PE(2)$$ $$= 0.8415 \cdot 0.9093 + 0.5403 \cdot (-0.4161)$$ $$+\, 0.0100 \cdot 0.0200 + 1.0000 \cdot 0.9998$$ $$= 0.7652 - 0.2248 + 0.0002 + 0.9998$$ $$= 1.5403$$.

Công thức $$\sum_i \cos(\omega_i k)$$ cho cùng kết quả: với $$k = 1$$ và hai tần số 1 và 0.01, nó bằng $$\cos(1) + \cos(0.01) = 0.5403 + 0.99995 = 1.5403$$.

**Phép xoay.** Cặp đầu tiên của vị trí 1 là $$(0.8415, 0.5403)$$. Đi thêm một bước, nó quay $$\omega_0 \cdot 1 = 1$$ radian. Ma trận xoay ở trên cho

- thành phần thứ nhất: $$\cos 1 \cdot 0.8415 + \sin 1 \cdot 0.5403 = 0.4546 + 0.4546 \approx 0.9093$$,
- thành phần thứ hai: $$-\sin 1 \cdot 0.8415 + \cos 1 \cdot 0.5403 = -0.7081 + 0.2919 \approx -0.4161$$.

Đây chính là cặp đầu tiên của vị trí 2 trong bảng. (Các tổng lệch ở chữ số cuối vì từng số hạng đã được làm tròn.)

## Vị trí tuyệt đối học được {#learned-absolute-positions}

GPT-2 và BERT, hai mô hình ngôn ngữ Transformer ra đời năm 2019 và 2018, thì *học* một vector cho mỗi vị trí. Chúng có một bảng [[Embedding]] thứ hai với mỗi hàng ứng với một vị trí, và hàng đó được cộng vào embedding của token giống như vector hình sin. Cách này có một giới hạn rõ ràng. GPT-2 được huấn luyện trên văn bản dài tối đa 1,024 token, nên bảng của nó có 1,024 hàng. Token thứ 1,025 không có hàng nào, nên không thể chạy mô hình trên văn bản dài hơn.

Một bảng như vậy học được gì? Hình 1 xem bảng vị trí của GPT-2 small, mô hình GPT-2 nhỏ nhất, và so sánh nó với mã hóa hình sin.

<figure class="nb-fig">
<img src="/assets/img/notebook/positional-encoding-gpt2.png" alt="Ba panel. a: bản đồ nhiệt 1024 x 1024 của độ tương đồng cosine giữa các vector vị trí học được của GPT-2, đỏ là dương và xanh là âm; một dải đỏ rộng chạy dọc đường chéo, hai bên là các dải xanh và đỏ xen kẽ uốn cong về phía các góc, với độ tương đồng xuống tới khoảng −0.9. b: cùng loại bản đồ nhiệt cho mã hóa hình sin với d = 768; một đường chéo đỏ đậm mảnh trên nền đỏ nhạt, càng xa đường chéo càng phai dần, mọi độ tương đồng đều nằm giữa 0.16 và 1. c: ba thành phần chính đầu tiên của bảng vị trí GPT-2 vẽ theo vị trí; hai thành phần đầu là các dao động trơn gần ba chu kỳ trên 1024 vị trí, lệch nhau một phần tư chu kỳ như một cặp sin và cos, còn thành phần thứ ba giảm chậm, gần như đơn điệu." loading="lazy">
<figcaption>Hình 1. Những gì GPT-2 small học được, so với công thức hình sin. (a) [[Cosine Similarity|Độ tương đồng cosine]] giữa mọi cặp vector vị trí học được: các vị trí sát nhau gần như giống hệt, rồi độ tương đồng giảm, chuyển sang âm và tăng trở lại, giống một làn sóng. (b) Cùng bản đồ đó cho mã hóa hình sin: đậm ở gần đường chéo, nhạt ở những chỗ khác. (c) 768 con số của mỗi vị trí gần như chỉ thay đổi theo ba hướng, tìm được bằng [[PCA]]: chúng giải thích 90% khác biệt giữa các hàng. Hai hướng đầu là hai sóng lệch nhau một phần tư chu kỳ, giống hệt sin và cos. Vậy quá trình huấn luyện đã tự tìm ra một cách mã hóa có kim đồng hồ. <a href="#figure-1-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: embedding vị trí của GPT-2 small (Radford et al. 2019; openai-community/gpt2, giấy phép MIT). Hình vẽ riêng cho notebook này (tính toán).</span></figcaption>
</figure>

**Phép cộng tác động thế nào lên điểm.** Phép cộng trộn nội dung và vị trí vào nhau trong các điểm attention. Gọi $$x_m$$ là embedding của token ở vị trí $$m$$ và $$p_m$$ là vector vị trí của nó, học được hay hình sin đều được. Attention chỉ thấy tổng $$x_m + p_m$$. Điểm của query $$m$$ và key $$n$$ là tích của hai tổng với ma trận $$M = W_Q W_K^\top$$ ở giữa ([[Attention]]; ta bỏ qua phép chia cho $$\sqrt{d_k}$$). Khai triển ra, nó có bốn số hạng:

$$
\begin{aligned}
(x_m + p_m)^\top M (x_n + p_n) &= x_m^\top M x_n + x_m^\top M p_n \\
&\quad + p_m^\top M x_n + p_m^\top M p_n , \\
M &= W_Q W_K^\top .
\end{aligned}
$$

Số hạng đầu so nội dung với nội dung, đúng thứ ta muốn. Hai số hạng tiếp theo so nội dung với một vị trí tuyệt đối, chẳng hạn "từ này" với "ô số 57". Số hạng cuối so hai vị trí với nhau. Ta muốn nó chỉ phụ thuộc vào khoảng cách $$n - m$$, để "3 token về trước" có cùng ý nghĩa ở mọi nơi. Điều đó đúng với những ma trận $$M$$ đặc biệt, chẳng hạn khi $$M$$ giữ nguyên các vector hình sin, nhưng không đúng với phần lớn ma trận.

Vậy mạng có thể học cách dùng khoảng cách, nhưng không có gì buộc nó phải làm vậy. Vector vị trí cũng chỉ được cộng một lần, trước lớp đầu tiên. Mọi lớp về sau phải đọc nó từ một vector mà các lớp trước đó đã cộng thêm đầu ra của mình vào ([[Residual Connections]]).

## Mã hóa vị trí bằng phép xoay (RoPE) {#rotary-position-embedding-rope}

Phần lớn các mô hình ngôn ngữ lớn (LLM) ngày nay, chẳng hạn các mô hình Llama của Meta và hầu hết các mô hình mở về sau, dùng **RoPE**, viết tắt của rotary position embedding. Nó không cộng thêm gì vào đầu vào. Thay vào đó, bên trong *mỗi* lớp attention, nó xoay mỗi query và key. Một vector ở vị trí $$m$$ được xoay góc $$m \, \omega_i$$ trong cặp tọa độ thứ $$i$$ của nó, với cùng các tần số $$\omega_i$$ như mã hóa hình sin.

**Vì sao phép xoay có tác dụng.** Ta muốn điểm của một query và một key phụ thuộc vào nội dung và khoảng cách giữa chúng, chứ không phụ thuộc vào chỗ của cặp này trong văn bản. Tích vô hướng của hai vector 2 chiều chỉ phụ thuộc vào độ dài của chúng và góc giữa chúng. Lấy một cặp tọa độ với $$\omega = 1$$, tức là vector quay 1 radian mỗi vị trí. Hãy xoay query một góc 3 vì nó ở vị trí 3, và xoay key một góc 1 vì nó ở vị trí 1. Góc giữa chúng đã thay đổi 2, đúng bằng khoảng cách giữa hai vị trí. Giờ chuyển chính cặp đó đến vị trí 7 và 5. Cả hai vector quay thêm 4, nên góc giữa chúng vẫn vậy, và điểm cũng vậy. Hình 2 bên dưới vẽ ví dụ này.

**Cùng lập luận đó dưới dạng công thức.** Chia $$q$$ và $$k$$ thành $$d/2$$ cặp tọa độ. Ở đây $$d$$ là kích thước query của một head, gọi là $$d_k$$ trong [[Attention]], không phải độ rộng mô hình, và các $$\omega_i$$ cũng được tính với $$d$$ này. Gọi $$R(\theta) = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}$$ là phép xoay một vector 2 chiều một góc $$\theta$$. Với cặp $$i$$, query ở vị trí $$m$$ và key ở vị trí $$n$$ trở thành

$$
\tilde q_m = R(m\,\omega_i)\, q, \qquad \tilde k_n = R(n\,\omega_i)\, k .
$$

Cần hai tính chất của phép xoay. Chuyển vị một ma trận xoay thì được phép xoay ngược lại, $$R(a)^\top = R(-a)$$. Và hai phép xoay liên tiếp thì cộng các góc lại, $$R(a) R(b) = R(a + b)$$. Khi đó tích vô hướng là

$$
\tilde q_m^\top \tilde k_n = q^\top R(m\omega_i)^\top R(n\omega_i)\, k
$$

$$
= q^\top R(-m\omega_i)\, R(n\omega_i)\, k
$$

$$
= q^\top R\big((n - m)\,\omega_i\big)\, k .
$$

Các vị trí tuyệt đối đã triệt tiêu lẫn nhau: điểm chỉ còn phụ thuộc vào nội dung ($$q$$, $$k$$) và độ lệch $$n - m$$. Điểm đầy đủ là tổng của đại lượng này qua $$d/2$$ cặp.

<figure class="nb-fig">
<svg viewBox="0 0 560 290" width="560" role="img" aria-label="RoPE xoay một query và một key những góc tỉ lệ với vị trí của chúng; với vị trí 3 và 1, cũng như vị trí 7 và 5, góc giữa chúng là như nhau">
<circle class="cm thin dash" cx="140" cy="145" r="94.9"/>
<line class="grid" x1="30" y1="145" x2="250" y2="145"/><line class="grid" x1="140" y1="35" x2="140" y2="255"/>
<line class="c1 thick" x1="140" y1="145" x2="107.0" y2="192.8"/><polygon class="f1" points="101.8,200.2 103.7,190.5 110.2,195.0"/><text class="t tc" x="93.9" y="215.7">q xoay góc 3</text>
<line class="c2 thick" x1="140" y1="145" x2="161.2" y2="61.8"/><polygon class="f2" points="163.4,53.1 165.0,62.8 157.3,60.8"/><text class="t tc" x="166.8" y="43.5">k xoay góc 1</text>
<text class="tb tc" x="140" y="16">query ở 3, key ở 1</text>
<text class="ts tc" x="140" y="282">góc giữa hai vector 159.6°, điểm q·k = −6.627</text>
<circle class="cm thin dash" cx="420" cy="145" r="94.9"/>
<line class="grid" x1="310" y1="145" x2="530" y2="145"/><line class="grid" x1="420" y1="35" x2="420" y2="255"/>
<line class="c1 thick" x1="420" y1="145" x2="405.5" y2="88.8"/><polygon class="f1" points="403.2,80.1 409.3,87.8 401.6,89.8"/><text class="t tc" x="399.7" y="70.5">q xoay góc 7</text>
<line class="c2 thick" x1="420" y1="145" x2="469.1" y2="215.4"/><polygon class="f2" points="474.3,222.8 465.9,217.7 472.4,213.1"/><text class="t tc" x="482.3" y="238.3">k xoay góc 5</text>
<text class="tb tc" x="420" y="16">query ở 7, key ở 5</text>
<text class="ts tc" x="420" y="282">góc giữa hai vector 159.6°, điểm q·k = −6.627</text>
</svg>
<figcaption>Hình 2. RoPE trên một cặp tọa độ với ω = 1, cho q = (1, 2) và k = (3, 1). Mỗi vector được xoay một góc bằng vị trí của nó (tính bằng radian). Dịch cả hai vị trí thêm 4 sẽ xoay toàn bộ hình nhưng giữ nguyên góc giữa q và k, nên điểm attention vẫn như cũ: nó chỉ phụ thuộc vào độ lệch 3 − 1 = 7 − 5 = 2.</figcaption>
</figure>

Bài báo RoFormer, nơi giới thiệu RoPE, vẽ cùng ý tưởng này cho cả một vector (Hình 3).

<figure class="nb-fig">
<img src="/assets/img/notebook/positional-encoding-rope.png" alt="Sơ đồ trong bài báo RoFormer. Phía trên, trong một khung nét đứt ghi d=2: một cặp query hoặc key (x1, x2) với góc hằng theta 1 và vị trí m được xoay một góc m theta 1 trên đồ thị 2 chiều, cho ra cặp đã mã hóa vị trí (x'1, x'2). Phía dưới: sáu vector query hoặc key ở các vị trí 1 đến 6, mỗi vector được chia thành các cặp có màu với các góc theta 1 đến theta d/2, trở thành các vector đã mã hóa vị trí với sắc màu khác nhau ở mỗi vị trí." width="640" loading="lazy">
<figcaption>Hình 3. RoPE theo cách vẽ trong bài báo RoFormer. Phía trên (d = 2): một cặp query hoặc key (x₁, x₂) ở vị trí m được xoay một góc mθ₁. Phía dưới: một query hoặc key d chiều được chia thành d/2 cặp, mỗi cặp có tần số riêng θ₁ … θ_{d/2} (tức ω_i trong bài này), và mọi cặp đều được xoay một góc tỉ lệ với vị trí của token, ở đây từ 1 đến 6; sắc màu cho thấy góc xoay thay đổi theo vị trí.
<span class="nb-credit">Nguồn: Su et al. (2021), <a href="https://arxiv.org/abs/2104.09864">RoFormer: Enhanced Transformer with Rotary Position Embedding</a>, Fig. 1. CC BY-NC-ND 4.0.</span></figcaption>
</figure>

**Kiểm tra bằng số** với Hình 2, trong đó $$\omega = 1$$, $$q = (1, 2)$$ và $$k = (3, 1)$$.

- **Vị trí 3 và 1.** Query được xoay 3 radian: $$\tilde q = (\cos 3 \cdot 1 - \sin 3 \cdot 2,\ \sin 3 \cdot 1 + \cos 3 \cdot 2) = (-1.272, -1.839)$$. Tương tự, xoay $$k$$ 1 radian cho $$\tilde k = (0.779, 3.065)$$. Điểm là $$(-1.272) \cdot 0.779 + (-1.839) \cdot 3.065 = -6.627$$.
- **Vị trí 7 và 5.** Giờ $$\tilde q = (-0.560, 2.165)$$ và $$\tilde k = (1.810, -2.593)$$. Điểm lại là $$(-0.560) \cdot 1.810 + 2.165 \cdot (-2.593) = -6.627$$.
- **Theo công thức.** Trong cả hai trường hợp, $$n - m = -2$$. Xoay $$k$$ −2 radian cho $$R(-2)\,k = (-0.339, -3.144)$$, và $$q^\top R(-2)\,k = 1 \cdot (-0.339) + 2 \cdot (-3.144) = -6.627$$.

(Các tích được tính với giá trị chưa làm tròn.)

Thiết kế này có một số ưu điểm:

- **Điểm phụ thuộc vào khoảng cách.** "Nhìn lùi lại 3 token" có cùng ý nghĩa ở vị trí 10 cũng như ở vị trí 10,000, trong mọi lớp.
- **Nội dung được giữ nguyên.** Phép xoay giữ nguyên độ dài, và các value $$v$$ không bị xoay, nên thông tin một token gửi đi không bị trộn lẫn với vị trí của nó.
- **Nhiều thang đo cùng lúc.** Các cặp nhanh ($$\omega_i$$ lớn) quay nhiều sau mỗi bước, nên điểm của chúng thay đổi rõ rệt khi một token ở xa thêm một vị trí. Các cặp chậm hầu như không quay qua hàng nghìn token, nên ở đó query có thể khớp với key chỉ theo nội dung, kể cả khi key ở rất xa phía trước.
- **Không có tham số**, và mỗi tọa độ mới chỉ cần hai phép nhân, một với cos và một với sin.
- **Không chỉ dành cho chuỗi.** Khi attention làm việc trên một bức ảnh, các token là những mảnh vuông nhỏ của ảnh, gọi là patch. Có thể cho một số cặp tọa độ xoay theo hàng của patch và các cặp còn lại xoay theo cột, nhờ đó attention thấy được cả hai khoảng cách. Nhiều mô hình ảnh mới làm như vậy ([[Vision Transformer]]), và một số mô hình thị giác–ngôn ngữ còn thêm chỉ số thứ ba cho thời gian ([[Vision-Language Models#Positions on a grid|Vị trí trên một lưới]]).

## Ngữ cảnh dài {#long-contexts}

Phần văn bản mà một mô hình ngôn ngữ có thể nhìn lại được gọi là **ngữ cảnh** (context). Một mô hình được huấn luyện trên ngữ cảnh ngắn có dùng được với ngữ cảnh dài hơn không? Điều đó phụ thuộc phần lớn vào cách mã hóa vị trí của nó.

Với RoPE, mô hình chỉ học được những góc mà nó đã thấy trong lúc huấn luyện. Các cặp nhanh đã quay nhiều vòng trong phạm vi độ dài huấn luyện, nên đã gặp mọi góc. Các cặp chậm nhất thì chưa quay hết một vòng. Khi vượt quá độ dài đã huấn luyện, chúng quay tới những góc mô hình chưa từng gặp, và chất lượng giảm. Có hai cách thay đổi các góc để tránh điều này:

- *Position interpolation* (nội suy vị trí) chia mọi vị trí cho một hệ số. Để dùng một mô hình huấn luyện với 4,096 token cho 8,192 token, ta chia cho 2, và token cuối cùng lại ở vị trí 4,096. Sau đó mô hình được huấn luyện thêm một chút để quen với các bước nhỏ hơn.
- Các phương pháp khác tăng cơ số 10000 trong $$\omega_i = 1/10000^{2i/d}$$. Làm vậy khiến các cặp chậm bị chậm lại nhiều nhất, còn cặp nhanh nhất không đổi, vì $$\omega_0 = 1$$ với mọi cơ số. Llama 3 dùng cơ số 500,000.

*ALiBi* (attention with linear biases) không dùng vector vị trí, cũng không xoay. Nó trừ vào mỗi điểm attention một khoản phạt tỉ lệ với khoảng cách $$\lvert i - j \rvert$$ giữa query ở vị trí $$i$$ và key ở vị trí $$j$$, nên các token ở xa có ít ảnh hưởng hơn. Mỗi head có hệ số riêng.

Trong bảng, "tuyệt đối" nghĩa là mã hóa cho biết token nằm ở đâu trong văn bản, còn "tương đối" nghĩa là điểm chỉ phụ thuộc vào khoảng cách giữa hai token.

| cách mã hóa | vị trí đi vào ở đâu | tuyệt đối hay tương đối | được dùng trong |
|---|---|---|---|
| hình sin | cộng vào đầu vào một lần | tuyệt đối (có thể tính ra khoảng cách từ nó) | Transformer gốc |
| bảng học được | cộng vào đầu vào một lần | tuyệt đối, độ dài tối đa cố định | GPT-2, BERT |
| RoPE | xoay q và k ở mọi lớp | tương đối | họ Llama, hầu hết LLM mở |
| ALiBi | khoản phạt trên mọi điểm attention | tương đối | BLOOM (một LLM mở đa ngôn ngữ) |

**Không mã hóa gì cả.** Một mô hình ngôn ngữ có thể không cần cách nào trong số này. Causal mask của nó chỉ cho mỗi token thấy chính nó và các token đứng trước, và điều này đã mang sẵn một phần thông tin thứ tự: token 1 thấy một token, token 2 thấy hai token, và cứ thế tiếp tục. Ở lớp đầu tiên, một token vẫn chưa phân biệt được các token *đứng trước* nó xuất hiện theo thứ tự nào, vì các value của chúng đi vào phép lấy trung bình như một tập hợp. Lớp tiếp theo thì được. Lúc đó mỗi token ấy đã lấy trung bình trên một số lượng token khác nhau, nên vector của chúng mang dấu vết của vị trí. Khi đủ lớn, các mô hình ngôn ngữ huấn luyện không có positional encoding (*NoPE*) đạt kết quả gần bằng các mô hình có dùng ([Haviv et al., 2022](https://arxiv.org/abs/2203.16634)). Một số mô hình gần đây chỉ làm vậy ở một phần: có mô hình bỏ RoPE ở vài lớp nhìn toàn bộ ngữ cảnh, nhờ đó ở các lớp ấy không còn góc nào vượt ra ngoài phạm vi đã huấn luyện; có mô hình chỉ xoay một phần số cặp tọa độ (*partial RoPE*).

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Với mã hóa hình sin và $$d = 8$$, bốn tần số $$\omega_i$$ là bao nhiêu, và bước sóng của tần số chậm nhất là bao nhiêu?</summary>

$$\omega_i = 10000^{-2i/8} = 10000^{-i/4}$$, nên $$\omega = 1,\ 0.1,\ 0.01,\ 0.001$$ ứng với $$i = 0, 1, 2, 3$$. Cặp chậm nhất quay 0.001 radian mỗi vị trí, nên một vòng mất $$2\pi / 0.001 \approx 6{,}283$$ vị trí.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với RoPE trên một cặp tọa độ, $$\omega = \pi/2$$ và $$q = k = (1, 0)$$, điểm $$\tilde q_m^\top \tilde k_n$$ bằng bao nhiêu với các độ lệch $$n - m = 0, 1, 2$$?</summary>

Điểm là $$q^\top R\big((n - m)\,\omega\big)\, k = \cos\big((n - m)\,\pi/2\big)$$, vì $$q$$ và $$k$$ có độ dài 1 và góc giữa chúng là $$(n - m)\,\omega$$. Với ba độ lệch, góc lần lượt là $$0$$, $$\pi/2$$ và $$\pi$$, nên điểm là $$1$$, $$0$$ và $$-1$$. Nó chỉ phụ thuộc độ lệch, không phụ thuộc $$m$$ và $$n$$ nằm ở đâu.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một bản cài đặt RoPE xoay cả query, key lẫn value. Sai ở đâu?</summary>

RoPE chỉ xoay query và key, vì chỉ tích vô hướng của chúng mới cần đến vị trí, và ở đó các phép xoay triệt tiêu nhau, chỉ còn lại độ lệch tương đối. Xoay cả value sẽ trộn vị trí tuyệt đối của mỗi token vào nội dung mà nó gửi đi, và không có phép triệt tiêu nào gỡ được phần đó.

</details>

## Tìm hiểu thêm {#learn-more}

- [Jay Alammar, The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/): phần "Representing the order of the sequence using positional encoding", có bản đồ nhiệt của toàn bộ mã hóa.
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/): module `PositionalEncoding` và đồ thị của nó.
- [Dive into Deep Learning](https://d2l.ai/): mục Positional Information trong chương Attention: hàm sin dưới dạng phép xoay, RoPE, ALiBi và không mã hóa, được so sánh trên ngữ cảnh dài hơn lúc huấn luyện, kèm code.
- [Sebastian Raschka, Understanding Positional Embeddings in Modern LLMs](https://magazine.sebastianraschka.com/p/understanding-positional-embeddings): đi từng bước từ bảng học được đến RoPE, kèm code PyTorch, rồi xem các mô hình gần đây dùng biến thể nào.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): bạn sẽ tự cài đặt RoPE trong Transformer của bài tập đầu tiên.

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Hình 1: toàn bộ số đo.** Bảng vị trí học được của GPT-2 small (1024 vị trí × 768 chiều), lấy từ bộ trọng số đã công bố, so với mã hóa hình sin cùng kích thước.

(a) Độ tương đồng cosine giữa mọi cặp vector vị trí học được. Các vị trí gần nhau gần như giống hệt nhau (độ tương đồng trung bình 0.997 ở khoảng cách 1), và độ tương đồng giảm dần đều theo khoảng cách, rồi chuyển sang âm (trung bình −0.48 ở khoảng cách 300) và lại dương: một làn sóng theo khoảng cách, giống hàm cos mà một cặp sin–cos tạo ra.

(b) Mã hóa hình sin: nhọn ở khoảng cách 1 (0.973), sau đó là một nền nhạt, luôn dương và phai dần chậm (giá trị thấp nhất là 0.16), vì một phần tư số cặp tọa độ, những cặp chậm nhất, quay chưa tới một radian trên 1024 vị trí.

(c) Dù mỗi vector có 768 tọa độ, chỉ ba hướng đã chiếm 90% sự biến thiên của bảng. Hai hướng đầu là các sóng trơn lệch nhau một phần tư chu kỳ, một cặp sin–cos giống loại mà công thức cài sẵn bằng tay, với tần số phù hợp cho ngữ cảnh 1024 token; hướng thứ ba thay đổi chậm trên toàn bộ phạm vi. Vậy quá trình huấn luyện đã đi đến một cách mã hóa tương tự dù không ai cài sẵn nó.

</div>
