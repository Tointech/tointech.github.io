---
title: Positional Encoding
subtitle: "Mã hóa vị trí"
updated: 2027-01-01
order: 5
tags: [deep-learning, nlp]
---

> **Vì sao quan trọng?** [[Attention]] coi đầu vào là một *tập hợp*: xáo trộn các token thì đầu ra cũng bị xáo trộn đúng theo cách đó, ngoài ra không có gì thay đổi. Vì vậy, nếu không có thêm trợ giúp, câu "dog bites man" (chó cắn người) và "man bites dog" (người cắn chó) trông y hệt nhau đối với nó. Positional encoding (mã hóa vị trí) giúp mô hình nhìn thấy thứ tự: cách gốc cộng vào embedding của mỗi token một vector phụ thuộc vào vị trí, còn phần lớn mô hình ngôn ngữ hiện nay thì xoay query và key.

**Cần biết trước:** [[Vectors]] · [[Dot Product]] · [[Embeddings]] · [[Attention]]<br>**Đọc tiếp:** [[Transformer]] · [[Language Models]] · [[Long Context]]
{: .nb-path}

## Một mã vạch cho mỗi vị trí {#a-barcode-for-every-position}

Ta muốn gắn cho mỗi vị trí một vector "mã vạch" riêng mà mạng đọc được. Nếu chỉ ghi số thứ tự (1, 2, 3, ..., 4000) vào một tọa độ thì không ổn: các con số tăng mãi không có giới hạn và lấn át cả embedding.

Thay vào đó, cách mã hóa hình sin dùng nhiều **kim đồng hồ quay với tốc độ khác nhau**. Kim nhanh nhất quay hết một vòng sau khoảng 6 vị trí, kim tiếp theo chậm hơn một chút, còn kim chậm nhất cần hàng chục nghìn vị trí mới quay hết một vòng. Đọc tất cả các kim cùng lúc sẽ xác định được vị trí một cách duy nhất, mọi số đọc đều nằm trong khoảng −1 đến 1, và các vị trí gần nhau có số đọc giống nhau. Đây là phiên bản trơn của bộ đếm nhị phân, trong đó bit thấp nhất đổi sau mỗi bước còn các bit cao hơn đổi ngày càng chậm.

## Mã hóa hình sin {#the-sinusoidal-encoding}

Với vị trí $$pos = 0, 1, 2, \dots$$ và độ rộng mô hình $$d$$ (chẵn), các tọa độ đi theo từng cặp sin–cos $$i = 0, 1, \dots, d/2 - 1$$:

$$
\begin{aligned}
PE(pos, 2i) &= \sin(\omega_i \, pos), \\
PE(pos, 2i+1) &= \cos(\omega_i \, pos),
\end{aligned}
\qquad \omega_i = \frac{1}{10000^{2i/d}} .
$$

- $$\omega_0 = 1$$ là tần số nhanh nhất (bước sóng $$2\pi \approx 6.3$$ vị trí); tần số chậm nhất có bước sóng $$2\pi \cdot 10000^{(d-2)/d}$$, gần bằng $$2\pi \cdot 10000 \approx 63{,}000$$ vị trí khi $$d$$ lớn. Các bước sóng ở giữa tạo thành một cấp số nhân.
- Mã hóa vị trí được **cộng** vào embedding của token: đầu vào của lớp đầu tiên tại vị trí $$pos$$ là $$x_{pos} = E[\text{token}] + PE(pos)$$. Trong không gian nhiều chiều, hai tín hiệu này có thể cùng nằm trong một vector mà không cản trở nhau nhiều.
- Cách sắp xếp: có code xen kẽ sin và cos (như ở đây), có code đặt tất cả sin trước rồi đến tất cả cos. Hai cách tương đương nhau nếu hoán vị các tọa độ, nhưng trọng số huấn luyện theo cách này sẽ không dùng được với cách kia.

<figure class="nb-fig">
<div class="nb-widget" data-widget="positional" data-config='{"d":32,"n":50}'></div>
<figcaption>Thử xem: mỗi hàng là vector mã hóa của một vị trí (d tọa độ, xanh là dương, cam là âm). Các chiều thấp ở bên trái dao động nhanh, các chiều cao ở bên phải gần như không đổi. Di chuột lên một hàng: đường cong bên phải là tích vô hướng của hàng đó với mọi vị trí khác, đạt đỉnh d/2 tại chính nó và giữ nguyên hình dạng dù bạn di chuột tới đâu, vì nó chỉ phụ thuộc vào khoảng cách.</figcaption>
</figure>

Công thức này cũng được dùng lại ngoài ngôn ngữ: [[Diffusion Models]] mã hóa *bước thời gian* (timestep) của nhiễu bằng chính các hàm sin này trước khi đưa vào mạng.

## Vị trí tương đối là phép xoay {#relative-positions-are-rotations}

Thứ tự thường quan trọng dưới dạng khoảng cách: "từ ngay trước từ này", "từ cách đây 3 token về trước". Sẽ có ích nếu cách mã hóa xử lý một khoảng cách như vậy giống nhau ở mọi chỗ trong văn bản.

Các kim đồng hồ làm được điều này. Một kim có tần số $$\omega = 0.5$$ quay 0.5 radian mỗi vị trí. Từ vị trí 2 đến vị trí 5, góc của nó đi từ 1 đến 2.5; từ vị trí 10 đến vị trí 13, góc đi từ 5 đến 6.5. Cả hai lần nó đều quay 1.5: ba bước luôn ứng với cùng một góc quay.

Tổng quát, tiến thêm $$k$$ bước làm kim quay một góc $$\omega k$$, dù xuất phát từ vị trí $$pos$$ nào. Viết cho một cặp tọa độ, đó là một ma trận xoay không chứa $$pos$$:

$$
\begin{pmatrix} \sin(\omega (pos+k)) \\ \cos(\omega (pos+k)) \end{pmatrix} = \begin{pmatrix} \cos \omega k & \sin \omega k \\ -\sin \omega k & \cos \omega k \end{pmatrix} \begin{pmatrix} \sin(\omega \, pos) \\ \cos(\omega \, pos) \end{pmatrix} .
$$

Từ đó có hai điều hữu ích:

- **Tích vô hướng giữa hai vector mã hóa chỉ phụ thuộc vào khoảng cách giữa chúng:** $$PE(p)^\top PE(p+k) = \sum_i \cos(\omega_i k)$$, và lớn nhất khi $$k = 0$$.
- **"Nhìn lùi lại 3 token" trở nên dễ biểu diễn.** Trong [[Attention]], ma trận query $$W_Q$$ chỉ cần chứa một phép xoay cố định, ứng với $$-3$$ bước. Phép xoay này biến $$PE(p)$$ thành $$PE(p-3)$$, nên điểm cao nhất rơi vào key ở vị trí $$p - 3$$, và cùng một ma trận đó dùng được ở mọi $$p$$.

## Tính tay các hàm sin với d = 4 {#the-sinusoids-for-d--4-by-hand}

Lấy $$d = 4$$, khi đó có hai tần số: $$\omega_0 = 1$$ và $$\omega_1 = 1/10000^{2/4} = 1/100$$. Mã hóa là $$PE(pos) = \big(\sin pos,\ \cos pos,\ \sin(pos/100),\ \cos(pos/100)\big)$$.

| vị trí | $$\sin pos$$ | $$\cos pos$$ | $$\sin(pos/100)$$ | $$\cos(pos/100)$$ |
|---|---|---|---|---|
| 0 | 0 | 1 | 0 | 1 |
| 1 | 0.8415 | 0.5403 | 0.0100 | 1.0000 |
| 2 | 0.9093 | −0.4161 | 0.0200 | 0.9998 |

**Duy nhất và bị chặn.** Mỗi hàng đều khác nhau, mọi phần tử đều nằm trong $$[-1, 1]$$, và mọi vector đều có chuẩn $$\sqrt{2}$$ (mỗi cặp đóng góp $$\sin^2 + \cos^2 = 1$$).

**Chỉ phụ thuộc khoảng cách.** Các vị trí liền kề có cùng tích vô hướng dù chúng nằm ở đâu:

- $$PE(0)^\top PE(1) = 0 + 0.5403 + 0 + 1.0000 = 1.5403$$.
- $$PE(1)^\top PE(2)$$ $$= 0.8415 \cdot 0.9093 + 0.5403 \cdot (-0.4161)$$ $$+\, 0.0100 \cdot 0.0200 + 1.0000 \cdot 0.9998$$ $$= 0.7652 - 0.2248 + 0.0002 + 0.9998$$ $$= 1.5403$$.

Cả hai đều bằng $$\cos(1) + \cos(0.01) = 0.5403 + 0.99995 = 1.5403$$, đúng như công thức ở trên dự đoán.

**Phép xoay.** Xoay cặp đầu tiên của vị trí 1 một góc $$\omega_0 \cdot 1 = 1$$ radian: $$\cos 1 \cdot 0.8415 + \sin 1 \cdot 0.5403 = 0.4546 + 0.4546 = 0.9093$$ và $$-\sin 1 \cdot 0.8415 + \cos 1 \cdot 0.5403 = -0.7081 + 0.2919 = -0.4161$$: đúng bằng cặp đầu tiên của vị trí 2.

## Vị trí tuyệt đối học được {#learned-absolute-positions}

GPT-2 và BERT thì *học* một vector cho mỗi vị trí: một bảng [[Embedding]] thứ hai với mỗi hàng ứng với một vị trí, được cộng vào embedding của token giống hệt như các hàm sin. Cách này chạy tốt trong phạm vi độ dài đã huấn luyện, nhưng một vị trí mà mô hình chưa từng thấy (chẳng hạn 1,025 khi huấn luyện với 1,024) đơn giản là không có vector nào, nên không thể chạy mô hình trên đầu vào dài hơn.

Một bảng như vậy học được gì? Hình 1 mở bảng vị trí của GPT-2 (bản small) gốc ra xem và so sánh nó với các hàm sin.

<figure class="nb-fig">
<img src="/assets/img/notebook/positional-encoding-gpt2.png" alt="Ba panel. a: bản đồ nhiệt 1024 x 1024 của độ tương đồng cosine giữa các vector vị trí học được của GPT-2, đỏ là dương và xanh là âm; một dải đỏ rộng chạy dọc đường chéo, hai bên là các dải xanh và đỏ xen kẽ uốn cong về phía các góc, với độ tương đồng xuống tới khoảng −0.9. b: cùng loại bản đồ nhiệt cho mã hóa hình sin với d = 768; một đường chéo đỏ đậm mảnh trên nền đỏ nhạt, càng xa đường chéo càng phai dần, mọi độ tương đồng đều nằm giữa 0.16 và 1. c: ba thành phần chính đầu tiên của bảng vị trí GPT-2 vẽ theo vị trí; hai thành phần đầu là các dao động trơn gần ba chu kỳ trên 1024 vị trí, lệch nhau một phần tư chu kỳ như một cặp sin và cos, còn thành phần thứ ba giảm chậm, gần như đơn điệu." loading="lazy">
<figcaption>Hình 1. Những gì GPT-2 small học được, so với công thức hình sin. (a) Độ tương đồng giữa mọi cặp vector vị trí học được: các vị trí sát nhau gần như giống hệt, rồi độ tương đồng giảm, chuyển sang âm và tăng trở lại, giống một làn sóng. (b) Cùng bản đồ đó cho mã hóa hình sin: đậm ở gần đường chéo, nhạt ở những chỗ khác. (c) Ba hướng chiếm 90% sự biến thiên của bảng học được, và hai hướng đầu là hai sóng lệch nhau một phần tư chu kỳ. Quá trình huấn luyện đã tự tìm ra một cách mã hóa giống đồng hồ. <a href="#figure-1-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: embedding vị trí của GPT-2 small (Radford et al. 2019; openai-community/gpt2, giấy phép MIT). Hình vẽ riêng cho notebook này (tính toán).</span></figcaption>
</figure>

**Phép cộng tác động thế nào lên điểm.** Phép cộng có một tác dụng phụ. Gọi $$x_m$$ là nội dung của token ở vị trí $$m$$ và $$p_m$$ là vector vị trí của nó, học được hay hình sin đều được. Attention chỉ thấy tổng $$x_m + p_m$$, nên điểm giữa vị trí $$m$$ và $$n$$ khai triển thành bốn số hạng:

$$
\begin{aligned}
(x_m + p_m)^\top M (x_n + p_n) &= x_m^\top M x_n + x_m^\top M p_n \\
&\quad + p_m^\top M x_n + p_m^\top M p_n , \\
M &= W_Q W_K^\top .
\end{aligned}
$$

Số hạng đầu so nội dung với nội dung, đúng thứ ta muốn. Hai số hạng tiếp theo so nội dung với một vị trí tuyệt đối, chẳng hạn "từ này" với "ô số 57". Số hạng cuối so hai vị trí với nhau, nhưng nó chỉ phụ thuộc riêng vào khoảng cách $$n - m$$ khi $$M$$ có dạng đặc biệt.

Vậy mạng có thể học cách rút ra thứ tự tương đối, nhưng không có gì buộc nó phải làm vậy. Tín hiệu vị trí cũng chỉ được cộng một lần, ở lớp dưới cùng, và phải được giữ lại qua mọi lớp phía trên. (Mỗi lớp cộng đầu ra của mình vào cùng một vector chạy dọc mạng, gọi là luồng residual, xem [[Residual Connections]].)

## Mã hóa vị trí bằng phép xoay (RoPE) {#rotary-position-embedding-rope}

Phần lớn các LLM hiện đại (họ Llama và hầu hết các mô hình mở về sau) dùng **RoPE** (rotary position embedding). Nó không cộng thêm gì vào đầu vào. Thay vào đó, bên trong *mỗi* lớp attention, nó xoay mỗi query và key một góc tỉ lệ với vị trí của chính nó, dùng đúng các tần số $$\omega_i$$ như các hàm sin.

**Vì sao phép xoay có tác dụng.** Ta muốn điểm của một query và một key phụ thuộc vào nội dung và khoảng cách giữa chúng, chứ không phụ thuộc vào chỗ của cặp này trong văn bản. Tích vô hướng của hai vector 2 chiều chỉ phụ thuộc vào độ dài của chúng và góc giữa chúng. Hãy xoay query một góc 3 (radian) vì nó ở vị trí 3, và xoay key một góc 1 vì nó ở vị trí 1. Góc giữa chúng đã thay đổi 2, đúng bằng khoảng cách giữa hai vị trí. Giờ chuyển chính cặp đó đến vị trí 7 và 5. Cả hai vector quay thêm 4, nên góc giữa chúng vẫn vậy, và điểm cũng vậy. Hình 2 bên dưới vẽ ví dụ này.

**Cùng lập luận đó dưới dạng công thức.** Chia $$q$$ và $$k$$ thành $$d/2$$ cặp tọa độ. Ở đây $$d$$ là kích thước query của một head, gọi là $$d_k$$ trong [[Attention]], không phải độ rộng mô hình, và các $$\omega_i$$ cũng được tính với $$d$$ này. Gọi $$R(\theta) = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}$$ là phép xoay một vector 2 chiều một góc $$\theta$$. Với cặp $$i$$, query ở vị trí $$m$$ và key ở vị trí $$n$$ trở thành

$$
\tilde q_m = R(m\,\omega_i)\, q, \qquad \tilde k_n = R(n\,\omega_i)\, k .
$$

Tích vô hướng của chúng, dùng $$R(a)^\top = R(-a)$$ và $$R(a) R(b) = R(a + b)$$:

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

**Kiểm tra bằng số** (Hình 2, $$\omega = 1$$). Với $$q = (1, 2)$$ ở vị trí 3 và $$k = (3, 1)$$ ở vị trí 1, các vector sau khi xoay là $$\tilde q = (-1.272, -1.839)$$ và $$\tilde k = (0.779, 3.065)$$, nên điểm là $$-0.991 - 5.636 = -6.627$$. Chuyển cả hai sang vị trí 7 và 5: $$\tilde q = (-0.560, 2.165)$$, $$\tilde k = (1.810, -2.593)$$, điểm lại là $$-1.014 - 5.613 = -6.627$$. Tính trực tiếp, $$R(-2)\,k = (-0.339, -3.144)$$ và $$q^\top R(-2)\,k = -0.339 - 6.288 = -6.627$$.

Vì sao thiết kế này hiệu quả:

- **Tương đối ngay từ thiết kế.** "Nhìn lùi lại 3 token" có cùng ý nghĩa ở vị trí 10 cũng như ở vị trí 10,000, trong mọi lớp.
- **Nội dung được giữ nguyên.** Phép xoay giữ nguyên độ dài, và các value $$v$$ không bị xoay, nên thông tin một token gửi đi không bị trộn lẫn với vị trí của nó.
- **Nhiều thang đo cùng lúc.** Các cặp nhanh ($$\omega_i$$ lớn) quay nhiều sau mỗi bước và phân biệt được thứ tự cục bộ; các cặp chậm hầu như không quay qua hàng nghìn token, cho phép query khớp với key theo nội dung ở khoảng cách xa.
- **Không có tham số**, và chỉ tốn hai phép nhân cho mỗi tọa độ của query và key.
- **Không chỉ dành cho chuỗi.** Với một bức ảnh, có thể cho một số cặp tọa độ xoay theo hàng của patch và các cặp còn lại xoay theo cột, nhờ đó attention thấy được cả hai độ lệch. Các vision encoder mới làm như vậy ([[Vision Transformer]]), và một số mô hình thị giác–ngôn ngữ còn thêm chỉ số thứ ba cho thời gian ([[Vision-Language Models#Positions on a grid|Vị trí trên một lưới]]).

## Ngữ cảnh dài {#long-contexts}

[[Language Models|Mô hình ngôn ngữ]] cần biết thứ tự để dự đoán token tiếp theo, và khả năng ngoại suy của cách mã hóa vị trí quyết định mô hình có chạy được trên ngữ cảnh dài hơn độ dài lúc huấn luyện hay không.

Mô hình chỉ học được những góc mà nó đã thấy trong lúc huấn luyện. Khi vượt quá độ dài đã huấn luyện, các cặp chậm nhất quay tới những góc chưa từng gặp, và chất lượng giảm. Các phương pháp mở rộng ngữ cảnh co giãn lại các góc này: *position interpolation* (nội suy vị trí) chia các vị trí cho một hệ số để ngữ cảnh dài hơn được ánh xạ trở lại vào phạm vi đã huấn luyện (sau đó fine-tune ngắn), còn các phương pháp khác tăng cơ số 10000: các cặp chậm bị làm chậm nhiều nhất, còn cặp nhanh nhất ($$\omega_0 = 1$$) giữ nguyên (Llama 3 dùng cơ số 500,000). *ALiBi* đi theo một hướng khác: không dùng vector vị trí nào cả, chỉ cộng vào mỗi điểm attention một khoản phạt tỉ lệ với khoảng cách $$\lvert i - j \rvert$$, với độ dốc khác nhau cho mỗi head.

| cách mã hóa | vị trí đi vào ở đâu | tuyệt đối hay tương đối | được dùng trong |
|---|---|---|---|
| hình sin | cộng vào đầu vào một lần | tuyệt đối (khôi phục được tương đối) | Transformer gốc |
| bảng học được | cộng vào đầu vào một lần | tuyệt đối, độ dài tối đa cố định | GPT-2, BERT |
| RoPE | xoay q và k ở mọi lớp | tương đối | họ Llama, hầu hết LLM mở |
| ALiBi | bias trên mọi điểm attention | tương đối | BLOOM |

**Không mã hóa gì cả.** Một decoder có thể không cần cách nào trong số này, vì causal mask đã mang sẵn một phần thông tin thứ tự: token 1 chỉ thấy chính nó, token 2 thấy hai token, và cứ thế tiếp tục. Một lớp có mask vẫn chưa phân biệt được thứ tự của các token *đứng trước* token hiện tại, vì chúng đi vào phép lấy trung bình như một tập hợp; nhưng lớp tiếp theo thì được, vì lúc đó các token ấy đã mang những trạng thái khác nhau. Khi đủ lớn, các mô hình ngôn ngữ huấn luyện không có positional encoding (*NoPE*) đạt kết quả gần bằng các mô hình có dùng ([Haviv et al., 2022](https://arxiv.org/abs/2203.16634)). Một số mô hình gần đây chỉ làm vậy ở một phần: có mô hình bỏ RoPE ở vài lớp nhìn toàn bộ ngữ cảnh, nhờ đó ở các lớp ấy không còn góc nào vượt ra ngoài phạm vi đã huấn luyện; có mô hình chỉ xoay một phần số cặp tọa độ (*partial RoPE*).

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Với mã hóa hình sin và $$d = 8$$, bốn tần số $$\omega_i$$ là bao nhiêu, và bước sóng của tần số chậm nhất là bao nhiêu?</summary>

$$\omega_i = 10000^{-2i/8} = 10000^{-i/4}$$, nên $$\omega = 1,\ 0.1,\ 0.01,\ 0.001$$ ứng với $$i = 0, 1, 2, 3$$. Cặp chậm nhất lặp lại sau mỗi $$2\pi / 0.001 \approx 6{,}283$$ vị trí.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với RoPE trên một cặp tọa độ, $$\omega = \pi/2$$ và $$q = k = (1, 0)$$, điểm $$\tilde q_m^\top \tilde k_n$$ bằng bao nhiêu với các độ lệch $$n - m = 0, 1, 2$$?</summary>

Điểm là $$q^\top R\big((n - m)\,\omega\big)\, k = \cos\big((n - m)\,\pi/2\big)$$, nên lần lượt bằng $$1$$, $$0$$ và $$-1$$. Nó chỉ phụ thuộc độ lệch, không phụ thuộc $$m$$ và $$n$$ nằm ở đâu.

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

(c) Dù mỗi vector có 768 tọa độ, chỉ ba hướng đã chiếm 90% sự biến thiên của bảng. Hai hướng đầu là các sóng trơn lệch nhau một phần tư chu kỳ, một cặp sin–cos giống loại mà công thức cài sẵn bằng tay, với tần số phù hợp cho ngữ cảnh 1024 token; hướng thứ ba thay đổi chậm trên toàn bộ phạm vi. Quá trình huấn luyện đã tự tìm lại một cách mã hóa ít chiều, giống như đồng hồ, mà không cần ai chỉ bảo.

</div>
