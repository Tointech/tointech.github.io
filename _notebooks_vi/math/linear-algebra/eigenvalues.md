---
title: Eigenvalues and Eigenvectors
subtitle: "Trị riêng và vector riêng"
updated: 2027-01-01
order: 6
tags: [linear-algebra]
aliases: [Eigenvalues, Eigenvectors]
---

> **Vì sao quan trọng?** Một ma trận có thể trông như một mớ lộn xộn các phép kéo giãn và xô lệch, nhưng nó thường có vài hướng đặc biệt, mà dọc theo đó nó chỉ làm đúng một việc: nhân với một con số. Tìm ra các hướng đó giúp giải thích [[PCA]] giữ lại những gì, vì sao một số bài toán tối ưu chạy chậm (trị riêng của [[Hessian]]), và vì sao phép nhân lặp đi lặp lại trong một mạng sâu hay một mạng hồi quy (RNN) sẽ bùng nổ hay tắt dần.

**Cần biết trước:** [[Matrices]] · [[Span, Basis and Rank]]<br>**Đọc tiếp:** [[Singular Value Decomposition]] · [[PCA]] · [[Jacobian, Hessian and Matrix Calculus]] · [[Convexity]]
{: .nb-path}

## Những hướng chỉ bị kéo giãn {#directions-that-only-get-stretched}

Hãy áp một ma trận lên mọi vector trong mặt phẳng. Phần lớn các vector bị đẩy lệch khỏi đường thẳng chứa chúng. Nhưng có vài vector đặc biệt vẫn nằm trên đường thẳng của mình. Ma trận chỉ kéo giãn, co lại hoặc lật ngược chúng. Đó là các **vector riêng** (eigenvector), và hệ số kéo giãn là **trị riêng** (eigenvalue).

Nếu bạn mô tả không gian bằng cách lấy các vector riêng làm trục, một ma trận phức tạp sẽ trở nên đơn giản: "kéo giãn 3 lần theo trục này, 1 lần theo trục kia".

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/eigenvalues.svg" alt="" width="120" height="84">
<div markdown="1">

**Đi tìm một mũi tên đặc biệt.** Hãy xoay chậm một mũi tên x qua mọi hướng và so nó với Ax, nơi ma trận đưa nó tới. Ma trận này có bao nhiêu hướng đặc biệt?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="eigen-spin" data-config='{"m":[[2,1],[1,2]]}'></div>
<figcaption>Bấm nút để chạy. Mũi tên xanh dương x xoay; mũi tên cam là Ax với A = [2 1; 1 2]. Trong nửa vòng xoay, có hai lần cả hai nằm trên cùng một đường thẳng (xanh lá).</figcaption>
</figure>

Bạn thấy gì?

- **Gần như mọi mũi tên đều bị đẩy khỏi đường thẳng của nó.** Mũi tên cam chỉ về một phía khác.
- **Có hai hướng đặc biệt.** Ở 45°, mũi tên chỉ dài ra gấp 3 lần. Ở 135°, nó không thay đổi gì cả.
- **Không phải ma trận nào cũng có những hướng như vậy.** Hãy thử phép xoay 90°: không bao giờ có lúc nào thẳng hàng.

<figure class="nb-fig">
<svg viewBox="0 0 520 330" width="520" role="img" aria-label="Ma trận biến đường tròn đơn vị thành một elip; các vector riêng giữ nguyên hướng">
<line class="ax" x1="23.8" y1="165" x2="326.2" y2="165"/>
<line class="ax" x1="175" y1="316.2" x2="175" y2="13.8"/>
<line class="cm dash" x1="32.2" y1="307.8" x2="317.8" y2="22.2"/>
<line class="cm dash" x1="82.6" y1="72.6" x2="267.4" y2="257.4"/>
<path class="cm" d="M217,165 L216.9,162.3 L216.6,159.5 L216.2,156.8 L215.6,154.1 L214.8,151.5 L213.8,148.9 L212.7,146.4 L211.4,144 L209.9,141.7 L208.3,139.4 L206.6,137.3 L204.7,135.3 L202.7,133.4 L200.6,131.7 L198.3,130.1 L196,128.6 L193.6,127.3 L191.1,126.2 L188.5,125.2 L185.9,124.4 L183.2,123.8 L180.5,123.4 L177.7,123.1 L175,123 L172.3,123.1 L169.5,123.4 L166.8,123.8 L164.1,124.4 L161.5,125.2 L158.9,126.2 L156.4,127.3 L154,128.6 L151.7,130.1 L149.4,131.7 L147.3,133.4 L145.3,135.3 L143.4,137.3 L141.7,139.4 L140.1,141.7 L138.6,144 L137.3,146.4 L136.2,148.9 L135.2,151.5 L134.4,154.1 L133.8,156.8 L133.4,159.5 L133.1,162.3 L133,165 L133.1,167.7 L133.4,170.5 L133.8,173.2 L134.4,175.9 L135.2,178.5 L136.2,181.1 L137.3,183.6 L138.6,186 L140.1,188.3 L141.7,190.6 L143.4,192.7 L145.3,194.7 L147.3,196.6 L149.4,198.3 L151.7,199.9 L154,201.4 L156.4,202.7 L158.9,203.8 L161.5,204.8 L164.1,205.6 L166.8,206.2 L169.5,206.6 L172.3,206.9 L175,207 L177.7,206.9 L180.5,206.6 L183.2,206.2 L185.9,205.6 L188.5,204.8 L191.1,203.8 L193.6,202.7 L196,201.4 L198.3,199.9 L200.6,198.3 L202.7,196.6 L204.7,194.7 L206.6,192.7 L208.3,190.6 L209.9,188.3 L211.4,186 L212.7,183.6 L213.8,181.1 L214.8,178.5 L215.6,175.9 L216.2,173.2 L216.6,170.5 L216.9,167.7 L217,165"/>
<path class="c1" d="M259,123 L261.6,117.6 L263.8,112.4 L265.6,107.4 L267,102.7 L268,98.2 L268.7,94.1 L268.9,90.2 L268.7,86.6 L268.2,83.4 L267.2,80.5 L265.8,78 L264.1,75.9 L262,74.2 L259.5,72.8 L256.6,71.8 L253.4,71.3 L249.8,71.1 L245.9,71.3 L241.8,72 L237.3,73 L232.6,74.4 L227.6,76.2 L222.4,78.4 L217,81 L211.4,83.9 L205.7,87.2 L199.8,90.8 L193.8,94.7 L187.8,99 L181.7,103.5 L175.5,108.2 L169.4,113.3 L163.3,118.5 L157.2,123.9 L151.2,129.5 L145.3,135.3 L139.5,141.2 L133.9,147.2 L128.5,153.3 L123.3,159.4 L118.2,165.5 L113.5,171.7 L109,177.8 L104.7,183.8 L100.8,189.8 L97.2,195.7 L93.9,201.4 L91,207 L88.4,212.4 L86.2,217.6 L84.4,222.6 L83,227.3 L82,231.8 L81.3,235.9 L81.1,239.8 L81.3,243.4 L81.8,246.6 L82.8,249.5 L84.2,252 L85.9,254.1 L88,255.8 L90.5,257.2 L93.4,258.2 L96.6,258.7 L100.2,258.9 L104.1,258.7 L108.2,258 L112.7,257 L117.4,255.6 L122.4,253.8 L127.6,251.6 L133,249 L138.6,246.1 L144.3,242.8 L150.2,239.2 L156.2,235.3 L162.2,231 L168.3,226.5 L174.5,221.8 L180.6,216.7 L186.7,211.5 L192.8,206.1 L198.8,200.5 L204.7,194.7 L210.5,188.8 L216.1,182.8 L221.5,176.7 L226.7,170.6 L231.8,164.5 L236.5,158.3 L241,152.2 L245.3,146.2 L249.2,140.2 L252.8,134.3 L256.1,128.6 L259,123"/>
<line class="c3 thick" x1="175" y1="165" x2="257.7" y2="82.3"/>
<polygon class="f3" points="264.1,75.9 260.6,85.1 254.9,79.4"/>
<line class="c1 thick" x1="175" y1="165" x2="199" y2="141"/>
<polygon class="f1" points="204.7,135.3 201.6,143.5 196.5,138.4"/>
<line class="c3 thick" x1="175" y1="165" x2="198.3" y2="188.3"/>
<polygon class="f3" points="204.7,194.7 195.5,191.2 201.2,185.5"/>
<line class="c2 thin" x1="175" y1="165" x2="251.8" y2="126.6"/>
<polygon class="f2" points="259,123 253.5,129.8 250.2,123.4"/>
<line class="c2 thick" x1="175" y1="165" x2="209" y2="165"/>
<polygon class="f2" points="217,165 209,168.6 209,161.4"/>
<text class="f3" x="270.1" y="77.9" font-size="12" text-anchor="start">Av₁ = 3v₁</text>
<text class="f3" x="216.7" y="200.7" font-size="12" text-anchor="start">Av₂ = 1·v₂</text>
<text class="f2" x="265" y="127" font-size="12" text-anchor="start">Ae₁ = (2, 1)</text>
<text class="f1" x="196.7" y="133.3" font-size="12" text-anchor="end">v₁</text>
<text class="t" x="350" y="50">A = [ 2  1 ]</text>
<text class="t" x="373" y="68">[ 1  2 ]</text>
<text class="ts" x="350" y="100">đường tròn đơn vị (xám) →</text>
<text class="ts" x="350" y="116">thành elip (xanh dương)</text>
<text class="ts" x="350" y="144">xanh lá: vector riêng nằm</text>
<text class="ts" x="350" y="160">yên trên đường nét đứt,</text>
<text class="ts" x="350" y="176">chỉ bị kéo giãn (×3, ×1)</text>
<text class="ts" x="350" y="204">cam: e₁ = (1, 0) bị đẩy</text>
<text class="ts" x="350" y="220">lệch khỏi đường của nó</text>
</svg>
<figcaption>Hình 1. Ma trận đối xứng A = [2 1; 1 2] biến đường tròn đơn vị thành một elip. Các vector riêng của nó (xanh lá) vẫn nằm trên đường nét đứt của mình: v₁ theo hướng (1, 1) bị kéo giãn ×3, v₂ theo hướng (1, −1) được giữ nguyên ×1. Các trục của elip chính là các hướng riêng. Một vector bình thường như e₁ (cam) thì bị đổi hướng.</figcaption>
</figure>

## Phương trình đặc trưng {#the-characteristic-equation}

Một vector khác không $$\mathbf{v}$$ là vector riêng của ma trận vuông $$A$$ ứng với trị riêng $$\lambda$$ nếu

$$
A\mathbf{v} = \lambda \mathbf{v}.
$$

Làm sao tìm được $$\lambda$$ như vậy mà không phải thử mọi hướng? Chuyển tất cả về một vế. Vì $$\lambda \mathbf{v}$$ cũng chính là $$\lambda I \mathbf{v}$$, phương trình trở thành

$$
(A - \lambda I)\mathbf{v} = \mathbf{0}.
$$

Vậy ma trận $$A - \lambda I$$ đưa vector khác không $$\mathbf{v}$$ về 0. Nó cũng đưa $$\mathbf{0}$$ về 0. Hai đầu vào khác nhau có chung một đầu ra, nên ma trận này không có nghịch đảo, mà một ma trận vuông không có nghịch đảo đúng khi định thức của nó bằng 0 ([[Matrices]]). Do đó

$$
\det(A - \lambda I) = 0 \quad (\text{the characteristic equation}).
$$

Đây là **phương trình đặc trưng** (characteristic equation). Nó chỉ chứa $$\lambda$$; ẩn $$\mathbf{v}$$ đã biến mất. Hãy giải ra $$\lambda$$ trước. Sau đó thay từng $$\lambda$$ vào $$(A - \lambda I)\mathbf{v} = \mathbf{0}$$ rồi giải ra $$\mathbf{v}$$.

Có hai cách kiểm tra hữu ích: tổng các trị riêng bằng **vết** (trace, tổng các phần tử trên đường chéo), và tích của chúng bằng **định thức**.

### Tính tay ma trận của Hình 1 {#the-matrix-of-figure-1-by-hand}

Cho $$A = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$$.

1. Phương trình đặc trưng: $$\det(A - \lambda I) = (2 - \lambda)^2 - 1 = \lambda^2 - 4\lambda + 3 = (\lambda - 1)(\lambda - 3) = 0$$, nên $$\lambda_1 = 3$$, $$\lambda_2 = 1$$.
2. Kiểm tra: vết $$= 2 + 2 = 4 = 3 + 1$$ và $$\det A = 4 - 1 = 3 = 3 \cdot 1$$. ✓
3. Vector riêng ứng với $$\lambda = 3$$: $$(A - 3I)\mathbf{v} = \mathbf{0}$$ cho $$-v_1 + v_2 = 0$$, nên $$\mathbf{v}_1 = (1, 1)$$. Kiểm tra: $$A(1, 1) = (3, 3) = 3\,(1, 1)$$. ✓
4. Vector riêng ứng với $$\lambda = 1$$: $$v_1 + v_2 = 0$$, nên $$\mathbf{v}_2 = (1, -1)$$. Kiểm tra: $$A(1, -1) = (1, -1)$$. ✓
5. Không phải vector riêng: $$A(1, 0) = (2, 1)$$, không phải là bội của $$(1, 0)$$.

<figure class="nb-fig">
<div class="nb-widget" data-widget="matrix-transform" data-config='{"m":[[2,1],[1,2]],"show_eigen":true}'></div>
<figcaption>Thử xem: với A = [2 1; 1 2], các đường nét đứt xanh lá là các hướng riêng (1, 1) và (1, −1); dọc theo chúng A chỉ kéo giãn, với λ = 3 và λ = 1. Thay đổi một phần tử và xem các đường đó xoay theo; tổng các trị riêng luôn bằng vết, còn tích của chúng luôn bằng det A. Ma trận quay có sẵn không có vector riêng thực nào, còn phép trượt (shear) chỉ giữ lại một hướng.</figcaption>
</figure>

### Vector riêng bị thiếu và không duy nhất {#missing-and-ambiguous-eigenvectors}

- **Không phải ma trận nào cũng có vector riêng thực.** Một phép quay 90° làm đổi mọi hướng, nên trị riêng của nó là số phức ($$\pm i$$); một phép trượt $$\begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}$$ có trị riêng 1 lặp lại nhưng chỉ có một hướng riêng (hãy thử cả hai trong widget).
- **Vector riêng chỉ được xác định sai khác một hệ số.** $$(1, 1)$$, $$(2, 2)$$ và $$(-1, -1)$$ là cùng một hướng riêng; các thư viện trả về vector có độ dài đơn vị với dấu tùy ý.

## Lũy thừa của ma trận {#powers-of-a-matrix}

Điều gì xảy ra nếu bạn áp cùng một ma trận nhiều lần? Lấy ma trận ví dụ $$A = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$$ và vector $$(1, 0)$$, rồi tính $$A^{10}(1, 0)$$. Làm mười phép nhân thì lâu. Các vector riêng cho ta một cách nhanh hơn.

1. Tách vector theo các vector riêng: $$(1, 0) = \tfrac12 (1, 1) + \tfrac12 (1, -1)$$.
2. Áp $$A$$ một lần. Mỗi phần chỉ bị nhân với trị riêng của nó, 3 hoặc 1: $$A(1, 0) = \tfrac12 \cdot 3\,(1, 1) + \tfrac12 \cdot 1\,(1, -1) = (2, 1)$$.
3. Áp mười lần. Mỗi phần bị nhân với trị riêng của nó mười lần: $$A^{10}(1, 0) = \tfrac12 \cdot 3^{10} (1, 1) + \tfrac12 (1, -1) = (29525, 29524)$$.

Kết quả gần như nằm đúng theo hướng $$(1, 1)$$: phần có trị riêng lớn nhất đã áp đảo. Cách nhân lặp đi lặp lại để tìm ra hướng đó gọi là **power iteration** (phương pháp lũy thừa).

Cách này đúng với mọi ma trận $$n \times n$$ $$A$$ có $$n$$ vector riêng độc lập tuyến tính $$\mathbf{v}_1, \dots, \mathbf{v}_n$$. Chúng tạo thành một cơ sở, nên mọi vector đều tách được thành $$\mathbf{x} = c_1 \mathbf{v}_1 + \dots + c_n \mathbf{v}_n$$, và

$$
A\mathbf{x} = c_1 \lambda_1 \mathbf{v}_1 + \dots + c_n \lambda_n \mathbf{v}_n ,
\qquad
A^t\mathbf{x} = c_1 \lambda_1^t \mathbf{v}_1 + \dots + c_n \lambda_n^t \mathbf{v}_n .
$$

Điều này cũng viết được bằng ma trận. Đặt các vector riêng vào các cột của $$V$$ và các trị riêng lên đường chéo của $$\Lambda$$. Cột $$i$$ của $$AV$$ là $$A\mathbf{v}_i$$, còn cột $$i$$ của $$V\Lambda$$ là $$\lambda_i \mathbf{v}_i$$. Hai cột này bằng nhau, nên $$AV = V\Lambda$$, và nhân $$V^{-1}$$ vào bên phải ta được

$$
A = V \Lambda V^{-1}, \qquad A^t = V \Lambda^t V^{-1}
$$

(trong $$A^t = V\Lambda V^{-1} V\Lambda V^{-1} \cdots$$, mọi cặp $$V^{-1}V$$ ở giữa đều triệt tiêu). Đọc từ phải sang trái: $$V^{-1}$$ tìm các tọa độ $$c_i$$, $$\Lambda^t$$ co giãn từng tọa độ, $$V$$ ghép kết quả lại.

Đây là lý do trị riêng quan trọng với [[Recurrent Neural Networks]], vốn nhân với cùng một ma trận trọng số ở mọi bước, và với các mạng rất sâu. Sau $$t$$ bước, mỗi phần đã bị nhân với $$\lambda_i^t$$:

- Nếu $$\lvert \lambda_i \rvert > 1$$, phần đó bùng nổ: $$1.1^{50} \approx 117$$.
- Nếu $$\lvert \lambda_i \rvert < 1$$, nó tắt dần: $$0.9^{50} \approx 0.005$$.

Gradient truyền ngược qua các bước cũng co giãn theo cách đó. Đây chính là hiện tượng gradient bùng nổ và gradient biến mất của mạng hồi quy.

## Ma trận đối xứng {#symmetric-matrices}

Với một ma trận **đối xứng** ($$A = A^\top$$, ví dụ ma trận hiệp phương sai hay ma trận Hessian), mọi thứ đơn giản hơn: các trị riêng là số thực và có thể chọn các vector riêng trực chuẩn. Khi đó $$V$$ là một ma trận trực giao $$Q$$, nghịch đảo của nó chỉ đơn giản là $$Q^\top$$, và

$$
A = Q \Lambda Q^\top ,
$$

với các vector riêng là các cột của $$Q$$ và các trị riêng nằm trên đường chéo của $$\Lambda$$. Đọc từ phải sang trái: xoay về hệ trục vector riêng, kéo giãn mỗi trục theo $$\lambda$$ của nó, rồi xoay trở lại. Về mặt hình học, một ma trận đối xứng là một phép kéo giãn thuần túy dọc theo các trục vuông góc nhau, không lẫn chút quay hay trượt nào. Đó là lý do nó biến đường tròn đơn vị thành một elip có các trục chính là các vector riêng của nó (Hình 1).

<details class="nb-more" markdown="1">
<summary markdown="span">Chứng minh: vì sao các vector riêng vuông góc và các trị riêng là số thực</summary>

**Vì sao các vector riêng trực giao.** Lấy hai vector riêng ứng với hai trị riêng khác nhau, $$A\mathbf{v}_1 = \lambda_1 \mathbf{v}_1$$ và $$A\mathbf{v}_2 = \lambda_2 \mathbf{v}_2$$. Tính con số $$\mathbf{v}_1^\top A \mathbf{v}_2$$ theo hai cách. Cho $$A$$ tác động sang phải:

$$
\mathbf{v}_1^\top (A \mathbf{v}_2) = \lambda_2\, \mathbf{v}_1^\top \mathbf{v}_2 .
$$

Cho nó tác động sang trái, dùng $$A^\top = A$$:

$$
\mathbf{v}_1^\top A \mathbf{v}_2 = (A^\top \mathbf{v}_1)^\top \mathbf{v}_2 = (A \mathbf{v}_1)^\top \mathbf{v}_2 = \lambda_1\, \mathbf{v}_1^\top \mathbf{v}_2 .
$$

Trừ hai vế: $$(\lambda_1 - \lambda_2)\, \mathbf{v}_1^\top \mathbf{v}_2 = 0$$. Vì $$\lambda_1 \ne \lambda_2$$, tích vô hướng $$\mathbf{v}_1^\top \mathbf{v}_2$$ phải bằng 0. Ta chỉ dùng mỗi tính đối xứng: nó cho phép $$A$$ "chuyển qua" bên kia tích vô hướng. (Khi một trị riêng lặp lại, các vector riêng của nó lấp đầy cả một mặt phẳng hay một không gian con nhiều chiều hơn, và bạn có thể chọn một cơ sở trực chuẩn bên trong đó, nên kết luận vẫn đúng. Đây là **định lý phổ** (spectral theorem).)

**Vì sao các trị riêng là số thực.** Tạm thời cho phép vector riêng là số phức: $$A\mathbf{v} = \lambda\mathbf{v}$$. Nhân bên trái với chuyển vị liên hợp $$\bar{\mathbf{v}}^\top$$:

$$
\bar{\mathbf{v}}^\top A \mathbf{v} = \lambda\, \bar{\mathbf{v}}^\top \mathbf{v} = \lambda \lVert \mathbf{v} \rVert^2 .
$$

Với $$A$$ thực và đối xứng, vế trái bằng chính liên hợp phức của nó (lấy liên hợp ta được $$\mathbf{v}^\top A \bar{\mathbf{v}}$$, một con số, và nó bằng chuyển vị của chính nó $$\bar{\mathbf{v}}^\top A^\top \mathbf{v} = \bar{\mathbf{v}}^\top A \mathbf{v}$$), nên nó là số thực. Và $$\lVert \mathbf{v} \rVert^2 > 0$$ cũng là số thực. Do đó $$\lambda$$ là số thực. Phép quay, vốn không đối xứng, là ví dụ kinh điển không thỏa mãn điều này (xem [phần tìm trị riêng](#the-characteristic-equation) ở trên).

</details>

Với ma trận không đối xứng, các vector riêng không nhất thiết trực giao (và có thể không tồn tại, như ở trên). [[Singular Value Decomposition]] mở rộng ý tưởng này cho mọi ma trận chữ nhật và luôn cho ra các hướng trực giao.

## Dạng toàn phương và trị riêng lớn nhất {#quadratic-forms-and-the-largest-eigenvalue}

Hai ý tưởng ở các bài sau cùng đặt một câu hỏi về một ma trận đối xứng: với một hướng đơn vị $$\mathbf{u}$$, con số $$\mathbf{u}^\top A \mathbf{u}$$ lớn cỡ nào? Trong [[PCA]], $$A$$ là ma trận hiệp phương sai và $$\mathbf{u}^\top A \mathbf{u}$$ là phương sai của dữ liệu theo hướng $$\mathbf{u}$$. Với một hàm mất mát (loss), $$A$$ là [[Hessian]] và $$\mathbf{u}^\top A \mathbf{u}$$ là độ cong theo hướng $$\mathbf{u}$$.

Bắt đầu bằng một ví dụ. Lấy $$A = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$$, có trị riêng 3 theo hướng $$(1, 1)$$ và 1 theo hướng $$(1, -1)$$.

- Theo vector riêng thứ nhất, $$\mathbf{u} = (1, 1)/\sqrt2$$, con số này là 3, đúng bằng trị riêng thứ nhất.
- Theo vector riêng thứ hai, $$\mathbf{u} = (1, -1)/\sqrt2$$, nó là 1, đúng bằng trị riêng thứ hai.
- Theo $$\mathbf{u} = (1, 0)$$, nằm chính giữa hai hướng đó, nó là 2, tức trung bình $$3 \cdot \tfrac12 + 1 \cdot \tfrac12$$.

Điều này đúng trong trường hợp tổng quát. Mỗi hướng $$\mathbf{u}$$ nằm một phần dọc theo từng vector riêng, và $$\mathbf{u}^\top A \mathbf{u}$$ lấy trung bình các trị riêng với trọng số là các phần đó.

Để thấy vì sao, hãy đặt $$\mathbf{y} = Q^\top \mathbf{u}$$ (tọa độ của $$\mathbf{u}$$ theo các vector riêng trực chuẩn; vẫn có $$\lVert \mathbf{y} \rVert = 1$$, vì phép quay giữ nguyên độ dài). Khi đó

$$
\mathbf{u}^\top A \mathbf{u} = \mathbf{u}^\top Q \Lambda Q^\top \mathbf{u} = \mathbf{y}^\top \Lambda \mathbf{y} = \lambda_1 y_1^2 + \dots + \lambda_n y_n^2 .
$$

Các trọng số $$y_i^2$$ không âm và có tổng bằng 1, nên $$\mathbf{u}^\top A \mathbf{u}$$ là một **trung bình có trọng số của các trị riêng**.

Từ việc $$\mathbf{u}^\top A \mathbf{u}$$ là một giá trị trung bình, ta suy ra:

- Nó luôn nằm giữa $$\lambda_{\min}$$ và $$\lambda_{\max}$$, và đạt $$\lambda_{\max}$$ đúng khi $$\mathbf{u}$$ là vector riêng ứng với trị riêng lớn nhất. Vậy "hướng có phương sai lớn nhất" trong PCA chính là vector riêng hàng đầu của ma trận hiệp phương sai, và phương sai mà nó nắm bắt được là $$\lambda_{\max}$$.
- Nếu mọi $$\lambda_i > 0$$ thì $$\mathbf{u}^\top A \mathbf{u} > 0$$ theo mọi hướng: $$A$$ là **xác định dương** (positive definite), và hàm $$\mathbf{x}^\top A \mathbf{x}$$ có dạng một cái bát. Nếu các trị riêng có cả dương lẫn âm, ta được một điểm yên ngựa: đi lên theo hướng này, đi xuống theo hướng kia. Đây chính là phép thử đạo hàm bậc hai trong [[Jacobian, Hessian and Matrix Calculus]].
- Nếu $$\lambda_{\max}$$ lớn hơn nhiều so với $$\lambda_{\min} > 0$$, cái bát trở thành một thung lũng hẹp, dốc theo chiều ngang và gần như phẳng theo chiều dọc. Điều này khiến [[Gradient Descent]] đi zig-zag. Tỉ số $$\lambda_{\max} / \lambda_{\min}$$ gọi là số điều kiện (condition number).
- Một hàm khả vi hai lần là [[Convexity|lồi]] đúng khi Hessian của nó không có trị riêng âm ở bất kỳ đâu, tức là nó không bao giờ cong xuống.

Hình 2 cho thấy trên các ma trận hiệp phương sai thật rằng các vector riêng là các trục của dữ liệu và phương sai luôn nằm giữa hai trị riêng. Ô cuối cùng minh họa power iteration ở mục [Lũy thừa của ma trận](#powers-of-a-matrix).

<figure class="nb-fig">
<img src="/assets/img/notebook/eigenvalues-covariance.png" alt="Ba ô hình. a: biểu đồ điểm chiều dài vây đã chuẩn hóa theo khối lượng cơ thể của 342 con chim cánh cụt, một đám mây kéo dài dọc đường chéo, với một elip xám, một mũi tên cam dài v₁ dọc theo đường chéo (λ₁ = 1.88) và một mũi tên xanh lá ngắn v₂ vuông góc với nó (λ₂ = 0.13). b: phương sai của dữ liệu theo một hướng đơn vị u, vẽ theo góc của hướng đó từ −90 đến 90 độ; một đường cong đen và các chấm xanh dương đo được lên xuống giữa một đường nét đứt xanh lá ở mức 0.13 (đạt tại −45 độ) và một đường nét đứt cam ở mức 1.88 (đạt tại 45 độ). c: trên thang log, góc giữa vector của power iteration và vector riêng hàng đầu của ma trận tương quan dữ liệu rượu vang giảm từ khoảng 65 độ xuống 0.00001 độ trong 25 bước, dọc theo một đường thẳng nét đứt với hệ số 0.53 mỗi bước." loading="lazy">
<figcaption>Hình 2. Vector riêng của dữ liệu thật. (a) Các vector riêng của ma trận hiệp phương sai là các trục của đám mây chim cánh cụt. (b) Phương sai theo từng hướng (các chấm) luôn nằm giữa hai trị riêng và chạm vào chúng tại các vector riêng. (c) Nhân đi nhân lại với cùng một ma trận sẽ xoay mọi điểm xuất phát về vector riêng lớn nhất. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: (a, b) Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0; (c) Wine recognition data, Forina et al., UCI Machine Learning Repository, CC BY 4.0 (bản đi kèm scikit-learn). Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Tìm trị riêng và vector riêng của $$A = \begin{bmatrix} 4 & 1 \\ 2 & 3 \end{bmatrix}$$, rồi kiểm tra bằng vết và định thức.</summary>

$$\det(A - \lambda I) = (4 - \lambda)(3 - \lambda) - 2 = \lambda^2 - 7\lambda + 10 = (\lambda - 5)(\lambda - 2)$$, nên $$\lambda = 5$$ và $$\lambda = 2$$. Với 5: $$-v_1 + v_2 = 0$$ cho $$(1, 1)$$; với 2: $$2v_1 + v_2 = 0$$ cho $$(1, -2)$$, và đúng là $$A(1, -2) = (2, -4)$$. Vết $$7 = 5 + 2$$ và định thức $$12 - 2 = 10 = 5 \cdot 2$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mạng hồi quy nhân với cùng một ma trận ở mỗi bước, và ma trận đó có trị riêng 1.1 và 0.9. Sau 50 bước, hai thành phần theo các vector riêng đại khái ra sao?</summary>

Chúng bị nhân với $$1.1^{50} \approx 117$$ và $$0.9^{50} \approx 0.005$$. Thành phần thứ nhất bùng nổ, thành phần thứ hai biến mất, và hướng của trị riêng lớn nhất chiếm ưu thế: trị riêng chỉ lệch khỏi 1 một chút cũng đủ gây ra gradient bùng nổ và biến mất (xem [Lũy thừa của ma trận](#powers-of-a-matrix)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Sách cho vector riêng $$(1, 1)/\sqrt2$$, nhưng thư viện của bạn trả về $$(-0.707, -0.707)$$. Có gì sai không?</summary>

Không. Vector riêng chỉ xác định sai khác một hệ số, và hễ $$A\mathbf{v} = \lambda\mathbf{v}$$ thì cũng có $$A(-\mathbf{v}) = \lambda(-\mathbf{v})$$. Thư viện trả về vector đơn vị với dấu tùy ý, nên code không bao giờ được phụ thuộc vào dấu đó.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao phép quay 90° trong mặt phẳng không có vector riêng thực nào, trong khi mọi ma trận đối xứng đều có đủ vector riêng?</summary>

Vector riêng phải nằm yên trên đường thẳng của nó, mà phép quay 90° đẩy mọi hướng ra khỏi đường thẳng của mình; trị riêng của nó là các số phức $$\pm i$$. Chính tính đối xứng mới bảo đảm trị riêng thực và vector riêng trực giao, mà phép quay thì không đối xứng.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một ma trận hiệp phương sai có trị riêng 5, 2 và 0.5. Phương sai của dữ liệu theo một hướng đơn vị có thể nằm trong khoảng nào, và bằng bao nhiêu với hướng nằm chính giữa hai vector riêng đầu tiên?</summary>

Phương sai $$\mathbf{u}^\top \Sigma \mathbf{u}$$ là trung bình có trọng số của các trị riêng, nên nằm giữa 0.5 và 5. Ở chính giữa hai vector riêng đầu tiên, các trọng số là $$y^2 = (\tfrac12, \tfrac12, 0)$$, nên phương sai bằng $$\tfrac12 \cdot 5 + \tfrac12 \cdot 2 = 3.5$$.

</details>

## Tìm hiểu thêm {#learn-more}

- [3Blue1Brown, Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra): chương 14, "Eigenvectors and eigenvalues" (và chương 13, "Change of basis", ngay trước đó).
- [Mathematics for Machine Learning](https://mml-book.github.io/): chương 4 (Matrix Decompositions), các mục về trị riêng/vector riêng và phân rã riêng (eigendecomposition).
- [Deep Learning book](https://www.deeplearningbook.org/): chương 2, mục 2.7 (Eigendecomposition).
- [Introduction to Linear Algebra (Strang)](https://math.mit.edu/~gs/linearalgebra/): chương 6, "Eigenvalues and Eigenvectors".

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Vector riêng của các ma trận hiệp phương sai thật. (a) Chiều dài vây và khối lượng cơ thể của 342 con chim cánh cụt Palmer, đã chuẩn hóa, có ma trận hiệp phương sai Σ ≈ \[1 0.87; 0.87 1\]. Giống A = \[2 1; 1 2\] trong Hình 1, nó có các vector riêng (1, 1)/√2 và (1, −1)/√2, ở đây với trị riêng λ₁ = 1.88 và λ₂ = 0.13, tức 1 ± 0.87 nếu bỏ qua sai số làm tròn. (Tổng của chúng bằng vết, 2.01. Nó không đúng bằng 2 vì khi chuẩn hóa, độ lệch chuẩn được tính bằng cách chia cho n, còn hiệp phương sai thì chia cho n − 1.) Các vector riêng chính là các trục của đám mây.

(b) Phương sai của dữ liệu khi chiếu lên một vector đơn vị u, đo theo 19 hướng (các chấm), bằng đúng dạng toàn phương uᵀΣu (đường cong). Vì là trung bình có trọng số của các trị riêng, nó không bao giờ ra khỏi dải \[λ₂, λ₁\], và chạm hai mép đúng tại các vector riêng, ±45°. Đó là lý do thành phần chính thứ nhất là vector riêng hàng đầu.

(c) Power iteration trên ma trận tương quan 13 × 13 của dữ liệu rượu vang, bắt đầu từ vector toàn số 1. Sau mỗi phép nhân, so với thành phần theo vector riêng hàng đầu, các thành phần khác chỉ còn nhiều nhất λ₂/λ₁ = 2.50/4.71 = 0.53 lần độ lớn trước đó, nên góc so với vector riêng hàng đầu giảm từ 65° xuống 10⁻⁵° trong 25 bước.

</div>
