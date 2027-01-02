---
title: Eigenvalues and Eigenvectors
subtitle: "Trị riêng và vector riêng"
updated: 2027-01-02
order: 6
tags: [linear-algebra]
aliases: [Eigenvalues, Eigenvectors]
---

> **Vì sao quan trọng?** Một ma trận thường xoay và kéo giãn các vector khác nhau theo những cách khác nhau. Nhưng nhiều ma trận có vài hướng đặc biệt, mà dọc theo đó chúng chỉ nhân với một con số. Các hướng này cho ta biết nhiều điều. [[PCA]] dùng chúng để tìm những hướng mà dữ liệu biến thiên nhiều nhất. Chúng cho thấy vì sao huấn luyện có thể chậm khi loss dốc theo một hướng và gần như phẳng theo hướng khác. Và chúng dự đoán điều gì xảy ra khi một mạng nhân lặp đi lặp lại với cùng một ma trận: các con số sẽ tăng không giới hạn hay co về 0.

**Cần biết trước:** [[Matrices]] · [[Span, Basis and Rank]]<br>**Đọc tiếp:** [[Singular Value Decomposition]] · [[PCA]] · [[Jacobian, Hessian and Matrix Calculus]] · [[Convexity]]
{: .nb-path}

## Những hướng chỉ bị kéo giãn {#directions-that-only-get-stretched}

Hãy áp một ma trận lên mọi vector trong mặt phẳng. Phần lớn các vector bị xoay: chúng không còn nằm dọc theo đường thẳng cũ. Vài vector đặc biệt vẫn nằm trên đường thẳng của mình, và ma trận chỉ làm chúng dài ra, ngắn lại hoặc lật sang hướng ngược lại. Chẳng hạn, $$\begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$$ đưa $$(1, 0)$$ đến $$(2, 1)$$, một hướng mới. Nhưng nó đưa $$(1, 1)$$ đến $$(3, 3)$$, tức 3 lần chính vector đó. Một vector như vậy gọi là **vector riêng** (eigenvector), và hệ số, ở đây là 3, là **trị riêng** (eigenvalue) của nó.

Nếu bạn lấy các vector riêng làm trục, ma trận trở nên dễ mô tả. Ma trận ở trên kéo giãn 3 lần theo một trục và 1 lần theo trục kia, nghĩa là ở trục kia nó không làm thay đổi gì.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/eigenvalues.svg" alt="" width="120" height="84">
<div markdown="1">

**Đi tìm một mũi tên đặc biệt.** Hãy xoay chậm một mũi tên x qua mọi hướng và so nó với Ax, nơi ma trận đưa nó tới. Ma trận này có bao nhiêu hướng đặc biệt?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="eigen-spin" data-config='{"m":[[2,1],[1,2]]}'></div>
<figcaption>Bấm nút để chạy. Mũi tên xanh dương x xoay; mũi tên cam là Ax với ma trận ở trên, A = [2 1; 1 2], có các hàng (2, 1) và (1, 2). Trong nửa vòng xoay, có hai lần cả hai mũi tên nằm trên cùng một đường thẳng (xanh lá).</figcaption>
</figure>

Bạn thấy gì?

- **Gần như mọi mũi tên đều bị xoay khỏi đường thẳng của nó.** Mũi tên cam chỉ về một phía khác.
- **Có hai hướng đặc biệt.** Ở 45°, dọc theo (1, 1), mũi tên chỉ dài ra gấp 3 lần. Ở 135°, dọc theo (−1, 1), nó không thay đổi gì cả.
- **Không phải ma trận nào cũng có những hướng như vậy.** Hãy chọn phép xoay 90°: mọi mũi tên đều bị xoay 90°, nên không mũi tên nào ở lại trên đường thẳng của nó.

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
<figcaption>Hình 1. Ma trận A = [2 1; 1 2] biến đường tròn gồm mọi vector dài 1 (xám) thành một elip (xanh dương). Các vector riêng của nó (xanh lá) vẫn nằm trên đường nét đứt của mình: v₁ dọc theo (1, 1) dài ra gấp 3 lần, v₂ dọc theo (1, −1) giữ nguyên độ dài. Với ma trận này, hai đường thẳng đó cũng là các trục của elip; mục về ma trận đối xứng giải thích vì sao. Các vector khác, như e₁ = (1, 0) màu cam, thì bị đổi hướng.</figcaption>
</figure>

## Phương trình đặc trưng {#the-characteristic-equation}

Viết bằng ký hiệu, một vector $$\mathbf{v}$$ là vector riêng của ma trận vuông $$A$$ với trị riêng $$\lambda$$ (lambda, một con số) nếu

$$
A\mathbf{v} = \lambda \mathbf{v}.
$$

Vector 0 không được tính là vector riêng, vì nó thỏa phương trình này với mọi $$\lambda$$ nên không cho ta biết gì.

Làm sao tìm được $$\lambda$$ mà không phải thử mọi hướng? Chuyển tất cả về một vế. Ma trận đơn vị $$I$$ không làm thay đổi gì, nên $$\lambda \mathbf{v}$$ cũng chính là $$\lambda I \mathbf{v}$$, và phương trình trở thành

$$
(A - \lambda I)\mathbf{v} = \mathbf{0}.
$$

Vậy ma trận $$A - \lambda I$$, tức $$A$$ với mỗi số trên đường chéo trừ đi $$\lambda$$, đưa vector khác không $$\mathbf{v}$$ về 0. Nó cũng đưa $$\mathbf{0}$$ về 0. Hai đầu vào khác nhau cho cùng một đầu ra, nên ma trận này không có nghịch đảo. Một ma trận vuông không có nghịch đảo đúng khi định thức của nó bằng 0 ([[Matrices]]). Do đó

$$
\det(A - \lambda I) = 0 \quad (\text{the characteristic equation}).
$$

Đây là **phương trình đặc trưng** (characteristic equation). Nó chỉ chứa $$\lambda$$; ẩn $$\mathbf{v}$$ đã biến mất. Vì vậy hãy giải ra $$\lambda$$ trước. Sau đó thay từng $$\lambda$$ vào $$(A - \lambda I)\mathbf{v} = \mathbf{0}$$ rồi giải ra $$\mathbf{v}$$.

Có hai cách kiểm tra giúp phát hiện sai sót. Tổng các trị riêng bằng tổng các số trên đường chéo của $$A$$, gọi là **vết** (trace). Và tích của chúng bằng **định thức** của $$A$$.

### Tính tay ma trận của Hình 1 {#the-matrix-of-figure-1-by-hand}

Cho $$A = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$$.

1. Phương trình đặc trưng. Trừ $$\lambda$$ trên đường chéo, ta được $$\begin{bmatrix} 2 - \lambda & 1 \\ 1 & 2 - \lambda \end{bmatrix}$$, và định thức của nó là $$(2 - \lambda)(2 - \lambda) - 1 \cdot 1 = \lambda^2 - 4\lambda + 3 = (\lambda - 1)(\lambda - 3)$$. Biểu thức này bằng 0 khi $$\lambda_1 = 3$$ và $$\lambda_2 = 1$$.
2. Kiểm tra: vết $$= 2 + 2 = 4 = 3 + 1$$ và $$\det A = 4 - 1 = 3 = 3 \cdot 1$$. ✓
3. Vector riêng ứng với $$\lambda = 3$$: ma trận $$A - 3I = \begin{bmatrix} -1 & 1 \\ 1 & -1 \end{bmatrix}$$ phải đưa $$\mathbf{v} = (v_1, v_2)$$ về 0. Cả hai hàng đều nói $$v_1 = v_2$$, nên ta có thể lấy $$\mathbf{v}_1 = (1, 1)$$. Kiểm tra: $$A(1, 1) = (3, 3) = 3\,(1, 1)$$. ✓
4. Vector riêng ứng với $$\lambda = 1$$: lúc này $$A - I = \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}$$, và cả hai hàng đều nói $$v_1 + v_2 = 0$$, nên ta có thể lấy $$\mathbf{v}_2 = (1, -1)$$. Kiểm tra: $$A(1, -1) = (1, -1)$$. ✓
5. Không phải vector riêng: $$A(1, 0) = (2, 1)$$, không phải là bội của $$(1, 0)$$.

<figure class="nb-fig">
<div class="nb-widget" data-widget="matrix-transform" data-config='{"m":[[2,1],[1,2]],"show_eigen":true}'></div>
<figcaption>Bấm nút Phát. Với A = [2 1; 1 2], các đường nét đứt xanh lá là hướng của các vector riêng, (1, 1) và (1, −1). Dọc theo chúng A chỉ kéo giãn, với λ = 3 và λ = 1. Thay đổi một phần tử và xem các đường đó xoay theo. Tổng hai trị riêng luôn bằng vết, còn tích của chúng luôn bằng det A. Với phép quay thì không có đường xanh lá nào, còn với phép trượt (shear) chỉ có một đường.</figcaption>
</figure>

### Vector riêng bị thiếu và không duy nhất {#missing-and-ambiguous-eigenvectors}

- **Có ma trận không có vector riêng thực nào.** Phép quay 90° xoay mọi vector ra khỏi đường thẳng của nó. Phương trình đặc trưng của nó là $$\lambda^2 + 1 = 0$$, không có số thực nào thỏa mãn. Nghiệm của nó là các số phức $$\pm i$$, trong đó $$i$$ được định nghĩa bởi $$i^2 = -1$$.
- **Có ma trận có ít hướng riêng hơn ta tưởng.** Phép trượt $$\begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}$$ có phương trình đặc trưng $$(1 - \lambda)^2 = 0$$, nên 1 là trị riêng duy nhất. Nó được tính hai lần trong hai phép kiểm tra ở trên: vết là $$1 + 1 = 2$$ và định thức là $$1 \cdot 1 = 1$$. Nhưng chỉ những vector dọc theo $$(1, 0)$$ ở lại trên đường thẳng của mình. Bạn có thể chọn cả hai ma trận này trong hình ở trên.
- **Độ dài và dấu của vector riêng không cố định.** $$(1, 1)$$, $$(2, 2)$$ và $$(-1, -1)$$ nằm trên cùng một đường thẳng, và $$A$$ nhân mỗi vector đó với 3. Phần mềm thường trả về vector dài 1, còn dấu của nó có thể là dấu nào cũng được.

## Lũy thừa của ma trận {#powers-of-a-matrix}

Điều gì xảy ra nếu bạn áp cùng một ma trận nhiều lần? Lấy $$A = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$$ và vector $$(1, 0)$$, rồi áp $$A$$ mười lần. Việc này viết là $$A^{10}(1, 0)$$. Thay vì làm mười phép nhân, hãy dùng các vector riêng $$(1, 1)$$ và $$(1, -1)$$.

1. Viết vector thành tổ hợp của các vector riêng: $$(1, 0) = \tfrac12 (1, 1) + \tfrac12 (1, -1)$$. Ở thành phần thứ hai, $$\tfrac12 - \tfrac12 = 0$$.
2. Áp $$A$$ một lần. Mỗi phần chỉ bị nhân với trị riêng của nó, 3 hoặc 1: $$A(1, 0) = \tfrac12 \cdot 3\,(1, 1) + \tfrac12 \cdot 1\,(1, -1) = (2, 1)$$.
3. Áp mười lần. Phần thứ nhất bị nhân với 3 mười lần, tức $$3^{10} = 59049$$, còn phần thứ hai bị nhân với 1 mười lần: $$A^{10}(1, 0) = \tfrac12 \cdot 3^{10} (1, 1) + \tfrac12 (1, -1) = (29525, 29524)$$.

Hai thành phần gần như bằng nhau, nên kết quả gần như nằm đúng theo hướng $$(1, 1)$$. Phần có trị riêng lớn hơn đã tăng 59049 lần, còn phần kia vẫn như cũ. Vậy nhân đi nhân lại sẽ xoay hầu như mọi vector xuất phát về phía vector riêng có trị riêng với giá trị tuyệt đối lớn nhất. Máy tính dùng điều này để tìm vector riêng đó; phương pháp này gọi là **power iteration** (phương pháp lũy thừa).

Cách này đúng với mọi ma trận $$n \times n$$ $$A$$ có $$n$$ vector riêng độc lập tuyến tính $$\mathbf{v}_1, \dots, \mathbf{v}_n$$, với các trị riêng $$\lambda_1, \dots, \lambda_n$$. Chúng tạo thành một cơ sở ([[Span, Basis and Rank]]), nên mọi vector đều viết được thành $$\mathbf{x} = c_1 \mathbf{v}_1 + \dots + c_n \mathbf{v}_n$$. Áp $$A$$ một lần, rồi $$t$$ lần, ta được

$$
A\mathbf{x} = c_1 \lambda_1 \mathbf{v}_1 + \dots + c_n \lambda_n \mathbf{v}_n ,
\qquad
A^t\mathbf{x} = c_1 \lambda_1^t \mathbf{v}_1 + \dots + c_n \lambda_n^t \mathbf{v}_n .
$$

Điều này cũng viết được bằng ma trận. Đặt các vector riêng vào các cột của một ma trận $$V$$. Đặt các trị riêng lên đường chéo của một ma trận $$\Lambda$$ (chữ lambda hoa), các ô còn lại bằng 0. Cột $$i$$ của $$AV$$ là $$A\mathbf{v}_i$$, còn cột $$i$$ của $$V\Lambda$$ là $$\lambda_i \mathbf{v}_i$$. Hai cột này bằng nhau, nên $$AV = V\Lambda$$. Nhân $$V^{-1}$$ vào bên phải, ta được công thức thứ nhất:

$$
A = V \Lambda V^{-1}, \qquad A^t = V \Lambda^t V^{-1}
$$

Công thức thứ hai đúng vì trong $$A^t = V\Lambda V^{-1} V\Lambda V^{-1} \cdots$$, mọi cặp $$V^{-1}V$$ ở giữa đều là ma trận đơn vị nên biến mất. Khi áp lên một vector, ma trận bên phải tác dụng trước. Vậy $$V^{-1}$$ tìm các tọa độ $$c_i$$ của vector, $$\Lambda^t$$ nhân mỗi tọa độ với $$\lambda_i^t$$, và $$V$$ ghép vector lại. Đây chính là phép tính trong ví dụ.

Điều này quan trọng với [[Recurrent Neural Networks]]. Chúng đọc một văn bản hoặc một chuỗi khác theo từng bước, và nhân với cùng một ma trận trọng số ở mọi bước. Sau $$t$$ bước, mỗi phần đã bị nhân với $$\lambda_i^t$$:

- Nếu $$\lvert \lambda_i \rvert > 1$$, phần đó tăng rất nhanh. Với $$\lambda_i = 1.1$$ và 50 bước, hệ số là $$1.1^{50} \approx 117$$.
- Nếu $$\lvert \lambda_i \rvert < 1$$, nó co dần về 0. Với $$\lambda_i = 0.9$$, hệ số là $$0.9^{50} \approx 0.005$$.

Việc huấn luyện một mạng như vậy dùng **gradient**, những con số cho biết mỗi trọng số nên thay đổi thế nào. Chúng được tính bằng cách đi ngược lại qua các bước, và mỗi lần bị nhân với ma trận đó (đã chuyển vị), nên chúng cũng tăng lên hoặc co lại theo cách ấy. Vấn đề này gọi là gradient bùng nổ và gradient biến mất (exploding and vanishing gradients).

## Ma trận đối xứng {#symmetric-matrices}

Một ma trận là **đối xứng** nếu nó bằng chuyển vị của chính nó, $$A = A^\top$$, tức là số ở hàng $$i$$, cột $$j$$ bằng số ở hàng $$j$$, cột $$i$$. Ví dụ của ta, $$\begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$$, là ma trận đối xứng. Những ma trận như vậy không gặp hai vấn đề đã nêu ở mục [Vector riêng bị thiếu và không duy nhất](#missing-and-ambiguous-eigenvectors), tức không có vector riêng thực hoặc có quá ít: mọi trị riêng đều là số thực, và luôn chọn được các vector riêng dài 1, đôi một vuông góc và tạo thành một cơ sở, tức một cơ sở trực chuẩn ([[Span, Basis and Rank]]). Ma trận có các cột là những vector như vậy gọi là ma trận **trực giao** (orthogonal) và thường được viết là $$Q$$. Nghịch đảo của nó chính là chuyển vị của nó, $$Q^{-1} = Q^\top$$. Vì vậy công thức $$A = V \Lambda V^{-1}$$ trở thành

$$
A = Q \Lambda Q^\top ,
$$

với các vector riêng là các cột của $$Q$$ và các trị riêng nằm trên đường chéo của $$\Lambda$$. Ma trận bên phải tác dụng trước. $$Q^\top$$ xoay các vector riêng về các trục tọa độ, $$\Lambda$$ kéo giãn mỗi trục theo trị riêng của nó, và $$Q$$ xoay mọi thứ trở lại. (Các phép xoay này cũng có thể kèm một phép đối xứng.) Vậy một ma trận đối xứng chỉ kéo giãn, dọc theo các trục vuông góc nhau, và một trị riêng âm còn lật ngược trục của nó. Đó là lý do đường tròn trong Hình 1 trở thành một elip có các trục là các vector riêng.

<details class="nb-more" markdown="1">
<summary markdown="span">Chứng minh: vì sao các vector riêng vuông góc và các trị riêng là số thực</summary>

**Vì sao các vector riêng trực giao.** Lấy hai vector riêng ứng với hai trị riêng khác nhau, $$A\mathbf{v}_1 = \lambda_1 \mathbf{v}_1$$ và $$A\mathbf{v}_2 = \lambda_2 \mathbf{v}_2$$. Tính con số $$\mathbf{v}_1^\top A \mathbf{v}_2$$ theo hai cách. Trước hết nhân $$A$$ với vector ở bên phải nó:

$$
\mathbf{v}_1^\top (A \mathbf{v}_2) = \lambda_2\, \mathbf{v}_1^\top \mathbf{v}_2 .
$$

Bây giờ nhân nó với vector ở bên trái. Ở đây ta dùng $$\mathbf{v}_1^\top A = (A^\top \mathbf{v}_1)^\top$$, quy tắc chuyển vị một tích ([[Matrices]]), rồi dùng $$A^\top = A$$:

$$
\mathbf{v}_1^\top A \mathbf{v}_2 = (A^\top \mathbf{v}_1)^\top \mathbf{v}_2 = (A \mathbf{v}_1)^\top \mathbf{v}_2 = \lambda_1\, \mathbf{v}_1^\top \mathbf{v}_2 .
$$

Hai kết quả là cùng một con số. Trừ chúng cho nhau: $$(\lambda_1 - \lambda_2)\, \mathbf{v}_1^\top \mathbf{v}_2 = 0$$. Vì $$\lambda_1 \ne \lambda_2$$, tích vô hướng $$\mathbf{v}_1^\top \mathbf{v}_2$$ phải bằng 0, nên hai vector vuông góc. Nếu vài vector riêng độc lập có chung một trị riêng, mọi tổ hợp của chúng cũng là vector riêng, và ta chọn được những vector vuông góc trong số đó. Việc luôn có đủ vector riêng để tạo thành một cơ sở cần một chứng minh dài hơn. Phát biểu đầy đủ gọi là **định lý phổ** (spectral theorem).

**Vì sao các trị riêng là số thực.** Giả sử $$\lambda$$ và các thành phần của $$\mathbf{v}$$ có thể là số phức, $$a + bi$$. **Liên hợp** (conjugate) của một số như vậy, viết với dấu gạch ngang phía trên, là $$a - bi$$. Một số bằng liên hợp của chính nó có $$b = 0$$, nên là số thực. Nhân $$A\mathbf{v} = \lambda\mathbf{v}$$ ở bên trái với $$\bar{\mathbf{v}}^\top$$, tức liên hợp của các thành phần của $$\mathbf{v}$$ viết thành hàng:

$$
\bar{\mathbf{v}}^\top A \mathbf{v} = \lambda\, \bar{\mathbf{v}}^\top \mathbf{v} = \lambda \lVert \mathbf{v} \rVert^2 .
$$

Ở đây $$\lVert \mathbf{v} \rVert^2$$ là tổng của các số $$(a + bi)(a - bi) = a^2 + b^2$$, nên nó là số thực và lớn hơn 0. Vế trái cũng là số thực. Liên hợp của nó là $$\mathbf{v}^\top A \bar{\mathbf{v}}$$, vì $$A$$ là ma trận thực. Đây là một con số, nên nó bằng chuyển vị của chính nó, $$\bar{\mathbf{v}}^\top A^\top \mathbf{v}$$. Và vì $$A^\top = A$$, số đó là $$\bar{\mathbf{v}}^\top A \mathbf{v}$$, đúng con số ban đầu. Vậy $$\lambda$$ là một số thực chia cho một số thực khác, nên là số thực. Với phép quay, $$A^\top$$ khác $$A$$, và lập luận này không dùng được (xem [Phương trình đặc trưng](#the-characteristic-equation)).

</details>

Nếu một ma trận không đối xứng, các vector riêng của nó không nhất thiết vuông góc, và có thể có quá ít vector riêng, như với phép trượt ở trên. Nếu nó không vuông, nó không có vector riêng nào, vì đầu ra có số thành phần khác với đầu vào. [[Singular Value Decomposition]] tìm được các hướng vuông góc cho mọi ma trận.

## Dạng toàn phương và trị riêng lớn nhất {#quadratic-forms-and-the-largest-eigenvalue}

Hai bài ở phần sau cùng đặt một câu hỏi về một ma trận đối xứng $$A$$: với một vector $$\mathbf{u}$$ dài 1, con số $$\mathbf{u}^\top A \mathbf{u}$$ lớn cỡ nào? Để tính nó, áp $$A$$ lên $$\mathbf{u}$$ rồi lấy tích vô hướng của kết quả với $$\mathbf{u}$$.

- Trong [[PCA]], $$A$$ là **ma trận hiệp phương sai** (covariance matrix) của dữ liệu, một bảng ghi mỗi đặc trưng biến thiên bao nhiêu và mỗi cặp đặc trưng cùng biến thiên bao nhiêu. Khi đó $$\mathbf{u}^\top A \mathbf{u}$$ là phương sai của dữ liệu theo hướng $$\mathbf{u}$$, cho biết dữ liệu trải rộng đến đâu theo hướng đó.
- Trong huấn luyện, $$A$$ là [[Hessian]], bảng các đạo hàm bậc hai của loss. Khi đó $$\mathbf{u}^\top A \mathbf{u}$$ là độ cong của loss theo hướng $$\mathbf{u}$$, cho biết độ dốc của nó thay đổi nhanh đến đâu.

Bắt đầu bằng một ví dụ. Lấy $$A = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$$, có trị riêng 3 theo hướng $$(1, 1)$$ và 1 theo hướng $$(1, -1)$$.

- Theo vector riêng thứ nhất, $$\mathbf{u} = (1, 1)/\sqrt2$$, ta có $$A\mathbf{u} = 3\mathbf{u}$$. Con số cần tính là $$3\,\mathbf{u}^\top\mathbf{u} = 3$$, đúng bằng trị riêng thứ nhất.
- Theo vector riêng thứ hai, $$\mathbf{u} = (1, -1)/\sqrt2$$, ta có $$A\mathbf{u} = \mathbf{u}$$, và con số này là 1, đúng bằng trị riêng thứ hai.
- Theo $$\mathbf{u} = (1, 0)$$, nằm chính giữa hai hướng đó, $$A\mathbf{u} = (2, 1)$$ và con số này là $$1 \cdot 2 + 0 \cdot 1 = 2$$. Đây là trung bình của hai trị riêng, $$3 \cdot \tfrac12 + 1 \cdot \tfrac12$$.

Nói chung, $$\mathbf{u}^\top A \mathbf{u}$$ luôn là một trung bình của các trị riêng. $$\mathbf{u}$$ nằm càng gần một vector riêng thì trị riêng tương ứng càng được tính nhiều.

Để thấy vì sao, hãy đặt $$\mathbf{y} = Q^\top \mathbf{u}$$. Các thành phần $$y_1, \dots, y_n$$ của nó là tọa độ của $$\mathbf{u}$$ theo các vector riêng trực chuẩn. Xoay một vector không làm thay đổi độ dài của nó, nên $$\mathbf{y}$$ cũng dài 1. Khi đó

$$
\mathbf{u}^\top A \mathbf{u} = \mathbf{u}^\top Q \Lambda Q^\top \mathbf{u} = \mathbf{y}^\top \Lambda \mathbf{y} = \lambda_1 y_1^2 + \dots + \lambda_n y_n^2 .
$$

Bình phương không bao giờ âm, và $$y_1^2 + \dots + y_n^2 = \lVert \mathbf{y} \rVert^2 = 1$$. Vậy các số $$y_i^2$$ là trọng số của một phép lấy trung bình, và $$\mathbf{u}^\top A \mathbf{u}$$ là một **trung bình có trọng số của các trị riêng**. Trong trường hợp thứ ba ở trên, $$\mathbf{u} = (1, 0)$$ có tọa độ $$y_1 = y_2 = 1/\sqrt2$$, nên cả hai trọng số đều là $$\tfrac12$$.

Một trung bình luôn nằm giữa số nhỏ nhất và số lớn nhất trong các số của nó. Từ đó suy ra bốn điều. Ở đây $$\lambda_{\min}$$ và $$\lambda_{\max}$$ là trị riêng nhỏ nhất và lớn nhất.

- **Giá trị lớn nhất.** $$\mathbf{u}^\top A \mathbf{u}$$ luôn nằm giữa $$\lambda_{\min}$$ và $$\lambda_{\max}$$, và đạt $$\lambda_{\max}$$ khi $$\mathbf{u}$$ là một vector riêng ứng với $$\lambda_{\max}$$, gọi là **vector riêng hàng đầu** (top eigenvector). Vậy hướng mà dữ liệu biến thiên nhiều nhất, thứ mà PCA tìm, là vector riêng hàng đầu của ma trận hiệp phương sai, và phương sai theo hướng đó là $$\lambda_{\max}$$.
- **Dấu.** Nếu mọi trị riêng đều dương thì $$\mathbf{u}^\top A \mathbf{u} > 0$$ theo mọi hướng. Ma trận như vậy gọi là **xác định dương** (positive definite), và đồ thị của hàm $$\mathbf{x}^\top A \mathbf{x}$$ là một cái bát có điểm thấp nhất tại $$\mathbf{0}$$. Nếu có trị riêng dương và có trị riêng âm, đồ thị đi lên từ $$\mathbf{0}$$ theo một số hướng và đi xuống theo những hướng khác, như một cái yên ngựa. [[Jacobian, Hessian and Matrix Calculus]] dùng điều này để phân biệt điểm cực tiểu với các điểm phẳng khác.
- **Hình dạng cái bát.** Nếu $$\lambda_{\max}$$ lớn hơn nhiều so với $$\lambda_{\min} > 0$$, cái bát là một thung lũng hẹp: dốc theo chiều ngang và gần như phẳng theo chiều dọc. [[Gradient Descent]], vốn luôn bước xuống dốc, khi đó nhảy từ sườn dốc này sang sườn dốc kia và chỉ tiến chậm dọc theo thung lũng. Tỉ số $$\lambda_{\max} / \lambda_{\min}$$ gọi là **số điều kiện** (condition number).
- **Tính lồi.** Một hàm có đạo hàm bậc hai là [[Convexity|lồi]], nghĩa là không bao giờ cong xuống, đúng khi Hessian của nó không có trị riêng âm tại bất kỳ điểm nào.

Hình 2 cho thấy điều này trên dữ liệu thật. Ở ô a và b, dữ liệu là chiều dài vây và khối lượng cơ thể của chim cánh cụt. Ô c minh họa power iteration ở mục [Lũy thừa của ma trận](#powers-of-a-matrix).

<figure class="nb-fig">
<img src="/assets/img/notebook/eigenvalues-covariance.png" alt="Ba ô hình. a: biểu đồ điểm chiều dài vây đã chuẩn hóa theo khối lượng cơ thể của 342 con chim cánh cụt, một đám mây kéo dài dọc đường chéo, với một elip xám, một mũi tên cam dài v₁ dọc theo đường chéo (λ₁ = 1.88) và một mũi tên xanh lá ngắn v₂ vuông góc với nó (λ₂ = 0.13). b: phương sai của dữ liệu theo một hướng đơn vị u, vẽ theo góc của hướng đó từ −90 đến 90 độ; một đường cong đen và các chấm xanh dương đo được lên xuống giữa một đường nét đứt xanh lá ở mức 0.13 (đạt tại −45 độ) và một đường nét đứt cam ở mức 1.88 (đạt tại 45 độ). c: trên thang log, góc giữa vector của power iteration và vector riêng hàng đầu của ma trận tương quan dữ liệu rượu vang giảm từ khoảng 65 độ xuống 0.00001 độ trong 25 bước, dọc theo một đường thẳng nét đứt với hệ số 0.53 mỗi bước." loading="lazy">
<figcaption>Hình 2. Vector riêng của dữ liệu thật. (a) Mỗi chấm là một con chim cánh cụt. Các vector riêng của ma trận hiệp phương sai (mũi tên) chỉ dọc theo trục dài và trục ngắn của đám mây. (b) Phương sai của dữ liệu theo từng hướng (các chấm) luôn nằm giữa hai trị riêng (các đường nét đứt) và đạt tới chúng tại các vector riêng. (c) Power iteration với một ma trận 13 × 13 từ dữ liệu rượu vang: sau mỗi phép nhân, góc giữa vector và vector riêng hàng đầu lại nhỏ hơn. <a href="#figure-2-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: (a, b) Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0; (c) Wine recognition data, Forina et al., UCI Machine Learning Repository, CC BY 4.0 (bản đi kèm scikit-learn). Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Tìm trị riêng và vector riêng của $$A = \begin{bmatrix} 4 & 1 \\ 2 & 3 \end{bmatrix}$$, rồi kiểm tra bằng vết và định thức.</summary>

Trừ $$\lambda$$ trên đường chéo rồi lấy định thức, ta được $$(4 - \lambda)(3 - \lambda) - 1 \cdot 2 = \lambda^2 - 7\lambda + 10 = (\lambda - 5)(\lambda - 2)$$, nên $$\lambda = 5$$ và $$\lambda = 2$$.

Với $$\lambda = 5$$, hàng thứ nhất của $$A - 5I$$ nói $$-v_1 + v_2 = 0$$, cho ta $$(1, 1)$$. Kiểm tra: $$A(1, 1) = (5, 5)$$. Với $$\lambda = 2$$, hàng thứ nhất của $$A - 2I$$ nói $$2v_1 + v_2 = 0$$, cho ta $$(1, -2)$$. Kiểm tra: $$A(1, -2) = (2, -4)$$.

Vết là $$4 + 3 = 7 = 5 + 2$$, và định thức là $$12 - 2 = 10 = 5 \cdot 2$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mạng hồi quy nhân với cùng một ma trận ở mỗi bước, và ma trận đó có trị riêng 1.1 và 0.9. Hãy viết vector xuất phát thành hai phần, mỗi phần dọc theo một vector riêng. Sau 50 bước, hai phần này đại khái ra sao?</summary>

Chúng bị nhân với $$1.1^{50} \approx 117$$ và $$0.9^{50} \approx 0.005$$. Phần thứ nhất lớn lên hơn 100 lần còn phần thứ hai gần như biến mất, nên vector xoay về phía vector riêng thứ nhất. Trị riêng chỉ lệch khỏi 1 có 0.1 cũng đã đủ gây ra điều này (xem [Lũy thừa của ma trận](#powers-of-a-matrix)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Sách cho vector riêng $$(1, 1)/\sqrt2$$, nhưng thư viện của bạn trả về $$(-0.707, -0.707)$$. Có gì sai không?</summary>

Không. $$1/\sqrt2 \approx 0.707$$, nên thư viện đã trả về cùng vector đó với dấu ngược lại. Nếu $$A\mathbf{v} = \lambda\mathbf{v}$$ thì cũng có $$A(-\mathbf{v}) = \lambda(-\mathbf{v})$$, nên cả hai đều là vector riêng. Code không bao giờ được phụ thuộc vào dấu mà thư viện tình cờ trả về.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao phép quay 90° trong mặt phẳng không có vector riêng thực nào, trong khi mọi ma trận đối xứng đều có đủ vector riêng để tạo thành một cơ sở?</summary>

Vector riêng phải nằm yên trên đường thẳng của nó, mà phép quay 90° xoay mọi vector ra khỏi đường thẳng của mình. Trị riêng của nó là các số phức $$\pm i$$. Chỉ ma trận đối xứng mới được bảo đảm có trị riêng thực và vector riêng vuông góc, mà phép quay $$\begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix}$$ thì không đối xứng: một góc là −1 còn góc đối diện là 1.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một ma trận hiệp phương sai có trị riêng 5, 2 và 0.5. Phương sai của dữ liệu theo một hướng đơn vị có thể nằm trong khoảng nào, và bằng bao nhiêu với hướng nằm chính giữa hai vector riêng đầu tiên?</summary>

Phương sai $$\mathbf{u}^\top \Sigma \mathbf{u}$$, với $$\Sigma$$ là ma trận hiệp phương sai, là trung bình có trọng số của các trị riêng, nên nằm giữa 0.5 và 5. Ở chính giữa hai vector riêng đầu tiên, $$\mathbf{u}$$ có tọa độ bằng nhau theo hai vector đó và bằng 0 theo vector thứ ba. Bình phương các tọa độ có tổng bằng 1, nên chúng là $$\tfrac12, \tfrac12, 0$$, và phương sai bằng $$\tfrac12 \cdot 5 + \tfrac12 \cdot 2 = 3.5$$.

</details>

## Tìm hiểu thêm {#learn-more}

- [3Blue1Brown, Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra): chương 14, "Eigenvectors and eigenvalues" (và chương 13, "Change of basis", ngay trước đó).
- [Mathematics for Machine Learning](https://mml-book.github.io/): chương 4 (Matrix Decompositions), các mục về trị riêng/vector riêng và phân rã riêng (eigendecomposition).
- [Deep Learning book](https://www.deeplearningbook.org/): chương 2, mục 2.7 (Eigendecomposition).
- [Introduction to Linear Algebra (Strang)](https://math.mit.edu/~gs/linearalgebra/): chương 6, "Eigenvalues and Eigenvectors".

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Hình 2: toàn bộ số đo.** Vector riêng của các ma trận hiệp phương sai thật. (a) Chiều dài vây và khối lượng cơ thể của 342 con chim cánh cụt Palmer được chuẩn hóa, để cả hai có trung bình 0 và độ phân tán như nhau. Ma trận hiệp phương sai của chúng là Σ ≈ \[1 0.87; 0.87 1\]. Giống A = \[2 1; 1 2\] trong Hình 1, nó có các vector riêng (1, 1)/√2 và (1, −1)/√2, ở đây với trị riêng λ₁ = 1.88 và λ₂ = 0.13, tức 1 ± 0.87 nếu bỏ qua sai số làm tròn. (Tổng của chúng bằng vết, 2.01. Nó không đúng bằng 2 vì khi chuẩn hóa, độ lệch chuẩn được tính bằng cách chia cho n, còn hiệp phương sai thì chia cho n − 1.) Các vector riêng chỉ dọc theo các trục của đám mây.

(b) Với 19 hướng u, mỗi con chim được chiếu lên u (tích vô hướng của nó với u), và phương sai của các con số này được vẽ ra (các chấm). Nó bằng uᵀΣu (đường cong). Vì là trung bình có trọng số của các trị riêng, nó không bao giờ ra khỏi dải từ λ₂ đến λ₁, và chạm hai mép đúng tại các vector riêng, ở ±45°. PCA gọi vector riêng hàng đầu là thành phần chính thứ nhất.

(c) Power iteration với ma trận tương quan 13 × 13 của dữ liệu rượu vang, tức ma trận hiệp phương sai của 13 phép đo đã chuẩn hóa. Vector xuất phát có mọi thành phần bằng 1. Hai trị riêng lớn nhất của nó là 4.71 và 2.50. Vì vậy sau mỗi phép nhân, so với phần dọc theo vector riêng hàng đầu, các phần khác chỉ còn nhiều nhất λ₂/λ₁ = 2.50/4.71 = 0.53 lần độ lớn trước đó, nên góc so với vector riêng hàng đầu giảm từ 65° xuống 10⁻⁵° trong 25 bước.

</div>
