---
title: Graph Neural Networks
subtitle: "Mạng nơ-ron đồ thị"
updated: 2027-01-02
order: 9
tags: [architectures, graphs]
aliases: [GNN, Graph Convolutional Network, GCN, Message Passing]
---

> **Vì sao quan trọng?** Phần lớn dữ liệu trên đời là một tập các đối tượng cùng các quan hệ giữa chúng: người và tình bạn, nguyên tử và liên kết hóa học, bài báo và trích dẫn, người dùng và món hàng họ mua, con đường và giao lộ. MLP cần một danh sách có độ dài cố định theo một thứ tự cố định, còn CNN cần một lưới điểm ảnh. Dữ liệu kiểu này không có cả hai. Mạng nơ-ron đồ thị (GNN) làm việc trực tiếp trên nó: mỗi nút, tức mỗi đối tượng trong đồ thị, lặp đi lặp lại việc thu thập vector từ các nút nối với nó và dùng chúng để cập nhật vector của chính mình. Self-attention là cùng ý tưởng đó trên một đồ thị mà mọi token nối với mọi token khác.

**Cần biết trước:** [[Neural Networks]] · [[Matrices]] · [[Convolutional Neural Networks]] · [[Attention]] · [[Embeddings]]<br>**Đọc tiếp:** [[Transformer]] · [[Semi-Supervised Learning]] · [[Contrastive Learning]]
{: .nb-path}

## Đồ thị như một loại dữ liệu {#graphs-as-data}

Một **đồ thị** $$G = (V, E)$$ gồm một tập $$n$$ **nút** (node) $$V$$ và một tập **cạnh** (edge) $$E$$, mỗi cạnh nối hai nút. Trong học máy, mỗi nút $$i$$ còn mang một **vector đặc trưng** $$x_i \in \mathbb{R}^d$$: các từ của một bài báo, nguyên tố và điện tích của một nguyên tử, tuổi và sở thích của một người dùng. Xếp chúng thành các hàng ta được ma trận đặc trưng $$X \in \mathbb{R}^{n \times d}$$. Cạnh cũng có thể mang đặc trưng (loại liên kết, khoảng cách, ngày trích dẫn), và có thể có hướng (A theo dõi B) hoặc vô hướng (A và B là bạn).

Cấu trúc được lưu trong **ma trận kề** (adjacency matrix) $$A \in \{0, 1\}^{n \times n}$$, với $$A_{ij} = 1$$ nếu có cạnh giữa $$i$$ và $$j$$ ([[Matrices]]). Với đồ thị vô hướng, $$A$$ đối xứng. **Bậc** (degree) $$d_i = \sum_j A_{ij}$$ đếm số láng giềng của $$i$$, tức các nút nối với nó, và $$N(i)$$ ký hiệu tập các láng giềng đó. (Chữ $$d$$ không có chỉ số ở trên là thứ khác, số đặc trưng.) Ví dụ xuyên suốt bài này có bốn nút, nút 2 nối với ba nút còn lại:

$$
A = \begin{pmatrix} 0 & 1 & 0 & 0 \\ 1 & 0 & 1 & 1 \\ 0 & 1 & 0 & 0 \\ 0 & 1 & 0 & 0 \end{pmatrix}, \qquad d = (1, 3, 1, 1) .
$$

Hàng 2 là $$(1, 0, 1, 1)$$, vì nút 2 nối với các nút 1, 3 và 4 nhưng không nối với chính nó. Tổng của hàng là bậc $$d_2 = 3$$.

Đồ thị thực tế rất **thưa**: hầu hết các cạnh có thể có đều không tồn tại. Trong một mạng xã hội có một tỷ người dùng, mỗi người có lẽ chỉ có vài trăm bạn, nên gần như mọi phần tử của $$A$$ là 0. Vì vậy các chương trình chỉ lưu danh sách những cạnh tồn tại, ở đây là 1–2, 2–3 và 2–4. Ma trận $$n \times n$$ đầy đủ được dùng để viết công thức.

## Vì sao MLP hay CNN không hợp {#why-an-mlp-or-a-cnn-does-not-fit}

Có ba điều khiến đồ thị khó xử lý với các mạng ta đã gặp.

**Không có thứ tự chuẩn.** Cách đánh số các nút là tùy ý. Nếu đổi số của nút 1 và nút 2 trong ví dụ, hàng 1 và 2 của $$X$$ đổi chỗ cho nhau, hàng 1 và 2 cùng cột 1 và 2 của $$A$$ cũng vậy, nhưng đồ thị vẫn là một. Nói chung, việc đánh số lại được viết bằng một ma trận hoán vị $$P$$, có đúng một số 1 ở mỗi hàng và mỗi cột. $$PX$$ sắp xếp lại các hàng, còn $$PAP^\top$$ sắp xếp lại các hàng và cột. Một MLP nhận mọi phần tử của $$A$$ dưới dạng một vector đầu vào dài nói chung sẽ cho kết quả khác nhau với các cách đánh số khác nhau của cùng một đồ thị, và $$n$$ nút có thể được đánh số theo $$n!$$ cách (24 cách với bốn nút). Điều ta muốn là:

- với đầu ra cho từng nút $$H = f(X, A)$$, tính **đẳng biến hoán vị** (permutation equivariance): $$f(PX, PAP^\top) = P f(X, A)$$. Đánh số lại đầu vào thì đầu ra được đánh số lại theo đúng cách đó, ngoài ra không gì thay đổi;
- với một đầu ra cho cả đồ thị, tính **bất biến hoán vị** (permutation invariance): $$g(PX, PAP^\top) = g(X, A)$$. Đánh số lại không làm đầu ra thay đổi chút nào.

**Kích thước và bậc thay đổi.** Đồ thị này có 30 nút, đồ thị sau có 3,000, và trong cùng một đồ thị có nút có 2 láng giềng, có nút có 500. Một lớp đầu vào kích thước cố định không nhận được những thứ như vậy.

**Không có hình dạng lân cận cố định.** Một phép [[Convolutional Neural Networks|tích chập]] hoạt động được vì mọi pixel có cùng một vùng lân cận (một láng giềng phía trên, một bên trái, v.v.), mỗi vị trí có trọng số riêng trong kernel. Láng giềng của một nút không có "phía trên" hay "bên trái"; chúng là một tập không thứ tự với kích thước thay đổi. Vì vậy GNN đối xử với mọi láng giềng như nhau, hoặc đánh trọng số cho chúng bằng một đại lượng tính từ đặc trưng của chúng.

Một cách thiết kế giải quyết cả ba vấn đề. Xử lý mọi nút bằng cùng một mạng nhỏ, và gộp thông tin từ láng giềng bằng một hàm không quan tâm đến thứ tự, như tổng, trung bình hay giá trị lớn nhất. Không bước nào phụ thuộc vào cách đánh số, và cả hai đều chạy được với mọi kích thước và mọi bậc.

## Truyền thông điệp {#message-passing}

Một **lớp truyền thông điệp** (message-passing layer) tính một vector mới $$h_i'$$ cho mỗi nút từ vector hiện tại $$h_i$$ của nó và vector của các láng giềng (Gilmer và cộng sự, 2017). Ở lớp đầu tiên, $$h_i$$ là vector đặc trưng $$x_i$$. Lớp này có hai bước:

$$
m_i = \bigoplus_{j \in N(i)} \phi\big(h_i, h_j, e_{ij}\big), \qquad h_i' = \psi\big(h_i, m_i\big) .
$$

1. **Tổng hợp** (aggregate). Mỗi láng giềng $$j$$ gửi một thông điệp $$\phi(h_i, h_j, e_{ij})$$, là một vector được tính từ vector của cả hai nút và từ đặc trưng $$e_{ij}$$ của cạnh nếu có. Trong trường hợp đơn giản nhất, thông điệp chính là $$h_j$$. Dấu $$\bigoplus$$ chỉ một cách gộp các thông điệp không quan tâm đến thứ tự: tổng, trung bình hoặc giá trị lớn nhất. Kết quả là $$m_i$$.
2. **Cập nhật** (update). Nút kết hợp vector của chính nó với thông điệp đã tổng hợp, $$h_i' = \psi(h_i, m_i)$$, trong đó $$\psi$$ là một mạng nơ-ron nhỏ.

Các hàm $$\phi$$ và $$\psi$$ được mọi nút dùng chung, như một kernel tích chập được mọi pixel dùng chung, nên số tham số không phụ thuộc vào kích thước đồ thị. Lớp này đẳng biến hoán vị: đánh số lại các nút chỉ đánh số lại các $$h_i'$$.

Xếp chồng nhiều lớp mở rộng phạm vi mỗi nút nhìn thấy. Sau một lớp, $$h_i$$ phụ thuộc vào các láng giềng; sau hai lớp, vào láng giềng của láng giềng; sau $$L$$ lớp, vào mọi nút đến được qua nhiều nhất $$L$$ cạnh ("trong phạm vi $$L$$ bước nhảy", hop). Trong ví dụ, nút 1 chỉ nhận được thông tin từ nút 3 sau hai lớp, qua nút 2. Trong CNN, vùng tiếp nhận (receptive field), tức phần ảnh mà một đầu ra phụ thuộc vào, cũng lớn dần theo độ sâu như vậy. Các vector đầu ra $$h_i$$ là **[[Embeddings|embedding]] của nút**: các vector học được, tóm tắt một nút cùng với vùng xung quanh nó.

<figure class="nb-fig">
<svg viewBox="0 0 640 260" width="640" role="img" aria-label="Ba khung. Trái: một đồ thị bốn nút, nút 2 nối với các nút 1, 3 và 4, với các vector đặc trưng x1 = (1, 0), x2 = (0, 1), x3 = (1, 1), x4 = (2, 0). Giữa: nút 2 nhận mũi tên từ các nút 1, 3 và 4 với trọng số 0.35 mỗi mũi tên và một vòng tự nối với trọng số 0.25; bậc tính cả vòng tự nối là 2 cho các lá và 4 cho nút 2. Phải: bước tổng hợp cho m2 = (1.41, 0.60), và bước cập nhật ReLU(m2 W) với W = (1, -1) cho 0.81.">
<defs><marker id="gnn-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="8" markerHeight="8" orient="auto"><path class="t" d="M0,0 L10,5 L0,10 Z"/></marker></defs>
<text class="t tc" x="130" y="18">a. đồ thị và đặc trưng</text>
<line class="ax" x1="70" y1="62" x2="135" y2="135"/>
<line class="ax" x1="135" y1="135" x2="70" y2="208"/>
<line class="ax" x1="135" y1="135" x2="205" y2="190"/>
<circle class="c1 fb" cx="70" cy="62" r="16"/><text class="t tc" x="70" y="67">1</text>
<circle class="c2 thick fb" cx="135" cy="135" r="16"/><text class="t tc" x="135" y="140">2</text>
<circle class="c1 fb" cx="70" cy="208" r="16"/><text class="t tc" x="70" y="213">3</text>
<circle class="c1 fb" cx="205" cy="190" r="16"/><text class="t tc" x="205" y="195">4</text>
<text class="ts" x="92" y="58">x₁ = (1, 0)</text>
<text class="ts" x="157" y="128">x₂ = (0, 1)</text>
<text class="ts" x="92" y="226">x₃ = (1, 1)</text>
<text class="ts tc" x="205" y="225">x₄ = (2, 0)</text>
<text class="t tc" x="360" y="18">b. thông điệp vào nút 2</text>
<line class="ax" x1="291.3" y1="75.5" x2="334.6" y2="119.3" marker-end="url(#gnn-arrow)"/>
<line class="ax" x1="291.3" y1="194.5" x2="334.6" y2="150.7" marker-end="url(#gnn-arrow)"/>
<line class="ax" x1="428.6" y1="180.5" x2="369.0" y2="146.0" marker-end="url(#gnn-arrow)"/>
<path class="ax" d="M341,120 C318,78 382,78 359,120" marker-end="url(#gnn-arrow)"/>
<circle class="c1 fb" cx="278" cy="62" r="16"/><text class="t tc" x="278" y="67">1</text>
<circle class="c1 fb" cx="278" cy="208" r="16"/><text class="t tc" x="278" y="213">3</text>
<circle class="c1 fb" cx="445" cy="190" r="16"/><text class="t tc" x="445" y="195">4</text>
<circle class="c2 thick fb" cx="350" cy="135" r="16"/><text class="t tc" x="350" y="140">2</text>
<text class="ts" x="322" y="94">0.35</text>
<text class="ts" x="320" y="190">0.35</text>
<text class="ts" x="402" y="156">0.35</text>
<text class="ts tc" x="350" y="76">0.25</text>
<text class="ts tc" x="278" y="36">d̃₁ = 2</text>
<text class="ts tc" x="278" y="244">d̃₃ = 2</text>
<text class="ts tc" x="445" y="224">d̃₄ = 2</text>
<text class="ts tc" x="350" y="170">d̃₂ = 4</text>
<text class="t tc" x="548" y="18">c. tổng hợp, cập nhật</text>
<rect class="cm" x="472" y="44" width="152" height="66" rx="4"/>
<text class="t tc" x="548" y="64">tổng hợp</text>
<text class="ts tc" x="548" y="83">m₂ = Σⱼ â₂ⱼ xⱼ</text>
<text class="ts tc" x="548" y="100">= (1.41, 0.60)</text>
<line class="ax" x1="548" y1="112" x2="548" y2="132" marker-end="url(#gnn-arrow)"/>
<rect class="cm" x="472" y="136" width="152" height="84" rx="4"/>
<text class="t tc" x="548" y="156">cập nhật</text>
<text class="ts tc" x="548" y="175">h₂′ = ReLU(m₂ W)</text>
<text class="ts tc" x="548" y="192">W = (1, −1)ᵀ</text>
<text class="ts tc" x="548" y="209">h₂′ = ReLU(0.81) = 0.81</text>
</svg>
<figcaption>Hình 1. Một lớp của GCN, mạng được giới thiệu ở phần tiếp theo, trên đồ thị ví dụ. (a) Bốn nút, mỗi nút có hai đặc trưng. Các nút 1, 3 và 4 chỉ có một láng giềng; những nút như vậy gọi là lá. (b) Nút 2 thu thập vector của các láng giềng và của chính nó (vòng tự nối). Mỗi thông điệp được nhân với 1/√(d̃₂ d̃ⱼ), trong đó d̃ đếm số láng giềng cộng thêm chính nút đó: 1/√8 ≈ 0.35 từ mỗi lá và 1/4 từ chính nó. (c) Tổng có trọng số được đưa qua một ma trận trọng số dùng chung W và một ReLU. Mọi nút khác làm điều tương tự cùng lúc, với cùng W.</figcaption>
</figure>

## Graph Convolutional Network {#graph-convolutional-networks}

**Graph convolutional network** (GCN, mạng tích chập đồ thị) của Kipf và Welling (2017) là cách chọn $$\phi$$ và $$\psi$$ đơn giản nhất được dùng rộng rãi. Mỗi nút cộng vector của chính nó với vector của các láng giềng, mỗi vector được nhân với một hệ số, rồi nhân tổng đó với một ma trận trọng số học được và áp dụng một hàm phi tuyến $$\sigma$$ như ReLU:

$$
h_i' = \sigma\Big( \sum_{j \in N(i) \cup \{i\}} \frac{1}{\sqrt{\tilde d_i \, \tilde d_j}} \; W^\top h_j \Big) .
$$

Ở đây $$\tilde d_i = d_i + 1$$ đếm số láng giềng của $$i$$ cộng với chính nút đó. Các thành phần của công thức là:

- **Ma trận trọng số $$W$$** là một lớp tuyến tính bình thường, giống nhau cho mọi nút.
- **Chính nút đó cũng nằm trong tổng** (một *vòng tự nối*, self-loop). Không có nó, $$h_i'$$ chỉ phụ thuộc vào các láng giềng.
- **Hệ số chuẩn hóa** giữ cho tổng không tăng tỉ lệ với bậc. Không có nó, một nút có 500 láng giềng sẽ cộng 501 vector còn một nút có 2 láng giềng chỉ cộng 3, nên vector của nút thứ nhất sẽ dài hơn rất nhiều. Qua mỗi lớp tiếp theo, chênh lệch này lại tăng thêm.
- **Hệ số này còn dùng bậc của nút gửi, $$\tilde d_j$$**, nên thông điệp từ một nút trung tâm (hub, nút có rất nhiều liên kết) có trọng lượng nhỏ hơn. Với một nút có $$\tilde d_i = 2$$, một láng giềng có $$\tilde d_j = 2$$ gửi với trọng số $$1/\sqrt{4} = 0.5$$, còn một hub có $$\tilde d_j = 500$$ gửi với trọng số $$1/\sqrt{1000} \approx 0.03$$. Hub nối với rất nhiều nút, nên việc có liên kết với nó nói lên rất ít về nút ở đầu bên kia.

**Dưới dạng ma trận**, một lớp cập nhật mọi nút cùng lúc:

$$
H^{(l+1)} = \sigma\big(\hat A \, H^{(l)} \, W^{(l)}\big), \qquad \hat A = \tilde D^{-1/2} \tilde A \tilde D^{-1/2}, \qquad \tilde A = A + I ,
$$

trong đó hàng $$i$$ của $$H^{(l)}$$ là vector $$h_i$$ của nút $$i$$ sau $$l$$ lớp, $$H^{(0)} = X$$, và $$W^{(l)}$$ là ma trận trọng số đưa lớp $$l$$ sang lớp tiếp theo. Cộng $$I$$ vào $$A$$ là thêm các vòng tự nối. $$\tilde D$$ là ma trận đường chéo chứa các bậc $$\tilde d_i$$, $$\tilde D^{-1/2}$$ có các phần tử $$1/\sqrt{\tilde d_i}$$ trên đường chéo, và nhân với nó ở cả hai phía là chia phần tử $$(i, j)$$ cho $$\sqrt{\tilde d_i \tilde d_j}$$. Khi đó nhân với $$\hat A$$ trộn hàng của mỗi nút với hàng của các láng giềng, bằng một phép nhân ma trận thưa.

Cách khác là **chuẩn hóa theo bước đi ngẫu nhiên** (random-walk normalization) $$\tilde D^{-1} \tilde A$$, chia mỗi hàng cho bậc của nó, nên mỗi nút lấy trung bình đơn giản của chính nó và các láng giềng. Ở dạng của GCN, tổng mỗi hàng không đúng bằng 1, nhưng $$\hat A$$ là ma trận đối xứng, và mọi trị riêng của nó nằm giữa −1 và 1 ([[Eigenvalues and Eigenvectors]]). Vì vậy nhân với nó nhiều lần không thể làm các vector tăng không giới hạn.

Cái tên "tích chập" đến từ cách bài báo suy ra lớp này. Một phép tích chập thông thường cũng có thể được tính bằng biến đổi Fourier, tức viết một tín hiệu thành tổng của các sóng rồi nhân mỗi sóng với một số. Trên đồ thị, các vector riêng của **ma trận Laplace của đồ thị** (graph Laplacian) $$L = I - D^{-1/2} A D^{-1/2}$$ thay chỗ cho các sóng. Ở đây $$D$$ là ma trận đường chéo chứa các bậc $$d_i$$. Lớp GCN là một xấp xỉ đơn giản của phép tích chập như vậy, chỉ dùng $$L$$ ở lũy thừa bậc nhất, với các vòng tự nối được thêm vào theo cách ở trên.

Chi phí của một lớp chỉ tăng tuyến tính theo kích thước đồ thị. Gọi $$\lvert E \rvert$$ là số cạnh, $$d$$ là số đặc trưng của mỗi nút trước lớp này và $$d'$$ là số đặc trưng sau đó. Phép nhân thưa với $$\hat A$$ cộng một vector gồm $$d$$ số cho mỗi phần tử, tốn $$O(\lvert E \rvert \, d)$$ phép tính, còn phép nhân với $$W$$ tốn $$O(n\, d\, d')$$.

### Tính tay một lớp GCN {#one-gcn-layer-by-hand}

Lấy đồ thị của Hình 1. Tính cả vòng tự nối, bậc là $$\tilde d = (2, 4, 2, 2)$$, nên các phần tử của $$\hat A$$ là $$1/\sqrt{2 \cdot 2} = 1/2$$ trên đường chéo ứng với các lá, $$1/\sqrt{4 \cdot 4} = 1/4$$ cho nút 2 với chính nó, và $$1/\sqrt{2 \cdot 4} = 1/\sqrt 8 \approx 0.354$$ trên mọi cạnh:

$$
\hat A = \begin{pmatrix} 1/2 & 1/\sqrt8 & 0 & 0 \\ 1/\sqrt8 & 1/4 & 1/\sqrt8 & 1/\sqrt8 \\ 0 & 1/\sqrt8 & 1/2 & 0 \\ 0 & 1/\sqrt8 & 0 & 1/2 \end{pmatrix}, \qquad X = \begin{pmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \\ 2 & 0 \end{pmatrix} .
$$

**Tổng hợp.** Hàng 2 của $$\hat A X$$ là tổng của bốn vector đặc trưng với trọng số lấy từ hàng 2 của $$\hat A$$: $$\tfrac{1}{\sqrt8}(1, 0) + \tfrac14 (0, 1) + \tfrac{1}{\sqrt8}(1, 1) + \tfrac{1}{\sqrt8}(2, 0) = \big(\tfrac{4}{\sqrt8},\ \tfrac14 + \tfrac{1}{\sqrt8}\big) = (1.414,\ 0.604)$$. Nút 1 nhận $$\tfrac12 (1, 0) + \tfrac{1}{\sqrt8}(0, 1) = (0.5,\ 0.354)$$; tương tự nút 3 nhận $$(0.5,\ 0.854)$$ và nút 4 nhận $$(1.0,\ 0.354)$$.

**Cập nhật.** Khi huấn luyện, $$W$$ được học; ở đây ta chọn $$W = (1, -1)^\top$$, tức lấy số thứ nhất trừ số thứ hai. Với nút 2, đó là $$1.414 - 0.604 = 0.811$$ (tính trước khi làm tròn). Cả bốn nút cho $$\hat A X W = (0.146,\ 0.811,\ -0.354,\ 0.646)$$. ReLU đổi giá trị âm thành 0 và cho $$H^{(1)} = (0.146,\ 0.811,\ 0,\ 0.646)$$.

Có hai chi tiết đáng xem trong kết quả. Tổng của nút 2, hub của đồ thị này, là $$(1.414, 0.604)$$. Nó lớn hơn trung bình đơn giản của bốn vector, $$\tfrac14 (1 + 0 + 1 + 2,\ 0 + 1 + 1 + 0) = (1.0, 0.5)$$, vì hàng 2 của $$\hat A$$ có tổng $$\tfrac14 + 3/\sqrt8 = 1.31$$, không phải 1. Và nút 1 cho đặc trưng của chính nó trọng số 0.5 nhưng của hub chỉ 0.354: thông điệp từ các nút có nhiều liên kết bị giảm giá trị.

### GCN trong thực tế {#gcn-in-practice}

Kipf và Welling dùng GCN để phân loại các nút khi chỉ một ít nút có nhãn, gọi là học **bán giám sát** ([[Semi-Supervised Learning]]). Một trong các bộ dữ liệu của họ là Cora, một đồ thị gồm 2,708 bài báo về học máy với 5,429 liên kết trích dẫn. Mỗi bài thuộc một trong 7 chủ đề, và đặc trưng của nó cho biết những từ nào trong một danh sách cố định xuất hiện trong bài. Chỉ 20 bài mỗi chủ đề, tổng cộng 140 bài, có nhãn. Một GCN hai lớp, $$\mathrm{softmax}\big(\hat A \,\mathrm{ReLU}(\hat A X W^{(0)})\, W^{(1)}\big)$$ với 16 đơn vị ẩn, được huấn luyện bằng cross-entropy chỉ trên 140 nút có nhãn. Sau đó nó phân loại đúng 81.5% trong 1,000 bài báo test, trong khi đoán mò giữa 7 chủ đề chỉ đúng khoảng một trong bảy lần. Các bài không nhãn cũng có ích. Đặc trưng của chúng đi vào vector của các bài có nhãn qua $$\hat A$$, nên việc huấn luyện $$W$$ có dùng đến chúng. Và vì các bài trích dẫn nhau nhận vector gần giống nhau, chúng cũng thường được dự đoán cùng chủ đề. Hình 2 cho thấy mô hình và các vector của lớp ẩn.

<figure class="nb-fig">
<img src="/assets/img/notebook/graph-neural-networks-gcn.png" alt="Hai khung. a: một đồ thị bốn nút X1 đến X4 ở lớp đầu vào với C kênh, nối qua các lớp ẩn tới cùng đồ thị ở lớp đầu ra với F bản đồ đặc trưng, các nút Z1 đến Z4; Z1 và Z4 nối bằng mũi tên nét đứt với các nhãn Y1 và Y4. b: biểu đồ phân tán vài nghìn điểm với bảy màu, phần lớn tạo thành các cụm tách biệt." width="680" loading="lazy">
<figcaption>Hình 2. (a) Một GCN nhiều lớp cho học bán giám sát: mỗi lớp giữ nguyên đồ thị (các cạnh màu đen) và biến C kênh đầu vào của mỗi nút thành F kênh đầu ra; hàm mất mát chỉ dùng nhãn Y của một vài nút. (b) Các vector lớp ẩn của một GCN hai lớp huấn luyện trên Cora với 5% nhãn. Phương pháp t-SNE ([[PCA]] là một phương pháp đơn giản hơn) đặt chúng lên mặt phẳng sao cho các vector giống nhau nằm gần nhau. Mỗi điểm là một bài báo, tô màu theo chủ đề: các bài cùng chủ đề nằm gần nhau.
<span class="nb-credit">Nguồn: Kipf và Welling, <a href="https://arxiv.org/abs/1609.02907">Semi-Supervised Classification with Graph Convolutional Networks</a>, ICLR 2017, Fig. 1.</span></figcaption>
</figure>

Việc thu thập vector từ các láng giềng có ích ngay cả khi chưa huấn luyện gì. Hình 3 ở phía dưới cho thấy điều này trên câu lạc bộ karate của Zachary, một mạng xã hội nhỏ nổi tiếng: 34 thành viên và các tình bạn giữa họ, được ghi lại trước khi câu lạc bộ tách thành hai phe sau một mâu thuẫn. Các đặc trưng là vector one-hot, có số 1 ở số thứ tự của thành viên đó và 0 ở những chỗ khác, nên chúng không nói gì về các phe. Trọng số của GCN ba lớp là *ngẫu nhiên*. Vậy mà hai đầu ra cho mỗi thành viên đã đặt hai phe về sau phần lớn ở hai phía đối diện (Hình 3b). Thông tin này chỉ có thể đến từ đồ thị tình bạn.

## GraphSAGE {#graphsage}

GCN, như cách dùng ban đầu, huấn luyện trên một đồ thị cố định với đầy đủ các nút, và phép nhân đầy đủ với $$\hat A$$ chạm đến mọi nút ở mọi bước. Điều này là vấn đề khi đồ thị quá lớn so với bộ nhớ, và khi có các nút xuất hiện sau khi huấn luyện (một người dùng mới, một bài báo mới). **GraphSAGE** (Hamilton, Ying và Leskovec, 2017) xử lý được cả hai trường hợp:

$$
h_i' = \sigma\Big( W \big[\, h_i \;\Vert\; \mathrm{AGG}\{h_j : j \in S(i)\} \,\big] \Big) .
$$

- Vector của chính nút và kết quả tổng hợp từ các láng giềng được **nối lại** ($$\Vert$$), tức viết nối tiếp nhau thành một vector dài hơn, chẳng hạn $$(1, 0) \,\Vert\, (2, 3) = (1, 0, 2, 3)$$. Chúng không được cộng, nên $$W$$ có thể có trọng số khác nhau cho chính nút đó và cho các láng giềng của nó.
- $$\mathrm{AGG}$$ là hàm gộp các vector của láng giềng. Nó có thể là trung bình, max theo từng phần tử sau một MLP nhỏ ("pooling"), hoặc thậm chí một LSTM chạy qua các láng giềng theo thứ tự ngẫu nhiên.
- $$S(i)$$ là một **mẫu ngẫu nhiên kích thước cố định** trong số các láng giềng (bài báo dùng 25 ở bước nhảy thứ nhất và 10 ở bước thứ hai). Với một nút, đó là nhiều nhất $$25 + 25 \cdot 10 = 275$$ láng giềng được lấy mẫu, dù các nút thật sự có bao nhiêu láng giềng. Khi đó có thể huấn luyện trên các mini-batch gồm các nút cùng vùng lân cận đã lấy mẫu của chúng, như mọi quá trình huấn luyện bằng [[Stochastic Gradient Descent|SGD]] khác.

Thứ mô hình học là các trọng số $$W$$, không phải một vector cho mỗi nút. Vì vậy nó có thể tính vector cho các nút, hoặc cả đồ thị, mà nó chưa từng thấy, miễn là biết đặc trưng và láng giềng của chúng. Cách học này gọi là **quy nạp** (inductive), đối lập với bối cảnh **truyền dẫn** (transductive), trong đó mọi nút test đều có mặt lúc huấn luyện.

## Graph attention network {#graph-attention-networks}

Trong GCN, trọng số của một láng giềng bị cố định bởi bậc. **Graph attention network** (GAT, Veličković và cộng sự, 2018) thay vào đó học trọng số này từ đặc trưng, bằng cơ chế [[Attention]]. Nhờ vậy một láng giềng không liên quan đến nút $$i$$ (một liên kết nhiễu) có thể nhận trọng số nhỏ, điều mà GCN không làm được. Một lớp có ba bước.

Thứ nhất, mỗi cạnh nhận một điểm số, tính từ các vector ở hai đầu của nó bằng một vector học được $$a$$:

$$
e_{ij} = \mathrm{LeakyReLU}\big(a^\top [\, W h_i \Vert W h_j \,]\big) .
$$

Ở đây $$W$$ là một ma trận học được, $$\Vert$$ nối hai vector thành một như trong GraphSAGE, và tích vô hướng với $$a$$ biến kết quả thành một con số. LeakyReLU là một ReLU giữ lại một phần nhỏ của các giá trị âm thay vì đổi chúng thành 0 ([[Activation Functions]]). Điểm số $$e_{ij}$$ không phải là đặc trưng cạnh ở trên. Thứ hai, một [[Softmax]] trên vùng lân cận của mỗi nút biến các điểm số thành trọng số có tổng bằng 1:

$$
\alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k \in N(i) \cup \{i\}} \exp(e_{ik})} .
$$

Thứ ba, nút lấy trung bình có trọng số của các láng giềng đã biến đổi:

$$
h_i' = \sigma\Big(\sum_{j \in N(i) \cup \{i\}} \alpha_{ij} W h_j\Big) .
$$

Đây chính là attention với điểm số bị giới hạn trên các cạnh: nút $$i$$ chỉ chú ý đến các láng giềng của nó. Như trong Transformer, nhiều head chạy song song và đầu ra của chúng được nối lại.

**GATv2.** Kiểu attention này có một giới hạn: mọi nút đều xếp hạng cùng những láng giềng theo cùng một thứ tự. Nếu láng giềng 3 nhận trọng số cao hơn láng giềng 4 từ một nút, thì nó cũng như vậy với mọi nút nối với cả hai. Để thấy vì sao, hãy tách $$a = [a_1 \Vert a_2]$$, khi đó điểm số là $$\mathrm{LeakyReLU}(a_1^\top W h_i + a_2^\top W h_j)$$. Số hạng thứ nhất thuộc về nút $$i$$, số hạng thứ hai thuộc về láng giềng $$j$$. Giả sử láng giềng 3 đóng góp 1 còn láng giềng 4 đóng góp 0.5:

- Một nút có số hạng riêng là 2 so $$2 + 1$$ với $$2 + 0.5$$, và ưu tiên láng giềng 3.
- Một nút có số hạng riêng là −1 so $$-1 + 1$$ với $$-1 + 0.5$$, và cũng ưu tiên láng giềng 3.

Số hạng riêng của nút làm mọi điểm số của nó dịch đi cùng một lượng, và LeakyReLU là hàm tăng, nên thứ tự không bao giờ đổi. GATv2 (Brody, Alon và Yahav, 2021) áp dụng $$a$$ sau hàm phi tuyến, $$e_{ij} = a^\top \mathrm{LeakyReLU}\big(W [\, h_i \Vert h_j \,]\big)$$, nên hàm phi tuyến tác động lên các tổng trong đó nút $$i$$ và láng giềng $$j$$ đã được trộn với nhau, và thứ hạng có thể phụ thuộc vào $$i$$. Chi phí gần như không đổi, còn kết quả thì tốt hơn GAT trên các bộ dữ liệu được thử trong bài báo, nên thường nên thử nó trước.

**Chọn hàm tổng hợp nào?** Lựa chọn này giới hạn những gì một GNN phân biệt được. Hãy so sánh một nút có một láng giềng với vector $$(1, 2)$$ và một nút có ba láng giềng đều có vector $$(1, 2)$$. Trung bình là $$(1, 2)$$ cho cả hai, và giá trị lớn nhất cũng vậy. Tổng thì khác nhau: $$(1, 2)$$ và $$(3, 6)$$. Xu và cộng sự (2019) so sánh GNN với phép kiểm tra Weisfeiler–Lehman, một thủ tục cổ điển để phát hiện hai đồ thị khác nhau. Nó gán cho mỗi nút một nhãn rồi lặp đi lặp lại việc thay nhãn đó bằng một nhãn mới cho cặp "nhãn của mình, nhãn của các láng giềng". Họ chứng minh rằng một GNN truyền thông điệp không bao giờ phân biệt được hai đồ thị mà phép kiểm tra này không phân biệt được, và rằng một phép tổng theo sau bởi một MLP, $$h_i' = \mathrm{MLP}\big((1 + \epsilon) h_i + \sum_{j \in N(i)} h_j\big)$$, phân biệt được mọi thứ mà phép kiểm tra phân biệt được. Lớp này gọi là **GIN**, và $$\epsilon$$ là một số, cố định hoặc học được, quyết định trọng số của chính nút đó. Trung bình vẫn là lựa chọn đúng khi *tỉ lệ* các loại láng giềng quan trọng hơn số lượng của chúng.

## Bài toán ở mức nút, cạnh và đồ thị {#node-edge-and-graph-tasks}

Các vector nút sau lớp cuối cùng phục vụ ba loại bài toán.

- **Mức nút.** Dự đoán một lớp hoặc một con số cho mỗi nút từ chính $$h_i$$ của nó: chủ đề của một bài báo, một tài khoản có phải giả mạo không, lưu lượng xe tại một giao lộ. Để phân loại, một lớp tuyến tính và một softmax biến $$h_i$$ thành xác suất của các lớp, và mạng được huấn luyện bằng cross-entropy trên các nút có nhãn.
- **Mức cạnh.** Dự đoán một cạnh có tồn tại không hoặc thuộc loại nào, từ hai đầu mút: $$\hat p_{ij} = \mathrm{sigmoid}(h_i^\top h_j)$$ là xác suất có cạnh được dự đoán, hoặc một MLP tính nó từ $$[h_i \Vert h_j]$$. Đây là bài toán **dự đoán liên kết** (link prediction). Nó được dùng để gợi ý bạn bè hoặc sản phẩm và để tìm các sự kiện còn thiếu trong đồ thị tri thức, nơi các cạnh là những sự kiện như "Paris – thủ đô của – Pháp". Các cạnh đang có là ví dụ dương. Nếu chỉ có chúng, một mô hình luôn trả lời "có" sẽ đúng hoàn toàn, nên huấn luyện còn cần các ví dụ âm, tức các cặp không có cạnh, lấy ngẫu nhiên.
- **Mức đồ thị.** Dự đoán một tính chất của cả đồ thị, như độ tan hay độc tính của một phân tử. Một bước **readout** (pooling toàn cục) biến tập các vector nút thành một vector, $$h_G = \sum_i h_i$$, hoặc trung bình, hoặc max, rồi đưa qua một MLP. Vì tổng, trung bình và max không quan tâm thứ tự, dự đoán bất biến hoán vị. Một số phương pháp làm việc này theo từng giai đoạn: chúng gộp các nhóm nút thành một nút, nên đồ thị nhỏ dần từng bước, như một ảnh trong các lớp pooling của CNN.

Để huấn luyện trên nhiều đồ thị nhỏ cùng lúc, người ta coi chúng là một đồ thị lớn không có cạnh giữa các phần. Ma trận $$A$$ của nó có các ma trận kề nhỏ nằm dọc đường chéo và số 0 ở những chỗ khác, nên không có thông điệp nào đi từ đồ thị này sang đồ thị kia. Readout được tính riêng cho từng đồ thị nhỏ.

## Độ sâu và over-smoothing {#depth-and-over-smoothing}

Một CNN hoạt động tốt nhất với hàng chục lớp; một GNN điển hình chỉ dùng hai đến bốn lớp. Lý do là mỗi lớp lấy trung bình một nút với các láng giềng của nó, và lấy trung bình lặp lại sẽ xóa đi khác biệt.

Hãy thử trên đồ thị ở Hình 1, với phép trung bình đơn giản và mỗi nút một số. Bắt đầu từ đặc trưng thứ nhất, $$(1, 0, 1, 2)$$ cho các nút 1 đến 4. Ở mỗi bước, mỗi nút lấy trung bình của số của nó và số của các láng giềng. Ở bước 1, nút 1 được $$(1 + 0)/2 = 0.5$$ và nút 2 được $$(1 + 0 + 1 + 2)/4 = 1$$:

| Bước | Nút 1 | Nút 2 | Nút 3 | Nút 4 |
|---|---|---|---|---|
| 0 | 1 | 0 | 1 | 2 |
| 1 | 0.5 | 1 | 0.5 | 1 |
| 2 | 0.75 | 0.75 | 0.75 | 1 |
| 3 | 0.75 | 0.81 | 0.75 | 0.88 |

Khoảng cách giữa giá trị lớn nhất và nhỏ nhất đi từ 2 xuống 0.5, 0.25 rồi khoảng 0.13. Sau bước 6, nó nhỏ hơn 0.02, với cả bốn nút gần 0.8. Một bộ phân loại chỉ nhìn thấy những số này không còn phân biệt được các nút. Hiện tượng này gọi là **over-smoothing** (làm mịn quá mức; Li, Han và Wu, 2018).

**Với GCN.** Bỏ qua trọng số và hàm phi tuyến thì $$L$$ lớp tính $$\hat A^L X$$. Khi $$L$$ lớn, điều gì xảy ra là do các trị riêng của $$\hat A$$ quyết định ([[Eigenvalues and Eigenvectors]]). Với một đồ thị liên thông, tức từ nút nào cũng đi được đến mọi nút khác, trị riêng lớn nhất là 1, với vector riêng tỉ lệ với $$(\sqrt{\tilde d_1}, \dots, \sqrt{\tilde d_n})$$. Mọi trị riêng khác có trị tuyệt đối nhỏ hơn 1; trong ví dụ chúng là 0.5, 0.5 và −0.25. Mỗi lần nhân với $$\hat A$$ làm các phần của $$X$$ theo mọi vector riêng khác co lại, trong ví dụ là ít nhất 2 lần. Vì vậy khi $$L$$ tăng, chỉ còn lại phần theo vector riêng thứ nhất. Vector của mọi nút trở thành cùng một vector nhân với $$\sqrt{\tilde d_i}$$. Khi đó các vector chỉ khác nhau ở bậc của nút, và không còn gì từ đặc trưng ban đầu của từng nút.

<figure class="nb-fig">
<img src="/assets/img/notebook/graph-neural-networks-karate.png" alt="Ba khung. a: mạng câu lạc bộ karate, 34 nút và 78 cạnh, tô màu xanh hoặc cam theo phe, hai thủ lĩnh được khoanh tròn; các nút xanh và cam tạo thành hai nhóm nối với nhau lỏng lẻo. b: biểu đồ phân tán hai đầu ra của một GCN ba lớp chưa huấn luyện, các nút cam nằm dọc một đường ở góc trên bên trái và các nút xanh ở góc dưới bên phải; một hộp chữ ghi 97% tách tuyến tính với seed này, trung vị 91% trên 200 seed và 59% với điểm ngẫu nhiên. c: độ tương đồng cosine trung bình giữa các thành viên theo số bước lan truyền k trên thang log từ 1 đến 128; đường cùng câu lạc bộ đi lên từ 0.23 và đường khác câu lạc bộ từ 0.05, khoảng cách tô bóng giữa chúng lớn nhất ở k = 3 và cả hai đạt 1 vào khoảng k = 30." loading="lazy">
<figcaption>Hình 3. Câu lạc bộ karate của Zachary. (a) Đồ thị tình bạn; màu cho biết mỗi thành viên theo phe nào khi câu lạc bộ tách ra, hai vòng tròn đánh dấu hai người đứng đầu có mâu thuẫn. (b) Hai đầu ra của một GCN có trọng số ngẫu nhiên, chưa huấn luyện: một đường thẳng đã tách đúng 97% thành viên. (c) Over-smoothing: độ tương đồng cosine trung bình giữa hai thành viên sau k lần nhân với Â, không có trọng số. Sau vài bước, vector của các thành viên cùng phe giống nhau hơn của các thành viên khác phe, nhưng đến k ≈ 30 thì tất cả gần như giống hệt nhau. <a href="#figure-3-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Zachary (1977), qua networkx. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

Hình 3c đo hiện tượng này trên câu lạc bộ karate. Sau một bước, các thành viên cùng phe có độ tương đồng cosine trung bình 0.23 và các thành viên khác phe 0.05. Sau ba bước, các con số là 0.70 và 0.31. Đây là khoảng cách lớn nhất, 0.39, nên ở đây dễ phân biệt hai phe nhất. Đến 16 bước chúng là 0.99 và 0.94, và đến 32 bước cả hai trung bình đều làm tròn thành 1.00 (cặp ít giống nhau nhất ở mức 0.99). Vài vòng lấy trung bình có ích, vì bạn bè phần lớn ở cùng phe. Sau nhiều vòng, khác biệt giữa hai phe cũng bị lấy trung bình mất.

Một số cách khắc phục làm chậm điều này. [[Residual Connections|Kết nối tắt]], $$H^{(l+1)} = \sigma(\hat A H^{(l)} W^{(l)}) + H^{(l)}$$, cộng lại vector cũ của mỗi nút sau từng lớp; bài báo GCN đã dùng chúng trong các thí nghiệm của mình với mạng sâu hơn. "Jumping knowledge" nối đầu ra của mọi lớp lại với nhau, nên các vector ở những lớp đầu, ít bị lấy trung bình hơn, vẫn còn dùng được ở cuối. Các phương pháp khác chuẩn hóa vector của các nút để chúng giữ được khác biệt, hoặc bỏ ngẫu nhiên một số cạnh trong lúc huấn luyện để lấy trung bình ít hơn.

Một vấn đề liên quan là **over-squashing** (nén quá mức). Số nút trong phạm vi $$L$$ bước nhảy có thể tăng theo hàm mũ: nếu mỗi nút có 10 láng giềng, có thể có đến khoảng $$10^L$$ nút cách $$L$$ bước nhảy. Những gì tất cả chúng gửi đi phải nằm vừa trong một vector kích thước cố định, thường qua chỉ vài cạnh, nên phần lớn bị mất.

## Transformer là GNN trên đồ thị đầy đủ {#transformers-are-gnns-on-a-complete-graph}

Hãy so sánh GAT với self-attention của [[Transformer]]. Self-attention tính, cho mỗi token $$i$$, một trung bình có trọng số softmax của các vector value của *tất cả* các token, với trọng số từ tích vô hướng giữa query và key. Đó là một lớp truyền thông điệp trên **đồ thị đầy đủ** (complete graph), trong đó mọi token nối với mọi token kể cả chính nó, với attention dạng tích vô hướng làm trọng số cạnh. Causal mask biến đồ thị đầy đủ thành một đồ thị có hướng, trong đó mỗi token chỉ nhận thông điệp từ các token đứng trước. Và như mọi lớp GNN, self-attention không có thông tin vị trí là đẳng biến hoán vị: xáo trộn các token thì đầu ra bị xáo trộn theo đúng cách đó.

Điều này giải thích một lựa chọn thiết kế của Transformer. Trong một câu, các từ có thứ tự, và trong một ảnh, các mảnh ảnh có vị trí trên một lưới. Trong đồ thị đầy đủ, mọi token nối với mọi token khác theo cùng một cách, nên không thể nhìn ra thứ tự hay lưới từ các cạnh. Chúng phải được thêm vào riêng, dưới dạng [[Positional Encoding]].

Đồ thị cũng có thể được xử lý theo cách này. **Graph Transformer** cho mỗi nút chú ý đến mọi nút của đồ thị. Khi đó mỗi nút nhận thông tin trực tiếp từ mọi nút khác, nhờ vậy tránh được over-squashing. Nhưng giờ phải cho mô hình biết các cạnh một cách riêng. Một cách là dùng positional encoding cho mỗi nút, tạo từ các vector riêng của ma trận Laplace của đồ thị ứng với các trị riêng nhỏ nhất: các nút nối với nhau có phần tử gần bằng nhau trong những vector này, như các vị trí kề nhau có giá trị gần bằng nhau trên một sóng sin chậm. Một cách khác, dùng trong mô hình Graphormer, cộng vào mỗi điểm attention một số học được, phụ thuộc vào số cạnh của đường đi ngắn nhất giữa hai nút.

Nhược điểm là chi phí. Attention trên đồ thị đầy đủ cần một trọng số cho mỗi cặp nút, tổng cộng $$n^2$$. Với một văn bản 512 token, đó là khoảng 262,000, không có vấn đề gì. Với một đồ thị một tỷ nút, đó sẽ là $$10^{18}$$, điều bất khả thi. Truyền thông điệp chỉ cần một thông điệp cho mỗi cạnh theo mỗi chiều. Vậy GNN được cho biết những nút nào được trao đổi thông tin, còn Transformer học từ dữ liệu xem cặp nào quan trọng, với chi phí cao hơn.

## Trong thực tế {#in-practice}

- **Thư viện.** PyTorch Geometric và DGL lưu đồ thị dưới dạng một bảng có hai hàng và mỗi cạnh một cột: nút gửi ở trên, nút nhận ở dưới. Để tổng hợp, chúng tính một thông điệp cho mỗi cột rồi cộng nó vào tổng của nút nhận. Phép toán này gọi là scatter-add. PyTorch Geometric là thư viện đang được phát triển tích cực; DGL không có bản phát hành mới nào từ sau năm 2024.
- **Bắt đầu từ baseline**, tức các phương pháp đơn giản để so sánh. Một là MLP chỉ nhìn thấy đặc trưng của từng nút và không thấy cạnh nào. Hai là lan truyền nhãn (label propagation), chuyển các nhãn đã biết dọc theo các cạnh, không học gì và không dùng đặc trưng. Cả hai đều rẻ và đôi khi khó vượt qua. Nếu GNN không tốt hơn cả hai, nó không được lợi gì từ việc kết hợp đặc trưng với các cạnh.
- **Tính đồng loại (homophily).** Một đồ thị gọi là **đồng loại** (homophilous) nếu các nút nối với nhau phần lớn cùng loại, như bạn bè trong câu lạc bộ karate. GCN dựa vào điều này, vì nó lấy trung bình một nút với các láng giềng. Trong một đồ thị **dị loại** (heterophilous), các liên kết phần lớn nối những loại khác nhau, như người mua và người bán. Khi đó lấy trung bình trộn hai loại với nhau, và khó phân biệt chúng hơn. Các mô hình giữ riêng bản thân nút và láng giềng (như phép nối của GraphSAGE), hoặc một MLP đơn giản, có thể làm tốt hơn ở đây.
- **Chia dữ liệu.** Trong phân loại nút truyền dẫn, các nút test và cạnh của chúng đều nhìn thấy được lúc huấn luyện, chỉ nhãn bị giấu; hãy nói rõ bạn dùng bối cảnh nào. Với dự đoán liên kết, hãy bỏ các cạnh test khỏi đồ thị dùng để truyền thông điệp, nếu không mô hình đã nhìn thấy chính những cạnh nó phải dự đoán.
- **Quy mô.** Với một đồ thị nhỏ, mỗi bước huấn luyện có thể dùng cả đồ thị. Đồ thị lớn cần cách khác: lấy mẫu láng giềng như trong GraphSAGE, hoặc mỗi lần huấn luyện trên một phần của đồ thị. Cách thứ ba là tính $$\hat A^k X$$ một lần, với $$k$$ nhỏ chẳng hạn 2, rồi huấn luyện một MLP trên các hàng của kết quả. Sau đó không cần đến đồ thị nữa, và trên các đồ thị đồng loại cách này cho kết quả tốt, dù không có trọng số học được giữa các bước lấy trung bình.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Hai nút nối với nhau có 3 và 5 láng giềng. GCN cho thông điệp trên cạnh giữa chúng trọng số bao nhiêu?</summary>

Tính cả chính nút đó, bậc là $$\tilde d = 3 + 1 = 4$$ và $$5 + 1 = 6$$, nên trọng số là $$1/\sqrt{4 \cdot 6} = 1/\sqrt{24} \approx 0.204$$, như nhau theo cả hai chiều vì $$\hat A$$ đối xứng.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một GCN hai lớp dự đoán nhãn của nút $$v$$. Những nút nào có thể ảnh hưởng đến dự đoán, và sao không dùng luôn 30 lớp để nhìn thấy cả đồ thị?</summary>

Chỉ các nút trong phạm vi hai bước nhảy từ $$v$$: mỗi lớp đi xa thêm một bước. Ba mươi lớp lấy trung bình sẽ bị over-smoothing: sau nhiều lần nhân với $$\hat A$$ như vậy, mọi vector nút gần như là bội số của cùng một vector, và bộ phân loại không còn tách được chúng (Hình 3c đạt độ tương đồng 1.00 sau khoảng 30 bước trên câu lạc bộ karate). Hãy dùng ít lớp, hoặc thêm kết nối tắt hay một trong các cách khắc phục khác nếu dự đoán cần thông tin từ xa.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Nhìn như một GNN, causal self-attention của một Transformer chỉ có decoder truyền thông điệp trên đồ thị nào, với trọng số cạnh nào?</summary>

Trên một đồ thị có hướng trong đó token $$i$$ nhận thông điệp từ mọi token $$j \le i$$, kể cả chính nó (đồ thị đầy đủ bị cắt bởi causal mask). Trọng số cạnh là các tích vô hướng đã chia tỉ lệ $$q_i^\top k_j / \sqrt{d_k}$$ được chuẩn hóa bằng softmax, và thông điệp là các vector value $$v_j$$, giống một lớp GAT với hàm tính điểm khác. Thứ tự chỉ đi vào qua positional encoding.

</details>

## Tìm hiểu thêm {#learn-more}

- Kipf và Welling, [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907) (ICLR 2017): lớp GCN, cách suy ra nó từ các bộ lọc phổ, và các thí nghiệm trên câu lạc bộ karate và mạng trích dẫn.
- Hamilton, Ying và Leskovec, [Inductive Representation Learning on Large Graphs](https://arxiv.org/abs/1706.02216) (NeurIPS 2017): GraphSAGE, lấy mẫu láng giềng và các hàm tổng hợp.
- Veličković và cộng sự, [Graph Attention Networks](https://arxiv.org/abs/1710.10903) (ICLR 2018): attention trên vùng lân cận, với multi-head attention.
- Brody, Alon và Yahav, [How Attentive are Graph Attention Networks?](https://arxiv.org/abs/2105.14491) (ICLR 2022): vì sao GAT xếp hạng láng giềng giống nhau với mọi nút, và GATv2.
- Sanchez-Lengeling và cộng sự, [A Gentle Introduction to Graph Neural Networks](https://distill.pub/2021/gnn-intro/) (Distill, 2021): một chuyến tham quan có tương tác qua đồ thị như dữ liệu, truyền thông điệp và readout.
- William L. Hamilton, [Graph Representation Learning](https://www.cs.mcgill.ca/~wlh/grl_book/) (2020): một cuốn sách ngắn về embedding nút, GNN, lý thuyết của chúng và các mô hình sinh đồ thị.

<div class="nb-fignote" id="figure-3-numbers" markdown="1">

**Hình 3: toàn bộ số đo.** Câu lạc bộ karate của Zachary.

(b) Hai đầu ra của một GCN ba lớp với trọng số ngẫu nhiên (khởi tạo Glorot, tanh) và đầu vào one-hot. Một đường thẳng tách hai phe đúng 97% thành viên với seed này và 91% (trung vị) trên 200 seed, so với 59% cho các điểm ngẫu nhiên; riêng cấu trúc đồ thị đã làm được điều này.

(c) Over-smoothing: các hàng của Âᵏ (k bước lan truyền áp dụng lên đầu vào one-hot) so sánh bằng độ tương đồng cosine. Vài bước làm các thành viên cùng phe giống nhau hơn các thành viên khác phe; khoảng cách lớn nhất ở k = 3, và đến k ≈ 30 mọi thành viên trông như nhau.

</div>
