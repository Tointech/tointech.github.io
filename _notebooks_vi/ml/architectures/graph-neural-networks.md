---
title: Graph Neural Networks
subtitle: "Mạng nơ-ron đồ thị"
updated: 2027-01-01
order: 9
tags: [architectures, graphs]
aliases: [GNN, Graph Convolutional Network, GCN, Message Passing]
---

> **Vì sao quan trọng?** Phần lớn dữ liệu trên đời là một tập các đối tượng cùng các quan hệ giữa chúng: người và tình bạn, nguyên tử và liên kết hóa học, bài báo và trích dẫn, người dùng và món hàng họ mua, con đường và giao lộ. Dữ liệu như vậy không có lưới và không có thứ tự tự nhiên, nên cả MLP lẫn CNN đều không hợp. Mạng nơ-ron đồ thị (GNN) học trực tiếp trên nó bằng cách cho mỗi nút lặp đi lặp lại việc thu thập thông điệp từ các láng giềng. Cũng ý tưởng ấy, áp dụng cho một đồ thị trong đó mọi token nối với mọi token khác, chính là self-attention.

**Cần biết trước:** [[Neural Networks]] · [[Matrices]] · [[Convolutional Neural Networks]] · [[Attention]] · [[Embeddings]]<br>**Đọc tiếp:** [[Transformer]] · [[Semi-Supervised Learning]] · [[Contrastive Learning]]
{: .nb-path}

## Đồ thị như một loại dữ liệu {#graphs-as-data}

Một **đồ thị** $$G = (V, E)$$ gồm một tập $$n$$ **nút** (node) $$V$$ và một tập **cạnh** (edge) $$E$$, mỗi cạnh nối hai nút. Trong học máy, mỗi nút $$i$$ còn mang một **vector đặc trưng** $$x_i \in \mathbb{R}^d$$: các từ của một bài báo, nguyên tố và điện tích của một nguyên tử, tuổi và sở thích của một người dùng. Xếp chúng thành các hàng ta được ma trận đặc trưng $$X \in \mathbb{R}^{n \times d}$$. Cạnh cũng có thể mang đặc trưng (loại liên kết, khoảng cách, ngày trích dẫn), và có thể có hướng (A theo dõi B) hoặc vô hướng (A và B là bạn).

Cấu trúc được lưu trong **ma trận kề** (adjacency matrix) $$A \in \{0, 1\}^{n \times n}$$, với $$A_{ij} = 1$$ nếu có cạnh giữa $$i$$ và $$j$$ ([[Matrices]]). Với đồ thị vô hướng, $$A$$ đối xứng. **Bậc** (degree) $$d_i = \sum_j A_{ij}$$ đếm số láng giềng của $$i$$, và $$N(i)$$ ký hiệu tập các láng giềng đó. Ví dụ xuyên suốt bài này có bốn nút, nút 2 nối với ba nút còn lại:

$$
A = \begin{pmatrix} 0 & 1 & 0 & 0 \\ 1 & 0 & 1 & 1 \\ 0 & 1 & 0 & 0 \\ 0 & 1 & 0 & 0 \end{pmatrix}, \qquad d = (1, 3, 1, 1) .
$$

Đồ thị thực tế rất **thưa** (mỗi người dùng có vài trăm bạn, không phải một tỷ), nên trong thực tế đồ thị được lưu dưới dạng danh sách cạnh, không bao giờ là một ma trận $$n \times n$$ dày đặc; ma trận chỉ là cách viết cho phần toán.

## Vì sao MLP hay CNN không hợp {#why-an-mlp-or-a-cnn-does-not-fit}

Có ba điều khiến đồ thị khó xử lý với các mạng ta đã gặp.

**Không có thứ tự chuẩn.** Cách đánh số các nút là tùy ý. Đánh số lại bằng một ma trận hoán vị $$P$$ thì cùng một đồ thị được mô tả bởi $$PX$$ và $$PAP^\top$$. Một mô hình đưa $$A$$ đã trải phẳng vào một MLP sẽ cho kết quả khác nhau với $$n!$$ cách đánh số của cùng một đồ thị. Điều ta muốn là:

- với đầu ra cho từng nút $$H = f(X, A)$$, tính **đẳng biến hoán vị** (permutation equivariance): $$f(PX, PAP^\top) = P f(X, A)$$. Đánh số lại đầu vào thì đầu ra được đánh số lại theo đúng cách đó, ngoài ra không gì thay đổi;
- với một đầu ra cho cả đồ thị, tính **bất biến hoán vị** (permutation invariance): $$g(PX, PAP^\top) = g(X, A)$$.

**Kích thước và bậc thay đổi.** Đồ thị này có 30 nút, đồ thị sau có 3,000, và trong cùng một đồ thị có nút có 2 láng giềng, có nút có 500. Một lớp đầu vào kích thước cố định không nhận được những thứ như vậy.

**Không có hình dạng lân cận cố định.** Một phép [[Convolutional Neural Networks|tích chập]] hoạt động được vì mọi pixel có cùng một vùng lân cận (một láng giềng phía trên, một bên trái, v.v.), mỗi vị trí có trọng số riêng trong kernel. Láng giềng của một nút không có "phía trên" hay "bên trái"; chúng là một tập không thứ tự với kích thước thay đổi. Vì vậy GNN đối xử với mọi láng giềng như nhau, hoặc đánh trọng số cho chúng bằng một đại lượng tính từ đặc trưng của chúng.

Cách khắc phục cho cả ba là một. Xử lý mọi nút bằng cùng một mạng nhỏ, và gộp thông tin từ láng giềng bằng một hàm không quan tâm đến thứ tự, như tổng, trung bình hay giá trị lớn nhất. Không bước nào phụ thuộc vào cách đánh số, và cả hai đều chạy được với mọi kích thước và mọi bậc.

## Truyền thông điệp {#message-passing}

Một **lớp truyền thông điệp** (message-passing layer) cập nhật vector $$h_i$$ của mọi nút theo hai bước (Gilmer và cộng sự, 2017):

$$
m_i = \bigoplus_{j \in N(i)} \phi\big(h_i, h_j, e_{ij}\big), \qquad h_i' = \psi\big(h_i, m_i\big) .
$$

1. **Tổng hợp** (aggregate). Mỗi láng giềng $$j$$ gửi một thông điệp $$\phi(h_i, h_j, e_{ij})$$, có thể phụ thuộc vào cả hai đầu mút và vào đặc trưng $$e_{ij}$$ của cạnh, và các thông điệp được gộp lại bằng một phép toán $$\bigoplus$$ không phụ thuộc thứ tự (tổng, trung bình hoặc max).
2. **Cập nhật** (update). Nút kết hợp vector của chính nó với thông điệp đã tổng hợp, $$h_i' = \psi(h_i, m_i)$$, trong đó $$\psi$$ là một mạng nơ-ron nhỏ.

Các hàm $$\phi$$ và $$\psi$$ được mọi nút dùng chung, như một kernel tích chập được mọi pixel dùng chung, nên số tham số không phụ thuộc vào kích thước đồ thị. Lớp này đẳng biến hoán vị: đánh số lại các nút chỉ đánh số lại các $$h_i'$$.

Xếp chồng nhiều lớp mở rộng phạm vi mỗi nút nhìn thấy. Sau một lớp, $$h_i$$ phụ thuộc vào các láng giềng; sau hai lớp, vào láng giềng của láng giềng; sau $$L$$ lớp, vào mọi thứ trong phạm vi $$L$$ bước nhảy. Đây là phiên bản đồ thị của vùng tiếp nhận (receptive field) trong CNN. Các vector đầu ra $$h_i$$ là **[[Embeddings|embedding]] của nút**: các vector học được, tóm tắt một nút cùng với vùng xung quanh nó.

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
<figcaption>Hình 1. Một lớp GCN trên ví dụ xuyên suốt. (a) Bốn nút, mỗi nút có hai đặc trưng. (b) Nút 2 thu thập vector của các láng giềng và của chính nó (vòng tự nối). Mỗi thông điệp được nhân với 1/√(d̃₂ d̃ⱼ), trong đó d̃ đếm số láng giềng cộng thêm chính nút đó: 1/√8 ≈ 0.35 từ mỗi lá và 1/4 từ chính nó. (c) Tổng có trọng số được đưa qua một ma trận trọng số dùng chung W và một ReLU. Mọi nút khác làm điều tương tự cùng lúc, với cùng W.</figcaption>
</figure>

## Graph Convolutional Network {#graph-convolutional-networks}

**Graph convolutional network** (GCN, mạng tích chập đồ thị) của Kipf và Welling (2017) là cách chọn $$\phi$$ và $$\psi$$ đơn giản nhất được dùng rộng rãi. Mỗi nút cộng vector của chính nó với vector của các láng giềng, mỗi vector được nhân với một hệ số, rồi nhân tổng đó với một ma trận trọng số học được và áp dụng một hàm phi tuyến $$\sigma$$ như ReLU:

$$
h_i' = \sigma\Big( \sum_{j \in N(i) \cup \{i\}} \frac{1}{\sqrt{\tilde d_i \, \tilde d_j}} \; W^\top h_j \Big) .
$$

Ở đây $$\tilde d_i = d_i + 1$$ đếm số láng giềng của $$i$$ cộng với chính nút đó. Mỗi thành phần đều có lý do.

- **Ma trận trọng số $$W$$** là một lớp tuyến tính bình thường, giống nhau cho mọi nút.
- **Chính nút đó cũng nằm trong tổng** (một *vòng tự nối*, self-loop). Không có nó, $$h_i'$$ chỉ phụ thuộc vào các láng giềng.
- **Hệ số chuẩn hóa** ngăn độ lớn của tổng phụ thuộc vào bậc. Không có nó, một nút có 500 láng giềng sẽ cộng khoảng 500 vector còn một nút có 2 láng giềng chỉ cộng khoảng 2. Xếp chồng nhiều lớp sẽ làm các nút bậc cao bùng nổ.
- **Hệ số này còn dùng bậc của nút gửi, $$\tilde d_j$$**, nên thông điệp từ một nút trung tâm (hub, nút có rất nhiều liên kết) có trọng lượng nhỏ hơn. Với một nút có $$\tilde d_i = 2$$, một láng giềng có $$\tilde d_j = 2$$ gửi với trọng số $$1/\sqrt{4} = 0.5$$, còn một hub có $$\tilde d_j = 500$$ gửi với trọng số $$1/\sqrt{1000} \approx 0.03$$. Hub nối với tất cả mọi người, nên việc có liên kết với nó nói lên rất ít.

**Dưới dạng ma trận**, một lớp cập nhật mọi nút cùng lúc:

$$
H^{(l+1)} = \sigma\big(\hat A \, H^{(l)} \, W^{(l)}\big), \qquad \hat A = \tilde D^{-1/2} \tilde A \tilde D^{-1/2}, \qquad \tilde A = A + I ,
$$

trong đó $$H^{(0)} = X$$ và $$W^{(l)}$$ là ma trận trọng số của lớp $$l$$. Cộng $$I$$ vào $$A$$ là thêm các vòng tự nối. $$\tilde D$$ là ma trận đường chéo chứa các bậc $$\tilde d_i$$, và nhân với $$\tilde D^{-1/2}$$ ở cả hai phía là chia phần tử $$(i, j)$$ cho $$\sqrt{\tilde d_i \tilde d_j}$$. Khi đó nhân với $$\hat A$$ trộn hàng của mỗi nút với hàng của các láng giềng, bằng một phép nhân ma trận thưa.

Cách khác là **chuẩn hóa theo bước đi ngẫu nhiên** (random-walk normalization) $$\tilde D^{-1} \tilde A$$, chia mỗi hàng cho bậc của nó, nên mỗi nút lấy trung bình đơn giản của chính nó và các láng giềng. Dạng đối xứng giữ cho $$\hat A$$ đối xứng, với các trị riêng nằm trong $$(-1, 1]$$ ([[Eigenvalues and Eigenvectors]]); tổng mỗi hàng của nó không đúng bằng 1.

Cái tên "tích chập" đến từ cách bài báo suy ra công thức: một xấp xỉ bậc nhất của một bộ lọc phổ (spectral filter) xây dựng trên các vector riêng của **ma trận Laplace của đồ thị** (graph Laplacian) $$L = I - D^{-1/2} A D^{-1/2}$$, thứ đóng vai trò các tần số Fourier trên đồ thị, cộng thêm các vòng tự nối ("renormalization trick"). Một lớp tốn $$O(\lvert E \rvert \, d)$$ cho phép nhân thưa cộng $$O(n\, d\, d')$$ cho trọng số: tuyến tính theo số cạnh.

### Tính tay một lớp GCN {#one-gcn-layer-by-hand}

Lấy đồ thị của Hình 1. Tính cả vòng tự nối, bậc là $$\tilde d = (2, 4, 2, 2)$$, nên các phần tử của $$\hat A$$ là $$1/\sqrt{2 \cdot 2} = 1/2$$ trên đường chéo ứng với các lá, $$1/\sqrt{4 \cdot 4} = 1/4$$ cho nút 2 với chính nó, và $$1/\sqrt{2 \cdot 4} = 1/\sqrt 8 \approx 0.354$$ trên mọi cạnh:

$$
\hat A = \begin{pmatrix} 1/2 & 1/\sqrt8 & 0 & 0 \\ 1/\sqrt8 & 1/4 & 1/\sqrt8 & 1/\sqrt8 \\ 0 & 1/\sqrt8 & 1/2 & 0 \\ 0 & 1/\sqrt8 & 0 & 1/2 \end{pmatrix}, \qquad X = \begin{pmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \\ 2 & 0 \end{pmatrix} .
$$

**Tổng hợp.** Hàng 2 của $$\hat A X$$ là $$\tfrac{1}{\sqrt8}(1, 0) + \tfrac14 (0, 1) + \tfrac{1}{\sqrt8}(1, 1) + \tfrac{1}{\sqrt8}(2, 0) = \big(\tfrac{4}{\sqrt8},\ \tfrac14 + \tfrac{1}{\sqrt8}\big) = (1.414,\ 0.604)$$. Nút 1 nhận $$\tfrac12 (1, 0) + \tfrac{1}{\sqrt8}(0, 1) = (0.5,\ 0.354)$$; tương tự nút 3 nhận $$(0.5,\ 0.854)$$ và nút 4 nhận $$(1.0,\ 0.354)$$.

**Cập nhật.** Với $$W = (1, -1)^\top$$, $$\hat A X W = (0.146,\ 0.811,\ -0.354,\ 0.646)$$, và ReLU cho $$H^{(1)} = (0.146,\ 0.811,\ 0,\ 0.646)$$.

Có hai điều đáng chú ý. Kết quả tổng hợp của hub, $$(1.414, 0.604)$$, lớn hơn trung bình đơn giản của bốn đầu vào, $$(1.0, 0.5)$$, vì hàng 2 của $$\hat A$$ có tổng $$\tfrac14 + 3/\sqrt8 = 1.31$$, không phải 1. Và nút 1 cho đặc trưng của chính nó trọng số 0.5 nhưng của hub chỉ 0.354: thông điệp từ các nút có nhiều liên kết bị giảm giá trị.

### GCN trong thực tế {#gcn-in-practice}

Kipf và Welling dùng GCN cho bài toán **phân loại nút bán giám sát** ([[Semi-Supervised Learning]]): trong đồ thị trích dẫn Cora (2,708 bài báo, 5,429 liên kết trích dẫn, 7 chủ đề, đặc trưng dạng bag-of-words), chỉ 20 bài mỗi chủ đề, tổng cộng 140 bài, có nhãn. Một GCN hai lớp, $$\mathrm{softmax}\big(\hat A \,\mathrm{ReLU}(\hat A X W^{(0)})\, W^{(1)}\big)$$ với 16 đơn vị ẩn, được huấn luyện bằng cross-entropy chỉ trên 140 nút có nhãn, vậy mà phân loại đúng 81.5% trong 1,000 bài báo test được giữ riêng. Các nút không nhãn vẫn có ích: đặc trưng của chúng chảy qua $$\hat A$$ vào biểu diễn của các nút có nhãn, và nhãn trên thực tế được lan dọc theo các cạnh. Hình 2 cho thấy mô hình và các biểu diễn ẩn của nó.

<figure class="nb-fig">
<img src="/assets/img/notebook/graph-neural-networks-gcn.png" alt="Hai khung. a: một đồ thị bốn nút X1 đến X4 ở lớp đầu vào với C kênh, nối qua các lớp ẩn tới cùng đồ thị ở lớp đầu ra với F bản đồ đặc trưng, các nút Z1 đến Z4; Z1 và Z4 nối bằng mũi tên nét đứt với các nhãn Y1 và Y4. b: biểu đồ phân tán vài nghìn điểm với bảy màu, phần lớn tạo thành các cụm tách biệt." width="680" loading="lazy">
<figcaption>Hình 2. (a) Một GCN nhiều lớp cho học bán giám sát: mỗi lớp giữ nguyên đồ thị (các cạnh màu đen) và biến C kênh đầu vào của mỗi nút thành F kênh đầu ra; hàm mất mát chỉ dùng nhãn Y của một vài nút. (b) Bản đồ t-SNE của các vector lớp ẩn của một GCN hai lớp huấn luyện trên Cora với 5% nhãn, tô màu theo chủ đề: các bài báo cùng chủ đề nằm gần nhau.
<span class="nb-credit">Nguồn: Kipf và Welling, <a href="https://arxiv.org/abs/1609.02907">Semi-Supervised Classification with Graph Convolutional Networks</a>, ICLR 2017, Fig. 1.</span></figcaption>
</figure>

Ngay cả khi chưa huấn luyện, riêng việc lan truyền đã mang rất nhiều thông tin. Hình 3 áp dụng một GCN ba lớp với trọng số *ngẫu nhiên* lên câu lạc bộ karate của Zachary, một mạng xã hội kinh điển gồm 34 thành viên được ghi lại ngay trước khi câu lạc bộ tách làm hai, với các vector one-hot làm đặc trưng đầu vào (mỗi nút chỉ biết danh tính của chính nó). Hai đầu ra đã đặt hai phe tương lai về hai phía đối diện; thứ duy nhất mô hình dùng là đồ thị tình bạn.

## GraphSAGE {#graphsage}

GCN, như cách dùng ban đầu, huấn luyện trên một đồ thị cố định với đầy đủ các nút, và phép nhân đầy đủ với $$\hat A$$ chạm đến mọi nút ở mọi bước. Có hai nhu cầu đòi hỏi vượt ra ngoài điều này: đồ thị quá lớn để nằm trong bộ nhớ, và các nút xuất hiện sau khi huấn luyện (một người dùng mới, một bài báo mới). **GraphSAGE** (Hamilton, Ying và Leskovec, 2017) giải quyết cả hai:

$$
h_i' = \sigma\Big( W \big[\, h_i \;\Vert\; \mathrm{AGG}\{h_j : j \in S(i)\} \,\big] \Big) .
$$

- Vector của chính nút và kết quả tổng hợp từ các láng giềng được **nối lại** ($$\Vert$$) chứ không cộng, nên lớp có thể đối xử khác nhau với "tôi" và "vùng lân cận của tôi".
- $$\mathrm{AGG}$$ có thể là trung bình, max theo từng phần tử sau một MLP nhỏ ("pooling"), hoặc thậm chí một LSTM chạy qua các láng giềng theo thứ tự ngẫu nhiên.
- $$S(i)$$ là một **mẫu ngẫu nhiên kích thước cố định** trong số các láng giềng (bài báo dùng 25 ở bước nhảy thứ nhất và 10 ở bước thứ hai). Khi đó khối lượng tính toán cho mỗi nút bị chặn dù bậc lớn đến đâu, và huấn luyện chạy trên các mini-batch gồm các nút cùng vùng lân cận đã lấy mẫu của chúng, như mọi quá trình huấn luyện bằng [[Stochastic Gradient Descent|SGD]] khác.

Vì thứ được học là một hàm của đặc trưng và vùng lân cận, chứ không phải một vector cho mỗi nút, mô hình đã huấn luyện có thể tạo embedding cho các nút, hoặc cả đồ thị, mà nó chưa từng thấy. Cách học này gọi là **quy nạp** (inductive), đối lập với bối cảnh **truyền dẫn** (transductive), trong đó mọi nút test đều có mặt lúc huấn luyện.

## Graph attention network {#graph-attention-networks}

Trong GCN, trọng số của một láng giềng bị cố định bởi bậc. **Graph attention network** (GAT, Veličković và cộng sự, 2018) thay vào đó học trọng số này từ đặc trưng, bằng cơ chế [[Attention]]. Nhờ vậy một láng giềng không liên quan đến nút $$i$$ (một liên kết nhiễu) có thể nhận trọng số nhỏ, điều mà GCN không làm được. Một lớp có ba bước.

Thứ nhất, mỗi cạnh nhận một điểm số, tính từ các vector ở hai đầu của nó bằng một vector học được $$a$$:

$$
e_{ij} = \mathrm{LeakyReLU}\big(a^\top [\, W h_i \Vert W h_j \,]\big) .
$$

Ở đây $$\Vert$$ nối hai vector thành một, như trong GraphSAGE. Thứ hai, một [[Softmax]] trên vùng lân cận của mỗi nút biến các điểm số thành trọng số có tổng bằng 1:

$$
\alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k \in N(i) \cup \{i\}} \exp(e_{ik})} .
$$

Thứ ba, nút lấy trung bình có trọng số của các láng giềng đã biến đổi:

$$
h_i' = \sigma\Big(\sum_{j \in N(i) \cup \{i\}} \alpha_{ij} W h_j\Big) .
$$

Đây chính là attention với điểm số bị giới hạn trên các cạnh: nút $$i$$ chỉ chú ý đến các láng giềng của nó. Như trong Transformer, nhiều head chạy song song và đầu ra của chúng được nối lại.

**GATv2.** Attention này yếu hơn vẻ ngoài của nó: mọi nút đều xếp hạng các láng giềng theo cùng một thứ tự. Để thấy vì sao, hãy tách $$a = [a_1 \Vert a_2]$$, khi đó điểm số là $$\mathrm{LeakyReLU}(a_1^\top W h_i + a_2^\top W h_j)$$. Số hạng thứ nhất thuộc về nút $$i$$, số hạng thứ hai thuộc về láng giềng $$j$$. Giả sử láng giềng 3 đóng góp 1 còn láng giềng 4 đóng góp 0.5:

- Một nút có số hạng riêng là 2 so $$2 + 1$$ với $$2 + 0.5$$, và ưu tiên láng giềng 3.
- Một nút có số hạng riêng là −1 so $$-1 + 1$$ với $$-1 + 0.5$$, và cũng ưu tiên láng giềng 3.

Số hạng riêng của nút làm mọi điểm số của nó dịch đi cùng một lượng, và LeakyReLU là hàm tăng, nên thứ tự không bao giờ đổi. GATv2 (Brody, Alon và Yahav, 2021) áp dụng $$a$$ sau hàm phi tuyến, $$e_{ij} = a^\top \mathrm{LeakyReLU}\big(W [\, h_i \Vert h_j \,]\big)$$, nên thứ hạng có thể phụ thuộc vào $$i$$. Chi phí gần như không đổi, còn kết quả thì tốt hơn GAT trên các benchmark của bài báo, nên đây là lựa chọn mặc định tốt hơn.

**Chọn hàm tổng hợp nào?** Lựa chọn này giới hạn những gì một GNN phân biệt được. Trung bình không phân biệt được một nút có một láng giềng loại $$x$$ với một nút có ba láng giềng loại $$x$$; max cũng không. Tổng thì phân biệt được. Xu và cộng sự (2019) chứng minh rằng GNN truyền thông điệp phân biệt được nhiều nhất là những đồ thị mà phép kiểm tra đẳng cấu Weisfeiler–Lehman cổ điển phân biệt được, và rằng một phép tổng theo sau bởi một MLP, $$h_i' = \mathrm{MLP}\big((1 + \epsilon) h_i + \sum_{j \in N(i)} h_j\big)$$ (lớp **GIN**), đạt được giới hạn đó. Tổng hợp bằng trung bình vẫn là lựa chọn đúng khi *tỉ lệ* các loại láng giềng quan trọng hơn số lượng của chúng.

## Bài toán ở mức nút, cạnh và đồ thị {#node-edge-and-graph-tasks}

Các vector nút sau lớp cuối cùng phục vụ ba loại bài toán.

- **Mức nút.** Phân loại hoặc hồi quy mỗi nút từ chính $$h_i$$ của nó: chủ đề của một bài báo, một tài khoản có phải giả mạo không, lưu lượng xe tại một giao lộ. Một lớp tuyến tính và một softmax trên $$h_i$$, huấn luyện bằng cross-entropy trên các nút có nhãn.
- **Mức cạnh.** Dự đoán một cạnh có tồn tại không hoặc thuộc loại nào, từ hai đầu mút: $$\hat p_{ij} = \mathrm{sigmoid}(h_i^\top h_j)$$ hoặc một MLP trên $$[h_i \Vert h_j]$$. Đây là bài toán **dự đoán liên kết** (link prediction), dùng để gợi ý bạn bè hoặc sản phẩm và để hoàn thiện đồ thị tri thức. Huấn luyện cần các ví dụ âm, tức các cặp không có cạnh, lấy mẫu ngẫu nhiên.
- **Mức đồ thị.** Dự đoán một tính chất của cả đồ thị, như độ tan hay độc tính của một phân tử. Một bước **readout** (pooling toàn cục) biến tập các vector nút thành một vector, $$h_G = \sum_i h_i$$, hoặc trung bình, hoặc max, rồi đưa qua một MLP. Vì tổng, trung bình và max không quan tâm thứ tự, dự đoán bất biến hoán vị. Các phương pháp pooling phân cấp làm thô đồ thị theo từng giai đoạn, giống các lớp pooling của CNN.

Một mini-batch gồm nhiều đồ thị nhỏ là một đồ thị lớn không liên thông (một $$A$$ dạng khối đường chéo), với readout riêng cho từng đồ thị.

## Độ sâu và over-smoothing {#depth-and-over-smoothing}

Một CNN hoạt động tốt nhất với hàng chục lớp; một GNN điển hình chỉ dùng hai đến bốn lớp. Lý do là mỗi lớp lấy trung bình một nút với các láng giềng của nó, và lấy trung bình lặp lại sẽ xóa đi khác biệt.

Hãy thử trên đồ thị ở Hình 1, với phép trung bình đơn giản và mỗi nút một số. Bắt đầu từ đặc trưng thứ nhất, $$(1, 0, 1, 2)$$ cho các nút 1 đến 4:

| Bước | Nút 1 | Nút 2 | Nút 3 | Nút 4 |
|---|---|---|---|---|
| 0 | 1 | 0 | 1 | 2 |
| 1 | 0.5 | 1 | 0.5 | 1 |
| 2 | 0.75 | 0.75 | 0.75 | 1 |
| 3 | 0.75 | 0.81 | 0.75 | 0.88 |

Khoảng cách giữa giá trị lớn nhất và nhỏ nhất đi từ 2 xuống 0.5, 0.25 rồi khoảng 0.13. Sau vài bước nữa, cả bốn nút giữ gần như cùng một số. Hiện tượng này gọi là **over-smoothing** (làm mịn quá mức; Li, Han và Wu, 2018).

**Với GCN.** Bỏ qua trọng số và hàm phi tuyến thì $$L$$ lớp tính $$\hat A^L X$$. Khi $$L$$ lớn, điều gì xảy ra là do các trị riêng của $$\hat A$$ quyết định ([[Eigenvalues and Eigenvectors]]). Với một đồ thị liên thông, trị riêng lớn nhất là 1, với vector riêng tỉ lệ với $$(\sqrt{\tilde d_1}, \dots, \sqrt{\tilde d_n})$$, và mọi trị riêng khác có trị tuyệt đối nhỏ hơn 1. Mỗi lần nhân với $$\hat A$$ làm mọi hướng khác co lại, nên khi $$L$$ tăng, $$\hat A^L$$ tiến tới phép chiếu lên đúng vector riêng đó. Vector của mọi nút trở thành cùng một vector nhân với $$\sqrt{\tilde d_i}$$, và các nút không còn phân biệt được.

<figure class="nb-fig">
<img src="/assets/img/notebook/graph-neural-networks-karate.png" alt="Ba khung. a: mạng câu lạc bộ karate, 34 nút và 78 cạnh, tô màu xanh hoặc cam theo phe, hai thủ lĩnh được khoanh tròn; các nút xanh và cam tạo thành hai nhóm nối với nhau lỏng lẻo. b: biểu đồ phân tán hai đầu ra của một GCN ba lớp chưa huấn luyện, các nút cam nằm dọc một đường ở góc trên bên trái và các nút xanh ở góc dưới bên phải; một hộp chữ ghi 97% tách tuyến tính với seed này, trung vị 91% trên 200 seed và 59% với điểm ngẫu nhiên. c: độ tương đồng cosine trung bình giữa các thành viên theo số bước lan truyền k trên thang log từ 1 đến 128; đường cùng câu lạc bộ đi lên từ 0.23 và đường khác câu lạc bộ từ 0.05, khoảng cách tô bóng giữa chúng lớn nhất ở k = 3 và cả hai đạt 1 vào khoảng k = 30." loading="lazy">
<figcaption>Hình 3. Câu lạc bộ karate của Zachary. (a) Đồ thị tình bạn; màu cho biết mỗi thành viên theo phe nào khi câu lạc bộ tách ra, hai vòng tròn đánh dấu hai người đứng đầu có mâu thuẫn. (b) Hai đầu ra của một GCN có trọng số ngẫu nhiên, chưa huấn luyện: một đường thẳng đã tách đúng 97% thành viên. (c) Over-smoothing: sau vài bước lan truyền, thành viên cùng phe trông giống nhau, nhưng đến k ≈ 30 thì ai cũng giống ai. <a href="#figure-3-numbers">Toàn bộ số đo</a>
<span class="nb-credit">Dữ liệu: Zachary (1977), qua networkx. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

Hình 3c đo hiện tượng này trên câu lạc bộ karate. Sau một bước, các thành viên cùng phe có độ tương đồng cosine trung bình 0.23 và các thành viên khác phe 0.05. Sau ba bước, các con số là 0.70 và 0.31, mức tách biệt hữu ích nhất. Đến 16 bước chúng là 0.99 và 0.94, và đến 32 bước cả hai trung bình đều làm tròn thành 1.00 (cặp ít giống nhau nhất ở mức 0.99). Vài vòng làm mịn có ích, vì các láng giềng thường có chung nhãn; quá nhiều vòng sẽ phá hủy tín hiệu.

Các cách khắc phục vay mượn từ CNN sâu: [[Residual Connections|kết nối tắt]] ($$H^{(l+1)} = \sigma(\hat A H^{(l)} W^{(l)}) + H^{(l)}$$, được dùng trong chính các thí nghiệm về độ sâu của bài báo GCN), nối đầu ra của mọi lớp lại với nhau ("jumping knowledge"), các phép chuẩn hóa dành riêng cho đồ thị, và bỏ ngẫu nhiên một số cạnh trong lúc huấn luyện. Một vấn đề liên quan là **over-squashing** (nén quá mức): số nút trong phạm vi $$L$$ bước nhảy có thể tăng theo hàm mũ, và toàn bộ thông tin của chúng phải chen qua các vector kích thước cố định dọc theo vài cạnh.

## Transformer là GNN trên đồ thị đầy đủ {#transformers-are-gnns-on-a-complete-graph}

Hãy so sánh GAT với self-attention của [[Transformer]]. Self-attention tính, cho mỗi token $$i$$, một trung bình có trọng số softmax của các vector value của *tất cả* các token, với trọng số từ tích vô hướng giữa query và key. Đó là một lớp truyền thông điệp trên **đồ thị đầy đủ** (complete graph), trong đó mọi token nối với mọi token kể cả chính nó, với attention dạng tích vô hướng làm trọng số cạnh. Causal mask biến đồ thị đầy đủ thành một đồ thị có hướng, trong đó mỗi token chỉ nhận thông điệp từ các token đứng trước. Và như mọi lớp GNN, self-attention không có thông tin vị trí là đẳng biến hoán vị: xáo trộn các token thì đầu ra bị xáo trộn theo đúng cách đó.

Điều này giải thích một lựa chọn thiết kế của Transformer. Một câu là một chuỗi và một ảnh là một lưới, nhưng đồ thị đầy đủ không có cấu trúc nào cả, nên cấu trúc phải được đưa vào riêng dưới dạng [[Positional Encoding]].

Cách làm tương tự cũng áp dụng được cho đồ thị. **Graph Transformer** chạy attention đầy đủ trên mọi nút của đồ thị, nhờ đó tránh được over-squashing, và đưa đồ thị vào qua positional encoding, chẳng hạn các vector riêng của ma trận Laplace ứng với các trị riêng nhỏ nhất (tổng quát hóa các hàm sin và cos của positional encoding cho chuỗi), hoặc qua các độ lệch attention phụ thuộc vào khoảng cách đường đi ngắn nhất giữa hai nút (Graphormer).

Cái giá phải trả là chi phí. Attention trên đồ thị đầy đủ tốn $$O(n^2)$$ mỗi lớp, ổn với một câu 512 token nhưng bất khả thi với một đồ thị một tỷ nút. Truyền thông điệp trên các cạnh cho sẵn tốn $$O(\lvert E \rvert)$$. GNN giữ các cạnh như một ràng buộc cứng; Transformer tự học cạnh nào quan trọng.

## Trong thực tế {#in-practice}

- **Thư viện.** PyTorch Geometric và DGL lưu đồ thị dưới dạng chỉ số cạnh (một mảng $$2 \times \lvert E \rvert$$) và tổng hợp bằng scatter-add: mỗi cạnh một thông điệp, cộng vào nút đích của nó. PyTorch Geometric là thư viện đang được phát triển tích cực; DGL không có bản phát hành mới nào từ sau năm 2024.
- **Bắt đầu từ baseline.** Một MLP chỉ dùng đặc trưng nút, và lan truyền nhãn (label propagation: lan các nhãn đã biết dọc theo cạnh, không học gì), đều rẻ và đôi khi khó vượt qua. Nếu GNN không thắng được cả hai, thì đồ thị không giúp ích theo cách bạn đang dùng nó.
- **Tính đồng loại (homophily).** Lấy trung bình kiểu GCN giả định rằng các nút nối với nhau thường giống nhau. Trên các đồ thị **dị loại** (heterophilous), nơi các liên kết nối những loại nút khác nhau (người mua và người bán), lấy trung bình làm nhòe chính thông tin cần dùng; các mô hình giữ riêng bản thân nút và láng giềng (như phép nối của GraphSAGE), hoặc một MLP đơn giản, có thể làm tốt hơn.
- **Chia dữ liệu.** Trong phân loại nút truyền dẫn, các nút test và cạnh của chúng đều nhìn thấy được lúc huấn luyện, chỉ nhãn bị giấu; hãy nói rõ bạn dùng bối cảnh nào. Với dự đoán liên kết, hãy bỏ các cạnh test khỏi đồ thị dùng để truyền thông điệp, nếu không mô hình đã được cho biết đáp án.
- **Quy mô.** Đồ thị nhỏ được huấn luyện full-batch. Đồ thị lớn cần lấy mẫu láng giềng, huấn luyện trên các đồ thị con, hoặc tính trước $$\hat A^k X$$ một lần rồi huấn luyện một MLP trên đó, cách này hiệu quả bất ngờ trên các đồ thị đồng loại.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Hai nút nối với nhau có 3 và 5 láng giềng. GCN cho thông điệp trên cạnh giữa chúng trọng số bao nhiêu?</summary>

Tính cả vòng tự nối, bậc là $$\tilde d = 4$$ và $$6$$, nên trọng số là $$1/\sqrt{4 \cdot 6} = 1/\sqrt{24} \approx 0.204$$, như nhau theo cả hai chiều vì $$\hat A$$ đối xứng.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một GCN hai lớp dự đoán nhãn của nút $$v$$. Những nút nào có thể ảnh hưởng đến dự đoán, và sao không dùng luôn 30 lớp để nhìn thấy cả đồ thị?</summary>

Chỉ các nút trong phạm vi hai bước nhảy từ $$v$$: mỗi lớp đi xa thêm một bước. Ba mươi lớp lấy trung bình sẽ bị over-smoothing: $$\hat A^{30}$$ gần với giới hạn hạng một của nó, nên mọi vector nút gần như tỉ lệ với cùng một vector và bộ phân loại không còn tách được chúng (Hình 3c đạt độ tương đồng 1.00 sau khoảng 30 bước trên câu lạc bộ karate). Hãy dùng ít lớp, hoặc kết nối tắt và các cách khắc phục khác khi cần tầm xa.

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
