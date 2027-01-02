---
title: Contrastive Learning
subtitle: "Học tương phản"
updated: 2027-01-02
order: 2
tags: [self-supervised, representation-learning]
aliases: [InfoNCE, SimCLR]
parents: [Loss Functions]
---
> **Vì sao quan trọng?** Nhãn rất đắt (một chuyên gia có thể mất vài phút cho mỗi ảnh), còn ảnh chưa gán nhãn thì gần như miễn phí. Contrastive learning (học tương phản) huấn luyện một encoder, tức một mạng biến bức ảnh thành một vector (embedding của nó), mà không cần nhãn nào. Từ mỗi ảnh, ta tạo hai phiên bản được biến đổi ngẫu nhiên, gọi là các **view**. Sau đó huấn luyện encoder sao cho hai view của cùng một ảnh có vector giống nhau, còn view của các ảnh khác nhau có vector khác nhau. Loss làm việc này tên là InfoNCE. Nó chính là loss cross-entropy của một bộ phân loại, áp dụng lên độ tương đồng giữa các vector. Cũng loss này huấn luyện [[CLIP]], mô hình ghép ảnh với chú thích, và nhiều encoder mà các hệ thống tìm kiếm dùng để ghép câu hỏi với văn bản.

**Cần biết trước:** [[Loss Functions]] · [[Cosine Similarity]] · [[Softmax]] · [[Cross-Entropy and KL Divergence]] · [[Embeddings]] · [[Mutual Information]] · [[Vision Transformer]]<br>**Đọc tiếp:** [[CLIP]] · [[Vision-Language Models]] · [[Self-Supervised Learning]] · [[Multiple Instance Learning]] · [[Retrieval-Augmented Generation]] · [[Collective Communication]]
{: .nb-path}

## Mẫu dương và mẫu âm {#positives-and-negatives}
Hãy đưa cho ai đó xem hai bức ảnh: một con chó được cắt sát, và cũng con chó đó nhưng chụp xa hơn, màu sắc bị lệch đi. Họ nói ngay "cùng một con chó", vì họ bỏ qua cách cắt và màu sắc, chỉ nhìn vào điều quan trọng. Contrastive learning biến việc này thành một trò chơi cho mạng nơ-ron. Lấy một batch ảnh và tạo hai view cho mỗi ảnh bằng **augmentation**, tức các phép biến đổi ngẫu nhiên như cắt, lật và đổi màu. Trộn tất cả các view lại. Nhiệm vụ là **với mỗi view, tìm ra view cùng cặp với nó trong số tất cả các view còn lại**. Muốn thắng, encoder phải giữ lại trong vector những gì hai view có chung (hình dạng, kết cấu bề mặt, vật đó là gì) và bỏ đi những gì khác nhau giữa chúng (vị trí cắt chính xác, ám màu).

View cùng cặp đó là **mẫu dương (positive)**. Các view của mọi ảnh khác trong batch là **mẫu âm (negative)**. Ta cần cả hai. Nếu chỉ kéo các mẫu dương lại gần nhau, encoder có thể gán cho mọi ảnh cùng một vector, và mọi cặp đều khớp hoàn hảo trong khi các vector chẳng nói lên điều gì. Lỗi này gọi là **sụp đổ (collapse)**. Việc đẩy các mẫu âm ra xa ngăn điều đó.

## InfoNCE là bài toán phân loại bằng softmax {#infonce-is-softmax-classification}
Hai mạng biến một view $$x$$ thành vector. Encoder $$f$$, chẳng hạn một ResNet (một loại CNN phổ biến) hoặc một [[ViT]], cho ra vector $$h = f(x)$$. Đây là biểu diễn mà ta muốn dùng về sau. Trong lúc huấn luyện, một mạng nhỏ thêm vào $$g$$, tức một MLP gọi là **projection head**, biến nó thành $$z = g(h)$$. Loss so sánh các vector $$z$$. Mục [Công thức của SimCLR](#the-simclr-recipe) giải thích vì sao không so sánh trực tiếp $$h$$.

Hai vector như vậy, $$u$$ và $$v$$, được so sánh bằng cosine similarity, $$\mathrm{sim}(u, v) = u^\top v / (\lVert u \rVert \lVert v \rVert)$$: tích vô hướng chia cho hai độ dài. Nó bằng 1 khi hai vector cùng hướng, 0 khi vuông góc và −1 khi ngược hướng.

**InfoNCE như một bài toán phân loại.** Chọn một view và gọi vector của nó là $$q$$, **mẫu neo (anchor)**, hay query. Các ứng viên của nó gồm vector $$k^+$$ của mẫu dương và các vector $$k_1, \dots, k_K$$ của $$K$$ mẫu âm. Ta hỏi: "trong $$K+1$$ ứng viên này, đâu là mẫu dương?" Đó là một bài toán phân loại có $$K+1$$ lớp. Với mỗi ứng viên $$k$$, tính điểm số $$s_k = \mathrm{sim}(q, k)/\tau$$. Số dương $$\tau$$ (tau) là **nhiệt độ (temperature)**; nó quyết định một chênh lệch về độ tương đồng có ảnh hưởng đến đâu, như trình bày ở [phần dưới](#temperature). [[Softmax]] biến các điểm số thành xác suất, còn [[Cross-Entropy]] là âm logarit của xác suất dành cho lớp đúng, ở đây là mẫu dương:

$$
\mathcal{L}_{\text{InfoNCE}} = -\log \frac{\exp(\mathrm{sim}(q, k^+)/\tau)}{\exp(\mathrm{sim}(q, k^+)/\tau) + \sum_{i=1}^{K} \exp(\mathrm{sim}(q, k_i)/\tau)} .
$$

Huấn luyện thay đổi các độ tương đồng thế nào? Gradient của softmax kết hợp cross-entropy là "xác suất dự đoán trừ xác suất đúng", và vì ta chia các độ tương đồng cho $$\tau$$, gradient cũng được chia cho $$\tau$$:

$$
\frac{\partial \mathcal{L}}{\partial\, \mathrm{sim}(q, k)} = \frac{p_k - \mathbb{1}[k = k^+]}{\tau}, \qquad p_k = \mathrm{softmax}(s)_k .
$$

Ở đây $$p_k$$ là xác suất softmax của ứng viên $$k$$, còn $$\mathbb{1}[k = k^+]$$ bằng 1 với mẫu dương và bằng 0 với mọi mẫu âm. Huấn luyện đi ngược hướng gradient. Với một mẫu âm, gradient là $$p_k/\tau$$, một số dương, nên độ tương đồng của nó với anchor giảm xuống, và xác suất của nó càng lớn thì giảm càng mạnh. Với mẫu dương, gradient là $$(p_{k^+} - 1)/\tau$$, một số âm, nên độ tương đồng của nó tăng lên. Những mẫu âm trông giống anchor nhận xác suất cao nhất, do đó bị đẩy mạnh nhất. Chúng được gọi là **mẫu âm khó (hard negative)**.

## Tính tay một batch ba ảnh {#a-three-image-batch-by-hand}
Lấy ba ảnh chó, mèo và hổ, mỗi ảnh hai view. Giả sử encoder cho các cosine similarity trong bảng $$S$$ dưới đây (các giá trị được tự đặt ra cho ví dụ). Hàng là ba ảnh ở view 1, cột là cùng các ảnh đó ở view 2, đều theo thứ tự chó, mèo, hổ. Vậy số 0.2 ở hàng đầu so view 1 của chó với view 2 của mèo, còn đường chéo chứa các mẫu dương. Với $$\tau = 0.5$$, chia cho $$\tau$$ là nhân đôi mọi phần tử:

$$
S = \begin{pmatrix} 0.9 & 0.2 & 0.1 \\ 0.3 & 0.8 & 0.4 \\ 0.0 & 0.5 & 0.7 \end{pmatrix}, \qquad \tau = 0.5 \;\Rightarrow\; S/\tau = \begin{pmatrix} 1.8 & 0.4 & 0.2 \\ 0.6 & 1.6 & 0.8 \\ 0.0 & 1.0 & 1.4 \end{pmatrix} .
$$

Mỗi hàng là một bài toán phân loại: với view 1 của chó, cột nào trong ba cột là view cùng cặp? (Để đơn giản, mẫu âm ở đây chỉ gồm view 2 của các ảnh khác. Phương pháp SimCLR, mô tả ở phần dưới, còn dùng cả view 1 của chúng.)

1. **Tính hàm mũ của từng phần tử trong $$S/\tau$$ rồi cộng theo hàng.** Với chó, $$e^{1.8} = 6.050$$, $$e^{0.4} = 1.492$$ và $$e^{0.2} = 1.221$$. chó: $$(6.050, 1.492, 1.221)$$, tổng 8.763. mèo: $$(1.822, 4.953, 2.226)$$, tổng 9.001. hổ: $$(1.000, 2.718, 4.055)$$, tổng 7.774.
2. **Softmax: chia mỗi phần tử cho tổng của hàng.** Với mẫu dương của chó, ta có $$6.050/8.763 = 0.690$$. chó: $$(0.690, 0.170, 0.139)$$; mèo: $$(0.202, 0.550, 0.247)$$; hổ: $$(0.129, 0.350, 0.522)$$.
3. **Loss của mỗi hàng** $$= -\log p_{\text{positive}}$$: chó $$-\log 0.690 = 0.371$$, mèo $$-\log 0.550 = 0.597$$, hổ $$-\log 0.522 = 0.651$$ (logarit tự nhiên). Trung bình là $$\mathcal{L} = 0.540$$. Một encoder chỉ biết đoán mò cho mỗi ứng viên trong ba ứng viên xác suất 1/3 và có loss $$-\log \tfrac{1}{3} = \log 3 = 1.099$$, nên loss ở đây bằng khoảng một nửa mức đó.
4. **Gradient của hàng mèo.** Các xác suất dự đoán là $$(0.202, 0.550, 0.247)$$ và các xác suất đúng là $$(0, 1, 0)$$. Trừ đi rồi chia cho 0.5, ta được $$(0.405, -0.899, 0.495)$$. Độ tương đồng mèo–mèo có gradient âm nên được tăng lên. Trong hai mẫu âm, hổ có gradient lớn hơn nên bị đẩy ra mạnh hơn chó: với cosine 0.4 so với 0.3, nó dễ bị nhầm với mèo hơn.

## Nhiệt độ {#temperature}
Cosine nằm giữa −1 và 1, nên hai cosine chênh nhau nhiều nhất là 2. Khi có nhiều ứng viên, softmax cần khoảng cách lớn hơn mới cho một ứng viên xác suất gần 1. Lấy một encoder rất tốt và một anchor có 255 mẫu âm: mẫu dương có cosine 1, còn mọi mẫu âm có cosine 0. Không có nhiệt độ ($$\tau = 1$$), mẫu dương nhận

$$
p^+ = \frac{e^{1}}{e^{1} + 255 \cdot e^{0}} = 0.01 .
$$

Encoder đã tách hoàn hảo view cùng cặp khỏi phần còn lại, vậy mà loss vẫn là $$-\log 0.0105 = 4.55$$. Giờ hãy chia các cosine cho $$\tau = 0.1$$ trước. Các điểm số thành 10 và 0, mẫu dương nhận $$e^{10}/(e^{10} + 255) = 0.99$$, và loss giảm còn 0.01.

**$$\tau$$ nhỏ còn dồn lực đẩy vào các mẫu âm khó nhất.** Nó nới rộng khoảng cách giữa các điểm số, nên phần xác suất không thuộc về mẫu dương gần như dồn hết vào mẫu âm giống nhất. Dùng lại bảng $$S$$ trong ví dụ trên, lần này với $$\tau = 0.1$$. Loss của các hàng chó, mèo và hổ thành $$(0.001, 0.025, 0.128)$$, trung bình 0.051. Phần lớn loss còn lại đến từ hàng hổ, nơi view của mèo có cosine 0.5 so với 0.7 của mẫu dương. Với $$\tau = 1$$, trung bình là 0.776, và ngay cả hàng chó vẫn còn loss 0.666, dù mẫu dương của nó có cosine 0.9 còn các mẫu âm chỉ 0.2 và 0.1.

**Nhỏ quá cũng không tốt.** Với $$\tau$$ rất nhỏ, gần như toàn bộ lực đẩy dồn vào vài mẫu âm giống anchor nhất, mà những mẫu đó có thể thật sự cho thấy cùng một loại vật. SimCLR, phương pháp được mô tả ở phần dưới, so sánh bốn giá trị qua độ chính xác của một bộ phân loại huấn luyện trên biểu diễn thu được: 59.7% với $$\tau = 0.05$$, 64.4% với 0.1, 60.7% với 0.5 và 58.0% với 1. [[CLIP]] không chọn $$\tau$$ bằng tay mà học nó trong lúc huấn luyện.

<figure class="nb-fig">
<div class="nb-widget" data-widget="contrastive" data-config='{"rows":["dog","cat","tiger"],"cols":["dog","cat","tiger"],"sim":[[0.9,0.2,0.1],[0.3,0.8,0.4],[0.0,0.5,0.7]],"temperature":0.5,"title_rows":"view 1","title_cols":"view 2"}'></div>
<figcaption>Thử xem: ví dụ tính tay ở trên dưới dạng widget. Kéo nhiệt độ từ 0.5 xuống 0.1 và quan sát hàng chó và hàng mèo dồn gần hết xác suất vào cột đúng, trong khi hàng hổ, nơi mèo là một mẫu âm khó, giữ phần lớn loss.</figcaption>
</figure>

## InfoNCE là cận dưới của thông tin tương hỗ {#infonce-bounds-mutual-information}
Cái tên có hai phần. **NCE** là noise-contrastive estimation, một cách cũ hơn để khớp mô hình: huấn luyện nó phân biệt dữ liệu thật với các mẫu ngẫu nhiên, tức "nhiễu". Ở đây các mẫu âm đóng vai nhiễu. **Info** là thông tin tương hỗ ([[Mutual Information]]), đo xem biết một view thì cho ta biết bao nhiêu về view kia. Loss thấp bảo đảm rằng hai view có chung ít nhất một lượng thông tin nhất định.

Lấy một anchor có 255 mẫu âm. Một encoder chưa biết gì cho cả 256 ứng viên cùng một độ tương đồng, nên mỗi ứng viên nhận xác suất 1/256 và loss là $$\log 256 = 5.55$$. (Khi dùng logarit tự nhiên, đơn vị gọi là nat.) Giả sử huấn luyện đưa loss xuống 2.0. Giờ encoder cho view cùng cặp xác suất điển hình là $$e^{-2.0} = 0.14$$ thay vì $$1/256 = 0.004$$, và điều này chỉ có thể xảy ra nếu hai view mang thông tin chung. Van den Oord và cộng sự, những người giới thiệu InfoNCE năm 2018, đã chỉ ra lượng thông tin tối thiểu đó: ít nhất bằng mức giảm của loss, ở đây là $$5.55 - 2.0 = 3.55$$ nat. Tổng quát, với $$K$$ mẫu âm và $$I(q; k^+)$$ là thông tin tương hỗ giữa anchor và mẫu dương của nó,

$$
I(q; k^+) \ge \log(K+1) - \mathcal{L}_{\text{InfoNCE}} .
$$

Vế phải là một cận dưới: thông tin tương hỗ ít nhất phải lớn bằng chừng đó. Huấn luyện làm giảm loss, nên nâng cận này lên. Loss không thể xuống dưới 0, nên cận không bao giờ vượt quá $$\log(K+1)$$. Với 255 mẫu âm, nó chỉ cho thấy được nhiều nhất 5.55 nat, dù hai view có chung nhiều hơn thế; thêm mẫu âm sẽ nâng giới hạn này.

## Vì sao nhiều mẫu âm lại có ích {#why-more-negatives-help}
Có hai lý do.

**Nhiệm vụ khó hơn và dạy được nhiều hơn.** Batch lớn nhất của SimCLR có $$N = 8192$$ ảnh, cho ra $$2N = 16{,}384$$ view. Một anchor được so với mọi view trừ chính nó, nên nó có 16,383 ứng viên: một mẫu dương và $$K = 2N - 2 = 16{,}382$$ mẫu âm. Để phân biệt view cùng cặp với nhiều view khác đến thế, encoder phải nhận ra những chi tiết nhỏ hơn so với khi chỉ có 256 ứng viên. Loss khi đoán mò, $$\log(K+1)$$, tăng từ 5.55 nat lên 9.70 nat, và giới hạn của cận ở trên cũng tăng theo.

**Mẫu âm khó thì hiếm.** Gradient chủ yếu đến từ những mẫu âm trông giống anchor. Giả sử, chẳng hạn, cứ 1,000 ảnh mới có 1 ảnh dễ bị nhầm với một anchor cho trước. Khi đó trong 255 mẫu âm trung bình chỉ có $$255/1000 \approx 0.26$$ ảnh như vậy, nên phần lớn anchor không có ảnh nào. Trong 16,382 mẫu âm thì có khoảng 16 ảnh. Vì vậy trong batch nhỏ, hầu hết anchor chỉ có mẫu âm dễ. Những mẫu này nhận xác suất gần 0, nên gradient của chúng cũng gần 0 và chúng dạy được rất ít.

Cái giá phải trả là bộ nhớ. Để tính gradient, các kết quả trung gian của encoder phải được giữ lại cho mọi view trong batch. Phương pháp MoCo, mô tả ở [phần dưới](#methods-after-simclr), tránh điều này bằng cách giữ các embedding cũ trong một hàng đợi thay vì dùng batch khổng lồ.

<figure class="nb-fig">
<img src="/assets/img/notebook/contrastive-learning-batch-size.png" alt="Biểu đồ cột nhóm thể hiện độ chính xác top-1 (50 đến 70 phần trăm) theo số epoch huấn luyện từ 100 đến 1000, mỗi nhóm có sáu cột ứng với kích thước batch từ 256 đến 8192. Ở 100 epoch, độ chính xác tăng từ khoảng 57.5 với batch 256 lên khoảng 64.8 với batch 8192; ở 1000 epoch, mọi kích thước batch đều nằm trong khoảng 67 đến 69." width="560" loading="lazy">
<figcaption>Hình 1. Kích thước batch trong SimCLR, với một ResNet-50 được huấn luyện trên ImageNet (1.3 triệu bức ảnh thuộc 1,000 lớp) với batch từ 256 đến 8192 và từ 100 đến 1000 epoch. Để đo chất lượng của biểu diễn, người ta đóng băng encoder rồi huấn luyện một bộ phân loại tuyến tính có nhãn trên đầu ra của nó. Chiều cao của cột là độ chính xác top-1 của bộ phân loại đó, tức tỉ lệ ảnh kiểm tra mà lớp có điểm cao nhất là lớp đúng. Sau 100 epoch, batch 256 đạt khoảng 57.5% và batch 8192 đạt khoảng 64.8%. Khi huấn luyện lâu hơn, khoảng cách thu hẹp lại, vì qua nhiều epoch hơn mỗi ảnh cũng gặp nhiều mẫu âm hơn.
<span class="nb-credit">Nguồn: Chen et al. (2020), <a href="https://arxiv.org/abs/2002.05709">A Simple Framework for Contrastive Learning of Visual Representations</a>, Fig. 9.</span></figcaption>
</figure>

Vì loss khi đoán mò, $$\log(K+1)$$, phụ thuộc vào số mẫu âm, ta không thể so sánh loss của hai lần chạy có kích thước batch khác nhau. Với các nhiệt độ khác nhau cũng vậy, như ví dụ tính tay đã cho thấy. Thay vào đó, hãy so sánh độ chính xác của một bộ phân loại tuyến tính đặt trên encoder đã đóng băng, như trong Hình 1. Phép thử này gọi là **linear probe**.

Một batch lớn thường được chia ra nhiều GPU, và mỗi GPU chỉ tính embedding cho các ảnh của riêng nó. Vì vậy, trước khi tính loss, các GPU trao đổi embedding với nhau để mỗi anchor được so với mẫu âm trên tất cả các GPU. [[Collective Communication]] giải thích cách làm.

## Công thức của SimCLR {#the-simclr-recipe}
SimCLR (2020) là phương pháp hoàn chỉnh đơn giản nhất xây trên loss này.

**NT-Xent** là tên mà nó đặt cho InfoNCE, viết tắt của "normalized temperature-scaled cross-entropy" (cross-entropy chuẩn hóa, chia theo nhiệt độ). Một batch $$N$$ ảnh cho ra $$2N$$ view với các vector $$z_1, \dots, z_{2N}$$. Nếu view $$i$$ và $$j$$ đến từ cùng một ảnh, chúng là một cặp dương, còn $$2N - 2$$ view kia là mẫu âm. Khi view $$i$$ là anchor, loss là $$\ell_{i,j}$$. Trong mẫu số, $$\mathbb{1}[k \ne i]$$ bằng 0 khi $$k = i$$ và bằng 1 trong các trường hợp khác, nên một view không bị so với chính nó. Khi view $$j$$ là anchor, loss là $$\ell_{j,i}$$. Mỗi view làm anchor một lần, nên loss tổng $$\mathcal{L}$$ là trung bình của $$2N$$ số hạng:

$$
\ell_{i,j} = -\log \frac{\exp(\mathrm{sim}(z_i, z_j)/\tau)}{\sum_{k=1}^{2N} \mathbb{1}[k \ne i]\, \exp(\mathrm{sim}(z_i, z_k)/\tau)}, \qquad \mathcal{L} = \frac{1}{2N} \sum_{\text{pairs}} \big(\ell_{i,j} + \ell_{j,i}\big) .
$$

<figure class="nb-fig">
<svg viewBox="0 0 620 220" width="620" role="img" aria-label="SimCLR: một ảnh, hai phép augmentation ngẫu nhiên, encoder f và projection g dùng chung, hai đầu ra được kéo lại gần nhau">
<rect class="fm" x="20" y="90" width="60" height="40"/><text class="t tc" x="50" y="115">x</text>
<line class="ax" x1="80" y1="100" x2="128" y2="55"/><path class="ax" d="M120,56 L128,55 L125,63"/>
<line class="ax" x1="80" y1="120" x2="128" y2="165"/><path class="ax" d="M125,157 L128,165 L120,164"/>
<text class="ts" x="76" y="70">t ~ T</text><text class="ts" x="76" y="160">t′ ~ T</text>
<rect class="cm" x="132" y="35" width="70" height="40"/><text class="t tc" x="167" y="60">view x̃ᵢ</text>
<rect class="cm" x="132" y="145" width="70" height="40"/><text class="t tc" x="167" y="170">view x̃ⱼ</text>
<line class="ax" x1="202" y1="55" x2="234" y2="55"/><path class="ax" d="M227,51 L234,55 L227,59"/>
<line class="ax" x1="202" y1="165" x2="234" y2="165"/><path class="ax" d="M227,161 L234,165 L227,169"/>
<rect class="fm" x="238" y="35" width="70" height="40"/><text class="t tc" x="273" y="60">f (enc.)</text>
<rect class="fm" x="238" y="145" width="70" height="40"/><text class="t tc" x="273" y="170">f (enc.)</text>
<text class="ts tc" x="273" y="113">chung trọng số</text>
<line class="ax" x1="308" y1="55" x2="350" y2="55"/><path class="ax" d="M343,51 L350,55 L343,59"/><text class="ts tc" x="328" y="48">hᵢ</text>
<line class="ax" x1="308" y1="165" x2="350" y2="165"/><path class="ax" d="M343,161 L350,165 L343,169"/><text class="ts tc" x="328" y="158">hⱼ</text>
<rect class="fm" x="354" y="35" width="70" height="40"/><text class="t tc" x="389" y="60">g (head)</text>
<rect class="fm" x="354" y="145" width="70" height="40"/><text class="t tc" x="389" y="170">g (head)</text>
<line class="ax" x1="424" y1="55" x2="456" y2="55"/><path class="ax" d="M449,51 L456,55 L449,59"/>
<line class="ax" x1="424" y1="165" x2="456" y2="165"/><path class="ax" d="M449,161 L456,165 L449,169"/>
<circle class="f1" cx="466" cy="55" r="6"/><text class="t" x="478" y="60">zᵢ</text>
<circle class="f1" cx="466" cy="165" r="6"/><text class="t" x="478" y="170">zⱼ</text>
<line class="c3 thick" x1="466" y1="66" x2="466" y2="154"/>
<path class="c3 thick" d="M461,74 L466,66 L471,74 M461,146 L466,154 L471,146"/>
<text class="ts" x="478" y="104">kéo lại gần</text><text class="ts" x="478" y="119">(cặp dương)</text>
<text class="ts" x="20" y="210">Mọi view khác trong batch là mẫu âm: đẩy zᵢ ra xa 2N − 2 điểm đó.</text>
</svg>
<figcaption>Hình 2. Công thức của SimCLR. T là tập các phép augmentation có thể dùng; t và t′ là hai phép được rút ngẫu nhiên từ đó. Chúng biến ảnh x thành hai view x̃ᵢ và x̃ⱼ. Cả hai view đi qua cùng một encoder f, cho ra hᵢ và hⱼ, rồi qua cùng một projection head g, cho ra zᵢ và zⱼ. Loss kéo zᵢ và zⱼ lại gần nhau và đẩy chúng ra xa mọi view khác trong batch. Sau khi huấn luyện, g bị bỏ đi và h = f(x) là biểu diễn được dùng.</figcaption>
</figure>

Bài báo thấy ba điều quan trọng nhất:

1. **Augmentation mạnh.** SimCLR cắt một phần ngẫu nhiên của ảnh, đổi kích thước và đôi khi lật nó, đổi màu ngẫu nhiên hoặc bỏ hẳn màu, rồi làm mờ kết quả. Cặp quan trọng nhất là *cắt cộng với làm méo màu*. Hai mảnh cắt từ một bức ảnh thường có tỉ lệ các màu gần như nhau, nên nếu không làm méo màu, encoder có thể tìm ra view cùng cặp chỉ bằng cách so màu, mà không học được hình dạng nào.
2. **Projection head.** Loss được áp lên $$z$$, nhưng $$h$$, vector đứng trước head, mới là biểu diễn tốt hơn: trong bài báo, linear probe trên $$h$$ chính xác hơn linear probe trên $$z$$ hơn 10 điểm phần trăm. Loss càng thấp khi $$z$$ càng ít thay đổi dưới các phép augmentation, nên $$z$$ mất bớt thông tin, chẳng hạn về màu sắc hay hướng, mà tác vụ sau này có thể cần. Vì vậy hãy dùng $$h$$ cho các tác vụ khác, và bỏ head đi.
3. **Nhiều mẫu âm.** Các batch có tới 8192 ảnh.

<figure class="nb-fig">
<img src="/assets/img/notebook/contrastive-learning-augmentations.jpg" alt="Mười phiên bản của một bức ảnh chú chó trên bãi cỏ: (a) ảnh gốc, (b) cắt và đổi kích thước, (c) cắt, đổi kích thước và lật, (d) bỏ màu thành ảnh xám, (e) nhiễu màu, (f) xoay, (g) cutout bằng một ô vuông xám, (h) nhiễu Gauss, (i) làm mờ Gauss, (j) lọc cạnh Sobel." width="640" loading="lazy">
<figcaption>Hình 3. Các phép augmentation được thử cho SimCLR, áp lên cùng một ảnh: cắt, lật, đổi màu, xoay, cutout (che một ô vuông), thêm nhiễu, làm mờ và một bộ lọc chỉ giữ lại các cạnh. Hai view của một cặp dương được tạo ra bằng những biến đổi ngẫu nhiên như vậy và phải có vector giống nhau. Vì vậy những gì augmentation làm thay đổi, như vị trí, tỉ lệ hay màu sắc, chính là những gì biểu diễn học cách bỏ qua. Công thức cuối cùng chỉ dùng cắt kèm đổi kích thước và lật, làm méo màu và làm mờ.
<span class="nb-credit">Nguồn: Chen et al. (2020), <a href="https://arxiv.org/abs/2002.05709">A Simple Framework for Contrastive Learning of Visual Representations</a>, Fig. 4. Ảnh gốc của Von.grzanka, CC BY.</span></figcaption>
</figure>

## Lối tắt và mẫu âm giả {#shortcuts-and-false-negatives}
- **Mẫu âm giả (false negative).** Hai ảnh khác nhau của cùng một lớp (hoặc hai khung hình gần như giống hệt nhau trong một video) vẫn bị coi là mẫu âm và bị đẩy ra xa nhau; điều này hay gặp ở dữ liệu có nhiều mẫu trông na ná nhau, như khung hình video, ảnh vệ tinh hay ảnh y khoa.
- **Lối tắt (shortcut).** Nếu có một dấu hiệu không liên quan đến nội dung giúp nhận ra ngay view cùng cặp, mạng sẽ học dấu hiệu đó thay vì nội dung. Một ví dụ là tỉ lệ các màu, một ví dụ khác là watermark của máy ảnh xuất hiện trong cả hai mảnh cắt. Một dấu hiệu khó thấy hơn đến từ batch normalization, phép chỉnh lại thang đo của activation bằng trung bình và độ lệch chuẩn của các ảnh trên cùng một GPU. Hai view của một cặp được xử lý trên cùng một GPU, nên dấu vết của các thống kê chung này có thể cho mạng biết view cùng cặp nằm ở đâu. Vì vậy SimCLR làm méo màu và tính thống kê batch norm trên tất cả các GPU gộp lại.

## Các phương pháp sau SimCLR {#methods-after-simclr}
Các phương pháp về sau thay đổi nguồn lấy mẫu âm, hoặc không cần đến chúng.

**MoCo** giữ embedding của các batch trước trong một hàng đợi (queue) và dùng chúng làm mẫu âm, nên không cần batch khổng lồ (Hình 4).

**BYOL và DINO** hoàn toàn không dùng mẫu âm. Chúng có hai mạng cùng kiến trúc. **Student** (mạng trò) được huấn luyện để cho đầu ra ở một view giống với đầu ra mà **teacher** (mạng thầy) cho ở view kia. Teacher không được huấn luyện bằng gradient; trọng số của nó là trung bình trượt của các trọng số trước đây của student, nên nó thay đổi chậm. Không có mẫu âm thì phải có thứ khác ngăn sụp đổ, và chỉ riêng teacher thay đổi chậm là chưa đủ. BYOL thêm vào student một mạng nhỏ nữa, gọi là predictor, cố dự đoán đầu ra của teacher. DINO thay đổi đầu ra của teacher theo hai cách: trừ đi đầu ra trung bình (căn giữa, centring), để không một đầu ra nào thắng ở mọi ảnh, và dùng nhiệt độ softmax thấp (làm sắc, sharpening), để đầu ra không trở nên đều nhau. [[Self-Supervised Learning]] giải thích vì sao cách này có tác dụng. DINOv2 (2023) và DINOv3 (2025) tiếp tục hướng của DINO. Ngày nay chúng là những lựa chọn phổ biến khi cần dùng ngay một encoder ảnh có sẵn mà không huấn luyện thêm.

<figure class="nb-fig">
<img src="/assets/img/notebook/contrastive-learning-moco.svg" alt="Sơ đồ: x-query đi qua một encoder để thành q; các key x0, x1, x2 và nhiều key khác đi qua một momentum encoder để thành k0, k1, k2 được giữ trong một hàng đợi; q và các key gặp nhau ở một phép tính độ tương đồng đưa vào contrastive loss." width="320" loading="lazy">
<figcaption>Hình 4. MoCo. Query, một view của một ảnh, đi qua encoder đang được huấn luyện. Các ứng viên được so với nó gọi là key: mẫu dương cùng cặp và rất nhiều mẫu âm. Chúng đến từ một encoder thứ hai, gọi là momentum encoder. Nó không nhận gradient, và trọng số của nó là trung bình trượt thay đổi chậm của trọng số encoder thứ nhất. Các key được giữ trong một hàng đợi trải dài qua nhiều batch trước đó, cho ta nhiều mẫu âm mà không cần batch khổng lồ. Vì encoder thứ hai thay đổi chậm, các key tính từ vài batch trước vẫn so sánh được với các key mới.
<span class="nb-credit">Nguồn: He et al. (2019), <a href="https://arxiv.org/abs/1911.05722">Momentum Contrast for Unsupervised Visual Representation Learning</a>, Fig. 1.</span></figcaption>
</figure>

## Encoder contrastive ở các bài sau {#contrastive-encoders-in-later-chapters}
- [[CLIP]] dùng InfoNCE với hai "view" là một bức ảnh và chú thích của nó. Nó áp dụng loss hai lần: tìm chú thích cho mỗi ảnh, và tìm ảnh cho mỗi chú thích.
- [[Vision-Language Models]], tức các mô hình ngôn ngữ nhận cả ảnh làm đầu vào, thường bắt đầu từ một encoder ảnh được huấn luyện theo cách này.
- [[Multiple Instance Learning]] phân loại cả một tập phần tử cùng lúc, chẳng hạn mọi mảnh cắt ra từ một bức ảnh rất lớn, và cần một embedding cho mỗi mảnh. Ở đó, các encoder được huấn luyện không cần nhãn trên hàng triệu mảnh của cùng loại ảnh, bằng phương pháp contrastive hoặc student–teacher, thường cho kết quả tốt hơn các encoder được huấn luyện trên ảnh đời thường của ImageNet.
- [[Retrieval-Augmented Generation]] cho phép một mô hình ngôn ngữ tra cứu văn bản trước khi trả lời. Nhiều encoder tìm kiếm của nó được huấn luyện bằng loss này: một câu hỏi và một đoạn văn trả lời được nó là cặp dương, còn các đoạn văn khác trong batch là mẫu âm.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một anchor có cosine 0.8 với mẫu dương của nó, và 0.4, 0.0 với hai mẫu âm. Với $$\tau = 0.5$$, loss InfoNCE của nó bằng bao nhiêu, và mẫu âm nào bị đẩy mạnh hơn?</summary>

Chia các cosine cho 0.5, ta được các điểm số $$(1.6, 0.8, 0.0)$$. Hàm mũ của chúng cộng lại là $$4.953 + 2.226 + 1.000 = 8.179$$. Vậy $$p^+ = 4.953/8.179 = 0.606$$ và $$\mathcal{L} = -\log 0.606 = 0.50$$. Hai mẫu âm nhận xác suất $$2.226/8.179 = 0.272$$ và $$1/8.179 = 0.122$$. Gradient của chúng là các xác suất này chia cho $$\tau = 0.5$$, tức $$0.544$$ và $$0.245$$. Vậy mẫu âm có cosine 0.4 bị đẩy mạnh gấp hơn hai lần.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao một phương pháp contrastive không thể chỉ kéo hai view của mỗi ảnh lại gần nhau mà bỏ qua các mẫu âm?</summary>

Vì khi đó encoder có thể ánh xạ mọi ảnh về cùng một điểm: mọi cặp dương đều khớp hoàn hảo, còn biểu diễn thì không mang thông tin gì. Chính các mẫu âm ở mẫu số của InfoNCE giữ các ảnh khác nhau ở xa nhau và giữ cho không gian embedding được trải rộng. Các phương pháp không dùng mẫu âm phải có cơ chế khác để tránh sự sụp đổ này: một teacher thay đổi chậm đi kèm một mạng predictor nhỏ ở phía student (BYOL), hoặc đi kèm việc căn giữa và làm sắc đầu ra của teacher (DINO). Mục [Các phương pháp sau SimCLR](#methods-after-simclr) mô tả chúng.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Lần chạy A, với 255 mẫu âm cho mỗi anchor, kết thúc ở loss 2.0; lần chạy B, với 16,382 mẫu âm, kết thúc ở 3.0. Encoder của A có tốt hơn không?</summary>

Nhìn loss thì không biết được. Loss khi đoán mò, $$\log(K+1)$$, là $$\log 256 = 5.55$$ với A và $$\log 16{,}383 = 9.70$$ với B, nên B đang giải một bài khó hơn. Thay vào đó, hãy so sánh hai encoder bằng linear probe: đóng băng từng encoder, huấn luyện một bộ phân loại tuyến tính trên đầu ra của nó cho một tác vụ có nhãn, rồi so độ chính xác (xem [Vì sao nhiều mẫu âm lại có ích](#why-more-negatives-help)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Sau khi huấn luyện SimCLR, bạn nên đưa vector nào vào bộ phân loại phía sau: đầu ra projection $$z$$ hay đầu ra encoder $$h$$?</summary>

Đầu ra của encoder, $$h = f(x)$$. Loss huấn luyện $$z$$ giữ nguyên khi ảnh bị cắt, lật hay đổi màu. Vì vậy $$z$$ mất đi những thông tin, như màu sắc hay hướng, mà bộ phân loại có thể cần. Projection head $$g$$, phần tạo ra $$z$$, bị bỏ đi sau khi huấn luyện.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn huấn luyện SimCLR chỉ với phép cắt ngẫu nhiên làm augmentation. Encoder dễ tìm ra lối tắt nào?</summary>

Hai mảnh cắt từ cùng một bức ảnh thường có tỉ lệ các màu gần như nhau, nên encoder có thể tìm view cùng cặp bằng cách so màu thay vì học hình dạng và vật thể. Đó là lý do SimCLR luôn kết hợp phép cắt với phép làm méo màu (xem [Lối tắt và mẫu âm giả](#shortcuts-and-false-negatives)).

</details>

## Tìm hiểu thêm {#learn-more}
- [Chen et al., A Simple Framework for Contrastive Learning (SimCLR)](https://arxiv.org/abs/2002.05709): Hình 2 và Mục 2.1 trình bày khung phương pháp và NT-Xent; các thí nghiệm thay đổi lần lượt từng phép augmentation hay projection head cho thấy mỗi phần đóng góp bao nhiêu.
- [Lilian Weng, Lil'Log](https://lilianweng.github.io/posts/2021-05-31-contrastive/): bài "Contrastive Representation Learning" tổng quan các loss (triplet, NCE, InfoNCE) và các phương pháp (SimCLR, MoCo, BYOL, CLIP).
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): Quyển 1, chương về học với ít mẫu có nhãn (self-supervised learning và contrastive learning).
- [CS231n](https://cs231n.github.io/): bài giảng về self-supervised learning (pretext task, các phương pháp contrastive).
