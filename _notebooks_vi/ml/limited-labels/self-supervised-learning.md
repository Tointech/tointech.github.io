---
title: Self-Supervised Learning
subtitle: "Học tự giám sát"
updated: 2027-01-02
order: 2
tags: [limited-labels, representation-learning]
aliases: [SSL, Self-Supervision, Pretext Tasks, Masked Autoencoders, MAE, DINO, BYOL]
---

> **Vì sao quan trọng?** Nhãn thì hiếm và đắt; ảnh, văn bản, âm thanh và video thô thì gần như miễn phí. Self-supervised learning tự tạo ra nhãn đích từ chính dữ liệu. Nó che đi một phần của ví dụ rồi yêu cầu mạng đoán lại, hoặc đưa ra hai bản đã biến đổi (gọi là hai **view**) của cùng một ví dụ và yêu cầu đầu ra khớp nhau. Kết quả là một **encoder**, tức một mạng biến đầu vào thành một dãy đặc trưng. Các đặc trưng này sau đó dùng được cho nhiều bài toán chỉ có ít nhãn. Mọi mô hình ngôn ngữ lớn và phần lớn các backbone thị giác và giọng nói hiện đại đều được pretrain theo cách này.

**Cần biết trước:** [[Transfer Learning]] · [[Contrastive Learning]] · [[Embeddings]] · [[Vision Transformer]] · [[Language Models]] · [[Cross-Entropy and KL Divergence]] · [[Eigenvalues and Eigenvectors]]<br>**Đọc tiếp:** [[Semi-Supervised Learning]] · [[Multiple Instance Learning]] · [[Distribution Shift]]
{: .nb-path}

## Nhãn lấy từ chính dữ liệu {#labels-from-the-data-itself}

Một bộ phân loại có giám sát cần các cặp $$(x, y)$$ gồm một đầu vào và nhãn của nó, và phải có người viết ra từng $$y$$. Self-supervised learning (SSL, học tự giám sát) lấy nhãn đích chỉ từ $$x$$. Ba ví dụ sau cho thấy cách làm chung:

- **Văn bản.** Xóa một từ khỏi câu và yêu cầu mô hình điền lại. Từ bị xóa chính là nhãn, và trên web có hàng nghìn tỉ từ như thế.
- **Ảnh.** Cắt cùng một bức ảnh hai lần, đổi màu một chút, rồi yêu cầu mạng nhận ra hai mảnh cắt đến từ cùng một ảnh. Nhãn là "cùng ảnh hay không". Không ai phải viết ra nhãn này, vì chính ta đã tạo ra các mảnh cắt.
- **Giọng nói và video.** Che đi một đoạn âm thanh hoặc một số khung hình video, rồi dự đoán phần bị che từ ngữ cảnh xung quanh.

Nói chung, SSL chọn một quy tắc $$T$$ biến một ví dụ không nhãn $$x$$ thành một đầu vào $$\tilde x$$ và một nhãn đích $$t$$, viết là $$(\tilde x, t) = T(x)$$. Trong ví dụ về văn bản, $$\tilde x$$ là câu có chỗ trống và $$t$$ là từ bị xóa. Sau đó mạng được huấn luyện trên các cặp này bằng một hàm mất mát có giám sát bình thường. Bài toán tự tạo đó thường không có ích gì. Thứ ta muốn là **biểu diễn (representation)**, tức những đặc trưng mà mạng buộc phải tính ra để giải nó: muốn điền vào "con ___ sủa người đưa thư", mạng phải biết về loài chó; muốn ghép hai mảnh cắt của một bức ảnh, mạng phải nhận ra vật thể chứ không chỉ nhìn pixel. Sau bước **pretraining** này, mạng (hoặc phần encoder của nó) được dùng lại cho những bài toán mà ta thật sự có nhãn, thường với số nhãn ít hơn nhiều so với khi huấn luyện từ đầu ([[Transfer Learning]]).

Các phương pháp khác nhau chủ yếu ở cách chọn $$T$$. Bài này đi qua chúng, gần đúng theo thứ tự lịch sử. Đầu tiên là những câu đố thiết kế thủ công, gọi là pretext task. Tiếp theo là các phương pháp so sánh hai view của cùng một ảnh: contrastive learning, self-distillation và giảm dư thừa (redundancy reduction). Cuối cùng là các phương pháp dự đoán một phần bị che của đầu vào hoặc token tiếp theo.

## Các pretext task thời đầu {#early-pretext-tasks}

Các phương pháp SSL đầu tiên cho ảnh dùng mạng sâu (2015 đến 2018) nghĩ ra một câu đố rồi huấn luyện mạng giải nó. Câu đố như vậy gọi là **pretext task**, vì nó chỉ là cái cớ để học đặc trưng:

- **Vị trí tương đối** (Doersch et al.): cho xem hai mảnh của một bức ảnh và dự đoán mảnh thứ hai nằm ở đâu so với mảnh thứ nhất (8 vị trí có thể).
- **Ghép hình (jigsaw)** (Noroozi và Favaro): cắt ảnh thành lưới 3 x 3 ô, xáo trộn các ô, rồi dự đoán thứ tự nào đã được dùng. Chín ô có thể xếp theo $$9! = 362{,}880$$ cách, quá nhiều với một bộ phân loại, nên người ta chỉ dùng một số ít thứ tự chọn sẵn.
- **Xoay ảnh** (Gidaris et al.): xoay ảnh 0°, 90°, 180° hoặc 270° và dự đoán góc xoay, tức là phân loại 4 lớp. Để biết phía nào là phía trên, mạng phải nhận ra vật thể: bầu trời ở trên, bàn chân ở dưới, chữ viết từ trái sang phải.
- **Tô màu**: dự đoán các kênh màu từ ảnh xám.

Hình 1 minh họa bài toán xoay ảnh: các nhãn từ 0 đến 3 đến từ phép biến đổi đã áp dụng, không phải do ai gán.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-rotation-pretext.png" alt="Sơ đồ: một bức ảnh chú chim xanh đậu trên cành được xoay 0, 90, 180 và 270 độ, cho ra bốn ảnh X0 đến X3. Mỗi ảnh đã xoay đi qua cùng một mô hình ConvNet F, và mục tiêu với mỗi ảnh là cực đại hóa xác suất của đúng lớp góc xoay, y = 0, 1, 2 hoặc 3." width="600" loading="lazy">
<figcaption>Hình 1. Pretext task xoay ảnh. Mỗi ảnh huấn luyện được xoay theo một trong bốn góc, và mạng được huấn luyện bằng cross-entropy thông thường để nói ra góc nào đã được áp dụng. Muốn phân biệt một con chim lộn ngược với một con chim đứng thẳng, mạng phải biết chim, cành cây và bầu trời trông như thế nào, nên các đặc trưng học được cho câu đố 4 lớp này có ích cho việc nhận dạng.
<span class="nb-credit">Nguồn: Gidaris, Singh &amp; Komodakis (2018), <a href="https://arxiv.org/abs/1803.07728">Unsupervised Representation Learning by Predicting Image Rotations</a>, Fig. 2.</span></figcaption>
</figure>

Trên một bài toán có nhãn về sau, mạng được pretrain bằng câu đố như vậy làm tốt hơn mạng bắt đầu từ trọng số ngẫu nhiên, nhưng kém rõ rệt so với mạng được pretrain bằng nhãn của ImageNet (ảnh thuộc 1,000 lớp). Một điểm yếu là **lối tắt (shortcut)**. Nếu một dấu hiệu thị giác đơn giản giải được câu đố, mạng sẽ học dấu hiệu đó chứ không học vật thể là gì. Chẳng hạn, mạng dự đoán vị trí tương đối đã học cách dùng một khuyết điểm của ống kính máy ảnh. Ống kính làm một số màu lệch đi một chút, tạo ra các viền màu phụ thuộc vào vị trí trong ảnh (hiện tượng sắc sai, chromatic aberration), và chúng làm lộ vị trí của một mảnh ảnh. Các mạng giải ghép hình có thể khớp các ô nhờ những đường nét chạy liền qua mép ô. Vì vậy mỗi câu đố cần những biện pháp phòng vệ thủ công riêng, như chừa khe giữa các ô hay bỏ màu. Điểm yếu thứ hai là việc chọn câu đố khá tùy tiện. Không có gì bảo đảm rằng những đặc trưng cần để dự đoán góc xoay cũng là những đặc trưng mà bài toán có nhãn ta quan tâm về sau (**bài toán downstream**) cần đến. Các phương pháp tiếp theo thay câu đố bằng một yêu cầu tổng quát hơn: đặc trưng phải giữ nguyên khi ảnh bị thay đổi theo những cách không quan trọng. Điều này gọi là **bất biến với augmentation**.

## Joint embedding và vấn đề sụp đổ {#joint-embeddings-and-the-collapse-problem}

**Augmentation** là một thay đổi ngẫu nhiên trên ảnh, như cắt, lật, đổi màu hay làm mờ. Lấy một ảnh $$x$$ và áp dụng hai thay đổi như vậy, $$a_1$$ và $$a_2$$. Ta được hai view, $$x_1 = a_1(x)$$ và $$x_2 = a_2(x)$$. Sau đó yêu cầu một encoder $$f$$ cho cả hai view cùng một vector đầu ra (**embedding**). Khi đó embedding phải bỏ qua những gì augmentation làm thay đổi, như màu sắc hay vị trí cắt chính xác. Nó vẫn có thể ghi lại những gì augmentation giữ nguyên, như trong ảnh là vật gì. Đây là ý tưởng **joint embedding** (embedding kết hợp). Contrastive learning và các phương pháp BYOL, DINO, Barlow Twins, VICReg, đều được giải thích bên dưới, được xây dựng trên ý tưởng này.

Hàm mất mát đầu tiên người ta nghĩ tới là bình phương khoảng cách giữa hai embedding, lấy trung bình ($$\mathbb{E}$$) trên các ảnh và các augmentation. Chỉ số dưới "inv" là viết tắt của invariance (tính bất biến):

$$
\mathcal{L}_{\text{inv}}(f) = \mathbb{E}_{x,\, a_1,\, a_2} \big\lVert f(a_1(x)) - f(a_2(x)) \big\rVert^2 .
$$

Nếu chỉ dùng riêng thì loss này không được việc. Bình phương khoảng cách không bao giờ âm, nên loss nhỏ nhất có thể là 0. Giờ hãy lấy một encoder phớt lờ đầu vào và luôn cho cùng một vector $$c$$, tức $$f(x) = c$$ với mọi ảnh:

$$
\mathcal{L}_{\text{inv}}(c) = \mathbb{E} \lVert c - c \rVert^2
$$

$$
= 0 .
$$

Vậy encoder vô dụng này đạt loss thấp nhất có thể. Gradient descent dễ dàng tìm ra nó, vì cứ làm mọi đầu ra nhỏ dần và giống nhau hơn là loss giảm từng bước. Đo độ giống nhau bằng góc cũng không khá hơn. Loss $$-\cos(f(x_1), f(x_2))$$ đạt cực tiểu, $$-1$$, khi hai vector cùng hướng, và một encoder hằng luôn đạt được điều đó. Thất bại này gọi là **sụp đổ hoàn toàn (complete collapse)**: mọi ảnh nhận cùng một embedding, nên embedding không nói gì về ảnh.

Vì vậy mọi phương pháp joint embedding đều yêu cầu hai view khớp nhau và thêm một thứ gì đó để ngăn sụp đổ. Có ba cách chính, mỗi cách được giải thích trong một mục riêng bên dưới:

1. **Đẩy các ảnh khác nhau ra xa.** Embedding của hai ảnh khác nhau (gọi là **mẫu âm**, negative) không được giống nhau. Đây là contrastive learning.
2. **Xử lý hai view khác nhau.** Một mạng, gọi là student, học cách khớp với đầu ra của một mạng khác, gọi là teacher, và chỉ student nhận gradient. Đầu ra hằng vẫn cho loss thấp nhất, nhưng trong thực tế quá trình huấn luyện không đi tới đó. BYOL, SimSiam và DINO hoạt động theo cách này.
3. **Phạt sự sụp đổ ngay trong loss.** Thêm một mức phạt khi các embedding trong một batch không thay đổi, hoặc khi hai chiều của chúng nói cùng một điều. Barlow Twins và VICReg làm như vậy.

### Contrastive learning {#contrastive-learning}

Bài [[Contrastive Learning]] trình bày kỹ họ phương pháp này. Nói ngắn gọn, encoder nhận một view và phải chọn ra view còn lại của cùng ảnh giữa các view của $$K$$ ảnh khác, tức các mẫu âm. Loss của nó, InfoNCE, là cross-entropy của phép chọn này giữa $$K + 1$$ ứng viên, với softmax trên các độ tương đồng.

Một encoder đã sụp đổ làm rất kém ở đây. Mọi độ tương đồng đều bằng nhau nên nó chỉ có thể đoán bừa, mỗi ứng viên nhận xác suất $$1/(K+1)$$, và loss dừng ở $$\log(K+1)$$. Với $$K = 255$$ mẫu âm, con số đó là $$\log 256 \approx 5.5$$, cao hơn 0 rất nhiều. Vì vậy sụp đổ hoàn toàn không còn có lợi nữa, dù một dạng nhẹ hơn, [sụp đổ chiều](#complete-and-dimensional-collapse), vẫn có thể xảy ra.

Có hai nhược điểm. Phương pháp này cần nhiều mẫu âm: SimCLR lấy chúng từ những batch hàng nghìn ảnh, còn MoCo giữ một hàng đợi các embedding trước đó. Và một số mẫu âm là giả: hai bức ảnh chó khác nhau bị đẩy ra xa nhau dù chúng cho thấy cùng một loại vật. Hai họ phương pháp tiếp theo không dùng mẫu âm nào.

## Self-distillation không cần mẫu âm {#self-distillation-without-negatives}

### BYOL {#byol}

Trong [[Knowledge Distillation]], một mạng student học cách khớp với đầu ra của một mạng teacher. Trong **self-distillation** (tự chưng cất), teacher không phải là một mô hình riêng đã huấn luyện sẵn. Nó được tạo ra từ chính student.

BYOL (Bootstrap Your Own Latent, Grill et al. 2020) dùng hai mạng trong Hình 2:

- **Student** (bài báo gọi là mạng online) có trọng số $$\theta$$. Nó gồm một encoder $$f_\theta$$, một mạng nhỏ phía sau gọi là projector $$g_\theta$$, và một mạng nhỏ thứ hai gọi là **predictor** $$q_\theta$$.
- **Teacher** (bài báo gọi là mạng target) có encoder và projector cùng hình dạng với trọng số riêng $$\xi$$, và không có predictor.

Viết $$z_\theta(x)$$ cho đầu ra của encoder và projector của student với đầu vào $$x$$, và $$z_\xi(x)$$ cho đầu ra tương ứng của teacher. Student nhận view $$x_1$$ và tạo ra $$p = q_\theta(z_\theta(x_1))$$. Teacher nhận view $$x_2$$ và tạo ra $$z' = z_\xi(x_2)$$. Như vậy, từ view của mình, student phải dự đoán teacher nói gì về view kia. Cả hai vector được chia cho độ dài của chúng, $$\hat p = p / \lVert p \rVert$$ và $$\hat z' = z' / \lVert z' \rVert$$, để chỉ còn hướng là quan trọng. Loss là bình phương khoảng cách giữa chúng:

$$
\mathcal{L}_{\text{BYOL}} = \big\lVert \hat p - \mathrm{sg}(\hat z') \big\rVert^2
$$

$$
= 2 - 2\, \hat p^\top \hat z' .
$$

Dòng thứ hai có được khi khai triển bình phương, $$\lVert \hat p \rVert^2 + \lVert \hat z' \rVert^2 - 2\, \hat p^\top \hat z'$$, trong đó cả hai độ dài đều bằng 1. Loss bằng 0 khi hai vector cùng hướng và bằng 4 khi chúng ngược hướng.

Ký hiệu $$\mathrm{sg}$$ là **stop-gradient**: khi tính gradient, đầu ra của teacher được coi là một con số cố định, nên chỉ có trọng số $$\theta$$ của student được huấn luyện bằng gradient descent. Loss được tính thêm một lần nữa với hai view đổi chỗ, rồi cộng hai kết quả lại. Trọng số $$\xi$$ của teacher là trung bình trượt của trọng số student, được giải thích ở mục tiếp theo.

<figure class="nb-fig">
<svg viewBox="0 0 600 250" width="600" role="img" aria-label="Self-distillation: hai view của một ảnh đi qua một mạng student có predictor và một mạng teacher là trung bình trượt lũy thừa của student; loss so sánh dự đoán của student với đầu ra của teacher đã chặn gradient">
<rect class="fm" x="10" y="105" width="50" height="40"/><text class="t tc" x="35" y="130">x</text>
<line class="ax" x1="60" y1="115" x2="98" y2="60"/><polygon class="f1" points="98,60 89,64 95,69"/>
<line class="ax" x1="60" y1="135" x2="98" y2="190"/><polygon class="f2" points="98,190 95,181 89,186"/>
<rect class="cm" x="100" y="40" width="64" height="38"/><text class="t tc" x="132" y="64">view x₁</text>
<rect class="cm" x="100" y="172" width="64" height="38"/><text class="t tc" x="132" y="196">view x₂</text>
<line class="ax" x1="164" y1="59" x2="186" y2="59"/><line class="ax" x1="164" y1="191" x2="186" y2="191"/>
<rect class="c1 thick" x="188" y="36" width="120" height="46"/><text class="t tc" x="248" y="56">student fθ, gθ</text><text class="ts tc" x="248" y="72">encoder + projector</text>
<rect class="c2 thick" x="188" y="168" width="120" height="46"/><text class="t tc" x="248" y="188">teacher fξ, gξ</text><text class="ts tc" x="248" y="204">cùng kiến trúc</text>
<line class="ax" x1="308" y1="59" x2="330" y2="59"/>
<rect class="c1 thick" x="332" y="40" width="80" height="38"/><text class="t tc" x="372" y="56">predictor</text><text class="ts tc" x="372" y="71">qθ (BYOL)</text>
<line class="ax" x1="412" y1="59" x2="470" y2="59"/><text class="t" x="424" y="52">p</text>
<line class="ax" x1="308" y1="191" x2="470" y2="191"/><text class="t" x="424" y="184">z′</text>
<text class="ts" x="330" y="208">stop-gradient: không backprop</text>
<line class="c2 thick" x1="372" y1="181" x2="388" y2="201"/><line class="c2 thick" x1="388" y1="181" x2="372" y2="201"/>
<rect class="fm" x="472" y="95" width="118" height="60"/><text class="t tc" x="531" y="118">loss(p, sg(z′))</text><text class="ts tc" x="531" y="136">vd. ‖p̂ − ẑ′‖²</text>
<line class="ax" x1="470" y1="59" x2="510" y2="94"/><line class="ax" x1="470" y1="191" x2="510" y2="156"/>
<path class="cm dash" d="M248,82 L248,166"/><polygon class="f2" points="248,168 243,158 253,158"/>
<text class="ts" x="256" y="112">bản sao EMA của trọng số:</text><text class="ts" x="256" y="128">ξ ← m ξ + (1 − m) θ</text>
<text class="ts" x="10" y="240">Chỉ student nhận gradient. Loss được đối xứng hóa bằng cách hoán đổi hai view.</text>
</svg>
<figcaption>Hình 2. Self-distillation trong BYOL. Hai view của một ảnh đi qua student (xanh dương) và teacher (cam). Student có thêm một predictor và nhận toàn bộ gradient; đầu ra của teacher là nhãn đích cố định (stop-gradient), và trọng số của teacher là trung bình trượt lũy thừa của trọng số student. DINO, được giải thích ở phần sau, có cùng bố cục nhưng không có predictor.</figcaption>
</figure>

Bài báo BYOL vẽ hai mạng theo từng tầng xử lý (Hình 3). Bài báo viết v và v′ cho hai view mà ở đây gọi là x₁ và x₂.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-byol.png" alt="Sơ đồ kiến trúc BYOL. Một ảnh đầu vào x được biến thành hai view v và v' bởi các augmentation t và t'. Hàng trên, mạng online: v đi qua f_theta thành biểu diễn y_theta, qua g_theta thành projection z_theta, và qua q_theta thành dự đoán q_theta(z_theta). Hàng dưới, mạng target: v' đi qua f_xi thành y'_xi và qua g_xi thành z'_xi, sau đó một stop-gradient cho ra sg(z'_xi). Một mũi tên nét đứt ghi loss nối dự đoán với nhãn đích." loading="lazy">
<figcaption>Hình 3. BYOL theo hình vẽ trong bài báo gốc. Mạng online (phía trên, trọng số θ) biến một view v thành biểu diễn y_θ, projection z_θ và dự đoán q_θ(z_θ); mạng target (phía dưới, trọng số ξ, là trung bình trượt lũy thừa của θ) biến view còn lại v′ thành z′_ξ, và loss kéo dự đoán đã chuẩn hóa về phía sg(z′_ξ). Sau khi huấn luyện, chỉ giữ lại encoder f_θ, và y_θ là biểu diễn được dùng.
<span class="nb-credit">Nguồn: Grill et al. (2020), <a href="https://arxiv.org/abs/2006.07733">Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning</a>, Fig. 2.</span></figcaption>
</figure>

### Phép cập nhật EMA và thứ mà nó lấy trung bình {#the-ema-update-and-what-it-averages}

Student thay đổi ở mỗi bước, và đầu ra của nó có nhiễu. Nếu teacher là bản sao y hệt, nhãn đích cũng sẽ nhảy lung tung như vậy. Vì thế, sau mỗi bước huấn luyện $$t$$, teacher chỉ dịch một phần nhỏ quãng đường về phía student. Mỗi trọng số của teacher trở thành hỗn hợp giữa giá trị cũ của nó và giá trị hiện tại của student. Cách này gọi là **trung bình trượt lũy thừa** (exponential moving average, EMA). Phần của giá trị cũ là $$m$$, gọi là **momentum**, một số giữa 0 và 1:

$$
\xi_t = m\, \xi_{t-1} + (1 - m)\, \theta_t .
$$

Hãy theo dõi một trọng số với $$m = 0.9$$. Teacher đang là 0.50 và student nhảy lên 1.00: giá trị mới của teacher là $$0.9 \cdot 0.50 + 0.1 \cdot 1.00 = 0.55$$. Student tụt xuống 0.80: teacher thành $$0.9 \cdot 0.55 + 0.1 \cdot 0.80 = 0.575$$. Student dịch 0.20, còn teacher chỉ dịch 0.025.

**Những student nào nằm trong phép trung bình?** Bản thân teacher cũ $$\xi_{t-1}$$ đã được tính bằng cùng công thức đó từ $$\theta_{t-1}$$ và $$\xi_{t-2}$$. Thay vào, rồi cứ thế lùi về tới trọng số ban đầu $$\xi_0$$:

$$
\xi_t = (1 - m)\, \theta_t + m \big[ (1 - m)\, \theta_{t-1} + m\, \xi_{t-2} \big]
$$

$$
= (1 - m) \big[ \theta_t + m\, \theta_{t-1} + m^2 \theta_{t-2} + \dots + m^{t-1} \theta_1 \big] + m^t \xi_0 .
$$

Vậy teacher là trung bình có trọng số của tất cả các student trong quá khứ. Student cách đây $$k$$ bước có trọng số $$(1 - m) m^k$$: với $$m = 0.9$$, các trọng số là 0.1 cho student hiện tại, rồi $$0.1 \cdot 0.9 = 0.09$$, $$0.1 \cdot 0.9^2 = 0.081$$, v.v. Sau nhiều bước, tổng của chúng bằng 1, đúng như trọng số của một phép trung bình, và giá trị ban đầu $$\xi_0$$ không còn đáng kể, vì $$m^t$$ tiến về 0.

**Nó nhìn lại bao xa?** Mỗi student trong quá khứ có một "tuổi" $$k$$, tức số bước kể từ khi nó là student hiện tại. Lấy trung bình các tuổi theo trọng số ở trên được $$\sum_k k (1-m) m^k = m / (1 - m)$$ bước. Với $$m = 0.9$$, đó là 9 bước. BYOL bắt đầu với $$m = 0.996$$, cho $$0.996 / 0.004 = 249$$ bước. Một cách đo khác là hỏi khi nào trọng số của một student giảm còn một nửa. Muốn vậy cần $$m^k = 0.5$$, tức $$k = \ln 0.5 / \ln 0.996 \approx 173$$ bước. Trong lúc huấn luyện, BYOL tăng dần $$m$$ lên 1. Khi $$m = 1$$, teacher không thay đổi nữa.

Từ đó có hai hệ quả:

- Nhãn đích thay đổi chậm, nên student đuổi theo một mục tiêu ổn định chứ không phải đầu ra nhiễu của chính nó.
- Teacher là trung bình của nhiều student gần đây, nên các sai số ngẫu nhiên của chúng phần nào triệt tiêu nhau. Vì thế đặc trưng của nó thường cho accuracy cao hơn student. Mean Teacher trong bài [[Semi-Supervised Learning]] dùng cùng ý tưởng này.

### Vì sao BYOL và SimSiam không sụp đổ {#why-byol-and-simsiam-do-not-collapse}

Trong BYOL, một encoder có đầu ra hằng cũng cho loss bằng 0, vậy tại sao quá trình huấn luyện không tìm tới nó? Hàm loss không hề cấm nó. Thứ ngăn sụp đổ là cách các trọng số được cập nhật, và có hai thành phần then chốt: predictor và stop-gradient.

**Thí nghiệm cho thấy gì.** SimSiam (Chen và He, 2021) là BYOL với $$m = 0$$: teacher chính là student, nhưng có stop-gradient ở nhánh nhãn đích. Như vậy chỉ còn lại đúng hai thành phần để kiểm tra:

- Có cả hai, nó học được đặc trưng hữu ích: một bộ phân loại tuyến tính trên các đặc trưng này đạt accuracy 67.7% trên ImageNet.
- Bỏ stop-gradient, nó sụp đổ ngay lập tức: accuracy là 0.1%, ngang với đoán bừa giữa 1,000 lớp.
- Bỏ predictor, nó cũng sụp đổ, và accuracy cũng là 0.1%.

**Một cách để hiểu.** Các tác giả mô tả việc huấn luyện như hai bước luân phiên, khá giống [[k-Means Clustering]], vốn luân phiên giữa gán các điểm vào tâm và dời các tâm. Cho mỗi ảnh $$x$$ một vector đích riêng $$\eta_x$$, gọi $$F_\theta$$ là toàn bộ mạng và $$a$$ là một augmentation ngẫu nhiên. Loss yêu cầu đầu ra của mạng cho mọi view của một ảnh gần với vector đích của ảnh đó:

$$
\mathcal{L}(\theta, \eta) = \mathbb{E}_{x, a} \big\lVert F_\theta(a(x)) - \eta_x \big\rVert^2 .
$$

1. **Giữ nguyên mạng và chọn nhãn đích.** Nhãn đích tốt nhất cho một ảnh là trung bình các embedding của nó qua mọi augmentation, $$\eta_x = \mathbb{E}_a [F_\theta(a(x))]$$. Nếu ba bản cắt của một bức ảnh cho 1.0, 1.2 và 1.7 ở tọa độ thứ nhất, nhãn đích ở tọa độ này là $$3.9 / 3 = 1.3$$.
2. **Giữ nguyên nhãn đích và cải thiện mạng.** Đi một bước gradient đưa các embedding về phía những nhãn đích đó.

Ở bước 2, nhãn đích không được di chuyển, và stop-gradient làm đúng việc đó. Nếu không có nó, gradient còn có thể giảm loss bằng cách dời mọi nhãn đích lại gần nhau, tức là đi về phía sụp đổ. Ở bước 1, SimSiam không tính trung bình đầy đủ. Nó dùng embedding của một augmentation ngẫu nhiên, và predictor học cách bù phần chênh lệch.

**Những gì biết thêm.** Tian et al. (2021) phân tích các mạng chỉ có lớp tuyến tính. Ở đó, predictor thích nghi với những hướng mà embedding thay đổi nhiều nhất, và điều này giữ cho các hướng đó không co về 0. Không lập luận nào chứng minh rằng sụp đổ không bao giờ xảy ra, và nó vẫn xảy ra trong một số thiết lập:

- Trong phân tích tuyến tính, weight decay quá mạnh khiến sụp đổ là không tránh khỏi.
- BYOL khi bỏ trung bình trượt sẽ sụp đổ nếu predictor học quá chậm.
- Embedding của SimSiam không còn dùng một phần số chiều của mình khi mạng quá nhỏ so với tập dữ liệu (Li et al. 2022).

Vì vậy hãy kiểm tra sụp đổ trong lúc huấn luyện. Mục [Sụp đổ hoàn toàn và sụp đổ chiều](#complete-and-dimensional-collapse) cho biết cách làm.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-simsiam.png" alt="Sơ đồ SimSiam. Một ảnh x cho ra hai view x1 và x2. Mỗi view đi qua một encoder f dùng chung trọng số. Bên trái, một predictor h nối tiếp encoder; mũi tên từ predictor và từ encoder bên phải gặp nhau ở chữ similarity. Một mũi tên nét đứt có dấu gạch chéo ở nhánh bên phải được ghi stop-grad." width="440" loading="lazy">
<figcaption>Hình 4. SimSiam. Hai view augmentation x₁ và x₂ của một ảnh đi qua cùng một encoder f; một predictor h ở một bên cố gắng khớp với đầu ra của bên kia, vốn được coi là hằng số (stop-grad). Loss được tính thêm một lần với hai view đổi chỗ. Không có teacher trung bình trượt và không có mẫu âm: chỉ riêng predictor và stop-gradient đã giữ cho quá trình huấn luyện không sụp đổ.
<span class="nb-credit">Nguồn: Chen and He (2020), <a href="https://arxiv.org/abs/2011.10566">Exploring Simple Siamese Representation Learning</a>, Fig. 1.</span></figcaption>
</figure>

### DINO {#dino}

DINO (self-DIstillation with NO labels, Caron et al. 2021) giữ teacher EMA nhưng thay đổi đầu ra. Cả hai mạng đều kết thúc bằng một lớp cho ra $$K$$ điểm số (ở đây $$K$$ là 65,536, không phải số mẫu âm), và softmax biến các điểm số thành $$K$$ xác suất. Trông nó giống một bộ phân loại $$K$$ lớp, nhưng không ai định nghĩa các lớp đó. Chúng là những nhóm ảnh do mạng tự học ra, gọi là **prototype**. Student $$P_s$$ được huấn luyện bằng cross-entropy để cho ra cùng các xác suất với teacher $$P_t$$:

$$
\mathcal{L}_{\text{DINO}} = - \sum_{k=1}^{K} P_t(x_1)_k \log P_s(x_2)_k ,
$$

$$
P_s(x) = \mathrm{softmax}\big(g_\theta(x) / \tau_s\big), \qquad P_t(x) = \mathrm{softmax}\big((g_\xi(x) - c) / \tau_t\big) .
$$

Ở đây $$g_\theta(x)$$ và $$g_\xi(x)$$ là $$K$$ điểm số của student và của teacher, còn $$c$$ là một vector được giải thích bên dưới. Các **nhiệt độ** $$\tau_s$$ và $$\tau_t$$ chia các điểm số trước khi đưa vào softmax. Nhiệt độ thấp làm xác suất lớn nhất lớn hơn và các xác suất khác nhỏ đi.

Không có predictor. Đầu ra softmax có thể sụp đổ theo hai cách: mọi ảnh rơi vào cùng một prototype, hoặc mọi ảnh nhận cùng xác suất $$1/K$$ cho tất cả các prototype. Hai thao tác trên teacher ngăn điều này, mỗi thao tác chặn một cách:

- **Căn giữa (centering).** Vector $$c$$ chứa điểm số trung bình mà teacher cho mỗi prototype trên các ảnh gần đây, và nó được trừ khỏi điểm số của teacher. Nếu một prototype bắt đầu thắng với mọi ảnh, điểm số trung bình của nó cũng tăng, và phép trừ xóa đi lợi thế đó. Cách này ngăn **sụp đổ one-hot**, tức mọi ảnh rơi vào cùng một prototype. Nếu chỉ dùng riêng căn giữa, teacher sẽ bị đẩy về các xác suất bằng nhau. Trung bình này cũng là một EMA, tính từ mỗi batch gồm $$B$$ ảnh: $$c \leftarrow m_c\, c + (1 - m_c) \frac{1}{B} \sum_{b} g_\xi(x_b)$$ với $$m_c = 0.9$$.
- **Làm sắc (sharpening).** Teacher dùng nhiệt độ thấp, $$\tau_t = 0.04$$ lúc đầu và 0.07 về sau, so với $$\tau_s = 0.1$$ của student. Nhờ đó teacher dồn phần lớn xác suất vào một vài prototype. Cách này ngăn **sụp đổ về phân phối đều**, tức mọi xác suất đều bằng $$1/K$$. Nếu chỉ dùng riêng làm sắc, một prototype sẽ lấn át tất cả.

**Nhận ra sụp đổ trong DINO.** Cross-entropy là tổng của hai phần, $$H(P_t, P_s) = H(P_t) + \mathrm{KL}(P_t \,\Vert\, P_s)$$ ([[Cross-Entropy and KL Divergence]]). Phần thứ nhất là entropy của teacher, cho biết các xác suất của nó trải đều đến đâu. Phần thứ hai, KL divergence, cho biết student cách teacher bao xa. Nếu teacher cho cùng một đầu ra với mọi ảnh, student có thể sao chép y hệt, nên phần KL về 0 trong cả hai kiểu sụp đổ. Entropy cho biết đó là kiểu nào: 0 với sụp đổ one-hot, và $$\log K = \log 65{,}536 \approx 11.1$$ với sụp đổ về phân phối đều. Khi huấn luyện bình thường, entropy nằm giữa hai giá trị này và phần KL luôn lớn hơn 0. Vì vậy hãy vẽ riêng hai phần này trong lúc huấn luyện.

DINO còn dùng nhiều hơn hai view cho mỗi ảnh, gọi là **multi-crop**: hai mảnh cắt lớn, đưa về 224 pixel, bao phủ phần lớn ảnh, và vài mảnh nhỏ, đưa về 96 pixel, chỉ bao phủ một phần nhỏ. Teacher chỉ thấy các mảnh lớn, còn student thấy tất cả. Vì vậy, từ một phần nhỏ, chẳng hạn một cái tai, student phải dự đoán teacher nói gì về cả con chó. Các mảnh nhỏ không làm tăng tính toán nhiều, vì chúng có ít pixel.

DINO được huấn luyện với một [[Vision Transformer]]. Trong mạng này, class token gom thông tin từ các patch, và trọng số attention của nó cho biết nó nhìn vào những patch nào. Sau khi huấn luyện bằng DINO, các patch này vẽ ra đường bao của vật thể chính trong ảnh, dù khi huấn luyện không có đường bao nào được cho trước. Đặc trưng cũng tốt đến mức một bộ phân loại [[k-Nearest Neighbors]], vốn không cần huấn luyện, đạt accuracy 78.3% trên ImageNet với một ViT nhỏ.

Hình 5 là sơ đồ trong chính bài báo, vẽ cho một cặp view. Vai trò của hai view đổi chỗ so với công thức ở trên: ở đây student nhận x₁ còn teacher nhận x₂.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-dino.png" alt="Sơ đồ DINO. Một ảnh x cho ra hai view x1 và x2. Bên trái, x1 đi qua student g_theta_s rồi qua softmax, cho ra p1. Bên phải, x2 đi qua teacher g_theta_t, rồi căn giữa, rồi softmax, cho ra p2, phía trên có dấu stop-gradient (sg). Một mũi tên ghi ema chỉ từ student sang teacher. Trên cùng, loss được viết là trừ p2 log p1." width="400" loading="lazy">
<figcaption>Hình 5. DINO, vẽ cho một cặp view. Student g_θs và teacher g_θt có cùng kiến trúc; trọng số của teacher là trung bình trượt lũy thừa (ema) của trọng số student. Đầu ra của teacher được căn giữa, cả hai đầu ra đi qua softmax có nhiệt độ, và student được huấn luyện bằng cross-entropy −p₂ log p₁ để khớp với teacher, mà đầu ra được coi là hằng số (sg, stop-gradient).
<span class="nb-credit">Nguồn: Caron et al. (2021), <a href="https://arxiv.org/abs/2104.14294">Emerging Properties in Self-Supervised Vision Transformers</a>, Fig. 2. CC BY 4.0.</span></figcaption>
</figure>

## Giảm dư thừa {#redundancy-reduction}

Cách thứ ba đưa sự sụp đổ vào ngay trong loss. Một embedding đã sụp đổ nếu nó không thay đổi từ ảnh này sang ảnh khác, hoặc nếu mọi chiều của nó mang cùng một thông tin (chúng **dư thừa**). Vì vậy hãy thêm một mức phạt cho đúng điều đó. Các phương pháp này không cần mẫu âm lẫn teacher. Cả hai view đi qua cùng một mạng, và gradient được tính qua cả hai.

### Barlow Twins {#barlow-twins}

Lấy một batch ảnh, mỗi ảnh hai view, rồi xem các embedding theo từng chiều một. Barlow Twins (Zbontar et al. 2021) đặt hai câu hỏi:

- Khi chiều $$i$$ cao ở view A của một ảnh, nó có cao ở view B không? Nó nên như vậy, vì cả hai view cho thấy cùng một ảnh.
- Khi chiều $$i$$ cao, một chiều khác $$j$$ có cao theo không? Không nên, vì khi đó hai chiều mang cùng một thông tin.

Cả hai câu trả lời đều là hệ số tương quan, những số từ −1 đến 1. Xếp chúng vào một bảng $$\mathcal{C}$$, mỗi hàng ứng với một chiều của view A và mỗi cột ứng với một chiều của view B. Với embedding có hai chiều, một encoder tốt và một encoder có hai chiều sao chép nhau có thể cho

$$
\mathcal{C}_{\text{good}} = \begin{pmatrix} 0.9 & 0.1 \\ 0.1 & 0.9 \end{pmatrix}, \qquad \mathcal{C}_{\text{copy}} = \begin{pmatrix} 0.9 & 0.9 \\ 0.9 & 0.9 \end{pmatrix} .
$$

Lý tưởng nhất là ma trận đơn vị: 1 trên đường chéo, 0 ở các chỗ còn lại. Loss đo xem $$\mathcal{C}$$ cách nó bao xa:

$$
\mathcal{L}_{\text{BT}} = \sum_{i} (1 - \mathcal{C}_{ii})^2 + \lambda \sum_{i} \sum_{j \ne i} \mathcal{C}_{ij}^2 .
$$

Số hạng thứ nhất yêu cầu mỗi chiều khớp nhau giữa hai view (tính bất biến). Số hạng thứ hai yêu cầu các chiều khác nhau không tương quan với nhau (giảm dư thừa). Trong ví dụ, cả hai ma trận đều có 0.9 trên đường chéo, nên số hạng thứ nhất là $$(1 - 0.9)^2 + (1 - 0.9)^2 = 0.02$$ cho cả hai. Tổng thứ hai là $$0.1^2 + 0.1^2 = 0.02$$ với encoder tốt và $$0.9^2 + 0.9^2 = 1.62$$ với encoder sao chép. Hệ số $$\lambda$$ cân bằng hai số hạng. Bài báo dùng một giá trị nhỏ, $$\lambda = 5 \times 10^{-3}$$, vì với $$d$$ chiều thì có $$d$$ phần tử trên đường chéo nhưng tới $$d(d-1)$$ phần tử ngoài đường chéo.

Để tính bảng này, trước hết trừ mỗi chiều đi trung bình của nó trên batch. Khi đó phần tử $$\mathcal{C}_{ij}$$ là hệ số tương quan thông thường giữa chiều $$i$$ của view A và chiều $$j$$ của view B: nhân hai giá trị với nhau cho từng ảnh, cộng lại, rồi chia cho độ lớn của cả hai. Với $$z^A_{b,i}$$ là chiều thứ $$i$$ của view A của ảnh $$b$$, trong một batch gồm $$B$$ ảnh, các phần tử của ma trận tương quan chéo $$d \times d$$ này là

$$
\mathcal{C}_{ij} = \frac{\sum_{b} z^A_{b,i}\, z^B_{b,j}}{\sqrt{\sum_{b} (z^A_{b,i})^2}\, \sqrt{\sum_{b} (z^B_{b,j})^2}} .
$$

Đẩy $$\mathcal{C}$$ về ma trận đơn vị loại trừ cả hai kiểu sụp đổ:

- Một chiều giống nhau với mọi ảnh thì không thể tương quan với gì cả. Phần tử đường chéo của nó là 0 chứ không phải 1, nên nó tốn $$(1 - 0)^2 = 1$$.
- Hai chiều sao chép nhau tạo ra một phần tử ngoài đường chéo gần bằng 1, và cũng bị phạt.

Phương pháp này được đặt theo tên nhà thần kinh học Horace Barlow. Ông cho rằng não biến tín hiệu từ các giác quan thành một mã mà các phần không lặp lại nhau.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-barlow-twins.png" alt="Sơ đồ: một ảnh X bị biến dạng hai lần thành YA và YB; mỗi bản đi qua một encoder và projector dùng chung, f theta, cho ra các embedding ZA và ZB, trong đó đầu ra của encoder được đánh dấu là biểu diễn dùng cho các bài toán chuyển giao. Các embedding cho ra một ma trận tương quan chéo thực nghiệm C theo chiều đặc trưng, vẽ thành một ma trận xám có đường chéo đậm, và loss L_BT kéo nó về phía ma trận đơn vị đích I." width="600" loading="lazy">
<figcaption>Hình 6. Barlow Twins. Hai view đã biến dạng của mỗi ảnh trong batch đi qua cùng một encoder và projector; loss so sánh ma trận tương quan chéo d × d của hai batch embedding với ma trận đơn vị. Số hạng đường chéo khiến mỗi đặc trưng nhất quán giữa hai view; số hạng ngoài đường chéo khử tương quan giữa các đặc trưng khác nhau. Sau khi huấn luyện, projector bị bỏ đi và đầu ra của encoder được dùng cho các bài toán downstream.
<span class="nb-credit">Nguồn: Zbontar et al. (2021), <a href="https://arxiv.org/abs/2103.03230">Barlow Twins: Self-Supervised Learning via Redundancy Reduction</a>, Fig. 1.</span></figcaption>
</figure>

### VICReg {#vicreg}

VICReg (Bardes, Ponce và LeCun, 2022) viết các yêu cầu đó thành ba số hạng riêng, và cái tên ghép chúng lại: variance (phương sai), invariance (bất biến), covariance (hiệp phương sai). Lấy một batch gồm $$n$$ ảnh. Gọi $$Z = [z_1, \dots, z_n]$$ là embedding của các view thứ nhất và $$Z'$$ là embedding của các view thứ hai, mỗi embedding gồm $$d$$ con số. Loss là

$$
\mathcal{L}_{\text{VICReg}} = \lambda\, s(Z, Z') + \mu \big[ v(Z) + v(Z') \big] + \nu \big[ c(Z) + c(Z') \big] ,
$$

trong đó $$\lambda$$, $$\mu$$ và $$\nu$$ quy định mỗi số hạng quan trọng đến đâu.

**Bất biến (invariance)**, $$s$$: hai view của một ảnh nên có cùng embedding. Đây là bình phương khoảng cách trung bình giữa các cặp embedding:

$$
s(Z, Z') = \frac{1}{n} \sum_{i=1}^{n} \lVert z_i - z'_i \rVert^2 .
$$

**Phương sai (variance)**, $$v$$: mỗi chiều nên thay đổi từ ảnh này sang ảnh khác. Gọi $$z^j$$ là $$n$$ giá trị của chiều $$j$$ trên batch. Độ lệch chuẩn của chúng nên ít nhất là $$\gamma = 1$$. Nếu thấp hơn, phần còn thiếu là mức phạt; nếu cao hơn, mức phạt bằng 0. (Mức phạt có dạng này gọi là **hinge**. Số rất nhỏ $$\varepsilon$$ chỉ để căn bậc hai không gây rắc rối tại 0.)

$$
v(Z) = \frac{1}{d} \sum_{j=1}^{d} \max\Big(0,\; \gamma - \sqrt{\mathrm{Var}(z^j) + \varepsilon}\Big) .
$$

**Hiệp phương sai (covariance)**, $$c$$: hai chiều khác nhau không nên biến thiên cùng nhau. Tính ma trận hiệp phương sai $$C(Z)$$ của các embedding, với $$\bar z$$ là trung bình của chúng. Phần tử $$(i, j)$$ của nó cho biết chiều $$i$$ và chiều $$j$$ biến thiên cùng nhau mạnh đến đâu. Cộng bình phương mọi phần tử có $$i \ne j$$ rồi chia cho $$d$$:

$$
C(Z) = \frac{1}{n - 1} \sum_{i=1}^{n} (z_i - \bar z)(z_i - \bar z)^\top , \qquad c(Z) = \frac{1}{d} \sum_{i \ne j} C(Z)_{ij}^2 .
$$

Bài báo dùng $$\lambda = \mu = 25$$, $$\nu = 1$$ và $$\varepsilon = 10^{-4}$$. Mỗi số hạng loại trừ một kiểu thất bại:

- **Sụp đổ hoàn toàn** giờ trở nên đắt. Một encoder hằng có $$s = 0$$ và $$c = 0$$, nhưng mọi chiều có phương sai 0, nên mỗi hàm hinge bằng $$1 - \sqrt{10^{-4}} = 0.99$$, $$v(Z) = v(Z') = 0.99$$, và loss là $$\mu \cdot (0.99 + 0.99) = 25 \cdot 1.98 = 49.5$$. Một embedding thỏa cả ba yêu cầu sẽ có loss bằng 0.
- **Sụp đổ chiều (dimensional collapse)**, tức nhiều chiều mang cùng một thông tin, cũng đắt. Nếu hai chiều sao chép nhau và có phương sai bằng 1, hiệp phương sai của chúng bằng 1. Nó xuất hiện hai lần trong ma trận, ở $$(i, j)$$ và $$(j, i)$$, nên cặp này tốn $$2 \cdot 1^2 / d$$.
- **Embedding vô nghĩa** bị số hạng bất biến loại trừ. Các vector ngẫu nhiên thay đổi nhiều và các chiều của chúng không liên quan với nhau, nên riêng số hạng phương sai và hiệp phương sai sẽ chấp nhận chúng. Nhưng khi đó hai view của một ảnh sẽ nhận hai vector khác nhau.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-vicreg.png" alt="Sơ đồ VICReg. Một batch ảnh I được biến đổi bởi t và t' rút từ T thành hai batch view X và X'. Mỗi batch đi qua một encoder (f_theta hoặc f'_theta') thành biểu diễn Y và Y', rồi qua một expander (h_phi hoặc h'_phi') thành embedding Z và Z'. Bên phải, các vector embedding xếp chồng có mũi tên cong cho số hạng hiệp phương sai c(Z), mũi tên hai đầu cho số hạng phương sai v(Z), và một mũi tên dọc s(Z, Z') giữa hai nhánh. Một chú thích giải thích từng ký hiệu." loading="lazy">
<figcaption>Hình 7. VICReg. Một batch ảnh I được biến đổi hai lần thành các batch view X và X′, được mã hóa thành biểu diễn Y và Y′ rồi mở rộng thành embedding Z và Z′. Số hạng bất biến s kéo các cặp embedding lại gần nhau; trên mỗi nhánh, số hạng phương sai v giữ độ lệch chuẩn của mọi chiều embedding trên một ngưỡng, và số hạng hiệp phương sai c đẩy các hiệp phương sai ngoài đường chéo về 0. Hai nhánh thậm chí có thể có kiến trúc khác nhau.
<span class="nb-credit">Nguồn: Bardes, Ponce and LeCun (2021), <a href="https://arxiv.org/abs/2105.04906">VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning</a>, Fig. 1.</span></figcaption>
</figure>

**Vì sao dùng độ lệch chuẩn chứ không dùng phương sai?** Khi các embedding gần như đã sụp đổ, gradient vẫn phải đẩy được chúng ra xa nhau. Ở đó, gradient của phương sai tiến về 0, nên quá trình huấn luyện sẽ mắc kẹt. Gradient của độ lệch chuẩn vẫn giữ nguyên độ lớn.

<details class="nb-more" markdown="1">
<summary markdown="span">So sánh hai gradient</summary>

Với một chiều có các giá trị $$z_1, \dots, z_n$$, trung bình $$\bar z$$ và độ lệch chuẩn $$\sigma$$:

$$
\frac{\partial \mathrm{Var}}{\partial z_k} = \frac{2 (z_k - \bar z)}{n - 1}, \qquad \frac{\partial \sigma}{\partial z_k} = \frac{\partial \sqrt{\mathrm{Var}}}{\partial z_k} = \frac{z_k - \bar z}{(n - 1)\, \sigma} .
$$

Lấy chuẩn của mỗi vector gradient theo $$k$$, dùng $$\sum_k (z_k - \bar z)^2 = (n - 1) \sigma^2$$:

$$
\lVert \nabla \mathrm{Var} \rVert = \frac{2 \sqrt{(n-1)\sigma^2}}{n - 1} = \frac{2 \sigma}{\sqrt{n - 1}} ,
$$

$$
\lVert \nabla \sigma \rVert = \frac{\sqrt{(n-1)\sigma^2}}{(n - 1)\, \sigma} = \frac{1}{\sqrt{n - 1}} .
$$

Gradient của phương sai triệt tiêu khi $$\sigma \to 0$$, đúng lúc ta cần nó nhất; còn gradient của độ lệch chuẩn có cùng độ lớn ở mọi thang đo. ($$\varepsilon$$ giữ cho căn bậc hai khả vi ngay tại 0.)

</details>

Ở đây có mối liên hệ với thống kê cổ điển. [[Principal Component Analysis|PCA]] xoay dữ liệu để các tọa độ của nó không còn tương quan, và đó là điều mà mức phạt hiệp phương sai yêu cầu. Nếu còn co giãn mọi tọa độ về phương sai 1 thì gọi là làm trắng (whitening), và số hạng phương sai yêu cầu một điều gần như vậy. Cả hai phương pháp hoạt động tốt nhất khi projector cho ra embedding rất dài, gồm 8,192 con số trong các bài báo. Giống như ở SimCLR, sau khi pretrain, projector bị bỏ đi và người ta dùng đầu ra của encoder.

## Mô hình hóa phần bị che {#masked-modelling}

Họ phương pháp cuối cùng không so sánh các view. Nó giấu đi một phần của đầu vào và dự đoán phần đó từ phần còn lại. Không ai phải chọn augmentation, và không có vấn đề sụp đổ. Nhãn đích là dữ liệu thật, khác nhau từ ví dụ này sang ví dụ khác, nên một mạng luôn cho cùng một đầu ra sẽ có loss lớn.

### BERT và masked language modelling {#bert-and-masked-language-modelling}

BERT (Devlin et al. 2018) là một [[Transformer]] cho văn bản. Với mỗi câu, nó chọn ngẫu nhiên 15% số token (từ hoặc mẩu từ) và phải đoán xem chúng vốn là gì. Trong số token được chọn, 80% được thay bằng một token đặc biệt [MASK], 10% bằng một token ngẫu nhiên, và 10% giữ nguyên. Với một văn bản 200 token, đó là 30 token được chọn: 24 bị che, 3 ngẫu nhiên và 3 giữ nguyên. Có hai nhóm sau là vì các bài toán về sau không chứa token [MASK], nên mô hình cũng phải học được đặc trưng tốt cho những token bình thường. Việc dự đoán là một phép phân loại trên toàn bộ từ vựng, huấn luyện bằng cross-entropy.

BERT đọc các từ ở cả hai phía của chỗ trống (nó là mô hình **hai chiều**). Điều này hợp với những bài toán mà toàn bộ văn bản đã có sẵn, như phân loại một câu, đánh dấu các tên riêng trong câu, hay tìm tài liệu liên quan. Trong vài năm, pretrain BERT rồi fine-tune là cách làm thông thường cho các bài toán ngôn ngữ như vậy.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-bert.png" alt="Sơ đồ BERT gồm hai phần. Bên trái, Pre-training: một cặp câu không nhãn, Masked Sentence A và Masked Sentence B, được tách token thành [CLS], Tok 1 đến Tok N, [SEP], Tok 1 đến Tok M, nhúng thành các vector E, và đi qua một khối ghi BERT cho ra các vector C và T; các mũi tên đỏ phía trên ghi NSP và Mask LM. Bên phải, Fine-Tuning: ba bản sao xếp chồng ghi MNLI, NER và SQuAD; bản phía trước nhận một cặp câu hỏi và đoạn văn rồi dự đoán Start/End Span. Các mũi tên chấm chấm mang trọng số đã pretrain từ trái sang phải." loading="lazy">
<figcaption>Hình 8. Hai giai đoạn của BERT. Pretraining (bên trái): một cặp câu, có một số token bị che, được gộp thành một chuỗi với các token [CLS] và [SEP]; encoder Transformer được huấn luyện bằng masked language modelling (Mask LM) tại các vị trí bị che và dự đoán câu tiếp theo (next-sentence prediction, NSP), một câu hỏi có/không đặt ở đầu ra C của [CLS]: câu B có đi ngay sau câu A không? Fine-tuning (bên phải): cùng bộ trọng số đó là điểm xuất phát cho mọi bài toán downstream, mỗi bài toán có một head nhỏ riêng. Trong hình là MNLI (một câu có suy ra được từ câu kia không?), NER (tìm tên riêng trong văn bản) và SQuAD (trả lời câu hỏi bằng cách đánh dấu chỗ bắt đầu và kết thúc của câu trả lời trong một đoạn văn).
<span class="nb-credit">Nguồn: Devlin, Chang, Lee and Toutanova (2018), <a href="https://arxiv.org/abs/1810.04805">BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding</a>, Fig. 1.</span></figcaption>
</figure>

### Masked autoencoder (MAE) {#masked-autoencoders-mae}

Với ảnh, mãi nhiều năm sau BERT, cách che rồi đoán mới trở thành một phương pháp hàng đầu. Các tác giả của masked autoencoder (MAE, He et al. 2021) đưa ra một lý do. Trong văn bản, một từ bị thiếu thường khó đoán nếu không hiểu câu. Ảnh thì **dư thừa** rất nhiều: các patch kề nhau trông giống nhau, nên một patch trời hay cỏ bị thiếu có thể được lấp bằng cách vẽ tiếp những gì ở xung quanh mà không cần hiểu gì cả. Vì vậy giấu 15% một bức ảnh là quá dễ. MAE giấu **75%** số patch, chọn ngẫu nhiên. Khi đó phần lớn các patch bị giấu có rất ít patch lân cận nhìn thấy được để vẽ tiếp; muốn tái tạo đầu một con chó từ vài patch rải rác, mô hình phải biết chó trông như thế nào.

Vì phần bị giấu nhiều như vậy, mạng có thể được thiết kế để tiết kiệm tính toán:

1. Chia ảnh thành các patch như trong [[Vision Transformer|ViT]]: một ảnh 224 x 224 với patch 16 x 16 cho ra 196 patch. Giữ ngẫu nhiên 25%, tức 49 patch.
2. **Encoder**, một ViT đầy đủ, chỉ xử lý 49 patch nhìn thấy được, tức một phần tư chuỗi. Chi phí so mọi cặp trong attention tăng theo bình phương độ dài, nên phần đó rẻ đi 16 lần, và phần còn lại rẻ đi 4 lần. Tính chung, các tác giả cho biết pretrain nhanh hơn 3 lần trở lên.
3. Một **decoder** nhỏ nhận các patch nhìn thấy đã được mã hóa. Ở mỗi vị trí trong 147 vị trí bị giấu, nó nhận một mask token, tức một vector học được có nghĩa là "bị thiếu", cộng với một positional embedding cho biết chỗ trống nằm ở đâu. Nó cho ra pixel của mọi patch.
4. Loss là sai số bình phương trung bình giữa pixel dự đoán và pixel thật, **chỉ trên các patch bị che**. Trước khi so sánh, pixel thật của mỗi patch được dịch chuyển và co giãn về trung bình 0 và phương sai 1. Trong bài báo, cách này cho đặc trưng tốt hơn.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-mae.png" alt="Sơ đồ: một ảnh đầu vào chụp con hồng hạc được cắt thành lưới 5 x 5 patch, phần lớn bị tô xám vì bị che. Vài patch nhìn thấy được đi vào một encoder lớn, cho ra một cột ngắn các token đã mã hóa. Các token này được đặt lại xen giữa các mask token màu xám trong một chuỗi đủ độ dài, và một decoder nhỏ biến chuỗi đó thành đầy đủ các patch tạo nên ảnh đích được tái tạo." width="520" loading="lazy">
<figcaption>Hình 9. Kiến trúc MAE. Phần lớn patch bị che (xám); encoder chỉ thấy các patch nhìn thấy được, nên nó chỉ xử lý một phần tư chuỗi. Mask token chỉ được chèn vào trước decoder nhỏ, vốn tái tạo pixel của toàn bộ ảnh; loss được tính trên các patch bị che.
<span class="nb-credit">Nguồn: He et al. (2021), <a href="https://arxiv.org/abs/2111.06377">Masked Autoencoders Are Scalable Vision Learners</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

Sau khi pretrain, decoder bị bỏ đi. Một bộ phân loại tuyến tính trên đặc trưng đóng băng của MAE kém chính xác hơn so với trên đặc trưng của DINO. Để dự đoán pixel, đặc trưng còn phải lưu những chi tiết như màu sắc và bề mặt, và khó đọc ra lớp từ chúng chỉ bằng một lớp tuyến tính. Sau khi fine-tune, MAE đạt accuracy cao, kể cả với các ViT rất lớn.

Cùng ý tưởng này dùng được cho các loại dữ liệu khác. Các phần của một ví dụ càng lặp lại nhau thì càng phải giấu nhiều. Trong video, các khung hình kề nhau gần như giống hệt, nên VideoMAE giấu khoảng 90% số patch. Với giọng nói, HuBERT giấu đi các đoạn âm thanh. Nó không dự đoán chính âm thanh mà dự đoán số hiệu nhóm: trước hết các mẩu âm thanh ngắn được xếp vào các nhóm bằng phân cụm, rồi mạng dự đoán nhóm của mỗi mẩu bị giấu.

### Dự đoán đặc trưng thay vì pixel {#predicting-features-instead-of-pixels}

Từng pixel chính xác chứa nhiều chi tiết không nói gì về nội dung, chẳng hạn vị trí của mỗi ngọn cỏ. Thay vào đó, mạng có thể dự đoán *đặc trưng* của các patch bị giấu. Một số phương pháp làm như vậy:

- **iBOT** kết hợp việc che với DINO. Student thấy một ảnh có các patch bị giấu, teacher thấy toàn bộ ảnh. Với mỗi patch bị giấu, student phải dự đoán các xác suất trên các prototype mà teacher cho patch đó. Như vậy teacher biến các patch thành thứ gì đó giống như từ, và nó làm việc này tốt dần lên trong quá trình huấn luyện. Vì thế bài báo gọi nó là tokenizer trực tuyến (online tokenizer).
- **DINOv2** (Oquab et al. 2023) dùng loss DINO trên class token, loss iBOT trên các patch token, và một số hạng làm các đặc trưng trong một batch tản ra xa nhau. Nó huấn luyện trên một bộ sưu tập ảnh lớn hơn nhiều, được tuyển chọn tự động. Chỉ với một lớp tuyến tính trên đặc trưng đóng băng, nó làm tốt việc phân loại, phân đoạn (gán lớp cho từng pixel) và ước lượng độ sâu (cho biết mỗi pixel ở cách bao xa). Nhờ vậy nó trở thành một backbone thị giác đa dụng phổ biến.
- **DINOv3** (Siméoni et al. 2025) dùng một ViT 7 tỷ tham số và 1.7 tỷ ảnh. Các tác giả cho biết có một vấn đề: khi huấn luyện lâu như vậy, đặc trưng của từng patch kém đi, ngay cả khi đặc trưng của cả ảnh vẫn tốt lên. Cách giải quyết của họ, *Gram anchoring*, so mọi cặp patch trong một ảnh và giữ cho các độ tương đồng này gần với độ tương đồng mà teacher ở một thời điểm trước đó trong quá trình huấn luyện cho ra.
- **I-JEPA** và **data2vec** cũng dự đoán đặc trưng của phần bị giấu chứ không dự đoán pixel hay từ của nó.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-ibot.png" alt="Sơ đồ iBOT. Một ảnh x cho ra hai view augmentation u (xanh dương) và v (cam), mỗi view được cắt thành lưới patch. Các chuỗi token bị che, với mask token được gạch chéo, đi vào student f_s, có một head [CLS] và một head patch; các chuỗi không bị che đi vào teacher f_t, được tô màu và ghi là online tokenizer, có cùng hai head theo sau là stop-gradient. Một mũi tên EMA chỉ từ student sang teacher. Bên phải, một dấu chéo nét đứt màu xám ghi L_[CLS] so sánh đầu ra [CLS] giữa hai view, và các mũi tên cong ghi L_MIM so sánh đầu ra patch bị che của student với đầu ra patch của teacher." loading="lazy">
<figcaption>Hình 10. Khung iBOT. Hai view augmentation u và v của một ảnh bị che một phần (các patch gạch chéo) và đưa vào student f_s; teacher f_t, là trung bình trượt lũy thừa của student, nhìn các view không bị che và đóng vai online tokenizer. Có hai loss: L_[CLS], loss giữa hai view trên đầu ra [CLS] của DINO, và L_MIM, yêu cầu đầu ra patch của student tại các vị trí bị che khớp với phân phối patch của teacher cho cùng view đó.
<span class="nb-credit">Nguồn: Zhou et al. (2021), <a href="https://arxiv.org/abs/2111.07832">iBOT: Image BERT Pre-Training with Online Tokenizer</a>, Fig. 3. CC BY 4.0.</span></figcaption>
</figure>

## Dự đoán token tiếp theo cũng là self-supervision {#next-token-prediction-is-self-supervision}

Phương pháp SSL được dùng rộng rãi nhất là phương pháp đứng sau các [[Language Models|mô hình ngôn ngữ]] lớn: dự đoán token tiếp theo của một văn bản từ tất cả các token đứng trước. Với "con chó sủa", mô hình thấy "con" và phải đoán "chó", rồi thấy "con chó" và phải đoán "sủa". Nhãn chính là văn bản, dịch đi một vị trí. Viết thành công thức, quá trình huấn luyện cực đại hóa $$\sum_t \log p_\theta(w_t \mid w_{<t})$$, trong đó $$w_t$$ là token thứ $$t$$, $$w_{<t}$$ là các token đứng trước nó, và $$p_\theta$$ là xác suất mà mô hình với trọng số $$\theta$$ cho ra.

Cách này khác mô hình hóa phần bị che ở hai điểm. Mô hình chỉ thấy phần văn bản bên trái, nên nó cũng có thể viết ra văn bản mới, từng token một. Và mọi vị trí đều cho tín hiệu huấn luyện, chứ không chỉ 15% số vị trí.

Muốn dự đoán tốt token tiếp theo trong đủ loại văn bản trên web, mô hình cần ngữ pháp, kiến thức, số học và một chút lập trình. Vì vậy một mô hình đã pretrain có ích cho những bài toán rất khác nhau, thường chỉ cần chỉ dẫn viết bằng lời thay vì fine-tune ([[In-Context Learning and Prompting]]). Loss của nó cũng giảm theo một cách dự đoán được khi mô hình và dữ liệu lớn lên ([[Pretraining and Scaling Laws]]). Cũng có những mô hình dự đoán ảnh theo từng pixel hoặc từng mảnh theo cách tương tự. Nhưng để học đặc trưng ảnh, các phương pháp joint embedding và che rồi đoán vẫn là lựa chọn chính.

## Đánh giá biểu diễn SSL như thế nào {#how-ssl-representations-are-evaluated}

Một encoder self-supervised được huấn luyện để dùng cho các bài toán khác. Vì vậy người ta đánh giá nó bằng accuracy trên các bài toán có nhãn, không phải bằng loss lúc pretrain. Dù sao thì loss của các phương pháp khác nhau cũng không so sánh được, vì chúng đo những thứ khác nhau. Đây là các phép thử thường dùng, thường làm trên ImageNet:

- **Linear probe.** Đóng băng encoder, trích đặc trưng $$h(x)$$, và chỉ huấn luyện một bộ phân loại tuyến tính (logistic regression) ở trên. Cách này đo xem các ranh giới phẳng có tách được các lớp trong không gian đặc trưng hay không, tức là chúng có **tách được tuyến tính** hay không. Nó rẻ, và có ít thứ để tinh chỉnh nên việc so sánh công bằng hơn. Đây là con số được báo cáo nhiều nhất.
- **k-NN.** Không cần huấn luyện gì: phân loại một ảnh test bằng cách bỏ phiếu giữa $$k$$ ảnh huấn luyện gần nó nhất trong không gian đặc trưng, theo độ tương đồng cosine ([[k-Nearest Neighbors]]). DINO dùng $$k = 20$$, trong đó láng giềng gần hơn được tính nhiều hơn. Ở đây $$k$$ gần như là thứ duy nhất phải chọn. Phép thử này đòi hỏi nhiều hơn linear probe: các ảnh cùng lớp phải nằm gần nhau, chứ không chỉ nằm cùng một phía của ranh giới.
- **Fine-tune.** Huấn luyện tiếp mọi trọng số trên bài toán có nhãn. Cách này đo xem bộ trọng số là điểm xuất phát tốt đến đâu. Thứ hạng của các phương pháp có thể thay đổi: MAE thua DINO khi dùng linear probe nhưng đạt accuracy cao sau khi fine-tune.
- **Ít nhãn (low-shot).** Fine-tune hoặc probe với 1% hoặc 10% số nhãn, hoặc với vài ví dụ mỗi lớp. Đây là tình huống mà SSL nhắm tới: nhiều ví dụ không nhãn, ít nhãn. [[Semi-Supervised Learning]] cũng xuất phát từ tình huống đó.
- **Chuyển giao.** Lặp lại các phép thử trên những tập dữ liệu khác và bài toán khác, như phát hiện vật thể hay tìm ảnh tương tự. Một encoder đa dụng không nên chỉ được đánh giá trên tập dữ liệu mà nó đã pretrain.

<figure class="nb-fig">
<div class="nb-widget" data-widget="knn" data-config='{"layout":"blobs","k":10,"regions":true,"names":["cat","dog","car"]}'></div>
<figcaption>Thử xem: hãy coi mặt phẳng là một không gian đặc trưng 2 chiều đã đóng băng và các điểm là những ảnh huấn luyện có nhãn. Đánh giá k-NN phân loại một ảnh mới dựa vào các láng giềng của nó trong không gian này. Hãy kéo điểm truy vấn và thay đổi k. Bên trong một cụm chặt của một lớp, kết quả bỏ phiếu không đổi dù k là bao nhiêu. Ở chỗ các cụm của những lớp khác nhau chồng lên nhau, kết quả thay đổi theo k. Một encoder tốt cho ra các cụm chặt và tách biệt.</figcaption>
</figure>

### Vì sao biểu diễn chuyển giao được {#why-the-representations-transfer}

Vì sao đặc trưng học không cần nhãn lại có ích cho một bài toán có nhãn? Với các phương pháp joint embedding, câu trả lời có hai phần. Augmentation quyết định những thay đổi nào mà đặc trưng phải **bỏ qua**. Việc ngăn sụp đổ buộc đặc trưng vẫn phải phân biệt được các ảnh, nên chúng phải ghi lại điều gì đó về **phần còn lại**. Con chó vẫn là con chó sau khi cắt ảnh hay đổi ánh sáng. Vì vậy những gì đặc trưng bỏ đi không cần cho nhãn "chó", còn những gì chúng giữ lại thì có chứa phần cần thiết. Khi đó một head tuyến tính đơn giản có thể là đủ.

Nhưng augmentation phải phù hợp với bài toán. Đổi màu ngẫu nhiên dạy đặc trưng bỏ qua màu sắc. Điều này ít gây hại khi nhận dạng ô tô, nhưng rất có hại khi phân biệt quả chín với quả xanh. Tương tự, đặc trưng bỏ qua phép xoay thì không phân biệt được số 6 với số 9. Các phương pháp che rồi đoán và dự đoán token tiếp theo không cần những lựa chọn như vậy.

Lý do thứ hai đúng với mọi phương pháp SSL. Vì không cần nhãn, pretrain có thể dùng nhiều ví dụ hơn hẳn, và đa dạng hơn, so với mọi tập dữ liệu có nhãn. Đặc trưng học từ dữ liệu đa dạng cũng thường ít bị ảnh hưởng hơn khi dữ liệu test khác dữ liệu huấn luyện ([[Distribution Shift]]).

## Sụp đổ hoàn toàn và sụp đổ chiều {#complete-and-dimensional-collapse}

Sụp đổ có hai mức độ:

- **Sụp đổ hoàn toàn**: mọi embedding là (gần như) cùng một vector. Một bộ phân loại dùng chúng chỉ có thể đoán bừa.
- **Sụp đổ chiều**: các embedding có $$d$$ con số nhưng chỉ thay đổi theo một vài hướng, giống như các điểm trong không gian nhưng đều nằm trên một đường thẳng. Encoder vẫn dùng được, nhưng phần lớn các chiều của nó không mang thêm điều gì mới. Điều này xảy ra cả ở các phương pháp contrastive (Jing et al. 2022). Hai nguyên nhân là augmentation mạnh và xu hướng của gradient descent trong mạng sâu làm co lại những hướng ít được dùng.

Để nhận ra một trong hai, hãy hỏi embedding thay đổi bao nhiêu theo mỗi hướng. Lấy embedding $$z_1, \dots, z_n$$ của $$n$$ ảnh không dùng khi huấn luyện, rồi tính ma trận hiệp phương sai của chúng, $$C = \frac{1}{n-1} \sum_i (z_i - \bar z)(z_i - \bar z)^\top$$, như trong VICReg. Các [[Eigenvalues and Eigenvectors|vector riêng]] của nó là những hướng biến thiên chính mà [[Principal Component Analysis|PCA]] tìm ra, và mỗi trị riêng là phương sai theo một hướng đó. Sắp xếp các trị riêng từ lớn đến nhỏ rồi vẽ ra. Dãy này gọi là **phổ** (spectrum). Những hướng có trị riêng gần 0 là không được dùng. Trục trong Hình 11 là trục logarit, vì các giá trị chênh nhau tới cả triệu lần.

<figure class="nb-fig">
<svg viewBox="0 0 520 280" width="520" role="img" aria-label="Phổ trị riêng của ma trận hiệp phương sai embedding trên thang log cho một encoder bình thường, sụp đổ chiều và sụp đổ hoàn toàn">
<line class="ax" x1="60" y1="230" x2="440" y2="230"/><line class="ax" x1="60" y1="30" x2="60" y2="230"/>
<line class="grid" x1="60" y1="43.3" x2="440" y2="43.3"/><text class="ts" x="54" y="47.3" text-anchor="end">10⁰</text>
<line class="grid" x1="60" y1="96.7" x2="440" y2="96.7"/><text class="ts" x="54" y="100.7" text-anchor="end">10⁻²</text>
<line class="grid" x1="60" y1="150.0" x2="440" y2="150.0"/><text class="ts" x="54" y="154.0" text-anchor="end">10⁻⁴</text>
<line class="grid" x1="60" y1="203.3" x2="440" y2="203.3"/><text class="ts" x="54" y="207.3" text-anchor="end">10⁻⁶</text>
<text class="ts tc" x="60.0" y="246">1</text>
<text class="ts tc" x="102.2" y="246">8</text>
<text class="ts tc" x="150.5" y="246">16</text>
<text class="ts tc" x="247.0" y="246">32</text>
<text class="ts tc" x="343.5" y="246">48</text>
<text class="ts tc" x="440.0" y="246">64</text>
<text class="t tc" x="250.0" y="268">chỉ số trị riêng (xếp giảm dần)</text>
<text class="t" x="10" y="18">phương sai theo từng hướng</text>
<path class="c1 thick" d="M60.0,43.6 L66.0,45.2 L72.1,47.3 L78.1,49.2 L84.1,51.3 L90.2,52.8 L96.2,55.1 L102.2,56.5 L108.3,58.7 L114.3,60.5 L120.3,62.6 L126.3,64.4 L132.4,66.2 L138.4,68.5 L144.4,70.4 L150.5,72.4 L156.5,73.7 L162.5,76.1 L168.6,78.1 L174.6,80.2 L180.6,81.7 L186.7,84.2 L192.7,85.9 L198.7,87.5 L204.8,89.8 L210.8,91.7 L216.8,93.5 L222.9,95.6 L228.9,97.7 L234.9,99.4 L241.0,101.1 L247.0,103.3 L253.0,105.2 L259.0,107.7 L265.1,109.1 L271.1,111.5 L277.1,112.8 L283.2,114.6 L289.2,116.7 L295.2,118.9 L301.3,120.3 L307.3,122.2 L313.3,124.6 L319.4,126.0 L325.4,128.2 L331.4,130.7 L337.5,131.8 L343.5,134.4 L349.5,136.1 L355.6,138.2 L361.6,140.0 L367.6,142.3 L373.7,144.3 L379.7,145.6 L385.7,148.2 L391.7,150.3 L397.8,152.0 L403.8,153.6 L409.8,155.7 L415.9,157.6 L421.9,159.2 L427.9,161.1 L434.0,163.2 L440.0,165.1"/>
<path class="c2 thick" d="M60.0,50.8 L66.0,51.0 L72.1,51.3 L78.1,51.6 L84.1,51.7 L90.2,51.7 L96.2,51.9 L102.2,52.3 L108.3,201.0 L114.3,201.0 L120.3,201.2 L126.3,201.3 L132.4,201.4 L138.4,201.5 L144.4,201.6 L150.5,201.7 L156.5,201.8 L162.5,201.9 L168.6,202.0 L174.6,202.0 L180.6,202.2 L186.7,202.2 L192.7,202.4 L198.7,202.5 L204.8,202.5 L210.8,202.6 L216.8,202.7 L222.9,202.7 L228.9,202.8 L234.9,202.9 L241.0,203.0 L247.0,203.1 L253.0,203.2 L259.0,203.3 L265.1,203.3 L271.1,203.4 L277.1,203.5 L283.2,203.5 L289.2,203.6 L295.2,203.7 L301.3,203.8 L307.3,203.9 L313.3,204.0 L319.4,204.1 L325.4,204.1 L331.4,204.2 L337.5,204.3 L343.5,204.3 L349.5,204.4 L355.6,204.5 L361.6,204.6 L367.6,204.7 L373.7,204.8 L379.7,204.9 L385.7,205.0 L391.7,205.1 L397.8,205.2 L403.8,205.3 L409.8,205.4 L415.9,205.5 L421.9,205.6 L427.9,205.8 L434.0,205.8 L440.0,205.9"/>
<path class="cm thick" d="M60.0,200.8 L66.0,201.0 L72.1,201.0 L78.1,201.1 L84.1,201.2 L90.2,201.3 L96.2,201.4 L102.2,201.5 L108.3,201.6 L114.3,201.7 L120.3,201.8 L126.3,201.8 L132.4,202.0 L138.4,202.0 L144.4,202.1 L150.5,202.2 L156.5,202.2 L162.5,202.3 L168.6,202.4 L174.6,202.5 L180.6,202.6 L186.7,202.6 L192.7,202.7 L198.7,202.8 L204.8,202.8 L210.8,202.9 L216.8,203.0 L222.9,203.1 L228.9,203.2 L234.9,203.2 L241.0,203.3 L247.0,203.3 L253.0,203.4 L259.0,203.5 L265.1,203.6 L271.1,203.7 L277.1,203.8 L283.2,203.9 L289.2,203.9 L295.2,204.0 L301.3,204.0 L307.3,204.2 L313.3,204.2 L319.4,204.3 L325.4,204.3 L331.4,204.4 L337.5,204.5 L343.5,204.6 L349.5,204.7 L355.6,204.8 L361.6,204.9 L367.6,205.0 L373.7,205.0 L379.7,205.1 L385.7,205.2 L391.7,205.2 L397.8,205.4 L403.8,205.4 L409.8,205.5 L415.9,205.7 L421.9,205.8 L427.9,206.1 L434.0,206.2 L440.0,206.3"/>
<text class="t" x="241.0" y="91.1">bình thường</text>
<text class="t" x="118.3" y="182.0">sụp đổ chiều (còn 8 hướng)</text>
<text class="t" x="241.0" y="223.3">sụp đổ hoàn toàn (đều rất nhỏ)</text>
</svg>
<figcaption>Hình 11. Phổ hiệp phương sai của ba tập embedding nhân tạo 64 chiều (mỗi tập 4,000 vector ngẫu nhiên, tạo ra để minh họa ba dạng). Bình thường: phương sai giảm chậm và trải trên nhiều hướng. Sụp đổ chiều: 8 hướng mang gần như toàn bộ phương sai, các hướng còn lại chỉ chứa một chút nhiễu thêm vào, khoảng 10⁻⁶. Sụp đổ hoàn toàn: mọi hướng chỉ chứa phần nhiễu này, nên tổng phương sai nhỏ hơn trường hợp bình thường khoảng 10⁵ lần.</figcaption>
</figure>

Ghi lại cả một đồ thị nhiều lần trong lúc huấn luyện thì bất tiện, nên người ta ghi lại một con số tóm tắt nó. Có hai lựa chọn phổ biến. Hãy ghi lại một trong hai trong mọi lần chạy SSL, vì chỉ riêng loss không cho thấy sự sụp đổ: chẳng hạn trong BYOL, một encoder đang sụp đổ có loss rất thấp.

**Hạng hiệu dụng (effective rank)** đếm gần đúng xem có bao nhiêu hướng đang được dùng. Nó xuất phát từ các giá trị kỳ dị $$\sigma_1, \sigma_2, \dots$$ của bảng embedding, mỗi hàng là một ảnh ([[Singular Value Decomposition]]). Sai khác một hệ số chung, chúng là căn bậc hai của các trị riêng ở trên. Chia chúng cho tổng của chúng, $$p_k = \sigma_k / \sum_j \sigma_j$$, để chúng thành các tỉ lệ có tổng bằng 1, rồi tính $$\exp(-\sum_k p_k \log p_k)$$, tức hàm mũ của [[Entropy|entropy]] của chúng. Nếu bốn hướng có tỉ lệ bằng nhau là 0.25, entropy là $$\log 4$$ và kết quả là 4. Nếu các tỉ lệ là 0.5, 0.5, 0 và 0, entropy là $$\log 2$$ và kết quả là 2. Với các phổ trong Hình 11, nó vào khoảng 32 cho trường hợp bình thường và 8.6 cho sụp đổ chiều. Garrido et al. (2023), những người gọi đại lượng này là RankMe, nhận thấy khi huấn luyện một phương pháp với các thiết lập khác nhau, thiết lập nào có hạng hiệu dụng cao hơn thì thường cũng cho accuracy cao hơn ở các bài toán về sau. Vì vậy nó giúp chọn thiết lập mà không cần nhãn nào.

Hạng hiệu dụng chỉ nhìn vào tỉ lệ chứ không nhìn vào độ lớn. Khi sụp đổ hoàn toàn, cả 64 hướng đều có cùng một chút nhiễu rất nhỏ, nên các tỉ lệ bằng nhau và hạng hiệu dụng gần 64, trông như hoàn hảo. Vì vậy luôn phải kiểm tra cả tổng phương sai (tổng các trị riêng).

**Độ lệch chuẩn của từng tọa độ** rẻ hơn, và bài báo SimSiam dùng cách này. Trước hết chia mọi đầu ra cho độ dài của nó, để tất cả có độ dài 1. Bình phương của $$d$$ tọa độ trong một vector như vậy cộng lại bằng 1, nên trung bình mỗi bình phương là $$1/d$$. Nếu các vector hướng đều về mọi phía, mỗi tọa độ có trung bình 0, và độ lệch chuẩn của nó khoảng $$1/\sqrt{d}$$. Với $$d = 2048$$, con số đó khoảng 0.022. Nếu mọi đầu ra là cùng một vector, độ lệch chuẩn bằng 0. Vậy một lần chạy bình thường giữ ở gần $$1/\sqrt{d}$$, còn một lần chạy đang sụp đổ thì giảm về 0.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">MAE chia một ảnh 256 x 256 thành các patch 16 x 16 và che 75% số patch. Encoder nhìn thấy bao nhiêu patch, và ma trận attention của nó nhỏ hơn bao nhiêu lần so với khi dùng hết các patch?</summary>

Mỗi cạnh có $$256 / 16 = 16$$ patch, nên ảnh có $$16 \times 16 = 256$$ patch, và encoder chỉ thấy 25% trong số đó, tức 64 patch. Ma trận attention có một phần tử cho mỗi cặp token, nên nó giảm từ $$256^2 = 65{,}536$$ xuống $$64^2 = 4{,}096$$ phần tử, ít hơn 16 lần. Các lớp xử lý riêng từng token thì rẻ hơn 4 lần (xem [Masked autoencoder (MAE)](#masked-autoencoders-mae)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao không thể huấn luyện một phương pháp joint embedding chỉ bằng loss bất biến $$\lVert f(x_1) - f(x_2) \rVert^2$$?</summary>

Một encoder hằng $$f(x) = c$$ làm loss bằng đúng 0, tức cực tiểu toàn cục, nhưng lại không mang chút thông tin nào về đầu vào. Vì thế mọi phương pháp joint embedding đều thêm một thứ gì đó để chống lại điều này: mẫu âm, một student và một teacher được xử lý khác nhau, hoặc một mức phạt khi các chiều không thay đổi hay sao chép nhau (xem [Joint embedding và vấn đề sụp đổ](#joint-embeddings-and-the-collapse-problem)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Phương pháp A kết thúc pretraining với loss thấp hơn phương pháp B. Như vậy có nghĩa là đặc trưng của A tốt hơn không?</summary>

Không. Loss của các phương pháp SSL khác nhau đo những thứ khác nhau nên không so sánh được, và ngay trong một phương pháp, loss thấp vẫn có thể là dấu hiệu sụp đổ. Hãy so sánh các encoder bằng accuracy trên cùng một bài toán có nhãn, với linear probe, k-NN, fine-tuning, hoặc chỉ với một ít nhãn (xem [Đánh giá biểu diễn SSL như thế nào](#how-ssl-representations-are-evaluated)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn pretrain một encoder contrastive với colour jitter mạnh, rồi dùng nó để phân biệt trái cây chín và chưa chín. Điều gì có thể sai?</summary>

Các phép augmentation quy định những gì đặc trưng học cách bỏ qua. Colour jitter mạnh khiến đặc trưng không nhạy với màu sắc, mà màu lại chính là dấu hiệu cho biết trái cây đã chín hay chưa, nên linear probe có thể cho kết quả kém. Với bài toán kiểu này, hãy giảm hoặc bỏ augmentation màu, hoặc dùng một phương pháp che rồi đoán, vốn không dạy đặc trưng bỏ qua màu sắc (xem [Vì sao biểu diễn chuyển giao được](#why-the-representations-transfer)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một teacher EMA dùng momentum $$m = 0.99$$. Nó lấy trung bình trên khoảng bao nhiêu bước gần đây của student, và sau bao nhiêu bước thì trọng số của một student giảm còn một nửa?</summary>

Tuổi trung bình của các student được lấy trung bình là $$m/(1-m) = 0.99/0.01 = 99$$, khoảng 100 bước. Trọng số của một student được nhân với 0.99 ở mỗi bước, nên nó giảm một nửa sau $$\ln 0.5 / \ln 0.99 \approx 69$$ bước (xem [Phép cập nhật EMA và thứ mà nó lấy trung bình](#the-ema-update-and-what-it-averages)).

</details>

## Tìm hiểu thêm {#learn-more}

- Lilian Weng, Lil'Log: hai bài [Self-Supervised Representation Learning](https://lilianweng.github.io/posts/2019-11-10-self-supervised/) (pretext task) và [Contrastive Representation Learning](https://lilianweng.github.io/posts/2021-05-31-contrastive/) (SimCLR, MoCo, BYOL, Barlow Twins và nhiều phương pháp khác) dẫn bạn đi lần lượt qua các phương pháp trong bài này.
- [Grill et al., BYOL](https://arxiv.org/abs/2006.07733): predictor, nhãn đích EMA và lịch của nó; các thí nghiệm ablation về điều gì ngăn sụp đổ.
- [Caron et al., DINO](https://arxiv.org/abs/2104.14294): căn giữa và làm sắc, multi-crop, và các bản đồ attention tự phân đoạn vật thể.
- [Zbontar et al., Barlow Twins](https://arxiv.org/abs/2103.03230) và [Bardes et al., VICReg](https://arxiv.org/abs/2105.04906): các hàm mất mát giảm dư thừa, mỗi bài chỉ một trang toán.
- [He et al., Masked Autoencoders](https://arxiv.org/abs/2111.06377): nghiên cứu về tỉ lệ che và thiết kế encoder–decoder bất đối xứng.
- [Devlin et al., BERT](https://arxiv.org/abs/1810.04805) và [Oquab et al., DINOv2](https://arxiv.org/abs/2304.07193): masked language modelling, và công thức quy mô lớn cho đặc trưng ảnh đóng băng đa dụng.
- Balestriero et al., "A Cookbook of Self-Supervised Learning" (2023): một bản tổng quan thực hành về các họ phương pháp, siêu tham số và các kiểu thất bại của chúng.
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): Quyển 1, chương về học với ít ví dụ có nhãn.
