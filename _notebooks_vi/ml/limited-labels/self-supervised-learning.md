---
title: Self-Supervised Learning
subtitle: "Học tự giám sát"
updated: 2027-01-01
order: 2
tags: [limited-labels, representation-learning]
aliases: [SSL, Self-Supervision, Pretext Tasks, Masked Autoencoders, MAE, DINO, BYOL]
---

> **Vì sao quan trọng?** Nhãn thì hiếm và đắt; ảnh, văn bản, âm thanh và video thô thì gần như miễn phí. Self-supervised learning tự tạo ra tín hiệu huấn luyện từ chính dữ liệu (che đi một phần rồi đoán lại, hoặc đưa ra hai phiên bản của cùng một mẫu và yêu cầu chúng khớp nhau) để huấn luyện một encoder; sau đó các đặc trưng của encoder này giải được nhiều bài toán có nhãn chỉ với ít dữ liệu có nhãn. Mọi mô hình ngôn ngữ lớn và phần lớn các backbone thị giác và giọng nói hiện đại đều được pretrain theo cách này.

**Cần biết trước:** [[Transfer Learning]] · [[Contrastive Learning]] · [[Embeddings]] · [[Vision Transformer]] · [[Language Models]] · [[Cross-Entropy and KL Divergence]] · [[Eigenvalues and Eigenvectors]]<br>**Đọc tiếp:** [[Semi-Supervised Learning]] · [[Multiple Instance Learning]] · [[Distribution Shift]]
{: .nb-path}

## Nhãn lấy từ chính dữ liệu {#labels-from-the-data-itself}

Một bộ phân loại có giám sát cần các cặp $$(x, y)$$, và phải có người viết ra từng $$y$$. Self-supervised learning (SSL, học tự giám sát) lấy nhãn đích chỉ từ $$x$$. Ba ví dụ sau cho thấy cách làm chung:

- **Văn bản.** Xóa một từ khỏi câu và yêu cầu mô hình điền lại. Từ bị xóa chính là nhãn, và trên web có hàng nghìn tỉ từ như thế.
- **Ảnh.** Cắt cùng một bức ảnh hai lần, đổi màu một chút, rồi yêu cầu mạng nhận ra hai mảnh cắt đến từ cùng một ảnh. Nhãn là "cùng ảnh hay không", và ta biết sẵn nhãn này nhờ cách tạo ra dữ liệu.
- **Giọng nói và video.** Che đi một đoạn âm thanh hoặc một số khung hình video, rồi dự đoán phần bị che từ ngữ cảnh xung quanh.

Nói một cách hình thức, SSL định nghĩa một phép biến đổi biến một ví dụ không nhãn $$x$$ thành một đầu vào và một nhãn đích, $$(\tilde x, t) = T(x)$$, rồi huấn luyện bằng một hàm mất mát có giám sát bình thường trên các cặp này. Không ai quan tâm đến bản thân bài toán đó; không ai cần một mô hình chuyên điền từ còn thiếu. Điều quan trọng là **biểu diễn (representation)** mà mạng buộc phải xây dựng để giải nó: muốn điền vào "con ___ sủa người đưa thư", mạng phải biết về loài chó; muốn ghép hai mảnh cắt của một bức ảnh, mạng phải nhận ra vật thể chứ không chỉ nhìn pixel. Sau bước **pretraining** này, mạng (hoặc phần encoder của nó) được dùng lại cho những bài toán mà ta thật sự có nhãn, thường với số nhãn ít hơn nhiều so với khi huấn luyện từ đầu ([[Transfer Learning]]).

Các phương pháp khác nhau ở chỗ $$T$$ là gì. Phần còn lại của bài này đi qua bốn họ phương pháp, gần đúng theo thứ tự lịch sử: pretext task thiết kế thủ công, contrastive learning, self-distillation và giảm dư thừa (redundancy reduction), cuối cùng là dự đoán phần bị che hoặc token tiếp theo.

## Các pretext task thời đầu {#early-pretext-tasks}

Các phương pháp SSL sâu đầu tiên cho ảnh (2015 đến 2018) nghĩ ra một câu đố, gọi là **pretext task** (bài toán phụ đặt ra chỉ để học), rồi huấn luyện một bộ phân loại để giải nó:

- **Vị trí tương đối** (Doersch et al.): cho xem hai mảnh của một bức ảnh và dự đoán mảnh thứ hai nằm ở đâu so với mảnh thứ nhất (8 vị trí có thể).
- **Ghép hình (jigsaw)** (Noroozi và Favaro): cắt ảnh thành lưới 3 x 3 ô, xáo trộn các ô theo một hoán vị thuộc một tập con cố định trong $$9! = 362{,}880$$ hoán vị, rồi dự đoán hoán vị nào đã được dùng.
- **Xoay ảnh** (Gidaris et al.): xoay ảnh 0°, 90°, 180° hoặc 270° và dự đoán góc xoay, tức là phân loại 4 lớp. Để biết phía nào là phía trên, mạng phải nhận ra vật thể: bầu trời ở trên, bàn chân ở dưới, chữ viết từ trái sang phải.
- **Tô màu**: dự đoán các kênh màu từ ảnh xám.

Hình 1 minh họa bài toán xoay ảnh: các nhãn từ 0 đến 3 đến từ phép biến đổi đã áp dụng, không phải do ai gán.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-rotation-pretext.png" alt="Sơ đồ: một bức ảnh chú chim xanh đậu trên cành được xoay 0, 90, 180 và 270 độ, cho ra bốn ảnh X0 đến X3. Mỗi ảnh đã xoay đi qua cùng một mô hình ConvNet F, và mục tiêu với mỗi ảnh là cực đại hóa xác suất của đúng lớp góc xoay, y = 0, 1, 2 hoặc 3." width="600" loading="lazy">
<figcaption>Hình 1. Pretext task xoay ảnh. Mỗi ảnh huấn luyện được xoay theo một trong bốn góc, và mạng được huấn luyện bằng cross-entropy thông thường để nói ra góc nào đã được áp dụng. Muốn phân biệt một con chim lộn ngược với một con chim đứng thẳng, mạng phải biết chim, cành cây và bầu trời trông như thế nào, nên các đặc trưng học được cho câu đố 4 lớp này có ích cho việc nhận dạng.
<span class="nb-credit">Nguồn: Gidaris, Singh &amp; Komodakis (2018), <a href="https://arxiv.org/abs/1803.07728">Unsupervised Representation Learning by Predicting Image Rotations</a>, Fig. 2.</span></figcaption>
</figure>

Những cách này tốt hơn khởi tạo ngẫu nhiên nhưng kém rõ rệt so với pretrain có giám sát trên ImageNet. Điểm yếu của chúng là **lối tắt (shortcut)**: bất kỳ dấu hiệu cấp thấp nào giải được câu đố đều sẽ được học thay cho ngữ nghĩa. Mạng dự đoán vị trí tương đối đã học cách khai thác hiện tượng sắc sai (chromatic aberration) của ống kính máy ảnh (các viền màu lệch dần về phía góc ảnh) để đoán một mảnh ảnh đến từ đâu, còn các mạng giải ghép hình có thể khớp các ô dựa vào mép của chúng. Mỗi câu đố cần những biện pháp phòng vệ thủ công riêng (chừa khe giữa các ô, bỏ bớt kênh màu). Các câu đố cũng tùy tiện: chẳng có lý do có cơ sở nào để tin rằng dự đoán góc xoay sẽ tạo ra đúng những đặc trưng mà bài toán downstream (bài toán áp dụng phía sau) cần. Thế hệ tiếp theo thay câu đố bằng một nguyên lý chung: **bất biến với augmentation**.

## Joint embedding và vấn đề sụp đổ {#joint-embeddings-and-the-collapse-problem}

Lấy một ảnh $$x$$, rút ngẫu nhiên hai augmentation $$x_1 = a_1(x)$$, $$x_2 = a_2(x)$$ (cắt ngẫu nhiên, lật, đổi màu ngẫu nhiên, làm mờ), rồi yêu cầu một encoder $$f$$ ánh xạ cả hai về cùng một embedding. Những gì augmentation làm thay đổi, như màu sắc hay vị trí cắt chính xác, thì embedding phải bỏ qua; những gì chúng giữ nguyên, như danh tính của vật thể, thì embedding được phép mã hóa. Ý tưởng **joint embedding** (embedding kết hợp) này là nền tảng của contrastive learning, BYOL, DINO, Barlow Twins và VICReg.

Hàm mất mát hiển nhiên nhất là bình phương khoảng cách giữa hai embedding,

$$
\mathcal{L}_{\text{inv}}(f) = \mathbb{E}_{x,\, a_1,\, a_2} \big\lVert f(a_1(x)) - f(a_2(x)) \big\rVert^2 .
$$

Nó có một lỗi chết người. Bình phương chuẩn không bao giờ âm, nên $$\mathcal{L}_{\text{inv}} \ge 0$$ với mọi encoder. Giờ hãy lấy encoder hằng $$f(x) = c$$ với mọi $$x$$:

$$
\mathcal{L}_{\text{inv}}(c) = \mathbb{E} \lVert c - c \rVert^2
$$

$$
= 0 .
$$

Vậy ánh xạ hằng đạt cực tiểu toàn cục, và gradient descent có thể dễ dàng tìm ra nó: chỉ cần co dần mọi trọng số về một đầu ra không phụ thuộc đầu vào là loss giảm ở mọi bước. Điều tương tự đúng với phiên bản cosine $$-\cos(f(x_1), f(x_2))$$, có cực tiểu $$-1$$ cũng đạt được bởi bất kỳ hướng hằng nào. Đây là **sụp đổ hoàn toàn (complete collapse)**: một encoder ánh xạ mọi thứ về một điểm thì bất biến một cách hoàn hảo và vô dụng một cách hoàn hảo.

Vì vậy mọi phương pháp joint embedding đều gồm một số hạng bất biến cộng với một cơ chế nào đó để loại trừ nghiệm tầm thường. Có ba cơ chế chính:

1. **Mẫu âm (negative)** đẩy embedding của các ảnh khác nhau ra xa nhau (contrastive learning).
2. **Bất đối xứng trong kiến trúc**: một predictor và một stop-gradient, thường kèm một teacher thay đổi chậm, giữ quá trình huấn luyện tránh xa trạng thái sụp đổ, dù trạng thái đó vẫn cực tiểu hóa loss (BYOL, SimSiam). DINO có stop-gradient và teacher nhưng không có predictor; thay vào đó, nó căn giữa và làm sắc đầu ra của teacher.
3. **Chính quy hóa phân phối embedding**: phạt trực tiếp phương sai thấp và các chiều tương quan với nhau (Barlow Twins, VICReg).

### Contrastive learning {#contrastive-learning}

Bài [[Contrastive Learning]] trình bày kỹ họ phương pháp này: loss InfoNCE là cross-entropy của softmax trên các độ tương đồng, trong đó view còn lại của cùng ảnh là lớp đúng và phần còn lại của batch đóng vai mẫu âm. Sụp đổ hoàn toàn thì bị loại trừ, vì một encoder hằng làm mọi độ tương đồng bằng nhau, và khi đó loss mắc kẹt ở mức đoán ngẫu nhiên $$\log(K+1)$$ với $$K$$ mẫu âm; một dạng nhẹ hơn, [sụp đổ chiều](#complete-and-dimensional-collapse), vẫn có thể xảy ra. Cái giá là cần rất nhiều mẫu âm (SimCLR dùng batch hàng nghìn ảnh; MoCo giữ một hàng đợi) và vấn đề mẫu âm giả: hai bức ảnh khác nhau của cùng một loại vật thể vẫn bị đẩy ra xa nhau. Hai họ phương pháp tiếp theo tránh hẳn mẫu âm.

## Self-distillation không cần mẫu âm {#self-distillation-without-negatives}

### BYOL {#byol}

BYOL (Bootstrap Your Own Latent, Grill et al. 2020) dùng hai mạng có cùng kiến trúc, như trong Hình 2. Mạng **online**, hay student, có trọng số $$\theta$$: một encoder, một projector, và thêm một MLP nhỏ gọi là **predictor** $$q_\theta$$. Mạng **target**, hay teacher, có trọng số $$\xi$$ và không có predictor. Với hai view $$x_1, x_2$$, student tạo ra $$p = q_\theta(z_\theta(x_1))$$, teacher tạo ra $$z' = z_\xi(x_2)$$, và sau khi chuẩn hóa L2 cả hai ($$\hat p = p / \lVert p \rVert$$, $$\hat z' = z' / \lVert z' \rVert$$), loss là

$$
\mathcal{L}_{\text{BYOL}} = \big\lVert \hat p - \mathrm{sg}(\hat z') \big\rVert^2
$$

$$
= 2 - 2\, \hat p^\top \hat z' ,
$$

trong đó dòng thứ hai dùng $$\lVert \hat p \rVert = \lVert \hat z' \rVert = 1$$, và $$\mathrm{sg}$$ là stop-gradient: đầu ra của teacher được coi là một nhãn đích hằng số. Loss được đối xứng hóa bằng cách hoán đổi hai view. Chỉ có $$\theta$$ được huấn luyện bằng gradient descent. Teacher bám theo student dưới dạng trung bình trượt lũy thừa (exponential moving average, EMA).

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
<figcaption>Hình 2. Self-distillation trong BYOL. Hai view của một ảnh đi qua student (xanh dương) và teacher (cam). Student có thêm một predictor và nhận toàn bộ gradient; đầu ra của teacher là nhãn đích cố định (stop-gradient), và trọng số của teacher là trung bình trượt lũy thừa của trọng số student. DINO có cùng bố cục nhưng không có predictor, dùng softmax trên K prototype ở cả hai phía và loss cross-entropy.</figcaption>
</figure>

Bài báo BYOL vẽ hai mạng theo từng tầng xử lý (Hình 3).

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-byol.png" alt="Sơ đồ kiến trúc BYOL. Một ảnh đầu vào x được biến thành hai view v và v' bởi các augmentation t và t'. Hàng trên, mạng online: v đi qua f_theta thành biểu diễn y_theta, qua g_theta thành projection z_theta, và qua q_theta thành dự đoán q_theta(z_theta). Hàng dưới, mạng target: v' đi qua f_xi thành y'_xi và qua g_xi thành z'_xi, sau đó một stop-gradient cho ra sg(z'_xi). Một mũi tên nét đứt ghi loss nối dự đoán với nhãn đích." loading="lazy">
<figcaption>Hình 3. BYOL theo hình vẽ trong bài báo gốc. Mạng online (phía trên, trọng số θ) biến một view v thành biểu diễn y_θ, projection z_θ và dự đoán q_θ(z_θ); mạng target (phía dưới, trọng số ξ, là trung bình trượt lũy thừa của θ) biến view còn lại v′ thành z′_ξ, và loss kéo dự đoán đã chuẩn hóa về phía sg(z′_ξ). Sau khi huấn luyện, chỉ giữ lại encoder f_θ, và y_θ là biểu diễn được dùng.
<span class="nb-credit">Nguồn: Grill et al. (2020), <a href="https://arxiv.org/abs/2006.07733">Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning</a>, Fig. 2.</span></figcaption>
</figure>

### Phép cập nhật EMA và thứ mà nó lấy trung bình {#the-ema-update-and-what-it-averages}

Student thay đổi ở mỗi bước, và đầu ra của nó có nhiễu. Nếu teacher là bản sao y hệt, nhãn đích cũng sẽ nhảy lung tung như vậy. Vì thế, sau mỗi bước optimizer trên $$\theta$$, teacher chỉ dịch một phần nhỏ quãng đường về phía student. Với momentum $$m \in [0, 1)$$:

$$
\xi_t = m\, \xi_{t-1} + (1 - m)\, \theta_t .
$$

Hãy theo dõi một trọng số với $$m = 0.9$$. Teacher đang là 0.50 và student nhảy lên 1.00: giá trị mới của teacher là $$0.9 \cdot 0.50 + 0.1 \cdot 1.00 = 0.55$$. Student tụt xuống 0.80: teacher thành $$0.9 \cdot 0.55 + 0.1 \cdot 0.80 = 0.575$$. Student dịch 0.20, còn teacher chỉ dịch 0.025.

**Những student nào nằm trong phép trung bình?** Thay $$\xi_{t-1}$$ bằng chính công thức của nó, rồi cứ thế tiếp tục:

$$
\xi_t = (1 - m)\, \theta_t + m \big[ (1 - m)\, \theta_{t-1} + m\, \xi_{t-2} \big]
$$

$$
= (1 - m) \big[ \theta_t + m\, \theta_{t-1} + m^2 \theta_{t-2} + \dots + m^{t-1} \theta_1 \big] + m^t \xi_0 .
$$

Vậy teacher là trung bình có trọng số của tất cả các student trong quá khứ. Student cách đây $$k$$ bước có trọng số $$(1 - m) m^k$$: với $$m = 0.9$$, các trọng số là 0.1, 0.09, 0.081, v.v. Tổng của chúng tiến về 1 khi $$t \to \infty$$ (chuỗi cấp số nhân: $$(1-m) \sum_k m^k = 1$$).

**Nó nhìn lại bao xa?** "Tuổi" trung bình của các student trong phép trung bình là $$\sum_k k (1-m) m^k = m / (1 - m) \approx 1/(1-m)$$ bước. BYOL bắt đầu với $$m = 0.996$$, tức một cửa sổ khoảng 250 bước (một trọng số giảm còn một nửa sau $$\ln 0.5 / \ln 0.996 \approx 173$$ bước). Sau đó nó tăng $$m$$ lên 1 theo lịch cosine, nên cuối quá trình teacher đứng yên.

Từ đó có hai hệ quả:

- Nhãn đích thay đổi chậm, nên student đuổi theo một mục tiêu ổn định chứ không phải đầu ra nhiễu của chính nó.
- Teacher là một tổ hợp (ensemble) của các student gần đây, nên nó thường cho kết quả tốt hơn student. Lấy trung bình trọng số và Mean Teacher trong bài [[Semi-Supervised Learning]] dùng cùng ý tưởng này.

### Vì sao BYOL và SimSiam không sụp đổ {#why-byol-and-simsiam-do-not-collapse}

Encoder hằng vẫn cho loss bằng 0, vậy tại sao quá trình huấn luyện không tìm tới nó? Hàm loss không hề cấm nó. Thứ ngăn sụp đổ là cách các trọng số được cập nhật, và có hai thành phần then chốt: predictor và stop-gradient.

**Thí nghiệm cho thấy gì.** SimSiam (Chen và He, 2021) là BYOL với $$m = 0$$: teacher chính là student, nhưng có stop-gradient ở nhánh nhãn đích. Như vậy chỉ còn lại đúng hai thành phần để kiểm tra:

- Có cả hai, nó học được đặc trưng tốt.
- Bỏ stop-gradient, nó sụp đổ ngay lập tức.
- Bỏ predictor, nó cũng sụp đổ.

**Một cách để hiểu.** Các tác giả mô tả việc huấn luyện như hai bước luân phiên, khá giống [[k-Means Clustering]], vốn luân phiên giữa gán các điểm vào tâm và dời các tâm. Cho mỗi ảnh $$x$$ một vector đích riêng $$\eta_x$$ và xét loss

$$
\mathcal{L}(\theta, \eta) = \mathbb{E}_{x, a} \big\lVert F_\theta(a(x)) - \eta_x \big\rVert^2 .
$$

1. **Giữ nguyên mạng và chọn nhãn đích.** Nhãn đích tốt nhất cho một ảnh là trung bình các embedding của nó qua mọi augmentation, $$\eta_x = \mathbb{E}_a [F_\theta(a(x))]$$. Nếu ba bản cắt của một bức ảnh cho 1.0, 1.2 và 1.7 ở một tọa độ nào đó, nhãn đích ở tọa độ này là 1.3.
2. **Giữ nguyên nhãn đích và cải thiện mạng.** Đi một bước gradient đưa các embedding về phía những nhãn đích đó.

Ở bước 2, nhãn đích không được di chuyển, và stop-gradient làm đúng việc đó. Nếu không có nó, gradient còn có thể giảm loss bằng cách dời mọi nhãn đích lại gần nhau, tức là đi về phía sụp đổ. Ở bước 1, SimSiam không tính trung bình đầy đủ. Nó dùng embedding của một augmentation ngẫu nhiên, và predictor học cách bù phần chênh lệch.

**Những gì biết thêm.** Tian et al. (2021) phân tích mạng tuyến tính và cho thấy trọng số của predictor căn theo cấu trúc tương quan của các embedding, nhờ đó các hướng hữu ích không bị triệt tiêu. Không lập luận nào chứng minh rằng sụp đổ không bao giờ xảy ra, và nó vẫn xảy ra khi thiết lập không ổn:

- Trong phân tích tuyến tính, weight decay quá mạnh khiến sụp đổ là không tránh khỏi.
- BYOL khi bỏ trung bình trượt sẽ sụp đổ nếu predictor học quá chậm.
- SimSiam mất một phần số chiều của embedding khi mạng quá nhỏ so với tập dữ liệu (Li et al. 2022).

Vì vậy hãy theo dõi nó, như mô tả ở cuối bài này.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-simsiam.png" alt="Sơ đồ SimSiam. Một ảnh x cho ra hai view x1 và x2. Mỗi view đi qua một encoder f dùng chung trọng số. Bên trái, một predictor h nối tiếp encoder; mũi tên từ predictor và từ encoder bên phải gặp nhau ở chữ similarity. Một mũi tên nét đứt có dấu gạch chéo ở nhánh bên phải được ghi stop-grad." width="440" loading="lazy">
<figcaption>Hình 4. SimSiam. Hai view augmentation x₁ và x₂ của một ảnh đi qua cùng một encoder f; một predictor h ở một bên cố gắng khớp với đầu ra của bên kia, vốn được coi là hằng số (stop-grad). Loss được đối xứng hóa bằng cách hoán đổi hai view. Không có encoder momentum và không có mẫu âm: chỉ riêng predictor và stop-gradient đã đủ ngăn sụp đổ.
<span class="nb-credit">Nguồn: Chen and He (2020), <a href="https://arxiv.org/abs/2011.10566">Exploring Simple Siamese Representation Learning</a>, Fig. 1.</span></figcaption>
</figure>

### DINO {#dino}

DINO (self-DIstillation with NO labels, Caron et al. 2021) giữ teacher EMA nhưng thay đổi đầu ra. Cả hai mạng đều kết thúc bằng một head cho ra $$K$$ logit (65,536 trong bài báo), được biến thành một phân phối trên $$K$$ "prototype" học được bằng softmax. Student được huấn luyện để khớp với phân phối của teacher bằng cross-entropy:

$$
\mathcal{L}_{\text{DINO}} = - \sum_{k=1}^{K} P_t(x_1)_k \log P_s(x_2)_k ,
$$

$$
P_s(x) = \mathrm{softmax}\big(g_\theta(x) / \tau_s\big), \qquad P_t(x) = \mathrm{softmax}\big((g_\xi(x) - c) / \tau_t\big) .
$$

Không có predictor. Hai thao tác trên teacher ngăn sụp đổ, mỗi thao tác chặn một trong hai cách mà đầu ra softmax có thể sụp đổ:

- **Căn giữa (centering).** Logit của teacher được trừ đi một trung bình trượt $$c$$, $$c \leftarrow m_c\, c + (1 - m_c) \frac{1}{B} \sum_{b} g_\xi(x_b)$$ với $$m_c = 0.9$$. Nếu một prototype bắt đầu thắng với mọi ảnh, logit của nó cũng tăng trong trung bình của batch, và phép trừ trung bình xóa đi lợi thế đó. Căn giữa ngăn **sụp đổ one-hot** (mọi ảnh rơi vào cùng một prototype), nhưng nếu chỉ dùng riêng nó thì teacher bị đẩy về phân phối đều.
- **Làm sắc (sharpening).** Nhiệt độ thấp của teacher $$\tau_t$$ (0.04, được warmup lên 0.07 trong bài báo, so với $$\tau_s = 0.1$$ của student) làm phân phối của teacher nhọn hơn. Làm sắc ngăn **sụp đổ về phân phối đều**, nhưng nếu chỉ dùng riêng nó thì mô hình bị đẩy về một prototype áp đảo.

Viết cross-entropy dưới dạng $$H(P_t, P_s) = H(P_t) + \mathrm{KL}(P_t \,\Vert\, P_s)$$ ([[Cross-Entropy and KL Divergence]]). Cả hai trạng thái sụp đổ đều làm số hạng KL bằng 0, vì student có thể sao chép một teacher phớt lờ đầu vào: sụp đổ về phân phối đều có $$H(P_t) = \log K$$, sụp đổ one-hot có $$H(P_t) = 0$$. Huấn luyện lành mạnh nằm ở giữa, với entropy của teacher thấp hơn hẳn $$\log K$$ và số hạng KL không triệt tiêu. Vẽ riêng hai số hạng này trong lúc huấn luyện là một cách trực tiếp để theo dõi sụp đổ.

DINO thêm **multi-crop**: mỗi ảnh có hai mảnh cắt toàn cục (224 pixel) và vài mảnh cắt cục bộ nhỏ (96 pixel). Teacher chỉ thấy các mảnh toàn cục, student thấy tất cả, nên student phải dự đoán nội dung toàn cục từ một phần nhỏ, một sự tương ứng "từ cục bộ đến toàn cục" rất rẻ vì mảnh cắt nhỏ tốn ít tính toán. Đặc trưng DINO huấn luyện trên [[Vision Transformer|ViT]] cho thấy một tính chất nổi bật: các bản đồ attention của class token tự phân đoạn được vật thể chính mà chưa từng thấy mặt nạ phân đoạn nào, và chỉ một bộ phân loại k-NN đơn giản trên đặc trưng đóng băng đã cho kết quả mạnh.

Hình 5 là sơ đồ của chính DINO, vẽ cho một cặp view.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-dino.png" alt="Sơ đồ DINO. Một ảnh x cho ra hai view x1 và x2. Bên trái, x1 đi qua student g_theta_s rồi qua softmax, cho ra p1. Bên phải, x2 đi qua teacher g_theta_t, rồi căn giữa, rồi softmax, cho ra p2, phía trên có dấu stop-gradient (sg). Một mũi tên ghi ema chỉ từ student sang teacher. Trên cùng, loss được viết là trừ p2 log p1." width="400" loading="lazy">
<figcaption>Hình 5. DINO, vẽ cho một cặp view. Student g_θs và teacher g_θt có cùng kiến trúc; trọng số của teacher là trung bình trượt lũy thừa (ema) của trọng số student. Đầu ra của teacher được căn giữa, cả hai đầu ra đi qua softmax có nhiệt độ, và student được huấn luyện bằng cross-entropy −p₂ log p₁ để khớp với teacher, mà đầu ra được coi là hằng số (sg, stop-gradient).
<span class="nb-credit">Nguồn: Caron et al. (2021), <a href="https://arxiv.org/abs/2104.14294">Emerging Properties in Self-Supervised Vision Transformers</a>, Fig. 2. CC BY 4.0.</span></figcaption>
</figure>

## Giảm dư thừa {#redundancy-reduction}

Cơ chế thứ ba tấn công thẳng vào sụp đổ: nếu sụp đổ nghĩa là embedding không có phương sai, hoặc mọi chiều của nó mang cùng một thông tin, thì hãy phạt đúng điều đó. Các phương pháp này không cần mẫu âm lẫn teacher; hai nhánh dùng chung trọng số và gradient chảy qua cả hai.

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

Số hạng thứ nhất yêu cầu mỗi chiều khớp nhau giữa hai view (tính bất biến). Số hạng thứ hai yêu cầu các chiều khác nhau không tương quan với nhau (giảm dư thừa). Trong ví dụ, số hạng thứ nhất là $$0.1^2 + 0.1^2 = 0.02$$ cho cả hai ma trận, nhưng tổng thứ hai là $$0.02$$ với encoder tốt và $$1.62$$ với encoder sao chép. Bài báo dùng trọng số nhỏ $$\lambda = 5 \times 10^{-3}$$, vì với $$d$$ chiều thì có tới $$d(d-1)$$ số hạng ngoài đường chéo.

Để tính bảng này, trước hết mỗi chiều được chuẩn hóa trên batch (trung bình 0, phương sai 1). Với $$z^A_{b,i}$$ là chiều thứ $$i$$ của view A của ảnh $$b$$, trong một batch gồm $$B$$ ảnh, các phần tử của ma trận tương quan chéo $$d \times d$$ này là

$$
\mathcal{C}_{ij} = \frac{\sum_{b} z^A_{b,i}\, z^B_{b,j}}{\sqrt{\sum_{b} (z^A_{b,i})^2}\, \sqrt{\sum_{b} (z^B_{b,j})^2}} .
$$

Đẩy $$\mathcal{C}$$ về ma trận đơn vị loại trừ cả hai kiểu sụp đổ:

- Một chiều hằng có phương sai bằng 0, nên nó không thể tương quan với gì cả, và số hạng đường chéo của nó vẫn bằng 1.
- Hai chiều sao chép nhau tạo ra một phần tử ngoài đường chéo gần bằng 1.

Cái tên lấy từ giả thuyết giảm dư thừa trong mã hóa cảm giác của nhà thần kinh học Horace Barlow.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-barlow-twins.png" alt="Sơ đồ: một ảnh X bị biến dạng hai lần thành YA và YB; mỗi bản đi qua một encoder và projector dùng chung, f theta, cho ra các embedding ZA và ZB, trong đó đầu ra của encoder được đánh dấu là biểu diễn dùng cho các bài toán chuyển giao. Các embedding cho ra một ma trận tương quan chéo thực nghiệm C theo chiều đặc trưng, vẽ thành một ma trận xám có đường chéo đậm, và loss L_BT kéo nó về phía ma trận đơn vị đích I." width="600" loading="lazy">
<figcaption>Hình 6. Barlow Twins. Hai view đã biến dạng của mỗi ảnh trong batch đi qua cùng một encoder và projector; loss so sánh ma trận tương quan chéo d × d của hai batch embedding với ma trận đơn vị. Số hạng đường chéo khiến mỗi đặc trưng nhất quán giữa hai view; số hạng ngoài đường chéo khử tương quan giữa các đặc trưng khác nhau. Sau khi huấn luyện, projector bị bỏ đi và đầu ra của encoder được dùng cho các bài toán downstream.
<span class="nb-credit">Nguồn: Zbontar et al. (2021), <a href="https://arxiv.org/abs/2103.03230">Barlow Twins: Self-Supervised Learning via Redundancy Reduction</a>, Fig. 1.</span></figcaption>
</figure>

### VICReg {#vicreg}

VICReg (Bardes, Ponce và LeCun, 2022) tách cùng ý tưởng đó thành ba số hạng tường minh. Với một batch embedding $$Z = [z_1, \dots, z_n]$$ từ các view thứ nhất và $$Z'$$ từ các view thứ hai, mỗi $$z_i \in \mathbb{R}^d$$, và $$z^j$$ là vector gồm tọa độ thứ $$j$$ trên cả batch:

$$
\mathcal{L}_{\text{VICReg}} = \lambda\, s(Z, Z') + \mu \big[ v(Z) + v(Z') \big] + \nu \big[ c(Z) + c(Z') \big] .
$$

**Bất biến (invariance)**, bình phương khoảng cách trung bình giữa các cặp embedding:

$$
s(Z, Z') = \frac{1}{n} \sum_{i=1}^{n} \lVert z_i - z'_i \rVert^2 .
$$

**Phương sai (variance)**, một hàm hinge trên độ lệch chuẩn của từng chiều, đại lượng này phải giữ trên một ngưỡng đích $$\gamma$$ (đặt bằng 1):

$$
v(Z) = \frac{1}{d} \sum_{j=1}^{d} \max\Big(0,\; \gamma - \sqrt{\mathrm{Var}(z^j) + \varepsilon}\Big) .
$$

**Hiệp phương sai (covariance)**, tổng bình phương các phần tử ngoài đường chéo của ma trận hiệp phương sai, nhân với $$1/d$$:

$$
C(Z) = \frac{1}{n - 1} \sum_{i=1}^{n} (z_i - \bar z)(z_i - \bar z)^\top , \qquad c(Z) = \frac{1}{d} \sum_{i \ne j} C(Z)_{ij}^2 .
$$

Bài báo dùng $$\lambda = \mu = 25$$, $$\nu = 1$$ và $$\varepsilon = 10^{-4}$$. Mỗi số hạng loại trừ một kiểu thất bại:

- **Sụp đổ hoàn toàn** giờ trở nên đắt. Một encoder hằng có $$s = 0$$ và $$c = 0$$, nhưng mọi chiều có phương sai 0, nên mỗi hàm hinge bằng $$1 - \sqrt{10^{-4}} = 0.99$$, $$v(Z) = v(Z') = 0.99$$, và loss là $$25 \cdot 1.98 = 49.5$$, rất xa cực tiểu.
- **Sụp đổ chiều (dimensional collapse)** cũng đắt. Nếu hai tọa độ sao chép nhau với phương sai bằng 1, hiệp phương sai của chúng bằng 1, và số hạng hiệp phương sai phải trả $$2 \cdot 1^2 / d$$ cho cặp đó.
- Chỉ riêng **bất biến** thì sẽ sụp đổ; chỉ riêng phương sai và hiệp phương sai thì sẽ tạo ra nhiễu. Cả ba cùng nhau đòi hỏi các embedding khớp nhau giữa các view, trải rộng theo mọi hướng, và dùng các chiều của mình cho những thông tin khác nhau.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-vicreg.png" alt="Sơ đồ VICReg. Một batch ảnh I được biến đổi bởi t và t' rút từ T thành hai batch view X và X'. Mỗi batch đi qua một encoder (f_theta hoặc f'_theta') thành biểu diễn Y và Y', rồi qua một expander (h_phi hoặc h'_phi') thành embedding Z và Z'. Bên phải, các vector embedding xếp chồng có mũi tên cong cho số hạng hiệp phương sai c(Z), mũi tên hai đầu cho số hạng phương sai v(Z), và một mũi tên dọc s(Z, Z') giữa hai nhánh. Một chú thích giải thích từng ký hiệu." loading="lazy">
<figcaption>Hình 7. VICReg. Một batch ảnh I được biến đổi hai lần thành các batch view X và X′, được mã hóa thành biểu diễn Y và Y′ rồi mở rộng thành embedding Z và Z′. Số hạng bất biến s kéo các cặp embedding lại gần nhau; trên mỗi nhánh, số hạng phương sai v giữ độ lệch chuẩn của mọi chiều embedding trên một ngưỡng, và số hạng hiệp phương sai c đẩy các hiệp phương sai ngoài đường chéo về 0. Hai nhánh thậm chí có thể có kiến trúc khác nhau.
<span class="nb-credit">Nguồn: Bardes, Ponce and LeCun (2021), <a href="https://arxiv.org/abs/2105.04906">VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning</a>, Fig. 1.</span></figcaption>
</figure>

**Vì sao hinge đặt trên độ lệch chuẩn chứ không phải trên phương sai?** Khi gần sụp đổ, gradient vẫn phải đẩy được các mẫu ra xa nhau. Ở đó, gradient của phương sai tắt dần về 0, còn gradient của độ lệch chuẩn vẫn giữ nguyên độ lớn.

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

Barlow Twins và VICReg nối SSL với thống kê cổ điển: phạt hiệp phương sai chính là phép khử tương quan mà [[Principal Component Analysis|PCA]] thực hiện, còn số hạng phương sai là một ràng buộc làm trắng (whitening). Cả hai hoạt động tốt nhất với một projector rộng (8,192 chiều trong các bài báo), và projector này bị bỏ đi sau khi pretrain, giống như ở SimCLR.

## Mô hình hóa phần bị che {#masked-modelling}

Họ thứ tư quay về ý tưởng lâu đời nhất, tái tạo lại đầu vào, nhưng có một điểm khác: giấu đi một phần lớn của đầu vào và dự đoán nó từ phần còn lại. Không cần thiết kế augmentation và không có vấn đề sụp đổ: nhãn đích là dữ liệu thật, nên một đầu ra hằng sẽ cho loss lớn.

### BERT và masked language modelling {#bert-and-masked-language-modelling}

BERT (Devlin et al. 2018) chọn 15% số token trong câu; trong số đó, 80% được thay bằng token [MASK], 10% bằng một token ngẫu nhiên và 10% giữ nguyên, để mô hình không thể học rằng chỉ có các vị trí [MASK] mới quan trọng. Một [[Transformer]] hai chiều dự đoán các token gốc bằng cross-entropy trên toàn bộ từ vựng. Vì encoder nhìn thấy ngữ cảnh ở cả hai phía, biểu diễn token của nó rất tốt cho các bài toán hiểu ngôn ngữ (phân loại, gán nhãn chuỗi, truy xuất), và trong nhiều năm "pretrain BERT rồi fine-tune" là công thức chuẩn của NLP.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-bert.png" alt="Sơ đồ BERT gồm hai phần. Bên trái, Pre-training: một cặp câu không nhãn, Masked Sentence A và Masked Sentence B, được tách token thành [CLS], Tok 1 đến Tok N, [SEP], Tok 1 đến Tok M, nhúng thành các vector E, và đi qua một khối ghi BERT cho ra các vector C và T; các mũi tên đỏ phía trên ghi NSP và Mask LM. Bên phải, Fine-Tuning: ba bản sao xếp chồng ghi MNLI, NER và SQuAD; bản phía trước nhận một cặp câu hỏi và đoạn văn rồi dự đoán Start/End Span. Các mũi tên chấm chấm mang trọng số đã pretrain từ trái sang phải." loading="lazy">
<figcaption>Hình 8. Hai giai đoạn của BERT. Pretraining (bên trái): một cặp câu, có một số token bị che, được gộp thành một chuỗi với các token [CLS] và [SEP]; encoder Transformer được huấn luyện bằng masked language modelling (Mask LM) tại các vị trí bị che và dự đoán câu tiếp theo (next-sentence prediction, NSP) từ đầu ra C của [CLS]. Fine-tuning (bên phải): cùng bộ trọng số đó là điểm xuất phát cho mọi bài toán downstream (trong hình là MNLI, NER và SQuAD), mỗi bài toán có một head nhỏ riêng, ở đây là head dự đoán vị trí bắt đầu và kết thúc của đoạn trả lời.
<span class="nb-credit">Nguồn: Devlin, Chang, Lee and Toutanova (2018), <a href="https://arxiv.org/abs/1810.04805">BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding</a>, Fig. 1.</span></figcaption>
</figure>

### Masked autoencoder (MAE) {#masked-autoencoders-mae}

Với ảnh, cùng công thức này đã thất bại trong nhiều năm, và masked autoencoder (MAE, He et al. 2021) giải thích vì sao. Văn bản có mật độ ý nghĩa cao: một từ bị thiếu rất khó đoán. Ảnh thì **dư thừa** rất nhiều: các pixel và các patch kề nhau tương quan mạnh với nhau, nên một patch bị thiếu có thể được lấp bằng cách nội suy từ các patch xung quanh mà không cần hiểu gì cả. Nếu chỉ che 15%, mô hình giải được bài toán chỉ bằng cách kéo dài các họa tiết (texture) cấp thấp. MAE che ngẫu nhiên **75%** số patch, để lại ít đến mức nội suy không còn tác dụng; muốn tái tạo đầu một con chó từ vài patch rải rác, mô hình phải biết chó trông như thế nào.

Thiết kế của MAE suy ra từ tỉ lệ che cao này:

1. Chia ảnh thành các patch như trong [[Vision Transformer|ViT]]: một ảnh 224 x 224 với patch 16 x 16 cho ra 196 patch. Giữ ngẫu nhiên 25%, tức 49 patch.
2. **Encoder**, một ViT đầy đủ, chỉ xử lý 49 patch nhìn thấy được, không có mask token. Chi phí attention tăng theo bình phương độ dài chuỗi, nên chỉ riêng điều này đã làm pretrain nhanh hơn khoảng 3 lần trở lên so với mã hóa tất cả các patch.
3. Một **decoder** nhỏ nhận các patch nhìn thấy đã được mã hóa, cộng thêm một mask token học được ở mỗi vị trí bị giấu (kèm positional embedding), và tái tạo lại các pixel.
4. Loss là sai số bình phương trung bình **chỉ trên các patch bị che**, và việc chuẩn hóa pixel theo từng patch giúp kết quả tốt hơn.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-mae.png" alt="Sơ đồ: một ảnh đầu vào chụp con hồng hạc được cắt thành lưới 5 x 5 patch, phần lớn bị tô xám vì bị che. Vài patch nhìn thấy được đi vào một encoder lớn, cho ra một cột ngắn các token đã mã hóa. Các token này được đặt lại xen giữa các mask token màu xám trong một chuỗi đủ độ dài, và một decoder nhỏ biến chuỗi đó thành đầy đủ các patch tạo nên ảnh đích được tái tạo." width="520" loading="lazy">
<figcaption>Hình 9. Kiến trúc MAE. Phần lớn patch bị che (xám); encoder chỉ thấy các patch nhìn thấy được, nên chi phí của nó chỉ tương ứng với một phần tư chuỗi. Mask token chỉ được chèn vào trước decoder nhỏ, vốn tái tạo pixel của toàn bộ ảnh; loss được tính trên các patch bị che.
<span class="nb-credit">Nguồn: He et al. (2021), <a href="https://arxiv.org/abs/2111.06377">Masked Autoencoders Are Scalable Vision Learners</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

Sau khi pretrain, decoder bị bỏ đi. Đặc trưng MAE yếu hơn của DINO khi dùng linear probe (nhãn đích ở mức pixel giữ lại nhiều chi tiết cấp thấp) nhưng rất tốt sau khi fine-tune, và phương pháp này mở rộng được tới các ViT rất lớn. Cùng ý tưởng này áp dụng được cho nhiều loại dữ liệu, với tỉ lệ che phù hợp với mức độ dư thừa của từng loại: video còn dư thừa hơn ảnh, và VideoMAE che khoảng 90% số patch không gian–thời gian; với giọng nói, HuBERT che các đoạn khung âm thanh và dự đoán nhãn đích rời rạc là các cụm.

### Dự đoán đặc trưng thay vì pixel {#predicting-features-instead-of-pixels}

Pixel là một nhãn đích nhiễu. **iBOT** kết hợp hai ý tưởng của bài này: student thấy một ảnh bị che và phải dự đoán, tại các patch bị che, phân phối prototype kiểu DINO mà teacher tính từ ảnh không bị che. Teacher đóng vai một tokenizer trực tuyến (online tokenizer) tốt dần lên trong quá trình huấn luyện. **DINOv2** (Oquab et al. 2023) mở rộng công thức này: một loss DINO trên class token, một loss iBOT trên các patch token, một số hạng chính quy hóa làm trải đều đặc trưng trong mỗi batch, và trên hết là một bộ sưu tập ảnh lớn được tuyển chọn tự động. Đặc trưng đóng băng của nó hoạt động tốt cho phân loại, phân đoạn và ước lượng độ sâu chỉ với một head tuyến tính, nên nó trở thành một backbone thị giác đa dụng phổ biến. **DINOv3** (Siméoni et al. 2025) lại mở rộng công thức này, lên một ViT 7 tỷ tham số và 1.7 tỷ ảnh, và chỉ ra một cái bẫy: khi huấn luyện lâu như vậy, đặc trưng ở mức patch kém đi ngay cả khi đặc trưng ở mức ảnh vẫn tốt lên. Cách khắc phục, *Gram anchoring*, giữ cho độ tương đồng giữa các đặc trưng patch gần với độ tương đồng ở một checkpoint trước đó của teacher. Dự đoán đặc trưng của phần bị giấu, thay vì pixel của nó, cũng là ý tưởng của I-JEPA và data2vec.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-ibot.png" alt="Sơ đồ iBOT. Một ảnh x cho ra hai view augmentation u (xanh dương) và v (cam), mỗi view được cắt thành lưới patch. Các chuỗi token bị che, với mask token được gạch chéo, đi vào student f_s, có một head [CLS] và một head patch; các chuỗi không bị che đi vào teacher f_t, được tô màu và ghi là online tokenizer, có cùng hai head theo sau là stop-gradient. Một mũi tên EMA chỉ từ student sang teacher. Bên phải, một dấu chéo nét đứt màu xám ghi L_[CLS] so sánh đầu ra [CLS] giữa hai view, và các mũi tên cong ghi L_MIM so sánh đầu ra patch bị che của student với đầu ra patch của teacher." loading="lazy">
<figcaption>Hình 10. Khung iBOT. Hai view augmentation u và v của một ảnh bị che một phần (các patch gạch chéo) và đưa vào student f_s; teacher f_t, là trung bình trượt lũy thừa của student, nhìn các view không bị che và đóng vai online tokenizer. Có hai loss: L_[CLS], loss giữa hai view trên đầu ra [CLS] của DINO, và L_MIM, yêu cầu đầu ra patch của student tại các vị trí bị che khớp với phân phối patch của teacher cho cùng view đó.
<span class="nb-credit">Nguồn: Zhou et al. (2021), <a href="https://arxiv.org/abs/2111.07832">iBOT: Image BERT Pre-Training with Online Tokenizer</a>, Fig. 3. CC BY 4.0.</span></figcaption>
</figure>

## Dự đoán token tiếp theo cũng là self-supervision {#next-token-prediction-is-self-supervision}

Phương pháp SSL thành công nhất là phương pháp đứng sau mọi [[Language Models|mô hình ngôn ngữ]]: dự đoán token tiếp theo từ tất cả các token trước đó, $$\max \sum_t \log p_\theta(w_t \mid w_{<t})$$. Nhãn chính là văn bản, dịch đi một vị trí. Nó khác mô hình hóa phần bị che ở hai điểm. Ngữ cảnh chỉ ở một phía, điều này biến mô hình thành một **mô hình sinh (generator)** có thể lấy mẫu văn bản từng token một. Và mọi vị trí đều cho tín hiệu huấn luyện, chứ không chỉ 15% số vị trí. Muốn dự đoán tốt token tiếp theo của văn bản web bất kỳ, mô hình phải nắm được ngữ pháp, kiến thức, số học và lập trình; đó là lý do biểu diễn của nó chuyển giao được sang gần như mọi thứ, và lý do cùng một mô hình có thể dùng prompt thay vì fine-tune ([[In-Context Learning and Prompting]]). Loss của nó cũng cải thiện đều đặn theo quy mô ([[Pretraining and Scaling Laws]]). Với ảnh cũng có các mô hình pixel tự hồi quy và tokenizer thị giác, nhưng trong thị giác, họ joint embedding và họ che-rồi-đoán vẫn là các phương pháp pretrain chính.

## Đánh giá biểu diễn SSL như thế nào {#how-ssl-representations-are-evaluated}

Một encoder self-supervised chỉ tốt đến mức những gì nó giúp làm được ở bài toán downstream, nên giá trị loss của nó nói lên rất ít (và loss của các phương pháp khác nhau không so sánh được với nhau). Các quy trình chuẩn, trên một benchmark có nhãn như ImageNet:

- **Linear probe.** Đóng băng encoder, trích đặc trưng $$h(x)$$, và chỉ huấn luyện một bộ phân loại tuyến tính (logistic regression) ở trên. Cách này đo xem các lớp có **tách được tuyến tính** trong không gian đặc trưng hay không. Nó rẻ và ít chỗ cho các mẹo tinh chỉnh, nên là con số được báo cáo phổ biến nhất. Cùng công cụ này cũng được dùng để hỏi xem một lớp (layer) mã hóa thông tin gì ([[Interpretability]]).
- **k-NN.** Không cần huấn luyện gì: phân loại một ảnh test bằng cách bỏ phiếu giữa $$k$$ ảnh huấn luyện gần nó nhất trong không gian đặc trưng, theo độ tương đồng cosine ([[k-Nearest Neighbors]]). DINO báo cáo 20-NN có trọng số. Cách này còn ít siêu tham số hơn nữa, và kiểm tra xem các ảnh giống nhau về ngữ nghĩa có nằm gần nhau hay không, chứ không chỉ là tách được.
- **Fine-tune.** Bỏ đóng băng toàn bộ mạng và huấn luyện end-to-end trên bài toán có nhãn. Cách này đo xem bộ trọng số là điểm xuất phát tốt đến đâu, và nó có thể xếp hạng các phương pháp khác đi: MAE chỉ tàm tạm với linear probe nhưng mạnh sau khi fine-tune.
- **Ít nhãn (low-shot).** Fine-tune hoặc probe với 1% hoặc 10% số nhãn, hoặc với vài ví dụ mỗi lớp. Đây là bối cảnh mà SSL nhắm tới, và là cầu nối sang [[Semi-Supervised Learning]].
- **Chuyển giao.** Đánh giá trên các tập dữ liệu và bài toán khác (phát hiện vật thể, phân đoạn, truy xuất, các miền khác), vì một encoder đa dụng không nên chỉ được đánh giá trên tập dữ liệu mà nó đã pretrain.

<figure class="nb-fig">
<div class="nb-widget" data-widget="knn" data-config='{"layout":"blobs","k":10,"regions":true,"names":["cat","dog","car"]}'></div>
<figcaption>Thử xem: hãy coi mặt phẳng là một không gian đặc trưng 2 chiều đã đóng băng và các điểm là những ảnh huấn luyện có nhãn. Đánh giá k-NN phân loại một ảnh mới dựa vào các láng giềng của nó trong không gian này. Kéo điểm truy vấn và thay đổi k: khi các lớp tạo thành những cụm chặt và tách biệt, tức là encoder tốt, việc bỏ phiếu dễ dàng và ổn định; các cụm chồng lấn nhau nghĩa là đặc trưng chưa tách được các lớp.</figcaption>
</figure>

### Vì sao biểu diễn chuyển giao được {#why-the-representations-transfer}

Một cách nghĩ hữu ích về các phương pháp joint embedding: augmentation quy định những thay đổi nào mà đặc trưng phải **bỏ qua**, còn số hạng chống sụp đổ buộc đặc trưng giữ lại **mọi thứ khác**. Nếu nhãn của bài toán downstream cũng bất biến với những thay đổi đó (con chó vẫn là con chó dù cắt ảnh hay ánh sáng thế nào), thì thông tin cần cho nhãn được giữ lại và chi tiết không liên quan bị loại bỏ, nên một head đơn giản là đủ. Mặt trái là một cái bẫy có thật: các tính bất biến phải phù hợp với bài toán. Đổi màu mạnh làm đặc trưng không nhạy với màu sắc, điều này ổn khi nhận dạng ô tô nhưng có hại khi phân biệt các loài chim hay quả chín với quả xanh; bất biến với phép xoay gây hại cho những bài toán mà hướng là quan trọng. Các mục tiêu che-rồi-đoán và dự đoán token tiếp theo đưa ra ít giả định kiểu này hơn, và đó là một lý do chúng mở rộng quy mô suôn sẻ hơn. Lý do còn lại khiến SSL chuyển giao tốt đơn giản là dữ liệu: pretrain có thể dùng nhiều hơn tập có nhãn bất kỳ nhiều bậc độ lớn, với ví dụ đa dạng hơn, và đặc trưng được định hình bởi dữ liệu đa dạng thì bền vững hơn trước [[Distribution Shift|dịch chuyển phân phối]].

## Sụp đổ hoàn toàn và sụp đổ chiều {#complete-and-dimensional-collapse}

Sụp đổ có hai mức độ:

- **Sụp đổ hoàn toàn**: mọi embedding là (gần như) cùng một vector. Accuracy ở bài toán downstream chỉ ngang đoán ngẫu nhiên.
- **Sụp đổ chiều**: các embedding có thay đổi, nhưng chỉ trong một không gian con ít chiều của $$\mathbb{R}^d$$. Encoder vẫn dùng được nhưng lãng phí năng lực, và điều này xảy ra cả ở các phương pháp contrastive (Jing et al. 2022), khi augmentation mạnh và chính quy hóa ngầm của mạng làm một số hướng co về 0.

Cả hai đều thấy được trong **phổ của ma trận hiệp phương sai embedding**. Thu thập embedding $$z_1, \dots, z_n$$ của một tập dữ liệu giữ riêng (held-out), tính hiệp phương sai $$C = \frac{1}{n-1} \sum_i (z_i - \bar z)(z_i - \bar z)^\top$$, rồi vẽ các [[Eigenvalues and Eigenvectors|trị riêng]] của nó, sắp xếp từ lớn đến nhỏ, trên thang log. Trị riêng thứ $$k$$ là phương sai của các embedding theo hướng chính thứ $$k$$ ([[Principal Component Analysis|PCA]]), nên phổ cho thấy có bao nhiêu hướng đang được sử dụng.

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
<figcaption>Hình 11. Phổ hiệp phương sai của ba embedding tổng hợp 64 chiều (mỗi loại 4,000 mẫu, tạo bằng numpy để minh họa ba dạng). Bình thường: phương sai trải trên nhiều hướng và giảm dần từ từ. Sụp đổ chiều: 8 hướng mang toàn bộ phương sai, các hướng còn lại nằm ở mức nhiễu nền. Sụp đổ hoàn toàn: mọi hướng đều ở mức nhiễu nền, nên tổng phương sai nhỏ hơn trường hợp bình thường khoảng 10⁵ lần.</figcaption>
</figure>

Ghi lại cả một phổ ở mỗi bước thì bất tiện, nên người ta dùng một con số tóm tắt nó. Hãy ghi log một trong các đại lượng dưới đây trong mọi lần chạy SSL; chỉ nhìn đường cong loss sẽ không cho bạn biết encoder đang sụp đổ.

**Hạng hiệu dụng (effective rank)** đếm xem có bao nhiêu chiều đang được dùng. Chia các giá trị kỳ dị cho tổng của chúng, $$p_k = \sigma_k / \sum_j \sigma_j$$, để chúng thành các tỉ lệ có tổng bằng 1, rồi tính $$\exp(-\sum_k p_k \log p_k)$$, tức hàm mũ của [[Entropy|entropy]] của chúng. Nếu bốn hướng có tỉ lệ bằng nhau là 0.25, kết quả là 4. Nếu các tỉ lệ là 0.5, 0.5, 0 và 0, kết quả là 2. Với các phổ trong Hình 11, nó vào khoảng 32 cho trường hợp bình thường và 8.6 cho sụp đổ chiều. RankMe (Garrido et al. 2023) cho thấy đại lượng này bám sát accuracy ở bài toán downstream khi thay đổi siêu tham số, mà không cần nhãn.

Tuy vậy, hạng hiệu dụng bỏ qua thang đo. Embedding sụp đổ hoàn toàn có phổ nhiễu phẳng và hạng hiệu dụng gần 64, nên luôn phải xem cả tổng phương sai.

**Độ lệch chuẩn của từng tọa độ** rẻ hơn, và SimSiam dùng cách này. Trước hết chuẩn hóa mọi đầu ra về độ dài 1. Nếu các vector đơn vị này trải đều trên mặt cầu, tổng bình phương $$d$$ tọa độ của mỗi vector bằng 1, nên mỗi tọa độ có bình phương trung bình $$1/d$$ và độ lệch chuẩn khoảng $$1/\sqrt{d}$$. Một encoder sụp đổ cho độ lệch chuẩn gần 0.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">MAE chia một ảnh 256 x 256 thành các patch 16 x 16 và che 75% số patch. Encoder nhìn thấy bao nhiêu patch, và ma trận attention của nó nhỏ hơn bao nhiêu lần so với khi dùng hết các patch?</summary>

Ảnh có $$16 \times 16 = 256$$ patch, và encoder chỉ thấy 25% trong số đó, tức 64 patch. Ma trận attention có một phần tử cho mỗi cặp token, nên nó giảm từ $$256^2$$ xuống $$64^2$$ phần tử, ít hơn 16 lần; các lớp xử lý từng token thì rẻ hơn 4 lần (xem [Masked autoencoder (MAE)](#masked-autoencoders-mae)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao không thể huấn luyện một phương pháp joint embedding chỉ bằng loss bất biến $$\lVert f(x_1) - f(x_2) \rVert^2$$?</summary>

Một encoder hằng $$f(x) = c$$ làm loss bằng đúng 0, tức cực tiểu toàn cục, nhưng lại không mang chút thông tin nào về đầu vào. Vì thế mọi phương pháp joint embedding đều thêm một thành phần để loại trừ nghiệm này: mẫu âm, thiết kế student–teacher bất đối xứng, hoặc một mức phạt cho phương sai thấp và các chiều tương quan với nhau (xem [Joint embedding và vấn đề sụp đổ](#joint-embeddings-and-the-collapse-problem)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Phương pháp A kết thúc pretraining với loss thấp hơn phương pháp B. Như vậy có nghĩa là đặc trưng của A tốt hơn không?</summary>

Không. Loss của các phương pháp SSL khác nhau đo những thứ khác nhau nên không so sánh được, và ngay trong một phương pháp, loss thấp vẫn có thể là dấu hiệu sụp đổ. Hãy đánh giá encoder qua những gì nó làm được ở bài toán downstream: accuracy của linear probe, k-NN, fine-tuning hoặc low-shot trên một benchmark có nhãn (xem [Đánh giá biểu diễn SSL như thế nào](#how-ssl-representations-are-evaluated)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn pretrain một encoder contrastive với colour jitter mạnh, rồi dùng nó để phân biệt trái cây chín và chưa chín. Điều gì có thể sai?</summary>

Các phép augmentation quy định những gì đặc trưng học cách bỏ qua. Colour jitter mạnh khiến đặc trưng không nhạy với màu sắc, mà màu lại chính là dấu hiệu cho biết trái cây đã chín hay chưa, nên linear probe có thể cho kết quả kém. Với bài toán kiểu này, hãy giảm hoặc bỏ augmentation màu, hoặc dùng một mục tiêu che giấu (masked) vốn ít giả định về bất biến hơn (xem [Vì sao biểu diễn chuyển giao được](#why-the-representations-transfer)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một teacher EMA dùng momentum $$m = 0.99$$. Nó lấy trung bình trên khoảng bao nhiêu bước gần đây của student, và sau bao nhiêu bước thì trọng số của một student giảm còn một nửa?</summary>

Tuổi trung bình của các student được lấy trung bình là $$m/(1-m) = 0.99/0.01 = 99$$, khoảng 100 bước. Trọng số giảm một nửa sau $$\ln 0.5 / \ln 0.99 \approx 69$$ bước (xem [Phép cập nhật EMA và thứ mà nó lấy trung bình](#the-ema-update-and-what-it-averages)).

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
