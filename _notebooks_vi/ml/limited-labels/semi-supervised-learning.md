---
title: Semi-Supervised Learning
subtitle: "Học bán giám sát"
updated: 2027-01-01
order: 3
tags: [limited-labels, semi-supervised]
aliases: [Semi-Supervised, Pseudo-Labeling, Self-Training, Consistency Regularization, FixMatch]
---
> **Vì sao quan trọng?** Thường thì chỉ vài trăm ví dụ có nhãn, còn cả triệu ví dụ thì không: vài đoạn giọng nói đã được chép lại so với hàng giờ âm thanh thô, vài ảnh sản phẩm đã gắn thẻ so với cả danh mục, một nhúm bài đánh giá đã chấm điểm so với toàn bộ trang web. Semi-supervised learning (học bán giám sát) dùng đống dữ liệu không nhãn đó để định hình biên quyết định, và những phương pháp tốt nhất đạt accuracy gần bằng huấn luyện có giám sát với đầy đủ nhãn, chỉ với vài phần trăm số nhãn. Biết khi nào cách này có ích, và đánh giá nó một cách trung thực, cũng quan trọng không kém bản thân các phương pháp.

**Cần biết trước:** [[Transfer Learning]] · [[Self-Supervised Learning]] · [[Entropy]] · [[k-Means Clustering]] · [[k-Nearest Neighbors]] · [[Regularization]] · [[Train, Validation and Test Sets]]<br>**Đọc tiếp:** [[Weak Supervision]] · [[Multiple Instance Learning]] · [[Experiments and Statistics]] · [[Graph Neural Networks]]
{: .nb-path}

## Ít nhãn, nhiều ví dụ không nhãn {#a-few-labels-many-unlabelled-examples}
Bối cảnh: một tập có nhãn $$D_l = \{(x_i, y_i)\}_{i=1}^{n_l}$$ và một tập không nhãn $$D_u = \{u_j\}_{j=1}^{n_u}$$ lấy từ cùng một phân phối, với $$n_u \gg n_l$$. Một benchmark tiêu chuẩn là CIFAR-10 (60,000 ảnh nhỏ thuộc 10 lớp), trong đó chỉ 250 ảnh huấn luyện, 25 ảnh mỗi lớp, được giữ nhãn, còn 49,750 ảnh còn lại coi như không có nhãn. Một bộ phân loại thông thường huấn luyện trên 250 ảnh cho accuracy kém; FixMatch, được mô tả bên dưới, báo cáo khoảng 95% với đúng 250 nhãn đó, gần bằng kết quả khi có đầy đủ nhãn.

Làm sao những ví dụ không có nhãn lại nói được điều gì về nhãn? Hãy xem Hình 1. Có hai điểm có nhãn, mỗi lớp một điểm, và 138 điểm không nhãn. Nếu chỉ dựa vào nhãn, biên hợp lý nhất là đường trung trực của hai điểm đó (một bộ phân loại 1 láng giềng gần nhất, [[k-Nearest Neighbors]]). Đường này cắt ngang cả hai hình lưỡi liềm và phân loại sai 22 trong 138 điểm không nhãn. Nhưng các điểm không nhãn đã vẽ ra hình dạng của dữ liệu: hai hình lưỡi liềm với một khe hở ở giữa. Một biên đi qua khe hở đó, chính là biên mà label propagation (lan truyền nhãn, xem bên dưới) tìm ra, phân loại đúng tất cả.

<figure class="nb-fig">
<svg viewBox="0 0 520 350" width="520" role="img" aria-label="Hai hình trăng lưỡi liềm: hai điểm có nhãn, nhiều điểm không nhãn; biên chỉ dựa vào nhãn cắt ngang cả hai hình, còn biên sau label propagation đi theo khe hở">
<g class="fm cm">
<circle cx="221" cy="81" r="3"/>
<circle cx="334" cy="166" r="3"/>
<circle cx="360" cy="178" r="3"/>
<circle cx="198" cy="88" r="3"/>
<circle cx="104" cy="122" r="3"/>
<circle cx="253" cy="81" r="3"/>
<circle cx="146" cy="82" r="3"/>
<circle cx="299" cy="87" r="3"/>
<circle cx="459" cy="178" r="3"/>
<circle cx="455" cy="175" r="3"/>
<circle cx="215" cy="186" r="3"/>
<circle cx="258" cy="218" r="3"/>
<circle cx="435" cy="210" r="3"/>
<circle cx="457" cy="145" r="3"/>
<circle cx="174" cy="83" r="3"/>
<circle cx="351" cy="163" r="3"/>
<circle cx="410" cy="245" r="3"/>
<circle cx="144" cy="101" r="3"/>
<circle cx="454" cy="179" r="3"/>
<circle cx="432" cy="195" r="3"/>
<circle cx="305" cy="128" r="3"/>
<circle cx="86" cy="128" r="3"/>
<circle cx="206" cy="145" r="3"/>
<circle cx="331" cy="143" r="3"/>
<circle cx="69" cy="169" r="3"/>
<circle cx="101" cy="199" r="3"/>
<circle cx="365" cy="251" r="3"/>
<circle cx="311" cy="277" r="3"/>
<circle cx="80" cy="195" r="3"/>
<circle cx="163" cy="60" r="3"/>
<circle cx="253" cy="94" r="3"/>
<circle cx="394" cy="228" r="3"/>
<circle cx="454" cy="237" r="3"/>
<circle cx="261" cy="98" r="3"/>
<circle cx="306" cy="112" r="3"/>
<circle cx="88" cy="141" r="3"/>
<circle cx="161" cy="92" r="3"/>
<circle cx="290" cy="99" r="3"/>
<circle cx="209" cy="219" r="3"/>
<circle cx="266" cy="224" r="3"/>
<circle cx="381" cy="243" r="3"/>
<circle cx="263" cy="244" r="3"/>
<circle cx="449" cy="181" r="3"/>
<circle cx="217" cy="56" r="3"/>
<circle cx="217" cy="175" r="3"/>
<circle cx="301" cy="107" r="3"/>
<circle cx="359" cy="246" r="3"/>
<circle cx="214" cy="132" r="3"/>
<circle cx="318" cy="173" r="3"/>
<circle cx="313" cy="136" r="3"/>
<circle cx="230" cy="216" r="3"/>
<circle cx="322" cy="257" r="3"/>
<circle cx="313" cy="138" r="3"/>
<circle cx="436" cy="221" r="3"/>
<circle cx="327" cy="141" r="3"/>
<circle cx="218" cy="137" r="3"/>
<circle cx="404" cy="235" r="3"/>
<circle cx="237" cy="199" r="3"/>
<circle cx="124" cy="78" r="3"/>
<circle cx="216" cy="187" r="3"/>
<circle cx="327" cy="142" r="3"/>
<circle cx="292" cy="248" r="3"/>
<circle cx="252" cy="215" r="3"/>
<circle cx="414" cy="238" r="3"/>
<circle cx="183" cy="71" r="3"/>
<circle cx="413" cy="233" r="3"/>
<circle cx="460" cy="152" r="3"/>
<circle cx="431" cy="218" r="3"/>
<circle cx="105" cy="140" r="3"/>
<circle cx="390" cy="249" r="3"/>
<circle cx="166" cy="80" r="3"/>
<circle cx="210" cy="65" r="3"/>
<circle cx="349" cy="243" r="3"/>
<circle cx="447" cy="188" r="3"/>
<circle cx="134" cy="103" r="3"/>
<circle cx="446" cy="185" r="3"/>
<circle cx="76" cy="149" r="3"/>
<circle cx="371" cy="234" r="3"/>
<circle cx="237" cy="74" r="3"/>
<circle cx="281" cy="249" r="3"/>
<circle cx="299" cy="109" r="3"/>
<circle cx="101" cy="132" r="3"/>
<circle cx="217" cy="177" r="3"/>
<circle cx="328" cy="247" r="3"/>
<circle cx="254" cy="223" r="3"/>
<circle cx="238" cy="72" r="3"/>
<circle cx="220" cy="198" r="3"/>
<circle cx="324" cy="114" r="3"/>
<circle cx="201" cy="155" r="3"/>
<circle cx="219" cy="228" r="3"/>
<circle cx="445" cy="220" r="3"/>
<circle cx="409" cy="229" r="3"/>
<circle cx="137" cy="71" r="3"/>
<circle cx="297" cy="255" r="3"/>
<circle cx="215" cy="141" r="3"/>
<circle cx="290" cy="257" r="3"/>
<circle cx="104" cy="111" r="3"/>
<circle cx="354" cy="256" r="3"/>
<circle cx="80" cy="172" r="3"/>
<circle cx="282" cy="85" r="3"/>
<circle cx="92" cy="195" r="3"/>
<circle cx="466" cy="140" r="3"/>
<circle cx="103" cy="146" r="3"/>
<circle cx="243" cy="86" r="3"/>
<circle cx="230" cy="194" r="3"/>
<circle cx="462" cy="144" r="3"/>
<circle cx="133" cy="104" r="3"/>
<circle cx="285" cy="266" r="3"/>
<circle cx="278" cy="97" r="3"/>
<circle cx="214" cy="70" r="3"/>
<circle cx="132" cy="97" r="3"/>
<circle cx="219" cy="196" r="3"/>
<circle cx="216" cy="65" r="3"/>
<circle cx="169" cy="72" r="3"/>
<circle cx="322" cy="159" r="3"/>
<circle cx="76" cy="156" r="3"/>
<circle cx="277" cy="63" r="3"/>
<circle cx="471" cy="123" r="3"/>
<circle cx="230" cy="66" r="3"/>
<circle cx="282" cy="254" r="3"/>
<circle cx="355" cy="267" r="3"/>
<circle cx="318" cy="272" r="3"/>
<circle cx="81" cy="191" r="3"/>
<circle cx="246" cy="237" r="3"/>
<circle cx="129" cy="82" r="3"/>
<circle cx="339" cy="191" r="3"/>
<circle cx="83" cy="141" r="3"/>
<circle cx="342" cy="167" r="3"/>
<circle cx="90" cy="185" r="3"/>
<circle cx="233" cy="196" r="3"/>
<circle cx="242" cy="81" r="3"/>
<circle cx="279" cy="257" r="3"/>
<circle cx="417" cy="240" r="3"/>
<circle cx="351" cy="268" r="3"/>
<circle cx="291" cy="80" r="3"/>
<circle cx="330" cy="203" r="3"/>
<circle cx="449" cy="178" r="3"/>
<circle cx="340" cy="256" r="3"/>
</g>
<line class="c2 thick dash" x1="49.8" y1="304.2" x2="474.3" y2="26.3"/>
<path class="c3 thick" d="M404.8,20.0 L403.9,26.9 L403.2,33.8 L402.5,40.8 L401.9,47.7 L401.3,54.6 L400.7,61.6 L400.0,68.5 L399.3,75.4 L398.6,82.4 L397.9,89.3 L397.3,96.2 L397.0,103.2 L397.1,110.2 L397.6,117.1 L398.3,124.0 L399.0,131.0 L399.6,137.9 L399.8,144.9 L399.6,151.8 L399.0,158.7 L397.9,165.6 L396.4,172.4 L394.1,179.0 L390.9,185.1 L386.5,190.6 L381.3,195.2 L375.7,199.3 L369.8,203.0 L363.7,206.4 L357.5,209.6 L351.2,212.4 L344.6,214.9 L337.9,216.8 L331.1,218.0 L324.1,218.2 L317.3,217.3 L310.7,214.9 L304.9,211.2 L299.8,206.4 L295.4,201.0 L291.4,195.3 L287.5,189.6 L283.6,183.8 L279.7,178.0 L276.0,172.1 L272.3,166.2 L268.8,160.2 L265.5,154.1 L262.2,147.9 L258.8,141.8 L254.9,136.1 L250.4,130.8 L245.4,125.9 L240.0,121.5 L234.2,117.6 L228.1,114.4 L221.5,112.0 L214.7,110.7 L207.7,110.6 L200.9,111.6 L194.2,113.7 L188.0,116.7 L182.1,120.5 L176.8,125.0 L171.8,129.9 L167.3,135.1 L163.0,140.7 L159.3,146.5 L156.2,152.8 L154.1,159.4 L152.8,166.2 L152.3,173.2 L152.7,180.1 L153.4,187.1 L154.0,194.0 L154.2,201.0 L153.9,207.9 L153.2,214.8 L152.3,221.7 L151.1,228.6 L149.9,235.5 L148.6,242.3 L147.3,249.1 L145.9,256.0 L144.5,262.8 L143.1,269.6 L141.7,276.4 L140.3,283.3 L138.9,290.1 L137.4,296.9 L136.0,303.7 L134.5,310.5"/>
<circle class="f1" cx="203.0" cy="68.8" r="7"/>
<circle class="f2" cx="326.9" cy="258.0" r="7"/>
<text class="t" x="215.0" y="60.8">có nhãn: lớp A</text>
<text class="t" x="338.9" y="276.0">có nhãn: lớp B</text>
<line class="c2 thick dash" x1="300" y1="318" x2="330" y2="318"/><text class="ts" x="336" y="322">biên chỉ từ 2 điểm có nhãn</text>
<line class="c3 thick" x1="300" y1="338" x2="330" y2="338"/><text class="ts" x="336" y="342">biên sau label propagation</text>
<circle class="fm cm" cx="30" cy="330" r="3"/><text class="ts" x="40" y="334">điểm không nhãn</text>
</svg>
<figcaption>Hình 1. Hai hình trăng lưỡi liềm, 140 điểm (make_moons của scikit-learn, nhiễu 0.08), trong đó hai điểm có nhãn. Đường nét đứt chỉ dùng nhãn và phân loại sai 22 điểm. Đường cong màu xanh lá là biên sau khi chạy label propagation trên đồ thị 8 láng giềng gần nhất của tất cả các điểm: nó đi theo khe hở có mật độ thấp và phân loại đúng mọi điểm.</figcaption>
</figure>

## Khi nào dữ liệu không nhãn có ích {#when-unlabelled-data-can-help}
Hình trên thuyết phục được là nhờ một giả định: các lớp đi theo cấu trúc của $$p(x)$$. Tài liệu chuyên ngành gọi tên ba phiên bản của giả định này.

- **Tính trơn (smoothness).** Nếu hai điểm nằm gần nhau trong một vùng mật độ cao, nhiều khả năng chúng có cùng nhãn. Độ gần được đo dọc theo dữ liệu, chứ không đo thẳng qua vùng trống: đầu mút của hình trăng phía dưới khá gần hình trăng phía trên theo khoảng cách Euclid, nhưng không có chuỗi điểm lân cận nào nối chúng với nhau.
- **Giả định cụm (cluster assumption), hay tách ở vùng mật độ thấp (low-density separation).** Các điểm trong cùng một cụm thường có cùng nhãn; nói cách khác, biên quyết định nên đi qua những vùng mà $$p(x)$$ thấp. Trong Hình 1, khe hở giữa hai hình trăng là đường mật độ thấp duy nhất.
- **Giả định đa tạp (manifold assumption).** Dữ liệu nhiều chiều, chẳng hạn ảnh có 150,000 giá trị pixel, nằm gần một đa tạp ít chiều, và nhãn thay đổi trơn tru dọc theo đa tạp đó. Các điểm không nhãn giúp ta ước lượng đa tạp, để khoảng cách dọc theo nó thay thế cho khoảng cách trong không gian pixel.

Theo giả định cụm, trường hợp lý tưởng rất đơn giản: tìm các cụm mà không cần nhãn ([[k-Means Clustering]]), sau đó chỉ cần một nhãn cho mỗi cụm là gọi tên được cả cụm.

<figure class="nb-fig">
<div class="nb-widget" data-widget="kmeans" data-config='{"k":4}'></div>
<figcaption>Thử xem: k-means tìm ra bốn nhóm mà không cần nhãn nào. Nếu giả định cụm đúng, gán nhãn một điểm cho mỗi cụm là đủ để gán nhãn cho tất cả; còn nếu biên giữa các lớp chạy xuyên qua giữa một cụm, thì có bao nhiêu dữ liệu không nhãn cũng không làm lộ ra được biên đó.</figcaption>
</figure>

### Khi nào nó không giúp được {#when-it-cannot-help}
Dữ liệu không nhãn chỉ cho ta biết những đầu vào nào hay gặp, tức $$p(x)$$. Chúng chỉ giúp được nếu điều đó nói lên gì đó về nhãn, tức $$p(y \mid x)$$.

**Hai trường hợp trên một đường thẳng.** Đầu vào là các số từ 0 đến 10, và lớp thay đổi ở đâu đó trong khoảng này.

- Các điểm không nhãn tạo thành hai nhóm, một nhóm quanh 2 và một nhóm quanh 8, không có điểm nào gần 5. Lớp nhiều khả năng thay đổi ở khoảng trống, nên các điểm không nhãn cho ta biết nên đặt biên ở đâu.
- Các điểm không nhãn trải đều từ 0 đến 10, và lớp thay đổi ở 7. Một triệu điểm như vậy trông vẫn y hệt dù chỗ thay đổi là 3, 5 hay 7. Chúng không nói gì về biên; chỉ có nhãn mới nói được.

Vậy semi-supervised learning cần một **mối liên hệ** giữa $$p(x)$$ và $$p(y \mid x)$$. Mọi phương pháp dưới đây đều cài sẵn một mối liên hệ như thế, thông qua cụm, đồ thị hoặc tính nhất quán.

**Mối liên hệ sai thì gây hại.** Nếu biên giữa các lớp chạy qua một vùng dày đặc, một phương pháp đẩy biên về vùng mật độ thấp sẽ dời nó đến sai chỗ, và kết quả có thể tệ hơn so với chỉ dùng dữ liệu có nhãn. Trong thực tế, dữ liệu không nhãn thường chứa những lớp không có trong tập có nhãn, hoặc có tỉ lệ giữa các lớp khác đi. Cả hai đều làm yếu hoặc phá vỡ các giả định, và mức cải thiện được công bố thường co lại trong bối cảnh thực tế đó.

**Một quy tắc kinh nghiệm từ quan hệ nhân quả** (Schölkopf et al. 2012). Hãy hỏi cái nào sinh ra cái nào:

- Nhãn sinh ra đầu vào: vật thể trong ảnh sinh ra các pixel của ảnh. Khi đó $$p(x)$$ là hỗn hợp gồm mỗi lớp một phân phối, và hình dạng của nó để lộ ra các lớp.
- Đầu vào sinh ra nhãn: dự đoán một kết cục từ các nguyên nhân của nó. Khi đó $$p(x)$$ thường độc lập với cơ chế $$p(y \mid x)$$, và semi-supervised learning không giúp được bao nhiêu.

**Cũng điều đó, viết thành phép tính.** Phần này dùng [[Bayes' Theorem]]. Giả sử mô hình có tham số $$\theta$$ cho $$p(y \mid x, \theta)$$ và các tham số riêng $$\mu$$ cho $$p(x \mid \mu)$$, và trước khi thấy dữ liệu, hai nhóm này độc lập: $$p(\theta, \mu) = p(\theta)\, p(\mu)$$. Sau khi thấy cả hai tập dữ liệu,

$$
p(\theta, \mu \mid D_l, D_u) \propto p(\theta)\, p(\mu) \prod_{i=1}^{n_l} p(y_i \mid x_i, \theta)\, p(x_i \mid \mu) \prod_{j=1}^{n_u} p(u_j \mid \mu)
$$

$$
= \Big[ p(\theta) \prod_{i} p(y_i \mid x_i, \theta) \Big] \cdot \Big[ p(\mu) \prod_{i} p(x_i \mid \mu) \prod_{j} p(u_j \mid \mu) \Big] .
$$

Ngoặc thứ nhất chứa mọi điều ta học được về $$\theta$$, và nó chỉ gồm dữ liệu có nhãn. Tập không nhãn $$D_u$$ chỉ xuất hiện trong ngoặc thứ hai, vốn nói về $$\mu$$. Không có mối liên hệ giữa $$\theta$$ và $$\mu$$, dữ liệu không nhãn chẳng thay đổi gì ở bộ phân loại.

## Cực tiểu hóa entropy {#entropy-minimization}
Giả định cụm nói rằng biên nên tránh các vùng dày đặc. Nói cách khác, bộ phân loại nên **tự tin** trên các điểm không nhãn: một điểm nằm gần biên sẽ nhận một dự đoán không chắc chắn. Grandvalet và Bengio (2004) biến ý này thành một hàm mất mát, gọi là cực tiểu hóa entropy (entropy minimization). Gọi $$p_\theta(\cdot \mid u)$$ là phân phối lớp được dự đoán trên $$C$$ lớp,

$$
\mathcal{L} = \frac{1}{n_l} \sum_{i=1}^{n_l} \ell_{\text{CE}}\big(y_i, p_\theta(\cdot \mid x_i)\big) + \lambda\, \frac{1}{n_u} \sum_{j=1}^{n_u} H\big(p_\theta(\cdot \mid u_j)\big), \qquad H(p) = -\sum_{c=1}^{C} p_c \log p_c .
$$

Số hạng [[Entropy]] bằng 0 với một dự đoán one-hot và bằng $$\log C$$ với một dự đoán đều. Cực tiểu hóa nó sẽ đẩy mọi điểm không nhãn ra xa biên, nên biên dời về chỗ không có điểm nào. Cùng ý tưởng này nằm sau các transductive SVM (SVM truyền dẫn), vốn cực đại hóa lề trên cả các điểm không nhãn ([[Support Vector Machines]]). Rủi ro thì rõ ràng: entropy cũng có thể nhỏ khi mô hình tự tin mà sai, và một mạng linh hoạt có thể khiến mọi dự đoán trên dữ liệu không nhãn trở nên tự tin ngay từ đầu quá trình huấn luyện, khóa chặt những phỏng đoán đầu tiên của nó. Ngày nay cực tiểu hóa entropy hiếm khi được dùng riêng, nhưng nó xuất hiện trở lại bên trong pseudo-labelling và trong bước làm sắc của MixMatch.

## Pseudo-labelling và self-training {#pseudo-labelling-and-self-training}
Self-training (tự huấn luyện) là phương pháp đơn giản nhất, và cũng thuộc loại lâu đời nhất: huấn luyện trên dữ liệu có nhãn, dự đoán dữ liệu không nhãn, coi những dự đoán tự tin là nhãn, huấn luyện lại, rồi lặp lại. Ở dạng hiện đại cho mạng sâu (**pseudo-labelling**, gán nhãn giả, Lee 2013), việc này diễn ra ngay trong lúc huấn luyện: trong mỗi batch, với mỗi ví dụ không nhãn, lớp có khả năng cao nhất theo mô hình hiện tại $$\hat y_j = \arg\max_c p_\theta(c \mid u_j)$$ trở thành nhãn đích nếu mô hình đủ tự tin,

$$
\mathcal{L}_u = \frac{1}{n_u} \sum_{j=1}^{n_u} \mathbb{1}\big[\max_c p_\theta(c \mid u_j) \ge \tau\big]\; \ell_{\text{CE}}\big(\hat y_j, p_\theta(\cdot \mid u_j)\big) .
$$

Bản gốc của Lee không có ngưỡng: nó dùng mọi ví dụ không nhãn và tăng chậm trọng số của $$\mathcal{L}_u$$ từ 0 lên. Ngưỡng tự tin được thêm vào ở các nghiên cứu sau và nay đã thành chuẩn. Huấn luyện với một nhãn cứng bằng đúng argmax của chính mô hình sẽ làm giảm entropy của dự đoán đó, nên pseudo-labelling là một dạng cực tiểu hóa entropy; khi có ngưỡng, nó chỉ tác động lên các điểm mà mô hình tự tin.

<figure class="nb-fig">
<img src="/assets/img/notebook/semi-supervised-learning-unlabelled-losses.png" alt="Ba đường cong hình chuông biểu diễn loss trên một ví dụ không nhãn, từ 0 đến 0.7, theo logit của một bộ phân loại nhị phân từ -8 đến 8. Cả ba đạt đỉnh 0.69 tại logit 0. Cực tiểu hóa entropy (xanh dương) rộng nhất và tròn ở đỉnh; self-training (đỏ) có một mũi nhọn tại 0 và giảm nhanh nhất; nhãn đích làm sắc với T = 1/2 (xanh lá) nằm giữa hai đường kia, tròn ở đỉnh." width="480" loading="lazy">
<figcaption>Hình 2. Loss mà ba phương pháp đặt lên một ví dụ không nhãn của bộ phân loại nhị phân, theo logit của nó (0 là biên quyết định). Cả ba đều lớn nhất, log 2 ≈ 0.69, ngay trên biên và tiến về 0 khi dự đoán trở nên tự tin theo hướng nào cũng vậy, nên mỗi phương pháp đều đẩy các điểm không nhãn ra xa biên. Cực tiểu hóa entropy (xanh dương) tác động xa nhất; self-training với nhãn cứng của chính mô hình, ở đây không có ngưỡng (đỏ), có mũi nhọn tại 0 và chủ yếu tác động gần biên; nhãn đích được làm sắc với nhiệt độ ½, như trong MixMatch (xanh lá), nằm ở giữa.
<span class="nb-credit">Nguồn: Kevin P. Murphy (2022), <a href="https://probml.github.io/pml-book/book1.html">Probabilistic Machine Learning: An Introduction</a>, Fig. 19.9. File hình theo giấy phép MIT (probml/pml-book).</span></figcaption>
</figure>

Kiểu thất bại chính là **thiên kiến xác nhận (confirmation bias)**. Một nhãn giả sai được dùng để huấn luyện như thể nó đúng, khiến mô hình càng tự tin hơn vào lỗi đó, và thế là nhãn giả sai vẫn giữ nguyên ở vòng sau. Lỗi còn lan ra: một nhãn sai ở rìa một cụm kéo theo các điểm lân cận. Các cách phòng vệ đều nhằm giới hạn mức độ mô hình được tin vào chính nó:

- một **ngưỡng tự tin** $$\tau$$ cao, để chỉ dùng những dự đoán nhiều khả năng đúng (cái giá là bỏ qua các ví dụ khó);
- **chọn cân bằng theo lớp**, lấy những ví dụ tự tin nhất trong từng lớp để các lớp dễ không lấn át;
- tạo lại nhãn giả từ một **mô hình riêng** hoặc một **mô hình lấy trung bình** (gọi là teacher) thay vì chính mô hình đang được huấn luyện;
- **thêm nhiễu và tăng cường dữ liệu (augmentation)** vào đầu vào của student, để nó không thể chỉ sao chép teacher; đây là thành phần then chốt của FixMatch và Noisy Student ở phần sau.

Độ tự tin cũng phải có ý nghĩa: các mạng quá tự tin vượt qua ngưỡng với câu trả lời sai, và đó là một lý do khiến [[Calibration and Uncertainty|calibration]] quan trọng ở đây.

## Consistency regularization {#consistency-regularization}
Một cách khác để dùng dữ liệu không nhãn (consistency regularization, chính quy hóa nhất quán): dự đoán không nên thay đổi khi ta áp những nhiễu loạn không làm đổi nhãn. Thêm nhiễu, dropout hoặc augmentation vào một ví dụ không nhãn hai lần; hai dự đoán phải khớp nhau. Cách này không dùng nhãn nào và áp đặt tính trơn: hàm phải phẳng theo những hướng mà các nhiễu loạn dò tới, và với augmentation tốt thì đó là những hướng nằm dọc theo đa tạp dữ liệu.

### Π-model {#the-π-model}
Π-model (Laine và Aila 2017; Sajjadi et al. 2016 đề xuất cùng ý tưởng) cho mỗi ví dụ không nhãn đi qua mạng hai lần với augmentation và dropout ngẫu nhiên khác nhau, $$\tilde u, \tilde u'$$, rồi phạt bình phương độ chênh giữa hai phân phối dự đoán:

$$
\mathcal{L}_u = \frac{1}{n_u} \sum_{j} \big\lVert p_\theta(\cdot \mid \tilde u_j) - p_\theta(\cdot \mid \tilde u'_j) \big\rVert^2 .
$$

Trọng số của số hạng này được tăng dần từ 0 trong giai đoạn đầu huấn luyện, vì những dự đoán ban đầu chưa có ý nghĩa gì, và ép chúng khớp nhau chỉ làm lan nhiễu. Cả hai nhánh đều là cùng một mạng đang thay đổi, nên nhãn đích bị nhiễu.

### Mean Teacher {#mean-teacher}
Mean Teacher (Tarvainen và Valpola 2017) làm nhãn đích ổn định hơn bằng cách tính nó bằng một **teacher** có trọng số là trung bình trượt lũy thừa (exponential moving average, EMA) của trọng số student:

$$
\theta'_t = \alpha\, \theta'_{t-1} + (1 - \alpha)\, \theta_t ,
$$

$$
\mathcal{L}_u = \frac{1}{n_u} \sum_{j} \big\lVert p_\theta(\cdot \mid \tilde u_j) - p_{\theta'}(\cdot \mid \tilde u'_j) \big\rVert^2 ,
$$

với $$\alpha$$ từ 0.99 đến 0.999. Khai triển công thức truy hồi sẽ thấy teacher là trung bình có trọng số của các student trong quá khứ với trọng số $$(1-\alpha)\alpha^k$$, tức là trung bình trên khoảng $$1/(1-\alpha)$$ bước (chứng minh có trong bài [[Self-Supervised Learning]], nơi BYOL và DINO dùng cùng kiểu cập nhật này). Trung bình các trọng số dọc theo quỹ đạo huấn luyện thường chính xác hơn trọng số mới nhất, và nó thay đổi chậm, nên student nhận được nhãn đích tốt hơn và ổn định hơn. Virtual adversarial training (VAT, huấn luyện đối kháng ảo) dùng cùng ý tưởng nhất quán, nhưng với nhiễu loạn nhỏ tệ nhất thay vì nhiễu loạn ngẫu nhiên.

<figure class="nb-fig">
<img src="/assets/img/notebook/semi-supervised-learning-mean-teacher.png" alt="Sơ đồ. Một ảnh đầu vào có nhãn là số nhà 3 đi vào hai mạng được vẽ như chồng các lớp: một mô hình student màu cam với tham số theta và nhiễu eta, và một mô hình teacher màu xanh dương với tham số theta phẩy và nhiễu eta phẩy. Một mũi tên ghi trung bình trượt lũy thừa đi từ theta sang theta phẩy. Mỗi mạng cho ra một biểu đồ cột xác suất các lớp, cả hai đều cao nhất ở số 3. Một chi phí phân loại nối đầu ra của student với nhãn one-hot 3 ở bên trái; một chi phí nhất quán nối đầu ra của student và của teacher." width="640" loading="lazy">
<figcaption>Hình 3. Mean Teacher trên một ví dụ có nhãn. Cùng một đầu vào đi qua student (cam) và teacher (xanh dương), mỗi mạng có nhiễu riêng η, η′. Student được huấn luyện với hai chi phí: chi phí phân loại so với nhãn, chỉ dùng cho dữ liệu có nhãn, và chi phí nhất quán với dự đoán của teacher, dùng cho mọi ví dụ. Teacher không bao giờ được huấn luyện bằng gradient: trọng số θ′ của nó là trung bình trượt của trọng số θ của student.
<span class="nb-credit">Nguồn: Tarvainen &amp; Valpola (2017), <a href="https://arxiv.org/abs/1703.01780">Mean teachers are better role models: Weight-averaged consistency targets improve semi-supervised deep learning results</a>, Fig. 2.</span></figcaption>
</figure>

## FixMatch {#fixmatch}
FixMatch (Sohn et al. 2020) kết hợp hai ý tưởng trên thành một phương pháp đơn giản và, vào thời điểm đó, tốt nhất trên các benchmark tiêu chuẩn. Với mỗi ảnh không nhãn, nó tạo ra hai phiên bản (view):

- một augmentation **yếu** $$\alpha(u)$$: lật ngang ngẫu nhiên và dịch chuyển một chút; dự đoán trên view này đáng tin cậy;
- một augmentation **mạnh** $$\mathcal{A}(u)$$: biến dạng mạnh bằng RandAugment hoặc CTAugment (màu sắc, độ tương phản, kéo xiên, giảm số mức màu và nhiều phép khác), rồi đến Cutout, xóa trắng một vùng hình vuông.

Dự đoán của mô hình trên view yếu trở thành một nhãn giả cứng, chỉ được dùng nếu mô hình tự tin, và mô hình được huấn luyện để dự đoán nhãn đó trên view mạnh. Với một batch có nhãn gồm $$B$$ ảnh và một batch không nhãn gồm $$\mu B$$ ảnh:

$$
\ell_s = \frac{1}{B} \sum_{b=1}^{B} \ell_{\text{CE}}\big(y_b,\; p_\theta(\cdot \mid \alpha(x_b))\big) ,
$$

$$
q_b = p_\theta(\cdot \mid \alpha(u_b)), \qquad \hat q_b = \arg\max_c\, q_{b,c} ,
$$

$$
\ell_u = \frac{1}{\mu B} \sum_{b=1}^{\mu B} \mathbb{1}\big[\max_c q_{b,c} \ge \tau\big]\; \ell_{\text{CE}}\big(\hat q_b,\; p_\theta(\cdot \mid \mathcal{A}(u_b))\big) ,
$$

$$
\mathcal{L} = \ell_s + \lambda_u\, \ell_u .
$$

Bài báo dùng $$\tau = 0.95$$, $$\mu = 7$$ (bảy ảnh không nhãn cho mỗi ảnh có nhãn) và $$\lambda_u = 1$$. Nhãn giả $$\hat q_b$$ được coi là hằng số: không có gradient nào chảy qua nhánh yếu. Hãy để ý mẫu số: $$\ell_u$$ được chia cho kích thước của cả batch không nhãn, chứ không chia cho số ví dụ vượt ngưỡng. Vì vậy ở đầu quá trình huấn luyện, khi ít ví dụ vượt ngưỡng, số hạng không giám sát tự động nhỏ; không cần lịch tăng dần trọng số.

Vì sao sự bất đối xứng này hiệu quả: view yếu gần với phân phối huấn luyện, nên dự đoán trên nó là nhãn giả đáng tin nhất mà mô hình tạo ra được. View mạnh thì khó, nên việc khớp nhãn trên đó buộc mô hình trở nên bất biến với các biến dạng lớn, và đó chính là consistency regularization. Dự đoán nhãn của một view khó từ nhãn của một view dễ cũng chính là điều ngăn mô hình chỉ đơn giản tự xác nhận chính nó trên cùng một đầu vào.

Hình 4 cho thấy toàn bộ phương pháp trên một ảnh không nhãn.

<figure class="nb-fig">
<img src="/assets/img/notebook/semi-supervised-learning-fixmatch.png" alt="Sơ đồ: một ảnh con ngựa không nhãn tách thành một bản augmentation yếu (gần như không đổi) và một bản augmentation mạnh (màu sắc bị biến dạng nặng và một vùng bị xóa trắng). Bản yếu đi qua mô hình, cho ra một biểu đồ cột dự đoán có đường ngưỡng nét đứt, và một cột vượt qua ngưỡng; nó trở thành nhãn giả one-hot. Bản mạnh đi qua cùng mô hình, cho ra một dự đoán phẳng hơn, và cross-entropy H(p, q) giữa nhãn giả và dự đoán đó chính là loss." width="600" loading="lazy">
<figcaption>Hình 4. FixMatch trên một ảnh không nhãn. Dự đoán trên view augmentation yếu (phía trên) vượt ngưỡng tự tin (đường nét đứt), nên arg max của nó trở thành một nhãn giả one-hot. Dự đoán của cùng mô hình trên view augmentation mạnh (phía dưới) được huấn luyện để tiến về nhãn đó bằng cross-entropy. Nếu không lớp nào vượt ngưỡng, ảnh này sẽ không đóng góp gì vào loss.
<span class="nb-credit">Nguồn: Sohn et al. (2020), <a href="https://arxiv.org/abs/2001.07685">FixMatch: Simplifying Semi-Supervised Learning with Consistency and Confidence</a>, Fig. 1.</span></figcaption>
</figure>

### Ảnh không nhãn nào vượt ngưỡng {#which-unlabelled-images-pass-the-threshold}
Một batch gồm sáu ảnh không nhãn, ba lớp (mèo, chó, ô tô), $$\tau = 0.95$$. Dự đoán của mô hình trên các view yếu:

| ảnh | p(mèo) | p(chó) | p(ô tô) | max | vượt ngưỡng? | nhãn giả |
|---|---|---|---|---|---|---|
| u1 | 0.97 | 0.02 | 0.01 | 0.97 | có | mèo |
| u2 | 0.90 | 0.08 | 0.02 | 0.90 | không | không có |
| u3 | 0.01 | 0.98 | 0.01 | 0.98 | có | chó |
| u4 | 0.50 | 0.45 | 0.05 | 0.50 | không | không có |
| u5 | 0.02 | 0.02 | 0.96 | 0.96 | có | ô tô |
| u6 | 0.40 | 0.30 | 0.30 | 0.40 | không | không có |

Có ba ảnh vượt ngưỡng. Giả sử dự đoán trên view mạnh của ba ảnh này là u1: (0.70, 0.25, 0.05), u3: (0.20, 0.75, 0.05), u5: (0.10, 0.05, 0.85). Cross-entropy với nhãn giả bằng trừ log của xác suất ở lớp đó:

$$
-\log 0.70 = 0.357, \qquad -\log 0.75 = 0.288, \qquad -\log 0.85 = 0.163 .
$$

Ba ảnh không vượt ngưỡng đóng góp 0, và tổng được chia cho cả sáu:

$$
\ell_u = \frac{0.357 + 0.288 + 0.163 + 0 + 0 + 0}{6} = 0.134 .
$$

Để ý u2: dự đoán 0.90 nhiều khả năng là đúng, nhưng nó bị bỏ qua. Đó là cái giá của một ngưỡng cao: ít nhãn giả sai hơn, nhưng các ví dụ khó, tức những ví dụ gần biên mà mô hình cần được giúp nhất, được dùng muộn hoặc không bao giờ được dùng. Vì lý do này, các biến thể sau đó điều chỉnh ngưỡng: FlexMatch (Zhang et al. 2021) hạ ngưỡng cho những lớp mà mô hình học còn kém, còn FreeMatch (Wang et al. 2023) bắt đầu với ngưỡng thấp rồi nâng dần khi mô hình tự tin hơn. Trong quá trình huấn luyện, khi mô hình tốt dần lên, sẽ có nhiều ảnh không nhãn vượt ngưỡng hơn và số hạng không giám sát tự lớn lên.

### MixMatch {#mixmatch}
MixMatch (Berthelot et al. 2019), phương pháp mà FixMatch đã đơn giản hóa, thì tạo nhãn giả mềm. Nó lấy trung bình các dự đoán trên $$K$$ augmentation của mỗi ảnh không nhãn và **làm sắc (sharpen)** giá trị trung bình đó với một nhiệt độ $$T$$:

$$
\mathrm{Sharpen}(p, T)_c = \frac{p_c^{1/T}}{\sum_{c'} p_{c'}^{1/T}} .
$$

Với $$T = 0.5$$, trung bình $$(0.6, 0.3, 0.1)$$ trở thành $$(0.36, 0.09, 0.01) / 0.46 = (0.783, 0.196, 0.022)$$: entropy thấp hơn, đúng như cực tiểu hóa entropy đòi hỏi, nhưng vẫn mềm. Sau đó các ví dụ có nhãn và không nhãn cùng với nhãn (giả) của chúng được kết hợp bằng MixUp, phương pháp huấn luyện trên các tổ hợp lồi của từng cặp đầu vào và của nhãn tương ứng. FixMatch cho thấy phần lớn bộ máy này có thể thay bằng một ngưỡng và một augmentation mạnh.

## Label propagation trên đồ thị {#label-propagation-on-a-graph}
Label propagation (lan truyền nhãn) chuyển nhãn từ mỗi điểm sang các láng giềng của nó. Lấy bốn điểm xếp thành hàng, $$1 - 2 - 3 - 4$$. Điểm 1 có nhãn lớp 1, nên điểm số của nó là $$f_1 = 1$$. Điểm 4 có nhãn lớp 0, nên $$f_4 = 0$$. Điểm 2 và 3 không có nhãn và bắt đầu ở 0. Ở mỗi vòng, mỗi điểm không nhãn nhận trung bình điểm số của hai láng giềng ở vòng trước:

| vòng | $$f_1$$ | $$f_2$$ | $$f_3$$ | $$f_4$$ |
|---|---|---|---|---|
| bắt đầu | 1 | 0 | 0 | 0 |
| 1 | 1 | 0.5 | 0 | 0 |
| 2 | 1 | 0.5 | 0.25 | 0 |
| 3 | 1 | 0.625 | 0.25 | 0 |
| 4 | 1 | 0.625 | 0.3125 | 0 |
| sau nhiều vòng | 1 | 0.667 | 0.333 | 0 |

Điểm 2, nằm cạnh nhãn lớp 1, kết thúc ở trên 0.5 và được dự đoán là lớp 1. Điểm 3 kết thúc ở dưới 0.5 và được dự đoán là lớp 0.

**Với dữ liệu thật**, các điểm tạo thành một đồ thị. Các đỉnh của nó là toàn bộ $$n = n_l + n_u$$ điểm, cả có nhãn lẫn không nhãn, và mỗi cạnh có một trọng số $$W_{ij}$$, lớn khi hai điểm gần nhau. Một lựa chọn phổ biến là $$W_{ij} = \exp(-\lVert x_i - x_j \rVert^2 / 2\sigma^2)$$ với $$k$$ láng giềng gần nhất của mỗi điểm và bằng 0 với các cặp còn lại. Trong thực tế, các điểm là embedding từ một encoder đã pretrain, chứ không phải pixel thô.

**Phép lấy trung bình đạt được điều gì.** Gọi $$f_i$$ là điểm số của lớp 1 tại đỉnh $$i$$, được cố định $$f_i = y_i \in \{0, 1\}$$ trên các đỉnh có nhãn. Giả định trơn nói rằng các đỉnh nối với nhau nên có điểm số gần nhau. Vậy ta muốn đại lượng sau có giá trị nhỏ:

$$
E(f) = \frac{1}{2} \sum_{i, j} W_{ij} (f_i - f_j)^2 ,
$$

nó tăng lên khi hai đỉnh nối chặt với nhau lại có điểm số khác nhau.

### Phép cập nhật lặp {#the-iterative-update}
Các điểm số làm $$E$$ nhỏ nhất chính là các điểm số mà mỗi đỉnh không nhãn bằng trung bình của các láng giềng. Để thấy điều này, cho đạo hàm theo một $$f_i$$ không nhãn bằng 0. Số hạng $$(f_i - f_j)^2$$ xuất hiện hai lần trong tổng kép, một lần dưới dạng $$(i, j)$$ và một lần dưới dạng $$(j, i)$$, và $$W$$ đối xứng, nên

$$
\frac{\partial E}{\partial f_i} = 2 \sum_j W_{ij} (f_i - f_j)
$$

$$
= 2 \Big( d_i f_i - \sum_j W_{ij} f_j \Big) = 0, \qquad d_i = \sum_j W_{ij} ,
$$

$$
f_i = \frac{1}{d_i} \sum_j W_{ij} f_j .
$$

Đây là trung bình có trọng số của điểm số các láng giềng, trong đó láng giềng gần được tính nhiều hơn. Một hàm có tính chất này gọi là **hàm điều hòa (harmonic function)** trên đồ thị (Zhu, Ghahramani và Lafferty 2003).

Để cập nhật mọi đỉnh cùng lúc, chia mỗi hàng của $$W$$ cho tổng của hàng đó: $$P = D^{-1} W$$, với $$D$$ là ma trận đường chéo chứa các tổng $$d_i$$. Rồi lặp lại điều ta vừa làm bằng tay:

$$
f \leftarrow P f, \quad \text{then reset } f_i = y_i \text{ on the labelled nodes} .
$$

Nhãn chảy dần ra ngoài dọc theo các cạnh, mỗi lần một bước, và đó là nguồn gốc của cái tên.

Với $$C$$ lớp, ta chạy cùng phép cập nhật trên một ma trận $$F \in \mathbb{R}^{n \times C}$$ có mỗi cột cho một lớp, rồi dự đoán $$\arg\max_c F_{ic}$$; Hình 1 được tính đúng theo cách đó.

Cũng có thể hiểu điều này theo xác suất. $$P_{ij}$$ là xác suất để một người đang đứng ở đỉnh $$i$$, chọn ngẫu nhiên một cạnh để đi, bước sang $$j$$. Khi đó $$f_i$$ là xác suất để một đường đi ngẫu nhiên xuất phát từ $$i$$ chạm tới một đỉnh có nhãn lớp 1 trước khi chạm tới một đỉnh lớp 0.

### Nghiệm dạng đóng {#the-closed-form}
Sắp xếp các đỉnh có nhãn lên trước và chia $$P$$ thành các khối:

$$
P = \begin{pmatrix} P_{ll} & P_{lu} \\ P_{ul} & P_{uu} \end{pmatrix}, \qquad f = \begin{pmatrix} f_l \\ f_u \end{pmatrix} .
$$

Điểm bất động của phép lặp thỏa mãn $$f_u = P_{ul} f_l + P_{uu} f_u$$. Giải theo $$f_u$$:

$$
(I - P_{uu})\, f_u = P_{ul}\, f_l
$$

$$
f_u = (I - P_{uu})^{-1} P_{ul}\, f_l .
$$

Với bốn điểm ở trên, hai điều kiện là $$f_2 = (1 + f_3)/2$$ và $$f_3 = (f_2 + 0)/2$$. Giải ra ta được $$f_2 = 2/3$$ và $$f_3 = 1/3$$, đúng các giá trị mà các vòng lặp đang tiến tới: nhãn được nội suy tuyến tính dọc theo chuỗi.

**Khi nào dùng được.** $$I - P_{uu}$$ khả nghịch khi mọi đỉnh không nhãn đều nối được tới một đỉnh có nhãn nào đó. Khi đó một đường đi ngẫu nhiên giữa các đỉnh không nhãn cuối cùng luôn rời khỏi chúng, nên $$P_{uu}^t \to 0$$. Phép lặp hội tụ về nghiệm này cũng vì lý do đó.

**Chi phí.** Nghiệm dạng đóng đòi hỏi giải một hệ với ma trận $$n_u \times n_u$$, nên với đồ thị lớn, người ta dùng phép lặp thưa.

**Label spreading** (Zhou et al. 2004) là một biến thể phổ biến cho phép cả các đỉnh có nhãn thay đổi, nhờ đó chịu được một vài nhãn sai. Nó lặp lại $$F \leftarrow \alpha S F + (1 - \alpha) Y$$: mỗi đỉnh trộn điểm số của các láng giềng với nhãn $$Y$$ đã cho của chính nó. Ở đây $$S = D^{-1/2} W D^{-1/2}$$ là $$W$$ được chuẩn hóa đối xứng và $$0 < \alpha < 1$$. Nó hội tụ về $$F^* = (1 - \alpha)(I - \alpha S)^{-1} Y$$.

Các phương pháp đồ thị chỉ tốt bằng chính đồ thị. Trên pixel thô, láng giềng gần nhất phản ánh màu sắc và nền ảnh nhiều hơn là lớp; trên đặc trưng từ một encoder đã pretrain tốt, chúng hoạt động tốt, và label propagation trên những đặc trưng như vậy là một baseline rẻ mà mạnh.

## Pretrain trước {#pretraining-first}
Từ khoảng năm 2020, cách mạnh nhất để tận dụng một tập không nhãn lớn thường không phải là một hàm mất mát semi-supervised cổ điển, mà là **pretrain self-supervised rồi fine-tune** trên số ít nhãn ([[Self-Supervised Learning]], [[Transfer Learning]]). Dữ liệu không nhãn định hình biểu diễn; sau đó nhãn chỉ cần vẽ một đường biên trong một không gian mà các lớp vốn đã tụ thành cụm, tức là giả định cụm được làm cho đúng ngay từ cách xây dựng. SimCLRv2 (Chen et al. 2020) đưa ra phiên bản ba giai đoạn: pretrain self-supervised một mạng lớn, fine-tune nó trên 1% hoặc 10% số nhãn của ImageNet, rồi distill nó vào một student trên dữ liệu không nhãn bằng các dự đoán mềm của mô hình đã fine-tune ([[Knowledge Distillation]]), và đây cũng là một dạng self-training. Mô hình pretrain càng lớn càng tiết kiệm nhãn. Với ngôn ngữ cũng vậy: một mô hình ngôn ngữ đã pretrain, fine-tune trên vài trăm ví dụ hoặc được prompt với vài ví dụ trong ngữ cảnh, thường thắng mọi phương pháp semi-supervised huấn luyện từ đầu. Hai hướng này kết hợp được với nhau: đặt consistency regularization kiểu FixMatch lên trên một backbone đã pretrain, khi có nhiều ví dụ không nhãn từ chính bài toán đích. Nhưng hãy đo xem nó thêm được bao nhiêu: Zhang et al. (2025) thấy rằng fine-tune một vision foundation model theo kiểu tiết kiệm tham số, chỉ dùng phần có nhãn, thường đã ngang bằng các phương pháp semi-supervised.

### Noisy Student {#noisy-student}
Noisy Student (Xie et al. 2020) cho thấy self-training thuần túy vẫn hiệu quả ở quy mô rất lớn nếu student được **thêm nhiễu**. Huấn luyện một teacher trên ImageNet có nhãn; dùng nó gán nhãn giả cho một tập ảnh web không nhãn lớn hơn nhiều (khoảng 300 triệu ảnh); huấn luyện một student bằng hoặc lớn hơn teacher trên dữ liệu có nhãn cộng với dữ liệu nhãn giả, với nhiễu mạnh: RandAugment trên đầu vào, dropout và stochastic depth trong mô hình; rồi lấy student làm teacher mới và lặp lại. Teacher dự đoán trên ảnh sạch, student học trên ảnh đã thêm nhiễu: lại là sự bất đối xứng của FixMatch. Kết quả cải thiện accuracy trên ImageNet, và đặc biệt là trên các benchmark về độ bền vững, so với cùng kiến trúc chỉ huấn luyện bằng nhãn. Nhận dạng giọng nói cũng dùng vòng lặp này: một mô hình mạnh chép lời cho âm thanh không nhãn để huấn luyện mô hình kế tiếp.

## Đánh giá công bằng các phương pháp semi-supervised {#evaluating-semi-supervised-methods-fairly}
Kết quả trong các bài báo về semi-supervised learning rất dễ bị đánh giá quá cao. Oliver et al. (2018), "Realistic Evaluation of Deep Semi-Supervised Learning Algorithms", tinh chỉnh baseline có giám sát với cùng ngân sách như các phương pháp, và mức cải thiện co lại. Với Π-model trên CIFAR-10 dùng 4,000 nhãn, bài báo gốc báo cáo lỗi giảm từ 34.85% xuống 12.36%; còn Oliver et al. chỉ đo được từ 20.26% xuống 16.37%. Dữ liệu không nhãn thuộc những lớp không có trong tập có nhãn thậm chí có thể khiến một phương pháp tệ hơn so với chỉ dùng phần có nhãn. Danh sách cần kiểm tra:

- **Cùng tập có nhãn, cùng backbone, cùng ngân sách huấn luyện** cho mọi phương pháp và cho baseline có giám sát. Baseline phải được tinh chỉnh cẩn thận như phương pháp; với augmentation và chính quy hóa tốt, nó thường mạnh hơn nhiều so với con số được báo cáo.
- **Một tập validation thực tế.** Nếu chỉ có 250 nhãn, thì không có tập validation có nhãn 5,000 ảnh nào để chỉnh siêu tham số. Chỉnh trên một tập validation lớn là âm thầm dùng nhiều nhãn hơn hẳn so với con số phương pháp tuyên bố. Hãy dùng tập validation không lớn hơn mức mà tập có nhãn cho phép, hoặc cross-validation trên chính tập đó ([[Train, Validation and Test Sets]]), và báo cáo cách đã chọn siêu tham số.
- **Nhiều cách chia tập có nhãn.** Với 25 nhãn mỗi lớp, chọn 25 ví dụ nào ảnh hưởng rất lớn. Hãy báo cáo giá trị trung bình và độ phân tán qua nhiều lần rút ngẫu nhiên tập có nhãn, chứ không phải một seed duy nhất ([[Experiments and Statistics]]).
- **So sánh với transfer learning.** Fine-tune một mô hình đã pretrain trên cùng số nhãn là baseline cần vượt qua trong thực tế.
- **Kiểm tra với dữ liệu không nhãn thực tế.** Tập không nhãn có thêm lớp lạ hoặc có tỉ lệ lớp khác với tập có nhãn là chuyện bình thường ngoài các benchmark; hãy kiểm tra rằng phương pháp không tệ hơn việc bỏ qua chúng.
- **Báo cáo số lượng nhãn, không chỉ tỉ lệ phần trăm**, và lấy accuracy khi dùng toàn bộ nhãn làm mức trần.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">FixMatch với $$\tau = 0.95$$ nhận bốn ảnh không nhãn, xác suất lớn nhất trên view yếu lần lượt là 0.98, 0.93, 0.96 và 0.50. Trên view mạnh, hai ảnh vượt ngưỡng cho nhãn giả của mình xác suất 0.8 và 0.5. Hãy tính $$\ell_u$$.</summary>

Chỉ hai ảnh có 0.98 và 0.96 vượt ngưỡng. Loss của chúng là $$-\ln 0.8 = 0.223$$ và $$-\ln 0.5 = 0.693$$, và tổng được chia cho cả bốn ảnh, chứ không chỉ cho hai ảnh vượt ngưỡng:

$$
\ell_u = \frac{0.223 + 0.693 + 0 + 0}{4} = 0.229 .
$$

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao FixMatch lấy nhãn giả từ view yếu và huấn luyện trên view mạnh, chứ không làm ngược lại?</summary>

View yếu gần với phân phối huấn luyện, nên dự đoán trên nó là nhãn đáng tin nhất mà mô hình có thể đưa ra. Bắt mô hình dự đoán đúng nhãn đó trên một view bị biến dạng mạnh buộc nó phải bất biến với những thay đổi lớn, đó chính là phần nhất quán (consistency). Nếu dự đoán trên cùng một view dễ thì mô hình chỉ việc tự xác nhận phỏng đoán của mình (xem [FixMatch](#fixmatch)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">"Thêm dữ liệu không nhãn thì không thể có hại: tệ nhất là mô hình bỏ qua nó." Câu này sai ở đâu?</summary>

Mọi phương pháp đều cài sẵn một mối liên hệ giữa $$p(x)$$ và $$p(y \mid x)$$, chẳng hạn giả định cụm (cluster assumption), và dựa vào nó. Nếu ranh giới giữa các lớp đi qua một vùng dày đặc, hoặc tập không nhãn có những lớp không có trong tập có nhãn hay có tỉ lệ lớp khác, thì mối liên hệ đó đẩy ranh giới về sai chỗ và accuracy có thể thấp hơn cả mô hình chỉ dùng dữ liệu có nhãn (xem [Khi nào nó không giúp được](#when-it-cannot-help)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trên một đường gồm năm nút $$1 - 2 - 3 - 4 - 5$$ với trọng số cạnh bằng 1, nút 1 có nhãn $$f_1 = 1$$ và nút 5 có nhãn $$f_5 = 0$$. Label propagation cho các nút 2, 3 và 4 điểm bao nhiêu?</summary>

Mỗi điểm chưa có nhãn bằng trung bình của các nút kề, nên nhãn được nội suy tuyến tính dọc theo chuỗi: $$f_2 = 0.75$$, $$f_3 = 0.5$$, $$f_4 = 0.25$$. Kiểm tra: $$(1 + 0.5)/2 = 0.75$$, $$(0.75 + 0.25)/2 = 0.5$$ và $$(0.5 + 0)/2 = 0.25$$ (xem [Phép cập nhật lặp](#the-iterative-update)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn có 100 ảnh sản phẩm có nhãn, một triệu ảnh không nhãn và một image encoder đã pretrain tốt. Nên thử cách nào trước, và baseline nào mà mọi phương pháp semi-supervised phải vượt qua?</summary>

Hãy bắt đầu từ encoder đã pretrain: linear probe hoặc fine-tune trên 100 nhãn, hoặc label propagation trên đặc trưng của nó. Baseline transfer đó, được tinh chỉnh cẩn thận như phương pháp cần so sánh, là thứ mà một loss semi-supervised phải vượt qua; consistency kiểu FixMatch đặt trên backbone đã pretrain vẫn có thể tăng thêm accuracy khi ảnh không nhãn đến từ cùng bài toán (xem [Pretrain trước](#pretraining-first)).

</details>

## Tìm hiểu thêm {#learn-more}
- [Sohn et al., FixMatch](https://arxiv.org/abs/2001.07685): Hình 1 và Algorithm 1 là toàn bộ phương pháp; các thí nghiệm ablation về ngưỡng và augmentation rất đáng đọc.
- [Berthelot et al., MixMatch](https://arxiv.org/abs/1905.02249) và [Tarvainen and Valpola, Mean Teacher](https://arxiv.org/abs/1703.01780): làm sắc kết hợp MixUp, và teacher EMA.
- [Xie et al., Self-training with Noisy Student](https://arxiv.org/abs/1911.04252): self-training ở quy mô lớn và vì sao student phải được thêm nhiễu.
- Oliver et al., "Realistic Evaluation of Deep Semi-Supervised Learning Algorithms" (NeurIPS 2018): những cạm bẫy khi đánh giá đã nêu ở trên, kèm thí nghiệm.
- [Lilian Weng, Lil'Log](https://lilianweng.github.io/posts/2021-12-05-semi-supervised/): bài "Learning with not Enough Data Part 1: Semi-Supervised Learning" tổng quan các phương pháp consistency, pseudo-labelling và các phương pháp lai.
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): Quyển 1, chương về học với ít ví dụ có nhãn (semi-supervised learning, label propagation).
- Zhu, "Semi-Supervised Learning Literature Survey" (2005) và Chapelle, Schölkopf và Zien (chủ biên), *Semi-Supervised Learning* (2006): các giả định cổ điển, phương pháp đồ thị và transductive SVM.
