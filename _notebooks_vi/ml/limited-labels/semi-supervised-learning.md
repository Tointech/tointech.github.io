---
title: Semi-Supervised Learning
subtitle: "Học bán giám sát"
updated: 2027-01-02
order: 3
tags: [limited-labels, semi-supervised]
aliases: [Semi-Supervised, Pseudo-Labeling, Self-Training, Consistency Regularization, FixMatch]
---
> **Vì sao quan trọng?** Thường thì chỉ vài trăm ví dụ có nhãn, còn cả triệu ví dụ thì không: vài đoạn giọng nói đã được chép lại so với hàng giờ âm thanh thô, vài ảnh sản phẩm đã gắn thẻ so với cả danh mục, một nhúm bài đánh giá đã chấm điểm so với toàn bộ trang web. Semi-supervised learning (học bán giám sát) huấn luyện trên cả hai. Số ít nhãn cho biết các lớp là gì, còn các ví dụ không nhãn cho thấy biên giữa các lớp có thể nằm ở đâu. Trên một số tập dữ liệu kiểm tra tiêu chuẩn, cách này cho accuracy gần bằng khi có đủ mọi nhãn, mà chỉ dùng vài phần trăm số nhãn. Trên dữ liệu khác, nó không giúp được gì, thậm chí còn gây hại. Bài này giải thích các phương pháp, khi nào chúng có ích, và cách kiểm tra chúng một cách công bằng.

**Cần biết trước:** [[Transfer Learning]] · [[Self-Supervised Learning]] · [[Entropy]] · [[k-Means Clustering]] · [[k-Nearest Neighbors]] · [[Regularization]] · [[Train, Validation and Test Sets]]<br>**Đọc tiếp:** [[Weak Supervision]] · [[Multiple Instance Learning]] · [[Experiments and Statistics]] · [[Graph Neural Networks]]
{: .nb-path}

## Ít nhãn, nhiều ví dụ không nhãn {#a-few-labels-many-unlabelled-examples}
Có hai tập dữ liệu. Tập có nhãn $$D_l = \{(x_i, y_i)\}_{i=1}^{n_l}$$ gồm $$n_l$$ đầu vào $$x_i$$ kèm nhãn $$y_i$$. Tập không nhãn $$D_u = \{u_j\}_{j=1}^{n_u}$$ gồm $$n_u$$ đầu vào $$u_j$$ không có nhãn. Cả hai đến từ cùng một nguồn, và $$n_u$$ lớn hơn $$n_l$$ rất nhiều.

Một phép thử tiêu chuẩn dùng CIFAR-10, một tập ảnh nhỏ thuộc 10 lớp với 50,000 ảnh huấn luyện. Chỉ 250 ảnh trong đó, 25 ảnh mỗi lớp, được giữ nhãn. 49,750 ảnh còn lại coi như không có nhãn. Như vậy một phương pháp chỉ được dùng 0.5% số nhãn. Theo cách này, FixMatch, được mô tả bên dưới, đạt accuracy khoảng 95% trên ảnh mới, gần bằng mức mà cùng mạng đó đạt được với cả 50,000 nhãn.

Làm sao những ví dụ không có nhãn lại nói được điều gì về nhãn? Hãy xem Hình 1. Hình có 140 điểm: hai điểm có nhãn, mỗi lớp một điểm, và 138 điểm không nhãn. Trong ví dụ nhân tạo này, mỗi hình lưỡi liềm là một lớp. Nếu chỉ thấy hai điểm có nhãn, lựa chọn tự nhiên là cho mỗi điểm khác nhãn của điểm gần nó hơn ([[k-Nearest Neighbors]] với $$k = 1$$). Khi đó biên là đường thẳng nét đứt nằm chính giữa hai điểm. Nó cắt ngang cả hai hình lưỡi liềm và phân loại sai 22 trong 138 điểm không nhãn. Nhưng các điểm không nhãn cho thấy hình dạng của dữ liệu: hai hình lưỡi liềm với một khe hở ở giữa. Biên màu xanh lá đi theo khe hở và phân loại đúng mọi điểm. Nó được tìm ra bằng label propagation (lan truyền nhãn), được giải thích ở phần sau của bài.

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
<figcaption>Hình 1. Hai hình trăng lưỡi liềm, 140 điểm nhân tạo tạo bằng hàm make_moons của scikit-learn (nhiễu 0.08), trong đó hai điểm có nhãn. Đường nét đứt chỉ dùng nhãn và phân loại sai 22 điểm. Đường cong màu xanh lá là biên sau khi chạy label propagation, trong đó mỗi điểm được nối với 8 láng giềng gần nhất: nó đi theo khe hở, nơi có ít điểm, và phân loại đúng mọi điểm.</figcaption>
</figure>

## Khi nào dữ liệu không nhãn có ích {#when-unlabelled-data-can-help}
Hình 1 đúng là nhờ một giả định: mỗi hình lưỡi liềm thuộc về một lớp. Nói chung, giả định ở đây là các lớp đi theo cách các đầu vào phân bố. Viết $$p(x)$$ cho mật độ của các đầu vào: nó cao ở nơi có nhiều ví dụ và thấp ở nơi có ít. Có ba phiên bản thường gặp của giả định này.

- **Tính trơn (smoothness).** Nếu hai điểm nằm gần nhau và quanh chúng có nhiều điểm, nhiều khả năng chúng có cùng nhãn. "Gần" nghĩa là có thể đi từ điểm này sang điểm kia bằng những bước nhỏ, từ điểm này sang điểm kế tiếp. Trong Hình 1, tính theo đường thẳng thì đầu mút của hình trăng phía dưới không xa hình trăng phía trên, nhưng ở giữa không có điểm nào để bước lên.
- **Giả định cụm (cluster assumption), hay tách ở vùng mật độ thấp (low-density separation).** Các điểm trong cùng một cụm thường có cùng nhãn. Nói ngược lại, biên giữa các lớp nên đi qua những nơi mà $$p(x)$$ thấp. Trong Hình 1, đó là khe hở giữa hai hình trăng.
- **Giả định đa tạp (manifold assumption).** Một bức ảnh 224×224 pixel với 3 màu là một dãy khoảng 150,000 con số, nhưng hầu hết những dãy như vậy trông chỉ như nhiễu. Ảnh thật thay đổi theo ít cách hơn nhiều: vật thể xoay, ánh sáng đổi, máy ảnh di chuyển. Vì vậy dữ liệu thật nằm gần một mặt có số chiều thấp hơn nhiều bên trong không gian của mọi dãy số, gọi là **đa tạp** (manifold), và nhãn ít thay đổi trên những quãng ngắn dọc theo nó. Ảnh không nhãn cho thấy mặt này nằm ở đâu, để ta đo khoảng cách dọc theo nó chứ không theo từng pixel.

Nếu giả định cụm đúng hoàn toàn thì việc này rất đơn giản: tìm các cụm mà không cần nhãn ([[k-Means Clustering]]), sau đó chỉ cần một nhãn cho mỗi cụm là gọi tên được cả cụm.

<figure class="nb-fig">
<div class="nb-widget" data-widget="kmeans" data-config='{"k":4}'></div>
<figcaption>Thử xem: k-means tìm ra bốn nhóm mà không cần nhãn nào. Nếu giả định cụm đúng, gán nhãn một điểm cho mỗi cụm là đủ để gán nhãn cho tất cả; còn nếu biên giữa các lớp chạy xuyên qua giữa một cụm, thì có bao nhiêu dữ liệu không nhãn cũng không làm lộ ra được biên đó.</figcaption>
</figure>

### Khi nào nó không giúp được {#when-it-cannot-help}
Dữ liệu không nhãn chỉ cho ta biết những đầu vào nào hay gặp, tức $$p(x)$$. Thứ mà bộ phân loại cần là $$p(y \mid x)$$, xác suất của mỗi nhãn $$y$$ khi biết đầu vào $$x$$. Dữ liệu không nhãn chỉ giúp được nếu đại lượng thứ nhất nói lên gì đó về đại lượng thứ hai.

**Hai trường hợp trên một đường thẳng.** Đầu vào là các số từ 0 đến 10, và lớp thay đổi ở đâu đó trong khoảng này.

- Các điểm không nhãn tạo thành hai nhóm, một nhóm quanh 2 và một nhóm quanh 8, không có điểm nào gần 5. Lớp nhiều khả năng thay đổi ở khoảng trống, nên các điểm không nhãn cho ta biết nên đặt biên ở đâu.
- Các điểm không nhãn trải đều từ 0 đến 10, và lớp thay đổi ở 7. Một triệu điểm như vậy trông vẫn y hệt dù chỗ thay đổi là 3, 5 hay 7. Chúng không nói gì về biên; chỉ có nhãn mới nói được.

Vậy semi-supervised learning cần một **mối liên hệ** giữa $$p(x)$$ và $$p(y \mid x)$$. Mọi phương pháp dưới đây đều giả định một mối liên hệ như thế, chẳng hạn biên tránh các vùng đông điểm, các điểm kề nhau có cùng nhãn, hoặc một đầu vào bị thay đổi chút ít vẫn giữ nhãn cũ.

**Mối liên hệ sai thì gây hại.** Nếu biên giữa các lớp chạy qua một vùng dày đặc, một phương pháp đẩy biên về vùng mật độ thấp sẽ dời nó đến sai chỗ, và kết quả có thể tệ hơn so với chỉ dùng dữ liệu có nhãn. Dữ liệu không nhãn cũng có thể khác loại với dữ liệu có nhãn. Chúng có thể chứa thêm những lớp lạ, chẳng hạn ảnh chim khi nhãn chỉ có "mèo" và "chó", hoặc tỉ lệ giữa các lớp có thể khác đi. Các thí nghiệm có dùng dữ liệu như vậy thường cho mức cải thiện nhỏ hơn so với bài báo gốc, và đôi khi còn tệ đi (xem mục cuối).

**Một quy tắc kinh nghiệm từ quan hệ nhân quả** (Schölkopf et al. 2012). Hãy hỏi cái nào sinh ra cái nào:

- Nhãn sinh ra đầu vào: vật thể trong ảnh sinh ra các pixel của ảnh. Khi đó các đầu vào của mỗi lớp tạo thành một nhóm riêng, $$p(x)$$ là tổng của các nhóm này, và hình dạng của nó có thể cho thấy các lớp nằm ở đâu.
- Đầu vào sinh ra nhãn: thời tiết tuần qua quyết định một thửa ruộng có khô hay không. Kiểu thời tiết nào hay gặp, tức $$p(x)$$, không nói gì về việc thời tiết làm khô ruộng ra sao, tức $$p(y \mid x)$$. Khi đó dữ liệu không nhãn không giúp được bao nhiêu.

**Cũng điều đó, viết thành phép tính.** Phần này dùng [[Bayes' Theorem]]. Giả sử bộ phân loại $$p(y \mid x, \theta)$$ có tham số $$\theta$$, còn mật độ của các đầu vào, $$p(x \mid \mu)$$, có tham số riêng $$\mu$$. Cũng giả sử rằng trước khi thấy dữ liệu, hai nhóm này độc lập, tức biết nhóm này không cho biết gì về nhóm kia: $$p(\theta, \mu) = p(\theta)\, p(\mu)$$. Định lý Bayes nhân niềm tin ban đầu này với xác suất của dữ liệu: một thừa số cho mỗi nhãn và mỗi đầu vào trong $$D_l$$, và một thừa số cho mỗi đầu vào trong $$D_u$$. ($$\propto$$ nghĩa là "bằng nhau sai khác một hằng số nhân", còn $$\prod$$ là tích.) Sau đó ta gom các thừa số theo từng tham số:

$$
p(\theta, \mu \mid D_l, D_u) \propto p(\theta)\, p(\mu) \prod_{i=1}^{n_l} p(y_i \mid x_i, \theta)\, p(x_i \mid \mu) \prod_{j=1}^{n_u} p(u_j \mid \mu)
$$

$$
= \Big[ p(\theta) \prod_{i} p(y_i \mid x_i, \theta) \Big] \cdot \Big[ p(\mu) \prod_{i} p(x_i \mid \mu) \prod_{j} p(u_j \mid \mu) \Big] .
$$

Ngoặc thứ nhất chứa mọi điều ta học được về $$\theta$$, và nó chỉ gồm dữ liệu có nhãn. Tập không nhãn $$D_u$$ chỉ xuất hiện trong ngoặc thứ hai, vốn nói về $$\mu$$. Không có mối liên hệ giữa $$\theta$$ và $$\mu$$, dữ liệu không nhãn chẳng thay đổi gì ở bộ phân loại.

## Cực tiểu hóa entropy {#entropy-minimization}
Giả định cụm nói rằng biên nên tránh các vùng đông điểm. Gần biên, bộ phân loại không chắc chắn: một điểm nằm ngay trên biên nhận các xác suất (0.5, 0.5). Vậy nếu bộ phân loại **tự tin** trên mọi điểm không nhãn thì không điểm nào nằm gần biên. Grandvalet và Bengio (2004) biến ý này thành một hàm mất mát, gọi là cực tiểu hóa entropy (entropy minimization). Họ đo độ không chắc chắn bằng [[Entropy]] $$H$$ của các xác suất dự đoán. Với hai lớp, nó là $$\log 2 \approx 0.69$$ cho (0.5, 0.5), 0.33 cho (0.9, 0.1) và 0.06 cho (0.99, 0.01).

Viết $$p_\theta(\cdot \mid u)$$ cho dãy xác suất mà mô hình với trọng số $$\theta$$ dành cho $$C$$ lớp khi đầu vào là $$u$$, và $$\ell_{\text{CE}}$$ cho loss cross-entropy thông thường. Loss tổng là cross-entropy trên dữ liệu có nhãn cộng với $$\lambda$$ lần entropy trung bình trên dữ liệu không nhãn:

$$
\mathcal{L} = \frac{1}{n_l} \sum_{i=1}^{n_l} \ell_{\text{CE}}\big(y_i, p_\theta(\cdot \mid x_i)\big) + \lambda\, \frac{1}{n_u} \sum_{j=1}^{n_u} H\big(p_\theta(\cdot \mid u_j)\big), \qquad H(p) = -\sum_{c=1}^{C} p_c \log p_c .
$$

Entropy bằng 0 khi một lớp nhận xác suất 1, và bằng $$\log C$$ khi mọi lớp nhận cùng xác suất. Làm cho nó nhỏ sẽ dời biên ra xa các điểm không nhãn, tới nơi có ít điểm. Transductive SVM (SVM truyền dẫn) dùng cùng ý tưởng: chúng tìm biên có lề rộng nhất tới cả các điểm không nhãn lẫn các điểm có nhãn ([[Support Vector Machines]]).

Có một rủi ro. Một dự đoán sai nhưng tự tin hoàn toàn cũng có entropy bằng 0. Một mạng lớn có thể trở nên tự tin về mọi ví dụ không nhãn ngay từ đầu quá trình huấn luyện, khi nhiều phỏng đoán của nó còn sai, và sau đó không có lý do gì để sửa chúng. Vì vậy ngày nay cực tiểu hóa entropy hiếm khi được dùng riêng. Nhưng nó là một phần của pseudo-labelling và của MixMatch, cả hai đều được mô tả bên dưới.

## Pseudo-labelling và self-training {#pseudo-labelling-and-self-training}
**Self-training** (tự huấn luyện) là một trong những phương pháp lâu đời và đơn giản nhất. Huấn luyện một mô hình trên dữ liệu có nhãn. Cho nó dự đoán dữ liệu không nhãn. Coi những dự đoán tự tin của nó như thể là nhãn, huấn luyện lại, rồi lặp lại.

Với mạng nơ-ron, việc này thường được làm ngay trong lúc huấn luyện, theo từng batch, và gọi là **pseudo-labelling** (gán nhãn giả, Lee 2013). Với mỗi ví dụ không nhãn $$u_j$$, lấy lớp mà mô hình hiện tại cho là có khả năng cao nhất, $$\hat y_j = \arg\max_c p_\theta(c \mid u_j)$$. Đó là nhãn giả (pseudo-label). Dùng nó làm nhãn đích nếu xác suất của nó ít nhất bằng một ngưỡng $$\tau$$, chẳng hạn 0.95. Ký hiệu $$\mathbb{1}[\dots]$$ bằng 1 khi điều kiện trong ngoặc đúng và bằng 0 khi sai, nên các ví dụ còn lại không đóng góp gì:

$$
\mathcal{L}_u = \frac{1}{n_u} \sum_{j=1}^{n_u} \mathbb{1}\big[\max_c p_\theta(c \mid u_j) \ge \tau\big]\; \ell_{\text{CE}}\big(\hat y_j, p_\theta(\cdot \mid u_j)\big) .
$$

Bản gốc của Lee không có ngưỡng: nó dùng mọi ví dụ không nhãn và tăng chậm trọng số của $$\mathcal{L}_u$$ từ 0 lên. Ngưỡng tự tin được thêm vào ở các nghiên cứu sau và nay đã thành chuẩn. Pseudo-labelling có quan hệ gần với cực tiểu hóa entropy. Nếu mô hình dự đoán (0.96, 0.04) và được huấn luyện để tiến về (1, 0), dự đoán của nó chuyển thành khoảng (0.97, 0.03), có entropy thấp hơn. Khi có ngưỡng, điều này chỉ xảy ra ở những điểm mà mô hình đã tự tin. Hình 2 so sánh hai loss này.

<figure class="nb-fig">
<img src="/assets/img/notebook/semi-supervised-learning-unlabelled-losses.png" alt="Ba đường cong hình chuông biểu diễn loss trên một ví dụ không nhãn, từ 0 đến 0.7, theo logit của một bộ phân loại nhị phân từ -8 đến 8. Cả ba đạt đỉnh 0.69 tại logit 0. Cực tiểu hóa entropy (xanh dương) rộng nhất và tròn ở đỉnh; self-training (đỏ) có một mũi nhọn tại 0 và giảm nhanh nhất; nhãn đích làm sắc với T = 1/2 (xanh lá) nằm giữa hai đường kia, tròn ở đỉnh." width="480" loading="lazy">
<figcaption>Hình 2. Loss mà ba phương pháp đặt lên một ví dụ không nhãn của bộ phân loại nhị phân, theo logit của nó, tức điểm số trước khi qua sigmoid (0 là biên quyết định, nơi cả hai lớp có xác suất 0.5). Cả ba đều lớn nhất, log 2 ≈ 0.69, ngay trên biên và tiến về 0 khi dự đoán trở nên tự tin theo hướng nào cũng vậy, nên mỗi phương pháp đều đẩy các điểm không nhãn ra xa biên. Đường cực tiểu hóa entropy (xanh dương) còn lớn hơn 0 ở xa biên nhất. Self-training với lớp mà chính mô hình dự đoán, ở đây không có ngưỡng (đỏ), có đỉnh nhọn tại 0 và giảm nhanh nhất. MixMatch (xanh lá), được giải thích bên dưới, nằm ở giữa.
<span class="nb-credit">Nguồn: Kevin P. Murphy (2022), <a href="https://probml.github.io/pml-book/book1.html">Probabilistic Machine Learning: An Introduction</a>, Fig. 19.9. File hình theo giấy phép MIT (probml/pml-book).</span></figcaption>
</figure>

Kiểu thất bại chính là **thiên kiến xác nhận (confirmation bias)**. Giả sử mô hình gọi ảnh một con cáo là "chó" với xác suất 0.96. Nó được huấn luyện với nhãn "chó", trở nên tự tin hơn, và lại cho cùng nhãn sai đó ở vòng sau. Những ảnh cáo tương tự cũng bị kéo theo. Mọi cách phòng vệ đều nhằm hạn chế việc mô hình học từ chính lỗi của mình:

- một **ngưỡng tự tin** $$\tau$$ cao, để chỉ dùng những dự đoán nhiều khả năng đúng (cái giá là bỏ qua các ví dụ khó);
- **chọn cân bằng theo lớp**: lấy những ví dụ tự tin nhất trong từng lớp, chứ không phải những ví dụ tự tin nhất nói chung, để các lớp dễ nhận ra không cung cấp gần hết số nhãn giả;
- lấy nhãn giả từ một **mô hình riêng**, gọi là teacher, chứ không từ mô hình đang được huấn luyện, gọi là student. Teacher có thể là một mô hình trước đó hoặc trung bình của các phiên bản trước của student;
- **thêm nhiễu và augmentation** (thay đổi ngẫu nhiên trên ảnh) vào đầu vào của student, để nó phải làm nhiều hơn là lặp lại câu trả lời của teacher. Đây là phần cốt lõi của FixMatch và Noisy Student ở phần sau.

Ngưỡng chỉ có ích nếu các xác suất đáng tin. Nhiều mạng vẫn cho 0.95 trở lên dù chúng sai nhiều hơn hẳn 5% số lần. Việc kiểm tra và sửa điều này gọi là [[Calibration and Uncertainty|calibration]].

## Consistency regularization {#consistency-regularization}
Đây là một cách khác để dùng dữ liệu không nhãn, gọi là consistency regularization (chính quy hóa nhất quán). Một bức ảnh bị dịch đi vài pixel vẫn cho thấy cùng một vật thể, nên dự đoán cũng không nên thay đổi. Lấy một ví dụ không nhãn, thay đổi nó ngẫu nhiên theo hai cách khác nhau, và yêu cầu cả hai lần cho cùng một dự đoán. Việc này không cần ai biết nhãn đúng. Những thay đổi thường dùng là thêm nhiễu, augmentation, và **dropout**, tức tắt ngẫu nhiên một số đơn vị bên trong mạng ([[Regularization]]). Đây chính là giả định trơn được đem ra áp dụng: những đầu vào chỉ khác nhau theo các cách như vậy thì nhận cùng nhãn.

### Π-model {#the-π-model}
Π-model (Laine và Aila 2017; Sajjadi et al. 2016 đề xuất cùng ý tưởng) làm đúng như vậy. Mỗi ví dụ không nhãn $$u_j$$ đi qua mạng hai lần với augmentation và dropout ngẫu nhiên khác nhau. Gọi hai phiên bản là $$\tilde u_j$$ và $$\tilde u'_j$$. Loss là bình phương khoảng cách giữa hai dãy xác suất dự đoán:

$$
\mathcal{L}_u = \frac{1}{n_u} \sum_{j} \big\lVert p_\theta(\cdot \mid \tilde u_j) - p_\theta(\cdot \mid \tilde u'_j) \big\rVert^2 .
$$

Số hạng này được cộng vào loss trên dữ liệu có nhãn. Trọng số của nó bắt đầu từ 0 và tăng dần trong giai đoạn đầu huấn luyện, vì những dự đoán ban đầu gần như ngẫu nhiên và ép chúng khớp nhau chẳng để làm gì. Vẫn còn một điểm yếu: mạng làm nhãn đích cho chính nó. Nó thay đổi ở mỗi bước, nên nhãn đích cũng nhảy theo.

### Mean Teacher {#mean-teacher}
Mean Teacher (Tarvainen và Valpola 2017) làm nhãn đích ổn định hơn bằng cách tính nó bằng một mạng thứ hai, gọi là **teacher**. Sau mỗi bước huấn luyện $$t$$, mỗi trọng số $$\theta'$$ của teacher dịch một phần nhỏ quãng đường về phía trọng số hiện tại $$\theta$$ của student (**trung bình trượt lũy thừa**, exponential moving average, EMA). Sau đó student được huấn luyện để khớp với teacher:

$$
\theta'_t = \alpha\, \theta'_{t-1} + (1 - \alpha)\, \theta_t ,
$$

$$
\mathcal{L}_u = \frac{1}{n_u} \sum_{j} \big\lVert p_\theta(\cdot \mid \tilde u_j) - p_{\theta'}(\cdot \mid \tilde u'_j) \big\rVert^2 ,
$$

với $$\alpha$$ từ 0.99 đến 0.999. Như vậy teacher là trung bình có trọng số của các student trong quá khứ, nhìn lại khoảng $$1/(1-\alpha)$$ bước: 100 bước với $$\alpha = 0.99$$ và 1,000 bước với $$\alpha = 0.999$$. Bài [[Self-Supervised Learning]] chứng minh điều này cho BYOL và DINO, vốn dùng cùng phép cập nhật. Trung bình như vậy thường dự đoán chính xác hơn trọng số mới nhất, và nó thay đổi chậm. Vì vậy student nhận được nhãn đích vừa tốt hơn vừa ổn định hơn.

Virtual adversarial training (VAT, huấn luyện đối kháng ảo) dùng cùng ý tưởng về sự khớp nhau. Thay đổi của nó trên đầu vào không phải ngẫu nhiên: trong mọi thay đổi có cùng một độ lớn nhỏ cho trước, nó chọn gần đúng thay đổi làm dự đoán lệch đi nhiều nhất.

<figure class="nb-fig">
<img src="/assets/img/notebook/semi-supervised-learning-mean-teacher.png" alt="Sơ đồ. Một ảnh đầu vào có nhãn là số nhà 3 đi vào hai mạng được vẽ như chồng các lớp: một mô hình student màu cam với tham số theta và nhiễu eta, và một mô hình teacher màu xanh dương với tham số theta phẩy và nhiễu eta phẩy. Một mũi tên ghi trung bình trượt lũy thừa đi từ theta sang theta phẩy. Mỗi mạng cho ra một biểu đồ cột xác suất các lớp, cả hai đều cao nhất ở số 3. Một chi phí phân loại nối đầu ra của student với nhãn one-hot 3 ở bên trái; một chi phí nhất quán nối đầu ra của student và của teacher." width="640" loading="lazy">
<figcaption>Hình 3. Mean Teacher trên một ví dụ có nhãn. Cùng một đầu vào đi qua student (cam) và teacher (xanh dương), mỗi mạng có nhiễu riêng η, η′. Student được huấn luyện với hai chi phí: chi phí phân loại so với nhãn, chỉ dùng cho dữ liệu có nhãn, và chi phí nhất quán với dự đoán của teacher, dùng cho mọi ví dụ. Teacher không bao giờ được huấn luyện bằng gradient: trọng số θ′ của nó là trung bình trượt của trọng số θ của student.
<span class="nb-credit">Nguồn: Tarvainen &amp; Valpola (2017), <a href="https://arxiv.org/abs/1703.01780">Mean teachers are better role models: Weight-averaged consistency targets improve semi-supervised deep learning results</a>, Fig. 2.</span></figcaption>
</figure>

## FixMatch {#fixmatch}
FixMatch (Sohn et al. 2020) kết hợp nhãn giả với tính nhất quán. Khi được công bố, nó có kết quả tốt nhất trên phần lớn các phép thử tiêu chuẩn. Với mỗi ảnh không nhãn $$u$$, nó tạo ra hai phiên bản đã thay đổi (**view**):

- một augmentation **yếu** $$\alpha(u)$$: ảnh được lật trái phải trong một nửa số lần và dịch đi vài pixel. Nó trông gần như ảnh gốc, nên dự đoán trên nó đáng tin hơn. (Ở đây $$\alpha$$ là tên của augmentation, không phải hệ số lấy trung bình của Mean Teacher.)
- một augmentation **mạnh** $$\mathcal{A}(u)$$: màu sắc, độ tương phản và hình dạng bị biến dạng mạnh, bằng những thay đổi mà phương pháp RandAugment hoặc CTAugment chọn ngẫu nhiên. Sau đó Cutout che kín một vùng hình vuông.

Mô hình dự đoán trên view yếu. Nếu nó tự tin, lớp được dự đoán trở thành nhãn giả, và mô hình được huấn luyện để cho view mạnh nhãn này.

Viết thành công thức, mỗi bước huấn luyện dùng $$B$$ ảnh có nhãn $$x_b$$ với nhãn $$y_b$$, và số ảnh không nhãn $$u_b$$ gấp $$\mu$$ lần. Dòng thứ nhất là loss thông thường trên các ảnh có nhãn. Dòng thứ hai tính các xác suất $$q_b$$ trên view yếu và nhãn giả $$\hat q_b$$. Dòng thứ ba là loss trên các view mạnh, trong đó ngoặc $$\mathbb{1}[\dots]$$ chỉ giữ lại những ảnh có dự đoán tự tin. Dòng cuối cộng hai loss lại, với một trọng số $$\lambda_u$$:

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

Bài báo dùng ngưỡng $$\tau = 0.95$$, $$\mu = 7$$ (bảy ảnh không nhãn cho mỗi ảnh có nhãn) và $$\lambda_u = 1$$. Nhãn giả được coi là một nhãn đích cố định: không tính gradient qua dự đoán trên view yếu. Ngoài ra, $$\ell_u$$ được chia cho số lượng mọi ảnh không nhãn trong batch, chứ không chia cho số ảnh vượt ngưỡng. Ở đầu quá trình huấn luyện có ít ảnh vượt ngưỡng, nên $$\ell_u$$ tự nó đã nhỏ, và không cần tăng dần trọng số của nó như trong Π-model.

**Vì sao dùng hai view khác nhau?** View yếu gần như là một bức ảnh bình thường, nên mô hình thường đúng nhất trên nó. View mạnh thì khó. Để cho nó cùng nhãn, mô hình phải học cách nhận ra vật thể bất chấp những biến dạng lớn, và đó là điều mới để học. Nếu cả hai view là cùng một ảnh dễ, mô hình chỉ được yêu cầu lặp lại câu trả lời mà nó đã đưa ra với độ tự tin 95%, và hầu như không học được gì.

Hình 4 cho thấy toàn bộ phương pháp trên một ảnh không nhãn.

<figure class="nb-fig">
<img src="/assets/img/notebook/semi-supervised-learning-fixmatch.png" alt="Sơ đồ: một ảnh con ngựa không nhãn tách thành một bản augmentation yếu (gần như không đổi) và một bản augmentation mạnh (màu sắc bị biến dạng nặng và một vùng bị xóa trắng). Bản yếu đi qua mô hình, cho ra một biểu đồ cột dự đoán có đường ngưỡng nét đứt, và một cột vượt qua ngưỡng; nó trở thành nhãn giả one-hot. Bản mạnh đi qua cùng mô hình, cho ra một dự đoán phẳng hơn, và cross-entropy H(p, q) giữa nhãn giả và dự đoán đó chính là loss." width="600" loading="lazy">
<figcaption>Hình 4. FixMatch trên một ảnh không nhãn. Dự đoán trên view augmentation yếu (phía trên) vượt ngưỡng tự tin (đường nét đứt), nên lớp có khả năng cao nhất trở thành nhãn giả (xác suất 1 cho lớp đó, 0 cho các lớp còn lại). Dự đoán của cùng mô hình trên view augmentation mạnh (phía dưới) được huấn luyện để tiến về nhãn đó bằng cross-entropy. Nếu không lớp nào vượt ngưỡng, ảnh này sẽ không đóng góp gì vào loss.
<span class="nb-credit">Nguồn: Sohn et al. (2020), <a href="https://arxiv.org/abs/2001.07685">FixMatch: Simplifying Semi-Supervised Learning with Consistency and Confidence</a>, Fig. 1.</span></figcaption>
</figure>

### Ảnh không nhãn nào vượt ngưỡng {#which-unlabelled-images-pass-the-threshold}
Lấy một batch gồm sáu ảnh không nhãn, u1 đến u6, ba lớp (mèo, chó, ô tô) và ngưỡng $$\tau = 0.95$$. Giả sử mô hình dự đoán các xác suất sau trên các view yếu:

| ảnh | p(mèo) | p(chó) | p(ô tô) | max | vượt ngưỡng? | nhãn giả |
|---|---|---|---|---|---|---|
| u1 | 0.97 | 0.02 | 0.01 | 0.97 | có | mèo |
| u2 | 0.90 | 0.08 | 0.02 | 0.90 | không | không có |
| u3 | 0.01 | 0.98 | 0.01 | 0.98 | có | chó |
| u4 | 0.50 | 0.45 | 0.05 | 0.50 | không | không có |
| u5 | 0.02 | 0.02 | 0.96 | 0.96 | có | ô tô |
| u6 | 0.40 | 0.30 | 0.30 | 0.40 | không | không có |

Có ba ảnh vượt ngưỡng. Giờ mô hình dự đoán trên view mạnh của ba ảnh này. Giả sử nó cho các xác suất (mèo, chó, ô tô) là u1: (0.70, 0.25, 0.05), u3: (0.20, 0.75, 0.05), u5: (0.10, 0.05, 0.85). Cross-entropy bằng trừ log của xác suất ở nhãn giả, tức mèo với u1 (0.70), chó với u3 (0.75) và ô tô với u5 (0.85):

$$
-\log 0.70 = 0.357, \qquad -\log 0.75 = 0.288, \qquad -\log 0.85 = 0.163 .
$$

Ba ảnh không vượt ngưỡng đóng góp 0, và tổng được chia cho cả sáu:

$$
\ell_u = \frac{0.357 + 0.288 + 0.163 + 0 + 0 + 0}{6} = 0.134 .
$$

Hãy nhìn u2. Mô hình cho "mèo" xác suất 0.90, nhiều khả năng là đúng, nhưng ảnh này không được dùng. Ngưỡng cao để lọt ít nhãn giả sai hơn, nhưng cũng bỏ qua những ảnh kém chắc chắn hơn, tức những ảnh mà mô hình có thể học được nhiều nhất. Khi mô hình tốt dần lên, sẽ có nhiều ảnh vượt ngưỡng hơn. Các phương pháp sau này thay đổi ngưỡng trong lúc huấn luyện. FlexMatch (Zhang et al. 2021) dùng ngưỡng thấp hơn cho những lớp mà mô hình học chưa tốt bằng. FreeMatch (Wang et al. 2023) bắt đầu với ngưỡng thấp rồi nâng dần khi mô hình tự tin hơn.

### MixMatch {#mixmatch}
MixMatch (Berthelot et al. 2019) ra đời trước FixMatch. Nhãn giả của nó không phải là một lớp mà là một dãy xác suất (nhãn **mềm**). Nó dự đoán trên $$K$$ augmentation khác nhau của mỗi ảnh không nhãn, lấy trung bình các dự đoán, rồi **làm sắc (sharpen)** trung bình $$p$$ đó: xác suất lớn nhất được làm lớn hơn và các xác suất khác nhỏ đi. Mỗi xác suất $$p_c$$ được nâng lên lũy thừa $$1/T$$, trong đó $$T$$ gọi là nhiệt độ, rồi các kết quả được chia cho tổng của chúng để lại có tổng bằng 1:

$$
\mathrm{Sharpen}(p, T)_c = \frac{p_c^{1/T}}{\sum_{c'} p_{c'}^{1/T}} .
$$

Lấy $$T = 0.5$$, khi đó $$1/T = 2$$ và mọi xác suất được bình phương. Trung bình $$(0.6, 0.3, 0.1)$$ trở thành $$(0.36, 0.09, 0.01)$$, có tổng 0.46, và sau khi chia thì được $$(0.783, 0.196, 0.022)$$. Entropy thấp hơn, như trong cực tiểu hóa entropy, nhưng các lớp khác vẫn giữ lại một ít xác suất.

Sau đó các ví dụ có nhãn và không nhãn, cùng với nhãn và nhãn giả của chúng, được kết hợp bằng **MixUp**. Nó lấy hai ví dụ và huấn luyện trên trung bình có trọng số của cả hai, chẳng hạn 0.8 lần một ảnh mèo cộng 0.2 lần một ảnh chó, với nhãn đích là 0.8 mèo và 0.2 chó. Về sau FixMatch đạt accuracy cao hơn mà không cần làm sắc hay MixUp, chỉ với ngưỡng và augmentation mạnh.

## Label propagation trên đồ thị {#label-propagation-on-a-graph}
Label propagation (lan truyền nhãn) chuyển nhãn từ mỗi điểm sang các láng giềng của nó. Lấy bốn điểm xếp thành hàng, $$1 - 2 - 3 - 4$$, trong đó dấu gạch nghĩa là "kề nhau". Cho mỗi điểm $$i$$ một điểm số $$f_i$$ từ 0 đến 1, cho biết nó giống lớp 1 đến đâu. Điểm 1 có nhãn lớp 1, nên điểm số của nó là $$f_1 = 1$$. Điểm 4 có nhãn lớp 0, nên $$f_4 = 0$$. Hai điểm số này không bao giờ thay đổi. Điểm 2 và 3 không có nhãn và bắt đầu ở 0. Ở mỗi vòng, mỗi điểm không nhãn nhận trung bình điểm số của hai láng giềng ở vòng trước:

| vòng | $$f_1$$ | $$f_2$$ | $$f_3$$ | $$f_4$$ |
|---|---|---|---|---|
| bắt đầu | 1 | 0 | 0 | 0 |
| 1 | 1 | 0.5 | 0 | 0 |
| 2 | 1 | 0.5 | 0.25 | 0 |
| 3 | 1 | 0.625 | 0.25 | 0 |
| 4 | 1 | 0.625 | 0.3125 | 0 |
| sau nhiều vòng | 1 | 0.667 | 0.333 | 0 |

Chẳng hạn, ở vòng 3, điểm 2 nhận $$(f_1 + f_3)/2 = (1 + 0.25)/2 = 0.625$$, với giá trị 0.25 lấy từ vòng 2. Điểm 2, nằm cạnh nhãn lớp 1, kết thúc ở trên 0.5 và được dự đoán là lớp 1. Điểm 3 kết thúc ở dưới 0.5 và được dự đoán là lớp 0.

**Với dữ liệu thật**, các điểm tạo thành một **đồ thị**: mỗi ví dụ trong $$n = n_l + n_u$$ ví dụ, có nhãn hay không, là một đỉnh, và các ví dụ gần nhau được nối bằng một cạnh. Trong thực tế, "gần" được đo giữa các embedding từ một encoder đã pretrain, chứ không phải giữa các pixel thô. Mỗi cạnh giữa $$i$$ và $$j$$ có một trọng số $$W_{ij}$$, hai điểm càng gần thì trọng số càng lớn. Một lựa chọn phổ biến là $$W_{ij} = \exp(-\lVert x_i - x_j \rVert^2 / 2\sigma^2)$$. Nó bằng 1 khi khoảng cách là 0 và khoảng 0.61 khi khoảng cách là $$\sigma$$, nên con số $$\sigma$$ quy định thế nào là gần. Chỉ $$k$$ láng giềng gần nhất của mỗi điểm được nối cạnh; mọi trọng số khác bằng 0.

**Phép lấy trung bình đạt được điều gì.** Như trước, $$f_i$$ là điểm số của đỉnh $$i$$ cho lớp 1, và trên các đỉnh có nhãn, nó được cố định bằng nhãn $$y_i$$, tức 0 hoặc 1. Giả định trơn nói rằng các đỉnh nối với nhau nên có điểm số gần nhau. Để đo xem một bộ điểm số đạt được điều này đến đâu, lấy bình phương độ chênh của mỗi cặp đỉnh, nhân với trọng số của cạnh giữa chúng, rồi cộng lại (tổng này đếm mỗi cặp hai lần, nên có hệ số ½):

$$
E(f) = \frac{1}{2} \sum_{i, j} W_{ij} (f_i - f_j)^2 .
$$

Trong hàng bốn điểm, với mọi trọng số cạnh bằng 1, lúc bắt đầu $$(1, 0, 0, 0)$$ có $$E = 1^2 + 0 + 0 = 1$$, còn các điểm số cuối cùng $$(1, 0.667, 0.333, 0)$$ có $$E = 3 \cdot 0.333^2 \approx 0.33$$. Vậy phép lấy trung bình đã làm $$E$$ nhỏ đi.

### Phép cập nhật lặp {#the-iterative-update}
Các điểm số làm $$E$$ nhỏ nhất chính là các điểm số mà mỗi đỉnh không nhãn bằng trung bình của các láng giềng. Để thấy điều này, cho đạo hàm theo một $$f_i$$ không nhãn bằng 0. Số hạng $$(f_i - f_j)^2$$ xuất hiện hai lần trong tổng kép, một lần dưới dạng $$(i, j)$$ và một lần dưới dạng $$(j, i)$$, và $$W_{ij} = W_{ji}$$, nên hai lần đó khử hệ số ½. Ở dòng thứ hai, $$d_i$$ là tổng trọng số của mọi cạnh tại đỉnh $$i$$. Dòng thứ ba giải ra $$f_i$$:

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

Để cập nhật mọi đỉnh cùng lúc, chia mỗi hàng của $$W$$ cho tổng của hàng đó: $$P = D^{-1} W$$, với $$D$$ là ma trận đường chéo chứa các tổng $$d_i$$. Khi đó mỗi hàng của $$P$$ có tổng bằng 1, và $$Pf$$ cho mỗi đỉnh trung bình có trọng số của các láng giềng. Lặp lại điều ta vừa làm bằng tay (công thức nói: nhân với ma trận trung bình, rồi đặt các đỉnh có nhãn trở lại đúng nhãn của chúng):

$$
f \leftarrow P f, \quad \text{then reset } f_i = y_i \text{ on the labelled nodes} .
$$

Nhãn chảy dần ra ngoài dọc theo các cạnh, mỗi lần một bước, và đó là nguồn gốc của cái tên.

Với $$C$$ lớp, cho mỗi đỉnh một điểm số cho mỗi lớp. Các điểm số tạo thành một ma trận $$F$$ có $$n$$ hàng và $$C$$ cột. Chạy cùng phép cập nhật trên nó, rồi dự đoán cho đỉnh $$i$$ lớp có điểm số $$F_{ic}$$ lớn nhất. Hình 1 được tính theo cách này.

Cũng có thể đọc các điểm số như xác suất. Hãy tưởng tượng một người đi từ đỉnh này sang đỉnh khác, và ở đỉnh $$i$$ thì bước sang đỉnh $$j$$ với xác suất $$P_{ij}$$, nên các láng giềng gần có khả năng được chọn cao hơn. Khi đó $$f_i$$ là xác suất để một đường đi ngẫu nhiên xuất phát từ $$i$$ chạm tới một đỉnh có nhãn lớp 1 trước khi chạm tới một đỉnh lớp 0.

### Nghiệm dạng đóng {#the-closed-form}
Ta cũng có thể tính trực tiếp các điểm số cuối cùng mà không cần các vòng lặp. Đánh số các đỉnh sao cho các đỉnh có nhãn đứng trước, rồi chia $$P$$ và $$f$$ theo đó. Chỉ số $$l$$ là có nhãn (labelled) và $$u$$ là không nhãn (unlabelled), nên $$P_{ul}$$ chứa các bước đi từ đỉnh không nhãn sang đỉnh có nhãn:

$$
P = \begin{pmatrix} P_{ll} & P_{lu} \\ P_{ul} & P_{uu} \end{pmatrix}, \qquad f = \begin{pmatrix} f_l \\ f_u \end{pmatrix} .
$$

Khi kết thúc, thêm một vòng nữa cũng không thay đổi gì. Vậy các điểm số không nhãn đã bằng trung bình của các láng giềng, một số có nhãn và một số không: $$f_u = P_{ul} f_l + P_{uu} f_u$$. Chuyển các số hạng chứa $$f_u$$ về một vế ($$I$$ là ma trận đơn vị) rồi giải:

$$
(I - P_{uu})\, f_u = P_{ul}\, f_l
$$

$$
f_u = (I - P_{uu})^{-1} P_{ul}\, f_l .
$$

Với bốn điểm ở trên, hai điều kiện là $$f_2 = (1 + f_3)/2$$ và $$f_3 = (f_2 + 0)/2$$. Giải ra ta được $$f_2 = 2/3$$ và $$f_3 = 1/3$$, đúng các giá trị mà các vòng lặp đang tiến tới. Dọc theo hàng, điểm số giảm từng bước đều 1/3 từ 1 xuống 0.

**Khi nào dùng được.** Ma trận $$I - P_{uu}$$ khả nghịch khi mọi đỉnh không nhãn đều nối được tới một đỉnh có nhãn nào đó, trực tiếp hoặc qua các đỉnh khác. Khi đó người đi cuối cùng luôn tới được một nhãn. Vì vậy xác suất $$P_{uu}^t$$ để vẫn còn ở giữa các đỉnh không nhãn sau $$t$$ bước tiến về 0. Đó cũng là lý do các vòng lặp hội tụ về cùng nghiệm này. Một nhóm điểm không nối tới nhãn nào thì không thể nhận được điểm số.

**Chi phí.** Cách giải trực tiếp phải giải một hệ $$n_u$$ phương trình, rất chậm với một triệu điểm. Khi đó các vòng lặp rẻ hơn nhiều, vì mỗi điểm chỉ có vài láng giềng. Vì vậy với đồ thị lớn, người ta dùng các vòng lặp.

**Label spreading** (Zhou et al. 2004) là một biến thể phổ biến cho phép cả các đỉnh có nhãn thay đổi, nhờ đó chịu được một vài nhãn sai. Nó lặp lại $$F \leftarrow \alpha S F + (1 - \alpha) Y$$. Ma trận $$Y$$ chứa các nhãn đã cho: 1 ở lớp của một đỉnh có nhãn và 0 ở mọi chỗ khác. Vậy mỗi đỉnh lấy một phần $$\alpha$$ (giữa 0 và 1) từ các láng giềng và một phần $$1 - \alpha$$ từ nhãn đã cho của chính nó. Ở đây $$S = D^{-1/2} W D^{-1/2}$$ chia mỗi trọng số $$W_{ij}$$ cho $$\sqrt{d_i d_j}$$, để các đỉnh có nhiều cạnh không lấn át. Các điểm số hội tụ về $$F^* = (1 - \alpha)(I - \alpha S)^{-1} Y$$.

Mọi thứ ở đây phụ thuộc vào việc các láng giềng có thật sự cùng lớp hay không. Hai bức ảnh có pixel thô giống nhau thường chỉ giống về màu sắc và nền ảnh. Với đặc trưng từ một encoder đã pretrain tốt, các láng giềng thường cho thấy cùng một loại vật thể. Label propagation trên những đặc trưng như vậy không phải huấn luyện mạng nào, nên nó là một cách rẻ để thử trước tiên và để so sánh với các cách khác.

## Pretrain trước {#pretraining-first}
Các phương pháp ở trên huấn luyện cùng lúc trên dữ liệu có nhãn và không nhãn, thường là từ trọng số ngẫu nhiên. Từ khoảng năm 2020, một cách khác thường chính xác hơn: **trước hết pretrain** trên dữ liệu không nhãn mà không cần nhãn nào ([[Self-Supervised Learning]]), rồi fine-tune trên số ít nhãn ([[Transfer Learning]]). Sau khi pretrain, các ví dụ cùng lớp đã nằm gần nhau trong không gian đặc trưng. Vì vậy chỉ cần một ít nhãn là đủ để đặt biên, như trong giả định cụm.

**Với ảnh.** SimCLRv2 (Chen et al. 2020) làm theo ba bước:

1. Pretrain một mạng lớn trên mọi ảnh của ImageNet mà không dùng nhãn.
2. Fine-tune nó trên 1% hoặc 10% số nhãn.
3. Cho nó dự đoán xác suất cho các ảnh không nhãn, rồi huấn luyện một mạng thứ hai, gọi là student, để cho ra lại các xác suất đó ([[Knowledge Distillation]]). Đây là một dạng self-training.

Các tác giả thấy rằng càng có ít nhãn thì mạng pretrain lớn hơn càng giúp được nhiều.

**Với văn bản.** Cũng như vậy. Một mô hình ngôn ngữ đã pretrain, được fine-tune trên vài trăm ví dụ hoặc chỉ được cho xem vài ví dụ trong đầu vào, thường thắng một phương pháp semi-supervised bắt đầu từ trọng số ngẫu nhiên.

**Kết hợp cả hai.** Cũng có thể bắt đầu từ một backbone đã pretrain rồi thêm FixMatch trên các ví dụ không nhãn của bài toán đích. Nhưng hãy kiểm tra xem việc này có thêm được gì không. Zhang et al. (2025) lấy các mô hình thị giác lớn đã pretrain và fine-tune một phần nhỏ tham số của chúng, chỉ trên các ví dụ có nhãn. Cách này thường đạt được accuracy của các phương pháp semi-supervised.

### Noisy Student {#noisy-student}
Noisy Student (Xie et al. 2020) áp dụng self-training cho một tập ảnh rất lớn:

1. Huấn luyện một teacher trên các ảnh có nhãn của ImageNet.
2. Cho nó gán nhãn giả cho khoảng 300 triệu ảnh không nhãn lấy từ web.
3. Huấn luyện một student, cùng cỡ hoặc lớn hơn, trên cả nhãn thật lẫn nhãn giả. Làm việc học của nó khó hơn bằng nhiễu: biến dạng ảnh mạnh (RandAugment), dropout, và **stochastic depth**, tức bỏ qua ngẫu nhiên một số lớp trong lúc huấn luyện.
4. Lấy student làm teacher mới và quay lại bước 2.

Như trong FixMatch, nhãn đến từ ảnh sạch còn việc học diễn ra trên ảnh bị biến dạng. Mạng cuối cùng chính xác hơn trên ImageNet so với cùng kiến trúc chỉ huấn luyện bằng nhãn. Mức cải thiện còn lớn hơn trên các tập test có ảnh lạ hoặc ảnh bị hỏng, chẳng hạn ảnh mờ. Nhận dạng giọng nói cũng dùng vòng lặp này: một mô hình chép lại lời nói trong các bản ghi âm không nhãn, và mô hình kế tiếp được huấn luyện trên những văn bản đó.

## Đánh giá công bằng các phương pháp semi-supervised {#evaluating-semi-supervised-methods-fairly}
Mức cải thiện trong các bài báo về semi-supervised learning có thể trông lớn hơn thực tế. Mức cải thiện được đo so với một **baseline**, tức cùng mạng đó nhưng chỉ huấn luyện trên các ví dụ có nhãn. Nếu không ai tinh chỉnh baseline cẩn thận, phương pháp sẽ trông tốt hơn khi so sánh.

Oliver et al. (2018), "Realistic Evaluation of Deep Semi-Supervised Learning Algorithms", tinh chỉnh baseline kỹ như các phương pháp. Lấy Π-model trên CIFAR-10 với 4,000 nhãn. Trong bài báo gốc, lỗi giảm từ 34.85% của baseline xuống 12.36%, cải thiện 22.49 điểm. Oliver et al. đo được 20.26% và 16.37%, chỉ cải thiện 3.89 điểm, chủ yếu vì baseline của họ tốt hơn nhiều. Họ cũng thấy rằng ảnh không nhãn thuộc những lớp không có trong tập có nhãn có thể khiến một phương pháp tệ hơn so với chỉ dùng phần có nhãn.

Để kiểm tra một phương pháp một cách công bằng:

- **Giữ mọi thứ khác như nhau.** Mọi phương pháp và baseline phải dùng cùng các ví dụ có nhãn, cùng backbone, và cùng lượng huấn luyện và tinh chỉnh.
- **Một tập validation thực tế.** Nếu chỉ có 250 nhãn, thì không có tập validation có nhãn 5,000 ảnh nào để chỉnh siêu tham số. Một bài báo tinh chỉnh trên tập như vậy thật ra đã dùng 5,250 nhãn, không phải 250. Thay vào đó, hãy tách một phần nhỏ trong 250 nhãn để làm validation, hoặc dùng cross-validation trên chúng ([[Train, Validation and Test Sets]]), và báo cáo cách đã chọn siêu tham số.
- **Nhiều cách chia tập có nhãn.** Khi chỉ có 25 nhãn mỗi lớp, accuracy thay đổi rõ rệt tùy theo 25 ví dụ nào được chọn. Hãy chọn ngẫu nhiên tập có nhãn vài lần, rồi báo cáo trung bình và độ phân tán của các kết quả ([[Experiments and Statistics]]).
- **So sánh với transfer learning.** Hãy fine-tune thêm một mô hình đã pretrain trên cùng các nhãn đó. Trong thực tế, đây là cách thay thế dễ nhất, nên một phương pháp semi-supervised chỉ đáng công nếu nó chính xác hơn.
- **Kiểm tra với dữ liệu không nhãn thực tế.** Tập không nhãn có thêm lớp lạ hoặc có tỉ lệ lớp khác với tập có nhãn là chuyện bình thường ngoài các tập dữ liệu nghiên cứu. Hãy kiểm tra rằng phương pháp không tệ hơn việc bỏ hẳn dữ liệu không nhãn.
- **Báo cáo số lượng nhãn, không chỉ tỉ lệ phần trăm.** 1% của ImageNet vẫn là khoảng 13,000 nhãn. Cũng hãy báo cáo accuracy khi dùng toàn bộ nhãn, để thấy còn có thể cải thiện thêm bao nhiêu.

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

View yếu trông gần như một bức ảnh bình thường, nên mô hình thường đúng nhất trên nó, và nhãn giả đáng tin hơn. Để cho một view bị biến dạng mạnh cùng nhãn đó, mô hình phải học cách bỏ qua sự biến dạng. Nếu làm ngược lại, nhãn giả sẽ đến từ các ảnh khó và sai thường xuyên hơn, còn mô hình lại được huấn luyện trên các ảnh dễ, nơi có ít điều để học hơn (xem [FixMatch](#fixmatch)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">"Thêm dữ liệu không nhãn thì không thể có hại: tệ nhất là mô hình bỏ qua nó." Câu này sai ở đâu?</summary>

Mô hình không bỏ qua nó. Mọi phương pháp đều giả định điều gì đó về mối liên hệ giữa cách các đầu vào phân bố, $$p(x)$$, và nhãn, $$p(y \mid x)$$, chẳng hạn biên tránh các vùng đông điểm, rồi thay đổi biên theo đó. Nếu biên thật đi qua một vùng đông điểm, hoặc tập không nhãn có những lớp không có trong tập có nhãn hay có tỉ lệ lớp khác, thì điều này dời biên đến sai chỗ, và accuracy có thể thấp hơn cả mô hình chỉ huấn luyện trên dữ liệu có nhãn (xem [Khi nào nó không giúp được](#when-it-cannot-help)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trên một đường gồm năm nút $$1 - 2 - 3 - 4 - 5$$ với trọng số cạnh bằng 1, nút 1 có nhãn $$f_1 = 1$$ và nút 5 có nhãn $$f_5 = 0$$. Label propagation cho các nút 2, 3 và 4 điểm bao nhiêu?</summary>

Mỗi điểm số không nhãn bằng trung bình của hai nút kề, nên nó nằm chính giữa chúng. Vì vậy các điểm số đi từ 1 xuống 0 theo bốn bước đều 0.25: $$f_2 = 0.75$$, $$f_3 = 0.5$$, $$f_4 = 0.25$$. Kiểm tra: $$(1 + 0.5)/2 = 0.75$$, $$(0.75 + 0.25)/2 = 0.5$$ và $$(0.5 + 0)/2 = 0.25$$ (xem [Phép cập nhật lặp](#the-iterative-update)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn có 100 ảnh sản phẩm có nhãn, một triệu ảnh không nhãn và một image encoder đã pretrain tốt. Nên thử cách nào trước, và baseline nào mà mọi phương pháp semi-supervised phải vượt qua?</summary>

Hãy bắt đầu từ encoder đã pretrain: linear probe hoặc fine-tune trên 100 nhãn, hoặc label propagation trên đặc trưng của nó. Accuracy của những cách đơn giản này, khi được tinh chỉnh cẩn thận, là baseline mà một phương pháp semi-supervised phải vượt qua. Sau đó hãy thử thêm FixMatch lên trên encoder đã pretrain. Nó có thể tăng thêm accuracy nếu ảnh không nhãn cho thấy cùng những loại sản phẩm như ảnh có nhãn (xem [Pretrain trước](#pretraining-first)).

</details>

## Tìm hiểu thêm {#learn-more}
- [Sohn et al., FixMatch](https://arxiv.org/abs/2001.07685): Hình 1 và Algorithm 1 là toàn bộ phương pháp; các thí nghiệm ablation về ngưỡng và augmentation rất đáng đọc.
- [Berthelot et al., MixMatch](https://arxiv.org/abs/1905.02249) và [Tarvainen and Valpola, Mean Teacher](https://arxiv.org/abs/1703.01780): làm sắc kết hợp MixUp, và teacher EMA.
- [Xie et al., Self-training with Noisy Student](https://arxiv.org/abs/1911.04252): self-training ở quy mô lớn và vì sao student phải được thêm nhiễu.
- Oliver et al., "Realistic Evaluation of Deep Semi-Supervised Learning Algorithms" (NeurIPS 2018): những cạm bẫy khi đánh giá đã nêu ở trên, kèm thí nghiệm.
- [Lilian Weng, Lil'Log](https://lilianweng.github.io/posts/2021-12-05-semi-supervised/): bài "Learning with not Enough Data Part 1: Semi-Supervised Learning" tổng quan các phương pháp consistency, pseudo-labelling và các phương pháp lai.
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): Quyển 1, chương về học với ít ví dụ có nhãn (semi-supervised learning, label propagation).
- Zhu, "Semi-Supervised Learning Literature Survey" (2005) và Chapelle, Schölkopf và Zien (chủ biên), *Semi-Supervised Learning* (2006): các giả định cổ điển, phương pháp đồ thị và transductive SVM.
