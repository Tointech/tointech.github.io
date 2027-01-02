---
title: Calibration and Uncertainty
subtitle: "Hiệu chuẩn và độ bất định"
updated: 2027-01-02
order: 6
tags: [data-reliability, uncertainty]
aliases: [Calibration, Uncertainty Estimation, Temperature Scaling, Conformal Prediction]
---

> **Vì sao quan trọng?** Một bộ phát hiện gian lận nói "92% là gian lận" chỉ có ích nếu, trong tất cả các giao dịch mà nó nói 92%, có khoảng 92% thật sự là gian lận, và nếu nó biết nói "tôi không biết" với những đầu vào khác hẳn mọi thứ nó từng thấy. Tính chất thứ nhất gọi là **hiệu chuẩn** (calibration). Các mạng nơ-ron hiện đại có accuracy cao nhưng thường **quá tự tin**: chúng nói 92% mà đúng ít hơn thế, nhất là trên những đầu vào khác với dữ liệu huấn luyện. Bài này cho thấy cách đo điều đó, cách sửa nó sau khi huấn luyện, cách phân biệt hai lý do khiến mô hình không chắc chắn, cách có được một tập câu trả lời chứa câu đúng với xác suất do bạn chọn, và cách làm tất cả những việc đó với văn bản do mô hình sinh ra.

**Cần biết trước:** [[Evaluation Metrics]] · [[Softmax]] · [[Cross-Entropy and KL Divergence]] · [[Mutual Information]] · [[Data Quality]] · [[Distribution Shift]]<br>**Đọc tiếp:** [[Interpretability]] · [[Active Learning]] · [[Gaussian Processes]]
{: .nb-path}

## Thế nào là được hiệu chuẩn {#what-calibrated-means}

Một bộ phân loại cho mỗi đầu vào $$x$$ một xác suất ứng với từng lớp. Với một bức ảnh và ba lớp mèo, chó, cáo, đó có thể là $$(0.8, 0.15, 0.05)$$. Nó dự đoán lớp có xác suất cao nhất, ở đây là mèo, và xác suất cao nhất này, 0.8, là **độ tự tin (confidence)** của nó. Viết bằng ký hiệu, $$\hat p(x)$$ là danh sách các xác suất, $$\hat p_k(x)$$ là xác suất của lớp $$k$$ trong $$K$$ lớp. Dự đoán là $$\hat y = \arg\max_k \hat p_k(x)$$, tức lớp $$k$$ có xác suất lớn nhất, còn độ tự tin là $$\hat c = \max_k \hat p_k(x)$$. Dấu mũ cho biết giá trị đó do mô hình đưa ra; $$Y$$ là lớp đúng. Mô hình được **hiệu chuẩn (calibrated)** nếu với mọi mức độ tự tin $$c$$,

$$
P\big(Y = \hat y \mid \hat c = c\big) = c .
$$

Nói bằng lời: trong tất cả các trường hợp nó nói 80%, có 80% là đúng. Hiệu chuẩn là chuyện khác với accuracy. Giả sử 90% tổng số email là thư bình thường, và một mô hình nói "bình thường, 90%" với mọi email. Nó được hiệu chuẩn hoàn hảo, vì nó đúng 90% số lần, nhưng nó vô dụng, vì không bao giờ tìm ra thư spam nào. Điều ngược lại cũng có thể xảy ra: một mô hình nói "51% là spam" với mọi thư spam và "51% là bình thường" với mọi thư bình thường thì luôn đúng, nhưng được hiệu chuẩn rất tệ. Bài [[Evaluation Metrics]] đã giới thiệu ngắn gọn biểu đồ độ tin cậy và sai số hiệu chuẩn kỳ vọng; ở đây ta xem kỹ chúng, rồi đến cách sửa hiệu chuẩn và những gì cần làm thêm ngoài hiệu chuẩn.

Định nghĩa trên chỉ xét lớp được dự đoán, nên gọi là hiệu chuẩn **theo nhãn cao nhất (top-label)**. Hiệu chuẩn **theo từng lớp (classwise)** đòi hỏi điều tương tự cho xác suất của mọi lớp: trong tất cả các ảnh được cho "chó, 15%", 15% phải thật sự là ảnh chó. Một mô hình có thể có cái thứ nhất mà không có cái thứ hai. Kull và cộng sự (2019) đưa ra một mạng trên CIFAR-10 mà sau temperature scaling (xem bên dưới) gần như được hiệu chuẩn theo nhãn cao nhất, nhưng xác suất của từng lớp riêng lẻ vẫn thường xuyên quá cao hoặc quá thấp. Hiệu chuẩn theo từng lớp quan trọng khi ta dùng cả vector, chẳng hạn để tính chi phí kỳ vọng của một quyết định hoặc để kết hợp nhiều mô hình.

## Biểu đồ độ tin cậy và ECE {#reliability-diagrams-and-ece}

Một dự đoán chỉ có thể đúng hoặc sai, nên nhìn một trường hợp riêng lẻ thì không biết được "80%" có phải độ tự tin đúng mức hay không. Ta cần nhiều dự đoán có độ tự tin gần như nhau. Vì vậy, xếp $$N$$ dự đoán trên tập test theo độ tự tin vào $$B$$ nhóm, gọi là bin, chẳng hạn từ 0.8 đến 0.9 và từ 0.9 đến 1.0 (thường là 10 hoặc 15 bin có độ rộng bằng nhau). Với bin $$b$$ có $$n_b$$ dự đoán, tính độ tự tin trung bình $$\mathrm{conf}_b$$ và tỉ lệ dự đoán đúng, tức accuracy $$\mathrm{acc}_b$$. **Biểu đồ độ tin cậy (reliability diagram)** vẽ accuracy theo độ tự tin; một mô hình được hiệu chuẩn sẽ nằm trên đường chéo. **Sai số hiệu chuẩn kỳ vọng (expected calibration error, ECE)** là trung bình của các khoảng chênh giữa hai giá trị này, trong đó mỗi bin được tính theo tỉ lệ $$n_b / N$$ số dự đoán của nó:

$$
\mathrm{ECE} = \sum_{b=1}^{B} \frac{n_b}{N}\, \big\lvert \mathrm{acc}_b - \mathrm{conf}_b \big\rvert .
$$

### Tính tay ECE cho một trăm dự đoán {#ece-of-a-hundred-predictions-by-hand}

Giả sử 100 dự đoán trên tập test rơi vào ba bin khác rỗng:

| bin | số lượng | độ tự tin trung bình | accuracy | chênh lệch |
|---|---|---|---|---|
| 0.6–0.7 | 20 | 0.65 | 0.55 | 0.10 |
| 0.8–0.9 | 30 | 0.85 | 0.70 | 0.15 |
| 0.9–1.0 | 50 | 0.97 | 0.88 | 0.09 |

Các bin chứa 20, 30 và 50 trong 100 dự đoán, nên trọng số của chúng là 0.2, 0.3 và 0.5:

$$
\mathrm{ECE} = 0.2 \cdot 0.10 + 0.3 \cdot 0.15 + 0.5 \cdot 0.09 = 0.02 + 0.045 + 0.045 = 0.11 .
$$

Hãy so với kết quả khi gộp mọi dự đoán lại. Độ tự tin trung bình là $$0.2 \cdot 0.65 + 0.3 \cdot 0.85 + 0.5 \cdot 0.97 = 0.87$$ và accuracy là $$0.2 \cdot 0.55 + 0.3 \cdot 0.70 + 0.5 \cdot 0.88 = 0.76$$. Hiệu của chúng cũng là $$0.11$$, vì ở đây độ tự tin quá cao trong mọi bin. Nếu nó quá cao ở vài bin và quá thấp ở các bin khác, các sai lệch sẽ triệt tiêu bớt nhau trong hiệu chung này. Trong ECE thì không, vì ECE lấy giá trị tuyệt đối của từng khoảng chênh.

<figure class="nb-fig">
<svg viewBox="0 0 580 290" width="580" role="img" aria-label="Biểu đồ độ tin cậy của một mô hình quá tự tin có logit lớn gấp đôi mức đúng, trước và sau temperature scaling">
<line class="grid" x1="60" y1="206.0" x2="330" y2="206.0"/>
<line class="grid" x1="60" y1="162.0" x2="330" y2="162.0"/>
<line class="grid" x1="60" y1="118.0" x2="330" y2="118.0"/>
<line class="grid" x1="60" y1="74.0" x2="330" y2="74.0"/>
<line class="grid" x1="60" y1="30.0" x2="330" y2="30.0"/>
<line class="ax" x1="60" y1="250" x2="330" y2="250"/>
<line class="ax" x1="60" y1="250" x2="60" y2="30"/>
<text class="ts tc" x="60.0" y="266">0</text>
<text class="ts" x="54" y="254.0" text-anchor="end">0</text>
<text class="ts tc" x="114.0" y="266">0.2</text>
<text class="ts" x="54" y="210.0" text-anchor="end">0.2</text>
<text class="ts tc" x="168.0" y="266">0.4</text>
<text class="ts" x="54" y="166.0" text-anchor="end">0.4</text>
<text class="ts tc" x="222.0" y="266">0.6</text>
<text class="ts" x="54" y="122.0" text-anchor="end">0.6</text>
<text class="ts tc" x="276.0" y="266">0.8</text>
<text class="ts" x="54" y="78.0" text-anchor="end">0.8</text>
<text class="ts tc" x="330.0" y="266">1</text>
<text class="ts" x="54" y="34.0" text-anchor="end">1</text>
<text class="t tc" x="195.0" y="284">xác suất dự đoán</text>
<text class="t" x="8" y="18">tần suất quan sát</text>
<rect class="f1" fill-opacity="0.35" x="61.0" y="208.9" width="25.0" height="41.1"/>
<rect class="f1" fill-opacity="0.35" x="88.0" y="184.9" width="25.0" height="65.1"/>
<rect class="f1" fill-opacity="0.35" x="115.0" y="169.5" width="25.0" height="80.5"/>
<rect class="f1" fill-opacity="0.35" x="142.0" y="156.9" width="25.0" height="93.1"/>
<rect class="f1" fill-opacity="0.35" x="169.0" y="145.5" width="25.0" height="104.5"/>
<rect class="f1" fill-opacity="0.35" x="196.0" y="134.5" width="25.0" height="115.5"/>
<rect class="f1" fill-opacity="0.35" x="223.0" y="123.1" width="25.0" height="126.9"/>
<rect class="f1" fill-opacity="0.35" x="250.0" y="110.5" width="25.0" height="139.5"/>
<rect class="f1" fill-opacity="0.35" x="277.0" y="95.1" width="25.0" height="154.9"/>
<rect class="f1" fill-opacity="0.35" x="304.0" y="71.1" width="25.0" height="178.9"/>
<line class="cm thick dash" x1="60" y1="250" x2="330" y2="30"/>
<path class="c2 thick" d="M61.4,235.4 L64.0,225.8 L66.8,219.6 L69.5,214.8 L72.2,210.8 L74.8,207.2 L77.5,204.1 L80.2,201.2 L83.0,198.6 L85.7,196.2 L88.3,193.9 L91.0,191.7 L93.8,189.7 L96.5,187.7 L99.2,185.8 L101.8,184.0 L104.6,182.3 L107.2,180.6 L110.0,179.0 L112.7,177.4 L115.3,175.9 L118.0,174.4 L120.8,173.0 L123.5,171.5 L126.2,170.2 L128.8,168.8 L131.6,167.5 L134.2,166.1 L136.9,164.9 L139.6,163.6 L142.3,162.3 L145.1,161.1 L147.8,159.9 L150.4,158.7 L153.2,157.5 L155.9,156.3 L158.6,155.1 L161.2,154.0 L163.9,152.8 L166.7,151.7 L169.4,150.5 L172.1,149.4 L174.8,148.3 L177.4,147.2 L180.2,146.1 L182.9,145.0 L185.6,143.9 L188.2,142.8 L190.9,141.7 L193.7,140.6 L196.3,139.4 L199.1,138.3 L201.8,137.2 L204.5,136.1 L207.2,135.0 L209.9,133.9 L212.6,132.8 L215.3,131.7 L217.9,130.6 L220.7,129.5 L223.3,128.3 L226.1,127.2 L228.8,126.0 L231.4,124.9 L234.2,123.7 L236.8,122.5 L239.6,121.3 L242.2,120.1 L245.0,118.9 L247.7,117.7 L250.4,116.4 L253.0,115.1 L255.8,113.9 L258.4,112.5 L261.1,111.2 L263.9,109.8 L266.6,108.5 L269.2,107.0 L272.0,105.6 L274.6,104.1 L277.4,102.6 L280.1,101.0 L282.8,99.4 L285.5,97.7 L288.1,96.0 L290.9,94.2 L293.6,92.3 L296.2,90.3 L298.9,88.3 L301.6,86.1 L304.4,83.8 L307.1,81.4 L309.8,78.8 L312.5,75.9 L315.1,72.8 L317.9,69.2 L320.6,65.2 L323.2,60.4 L325.9,54.2 L328.6,44.6"/>
<line class="c2 thick" x1="350" y1="70" x2="374" y2="70"/>
<text class="t" x="380" y="74">trước (T = 1)</text>
<line class="cm thick dash" x1="350" y1="96" x2="374" y2="96"/>
<text class="t" x="380" y="100">sau T = 2 (đường chéo)</text>
<rect class="f1" fill-opacity="0.35" x="350" y="114" width="24" height="12"/>
<text class="t" x="380" y="124">accuracy mỗi bin</text>
<text class="ts" x="350" y="160">báo 0.95, đúng 0.81</text>
<text class="ts" x="350" y="176">báo 0.05, đúng 0.19</text>
</svg>
<figcaption>Hình 1. Một mô hình hai lớp có logit, tức điểm số trước lớp sigmoid hay softmax cuối cùng, lớn gấp đôi mức đáng có. Trục ngang là xác suất nó gán cho lớp dương, trục dọc là lớp đó thật sự xảy ra thường xuyên đến đâu. Khi nó nói 0.95, lớp dương chỉ xảy ra 81% số lần, và khi nó nói 0.05, lớp dương vẫn xảy ra 19% số lần. Vậy các xác suất của nó quá gần 0 và 1. Điều này cho ra đường cong hình chữ S, nằm dưới đường chéo ở bên phải và nằm trên đường chéo ở bên trái. Chia logit cho T = 2 đưa đường cong về đúng đường chéo (giải thích ở dưới).</figcaption>
</figure>

### Đọc ECE cho cẩn thận {#reading-ece-with-care}

ECE là một ước lượng, và là một ước lượng có độ chệch. Lấy một mô hình được hiệu chuẩn hoàn hảo và một bin có 10 dự đoán với độ tự tin 0.85. Tỉ lệ đúng chỉ có thể là 0.8, 0.9 và các giá trị tương tự, không bao giờ là 0.85, nên khoảng chênh ít nhất là 0.05 dù chẳng có gì sai. Do ngẫu nhiên, tỉ lệ này lúc thì quá cao, lúc thì quá thấp, nhưng giá trị tuyệt đối làm cả hai đều bị tính là sai số. Vì vậy khi mỗi bin có ít dự đoán, ECE bị quá cao. Giá trị của nó còn phụ thuộc vào số lượng và vị trí các bin, và các bin cùng khối lượng (mỗi bin chứa cùng số dự đoán) thường cho con số khác với các bin cùng độ rộng. ECE bỏ qua mọi thứ ngoài nhãn cao nhất. Vì vậy hãy báo cáo chính biểu đồ độ tin cậy và số bin. Hãy thêm một điểm số không cần chia bin: **negative log-likelihood** (NLL), tức trung bình của $$-\log$$ xác suất gán cho lớp đúng, hoặc **Brier score**, tức trung bình bình phương khoảng cách giữa các xác suất và kết quả thật. Cả hai đều là **quy tắc chấm điểm chuẩn tắc** (proper scoring rule): tính trung bình, chúng thấp nhất khi mô hình nói ra đúng các xác suất thật ([[Evaluation Metrics]]). Một mô hình nói 90% với mọi thứ, chỉ vì 90% là tần suất của lớp, sẽ có điểm kém hơn một mô hình phân biệt được các trường hợp. Và chỉ so sánh ECE giữa các mô hình được đánh giá trên cùng một tập test với cùng cách chia bin.

## Vì sao các mạng hiện đại quá tự tin {#why-modern-networks-are-overconfident}

Guo và cộng sự (2017) chỉ ra rằng các bộ phân loại ảnh sâu vào khoảng năm 2016, như ResNet, được hiệu chuẩn tệ hơn nhiều so với các mạng cũ, nhỏ hơn và có accuracy thấp hơn, và hầu như luôn quá tự tin. Lý do nằm ở cross-entropy loss. Giả sử một mẫu huấn luyện đã được phân loại đúng với xác suất $$\hat p_y = 0.9$$ cho lớp đúng $$y$$ của nó. Loss của nó là $$-\log 0.9 = 0.105$$. Với $$\hat p_y = 0.99$$, loss chỉ còn $$0.010$$, nên việc huấn luyện cứ đẩy xác suất này về gần 1. Theo [[Softmax]], điều đó có nghĩa là làm cho khoảng cách giữa các logit ngày càng lớn. Chỉ có chính quy hóa (regularization), như weight decay, chống lại việc này. Một mạng có đủ tham số và thời gian huấn luyện có thể phân loại đúng gần như mọi mẫu huấn luyện, và khi đó nó kéo loss huấn luyện về gần không bằng cách phóng to logit. Trên dữ liệu validation vẫn còn những dự đoán sai, và giờ chúng sai với độ tự tin cao. Vì vậy accuracy trên tập validation có thể vẫn tăng trong khi NLL trên tập validation lại xấu đi. Guo và cộng sự nhận thấy mạng sâu hơn và rộng hơn, batch normalization và weight decay ít hơn đều làm hiệu chuẩn tệ đi.

Hình 2 cho thấy hiệu ứng này trong dữ liệu của họ.

<figure class="nb-fig">
<img src="/assets/img/notebook/calibration-uncertainty-reliability-diagrams.png" alt="Bốn ô cho LeNet (1998, cột trái) và ResNet (2016, cột phải) trên CIFAR-100. Hàng trên: histogram của độ tự tin; của LeNet trải rộng, với độ tự tin trung bình và accuracy đều gần 0.5, còn của ResNet dồn về gần 1.0, với độ tự tin trung bình gần 0.9 và accuracy gần 0.7. Hàng dưới: biểu đồ độ tin cậy; các cột xanh của LeNet nằm sát đường chéo, còn các cột của ResNet nằm thấp hẳn dưới đường chéo, với các vùng chênh lệch lớn màu hồng. Sai số test của LeNet là 44.9, của ResNet là 30.6." width="520" loading="lazy">
<figcaption>Hình 2. Một mạng cũ và một mạng hiện đại trên CIFAR-100, một tập ảnh nhỏ thuộc 100 lớp. Trên: histogram độ tự tin, có đánh dấu độ tự tin trung bình và accuracy; với LeNet hai giá trị gần như trùng nhau, còn ResNet-110 tự tin hơn accuracy thực tế khoảng 20 điểm. Dưới: biểu đồ độ tin cậy (accuracy theo từng bin độ tự tin, như ở Hình 1); các vùng chênh lệch màu hồng cho thấy các cột của ResNet nằm dưới đường chéo ở gần như mọi bin. ResNet có sai số test thấp hơn (30.6% so với 44.9%) nhưng hiệu chuẩn tệ hơn.
<span class="nb-credit">Nguồn: Guo, Pleiss, Sun and Weinberger (2017), <a href="https://arxiv.org/abs/1706.04599">On Calibration of Modern Neural Networks</a>, Fig. 1.</span></figcaption>
</figure>

Có hai lựa chọn huấn luyện phổ biến đẩy theo chiều ngược lại. **Label smoothing** huấn luyện hướng tới $$1 - \epsilon$$ thay vì 1 cho lớp đúng, trong đó $$\epsilon$$ là một số nhỏ, chẳng hạn 0.1. Khi đó đẩy xác suất lên trên 0.9 lại làm loss tăng, nên các logit thôi lớn thêm. Cách này thường giảm sự quá tự tin, và đôi khi giảm quá nhiều, khiến mô hình thành thiếu tự tin. **Focal loss** ([[Data Quality]]) gần như không cho trọng số nào với những mẫu đã có xác suất cao, nên đẩy chúng thêm nữa cũng chẳng được lợi bao nhiêu. Không cách nào trong hai cách này thay thế được việc đo hiệu chuẩn trên dữ liệu giữ riêng (held-out).

Không phải mạng hiện đại nào cũng quá tự tin. Minderer và cộng sự (2021) so sánh các bộ phân loại ImageNet mới hơn và thấy rằng vài họ mô hình có accuracy cao nhất, Vision Transformer và MLP-Mixer, cũng nằm trong nhóm được hiệu chuẩn tốt nhất. Kích thước mô hình và lượng pretraining không giải thích được hết sự khác biệt, nên nhiều khả năng nó đến từ chính kiến trúc. Vì vậy hãy đo trên đúng mô hình bạn dùng, thay vì mặc định rằng nó được hiệu chuẩn tệ, hay tốt.

## Temperature scaling {#temperature-scaling}

### Phương pháp {#the-method}

Một mạng quá tự tin có các logit quá lớn, như mục trước đã cho thấy. Cách sửa đơn giản nhất là thu nhỏ tất cả chúng với cùng một hệ số.

Mô hình ở Hình 1 là một ví dụ: các logit của nó lớn gấp đôi mức đúng. Với hai lớp, xác suất là $$\sigma(z) = 1/(1 + e^{-z})$$, tức sigmoid của logit $$z$$. Với logit bằng 3, nó nói $$\sigma(3) = 0.953$$. Chia logit cho 2 thì nó nói $$\sigma(1.5) = 0.818$$, và đó là xác suất đúng. Dự đoán vẫn như cũ; chỉ có độ tự tin thay đổi.

**Tổng quát**, giữ nguyên mạng đã huấn luyện và chia toàn bộ logit $$z$$ của nó cho một số $$T > 0$$, gọi là nhiệt độ, trước khi đưa vào softmax:

$$
\hat p_k(x; T) = \frac{e^{z_k / T}}{\sum_j e^{z_j / T}} .
$$

Với $$T > 1$$, xác suất của các lớp xích lại gần nhau và độ tự tin giảm; với $$T < 1$$, chúng cách xa nhau hơn và độ tự tin tăng. Để chọn $$T$$, hãy thử các giá trị trên dữ liệu không dùng để huấn luyện, gọi là tập hiệu chuẩn (thường dùng chính tập validation), và giữ giá trị cho NLL thấp nhất.

**Điều gì giữ nguyên.** Chia cho một hằng số dương không làm đổi thứ tự các logit, nên lớp được dự đoán và accuracy giữ nguyên. Với mô hình nhị phân, AUC cũng vậy.

**Điều gì có thể thay đổi.** Khi có từ ba lớp trở lên, thứ tự *giữa các mẫu* có thể thay đổi. Hai bộ logit $$(3, 2.5, -5)$$ và $$(3, 1.5, 1.5)$$ cho xác suất cao nhất là $$0.62$$ và $$0.69$$ khi $$T = 1$$, nhưng là $$0.56$$ và $$0.51$$ khi $$T = 2$$, nên mẫu được tự tin hơn giờ là mẫu kia. Điều này quan trọng nếu bạn sắp xếp các trường hợp theo độ tự tin, chẳng hạn để chuyển những ca kém chắc chắn nhất cho con người.

Temperature scaling chỉ có một tham số, và trong so sánh của Guo và cộng sự, nó tốt ngang hoặc tốt hơn các phương pháp có nhiều tham số hơn trên hầu hết các tập dữ liệu.

<figure class="nb-fig">
<div class="nb-widget" data-widget="softmax" data-config='{"labels":["cat","dog","fox","rabbit"],"logits":[4.0,1.5,0.5,-1.0],"temperature":1}'></div>
<figcaption>Thử xem: với T = 1, các logit này cho lớp cao nhất xác suất 0.89. Tăng nhiệt độ lên 2 thì nó giảm xuống còn khoảng 0.65, trong khi thứ hạng của bốn lớp vẫn giữ nguyên; temperature scaling chỉ làm đúng có vậy.</figcaption>
</figure>

### Vì sao tìm T lại dễ {#why-fitting-t-is-easy}

Chỉ có một con số phải tìm, và loss chỉ có một thung lũng. Viết theo $$\beta = 1/T$$, NLL là một đường cong luôn cong lên trên (hàm lồi), vì đạo hàm bậc hai của nó là một phương sai nên không bao giờ âm. Đường cong như vậy không có thung lũng thứ hai nào để phép tìm kiếm mắc kẹt. Vì thế một thuật toán tối ưu quen thuộc, như phương pháp Newton hay L-BFGS, tìm ra giá trị tốt nhất chỉ sau vài bước.

<details class="nb-more" markdown="1">
<summary markdown="span">Hai đạo hàm</summary>

Đặt $$\beta = 1 / T$$. Với một mẫu có lớp đúng là $$y$$, NLL theo $$\beta$$ là

$$
\ell(\beta) = -\beta z_y + \log \sum_j e^{\beta z_j} .
$$

Lấy đạo hàm. Đạo hàm của log-sum-exp là một trung bình có trọng số theo softmax:

$$
\ell'(\beta) = -z_y + \sum_j \hat p_j\, z_j = \mathbb{E}_{\hat p}[z] - z_y ,
$$

và lấy đạo hàm thêm lần nữa ta được phương sai của các logit dưới phân phối của chính mô hình,

$$
\ell''(\beta) = \sum_j \hat p_j z_j^2 - \Big(\sum_j \hat p_j z_j\Big)^2 = \mathrm{Var}_{\hat p}(z) \ \ge 0 .
$$

</details>

Ở đáy thung lũng, độ dốc bằng không. Độ dốc của NLL với một mẫu là $$\mathbb{E}_{\hat p}[z] - z_y$$, tức trung bình các logit của nó với trọng số là xác suất của mô hình, trừ đi logit của lớp đúng. Cộng lại trên mọi mẫu $$i$$ rồi cho bằng không, ta được

$$
\sum_{i} z_{i, y_i} = \sum_{i} \mathbb{E}_{\hat p_i}\big[z_i\big] :
$$

tại nhiệt độ tốt nhất, logit của lớp đúng, tính trung bình, bằng logit mà mô hình *kỳ vọng* theo phân phối của chính nó. Một mô hình quá tự tin dồn kỳ vọng vào logit cao nhất ngay cả khi lớp đúng là lớp khác, nên $$\mathbb{E}_{\hat p}[z]$$ quá lớn và điểm tối ưu dịch về phía $$T$$ lớn hơn.

### Các phương pháp hiệu chuẩn lại khác {#other-recalibration-methods}

- **Platt scaling** (nhị phân) khớp $$\sigma(a z + b)$$, tức một [[Logistic Regression]] trên logit; với $$b = 0$$ và $$a = 1/T$$, đây chính là temperature scaling. **Vector scaling** cho mỗi lớp một hệ số co giãn và bias riêng; **matrix scaling** nhân các logit với một ma trận đầy đủ rồi cộng bias. Với $$K$$ lớp, chúng có $$2K$$ và $$K^2 + K$$ tham số. Với 100 lớp, đó là 200 và 10,100, nên chúng dễ overfitting trên một tập hiệu chuẩn nhỏ, nhất là matrix scaling.
- **Histogram binning** thay độ tự tin của mỗi bin bằng accuracy quan sát được của bin đó; **isotonic regression** tự chọn các bậc, với điều kiện độ tự tin cao hơn không bao giờ nhận giá trị hiệu chỉnh thấp hơn. Cả hai học một giá trị riêng cho mỗi bậc thay vì một hai con số, nên cần nhiều dữ liệu hiệu chuẩn hơn.

Tất cả các phương pháp này đều được khớp trên dữ liệu từ một nguồn. Khi dữ liệu lúc triển khai khác đi ([[Distribution Shift]]), hiệu chuẩn xấu đi, thường còn nhanh hơn accuracy. Ovadia và cộng sự (2019) làm hỏng ảnh test theo từng mức tăng dần, và thấy rằng một mô hình được hiệu chuẩn tốt trên ảnh gốc ngày càng quá tự tin khi ảnh hỏng nặng hơn. Một mô hình được hiệu chuẩn lại trên dữ liệu từ một nguồn (một cơ sở, một thiết bị hay một khoảng thời gian) sẽ không được hiệu chuẩn ở nguồn khác; hãy hiệu chuẩn lại cho từng nơi triển khai, chỉ cần bạn có vài trăm mẫu có nhãn ở đó.

## Hai loại độ bất định {#two-kinds-of-uncertainty}

Hiệu chuẩn hỏi xem các con số độ tự tin có trung thực khi tính trung bình hay không. Một câu hỏi khác là *vì sao* mô hình không chắc chắn trên một đầu vào cụ thể. Có hai nguồn đáng tách riêng.

- **Aleatoric uncertainty** (độ bất định ngẫu nhiên) là nhiễu nằm ngay trong dữ liệu: một ca ranh giới mà các chuyên gia còn bất đồng, một bức ảnh bị mờ. Thêm dữ liệu huấn luyện cũng không loại bỏ được nó.
- **Epistemic uncertainty** (độ bất định nhận thức) là sự thiếu hiểu biết của mô hình: đầu vào khác hẳn mọi thứ trong tập huấn luyện, chẳng hạn ảnh một con vật mà mô hình chưa từng thấy. Khi đó những mạng khớp dữ liệu huấn luyện tốt như nhau vẫn có thể đưa ra các câu trả lời khác nhau, vì không có gì trong dữ liệu cho chúng biết câu nào đúng. Thêm dữ liệu thuộc loại này sẽ làm nó giảm.

Sự phân biệt này quyết định việc cần làm: ca aleatoric có thể cần ý kiến của chuyên gia thứ hai, còn ca epistemic cần thêm dữ liệu huấn luyện thuộc loại đó, hoặc một cảnh báo rằng đầu vào nằm ngoài những gì mô hình biết (out of distribution).

### Phân rã entropy {#the-entropy-decomposition}

Một cách để phân biệt hai loại là huấn luyện vài bản sao của mô hình, gọi là một ensemble, rồi xem chúng có đồng ý với nhau không. Đây là ba bản sao và xác suất chúng đưa ra cho lớp dương trên hai đầu vào:

| | thành viên 1 | thành viên 2 | thành viên 3 | trung bình |
|---|---|---|---|---|
| đầu vào A | 0.5 | 0.5 | 0.5 | 0.5 |
| đầu vào B | 0.99 | 0.01 | 0.5 | 0.5 |

Hai giá trị trung bình bằng nhau, nên một mô hình đơn lẻ báo 0.5 sẽ không phân biệt được A với B. Nhưng hai tình huống khác nhau. Với A, thành viên nào cũng nói "chuyện này như tung đồng xu". Với B, các thành viên mâu thuẫn với nhau. [[Entropy]] cho phép đo điều này bằng con số. Với hai lớp có xác suất $$p$$ và $$1 - p$$, nó bằng $$H = -p \ln p - (1 - p) \ln (1 - p)$$. Nó bằng 0 khi mô hình chắc chắn và lớn nhất khi $$p = 0.5$$. Khi dùng logarit tự nhiên, đơn vị của nó gọi là **nat**.

1. **Độ bất định tổng** là entropy của giá trị trung bình. Giá trị trung bình là 0.5 với cả hai đầu vào, cho ra $$\ln 2 = 0.693$$ nats.
2. **Phần aleatoric:** lấy entropy của từng thành viên khi đứng riêng, rồi tính trung bình. Với A, kết quả là $$0.693$$. Với B, hai thành viên cho 0.99 và 0.01 gần như chắc chắn nên mỗi thành viên chỉ có entropy $$0.056$$, còn thành viên thứ ba có $$0.693$$. Trung bình là $$(0.056 + 0.056 + 0.693)/3 = 0.268$$.
3. **Phần epistemic:** phần còn lại, đến từ sự bất đồng. Với A, nó bằng $$0$$. Với B, nó là $$0.693 - 0.268 = 0.425$$, chiếm phần lớn độ bất định tổng.

**Tổng quát**, viết $$\theta$$ cho các tham số của một thành viên và $$p(y \mid x, \theta)$$ cho các xác suất của nó. Ký hiệu $$\mathbb{E}_\theta$$ là trung bình trên các thành viên, hoặc, theo cách nhìn Bayes, trên mọi bộ tham số với trọng số tùy theo chúng khớp dữ liệu tốt đến đâu. Dự đoán trung bình là $$\bar p(y \mid x) = \mathbb{E}_\theta\, p(y \mid x, \theta)$$, còn $$H$$ là entropy như ở trên, cho số lớp bất kỳ. Phần còn lại ở bước 3, theo định nghĩa, chính là [[Mutual Information|thông tin tương hỗ]] $$I$$ giữa nhãn và tham số. Nó cho biết bạn sẽ biết thêm bao nhiêu về nhãn nếu được cho biết thành viên nào là đúng:

$$
I(y; \theta \mid x) = H\big[\bar p(y \mid x)\big] - \mathbb{E}_\theta\, H\big[p(y \mid x, \theta)\big],
$$

nên

$$
\underbrace{H\big[\bar p(y \mid x)\big]}_{\text{total}} = \underbrace{\mathbb{E}_\theta\, H\big[p(y \mid x, \theta)\big]}_{\text{aleatoric}} + \underbrace{I(y; \theta \mid x)}_{\text{epistemic}} .
$$

Số hạng epistemic bằng không khi mọi thành viên đều dự đoán cùng một phân phối.

### Ensemble và MC dropout {#ensembles-and-mc-dropout}

**Deep ensemble** (Lakshminarayanan và cộng sự, 2017) huấn luyện $$M$$ bản sao của mạng từ các khởi tạo ngẫu nhiên khác nhau (và thứ tự dữ liệu khác nhau), rồi lấy trung bình đầu ra softmax của chúng. Mỗi bản sao kết thúc huấn luyện với những tham số khác nhau. Các bản sao đồng ý với nhau trên những đầu vào giống dữ liệu huấn luyện và bất đồng trên những đầu vào ở xa dữ liệu đó. Năm thành viên là lựa chọn phổ biến. Trong các thí nghiệm của bài báo, lấy trung bình cải thiện accuracy, NLL và hiệu chuẩn so với một mạng đơn lẻ, và trong so sánh của Ovadia và cộng sự, nơi ảnh test bị làm hỏng ngày càng nhiều, ensemble giữ được kết quả tốt nhất. Cái giá là lượng tính toán khi huấn luyện và suy luận tăng gấp $$M$$ lần.

**MC dropout** (Gal và Ghahramani, 2016) dùng [[Regularization|dropout]], tức việc tắt ngẫu nhiên một số đơn vị của mạng. Bình thường việc này chỉ diễn ra khi huấn luyện. MC dropout vẫn bật nó và chạy cùng một đầu vào $$M$$ lần. Mỗi lần chạy tắt những đơn vị khác, nên nó đóng vai như một thành viên $$\theta$$ khác của ensemble; các tác giả cho thấy có thể hiểu điều này như một phép suy luận Bayes xấp xỉ. Nó chỉ cần một mô hình đã huấn luyện. Nhưng cả $$M$$ lần chạy dùng chung trọng số, nên chúng ít bất đồng hơn các mạng được huấn luyện riêng, và ước lượng độ bất định thường kém hơn một ensemble thật.

Cả hai đều cho ra các dự đoán thành viên cần thiết cho phép phân rã ở trên. Các điểm số rẻ hơn từ một mô hình đơn lẻ, như xác suất softmax lớn nhất hay entropy của $$\hat p$$, là lựa chọn đầu tiên tốt để tìm những chỗ có khả năng sai. Chúng không tách được hai loại độ bất định, vì một mô hình đơn lẻ không có ai để bất đồng.

Hình 3 cho thấy sự bất đồng giữa các thành viên trông ra sao trong một bài toán hồi quy, nơi độ bất định epistemic dễ thấy: bên trong miền dữ liệu huấn luyện, các thành viên đồng ý với nhau; bên ngoài, chúng tản ra.

<figure class="nb-fig">
<img src="/assets/img/notebook/calibration-uncertainty-mc-dropout-extrapolation.png" alt="Hai đồ thị đường xếp chồng của một chuỗi thời gian đã chuẩn hóa, x từ khoảng -1.7 đến 3.7, với một đường thẳng đứng nét đứt màu xanh ở x khoảng 1.7 đánh dấu nơi dữ liệu huấn luyện kết thúc. Ở cả hai, chuỗi quan sát màu đỏ và dự đoán màu xanh của mô hình dao động cùng nhau ở bên trái đường này. Trên (a): ở bên phải, dự đoán của một mạng đơn lẻ tiếp tục thành một đường phẳng không có dải bất định, cho tới một điểm x-star được đánh dấu bằng đường nét đứt màu đỏ. Dưới (b): ở bên phải, giá trị trung bình dự đoán tăng chậm trong khi các dải tô màu xanh mở rộng đều, đạt từ khoảng -20 đến 20 ở mép phải." width="640" loading="lazy">
<figcaption>Hình 3. Một mạng được khớp với số đo CO<sub>2</sub> trong khí quyển (đã chuẩn hóa), chỉ có dữ liệu huấn luyện ở bên trái đường nét đứt màu xanh. (a) Dropout thông thường dùng ở chế độ tất định cho một dự đoán tự tin ở mọi nơi, kể cả tại một điểm x* ở rất xa dữ liệu. (b) MC dropout lấy trung bình nhiều lượt chạy ngẫu nhiên: các sắc độ xanh đánh dấu giá trị trung bình cộng trừ tối đa hai độ lệch chuẩn, và dải này rộng dần theo khoảng cách tới dữ liệu huấn luyện. Sự mở rộng đó chính là độ bất định epistemic; bản thân giá trị trung bình không tốt hơn ở (a).
<span class="nb-credit">Nguồn: Gal and Ghahramani (2016), <a href="https://arxiv.org/abs/1506.02142">Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning</a>, Fig. 2 (panels a and c, stacked).</span></figcaption>
</figure>

## Conformal prediction {#conformal-prediction}

Mọi cách cho đến đây đều đưa ra một con số có thể đúng hoặc không đúng với dữ liệu của bạn. **Conformal prediction** thì đưa ra một bảo đảm. Nó biến điểm số của bất kỳ mô hình nào thành một *tập* nhãn chứa nhãn đúng với xác suất do bạn chọn. Nó chỉ giả định rằng các mẫu hiệu chuẩn và mẫu test là khả hoán (exchangeable): xáo trộn thứ tự của chúng không làm thay đổi gì, như khi tất cả được rút độc lập từ cùng một nguồn.

<figure class="nb-fig">
<img src="/assets/img/notebook/calibration-uncertainty-conformal-sets.jpg" alt="Ba bức ảnh có nhãn fox squirrel (sóc cáo), dưới mỗi ảnh in tập dự đoán. Trái, một góc chụp nghiêng rõ nét: tập chỉ gồm fox squirrel, 0.99. Giữa, một con sóc trên cây cạnh một cái xô: fox squirrel 0.82, gray fox, bucket và rain barrel. Phải, một con vật trên nền sỏi, mặt bị mép trái của ảnh cắt mất: marmot 0.30, fox squirrel 0.22, mink, weasel, beaver và polecat." width="640" loading="lazy">
<figcaption>Hình 4. Các tập conformal prediction từ một bộ phân loại ImageNet cho ba bức ảnh ngày càng khó, đều có nhãn fox squirrel (sóc cáo); mỗi nhãn đi kèm điểm softmax của nó. Với ảnh dễ, tập chỉ có một nhãn; với ảnh khó nhất, tập tăng lên sáu nhãn, và lớp được gán nhãn vẫn nằm trong đó. Kích thước của tập chính là độ bất định của mô hình, được diễn đạt bằng số nhãn. Dải chữ dưới bức ảnh thứ ba ghi "nd-Squirrel (Alaska)", nên có lẽ đó là một con sóc đất (ground squirrel), loài không nằm trong 1000 lớp của bài toán ImageNet này: bảo đảm này nói về nhãn trong dữ liệu, dù nhãn đó đúng hay sai.
<span class="nb-credit">Nguồn: Angelopoulos and Bates (2021), <a href="https://arxiv.org/abs/2107.07511">A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification</a>, Fig. 1.</span></figcaption>
</figure>

### Split conformal, từng bước một {#split-conformal-step-by-step}

Ý tưởng là đo, trên các mẫu đã biết nhãn, xem mô hình thường sai đến mức nào, rồi giữ lại mọi nhãn không sai đến mức bất thường.

**Một ví dụ nhỏ.** Ta muốn các tập chứa nhãn đúng trong 80% trường hợp, và ta có 9 ảnh có nhãn mà mô hình chưa từng được huấn luyện trên đó.

1. Chấm mỗi ảnh bằng một trừ đi xác suất mà mô hình gán cho nhãn đúng. Điểm cao nghĩa là mô hình sai nặng. Xếp theo thứ tự (số bịa ra để minh họa): 0.02, 0.05, 0.10, 0.15, 0.25, 0.40, 0.55, 0.70, 0.90.
2. Lấy điểm nhỏ thứ 8, tức 0.70, làm giới hạn. Cùng với ảnh mới sẽ có mười điểm, và 8 trên 10 chính là 80% mà ta muốn; mục sau giải thích chính xác điều này.
3. Một ảnh mới được gán mèo 0.55, cáo 0.35 và chó 0.10. Ta không biết nhãn đúng của nó. Nếu đó là mèo thì điểm là $$1 - 0.55 = 0.45$$, với cáo là $$1 - 0.35 = 0.65$$ và với chó là $$1 - 0.10 = 0.90$$.
4. Giữ các nhãn có điểm không quá 0.70. Tập thu được là {mèo, cáo}.

**Tổng quát**, cố định một mức bỏ sót (miscoverage) $$\alpha$$, tức tỉ lệ các tập được phép thiếu nhãn đúng, chẳng hạn $$0.1$$ cho độ phủ 90%.

1. Lấy một tập hiệu chuẩn giữ riêng gồm $$n$$ mẫu có nhãn mà mô hình chưa từng được huấn luyện trên đó.
2. Tính **điểm bất phù hợp (nonconformity score)** cho mỗi mẫu, lớn khi mô hình bất đồng với nhãn đúng; đơn giản nhất là $$s_i = 1 - \hat p_{y_i}(x_i)$$.
3. Đặt $$k = \lceil (n + 1)(1 - \alpha) \rceil$$ và gọi $$\hat q$$ là giá trị nhỏ thứ $$k$$ trong $$s_1, \dots, s_n$$. Cặp ngoặc $$\lceil \cdot \rceil$$ nghĩa là "làm tròn lên số nguyên kế tiếp". Nếu $$k > n$$, đặt $$\hat q = \infty$$, tức là không loại nhãn nào.
4. Với một đầu vào mới, trả về mọi nhãn có điểm không vượt quá $$\hat q$$:

$$
C(x) = \big\{ y : 1 - \hat p_y(x) \le \hat q \big\} .
$$

Trong ví dụ nhỏ, $$n = 9$$ và $$\alpha = 0.2$$, nên $$k = \lceil 10 \cdot 0.8 \rceil = 8$$. Với $$n = 1000$$ và $$\alpha = 0.1$$, $$k = \lceil 1001 \cdot 0.9 \rceil = 901$$: $$\hat q$$ là điểm hiệu chuẩn nhỏ thứ 901.

### Vì sao độ phủ được bảo đảm {#why-the-coverage-holds}

Quay lại chín điểm ở trên, và thêm vào điểm của ảnh mới tại nhãn đúng của nó. Ta có mười điểm. Ảnh mới không có gì đặc biệt, nên điểm của nó có khả năng rơi vào bất kỳ vị trí nào trong mười vị trí như nhau. Nhãn đúng nằm trong tập khi điểm mới không lớn hơn điểm thứ 8 trong chín điểm cũ, tức là khi nó chiếm một trong 8 vị trí đầu. Xác suất đó là $$8/10 = 80\%$$.

**Tổng quát**, gọi $$s_{n+1}$$ là điểm của mẫu test tại nhãn đúng của nó. Nhãn đúng nằm trong $$C(x_{n+1})$$ khi và chỉ khi $$s_{n+1} \le \hat q$$. Nếu $$n + 1$$ mẫu là khả hoán (chẳng hạn được rút độc lập từ cùng một nguồn), thì điểm số của chúng cũng vậy, vì mô hình đã cố định và được huấn luyện trên dữ liệu khác. Giả sử không có điểm trùng nhau. Khi đó:

- thứ hạng của $$s_{n+1}$$ trong toàn bộ $$n + 1$$ điểm có phân phối đều trên $$\{1, \dots, n + 1\}$$;
- $$s_{n+1} \le \hat q$$, điểm hiệu chuẩn nhỏ thứ $$k$$, khi và chỉ khi $$s_{n+1}$$ xếp hạng không quá $$k$$ trong toàn bộ $$n + 1$$ điểm;
- vậy

$$
P\big(y_{n+1} \in C(x_{n+1})\big) = \frac{k}{n + 1} \ge \frac{(n + 1)(1 - \alpha)}{n + 1} = 1 - \alpha .
$$

Các điểm trùng nhau chỉ làm sự kiện này dễ xảy ra hơn, nên cận dưới vẫn đúng trong trường hợp tổng quát. Khi không có điểm trùng, độ phủ cũng không vượt quá $$1 - \alpha + 1/(n + 1)$$, tức $$0.901$$ với $$n = 1000$$ và $$\alpha = 0.1$$. Vậy các tập không lớn hơn mức cần thiết cho 90%. Khi có quá ít mẫu hiệu chuẩn, phương pháp này chỉ có thể trả về mọi nhãn. Lấy $$n = 9$$ và $$\alpha = 0.05$$: khi đó $$k = \lceil 10 \cdot 0.95 \rceil = 10$$, nhưng chỉ có chín điểm, nên $$\hat q = \infty$$. Ngay cả điểm lớn nhất trong chín điểm cũ cũng chỉ cho $$9/10 = 90\%$$, chứ không phải 95% như yêu cầu.

Ở đây không hề giả định mô hình tốt hay đã được hiệu chuẩn. Một mô hình tồi cũng đạt được 90%, nhưng chỉ với những tập lớn, không cho biết mấy. Một mô hình tốt chỉ cần những tập nhỏ. Vì vậy kích thước tập là một tín hiệu độ bất định hữu ích cho từng đầu vào: một bức ảnh có tập 90% là {mèo} là ảnh dễ, còn ảnh có tập {mèo, cáo, chó} cần con người xem lại.

### Điều mà bảo đảm không nói tới {#what-the-guarantee-does-not-say}

Đây là bảo đảm **biên (marginal)**: tính trung bình trên các đầu vào ngẫu nhiên và trên cách rút tập hiệu chuẩn. Nó không hứa độ phủ 90% cho từng nhóm con, từng cơ sở hay từng đầu vào khó; độ phủ có thể là 99% trên các ca dễ và 60% trên một phân lớp hiếm. Hiệu chuẩn riêng trong từng nhóm (một $$\hat q$$ cho mỗi lớp hoặc mỗi cơ sở) khôi phục độ phủ trong từng nhóm, đổi lại cần nhiều dữ liệu hiệu chuẩn hơn. Cách chọn điểm số cũng quan trọng: với điểm số đơn giản ở trên, tập của các đầu vào khó thường thiếu nhãn đúng nhiều hơn 10% số lần, còn tập của các đầu vào dễ thì ít hơn. **Adaptive prediction sets** dùng một điểm số khác: sắp xếp các lớp theo xác suất rồi cộng dồn xác suất từ trên xuống cho tới khi gặp lớp đúng. Khi đó đầu vào khó nhận tập lớn hơn, và các lần bỏ sót được trải đều hơn. Quan trọng nhất, tính khả hoán bị phá vỡ dưới [[Distribution Shift]]: một $$\hat q$$ được hiệu chuẩn ở một cơ sở không mang bảo đảm nào ở cơ sở khác. Muốn có lại bảo đảm, hãy tính lại $$\hat q$$ từ các mẫu có nhãn của cơ sở mới. Nếu chỉ có tỉ lệ pha trộn các đầu vào thay đổi và bạn biết nó thay đổi thế nào, đã có các phiên bản đánh trọng số cho các mẫu cũ thay vì thu mẫu mới (xem importance weighting trong [[Distribution Shift]]).

## Dự đoán có chọn lọc {#selective-prediction}

Trong các ứng dụng có rủi ro cao (sàng lọc y khoa, kiểm duyệt nội dung, quyết định cho vay), dạng độ bất định thiết thực nhất là một quy tắc quyết định: trả lời khi tự tin, nếu không thì **chuyển cho** con người. Cho một điểm tự tin $$g(x)$$ (softmax lớn nhất, mức đồng thuận của ensemble, kích thước tập conformal) và một ngưỡng $$\tau$$, mô hình dự đoán khi $$g(x) \ge \tau$$ và từ chối trả lời trong trường hợp ngược lại. Hai con số mô tả kết quả:

- **độ phủ (coverage)**, tỉ lệ đầu vào mà mô hình trả lời (không phải độ phủ của conformal prediction, vốn là tỉ lệ các tập chứa nhãn đúng);
- **rủi ro có chọn lọc (selective risk)**, tỉ lệ lỗi trên các đầu vào mà mô hình trả lời.

$$\tau$$ càng cao thì càng ít câu trả lời, và thường cũng ít lỗi hơn trong số đó. Vẽ rủi ro theo độ phủ với mọi giá trị $$\tau$$, ta được **đường cong rủi ro–độ phủ (risk-coverage curve)**. Diện tích dưới nó (AURC) nhỏ nếu các lỗi chủ yếu nằm ở những ca kém tự tin nhất.

Một ví dụ: một mô hình đúng ở 90% tổng số ca, nhưng chỉ đúng 60% trong 20% số ca mà nó kém tự tin nhất. Trong 100 ca, nó đúng 90 ca, và $$20 \cdot 0.60 = 12$$ ca trong đó thuộc 20 ca không chắc chắn. Nếu nó từ chối trả lời 20 ca này, nó trả lời 80 ca và đúng $$90 - 12 = 78$$ ca. Tính theo tỉ lệ, accuracy trên các ca được trả lời là

$$
\frac{0.90 - 0.2 \cdot 0.60}{0.8} = \frac{0.78}{0.8} = 0.975 .
$$

Mô hình xử lý bốn trong năm ca với tỉ lệ lỗi 2.5%, và một chuyên gia xem ca thứ năm. Chấp nhận được hay không là quyết định của từng ứng dụng; việc của khâu đánh giá là báo cáo toàn bộ đường cong, chọn $$\tau$$ trên dữ liệu validation, rồi kiểm tra rủi ro có chọn lọc trên tập test và, tốt nhất, tại một cơ sở bên ngoài, vì thứ tự xếp hạng theo độ tự tin cũng có thể xấu đi khi dữ liệu dịch chuyển.

## Độ bất định khi mô hình sinh văn bản {#uncertainty-for-generated-text}

Cho đến đây, đầu ra là một lớp hoặc một con số. Một mô hình ngôn ngữ, hay một [[Vision-Language Models|mô hình thị giác–ngôn ngữ]], lại trả lời bằng văn bản tự do, và ở đó cách tính độ tự tin dễ nghĩ đến nhất sẽ đánh lừa bạn. Tích các xác suất token là xác suất của *đúng những từ này*: nó giảm theo mỗi token thêm vào, và bị chia nhỏ cho mọi cách nói cùng một ý. "Canberra" và "Đó là Canberra" chia nhau xác suất mà mô hình dành cho câu trả lời này, nên từng câu riêng lẻ trông kém chắc chắn hơn mô hình thật sự. Điều bạn muốn biết là mô hình chắc chắn đến đâu về *ý nghĩa*.

**Lấy mẫu rồi so ý nghĩa.** Hỏi cùng một câu khoảng mười lần ở [[Temperature|nhiệt độ]] 1 rồi gom các câu trả lời theo ý nghĩa: hai câu thuộc cùng một nhóm nếu từ câu này suy ra được câu kia và ngược lại; việc chấm này có thể giao cho một mô hình ngôn ngữ thứ hai. [[Entropy|Entropy]] của tần suất các nhóm được gọi là **semantic entropy** (entropy theo ý nghĩa; Kuhn và cộng sự, 2023; Farquhar và cộng sự, 2024). Các bài báo này gán trọng số cho câu trả lời theo xác suất của nó; chỉ đếm số lần thôi cũng cho kết quả gần như tương đương.

<figure class="nb-fig">
<svg viewBox="0 0 580 172" width="580" role="img" aria-label="Mười câu trả lời được lấy mẫu cho một câu hỏi. Gom theo cách viết thì có bốn nhóm gồm 4, 2, 2 và 2 câu; gom theo ý nghĩa thì chỉ có hai nhóm, Canberra với 8 câu và Sydney với 2 câu">
<text class="tb" x="8" y="18">theo cách viết</text>
<text class="tb" x="352" y="18">theo ý nghĩa</text>
<text class="t" x="170" y="50" text-anchor="end">“Canberra”</text>
<rect class="f1" fill-opacity="0.75" x="178" y="37" width="64" height="18"/>
<text class="t" x="248" y="50">4</text>
<text class="t" x="170" y="78" text-anchor="end">“Đó là Canberra”</text>
<rect class="f1" fill-opacity="0.75" x="178" y="65" width="32" height="18"/>
<text class="t" x="216" y="78">2</text>
<text class="t" x="170" y="106" text-anchor="end">“Thủ đô là Canberra”</text>
<rect class="f1" fill-opacity="0.75" x="178" y="93" width="32" height="18"/>
<text class="t" x="216" y="106">2</text>
<text class="t" x="170" y="134" text-anchor="end">“Sydney”</text>
<rect class="f2" fill-opacity="0.75" x="178" y="121" width="32" height="18"/>
<text class="t" x="216" y="134">2</text>
<path class="cm" d="M264,46 C308,46 300,74 344,74"/>
<path class="cm" d="M264,74 L344,74"/>
<path class="cm" d="M264,102 C308,102 300,74 344,74"/>
<path class="cm" d="M264,130 L344,130"/>
<text class="t" x="412" y="78" text-anchor="end">Canberra</text>
<rect class="f1" fill-opacity="0.75" x="420" y="65" width="128" height="18"/>
<text class="t" x="554" y="78">8</text>
<text class="t" x="412" y="134" text-anchor="end">Sydney</text>
<rect class="f2" fill-opacity="0.75" x="420" y="121" width="32" height="18"/>
<text class="t" x="458" y="134">2</text>
<text class="ts" x="178" y="162">entropy 1.33 nats</text>
<text class="ts" x="420" y="162">entropy 0.50 nats</text>
</svg>
<figcaption>Hình 5. Mười câu trả lời được lấy mẫu cho câu hỏi "Thủ đô của Úc là gì?" (số liệu tự đặt cho ví dụ này). Ba trong bốn cách viết nói cùng một điều, nên gom theo ý nghĩa làm entropy giảm từ 1.33 xuống 0.50 nats: mô hình thật ra chắc chắn hơn nhiều so với ấn tượng mà các cách viết khác nhau của nó gây ra.</figcaption>
</figure>

Tính tay: bốn cách viết ở Hình 5 xuất hiện 4, 2, 2 và 2 lần trong mười câu trả lời, nên tỉ lệ của chúng là 0.4, 0.2, 0.2 và 0.2. Hai ý nghĩa có tỉ lệ 0.8 và 0.2. Entropy bằng trừ của tổng các tích giữa tỉ lệ và logarit của tỉ lệ đó. Vậy các cách viết có entropy $$-(0.4 \ln 0.4 + 3 \cdot 0.2 \ln 0.2) = 1.33$$ nats, còn hai ý nghĩa có $$-(0.8 \ln 0.8 + 0.2 \ln 0.2) = 0.50$$ nats. Nếu bạn hỏi ngày sinh của một người mà mô hình không biết gì về họ, mười mẫu có thể cho mười ngày khác nhau: $$\ln 10 = 2.30$$ nats, mức cao nhất mà mười mẫu có thể cho thấy. Tính trung bình trên 30 tổ hợp mô hình và tác vụ, semantic entropy tách câu trả lời sai khỏi câu trả lời đúng với AUC 0.79, so với 0.69 của entropy không gom nhóm. AUC 0.79 nghĩa là một câu trả lời sai ngẫu nhiên có entropy cao hơn một câu đúng ngẫu nhiên trong 79% số lần (Farquhar và cộng sự, 2024).

Nó đo sự nhất quán, không đo sự đúng đắn. Một mô hình đã học phải một hiểu lầm phổ biến sẽ lặp lại nó cả mười lần và có entropy bằng 0; còn một câu hỏi có nhiều đáp án đúng ("hãy nêu một số nguyên tố") có thể có entropy cao dù mô hình không hề thiếu hiểu biết. Với mô hình thị giác–ngôn ngữ, hãy thay đổi cả đầu vào: làm mờ ảnh một chút, diễn đạt lại câu hỏi, rồi tính entropy trên tất cả các câu trả lời (Zhang và cộng sự, 2024). Hãy thử cả một ảnh trống. Nếu mô hình vẫn đưa ra câu trả lời đó với độ tự tin như cũ, độ tự tin ấy chỉ đến từ phần văn bản ([[Vision-Language Models#Hallucination and answering without looking|trả lời mà không nhìn ảnh]]).

**Hỏi chính mô hình.** Cách này rẻ hơn. Cho mô hình trả lời, hỏi nó câu trả lời đó có đúng không, rồi đọc xác suất của từ "True" (Kadavath và cộng sự, 2022). Hoặc yêu cầu nó nói ra độ tự tin bằng lời hay bằng phần trăm, gọi là **verbalized confidence** (độ tự tin nói thành lời). Với các mô hình chat, con số này thường được hiệu chuẩn tốt hơn xác suất của chính mô hình (Tian và cộng sự, 2023), nhưng không có gì buộc "95%" mà nó nói phải đúng là 95%: Xiong và cộng sự (2024) thấy các giá trị được nói ra phần lớn nằm giữa 80% và 100% và quá tự tin. Vì vậy hãy đối xử với nó như mọi điểm số khác: vẽ biểu đồ độ tin cậy trên các câu hỏi đã biết đáp án, rồi hiệu chuẩn lại. Hãy làm việc này với đúng mô hình bạn triển khai. Bước huấn luyện biến một mô hình base, vốn chỉ viết tiếp văn bản, thành một trợ lý chat (post-training) có thể làm thay đổi hiệu chuẩn. Trên các câu trắc nghiệm của bài kiểm tra kiến thức MMLU, báo cáo kỹ thuật của GPT-4 (2023, Fig. 8) cho ECE của xác suất các chữ cái đáp án là 0.007 trước bước này và 0.074 sau bước này.

**Thưởng cho câu "tôi không biết".** Mỗi điểm số ở trên đều có thể đóng vai $$g(x)$$ trong quy tắc từ chối trả lời ở mục trước (với entropy thì lấy dấu âm). Còn mô hình có tự biết từ chối hay không thì tùy vào cách chấm điểm. Nếu trả lời sai và nói "tôi không biết" đều được 0 điểm, đoán bừa không bao giờ mất điểm, và một bảng xếp hạng chỉ ghi accuracy sẽ thưởng cho việc đoán (Kalai và cộng sự, 2025). Cách sửa của họ: 1 điểm cho câu đúng, 0 điểm cho "tôi không biết" và $$-t/(1-t)$$ điểm cho câu sai, trong đó $$t$$ là mức chắc chắn mà bạn đòi hỏi. Nếu mô hình đúng với xác suất $$p$$, việc trả lời được 1 điểm với xác suất $$p$$ và mất $$t/(1-t)$$ điểm với xác suất $$1 - p$$. Tính trung bình, kết quả này lớn hơn 0 điểm của câu "tôi không biết" khi và chỉ khi $$p$$ lớn hơn $$t$$:

$$
p - (1 - p)\,\frac{t}{1 - t} > 0 \iff p > t .
$$

Với $$t = 0.8$$, một câu sai bị trừ $$0.8/0.2 = 4$$ điểm. Cũng vì lý do đó, khi so sánh các mô hình, hãy báo cáo độ phủ và rủi ro có chọn lọc. Trên SimpleQA, một bộ câu hỏi ngắn về sự kiện, OpenAI (2025) báo cáo o4-mini đúng 24%, sai 75% và từ chối 1%, còn gpt-5-thinking-mini lần lượt là 22%, 26% và 52%. Xét theo accuracy thì mô hình thứ nhất nhỉnh hơn một chút. Nhưng nó trả lời 99% số câu hỏi và sai ở $$75/99 = 76\%$$ số câu đó, tức rủi ro có chọn lọc của nó. Mô hình thứ hai chỉ trả lời 48% và sai ở $$26/48 = 54\%$$ số câu đó.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Chạy temperature scaling trên tập validation, bạn được $$T = 1.8$$. Accuracy trên tập test thay đổi thế nào, và giá trị này cho biết gì về mô hình?</summary>

Accuracy giữ nguyên hoàn toàn: chia mọi logit cho cùng một hằng số dương không làm đổi thứ tự của chúng, nên không dự đoán nào thay đổi (với mô hình nhị phân, AUC cũng giữ nguyên). Chỉ độ tự tin thay đổi. $$T > 1$$ làm softmax dẹt ra, nghĩa là trước đó mô hình đang quá tự tin (xem [Temperature scaling](#temperature-scaling)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn chạy split conformal với $$n = 500$$ mẫu hiệu chuẩn và $$\alpha = 0.1$$. Điểm hiệu chuẩn nào được lấy làm ngưỡng $$\hat q$$?</summary>

$$k = \lceil (n + 1)(1 - \alpha) \rceil = \lceil 501 \cdot 0.9 \rceil = \lceil 450.9 \rceil = 451$$, nên $$\hat q$$ là giá trị nhỏ thứ 451 trong 500 điểm bất phù hợp. Mọi nhãn có điểm không vượt quá $$\hat q$$ đều được đưa vào tập dự đoán.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình được hiệu chuẩn bằng temperature scaling trên dữ liệu validation lấy từ một nguồn (một cơ sở, một máy ảnh hay một khoảng thời gian) có ECE thấp ở đó, nhưng khi triển khai ở nơi mới thì mắc rất nhiều lỗi mà vẫn tự tin. Nguyên nhân nhiều khả năng là gì, và bạn làm gì trước tiên?</summary>

[[Distribution Shift|Dịch chuyển phân phối]]: nhiệt độ (và cả ngưỡng conformal $$\hat q$$ nếu có) được khớp trên một phân phối, mà hiệu chuẩn thường xấu đi khi dữ liệu dịch chuyển, nhiều khi còn nhanh hơn accuracy. Hãy thu vài trăm mẫu có nhãn ở nơi mới, xem biểu đồ độ tin cậy trên đó, rồi khớp lại $$T$$ trên chính các mẫu này.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Tập test có 200 mẫu và bạn tính ECE với 15 bin cho một mô hình mà bạn tin là đã hiệu chuẩn tốt. Vì sao kết quả vẫn có thể lớn hơn không một cách đáng kể?</summary>

Trung bình mỗi bin chỉ có $$200/15 \approx 13$$ dự đoán, nên accuracy của bin rất nhiễu, và dấu giá trị tuyệt đối $$\lvert \mathrm{acc}_b - \mathrm{conf}_b \rvert$$ biến nhiễu đó thành một khoảng chênh dương không bao giờ triệt tiêu. Trên mẫu nhỏ, ECE bị chệch lên, vì vậy hãy báo cáo thêm biểu đồ độ tin cậy và NLL hoặc Brier score ([Đọc ECE cho cẩn thận](#reading-ece-with-care)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao một mạng lớn huấn luyện với cross-entropy thường trở nên quá tự tin, ngay cả khi accuracy trên tập validation vẫn đang tăng?</summary>

Khi một mẫu đã được phân loại đúng, loss $$-\log \hat p_y$$ của nó vẫn giảm được nếu đẩy $$\hat p_y$$ về gần 1, tức là nới rộng khoảng cách giữa các logit. Khi có đủ tham số và huấn luyện đủ lâu, mạng sẽ phóng to logit: nó trả lời đúng nhiều hơn, nhưng xác suất nó đưa ra lại quá cực đoan, và NLL trên tập validation xấu đi.

</details>

## Tìm hiểu thêm {#learn-more}

- Guo, Pleiss, Sun and Weinberger, [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599): sự quá tự tin của mạng sâu, biểu đồ độ tin cậy, ECE và temperature scaling.
- Minderer et al., [Revisiting the Calibration of Modern Neural Networks](https://arxiv.org/abs/2106.07998): các kiến trúc mới hơn có thể vừa chính xác hơn vừa được hiệu chuẩn tốt hơn.
- Angelopoulos and Bates, [A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification](https://arxiv.org/abs/2107.07511): split conformal, tập thích ứng, độ phủ có điều kiện, kèm code.
- Lakshminarayanan, Pritzel and Blundell, [Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles](https://arxiv.org/abs/1612.01474).
- Gal and Ghahramani, [Dropout as a Bayesian Approximation](https://arxiv.org/abs/1506.02142): MC dropout.
- Ovadia et al., [Can You Trust Your Model's Uncertainty?](https://arxiv.org/abs/1906.02530): các phương pháp hiệu chuẩn và ước lượng độ bất định đứng vững đến đâu khi tập dữ liệu bị dịch chuyển.
- Farquhar, Kossen, Kuhn and Gal, [Detecting hallucinations in large language models using semantic entropy](https://www.nature.com/articles/s41586-024-07421-0); với ảnh, xem Zhang, Zhang and Zheng, [VL-Uncertainty](https://arxiv.org/abs/2411.11919).
- Kadavath et al., [Language Models (Mostly) Know What They Know](https://arxiv.org/abs/2207.05221), và Xiong et al., [Can LLMs Express Their Uncertainty?](https://arxiv.org/abs/2306.13063): hỏi chính mô hình, và nên tin câu trả lời của nó đến đâu.
- Kalai, Nachum, Vempala and Zhang, [Why Language Models Hallucinate](https://arxiv.org/abs/2509.04664): cách chấm điểm khuyến khích việc đoán bừa như thế nào. Các con số SimpleQA ở trên lấy từ [bài tóm tắt của OpenAI](https://openai.com/index/why-language-models-hallucinate/). Kirichenko et al., [AbstentionBench](https://arxiv.org/abs/2506.09038), thử mô hình trên những câu hỏi không nên trả lời: mô hình lớn hơn hầu như không làm tốt hơn, còn huấn luyện suy luận làm khả năng này kém đi.
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): quyển 2, các chương về độ bất định của dự đoán và mạng nơ-ron Bayes.
