---
title: Calibration and Uncertainty
subtitle: "Hiệu chuẩn và độ bất định"
updated: 2027-01-01
order: 6
tags: [data-reliability, uncertainty]
aliases: [Calibration, Uncertainty Estimation, Temperature Scaling, Conformal Prediction]
---

> **Vì sao quan trọng?** Một bộ phát hiện gian lận nói "92% là gian lận" chỉ có ích nếu, trong tất cả các giao dịch mà nó nói 92%, có khoảng 92% thật sự là gian lận, và nếu nó biết nói "tôi không biết" với những đầu vào khác hẳn mọi thứ nó từng thấy. Các mạng nơ-ron hiện đại có accuracy cao nhưng thường quá tự tin, và độ tự tin của chúng tệ nhất đúng ở chỗ chúng sai: trên những đầu vào bất thường hoặc đã bị dịch chuyển phân phối. Bài này nói về cách đo điều đó, cách sửa nó với chi phí thấp, cách tách các loại độ bất định (uncertainty), cách biến điểm số thành những cam kết có bảo đảm, và cách làm những việc đó với văn bản do mô hình sinh ra.

**Cần biết trước:** [[Evaluation Metrics]] · [[Softmax]] · [[Cross-Entropy and KL Divergence]] · [[Mutual Information]] · [[Data Quality]] · [[Distribution Shift]]<br>**Đọc tiếp:** [[Interpretability]] · [[Active Learning]] · [[Gaussian Processes]]
{: .nb-path}

## Thế nào là được hiệu chuẩn {#what-calibrated-means}

Một bộ phân loại cho ra một vector xác suất $$\hat p(x)$$ trên $$K$$ lớp. Dự đoán của nó là $$\hat y = \arg\max_k \hat p_k(x)$$ và **độ tự tin (confidence)** của nó là $$\hat c = \max_k \hat p_k(x)$$. Mô hình được **hiệu chuẩn (calibrated)** (theo nhãn cao nhất, top-label) nếu với mọi mức độ tự tin $$c$$,

$$
P\big(Y = \hat y \mid \hat c = c\big) = c .
$$

Nói bằng lời: trong tất cả các trường hợp nó nói 80%, có 80% là đúng. Hiệu chuẩn là chuyện khác với accuracy. Một mô hình luôn dự đoán tần suất của các lớp cho mọi đầu vào thì được hiệu chuẩn hoàn hảo nhưng vô dụng; còn một mô hình xếp hạng hoàn hảo vẫn có thể hiệu chuẩn rất tệ. Bài [[Evaluation Metrics]] đã giới thiệu ngắn gọn biểu đồ độ tin cậy và sai số hiệu chuẩn kỳ vọng; ở đây ta xem kỹ chúng, rồi đến cách sửa hiệu chuẩn và những gì cần làm thêm ngoài hiệu chuẩn.

Một khái niệm thứ hai, hiệu chuẩn **theo từng lớp (classwise)**, đòi hỏi điều tương tự cho mọi xác suất lớp $$\hat p_k$$, không chỉ xác suất cao nhất. Có được cái này không có nghĩa là có cái kia: Kull và cộng sự (2019) đưa ra một mạng trên CIFAR-10 mà sau temperature scaling (xem bên dưới) gần như được hiệu chuẩn theo nhãn cao nhất, nhưng xác suất của từng lớp riêng lẻ vẫn lệch một cách có hệ thống. Hiệu chuẩn theo từng lớp quan trọng khi ta dùng cả vector, chẳng hạn để tính chi phí kỳ vọng của một quyết định hoặc để kết hợp nhiều mô hình.

## Biểu đồ độ tin cậy và ECE {#reliability-diagrams-and-ece}

Hiệu chuẩn là một phát biểu về xác suất có điều kiện, nên muốn đo nó ta phải gom nhóm. Xếp $$N$$ dự đoán trên tập test vào $$B$$ nhóm (bin) theo độ tự tin (thường là 10 hoặc 15 bin có độ rộng bằng nhau). Trong bin $$b$$ có $$n_b$$ dự đoán, tính độ tự tin trung bình $$\mathrm{conf}_b$$ và accuracy $$\mathrm{acc}_b$$. **Biểu đồ độ tin cậy (reliability diagram)** vẽ accuracy theo độ tự tin; một mô hình được hiệu chuẩn sẽ nằm trên đường chéo. **Sai số hiệu chuẩn kỳ vọng (expected calibration error, ECE)** là trung bình có trọng số của các khoảng chênh,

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

Khi đó

$$
\mathrm{ECE} = 0.2 \cdot 0.10 + 0.3 \cdot 0.15 + 0.5 \cdot 0.09 = 0.02 + 0.045 + 0.045 = 0.11 .
$$

Độ tự tin trung bình là $$0.87$$ và accuracy là $$0.76$$; hiệu của chúng cũng là $$0.11$$, vì mọi bin đều sai lệch về cùng một phía. Khi có bin quá tự tin và có bin thiếu tự tin, ECE lớn hơn khoảng chênh tổng thể, vì giá trị tuyệt đối không cho các sai lệch triệt tiêu lẫn nhau.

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
<figcaption>Hình 1. Một mô hình nhị phân có logit lớn gấp đôi mức đáng có. Khi nó nói 0.95, nó chỉ đúng 81% số lần; khi nó nói 0.05, sự kiện vẫn xảy ra 19% số lần: đường cong hình chữ S nằm dưới đường chéo ở phía trên và nằm trên đường chéo ở phía dưới là dấu hiệu đặc trưng của sự quá tự tin. Chia logit cho T = 2 đưa nó về đúng đường chéo.</figcaption>
</figure>

### Đọc ECE cho cẩn thận {#reading-ece-with-care}

ECE là một ước lượng, và là một ước lượng có độ chệch. Khi mỗi bin có ít mẫu, $$\lvert \mathrm{acc}_b - \mathrm{conf}_b \rvert$$ vẫn dương ngay cả với một mô hình được hiệu chuẩn hoàn hảo, vì nhiễu lấy mẫu trong $$\mathrm{acc}_b$$ không bao giờ triệt tiêu về không khi nằm trong dấu giá trị tuyệt đối. Giá trị của nó còn phụ thuộc vào số lượng và vị trí các bin, và các bin cùng khối lượng (mỗi bin chứa cùng số dự đoán) thường cho con số khác với các bin cùng độ rộng. ECE bỏ qua mọi thứ ngoài nhãn cao nhất. Vì vậy hãy báo cáo chính biểu đồ độ tin cậy, số bin, và kèm theo một quy tắc chấm điểm chuẩn tắc (proper scoring rule): **negative log-likelihood** hoặc **Brier score**, những đại lượng đạt cực tiểu kỳ vọng tại đúng các xác suất thật, nên thưởng cho cả hiệu chuẩn lẫn độ sắc nét (sharpness) cùng một lúc ([[Evaluation Metrics]]). Và chỉ so sánh ECE giữa các mô hình được đánh giá trên cùng một tập test với cùng cách chia bin.

## Vì sao các mạng hiện đại quá tự tin {#why-modern-networks-are-overconfident}

Guo và cộng sự (2017) chỉ ra rằng các mạng sâu thời ResNet được hiệu chuẩn tệ hơn nhiều so với các mạng cũ, nhỏ hơn và có accuracy thấp hơn, và hầu như luôn lệch về phía quá tự tin. Cơ chế này bắt nguồn từ cross-entropy loss. Khi một mẫu huấn luyện đã được phân loại đúng, loss $$-\log \hat p_y$$ của nó vẫn có thể giảm tiếp bằng cách đẩy $$\hat p_y$$ lại gần 1 hơn, mà theo [[Softmax]] thì điều đó có nghĩa là nới rộng khoảng cách giữa các logit. Không gì ngăn việc này ngoài chính quy hóa (regularization), nên khi đủ năng lực và huấn luyện đủ lâu, mạng sẽ kéo NLL trên tập huấn luyện về gần không bằng cách thổi phồng logit. Accuracy trên tập validation có thể tiếp tục tăng trong khi NLL trên tập validation lại xấu đi: mô hình xếp hạng tốt hơn nhưng lại quá chắc chắn về thứ hạng đó. Guo và cộng sự nhận thấy mạng sâu hơn và rộng hơn, batch normalization và weight decay ít hơn đều làm hiệu chuẩn tệ đi.

Hình 2 cho thấy hiệu ứng này trong dữ liệu của họ.

<figure class="nb-fig">
<img src="/assets/img/notebook/calibration-uncertainty-reliability-diagrams.png" alt="Bốn ô cho LeNet (1998, cột trái) và ResNet (2016, cột phải) trên CIFAR-100. Hàng trên: histogram của độ tự tin; của LeNet trải rộng, với độ tự tin trung bình và accuracy đều gần 0.5, còn của ResNet dồn về gần 1.0, với độ tự tin trung bình gần 0.9 và accuracy gần 0.7. Hàng dưới: biểu đồ độ tin cậy; các cột xanh của LeNet nằm sát đường chéo, còn các cột của ResNet nằm thấp hẳn dưới đường chéo, với các vùng chênh lệch lớn màu hồng. Sai số test của LeNet là 44.9, của ResNet là 30.6." width="520" loading="lazy">
<figcaption>Hình 2. Một mạng cũ và một mạng hiện đại trên CIFAR-100. Trên: histogram độ tự tin, có đánh dấu độ tự tin trung bình và accuracy; với LeNet hai giá trị gần như trùng nhau, còn ResNet-110 tự tin hơn accuracy thực tế khoảng 20 điểm. Dưới: biểu đồ độ tin cậy (accuracy theo từng bin độ tự tin, như ở Hình 1); các vùng chênh lệch màu hồng cho thấy các cột của ResNet nằm dưới đường chéo ở gần như mọi bin. ResNet có sai số test thấp hơn (30.6% so với 44.9%) nhưng hiệu chuẩn tệ hơn.
<span class="nb-credit">Nguồn: Guo, Pleiss, Sun and Weinberger (2017), <a href="https://arxiv.org/abs/1706.04599">On Calibration of Modern Neural Networks</a>, Fig. 1.</span></figcaption>
</figure>

Có hai lựa chọn huấn luyện phổ biến đẩy theo chiều ngược lại. **Label smoothing** huấn luyện hướng tới $$1 - \epsilon$$ thay vì 1, nên quá một ngưỡng nào đó loss không còn thưởng cho logit lớn hơn nữa; cách này thường giảm sự quá tự tin (và có thể đi quá đà thành thiếu tự tin). **Focal loss** ([[Data Quality]]) giảm trọng số của các mẫu đã tự tin và có tác dụng tương tự. Không cách nào trong hai cách này thay thế được việc đo hiệu chuẩn trên dữ liệu giữ riêng (held-out).

Quá tự tin là một xu hướng thường gặp, không phải quy luật. Minderer và cộng sự (2021) so sánh các bộ phân loại ImageNet mới hơn và thấy rằng vài họ mô hình có accuracy cao nhất, Vision Transformer và MLP-Mixer, cũng nằm trong nhóm được hiệu chuẩn tốt nhất. Kích thước mô hình và lượng pretraining không giải thích được hết sự khác biệt, nên nhiều khả năng nó đến từ chính kiến trúc. Vì vậy hãy đo trên đúng mô hình bạn dùng, thay vì mặc định rằng nó được hiệu chuẩn tệ, hay tốt.

## Temperature scaling {#temperature-scaling}

### Phương pháp {#the-method}

Một mạng quá tự tin có các logit quá lớn, như mục trước đã cho thấy. Cách sửa đơn giản nhất là thu nhỏ tất cả chúng với cùng một hệ số.

Mô hình ở Hình 1 là một ví dụ: các logit của nó lớn gấp đôi mức đúng. Với logit bằng 3, nó nói $$\sigma(3) = 0.953$$. Chia logit cho 2 thì nó nói $$\sigma(1.5) = 0.818$$, và đó là xác suất đúng. Dự đoán vẫn như cũ; chỉ có độ tự tin thay đổi.

**Tổng quát**, giữ nguyên mạng đã huấn luyện và chia toàn bộ logit $$z$$ của nó cho một số $$T > 0$$, gọi là nhiệt độ, trước khi đưa vào softmax:

$$
\hat p_k(x; T) = \frac{e^{z_k / T}}{\sum_j e^{z_j / T}} .
$$

Với $$T > 1$$, phân phối dẹt ra và độ tự tin giảm; với $$T < 1$$, phân phối nhọn hơn. Để chọn $$T$$, hãy thử các giá trị trên một tập hiệu chuẩn giữ riêng (thường dùng chính tập validation) và giữ giá trị cho NLL thấp nhất.

**Điều gì giữ nguyên.** Chia cho một hằng số dương không làm đổi thứ tự các logit, nên lớp được dự đoán và accuracy giữ nguyên. Với mô hình nhị phân, AUC cũng vậy.

**Điều gì có thể thay đổi.** Khi có từ ba lớp trở lên, thứ tự *giữa các mẫu* có thể thay đổi. Hai bộ logit $$(3, 2.5, -5)$$ và $$(3, 1.5, 1.5)$$ cho xác suất cao nhất là $$0.62$$ và $$0.69$$ khi $$T = 1$$, nhưng là $$0.56$$ và $$0.51$$ khi $$T = 2$$, nên mẫu được tự tin hơn giờ là mẫu kia.

Temperature scaling chỉ có một tham số, và trong so sánh của Guo và cộng sự, nó tốt ngang hoặc tốt hơn các phương pháp phức tạp hơn trên hầu hết các tập dữ liệu.

<figure class="nb-fig">
<div class="nb-widget" data-widget="softmax" data-config='{"labels":["cat","dog","fox","rabbit"],"logits":[4.0,1.5,0.5,-1.0],"temperature":1}'></div>
<figcaption>Thử xem: với T = 1, các logit này cho lớp cao nhất xác suất 0.89. Tăng nhiệt độ lên 2 thì nó giảm xuống còn khoảng 0.65, trong khi thứ hạng của bốn lớp vẫn giữ nguyên; temperature scaling chỉ làm đúng có vậy.</figcaption>
</figure>

### Vì sao tìm T lại dễ {#why-fitting-t-is-easy}

Chỉ có một con số phải tìm, và loss chỉ có một thung lũng. Xét theo $$\beta = 1/T$$, NLL là hàm lồi, vì đạo hàm bậc hai của nó là một phương sai nên không bao giờ âm. Một phép tìm kiếm một chiều (các bước Newton, hoặc L-BFGS) tìm ra cực tiểu toàn cục chỉ sau vài vòng lặp.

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

Cho đạo hàm của tổng NLL bằng không, ta được điều kiện tối ưu

$$
\sum_{i} z_{i, y_i} = \sum_{i} \mathbb{E}_{\hat p_i}\big[z_i\big] :
$$

tại nhiệt độ tốt nhất, logit của lớp đúng, tính trung bình, bằng logit mà mô hình *kỳ vọng* theo phân phối của chính nó. Một mô hình quá tự tin dồn kỳ vọng vào logit cao nhất ngay cả khi lớp đúng là lớp khác, nên $$\mathbb{E}_{\hat p}[z]$$ quá lớn và điểm tối ưu dịch về phía $$T$$ lớn hơn.

### Các phương pháp hiệu chuẩn lại khác {#other-recalibration-methods}

- **Platt scaling** (nhị phân) khớp $$\sigma(a z + b)$$, tức một [[Logistic Regression]] trên logit; temperature scaling là trường hợp đặc biệt đa lớp với $$b = 0$$. **Vector scaling** cho mỗi lớp một hệ số co giãn và bias riêng; **matrix scaling** nhân các logit với một ma trận đầy đủ rồi cộng bias. Với $$K$$ lớp, chúng có $$2K$$ và $$K^2 + K$$ tham số, nên dễ overfitting trên các tập hiệu chuẩn nhỏ, nhất là matrix scaling.
- **Histogram binning** thay độ tự tin của mỗi bin bằng accuracy quan sát được của bin đó; **isotonic regression** khớp hàm bậc thang đơn điệu tốt nhất. Cả hai đều phi tham số và cần nhiều dữ liệu hiệu chuẩn hơn.

Tất cả các phương pháp này đều được khớp trên một phân phối. Dưới [[Distribution Shift]], hiệu chuẩn xấu đi, thường còn nhanh hơn accuracy: Ovadia và cộng sự (2019) thấy rằng một mô hình được hiệu chuẩn tốt trong phân phối (in-distribution) ngày càng quá tự tin khi dữ liệu test dịch chuyển càng xa. Một mô hình được hiệu chuẩn lại trên dữ liệu từ một nguồn (một cơ sở, một thiết bị hay một khoảng thời gian) sẽ không được hiệu chuẩn ở nguồn khác; hãy hiệu chuẩn lại cho từng nơi triển khai, chỉ cần bạn có vài trăm mẫu có nhãn ở đó.

## Hai loại độ bất định {#two-kinds-of-uncertainty}

Hiệu chuẩn hỏi xem các con số độ tự tin có trung thực khi tính trung bình hay không. Một câu hỏi khác là *vì sao* mô hình không chắc chắn trên một đầu vào cụ thể. Có hai nguồn đáng tách riêng.

- **Aleatoric uncertainty** (độ bất định ngẫu nhiên) là nhiễu nằm ngay trong dữ liệu: một ca ranh giới mà các chuyên gia còn bất đồng, một bức ảnh bị mờ. Thêm dữ liệu huấn luyện cũng không loại bỏ được nó.
- **Epistemic uncertainty** (độ bất định nhận thức) là sự thiếu hiểu biết của mô hình: đầu vào khác hẳn mọi thứ trong tập huấn luyện (một máy ảnh mới, một phân lớp hiếm gặp), nên có nhiều bộ tham số khớp dữ liệu huấn luyện tốt như nhau nhưng lại bất đồng ở đây. Thêm dữ liệu thuộc loại này sẽ làm nó giảm.

Sự phân biệt này quyết định việc cần làm: ca aleatoric có thể cần ý kiến của chuyên gia thứ hai, còn ca epistemic cần thêm dữ liệu hoặc nên được gắn cờ là nằm ngoài phân phối (out of distribution).

### Phân rã entropy {#the-entropy-decomposition}

Một cách để phân biệt hai loại là huấn luyện vài bản sao của mô hình, gọi là một ensemble, rồi xem chúng có đồng ý với nhau không. Đây là ba bản sao và xác suất chúng đưa ra cho lớp dương trên hai đầu vào:

| | thành viên 1 | thành viên 2 | thành viên 3 | trung bình |
|---|---|---|---|---|
| đầu vào A | 0.5 | 0.5 | 0.5 | 0.5 |
| đầu vào B | 0.99 | 0.01 | 0.5 | 0.5 |

Hai giá trị trung bình bằng nhau, nên một mô hình đơn lẻ báo 0.5 sẽ không phân biệt được A với B. Nhưng hai tình huống khác nhau. Với A, thành viên nào cũng nói "chuyện này như tung đồng xu". Với B, các thành viên mâu thuẫn với nhau. [[Entropy]] cho phép đo điều này bằng con số:

1. **Độ bất định tổng** là entropy của giá trị trung bình. Nó bằng $$\ln 2 = 0.693$$ nats với cả hai đầu vào.
2. **Phần aleatoric:** lấy entropy của từng thành viên khi đứng riêng, rồi tính trung bình. Với A, kết quả là $$0.693$$. Với B, các thành viên có entropy $$0.056$$, $$0.056$$ và $$0.693$$, trung bình là $$0.268$$.
3. **Phần epistemic:** phần còn lại, đến từ sự bất đồng. Với A, nó bằng $$0$$. Với B, nó là $$0.693 - 0.268 = 0.425$$, chiếm phần lớn độ bất định tổng.

**Tổng quát**, giả sử ta có một phân phối trên các tham số $$\theta$$ (một posterior Bayes, hoặc xấp xỉ bằng các thành viên của một ensemble). Phân phối dự đoán là trung bình của các thành viên, $$\bar p(y \mid x) = \mathbb{E}_\theta\, p(y \mid x, \theta)$$. Phần còn lại ở bước 3, theo định nghĩa, chính là [[Mutual Information|thông tin tương hỗ]] giữa nhãn và tham số,

$$
I(y; \theta \mid x) = H\big[\bar p(y \mid x)\big] - \mathbb{E}_\theta\, H\big[p(y \mid x, \theta)\big],
$$

nên

$$
\underbrace{H\big[\bar p(y \mid x)\big]}_{\text{total}} = \underbrace{\mathbb{E}_\theta\, H\big[p(y \mid x, \theta)\big]}_{\text{aleatoric}} + \underbrace{I(y; \theta \mid x)}_{\text{epistemic}} .
$$

Số hạng epistemic bằng không khi mọi thành viên đều dự đoán cùng một phân phối.

### Ensemble và MC dropout {#ensembles-and-mc-dropout}

**Deep ensemble** (Lakshminarayanan và cộng sự, 2017) huấn luyện $$M$$ bản sao của mạng từ các khởi tạo ngẫu nhiên khác nhau (và thứ tự dữ liệu khác nhau), rồi lấy trung bình đầu ra softmax của chúng. Các seed khác nhau rơi vào các cực tiểu khác nhau, đồng ý với nhau trên dữ liệu huấn luyện nhưng bất đồng ở xa dữ liệu đó. Năm thành viên là lựa chọn phổ biến; ensemble luôn cải thiện accuracy, NLL và hiệu chuẩn, và trong benchmark về dịch chuyển của Ovadia và cộng sự, đây là phương pháp bền vững nhất. Cái giá là lượng tính toán khi huấn luyện và suy luận tăng gấp $$M$$ lần.

**MC dropout** (Gal và Ghahramani, 2016) giữ [[Regularization|dropout]] bật lúc test và chạy $$M$$ lượt forward ngẫu nhiên, coi mỗi mặt nạ dropout là một mẫu của $$\theta$$; có thể diễn giải nó như một phép suy luận Bayes xấp xỉ. Nó chỉ cần một mô hình đã huấn luyện, nhưng các thành viên tương quan rất mạnh với nhau, nên ước lượng độ bất định của nó thường yếu hơn một ensemble thật.

Cả hai đều cho ra các dự đoán thành viên cần thiết cho phép phân rã ở trên. Các điểm số rẻ hơn từ một mô hình đơn lẻ, như xác suất softmax lớn nhất hay entropy của $$\hat p$$, là baseline tốt để gắn cờ lỗi nhưng không tách được hai loại độ bất định.

Hình 3 cho thấy sự bất đồng giữa các thành viên trông ra sao trong một bài toán hồi quy, nơi độ bất định epistemic dễ thấy: bên trong miền dữ liệu huấn luyện, các thành viên đồng ý với nhau; bên ngoài, chúng tản ra.

<figure class="nb-fig">
<img src="/assets/img/notebook/calibration-uncertainty-mc-dropout-extrapolation.png" alt="Hai đồ thị đường xếp chồng của một chuỗi thời gian đã chuẩn hóa, x từ khoảng -1.7 đến 3.7, với một đường thẳng đứng nét đứt màu xanh ở x khoảng 1.7 đánh dấu nơi dữ liệu huấn luyện kết thúc. Ở cả hai, chuỗi quan sát màu đỏ và dự đoán màu xanh của mô hình dao động cùng nhau ở bên trái đường này. Trên (a): ở bên phải, dự đoán của một mạng đơn lẻ tiếp tục thành một đường phẳng không có dải bất định, cho tới một điểm x-star được đánh dấu bằng đường nét đứt màu đỏ. Dưới (b): ở bên phải, giá trị trung bình dự đoán tăng chậm trong khi các dải tô màu xanh mở rộng đều, đạt từ khoảng -20 đến 20 ở mép phải." width="640" loading="lazy">
<figcaption>Hình 3. Một mạng được khớp với số đo CO<sub>2</sub> trong khí quyển (đã chuẩn hóa), chỉ có dữ liệu huấn luyện ở bên trái đường nét đứt màu xanh. (a) Dropout thông thường dùng ở chế độ tất định cho một dự đoán tự tin ở mọi nơi, kể cả tại một điểm x* ở rất xa dữ liệu. (b) MC dropout lấy trung bình nhiều lượt chạy ngẫu nhiên: các sắc độ xanh đánh dấu giá trị trung bình cộng trừ tối đa hai độ lệch chuẩn, và dải này rộng dần theo khoảng cách tới dữ liệu huấn luyện. Sự mở rộng đó chính là độ bất định epistemic; bản thân giá trị trung bình không tốt hơn ở (a).
<span class="nb-credit">Nguồn: Gal and Ghahramani (2016), <a href="https://arxiv.org/abs/1506.02142">Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning</a>, Fig. 2 (panels a and c, stacked).</span></figcaption>
</figure>

## Conformal prediction {#conformal-prediction}

Hiệu chuẩn là một tính chất trung bình, còn điểm độ bất định thì không có bảo đảm gì. **Conformal prediction** biến điểm số của bất kỳ mô hình nào thành một *tập* nhãn chứa nhãn đúng với xác suất do bạn chọn. Nó chỉ giả định rằng các mẫu hiệu chuẩn và mẫu test là khả hoán (exchangeable): xáo trộn thứ tự của chúng không làm thay đổi gì, như khi tất cả được rút độc lập từ cùng một nguồn.

<figure class="nb-fig">
<img src="/assets/img/notebook/calibration-uncertainty-conformal-sets.jpg" alt="Ba bức ảnh có nhãn fox squirrel (sóc cáo), dưới mỗi ảnh in tập dự đoán. Trái, một góc chụp nghiêng rõ nét: tập chỉ gồm fox squirrel, 0.99. Giữa, một con sóc trên cây cạnh một cái xô: fox squirrel 0.82, gray fox, bucket và rain barrel. Phải, một con vật trên nền sỏi, mặt bị mép trái của ảnh cắt mất: marmot 0.30, fox squirrel 0.22, mink, weasel, beaver và polecat." width="640" loading="lazy">
<figcaption>Hình 4. Các tập conformal prediction từ một bộ phân loại ImageNet cho ba bức ảnh ngày càng khó, đều có nhãn fox squirrel (sóc cáo); mỗi nhãn đi kèm điểm softmax của nó. Với ảnh dễ, tập chỉ có một nhãn; với ảnh khó nhất, tập tăng lên sáu nhãn, và lớp được gán nhãn vẫn nằm trong đó. Kích thước của tập chính là độ bất định của mô hình, được diễn đạt bằng số nhãn. Dải chữ dưới bức ảnh thứ ba ghi "nd-Squirrel (Alaska)", nên có lẽ đó là một con sóc đất (ground squirrel), loài không nằm trong 1000 lớp của bài toán ImageNet này: bảo đảm này nói về nhãn trong dữ liệu, dù nhãn đó đúng hay sai.
<span class="nb-credit">Nguồn: Angelopoulos and Bates (2021), <a href="https://arxiv.org/abs/2107.07511">A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification</a>, Fig. 1.</span></figcaption>
</figure>

### Split conformal, từng bước một {#split-conformal-step-by-step}

Ý tưởng là đo, trên các mẫu đã biết nhãn, xem mô hình thường sai đến mức nào, rồi giữ lại mọi nhãn không sai đến mức bất thường.

**Một ví dụ nhỏ.** Ta muốn các tập chứa nhãn đúng trong 80% trường hợp, và ta có 9 ảnh có nhãn mà mô hình chưa từng được huấn luyện trên đó.

1. Chấm mỗi ảnh bằng một trừ đi xác suất mà mô hình gán cho nhãn đúng. Điểm cao nghĩa là mô hình sai nặng. Xếp theo thứ tự (số bịa ra để minh họa): 0.02, 0.05, 0.10, 0.15, 0.25, 0.40, 0.55, 0.70, 0.90.
2. Lấy điểm nhỏ thứ 8, tức 0.70, làm giới hạn. Quy tắc tổng quát bên dưới cho biết vì sao là thứ 8.
3. Một ảnh mới được gán mèo 0.55, cáo 0.35 và chó 0.10. Nếu là nhãn đúng, chúng sẽ có điểm 0.45, 0.65 và 0.90.
4. Giữ các nhãn có điểm không quá 0.70. Tập thu được là {mèo, cáo}.

**Tổng quát**, cố định một mức bỏ sót (miscoverage) $$\alpha$$, tức tỉ lệ các tập được phép thiếu nhãn đúng, chẳng hạn $$0.1$$ cho độ phủ 90%.

1. Lấy một tập hiệu chuẩn giữ riêng gồm $$n$$ mẫu có nhãn mà mô hình chưa từng được huấn luyện trên đó.
2. Tính **điểm bất phù hợp (nonconformity score)** cho mỗi mẫu, lớn khi mô hình bất đồng với nhãn đúng; đơn giản nhất là $$s_i = 1 - \hat p_{y_i}(x_i)$$.
3. Đặt $$k = \lceil (n + 1)(1 - \alpha) \rceil$$ và gọi $$\hat q$$ là giá trị nhỏ thứ $$k$$ trong $$s_1, \dots, s_n$$ (nếu $$k > n$$, đặt $$\hat q = \infty$$).
4. Với một đầu vào mới, trả về mọi nhãn có điểm không vượt quá $$\hat q$$:

$$
C(x) = \big\{ y : 1 - \hat p_y(x) \le \hat q \big\} .
$$

Trong ví dụ nhỏ, $$n = 9$$ và $$\alpha = 0.2$$, nên $$k = \lceil 10 \cdot 0.8 \rceil = 8$$. Với $$n = 1000$$ và $$\alpha = 0.1$$, $$k = \lceil 1001 \cdot 0.9 \rceil = 901$$: $$\hat q$$ là điểm hiệu chuẩn nhỏ thứ 901.

### Vì sao độ phủ được bảo đảm {#why-the-coverage-holds}

Quay lại chín điểm ở trên, và thêm vào điểm của ảnh mới tại nhãn đúng của nó. Ta có mười điểm. Ảnh mới không có gì đặc biệt, nên điểm của nó có khả năng rơi vào bất kỳ vị trí nào trong mười vị trí như nhau. Nhãn đúng nằm trong tập khi điểm mới không lớn hơn điểm thứ 8 trong chín điểm cũ, tức là khi nó chiếm một trong 8 vị trí đầu. Xác suất đó là $$8/10 = 80\%$$.

**Tổng quát**, gọi $$s_{n+1}$$ là điểm của mẫu test tại nhãn đúng của nó. Nhãn đúng nằm trong $$C(x_{n+1})$$ khi và chỉ khi $$s_{n+1} \le \hat q$$. Nếu $$n + 1$$ mẫu là khả hoán (chẳng hạn i.i.d.), thì điểm số của chúng cũng vậy, vì mô hình đã cố định và được huấn luyện trên dữ liệu khác. Giả sử không có điểm trùng nhau. Khi đó:

- thứ hạng của $$s_{n+1}$$ trong toàn bộ $$n + 1$$ điểm có phân phối đều trên $$\{1, \dots, n + 1\}$$;
- $$s_{n+1} \le \hat q$$, điểm hiệu chuẩn nhỏ thứ $$k$$, khi và chỉ khi $$s_{n+1}$$ xếp hạng không quá $$k$$ trong toàn bộ $$n + 1$$ điểm;
- vậy

$$
P\big(y_{n+1} \in C(x_{n+1})\big) = \frac{k}{n + 1} \ge \frac{(n + 1)(1 - \alpha)}{n + 1} = 1 - \alpha .
$$

Các điểm trùng nhau chỉ làm sự kiện này dễ xảy ra hơn, nên cận dưới vẫn đúng trong trường hợp tổng quát. Khi không có điểm trùng, độ phủ cũng không vượt quá $$1 - \alpha + 1/(n + 1)$$, tức $$0.901$$ với $$n = 1000$$: phương pháp này không quá thận trọng. Hãy để ý vế cuối của bước 3: với $$n = 9$$ và $$\alpha = 0.05$$, $$k = 10 > n$$ và tập hợp lệ duy nhất là toàn bộ các nhãn, vì chín điểm hiệu chuẩn không thể chứng nhận mức 95%.

Ở đây không hề giả định mô hình tốt hay đã được hiệu chuẩn. Một mô hình tồi cho ra các tập hợp lệ nhưng lớn; một mô hình tốt cho ra các tập nhỏ. Vì vậy kích thước tập là một tín hiệu độ bất định hữu ích cho từng đầu vào: một bức ảnh có tập 90% là {cat} là ảnh dễ, còn ảnh có tập {cat, fox, dog} cần con người xem lại.

### Điều mà bảo đảm không nói tới {#what-the-guarantee-does-not-say}

Đây là bảo đảm **biên (marginal)**: tính trung bình trên các đầu vào ngẫu nhiên và trên cách rút tập hiệu chuẩn. Nó không hứa độ phủ 90% cho từng nhóm con, từng cơ sở hay từng đầu vào khó; độ phủ có thể là 99% trên các ca dễ và 60% trên một phân lớp hiếm. Hiệu chuẩn riêng trong từng nhóm (một $$\hat q$$ cho mỗi lớp hoặc mỗi cơ sở) khôi phục độ phủ trong từng nhóm, đổi lại cần nhiều dữ liệu hiệu chuẩn hơn. Cách chọn điểm số cũng quan trọng: điểm số đơn giản ở trên có xu hướng cho tập nhỏ với đầu vào dễ và phủ thiếu với đầu vào khó; **adaptive prediction sets** dùng tổng xác suất tích lũy của các lớp đã sắp xếp và cho ra những tập thích ứng tốt hơn với độ khó của đầu vào. Quan trọng nhất, tính khả hoán bị phá vỡ dưới [[Distribution Shift]]: một $$\hat q$$ được hiệu chuẩn ở một cơ sở không mang bảo đảm nào ở cơ sở khác. Hiệu chuẩn lại với một lượng nhỏ mẫu có nhãn từ cơ sở mới là đủ để khôi phục bảo đảm, và đã có các phiên bản có trọng số cho trường hợp covariate shift đã biết.

## Dự đoán có chọn lọc {#selective-prediction}

Trong các ứng dụng có rủi ro cao (sàng lọc y khoa, kiểm duyệt nội dung, quyết định cho vay), dạng độ bất định thiết thực nhất là một quy tắc quyết định: trả lời khi tự tin, nếu không thì **chuyển cho** con người. Cho một điểm tự tin $$g(x)$$ (softmax lớn nhất, mức đồng thuận của ensemble, kích thước tập conformal) và một ngưỡng $$\tau$$, mô hình dự đoán khi $$g(x) \ge \tau$$ và từ chối trả lời trong trường hợp ngược lại. Hai con số mô tả kết quả:

- **độ phủ (coverage)**, tỉ lệ đầu vào mà mô hình trả lời;
- **rủi ro có chọn lọc (selective risk)**, tỉ lệ lỗi trên các đầu vào mà mô hình trả lời.

Quét $$\tau$$ sẽ vẽ ra một **đường cong rủi ro–độ phủ (risk-coverage curve)**; diện tích dưới nó (AURC) cho biết điểm tự tin đẩy các lỗi xuống cuối danh sách tốt đến mức nào. Ví dụ: một mô hình có accuracy tổng thể 90%, nhưng 20% ca kém tự tin nhất chỉ đúng 60%. Từ chối trả lời 20% ca đó, ta còn lại 80% số ca với accuracy

$$
\frac{0.90 - 0.2 \cdot 0.60}{0.8} = \frac{0.78}{0.8} = 0.975 .
$$

Mô hình xử lý bốn trong năm ca với tỉ lệ lỗi 2.5%, và một chuyên gia xem ca thứ năm. Chấp nhận được hay không là quyết định của từng ứng dụng; việc của khâu đánh giá là báo cáo toàn bộ đường cong, chọn $$\tau$$ trên dữ liệu validation, rồi kiểm tra rủi ro có chọn lọc trên tập test và, tốt nhất, tại một cơ sở bên ngoài, vì thứ tự xếp hạng theo độ tự tin cũng có thể xấu đi khi dữ liệu dịch chuyển.

## Độ bất định khi mô hình sinh văn bản {#uncertainty-for-generated-text}

Cho đến đây, đầu ra là một lớp hoặc một con số. Một mô hình ngôn ngữ, hay một [[Vision-Language Models|mô hình thị giác–ngôn ngữ]], lại trả lời bằng văn bản tự do, và ở đó cách tính độ tự tin dễ nghĩ đến nhất sẽ đánh lừa bạn. Tích các xác suất token là xác suất của *đúng những từ này*: nó giảm theo mỗi token thêm vào, và bị chia nhỏ cho mọi cách nói cùng một ý. Điều bạn muốn biết là mô hình chắc chắn đến đâu về *ý nghĩa*.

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

Tính tay: bốn cách viết ở Hình 5 có entropy $$-(0.4 \ln 0.4 + 3 \cdot 0.2 \ln 0.2) = 1.33$$ nats, còn hai ý nghĩa có $$-(0.8 \ln 0.8 + 0.2 \ln 0.2) = 0.50$$ nats. Nếu bạn hỏi ngày sinh của một người mà mô hình không biết gì về họ, mười mẫu có thể cho mười ngày khác nhau: $$\ln 10 = 2.30$$ nats, mức cao nhất mà mười mẫu có thể cho thấy. Tính trung bình trên 30 tổ hợp mô hình và tác vụ, semantic entropy tách câu trả lời sai khỏi câu trả lời đúng với AUC 0.79, so với 0.69 của entropy không gom nhóm (Farquhar và cộng sự, 2024).

Nó đo sự nhất quán, không đo sự đúng đắn. Một mô hình đã học phải một hiểu lầm phổ biến sẽ lặp lại nó cả mười lần và có entropy bằng 0; còn một câu hỏi có nhiều đáp án đúng ("hãy nêu một số nguyên tố") có thể có entropy cao dù mô hình không hề thiếu hiểu biết. Với mô hình thị giác–ngôn ngữ, hãy thay đổi cả đầu vào: làm mờ ảnh một chút, diễn đạt lại câu hỏi, rồi tính entropy trên tất cả các câu trả lời (Zhang và cộng sự, 2024). Hãy thử cả một ảnh trống. Nếu mô hình vẫn đưa ra câu trả lời đó với độ tự tin như cũ, độ tự tin ấy chỉ đến từ phần văn bản ([[Vision-Language Models#Hallucination and answering without looking|trả lời mà không nhìn ảnh]]).

**Hỏi chính mô hình.** Cách này rẻ hơn. Cho mô hình trả lời, hỏi nó câu trả lời đó có đúng không, rồi đọc xác suất của từ "True" (Kadavath và cộng sự, 2022). Hoặc yêu cầu nó nói ra độ tự tin bằng lời hay bằng phần trăm, gọi là **verbalized confidence** (độ tự tin nói thành lời). Với các mô hình chat, con số này thường được hiệu chuẩn tốt hơn xác suất của chính mô hình (Tian và cộng sự, 2023), nhưng không có gì buộc "95%" mà nó nói phải đúng là 95%: Xiong và cộng sự (2024) thấy các giá trị được nói ra phần lớn nằm giữa 80% và 100% và quá tự tin. Vì vậy hãy đối xử với nó như mọi điểm số khác: vẽ biểu đồ độ tin cậy trên các câu hỏi đã biết đáp án, rồi hiệu chuẩn lại. Hãy làm việc này với đúng mô hình bạn triển khai, không phải với bản gốc (base) của nó. Với xác suất mà mô hình gán cho các chữ cái đáp án, báo cáo kỹ thuật của GPT-4 (2023, Fig. 8) cho ECE là 0.007 sau pretraining và 0.074 sau post-training, trên một phần của MMLU.

**Thưởng cho câu "tôi không biết".** Mỗi điểm số ở trên đều có thể đóng vai $$g(x)$$ trong quy tắc từ chối trả lời ở mục trước (với entropy thì lấy dấu âm). Còn mô hình có tự biết từ chối hay không thì tùy vào cách chấm điểm. Nếu trả lời sai và nói "tôi không biết" đều được 0 điểm, đoán bừa không bao giờ mất điểm, và một bảng xếp hạng chỉ ghi accuracy sẽ thưởng cho việc đoán (Kalai và cộng sự, 2025). Cách sửa của họ: 1 điểm cho câu đúng, 0 điểm cho "tôi không biết" và $$-t/(1-t)$$ điểm cho câu sai. Khi đó, với một mô hình có xác suất trả lời đúng là $$p$$, trả lời có lợi khi và chỉ khi nó chắc chắn hơn mức $$t$$:

$$
p - (1 - p)\,\frac{t}{1 - t} > 0 \iff p > t .
$$

Với $$t = 0.8$$, một câu sai bị trừ 4 điểm. Cũng vì lý do đó, khi so sánh các mô hình, hãy báo cáo độ phủ và rủi ro có chọn lọc. Trên bộ câu hỏi SimpleQA, OpenAI (2025) báo cáo o4-mini đúng 24%, sai 75% và từ chối 1%, còn gpt-5-thinking-mini lần lượt là 22%, 26% và 52%. Xét theo accuracy thì mô hình thứ nhất nhỉnh hơn một chút, nhưng rủi ro có chọn lọc của nó là $$75/99 = 0.76$$, so với $$26/48 = 0.54$$.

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

Mỗi bin chỉ có khoảng chục dự đoán, nên accuracy của bin rất nhiễu, và dấu giá trị tuyệt đối $$\lvert \mathrm{acc}_b - \mathrm{conf}_b \rvert$$ biến nhiễu đó thành một khoảng chênh dương không bao giờ triệt tiêu. Trên mẫu nhỏ, ECE bị chệch lên, vì vậy hãy báo cáo thêm biểu đồ độ tin cậy và NLL hoặc Brier score ([Đọc ECE cho cẩn thận](#reading-ece-with-care)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao một mạng lớn huấn luyện với cross-entropy thường trở nên quá tự tin, ngay cả khi accuracy trên tập validation vẫn đang tăng?</summary>

Khi một mẫu đã được phân loại đúng, loss $$-\log \hat p_y$$ của nó vẫn giảm được nếu đẩy $$\hat p_y$$ về gần 1, tức là nới rộng khoảng cách giữa các logit. Đủ năng lực và huấn luyện đủ lâu, mạng sẽ thổi phồng logit: thứ hạng thì tốt lên, nhưng xác suất nó đưa ra lại quá cực đoan, và NLL trên tập validation xấu đi.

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
