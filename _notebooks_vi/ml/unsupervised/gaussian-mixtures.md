---
title: Gaussian Mixture Models and EM
subtitle: "Mô hình hỗn hợp Gauss và thuật toán EM"
updated: 2027-01-02
order: 3
tags: [unsupervised, clustering, probabilistic]
aliases: [GMM, EM]
---

> **Vì sao quan trọng?** k-means đặt mỗi điểm vào đúng một cụm. Gaussian Mixture Model (GMM, mô hình hỗn hợp Gauss) cho mỗi điểm một xác suất với từng cụm, và các cụm của nó có thể dài và nghiêng. Để khớp mô hình này ta cần thuật toán EM, một phương pháp cho những mô hình có một phần dữ liệu bị ẩn, ở đây là cụm của mỗi điểm. Lập luận đằng sau EM (một cận dưới của hàm hợp lý) sẽ được dùng lại ở các bài sau để huấn luyện các mô hình sinh ảnh.

**Cần biết trước:** [[Gaussian Distribution]] · [[Maximum Likelihood Estimation]] · [[Bayes' Theorem]] · [[k-Means Clustering]]<br>**Đọc tiếp:** [[Autoencoders and VAEs]] · [[Diffusion Models]]
{: .nb-path}

## Một câu chuyện sinh dữ liệu với nhãn ẩn {#a-generative-story-with-a-hidden-label}

k-means gán mỗi điểm cho đúng một cụm, và các cụm của nó có dạng tròn. Các cụm trong thực tế thì chồng lấn lên nhau. Hãy đo chiều cao của nhiều người lớn: nữ và nam tạo thành hai nhóm, nhưng một người cao 172 cm có thể thuộc nhóm nào cũng được. Với một điểm như vậy, ta muốn có câu trả lời kiểu "70% nhóm này, 30% nhóm kia". **Gaussian Mixture Model** (GMM, mô hình hỗn hợp Gauss) cho câu trả lời này. Nó giả định rằng mỗi điểm dữ liệu được tạo ra qua hai bước:

1. Chọn ngẫu nhiên một thành phần (component) $$z \in \{1, \dots, K\}$$ với các xác suất $$\pi_1, \dots, \pi_K$$ (gọi là các **trọng số trộn** (mixing weight), $$\pi_k \ge 0$$, $$\sum_k \pi_k = 1$$).
2. Rút $$x$$ từ [[Gaussian Distribution|phân phối Gauss]] của thành phần đó, $$x \sim \mathcal{N}(\mu_z, \Sigma_z)$$, với trung bình $$\mu_z$$ và ma trận hiệp phương sai $$\Sigma_z$$ riêng.

Trong ví dụ, bước 1 chọn nhóm và bước 2 rút một chiều cao từ đường cong hình chuông của nhóm đó. Các $$\pi_k$$ ở đây là xác suất, không phải số 3.14. Nhãn $$z$$ là **ẩn** (latent): ta thấy chiều cao nhưng không thấy nhóm. Để có mật độ của $$x$$ khi không biết $$z$$, hãy cộng trên mọi thành phần tích của xác suất chọn thành phần đó với mật độ mà nó gán cho $$x$$:

$$
p(x) = \sum_{k=1}^{K} P(z = k)\, p(x \mid z = k) = \sum_{k=1}^{K} \pi_k\, \mathcal{N}(x \mid \mu_k, \Sigma_k) .
$$

Đây là một tổng có trọng số của $$K$$ "quả chuông" Gauss. Với đủ nhiều quả chuông, nó có thể đến gần hầu như mọi mật độ trơn. Vì vậy GMM dùng được để phân cụm, và cũng dùng được để ước lượng mật độ, tức tìm xem những giá trị nào của $$x$$ hay gặp và những giá trị nào hiếm. Tất cả tham số của nó, gồm các trọng số, trung bình và hiệp phương sai, được viết gộp là $$\theta = \{\pi_k, \mu_k, \Sigma_k\}_{k=1}^K$$.

<figure class="nb-fig">
<svg viewBox="0 0 580 280" width="580" role="img" aria-label="Biểu đồ tần suất của 400 điểm một chiều cùng hai thành phần Gauss được khớp và tổng có trọng số của chúng">
<rect class="fm" x="50.0" y="227.0" width="22.0" height="3.0"/>
<rect class="fm" x="73.0" y="227.0" width="22.0" height="3.0"/>
<rect class="fm" x="96.0" y="215.0" width="22.0" height="15.0"/>
<rect class="fm" x="119.0" y="182.0" width="22.0" height="48.0"/>
<rect class="fm" x="142.0" y="143.0" width="22.0" height="87.0"/>
<rect class="fm" x="165.0" y="38.0" width="22.0" height="192.0"/>
<rect class="fm" x="188.0" y="80.0" width="22.0" height="150.0"/>
<rect class="fm" x="211.0" y="83.0" width="22.0" height="147.0"/>
<rect class="fm" x="234.0" y="164.0" width="22.0" height="66.0"/>
<rect class="fm" x="257.0" y="200.0" width="22.0" height="30.0"/>
<rect class="fm" x="280.0" y="173.0" width="22.0" height="57.0"/>
<rect class="fm" x="303.0" y="170.0" width="22.0" height="60.0"/>
<rect class="fm" x="326.0" y="170.0" width="22.0" height="60.0"/>
<rect class="fm" x="349.0" y="131.0" width="22.0" height="99.0"/>
<rect class="fm" x="372.0" y="167.0" width="22.0" height="63.0"/>
<rect class="fm" x="395.0" y="173.0" width="22.0" height="57.0"/>
<rect class="fm" x="418.0" y="182.0" width="22.0" height="48.0"/>
<rect class="fm" x="441.0" y="221.0" width="22.0" height="9.0"/>
<rect class="fm" x="464.0" y="224.0" width="22.0" height="6.0"/>
<path class="c1 dash" d="M50.0,229.8 L54.6,229.7 L59.2,229.6 L63.8,229.4 L68.4,229.1 L73.0,228.7 L77.6,228.1 L82.2,227.3 L86.8,226.2 L91.4,224.7 L96.0,222.8 L100.6,220.3 L105.2,217.2 L109.8,213.2 L114.4,208.3 L119.0,202.5 L123.6,195.5 L128.2,187.4 L132.8,178.2 L137.4,167.9 L142.0,156.6 L146.6,144.4 L151.2,131.8 L155.8,118.8 L160.4,106.0 L165.0,93.7 L169.6,82.4 L174.2,72.4 L178.8,64.1 L183.4,57.9 L188.0,54.1 L192.6,52.8 L197.2,54.0 L201.8,57.8 L206.4,63.9 L211.0,72.1 L215.6,82.0 L220.2,93.4 L224.8,105.6 L229.4,118.4 L234.0,131.4 L238.6,144.1 L243.2,156.2 L247.8,167.5 L252.4,177.9 L257.0,187.2 L261.6,195.3 L266.2,202.3 L270.8,208.2 L275.4,213.1 L280.0,217.1 L284.6,220.2 L289.2,222.8 L293.8,224.7 L298.4,226.2 L303.0,227.3 L307.6,228.1 L312.2,228.7 L316.8,229.1 L321.4,229.4 L326.0,229.6 L330.6,229.7 L335.2,229.8 L339.8,229.9 L344.4,229.9 L349.0,230.0 L353.6,230.0 L358.2,230.0 L362.8,230.0 L367.4,230.0 L372.0,230.0 L376.6,230.0 L381.2,230.0 L385.8,230.0 L390.4,230.0 L395.0,230.0 L399.6,230.0 L404.2,230.0 L408.8,230.0 L413.4,230.0 L418.0,230.0 L422.6,230.0 L427.2,230.0 L431.8,230.0 L436.4,230.0 L441.0,230.0 L445.6,230.0 L450.2,230.0 L454.8,230.0 L459.4,230.0 L464.0,230.0 L468.6,230.0 L473.2,230.0 L477.8,230.0 L482.4,230.0 L487.0,230.0 L491.6,230.0 L496.2,230.0 L500.8,230.0 L505.4,230.0 L510.0,230.0 L514.6,230.0 L519.2,230.0 L523.8,230.0 L528.4,230.0 L533.0,230.0 L537.6,230.0 L542.2,230.0 L546.8,230.0 L551.4,230.0 L556.0,230.0"/>
<path class="c3 dash" d="M50.0,230.0 L54.6,230.0 L59.2,230.0 L63.8,230.0 L68.4,230.0 L73.0,230.0 L77.6,230.0 L82.2,230.0 L86.8,230.0 L91.4,230.0 L96.0,230.0 L100.6,230.0 L105.2,230.0 L109.8,230.0 L114.4,230.0 L119.0,230.0 L123.6,230.0 L128.2,230.0 L132.8,230.0 L137.4,230.0 L142.0,230.0 L146.6,230.0 L151.2,230.0 L155.8,230.0 L160.4,230.0 L165.0,230.0 L169.6,230.0 L174.2,230.0 L178.8,229.9 L183.4,229.9 L188.0,229.9 L192.6,229.8 L197.2,229.8 L201.8,229.7 L206.4,229.5 L211.0,229.4 L215.6,229.1 L220.2,228.9 L224.8,228.5 L229.4,228.0 L234.0,227.4 L238.6,226.7 L243.2,225.7 L247.8,224.6 L252.4,223.2 L257.0,221.6 L261.6,219.7 L266.2,217.4 L270.8,214.8 L275.4,211.8 L280.0,208.5 L284.6,204.7 L289.2,200.7 L293.8,196.2 L298.4,191.5 L303.0,186.5 L307.6,181.3 L312.2,176.1 L316.8,170.8 L321.4,165.6 L326.0,160.6 L330.6,156.0 L335.2,151.7 L339.8,148.0 L344.4,145.0 L349.0,142.6 L353.6,141.1 L358.2,140.3 L362.8,140.4 L367.4,141.4 L372.0,143.1 L376.6,145.6 L381.2,148.9 L385.8,152.7 L390.4,157.1 L395.0,161.8 L399.6,166.8 L404.2,172.1 L408.8,177.3 L413.4,182.6 L418.0,187.7 L422.6,192.7 L427.2,197.3 L431.8,201.7 L436.4,205.7 L441.0,209.3 L445.6,212.6 L450.2,215.5 L454.8,218.0 L459.4,220.2 L464.0,222.0 L468.6,223.6 L473.2,224.9 L477.8,226.0 L482.4,226.9 L487.0,227.6 L491.6,228.1 L496.2,228.6 L500.8,228.9 L505.4,229.2 L510.0,229.4 L514.6,229.6 L519.2,229.7 L523.8,229.8 L528.4,229.8 L533.0,229.9 L537.6,229.9 L542.2,229.9 L546.8,230.0 L551.4,230.0 L556.0,230.0"/>
<path class="c2 thick" d="M50.0,229.8 L54.6,229.7 L59.2,229.6 L63.8,229.4 L68.4,229.1 L73.0,228.7 L77.6,228.1 L82.2,227.3 L86.8,226.2 L91.4,224.7 L96.0,222.8 L100.6,220.3 L105.2,217.2 L109.8,213.2 L114.4,208.3 L119.0,202.5 L123.6,195.5 L128.2,187.4 L132.8,178.2 L137.4,167.9 L142.0,156.6 L146.6,144.4 L151.2,131.8 L155.8,118.8 L160.4,106.0 L165.0,93.7 L169.6,82.3 L174.2,72.3 L178.8,64.1 L183.4,57.9 L188.0,54.0 L192.6,52.6 L197.2,53.8 L201.8,57.4 L206.4,63.4 L211.0,71.5 L215.6,81.2 L220.2,92.2 L224.8,104.1 L229.4,116.5 L234.0,128.8 L238.6,140.7 L243.2,151.9 L247.8,162.1 L252.4,171.1 L257.0,178.7 L261.6,184.9 L266.2,189.7 L270.8,193.0 L275.4,194.9 L280.0,195.5 L284.6,195.0 L289.2,193.4 L293.8,190.9 L298.4,187.7 L303.0,183.8 L307.6,179.4 L312.2,174.7 L316.8,169.9 L321.4,165.0 L326.0,160.2 L330.6,155.7 L335.2,151.6 L339.8,147.9 L344.4,144.9 L349.0,142.6 L353.6,141.0 L358.2,140.3 L362.8,140.4 L367.4,141.4 L372.0,143.1 L376.6,145.6 L381.2,148.9 L385.8,152.7 L390.4,157.1 L395.0,161.8 L399.6,166.8 L404.2,172.1 L408.8,177.3 L413.4,182.6 L418.0,187.7 L422.6,192.7 L427.2,197.3 L431.8,201.7 L436.4,205.7 L441.0,209.3 L445.6,212.6 L450.2,215.5 L454.8,218.0 L459.4,220.2 L464.0,222.0 L468.6,223.6 L473.2,224.9 L477.8,226.0 L482.4,226.9 L487.0,227.6 L491.6,228.1 L496.2,228.6 L500.8,228.9 L505.4,229.2 L510.0,229.4 L514.6,229.6 L519.2,229.7 L523.8,229.8 L528.4,229.8 L533.0,229.9 L537.6,229.9 L542.2,229.9 L546.8,230.0 L551.4,230.0 L556.0,230.0"/>
<line class="ax" x1="50" y1="230" x2="556" y2="230"/>
<text class="ts tc" x="50" y="245">-4</text>
<text class="ts tc" x="142" y="245">-2</text>
<text class="ts tc" x="234" y="245">0</text>
<text class="ts tc" x="326" y="245">2</text>
<text class="ts tc" x="418" y="245">4</text>
<text class="ts tc" x="510" y="245">6</text>
<text class="ts tc" x="303" y="262">x</text>
<text class="ts tc" x="193" y="27">π₁ = 0.61, μ₁ = -0.90, σ₁ = 0.83</text>
<text class="ts tc" x="380" y="114">π₂ = 0.39, μ₂ = 2.74, σ₂ = 1.03</text>
<line class="c1 dash" x1="360" y1="20" x2="384" y2="20"/><text class="ts" x="390" y="24">thành phần 1: π₁ N(x ∣ μ₁, σ₁²)</text>
<line class="c3 dash" x1="360" y1="36" x2="384" y2="36"/><text class="ts" x="390" y="40">thành phần 2: π₂ N(x ∣ μ₂, σ₂²)</text>
<line class="c2 thick" x1="360" y1="52" x2="384" y2="52"/><text class="ts" x="390" y="56">hỗn hợp p(x) = tổng của cả hai</text>
</svg>
<figcaption>Hình 1. 400 điểm rút từ 0.6·N(−1, 0.8²) + 0.4·N(2.5, 1.2²) (biểu đồ tần suất màu xám, vẽ dưới dạng mật độ) và GMM hai thành phần được khớp với chúng bằng EM (numpy, seed 3). Các đường nét đứt là các thành phần có trọng số π_k N(x ∣ μ_k, σ_k²); tổng của chúng (màu cam) là mật độ khớp được. EM, thuật toán được giải thích ở dưới, tìm ra các trọng số 0.61 và 0.39 cùng các trung bình −0.90 và 2.74 mà không hề biết thành phần nào đã sinh ra điểm nào. Các giá trị thật là 0.6, 0.4, −1 và 2.5; kết quả không khớp tuyệt đối vì 400 điểm ngẫu nhiên không thể hiện mật độ một cách chính xác.</figcaption>
</figure>

Khi có nhiều hơn một chiều, mỗi thành phần còn có ma trận hiệp phương sai riêng, nên các quả chuông có thể bị kéo dài và nghiêng đi. Hình 2 cho thấy ba thành phần như vậy trong không gian 2 chiều cùng mật độ hỗn hợp có được khi cộng chúng lại. Nó có nhiều đỉnh (mode), trong khi một phân phối Gauss đơn lẻ luôn chỉ có một đỉnh.

<figure class="nb-fig">
<img src="/assets/img/notebook/gaussian-mixtures-2d-mixture.png" alt="Ba ô hình trên hình vuông đơn vị. (a) Đường đồng mức của ba phân phối Gauss hình elip nghiêng, màu đỏ, xanh lá và xanh dương, ghi trọng số trộn 0.5, 0.3 và 0.2. (b) Các đường đồng mức màu đỏ tươi của tổng có trọng số của chúng, một hình dạng bất thường duy nhất với hai đỉnh chính. (c) Cùng mật độ hỗn hợp đó vẽ thành một mặt cong 3 chiều với một đỉnh cao, một bờ vai thấp hơn và một đỉnh thứ ba nhỏ." width="660" loading="lazy">
<figcaption>Hình 2. Một hỗn hợp ba phân phối Gauss trong hai chiều. (a) Đường đồng mức (đường nối các điểm có mật độ bằng nhau) của từng thành phần, ghi kèm trọng số trộn π_k của nó. (b) Đường đồng mức của mật độ hỗn hợp p(x). (c) Cùng mật độ đó vẽ thành một mặt cong: một đỉnh cao hơn khi thành phần của nó có trọng số lớn hơn hoặc hẹp hơn. Nếu che đi các màu ở (a), ta chỉ còn lại (b), và đó chính là hình ảnh của dữ liệu khi z bị ẩn.
<span class="nb-credit">Nguồn: Christopher M. Bishop (2006), <a href="https://www.microsoft.com/en-us/research/people/cmbishop/prml-book/">Pattern Recognition and Machine Learning</a>, Hình 2.23, qua <a href="https://ermongroup.github.io/cs228-notes/learning/latent/">CS228 notes</a>.</span></figcaption>
</figure>

## Vì sao ước lượng hợp lý cực đại lại khó ở đây {#why-maximum-likelihood-is-awkward-here}

[[Maximum Likelihood Estimation|Ước lượng hợp lý cực đại]] tìm các tham số mà với chúng, dữ liệu quan sát được có xác suất cao nhất. Với các điểm độc lập, hàm log biến tích trên các điểm thành một tổng:

$$
\log p(x_1, \dots, x_n \mid \theta) = \sum_{i=1}^{n} \log \sum_{k=1}^{K} \pi_k\, \mathcal{N}(x_i \mid \mu_k, \Sigma_k) .
$$

Vấn đề nằm ở tổng bên trong hàm log. Với một phân phối Gauss duy nhất, hàm log triệt tiêu hàm mũ, và ta có ngay các tham số tốt nhất từ một công thức (dạng đóng): trung bình và hiệp phương sai của dữ liệu. Log của một tổng thì không rút gọn được như vậy.

Còn ở đây, phép tính rơi vào một vòng luẩn quẩn. Để tìm $$\mu_k$$ tốt nhất, ta cần biết mỗi điểm thuộc về thành phần $$k$$ bao nhiêu phần. Nhưng tỉ lệ đó lại phụ thuộc vào $$\mu_k$$ và vào mọi tham số khác. Vì vậy không có nghiệm dạng đóng. Ngoài ra còn có nhiều cực đại cục bộ. Chẳng hạn, đổi tên thành phần 1 và thành phần 2 cho nhau sẽ cho các tham số khác với hàm hợp lý đúng bằng như cũ. Những cực đại khác thì thật sự kém hơn, như với các điểm khởi đầu xấu của k-means.

Nhưng giả sử ta *biết* các nhãn $$z_i$$. Khi đó bài toán tách thành $$K$$ bài toán khớp một phân phối Gauss riêng rẽ: $$\pi_k$$ = tỉ lệ số điểm có nhãn $$k$$, $$\mu_k$$ và $$\Sigma_k$$ = trung bình và hiệp phương sai của các điểm đó. **Thuật toán EM** (expectation–maximization) dùng điều này. Bắt đầu với các tham số nào đó. Với chúng, tính cho mỗi điểm xác suất của từng nhãn. Sau đó khớp lại các thành phần như thể những xác suất này chính là nhãn. Lặp lại với các tham số mới.

## Thuật toán EM cho mô hình hỗn hợp Gauss {#the-em-algorithm-for-gaussian-mixtures}

**Bước E (expectation, kỳ vọng): tính các responsibility (mức độ "chịu trách nhiệm").** Với mỗi điểm và mỗi thành phần, tính xác suất hậu nghiệm rằng thành phần đó đã sinh ra điểm đó, theo [[Bayes' Theorem|định lý Bayes]]:

$$
r_{ik} = P(z_i = k \mid x_i, \theta) = \frac{\pi_k\, \mathcal{N}(x_i \mid \mu_k, \Sigma_k)}{\sum_{j=1}^{K} \pi_j\, \mathcal{N}(x_i \mid \mu_j, \Sigma_j)} .
$$

Tử số là xác suất tiên nghiệm $$\pi_k$$ nhân với mật độ mà thành phần $$k$$ gán cho điểm đó. Mẫu số là tổng của tích này trên mọi thành phần, nên với mỗi điểm, các giá trị $$r_{i1}, \dots, r_{iK}$$ cộng lại bằng 1. Nếu $$r_{i1} = 0.7$$ thì thành phần 1 "chịu trách nhiệm" 70% về điểm $$i$$.

**Bước M (maximization, cực đại hóa): khớp lại từng thành phần với dữ liệu có trọng số.** Đặt $$N_k = \sum_i r_{ik}$$. Đây là số điểm của thành phần $$k$$ khi mỗi điểm được tính theo phần của nó: ba điểm có phần 0.9, 0.5 và 0.1 được tính là 1.5 điểm. Khi đó

$$
\pi_k = \frac{N_k}{n}, \qquad \mu_k = \frac{1}{N_k} \sum_{i} r_{ik}\, x_i, \qquad \Sigma_k = \frac{1}{N_k} \sum_{i} r_{ik}\, (x_i - \mu_k)(x_i - \mu_k)^\top .
$$

Đây là các công thức cho trường hợp biết nhãn (tỉ lệ số điểm, trung bình, hiệp phương sai), chỉ khác là mỗi điểm được tính vào mọi thành phần theo phần $$r_{ik}$$ của nó.

**Bước M từ đâu mà ra.** Nếu biết các nhãn, ta sẽ cực đại hóa log-hợp lý của cả điểm lẫn nhãn, gọi là log-hợp lý của *dữ liệu đầy đủ* (complete-data log-likelihood). Một điểm có nhãn $$k$$ sẽ góp vào đó $$\log \pi_k + \log \mathcal{N}(x_i \mid \mu_k, \Sigma_k)$$. Ta không biết nhãn, nên lấy trung bình trên các nhãn có thể có, với trọng số là các responsibility. Một điểm có responsibility 0.8 và 0.2 góp 0.8 lần số hạng của thành phần 1 và 0.2 lần số hạng của thành phần 2. Cộng trên mọi điểm, ta được log-hợp lý *kỳ vọng* của dữ liệu đầy đủ:

$$
Q(\theta) = \sum_i \sum_k r_{ik} \big( \log \pi_k + \log \mathcal{N}(x_i \mid \mu_k, \Sigma_k) \big) .
$$

Giờ hàm log nằm trực tiếp trên từng phân phối Gauss, nên bài toán tách rời ra được, và có thể giải riêng cho từng tham số. Với trung bình của thành phần, chỉ có $$\sum_i r_{ik} \log \mathcal{N}(x_i \mid \mu_k, \Sigma_k)$$ phụ thuộc vào $$\mu_k$$. Log của một phân phối Gauss là $$-\frac12 (x_i - \mu_k)^\top \Sigma_k^{-1} (x_i - \mu_k)$$ cộng với các số hạng không chứa $$\mu_k$$, và gradient của nó là $$\Sigma_k^{-1}(x_i - \mu_k)$$. Cho tổng có trọng số của các gradient này bằng 0:

$$
\sum_i r_{ik}\, \Sigma_k^{-1} (x_i - \mu_k) = 0 \quad\Rightarrow\quad \sum_i r_{ik}\, x_i = N_k\, \mu_k ,
$$

vì có thể bỏ $$\Sigma_k^{-1}$$ và $$\sum_i r_{ik} = N_k$$. Chia cho $$N_k$$ ta được trung bình có trọng số ở trên. Hiệp phương sai được suy ra theo cách tương tự, còn các trọng số trộn có được bằng cách cực đại hóa $$\sum_k N_k \log \pi_k$$ với ràng buộc $$\sum_k \pi_k = 1$$ bằng một [[Lagrange Multipliers|nhân tử Lagrange]], kết quả là $$\pi_k$$ tỉ lệ với $$N_k$$. Các $$N_k$$ cộng lại bằng $$n$$, nên $$\pi_k = N_k/n$$.

### Một vòng lặp EM trên bốn điểm {#one-em-iteration-on-four-points}

Bốn điểm một chiều $$x = (0, 1, 3, 4)$$, hai thành phần. Để khởi đầu, ta chọn các trung bình $$\mu = (0, 3)$$, các độ lệch chuẩn $$\sigma = (1, 1)$$ và các trọng số $$\pi = (0.5, 0.5)$$.

**Bước E cho điểm $$x = 1$$.** Các mật độ Gauss là $$\mathcal{N}(1 \mid 0, 1) = e^{-1/2}/\sqrt{2\pi} = 0.2420$$ và $$\mathcal{N}(1 \mid 3, 1) = e^{-2}/\sqrt{2\pi} = 0.0540$$. Các số mũ là $$-(1 - 0)^2/2$$ và $$-(1 - 3)^2/2$$, còn $$\pi$$ dưới dấu căn là số 3.14. Nhân với các trọng số 0.5, ta được $$0.1210$$ và $$0.0270$$. Chia mỗi số cho tổng của chúng:

$$
r_{1} = \frac{0.1210}{0.1210 + 0.0270} = 0.818, \qquad r_{2} = 0.182 .
$$

Điểm này gần thành phần 1 hơn, nhưng không chắc chắn hoàn toàn là do thành phần 1 sinh ra. Tính tương tự cho cả bốn điểm, ta được responsibility của thành phần 1 là $$(0.989, 0.818, 0.011, 0.001)$$.

**Bước M.** $$N_1 = 0.989 + 0.818 + 0.011 + 0.001 = 1.818$$ (tính trước khi làm tròn) và $$N_2 = 4 - N_1 = 2.182$$, nên các trọng số mới là $$\pi = (1.818/4,\ 2.182/4) = (0.455, 0.545)$$. Điểm 0 không góp gì vào các tổng để tính trung bình. Với thành phần 2, các trọng số là một trừ đi trọng số của thành phần 1:

$$
\mu_1 = \frac{0.818 \times 1 + 0.011 \times 3 + 0.001 \times 4}{1.818} \approx 0.47, \qquad \mu_2 = \frac{0.182 \times 1 + 0.989 \times 3 + 0.999 \times 4}{2.182} \approx 3.28 .
$$

Thành phần 1 dịch từ 0 về phía điểm 1, điểm mà nó có phần 0.818. Thành phần 2 dịch từ 3 về phía điểm 4. Lấy trung bình có trọng số của $$(x_i - \mu_k)^2$$ theo cùng cách đó, ta được các phương sai, co từ 1 xuống $$0.289$$ và $$0.762$$. Để xem mô hình có khớp tốt hơn không, hãy tính log-hợp lý. Lúc đầu, mật độ hỗn hợp tại bốn điểm là $$0.2017, 0.1480, 0.2017, 0.1211$$, và tổng các log là $$-7.22$$. Với các tham số mới, nó là $$-6.17$$, tức cao hơn.

## Vì sao EM không bao giờ làm giảm hàm hợp lý {#why-em-never-decreases-the-likelihood}

Mỗi vòng lặp EM thay đổi các nhãn phỏng đoán rồi thay đổi các tham số. Vì sao việc này không thể làm mô hình khớp kém đi?

Log-hợp lý khó cực đại hóa trực tiếp, nên EM làm việc với một hàm dễ hơn và không bao giờ nằm trên nó, tức một cận dưới $$\mathcal{F}(q, \theta)$$, trong đó $$q$$ là một phỏng đoán bất kỳ về các nhãn ẩn, chẳng hạn "điểm 1 đến từ thành phần 1 với xác suất 0.9". Cận dưới nghĩa là $$\mathcal{F}(q, \theta)$$ không bao giờ lớn hơn log-hợp lý tại $$\theta$$, dù $$q$$ là gì. Một vòng lặp làm như sau:

1. **Bước E.** Chọn $$q$$ là các responsibility. Với $$q$$ này, cận dưới bằng đúng log-hợp lý tại các tham số hiện tại. Trong ví dụ bốn điểm ở trên, cả hai đều bằng $$-7.22$$.
2. **Bước M.** Giữ nguyên $$q$$ và dịch các tham số để nâng cận dưới lên. Trong ví dụ, nó tăng lên $$-6.41$$.
3. Log-hợp lý tại các tham số mới không thể nằm dưới cận dưới, nên nó ít nhất là $$-6.41$$. Trong ví dụ, nó là $$-6.17$$.

Vậy log-hợp lý tăng ít nhất bằng mức tăng của cận dưới. Bước E tiếp theo nâng cận dưới lên để lại chạm vào nó, và quá trình lặp lại.

<details class="nb-more" markdown="1">
<summary markdown="span">Lập luận đầy đủ: cận dưới, hai bước và khoảng chênh KL</summary>

Xét một điểm dữ liệu $$x$$ (cuối cùng ta lấy tổng trên mọi điểm) và một phân phối $$q(z)$$ bất kỳ trên nhãn của nó. Nhân và chia cho $$q$$ bên trong tổng:

$$
\log p(x \mid \theta) = \log \sum_z q(z)\, \frac{p(x, z \mid \theta)}{q(z)} .
$$

Giờ tổng này là một trung bình có trọng số $$q$$. Hàm log là hàm lõm (đồ thị của nó cong xuống), nên theo bất đẳng thức Jensen, log của một trung bình luôn lớn hơn hoặc bằng trung bình của các log. Chẳng hạn, hai số 1 và 9 có trung bình là 5, và $$\log 5 = 1.61$$, trong khi trung bình của $$\log 1 = 0$$ và $$\log 9 = 2.20$$ là 1.10. Vậy

$$
\log p(x \mid \theta) \ge \sum_z q(z) \log \frac{p(x, z \mid \theta)}{q(z)} =: \mathcal{F}(q, \theta) .
$$

$$\mathcal{F}$$ là **evidence lower bound** (ELBO, cận dưới của evidence); "evidence" là tên gọi khác của log-hợp lý $$\log p(x \mid \theta)$$ của những gì ta quan sát được. $$\mathcal{F}$$ thấp hơn nó bao nhiêu? Viết $$p(x, z \mid \theta) = p(z \mid x, \theta)\, p(x \mid \theta)$$:

$$
\mathcal{F}(q, \theta) = \sum_z q(z) \log p(x \mid \theta) + \sum_z q(z) \log \frac{p(z \mid x, \theta)}{q(z)} = \log p(x \mid \theta) - \mathrm{KL}\big(q(z) \,\big\Vert\, p(z \mid x, \theta)\big) .
$$

Vậy khoảng chênh đúng bằng [[Cross-Entropy and KL Divergence|KL divergence]] từ $$q$$ tới phân phối hậu nghiệm thật của nhãn; đại lượng này không bao giờ âm, và chỉ bằng 0 khi $$q$$ trùng với phân phối hậu nghiệm đó. EM nâng $$\mathcal{F}$$ lên lần lượt theo từng đối số trong hai đối số của nó (coordinate ascent):

- **Bước E**: giữ cố định $$\theta^{\text{old}}$$, cực đại hóa $$\mathcal{F}$$ theo $$q$$: đặt $$q(z) = p(z \mid x, \theta^{\text{old}})$$, chính là các responsibility. KL trở thành 0, nên cận dưới chạm vào log-hợp lý: $$\mathcal{F}(q, \theta^{\text{old}}) = \log p(x \mid \theta^{\text{old}})$$.
- **Bước M**: giữ cố định $$q$$, cực đại hóa $$\mathcal{F}$$ theo $$\theta$$. Số hạng $$-\sum_z q \log q$$ không phụ thuộc vào $$\theta$$, nên việc này tương đương với cực đại hóa $$\sum_z q(z) \log p(x, z \mid \theta)$$, chính là $$Q(\theta)$$ ở trên.

Nối các bước lại:

$$
\log p(x \mid \theta^{\text{new}}) \ \ge\ \mathcal{F}(q, \theta^{\text{new}}) \ \ge\ \mathcal{F}(q, \theta^{\text{old}}) \ =\ \log p(x \mid \theta^{\text{old}}) .
$$

Bất đẳng thức thứ nhất là cận dưới, bất đẳng thức thứ hai là bước M, còn dấu bằng là bước E.

</details>

Vậy hàm hợp lý không bao giờ giảm, và EM dừng lại ở nơi mà chạy thêm một vòng lặp cũng không thay đổi gì, thường là một cực đại cục bộ. Trong lần chạy tạo ra Hình 1, log-hợp lý của 400 điểm tăng từ $$-1019$$ ở vòng lặp đầu tiên lên $$-768$$ khi kết thúc, và vòng lặp nào cũng làm nó tăng.

Hai bước này cũng dùng được cho các mô hình khác có biến ẩn: tính xác suất của các biến ẩn khi biết dữ liệu, rồi cực đại hóa log-hợp lý kỳ vọng $$Q$$. Đôi khi không thể tính chính xác bước đầu, vì có quá nhiều giá trị ẩn khả dĩ để cộng hết. Khi đó hãy chọn $$q$$ trong một họ phân phối đơn giản, chẳng hạn các phân phối Gauss, và nâng $$\mathcal{F}$$ theo cả $$q$$ lẫn $$\theta$$ lên cao nhất có thể. Cách này gọi là variational inference (suy luận biến phân). Hai chủ đề sau này dùng nó: trong VAE ([[Autoencoders and VAEs]]), một mạng nơ-ron tính $$q$$ cho mỗi đầu vào, còn trong [[Diffusion Models]], các biến ẩn là một chuỗi dài những bản sao ngày càng nhiễu của một bức ảnh.

## k-means là trường hợp giới hạn của EM {#k-means-as-a-limit-of-em}

Cho mọi thành phần cùng một dạng tròn, với phương sai $$\varepsilon$$ theo mọi hướng: $$\Sigma_k = \varepsilon I$$. Cho chúng các trọng số bằng nhau $$\pi_k = 1/K$$, và chỉ cập nhật các trung bình. Khi đó các trọng số và các hằng số đứng trước phân phối Gauss giống nhau ở mọi thành phần nên triệt tiêu, và các responsibility trở thành

$$
r_{ik} = \frac{\exp\big(-\lVert x_i - \mu_k \rVert^2 / 2\varepsilon\big)}{\sum_j \exp\big(-\lVert x_i - \mu_j \rVert^2 / 2\varepsilon\big)} ,
$$

tức là [[Softmax]] của các bình phương khoảng cách (lấy dấu âm), với nhiệt độ $$2\varepsilon$$. Lấy một điểm cách tâm 1 một khoảng bằng 1 và cách tâm 2 một khoảng bằng 2, rồi cho $$\varepsilon$$ nhỏ dần. Chia tử và mẫu cho tử số, responsibility của tâm 1 là $$1/(1 + e^{-(4 - 1)/2\varepsilon})$$, với $$\varepsilon = 1$$ thì bằng $$1/(1 + e^{-1.5}) = 0.818$$:

| $$\varepsilon$$ | Responsibility của tâm 1 | Responsibility của tâm 2 |
| --- | --- | --- |
| 1 | 0.818 | 0.182 |
| 0.3 | 0.993 | 0.007 |
| 0.1 | 0.9999997 | 0.0000003 |

$$\varepsilon$$ càng nhỏ thì tâm gần nhất càng chiếm nhiều. Trong giới hạn $$\varepsilon \to 0$$, nó chiếm trọn: $$r_{ik} = 1$$ với tâm gần nhất và bằng 0 với các tâm khác. Trung bình ở bước M trở thành trung bình thông thường của các điểm được gán. Đó chính xác là [[k-Means Clustering|thuật toán Lloyd]] của k-means.

Vậy k-means là EM cho một hỗn hợp các thành phần tròn rất nhỏ, kích thước bằng nhau, với phép gán cứng. Điều này giải thích các giả định của nó: nó tìm các cụm tròn có kích thước tương tự nhau vì mọi thành phần của hỗn hợp này đều có dạng đó. Nó cũng khớp với việc $$J$$ không bao giờ tăng trong k-means, giống như EM không bao giờ làm hàm hợp lý nhỏ đi.

## Trong thực tế {#in-practice}

- **Khởi tạo.** EM tìm ra một cực đại cục bộ, nên điểm xuất phát rất quan trọng. Một lựa chọn phổ biến là chạy k-means trước, dùng các cụm của nó làm các kỳ vọng, hiệp phương sai và trọng số ban đầu, Làm vậy vài lần với các khởi tạo khác nhau và giữ lại kết quả có hàm hợp lý cao nhất.
- **Thành phần bị suy biến.** Nếu kỳ vọng của một thành phần rơi đúng vào một điểm duy nhất và phương sai của nó co dần về 0, mật độ tại điểm đó sẽ tiến ra vô cùng, vì đỉnh của một phân phối Gauss có độ cao $$1/(\sqrt{2\pi}\,\sigma)$$: với $$\sigma = 0.01$$, nó đã là 39.9. Các thành phần khác vẫn bao phủ những điểm còn lại, nên hàm hợp lý cũng tiến ra vô cùng, và không tồn tại giá trị lớn nhất. Các chương trình cộng một hằng số nhỏ vào đường chéo của mỗi ma trận hiệp phương sai (hoặc dùng một phân phối tiên nghiệm, tức [[MAP Estimation]]) để tránh điều này.
- **Loại ma trận hiệp phương sai.** Một ma trận hiệp phương sai đầy đủ $$d \times d$$ cho mỗi thành phần có $$d(d+1)/2$$ tham số, tức 5,050 khi $$d = 100$$. Với ít điểm thì không thể ước lượng chúng một cách đáng tin cậy. Các lựa chọn đơn giản hơn có ít tham số hơn: ma trận đường chéo có $$d$$ tham số (cụm dài, nhưng chỉ dọc theo các trục), ma trận cầu có 1 tham số (cụm tròn), còn ma trận "tied" được dùng chung cho mọi thành phần.
- **Chọn K.** Thêm một thành phần không bao giờ làm giá trị hợp lý tốt nhất trên tập huấn luyện nhỏ đi, vì có thể cho nó trọng số 0. Vì vậy đừng chọn $$K$$ có hàm hợp lý cao nhất trên tập huấn luyện. Hãy dùng hàm hợp lý trên dữ liệu giữ lại ([[Train, Validation and Test Sets]]) hoặc một điểm số có phạt theo số tham số, như Bayesian information criterion, $$\mathrm{BIC} = -2 \log \hat L + p \log n$$. Ở đây $$\hat L$$ là giá trị hợp lý cao nhất đạt được, $$n$$ là số điểm và $$p$$ là số tham số tự do. Với $$K = 2$$ trong một chiều, $$p = 5$$: hai trung bình, hai phương sai và một trọng số (trọng số kia là một trừ đi nó). Chọn $$K$$ có BIC thấp nhất.
- **Tính toán số học.** Khi số chiều lớn, các mật độ Gauss nhỏ đến mức máy tính làm tròn chúng về 0; chẳng hạn $$e^{-800}$$ được lưu là 0. Khi đó các responsibility là 0 chia cho 0. Vì vậy hãy tính bằng log: $$\log r_{ik} = \log \pi_k + \log \mathcal{N}(x_i \mid \mu_k, \Sigma_k) - \operatorname{LSE}_j(\cdot)$$. Số hạng cuối là log của tổng ở mẫu số, được tính bằng mẹo log-sum-exp trong bài [[Numerical Stability]].

Với ma trận hiệp phương sai đầy đủ, thời gian của một vòng lặp tăng theo $$nKd^2$$, vì với mỗi thành phần, mỗi điểm được nhân với một ma trận $$d \times d$$, cộng thêm $$Kd^3$$ để nghịch đảo hoặc phân rã các ma trận này. Với k-means, nó chỉ là $$nKd$$. Đổi lại, bạn có phép gán mềm, các cụm dài, và một mật độ cho biết một điểm mới có khả năng xuất hiện đến đâu. Điều cuối cùng này dùng được để tìm các điểm bất thường (anomaly detection): một giao dịch thẻ có mật độ rất thấp theo một hỗn hợp khớp với các giao dịch bình thường thì nên được kiểm tra.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Hai thành phần một chiều có $$\mu = (0, 4)$$ và $$\sigma = (1, 1)$$. Hãy tính các responsibility của điểm $$x = 2$$ khi $$\pi = (0.5, 0.5)$$, rồi khi $$\pi = (0.8, 0.2)$$.</summary>

Điểm này cách đều hai kỳ vọng, nên hai mật độ Gauss bằng nhau và triệt tiêu trong tỉ số. Phần còn lại là các trọng số trộn, vốn đã có tổng bằng 1: $$(0.5, 0.5)$$ trong trường hợp đầu và $$(0.8, 0.2)$$ trong trường hợp sau.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao một vòng lặp EM không bao giờ làm giảm log-likelihood?</summary>

Bước E đặt $$q$$ bằng đúng phân phối hậu nghiệm, nên cận dưới $$\mathcal F$$ chạm vào log-likelihood tại $$\theta^{\text{old}}$$. Bước M nâng $$\mathcal F$$ lên, và log-likelihood tại tham số mới không nhỏ hơn $$\mathcal F$$, vì khoảng chênh là một KL divergence, luôn không âm (xem [Vì sao EM không bao giờ làm giảm hàm hợp lý](#why-em-never-decreases-the-likelihood)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trong lúc chạy EM, kỳ vọng của một thành phần nằm đúng trên một điểm dữ liệu và phương sai của nó cứ co lại, còn log-likelihood thì tăng dần ra vô cùng. EM đã tìm được một mô hình xuất sắc chưa?</summary>

Chưa. Hàm hợp lý của mô hình hỗn hợp Gauss không bị chặn: một thành phần có phương sai tiến về 0 tại một điểm sẽ cho điểm đó mật độ vô hạn. Đây là một nghiệm suy biến chứ không phải khớp tốt; hãy ngăn nó bằng cách cộng một hằng số nhỏ vào đường chéo của mỗi ma trận hiệp phương sai hoặc dùng một phân phối tiên nghiệm (MAP).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn khớp các mô hình hỗn hợp với $$K = 1, \dots, 10$$ và giữ mô hình có log-likelihood huấn luyện cao nhất. Sai ở đâu, và nên so sánh bằng gì?</summary>

Hàm hợp lý trên tập huấn luyện luôn tăng theo $$K$$, vì hỗn hợp lớn hơn làm được mọi thứ hỗn hợp nhỏ hơn làm được, nên bạn sẽ luôn chọn $$K = 10$$. Hãy so sánh log-likelihood trên dữ liệu giữ lại, hoặc một tiêu chí có phạt như $$\mathrm{BIC} = -2\log\hat L + p\log n$$, và chọn BIC thấp nhất.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Với cách chọn tham số GMM nào thì EM trở thành đúng k-means, và điều đó cho biết khi nào nên dùng một GMM đầy đủ?</summary>

Trọng số bằng nhau và ma trận hiệp phương sai $$\varepsilon I$$ với $$\varepsilon \to 0$$: các responsibility trở thành phép gán cứng vào tâm gần nhất và bước M chỉ còn là trung bình thông thường. Vậy k-means giả định các cụm tròn, kích thước tương tự nhau; khi các cụm thuôn dài, nghiêng, độ phân tán khác nhau, hoặc chồng lấn đến mức phép gán mềm trở nên quan trọng, một GMM với ma trận hiệp phương sai đầy đủ sẽ khớp tốt hơn (xem [k-means là trường hợp giới hạn của EM](#k-means-as-a-limit-of-em)).

</details>

## Tìm hiểu thêm {#learn-more}

- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): các chương về thuật toán EM (hỗn hợp Gauss, EM tổng quát và ELBO).
- [Mathematics for Machine Learning](https://mml-book.github.io/), chương 11 "Density Estimation with Gaussian Mixture Models".
- [CS228 notes](https://ermongroup.github.io/cs228-notes/): phần ghi chú về học với biến ẩn (learning with latent variables), trình bày EM.
