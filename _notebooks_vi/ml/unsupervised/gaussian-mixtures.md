---
title: Gaussian Mixture Models and EM
subtitle: "Mô hình hỗn hợp Gauss và thuật toán EM"
updated: 2027-01-01
order: 3
tags: [unsupervised, clustering, probabilistic]
aliases: [GMM, EM]
---

> **Vì sao quan trọng?** Gaussian Mixture Model (GMM, mô hình hỗn hợp Gauss) là một phiên bản k-means "mềm" và mang tính xác suất: mỗi điểm thuộc về mỗi cụm với một xác suất nào đó, và các cụm có thể có dạng thuôn dài. Việc khớp mô hình này dẫn ta đến thuật toán EM, khuôn mẫu để học mọi mô hình có biến ẩn, và đến ý tưởng evidence lower bound (ELBO) được dùng trong VAE và diffusion model.

**Cần biết trước:** [[Gaussian Distribution]] · [[Maximum Likelihood Estimation]] · [[Bayes' Theorem]] · [[k-Means Clustering]]<br>**Đọc tiếp:** [[Autoencoders and VAEs]] · [[Diffusion Models]]
{: .nb-path}

## Một câu chuyện sinh dữ liệu với nhãn ẩn {#a-generative-story-with-a-hidden-label}

k-means gán mỗi điểm cho đúng một cụm và giả định các cụm có dạng tròn. Các cụm trong thực tế thì chồng lấn lên nhau và có hình dạng khác nhau, và một điểm nằm giữa hai cụm nên được phép nói "70% thuộc cụm này, 30% thuộc cụm kia". **Gaussian Mixture Model** (GMM, mô hình hỗn hợp Gauss) làm được điều đó bằng cách kể một câu chuyện về cách mỗi điểm dữ liệu được sinh ra:

1. Chọn ngẫu nhiên một thành phần (component) $$z \in \{1, \dots, K\}$$ với các xác suất $$\pi_1, \dots, \pi_K$$ (gọi là các **trọng số trộn** (mixing weight), $$\pi_k \ge 0$$, $$\sum_k \pi_k = 1$$).
2. Rút $$x$$ từ [[Gaussian Distribution|phân phối Gauss]] của thành phần đó, $$x \sim \mathcal{N}(\mu_z, \Sigma_z)$$.

Nhãn $$z$$ là **ẩn** (latent): nó là một phần của câu chuyện nhưng ta không bao giờ quan sát được. Cộng theo mọi giá trị có thể của nhãn để loại nó ra, ta được mật độ của $$x$$,

$$
p(x) = \sum_{k=1}^{K} P(z = k)\, p(x \mid z = k) = \sum_{k=1}^{K} \pi_k\, \mathcal{N}(x \mid \mu_k, \Sigma_k),
$$

tức là một tổng có trọng số của $$K$$ "quả chuông" Gauss. Với đủ nhiều thành phần, một hỗn hợp có thể xấp xỉ gần như mọi mật độ trơn, nên GMM vừa dùng được để phân cụm, vừa dùng được để ước lượng mật độ. Các tham số là $$\theta = \{\pi_k, \mu_k, \Sigma_k\}_{k=1}^K$$.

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
<figcaption>Hình 1. 400 điểm rút từ 0.6·N(−1, 0.8²) + 0.4·N(2.5, 1.2²) (biểu đồ tần suất màu xám, vẽ dưới dạng mật độ) và GMM hai thành phần được khớp với chúng bằng EM (numpy, seed 3). Các đường nét đứt là các thành phần có trọng số π_k N(x ∣ μ_k, σ_k²); tổng của chúng (màu cam) là mật độ khớp được. EM tìm lại được các trọng số 0.61 và 0.39 cùng các kỳ vọng −0.90 và 2.74 mà không hề biết thành phần nào đã sinh ra điểm nào.</figcaption>
</figure>

Khi có nhiều hơn một chiều, mỗi thành phần còn có ma trận hiệp phương sai riêng, nên các quả chuông có thể bị kéo dài và nghiêng đi. Hình 2 cho thấy ba thành phần như vậy trong không gian 2 chiều cùng mật độ hỗn hợp có được khi cộng chúng lại: có nhiều đỉnh, và có một hình dạng mà không phân phối Gauss đơn lẻ nào có được.

<figure class="nb-fig">
<img src="/assets/img/notebook/gaussian-mixtures-2d-mixture.png" alt="Ba ô hình trên hình vuông đơn vị. (a) Đường đồng mức của ba phân phối Gauss hình elip nghiêng, màu đỏ, xanh lá và xanh dương, ghi trọng số trộn 0.5, 0.3 và 0.2. (b) Các đường đồng mức màu đỏ tươi của tổng có trọng số của chúng, một hình dạng bất thường duy nhất với hai đỉnh chính. (c) Cùng mật độ hỗn hợp đó vẽ thành một mặt cong 3 chiều với một đỉnh cao, một bờ vai thấp hơn và một đỉnh thứ ba nhỏ." width="660" loading="lazy">
<figcaption>Hình 2. Một hỗn hợp ba phân phối Gauss trong hai chiều. (a) Đường đồng mức của từng thành phần, ghi kèm trọng số trộn π_k của nó. (b) Đường đồng mức của mật độ hỗn hợp p(x). (c) Cùng mật độ đó vẽ thành một mặt cong: độ cao của các đỉnh phản ánh các trọng số trộn. Nếu che đi các màu ở (a), ta chỉ còn lại (b), và đó chính là hình ảnh của dữ liệu khi z bị ẩn.
<span class="nb-credit">Nguồn: Christopher M. Bishop (2006), <a href="https://www.microsoft.com/en-us/research/people/cmbishop/prml-book/">Pattern Recognition and Machine Learning</a>, Hình 2.23, qua <a href="https://ermongroup.github.io/cs228-notes/learning/latent/">CS228 notes</a>.</span></figcaption>
</figure>

## Vì sao ước lượng hợp lý cực đại lại khó ở đây {#why-maximum-likelihood-is-awkward-here}

[[Maximum Likelihood Estimation|Ước lượng hợp lý cực đại]] cực đại hóa

$$
\log p(x_1, \dots, x_n \mid \theta) = \sum_{i=1}^{n} \log \sum_{k=1}^{K} \pi_k\, \mathcal{N}(x_i \mid \mu_k, \Sigma_k) .
$$

Vấn đề nằm ở tổng bên trong hàm log. Với một phân phối Gauss duy nhất, hàm log triệt tiêu hàm mũ và nghiệm tối ưu là trung bình mẫu và hiệp phương sai mẫu, ở dạng đóng.

Còn ở đây, phép tính rơi vào một vòng luẩn quẩn. Để tìm $$\mu_k$$ tốt nhất, ta cần biết mỗi điểm thuộc về thành phần $$k$$ bao nhiêu phần. Nhưng tỉ lệ đó lại phụ thuộc vào $$\mu_k$$ và vào mọi tham số khác. Vì vậy không có nghiệm dạng đóng, và hàm mục tiêu có nhiều cực đại cục bộ.

Nhưng giả sử ta *biết* các nhãn $$z_i$$. Khi đó bài toán tách thành $$K$$ bài toán khớp một phân phối Gauss riêng rẽ: $$\pi_k$$ = tỉ lệ số điểm có nhãn $$k$$, $$\mu_k$$ và $$\Sigma_k$$ = trung bình và hiệp phương sai của các điểm đó. **Thuật toán EM** (expectation–maximization) tận dụng điều này: đoán nhãn một cách "mềm" từ các tham số hiện tại, khớp mô hình như thể những phỏng đoán đó là dữ liệu thật, rồi lặp lại.

## Thuật toán EM cho mô hình hỗn hợp Gauss {#the-em-algorithm-for-gaussian-mixtures}

**Bước E (expectation, kỳ vọng): tính các responsibility (mức độ "chịu trách nhiệm").** Với mỗi điểm và mỗi thành phần, tính xác suất hậu nghiệm rằng thành phần đó đã sinh ra điểm đó, theo [[Bayes' Theorem|định lý Bayes]]:

$$
r_{ik} = P(z_i = k \mid x_i, \theta) = \frac{\pi_k\, \mathcal{N}(x_i \mid \mu_k, \Sigma_k)}{\sum_{j=1}^{K} \pi_j\, \mathcal{N}(x_i \mid \mu_j, \Sigma_j)} .
$$

Tức là xác suất tiên nghiệm $$\pi_k$$ nhân với hàm hợp lý, rồi chuẩn hóa. Mỗi hàng $$(r_{i1}, \dots, r_{iK})$$ có tổng bằng 1: đó là một phép gán mềm. Mỗi giá trị cho biết thành phần đó "chịu trách nhiệm" bao nhiêu phần về điểm này.

**Bước M (maximization, cực đại hóa): khớp lại từng thành phần với dữ liệu có trọng số.** Đặt $$N_k = \sum_i r_{ik}$$ là số điểm hiệu dụng của thành phần $$k$$. Khi đó

$$
\pi_k = \frac{N_k}{n}, \qquad \mu_k = \frac{1}{N_k} \sum_{i} r_{ik}\, x_i, \qquad \Sigma_k = \frac{1}{N_k} \sum_{i} r_{ik}\, (x_i - \mu_k)(x_i - \mu_k)^\top .
$$

Đây đúng là các công thức cho trường hợp biết nhãn, chỉ khác là mỗi điểm được tính một phần vào mọi thành phần.

**Bước M từ đâu mà ra.** Nếu biết các nhãn, ta sẽ cực đại hóa log-hợp lý của cả điểm lẫn nhãn, gọi là log-hợp lý của *dữ liệu đầy đủ* (complete-data log-likelihood). Một điểm có nhãn $$k$$ sẽ góp vào đó $$\log \pi_k + \log \mathcal{N}(x_i \mid \mu_k, \Sigma_k)$$. Ta không biết nhãn, nên lấy trung bình trên các nhãn có thể có, với trọng số là các responsibility. Một điểm có responsibility 0.8 và 0.2 góp 0.8 lần số hạng của thành phần 1 và 0.2 lần số hạng của thành phần 2. Cộng trên mọi điểm, ta được log-hợp lý *kỳ vọng* của dữ liệu đầy đủ:

$$
Q(\theta) = \sum_i \sum_k r_{ik} \big( \log \pi_k + \log \mathcal{N}(x_i \mid \mu_k, \Sigma_k) \big) .
$$

Giờ hàm log nằm trực tiếp trên từng phân phối Gauss, nên bài toán tách rời ra được, và có thể giải riêng cho từng tham số. Với trung bình của thành phần, chỉ có $$\sum_i r_{ik} \log \mathcal{N}(x_i \mid \mu_k, \Sigma_k)$$ phụ thuộc vào $$\mu_k$$. Cho gradient của nó bằng 0:

$$
\sum_i r_{ik}\, \Sigma_k^{-1} (x_i - \mu_k) = 0 \quad\Rightarrow\quad \sum_i r_{ik}\, x_i = N_k\, \mu_k ,
$$

tức là trung bình có trọng số. Hiệp phương sai được suy ra theo cách tương tự, còn các trọng số trộn có được bằng cách cực đại hóa $$\sum_k N_k \log \pi_k$$ với ràng buộc $$\sum_k \pi_k = 1$$ bằng một [[Lagrange Multipliers|nhân tử Lagrange]], kết quả là $$\pi_k \propto N_k$$.

### Một vòng lặp EM trên bốn điểm {#one-em-iteration-on-four-points}

Bốn điểm một chiều $$x = (0, 1, 3, 4)$$, hai thành phần khởi đầu với $$\mu = (0, 3)$$, $$\sigma = (1, 1)$$, $$\pi = (0.5, 0.5)$$.

**Bước E cho điểm $$x = 1$$.** Các mật độ Gauss là $$\mathcal{N}(1 \mid 0, 1) = e^{-1/2}/\sqrt{2\pi} = 0.2420$$ và $$\mathcal{N}(1 \mid 3, 1) = e^{-2}/\sqrt{2\pi} = 0.0540$$. Nhân với xác suất tiên nghiệm: $$0.1210$$ và $$0.0270$$. Chuẩn hóa:

$$
r_{1} = \frac{0.1210}{0.1210 + 0.0270} = 0.818, \qquad r_{2} = 0.182 .
$$

Điểm này gần thành phần 1 hơn, nhưng không chắc chắn hoàn toàn là do thành phần 1 sinh ra. Tính tương tự cho cả bốn điểm, ta được responsibility của thành phần 1 là $$(0.989, 0.818, 0.011, 0.001)$$.

**Bước M.** $$N_1 = 0.989 + 0.818 + 0.011 + 0.001 = 1.818$$ và $$N_2 = 4 - N_1 = 2.182$$, nên $$\pi = (0.455, 0.545)$$. Các trung bình có trọng số:

$$
\mu_1 = \frac{0.818 \times 1 + 0.011 \times 3 + 0.001 \times 4}{1.818} \approx 0.47, \qquad \mu_2 \approx 3.28 .
$$

Thành phần 1 dịch về phía điểm 1, điểm mà giờ nó "sở hữu" phần lớn; thành phần 2 dịch về phía điểm 4. Các phương sai co lại còn $$0.289$$ và $$0.762$$. Log-hợp lý của bốn điểm tăng từ $$-7.22$$ lên $$-6.17$$.

## Vì sao EM không bao giờ làm giảm hàm hợp lý {#why-em-never-decreases-the-likelihood}

Mỗi vòng lặp EM thay đổi các nhãn phỏng đoán rồi thay đổi các tham số. Vì sao việc này không thể làm mô hình khớp kém đi?

Log-hợp lý khó cực đại hóa trực tiếp, nên EM làm việc với một hàm dễ hơn và không bao giờ nằm trên nó, tức một cận dưới $$\mathcal{F}(q, \theta)$$, trong đó $$q$$ là một phỏng đoán bất kỳ về các nhãn ẩn. Một vòng lặp làm như sau:

1. **Bước E.** Chọn $$q$$ sao cho cận dưới chạm vào log-hợp lý tại các tham số hiện tại. Trong ví dụ bốn điểm ở trên, cả hai đều bằng $$-7.22$$.
2. **Bước M.** Giữ nguyên $$q$$ và dịch các tham số để nâng cận dưới lên. Trong ví dụ, nó tăng lên $$-6.41$$.
3. Log-hợp lý tại các tham số mới không thể nằm dưới cận dưới, nên nó ít nhất là $$-6.41$$. Trong ví dụ, nó là $$-6.17$$.

Vậy log-hợp lý tăng ít nhất bằng mức tăng của cận dưới. Bước E tiếp theo nâng cận dưới lên để lại chạm vào nó, và quá trình lặp lại.

<details class="nb-more" markdown="1">
<summary markdown="span">Lập luận đầy đủ: cận dưới, hai bước và khoảng chênh KL</summary>

Xét một điểm dữ liệu $$x$$ (cuối cùng ta lấy tổng trên mọi điểm) và một phân phối $$q(z)$$ bất kỳ trên nhãn của nó. Nhân và chia cho $$q$$ bên trong tổng:

$$
\log p(x \mid \theta) = \log \sum_z q(z)\, \frac{p(x, z \mid \theta)}{q(z)} .
$$

Hàm log là hàm lõm, nên theo bất đẳng thức Jensen, log của một trung bình luôn lớn hơn hoặc bằng trung bình của các log:

$$
\log p(x \mid \theta) \ge \sum_z q(z) \log \frac{p(x, z \mid \theta)}{q(z)} =: \mathcal{F}(q, \theta) .
$$

$$\mathcal{F}$$ là **evidence lower bound** (ELBO, cận dưới của evidence); "evidence" ở đây là log-hợp lý của dữ liệu quan sát được. Cận này thấp hơn giá trị thật bao nhiêu? Viết $$p(x, z \mid \theta) = p(z \mid x, \theta)\, p(x \mid \theta)$$:

$$
\mathcal{F}(q, \theta) = \sum_z q(z) \log p(x \mid \theta) + \sum_z q(z) \log \frac{p(z \mid x, \theta)}{q(z)} = \log p(x \mid \theta) - \mathrm{KL}\big(q(z) \,\big\Vert\, p(z \mid x, \theta)\big) .
$$

Vậy khoảng chênh đúng bằng [[Cross-Entropy and KL Divergence|KL divergence]] từ $$q$$ tới phân phối hậu nghiệm thật của nhãn; đại lượng này không bao giờ âm, và chỉ bằng 0 khi $$q$$ trùng với phân phối hậu nghiệm đó. EM chính là coordinate ascent (lần lượt tối ưu theo từng nhóm biến) trên $$\mathcal{F}$$:

- **Bước E**: giữ cố định $$\theta^{\text{old}}$$, cực đại hóa $$\mathcal{F}$$ theo $$q$$: đặt $$q(z) = p(z \mid x, \theta^{\text{old}})$$, chính là các responsibility. KL trở thành 0, nên cận dưới chạm vào log-hợp lý: $$\mathcal{F}(q, \theta^{\text{old}}) = \log p(x \mid \theta^{\text{old}})$$.
- **Bước M**: giữ cố định $$q$$, cực đại hóa $$\mathcal{F}$$ theo $$\theta$$. Số hạng $$-\sum_z q \log q$$ không phụ thuộc vào $$\theta$$, nên việc này tương đương với cực đại hóa $$\sum_z q(z) \log p(x, z \mid \theta)$$, chính là $$Q(\theta)$$ ở trên.

Nối các bước lại:

$$
\log p(x \mid \theta^{\text{new}}) \ \ge\ \mathcal{F}(q, \theta^{\text{new}}) \ \ge\ \mathcal{F}(q, \theta^{\text{old}}) \ =\ \log p(x \mid \theta^{\text{old}}) .
$$

Bất đẳng thức thứ nhất là cận dưới, bất đẳng thức thứ hai là bước M, còn dấu bằng là bước E.

</details>

Hàm hợp lý không bao giờ giảm, và EM hội tụ về một điểm dừng (thường là một cực đại cục bộ). Trong lần chạy tạo ra Hình 1, log-hợp lý tăng từ $$-1019$$ ở vòng lặp đầu tiên lên $$-768$$, và mỗi vòng lặp đều làm nó tăng.

Cách làm này áp dụng được rất rộng: với bất kỳ mô hình nào có biến ẩn, hãy luân phiên giữa "tính phân phối hậu nghiệm của các biến ẩn" và "cực đại hóa log-hợp lý kỳ vọng của dữ liệu đầy đủ". Khi không tính được phân phối hậu nghiệm chính xác, ta giới hạn $$q$$ trong một họ phân phối đơn giản và cực đại hóa $$\mathcal{F}$$ theo cả hai: đó là variational inference (suy luận biến phân). Một VAE ([[Autoencoders and VAEs]]) cực đại hóa chính ELBO này, với $$q$$ do một encoder nơ-ron tạo ra, còn [[Diffusion Models]] được huấn luyện bằng một ELBO trên một chuỗi dài các ảnh nhiễu đóng vai trò biến ẩn.

## k-means là trường hợp giới hạn của EM {#k-means-as-a-limit-of-em}

Cố định mọi ma trận hiệp phương sai thành $$\Sigma_k = \varepsilon I$$ và các trọng số thành $$\pi_k = 1/K$$. Các responsibility trở thành

$$
r_{ik} = \frac{\exp\big(-\lVert x_i - \mu_k \rVert^2 / 2\varepsilon\big)}{\sum_j \exp\big(-\lVert x_i - \mu_j \rVert^2 / 2\varepsilon\big)} ,
$$

tức là [[Softmax]] của các bình phương khoảng cách (lấy dấu âm), với nhiệt độ $$2\varepsilon$$. Lấy một điểm cách tâm 1 một khoảng bằng 1 và cách tâm 2 một khoảng bằng 2, rồi cho $$\varepsilon$$ nhỏ dần:

| $$\varepsilon$$ | Responsibility của tâm 1 | Responsibility của tâm 2 |
| --- | --- | --- |
| 1 | 0.818 | 0.182 |
| 0.3 | 0.993 | 0.007 |
| 0.1 | 0.9999997 | 0.0000003 |

Tâm gần nhất chiếm trọn. Khi $$\varepsilon \to 0$$, softmax trở thành một argmax cứng: $$r_{ik} = 1$$ với tâm gần nhất và bằng 0 với các tâm khác. Trung bình ở bước M trở thành trung bình thông thường của các điểm được gán. Đó chính xác là [[k-Means Clustering|thuật toán Lloyd]] của k-means.

Vậy k-means là "EM cứng" cho một hỗn hợp các hình cầu nhỏ xíu có kích thước bằng nhau, điều này giải thích cả các giả định của nó (cụm tròn, kích thước tương tự nhau) lẫn lý do hàm mục tiêu của nó không bao giờ tăng.

## Trong thực tế {#in-practice}

- **Khởi tạo.** EM tìm ra một cực đại cục bộ, nên điểm xuất phát rất quan trọng. Một lựa chọn phổ biến là chạy k-means trước, dùng các cụm của nó làm các kỳ vọng, hiệp phương sai và trọng số ban đầu, rồi chạy lại vài lần với các khởi tạo khác nhau và giữ lại lần có hàm hợp lý cuối cùng tốt nhất.
- **Thành phần bị suy biến.** Nếu kỳ vọng của một thành phần rơi đúng vào một điểm duy nhất và phương sai của nó co dần về 0, mật độ tại điểm đó sẽ tiến ra vô cùng, kéo theo hàm hợp lý cũng vậy: bài toán ước lượng hợp lý cực đại không bị chặn. Các cài đặt thực tế cộng một hằng số nhỏ vào đường chéo của mỗi ma trận hiệp phương sai (hoặc dùng một phân phối tiên nghiệm, tức [[MAP Estimation]]) để tránh điều này.
- **Loại ma trận hiệp phương sai.** Một ma trận hiệp phương sai đầy đủ $$d \times d$$ cho mỗi thành phần có $$d(d+1)/2$$ tham số, quá nhiều khi số chiều cao. Ma trận đường chéo, ma trận cầu (bội của ma trận đơn vị) hoặc ma trận dùng chung giữa các thành phần ("tied") đánh đổi độ linh hoạt lấy sự ổn định.
- **Chọn K.** Hàm hợp lý luôn tăng theo $$K$$. Hãy dùng hàm hợp lý trên dữ liệu giữ lại ([[Train, Validation and Test Sets]]) hoặc một tiêu chí có phạt như Bayesian information criterion (BIC), $$\mathrm{BIC} = -2 \log \hat L + p \log n$$, với $$p$$ là số tham số tự do; chọn $$K$$ có BIC thấp nhất.
- **Tính toán số học.** Khi số chiều lớn, các mật độ Gauss bị tràn dưới về 0 trong số dấu phẩy động. Hãy tính bước E trong không gian log: $$\log r_{ik} = \log \pi_k + \log \mathcal{N}(x_i \mid \mu_k, \Sigma_k) - \operatorname{LSE}_j(\cdot)$$ với mẹo log-sum-exp trong bài [[Numerical Stability]].

Chi phí mỗi vòng lặp là $$O(nKd^2)$$ với ma trận hiệp phương sai đầy đủ (cộng thêm $$O(Kd^3)$$ để phân rã chúng): nhiều hơn k-means, nhưng đổi lại ta có phép gán mềm, các cụm thuôn dài và một mô hình xác suất đúng nghĩa có thể chấm điểm mức độ hợp lý của một điểm mới, rất hữu ích cho việc phát hiện bất thường (anomaly detection).

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Hai thành phần một chiều có $$\mu = (0, 4)$$ và $$\sigma = (1, 1)$$. Hãy tính các responsibility của điểm $$x = 2$$ khi $$\pi = (0.5, 0.5)$$, rồi khi $$\pi = (0.8, 0.2)$$.</summary>

Điểm này cách đều hai kỳ vọng, nên hai mật độ Gauss bằng nhau và triệt tiêu trong tỉ số. Khi đó các responsibility chỉ còn là các xác suất tiên nghiệm đã chuẩn hóa: $$(0.5, 0.5)$$ trong trường hợp đầu và $$(0.8, 0.2)$$ trong trường hợp sau.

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
