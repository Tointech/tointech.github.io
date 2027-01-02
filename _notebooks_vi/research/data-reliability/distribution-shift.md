---
title: Distribution Shift
subtitle: "Dịch chuyển phân phối"
updated: 2027-01-02
order: 3
tags: [data-reliability, robustness]
aliases: [Domain Shift, Covariate Shift, Domain Generalization]
---
> **Vì sao quan trọng?** Mọi bảo đảm về sai số test đều giả định dữ liệu test đến từ cùng phân phối với dữ liệu huấn luyện. Khi triển khai, giả định đó bị phá vỡ liên tục: một máy ảnh mới với màu sắc và ánh sáng khác, một nhóm người dùng mới, văn bản của một năm mới. Lấy AUC làm ví dụ, trong đó 0.5 là đoán bừa và 1 là hoàn hảo. Một mô hình đạt AUC 0.95 trên tập test từ cùng nguồn có thể tụt xuống 0.75 ở nơi khác, và điểm test không hề cảnh báo bạn, vì nó được đo trên loại dữ liệu cũ. Biết mình đang gặp loại dịch chuyển nào sẽ cho bạn biết cái gì sửa được, cái gì phát hiện được, và làm sao để đánh giá một cách trung thực.

**Cần biết trước:** [[Data Quality]] · [[Train, Validation and Test Sets]] · [[Bayes' Theorem]]<br>**Đọc tiếp:** [[Calibration and Uncertainty]] · [[Interpretability]]
{: .nb-path}

## Một mô hình chạy tốt ở địa điểm A {#a-model-that-worked-at-site-a}

Giả sử bạn huấn luyện một bộ phân loại cho biết một bức ảnh từ bẫy ảnh (camera trap) chụp động vật hoang dã có chứa con vật nào hay chỉ là khung hình trống. Bạn dùng 20,000 ảnh từ các máy ảnh ở địa điểm A và giữ ảnh của một số máy chỉ để test. Trên các ảnh này, AUC là 0.95, nghĩa là một ảnh có động vật ngẫu nhiên có điểm cao hơn một ảnh trống ngẫu nhiên trong 95% số lần. Sau đó bạn dùng mô hình ở địa điểm B, nơi có ba điều khác:

- Máy ảnh thuộc một mẫu khác, ảnh ban đêm ngả xanh lá hơn và nhiễu hơn.
- Chúng đặt gần đám cỏ. Bẫy ảnh chụp khi có thứ gì đó chuyển động, mà ở đây gió làm cỏ lay, nên số khung hình trống nhiều hơn hẳn.
- Người gán nhãn tính một khung hình chỉ thấy cái đuôi là "có động vật". Người gán nhãn ở địa điểm A thì không.

Mỗi điều trên đòi hỏi một cách ứng phó khác. Để phân biệt chúng, ta viết $$x$$ cho một bức ảnh và $$y$$ cho nhãn của nó, $$p(x, y)$$ cho xác suất gặp bức ảnh này với nhãn này trong dữ liệu huấn luyện, và $$q(x, y)$$ cho xác suất tương ứng lúc triển khai, khi mô hình được dùng thật. Gọi $$f(x)$$ là dự đoán của mô hình và $$\ell(f(x), y)$$ là loss của nó trên một mẫu. Điều ta quan tâm là loss trung bình lúc triển khai, gọi là **rủi ro** (risk):

$$
R_q(f) = \mathbb{E}_{(x, y) \sim q}\big[\ell(f(x), y)\big],
$$

trong đó $$\mathbb{E}_{(x, y) \sim q}$$ nghĩa là trung bình trên các mẫu rút từ $$q$$. Nhưng dữ liệu có nhãn của ta đến từ $$p$$, nên thứ ta đo trực tiếp được là trung bình trên $$p$$.

## Ba loại dịch chuyển {#three-kinds-of-shift}

Xác suất của một bức ảnh cùng với nhãn của nó có thể tách thành tích theo hai cách, $$p(x, y) = p(x)\, p(y \mid x) = p(y)\, p(x \mid y)$$. Bốn thừa số là:

- $$p(x)$$: những đầu vào như thế này xuất hiện thường xuyên đến đâu;
- $$p(y \mid x)$$: một đầu vào nhận nhãn nào;
- $$p(y)$$: mỗi lớp phổ biến đến đâu;
- $$p(x \mid y)$$: các đầu vào của một lớp trông như thế nào.

Mỗi loại dịch chuyển cho biết thừa số nào thay đổi và thừa số nào giữ nguyên.

Ba loại chính, giả định của từng loại và một ví dụ từ bẫy ảnh:

| dịch chuyển | thứ thay đổi | thứ giữ nguyên | ví dụ ở địa điểm B |
|---|---|---|---|
| covariate | $$p(x)$$ | $$p(y \mid x)$$ | màu, nhiễu và ánh sáng của máy ảnh |
| nhãn (tiên nghiệm) | $$p(y)$$ | $$p(x \mid y)$$ | nhiều khung hình trống hơn: động vật hiếm hơn |
| khái niệm (concept) | $$p(y \mid x)$$ | (nói chung không có gì) | hướng dẫn gán nhãn khác |

Covariate shift nói rằng *ý nghĩa* của một đầu vào không đổi: ảnh một con hươu thì ở cả hai địa điểm đều là ảnh có động vật, chỉ có điều các đầu vào trông khác đi hoặc xuất hiện với tần suất khác. Label shift nói rằng các lớp trông vẫn như cũ nhưng tỉ lệ của chúng thay đổi: con vật vẫn trông như con vật, chỉ là ít hơn. Concept shift là trường hợp khó: chính quy tắc gán nhãn thay đổi, và bạn không thể thấy điều này từ những ảnh không có nhãn, vì bản thân các ảnh không thay đổi. Dịch chuyển thực tế là hỗn hợp của cả ba. Các loại thuần túy vẫn có ích, vì mỗi loại cho phép một cách sửa khác nhau, được trình bày ở dưới. Nơi dữ liệu huấn luyện đến từ đó gọi là miền **nguồn** (source), nơi mô hình được dùng gọi là miền **đích** (target).

## Sửa covariate shift bằng importance weighting {#correcting-covariate-shift-by-importance-weighting}

### Đẳng thức {#the-identity}

**Một ví dụ.** Một mô hình bẫy ảnh sai ở 5% ảnh ban ngày và 30% ảnh ban đêm. Địa điểm A chủ yếu chụp ảnh ban ngày, địa điểm mới chủ yếu chụp ảnh ban đêm:

| ảnh | tỉ lệ ở địa điểm A | tỉ lệ ở địa điểm mới | trọng số | tỉ lệ sai |
|---|---|---|---|---|
| ngày | 0.8 | 0.4 | $$0.4/0.8 = 0.5$$ | 5% |
| đêm | 0.2 | 0.6 | $$0.6/0.2 = 3$$ | 30% |

Ở địa điểm A, tỉ lệ sai là $$0.8 \cdot 0.05 + 0.2 \cdot 0.30 = 10\%$$. Ở địa điểm mới, nó sẽ là $$0.4 \cdot 0.05 + 0.6 \cdot 0.30 = 20\%$$.

Bạn có thể tìm ra con số 20% đó mà không cần nhãn nào từ địa điểm mới. Lấy các ảnh có nhãn của địa điểm A, tính mỗi ảnh ngày bằng một nửa và mỗi ảnh đêm bằng ba:

$$
0.8 \cdot 0.5 \cdot 0.05 + 0.2 \cdot 3 \cdot 0.30 = 0.20 .
$$

Cách này đúng vì chỉ có tỉ lệ pha trộn giữa các loại ảnh thay đổi. Một ảnh ban đêm khó như nhau ở cả hai địa điểm.

**Tổng quát.** Trọng số của một đầu vào là xác suất của nó lúc triển khai chia cho xác suất của nó lúc huấn luyện. Nếu $$p(y \mid x) = q(y \mid x)$$, rủi ro lúc triển khai có thể viết lại thành một trung bình trên phân phối huấn luyện. Bắt đầu từ định nghĩa, nhân rồi chia cho $$p(x)$$:

$$
R_q(f) = \int q(x)\, \mathbb{E}_{y \sim q(y \mid x)}\big[\ell(f(x), y)\big]\, dx
$$

$$
= \int p(x)\, \frac{q(x)}{p(x)}\, \mathbb{E}_{y \sim p(y \mid x)}\big[\ell(f(x), y)\big]\, dx
$$

$$
= \mathbb{E}_{(x, y) \sim p}\big[w(x)\, \ell(f(x), y)\big], \qquad w(x) = \frac{q(x)}{p(x)}.
$$

Dòng thứ nhất lấy trung bình loss trên mọi đầu vào $$x$$ và, ở bên trong, trên các nhãn của mỗi đầu vào. Dòng thứ hai nhân rồi chia cho $$p(x)$$ và thay $$q(y \mid x)$$ bằng $$p(y \mid x)$$, điều mà covariate shift cho phép. Dòng thứ ba đọc kết quả như một trung bình trên phân phối huấn luyện. Vậy nếu bạn nhân loss của mỗi mẫu huấn luyện với **importance weight** (trọng số quan trọng) $$w(x)$$ của nó, giá trị trung bình sẽ ước lượng rủi ro lúc triển khai, và tính trung bình thì ước lượng này đúng (không chệch). Huấn luyện trên loss có trọng số này làm mô hình khớp với dữ liệu lúc triển khai thay vì dữ liệu huấn luyện. Đây cũng là mẹo importance sampling trong [[Sampling and Monte Carlo|Monte Carlo]]. Nó chỉ dùng được nếu mọi loại đầu vào lúc triển khai cũng có trong dữ liệu huấn luyện ($$p(x) > 0$$ ở mọi nơi mà $$q(x) > 0$$). Nếu địa điểm A hoàn toàn không có ảnh ban đêm, không trọng số nào dạy được mô hình về chúng.

### Trọng số làm giảm số mẫu hiệu dụng {#weights-cost-samples}

Đánh trọng số cho kết quả đúng tính trung bình, nhưng ước lượng có thể rất nhiễu, vì một vài mẫu có trọng số lớn quyết định kết quả. Lấy 1,000 ảnh từ địa điểm A trong ví dụ trên: 800 ảnh ngày có trọng số 0.5 và 200 ảnh đêm có trọng số 3. Ảnh đêm chỉ là một phần năm dữ liệu, nhưng chúng chiếm $$200 \cdot 3 = 600$$ trong tổng trọng số. Ảnh ngày chỉ chiếm $$800 \cdot 0.5 = 400$$.

Một thước đo chuẩn cho phần bị mất là **cỡ mẫu hiệu dụng (effective sample size)**. Nó cho biết đại khái bao nhiêu mẫu có trọng số bằng nhau thì cho một ước lượng chính xác ngang như vậy. Với $$w_i$$ là trọng số của mẫu thứ $$i$$, nó bằng

$$
n_{\text{eff}} = \frac{\big(\sum_i w_i\big)^2}{\sum_i w_i^2} .
$$

Nếu mọi trọng số bằng nhau, đây chính là số mẫu. Ở đây tổng các trọng số là $$600 + 400 = 1{,}000$$ và tổng bình phương của chúng là $$800 \cdot 0.25 + 200 \cdot 9 = 2{,}000$$, nên $$n_{\text{eff}} = 1{,}000^2 / 2{,}000 = 500$$. Vậy 1,000 bức ảnh chỉ có giá trị bằng khoảng 500.

**Nó tệ đi nhanh đến mức nào.** Với $$n$$ mẫu rút từ $$p$$, các tổng xấp xỉ $$n$$ lần giá trị trung bình, và trọng số trung bình là $$\mathbb{E}_p[w] = \int p\, (q / p) = \int q = 1$$, vì các xác suất trong $$q$$ có tổng bằng 1. Vậy

$$
n_{\text{eff}} \approx n\, \frac{\big(\mathbb{E}_p[w]\big)^2}{\mathbb{E}_p[w^2]} = \frac{n}{\mathbb{E}_p[w^2]} .
$$

$$\mathbb{E}_p[w^2]$$ lớn đến đâu? Lấy các đầu vào chỉ là một con số, chẳng hạn độ sáng của một bức ảnh. Lúc huấn luyện, chúng tuân theo $$p = \mathcal{N}(0, 1)$$, đường cong hình chuông có trung bình 0 và độ lệch chuẩn 1. Lúc triển khai, chúng tuân theo $$q = \mathcal{N}(\mu, 1)$$, cùng đường cong đó nhưng dời đi $$\mu$$. Tỉ số giữa hai mật độ [[Gaussian Distribution|Gauss]] là

$$
w(x) = \frac{e^{-(x - \mu)^2 / 2}}{e^{-x^2 / 2}} = e^{\mu x - \mu^2 / 2}.
$$

Bình phương của nó là $$w(x)^2 = e^{-\mu^2} e^{2 \mu x}$$. Với $$x$$ rút từ $$\mathcal{N}(0, 1)$$, có một công thức đã biết là $$\mathbb{E}[e^{t x}] = e^{t^2 / 2}$$. Với $$t = 2\mu$$, ta được

$$
\mathbb{E}_p[w^2] = e^{-\mu^2}\, \mathbb{E}_p\big[e^{2 \mu x}\big] = e^{-\mu^2} e^{2 \mu^2} = e^{\mu^2}.
$$

Vậy $$n_{\text{eff}} \approx n\, e^{-\mu^2}$$. Dịch chuyển một độ lệch chuẩn ($$\mu = 1$$) thì giữ được $$e^{-1} = 37\%$$ dữ liệu. Dịch chuyển hai độ lệch chuẩn chỉ giữ được $$e^{-4} = 1.8\%$$, vì vài điểm huấn luyện nằm rất xa về một phía gánh gần như toàn bộ trọng số.

Với đầu vào có nhiều thành phần thì còn tệ hơn, vì các phần mất mát nhân lên với nhau. Nếu mỗi thành phần trong 10 thành phần độc lập chỉ dịch chuyển nửa độ lệch chuẩn, mỗi thành phần giữ được $$e^{-0.25} = 78\%$$, và tất cả cùng nhau giữ được $$0.78^{10} = 8\%$$. Vì vậy trong thực tế, các trọng số lớn nhất bị cắt ở một mức tối đa (clip), hoặc mọi trọng số được làm cho đều nhau hơn bằng cách dùng $$w^{\lambda}$$ với $$0 < \lambda < 1$$. Khi đó ước lượng hơi sai tính trung bình, nhưng dao động ít hơn nhiều.

<figure class="nb-fig">
<svg viewBox="0 0 500 280" width="500" role="img" aria-label="Mật độ huấn luyện N(0,1), mật độ test N(1,1), và trọng số quan trọng w(x)=exp(x-0.5)">
<line class="ax" x1="50" y1="240" x2="450" y2="240"/>
<text class="ts tc" x="75.0" y="256">-3</text>
<text class="ts tc" x="125.0" y="256">-2</text>
<text class="ts tc" x="175.0" y="256">-1</text>
<text class="ts tc" x="225.0" y="256">0</text>
<text class="ts tc" x="275.0" y="256">1</text>
<text class="ts tc" x="325.0" y="256">2</text>
<text class="ts tc" x="375.0" y="256">3</text>
<text class="ts tc" x="425.0" y="256">4</text>
<text class="t tc" x="250.0" y="274">x</text>
<path class="c1 thick" d="M50.0,239.6 L52.5,239.5 L55.0,239.4 L57.5,239.3 L60.0,239.2 L62.5,239.1 L65.0,238.9 L67.5,238.7 L70.0,238.5 L72.5,238.2 L75.0,237.9 L77.5,237.6 L80.0,237.2 L82.5,236.8 L85.0,236.3 L87.5,235.8 L90.0,235.1 L92.5,234.4 L95.0,233.7 L97.5,232.8 L100.0,231.8 L102.5,230.7 L105.0,229.5 L107.5,228.2 L110.0,226.8 L112.5,225.2 L115.0,223.4 L117.5,221.5 L120.0,219.5 L122.5,217.2 L125.0,214.8 L127.5,212.2 L130.0,209.4 L132.5,206.4 L135.0,203.2 L137.5,199.7 L140.0,196.1 L142.5,192.3 L145.0,188.2 L147.5,184.0 L150.0,179.6 L152.5,174.9 L155.0,170.1 L157.5,165.2 L160.0,160.0 L162.5,154.8 L165.0,149.4 L167.5,143.9 L170.0,138.3 L172.5,132.7 L175.0,127.1 L177.5,121.4 L180.0,115.8 L182.5,110.3 L185.0,104.8 L187.5,99.5 L190.0,94.3 L192.5,89.3 L195.0,84.5 L197.5,80.0 L200.0,75.7 L202.5,71.8 L205.0,68.1 L207.5,64.9 L210.0,62.0 L212.5,59.6 L215.0,57.5 L217.5,55.9 L220.0,54.8 L222.5,54.1 L225.0,53.8 L227.5,54.1 L230.0,54.8 L232.5,55.9 L235.0,57.5 L237.5,59.6 L240.0,62.0 L242.5,64.9 L245.0,68.1 L247.5,71.8 L250.0,75.7 L252.5,80.0 L255.0,84.5 L257.5,89.3 L260.0,94.3 L262.5,99.5 L265.0,104.8 L267.5,110.3 L270.0,115.8 L272.5,121.4 L275.0,127.1 L277.5,132.7 L280.0,138.3 L282.5,143.9 L285.0,149.4 L287.5,154.8 L290.0,160.0 L292.5,165.2 L295.0,170.1 L297.5,174.9 L300.0,179.6 L302.5,184.0 L305.0,188.2 L307.5,192.3 L310.0,196.1 L312.5,199.7 L315.0,203.2 L317.5,206.4 L320.0,209.4 L322.5,212.2 L325.0,214.8 L327.5,217.2 L330.0,219.5 L332.5,221.5 L335.0,223.4 L337.5,225.2 L340.0,226.8 L342.5,228.2 L345.0,229.5 L347.5,230.7 L350.0,231.8 L352.5,232.8 L355.0,233.7 L357.5,234.4 L360.0,235.1 L362.5,235.8 L365.0,236.3 L367.5,236.8 L370.0,237.2 L372.5,237.6 L375.0,237.9 L377.5,238.2 L380.0,238.5 L382.5,238.7 L385.0,238.9 L387.5,239.1 L390.0,239.2 L392.5,239.3 L395.0,239.4 L397.5,239.5 L400.0,239.6 L402.5,239.7 L405.0,239.7 L407.5,239.8 L410.0,239.8 L412.5,239.8 L415.0,239.9 L417.5,239.9 L420.0,239.9 L422.5,239.9 L425.0,239.9 L427.5,239.9 L430.0,240.0 L432.5,240.0 L435.0,240.0 L437.5,240.0 L440.0,240.0 L442.5,240.0 L445.0,240.0 L447.5,240.0 L450.0,240.0"/>
<path class="c2 thick" d="M50.0,240.0 L52.5,240.0 L55.0,240.0 L57.5,240.0 L60.0,240.0 L62.5,240.0 L65.0,240.0 L67.5,240.0 L70.0,240.0 L72.5,239.9 L75.0,239.9 L77.5,239.9 L80.0,239.9 L82.5,239.9 L85.0,239.9 L87.5,239.8 L90.0,239.8 L92.5,239.8 L95.0,239.7 L97.5,239.7 L100.0,239.6 L102.5,239.5 L105.0,239.4 L107.5,239.3 L110.0,239.2 L112.5,239.1 L115.0,238.9 L117.5,238.7 L120.0,238.5 L122.5,238.2 L125.0,237.9 L127.5,237.6 L130.0,237.2 L132.5,236.8 L135.0,236.3 L137.5,235.8 L140.0,235.1 L142.5,234.4 L145.0,233.7 L147.5,232.8 L150.0,231.8 L152.5,230.7 L155.0,229.5 L157.5,228.2 L160.0,226.8 L162.5,225.2 L165.0,223.4 L167.5,221.5 L170.0,219.5 L172.5,217.2 L175.0,214.8 L177.5,212.2 L180.0,209.4 L182.5,206.4 L185.0,203.2 L187.5,199.7 L190.0,196.1 L192.5,192.3 L195.0,188.2 L197.5,184.0 L200.0,179.6 L202.5,174.9 L205.0,170.1 L207.5,165.2 L210.0,160.0 L212.5,154.8 L215.0,149.4 L217.5,143.9 L220.0,138.3 L222.5,132.7 L225.0,127.1 L227.5,121.4 L230.0,115.8 L232.5,110.3 L235.0,104.8 L237.5,99.5 L240.0,94.3 L242.5,89.3 L245.0,84.5 L247.5,80.0 L250.0,75.7 L252.5,71.8 L255.0,68.1 L257.5,64.9 L260.0,62.0 L262.5,59.6 L265.0,57.5 L267.5,55.9 L270.0,54.8 L272.5,54.1 L275.0,53.8 L277.5,54.1 L280.0,54.8 L282.5,55.9 L285.0,57.5 L287.5,59.6 L290.0,62.0 L292.5,64.9 L295.0,68.1 L297.5,71.8 L300.0,75.7 L302.5,80.0 L305.0,84.5 L307.5,89.3 L310.0,94.3 L312.5,99.5 L315.0,104.8 L317.5,110.3 L320.0,115.8 L322.5,121.4 L325.0,127.1 L327.5,132.7 L330.0,138.3 L332.5,143.9 L335.0,149.4 L337.5,154.8 L340.0,160.0 L342.5,165.2 L345.0,170.1 L347.5,174.9 L350.0,179.6 L352.5,184.0 L355.0,188.2 L357.5,192.3 L360.0,196.1 L362.5,199.7 L365.0,203.2 L367.5,206.4 L370.0,209.4 L372.5,212.2 L375.0,214.8 L377.5,217.2 L380.0,219.5 L382.5,221.5 L385.0,223.4 L387.5,225.2 L390.0,226.8 L392.5,228.2 L395.0,229.5 L397.5,230.7 L400.0,231.8 L402.5,232.8 L405.0,233.7 L407.5,234.4 L410.0,235.1 L412.5,235.8 L415.0,236.3 L417.5,236.8 L420.0,237.2 L422.5,237.6 L425.0,237.9 L427.5,238.2 L430.0,238.5 L432.5,238.7 L435.0,238.9 L437.5,239.1 L440.0,239.2 L442.5,239.3 L445.0,239.4 L447.5,239.5 L450.0,239.6"/>
<path class="c3 thick dash" d="M50.0,239.4 L52.5,239.3 L55.0,239.3 L57.5,239.3 L60.0,239.2 L62.5,239.2 L65.0,239.1 L67.5,239.1 L70.0,239.0 L72.5,239.0 L75.0,238.9 L77.5,238.9 L80.0,238.8 L82.5,238.8 L85.0,238.7 L87.5,238.6 L90.0,238.6 L92.5,238.5 L95.0,238.4 L97.5,238.3 L100.0,238.3 L102.5,238.2 L105.0,238.1 L107.5,238.0 L110.0,237.9 L112.5,237.8 L115.0,237.6 L117.5,237.5 L120.0,237.4 L122.5,237.3 L125.0,237.1 L127.5,237.0 L130.0,236.8 L132.5,236.7 L135.0,236.5 L137.5,236.3 L140.0,236.1 L142.5,235.9 L145.0,235.7 L147.5,235.5 L150.0,235.3 L152.5,235.0 L155.0,234.8 L157.5,234.5 L160.0,234.2 L162.5,233.9 L165.0,233.6 L167.5,233.3 L170.0,232.9 L172.5,232.6 L175.0,232.2 L177.5,231.8 L180.0,231.4 L182.5,230.9 L185.0,230.5 L187.5,230.0 L190.0,229.5 L192.5,228.9 L195.0,228.3 L197.5,227.8 L200.0,227.1 L202.5,226.5 L205.0,225.8 L207.5,225.0 L210.0,224.3 L212.5,223.5 L215.0,222.6 L217.5,221.7 L220.0,220.8 L222.5,219.8 L225.0,218.8 L227.5,217.7 L230.0,216.5 L232.5,215.3 L235.0,214.1 L237.5,212.7 L240.0,211.3 L242.5,209.9 L245.0,208.3 L247.5,206.7 L250.0,205.0 L252.5,203.2 L255.0,201.3 L257.5,199.3 L260.0,197.3 L262.5,195.1 L265.0,192.8 L267.5,190.3 L270.0,187.8 L272.5,185.1 L275.0,182.3 L277.5,179.3 L280.0,176.2 L282.5,173.0 L285.0,169.5 L287.5,165.9 L290.0,162.1 L292.5,158.1 L295.0,153.9 L297.5,149.5 L300.0,144.9 L302.5,140.0 L305.0,134.9 L307.5,129.5 L310.0,123.8 L312.5,117.8 L315.0,111.6 L317.5,105.0 L320.0,98.1 L322.5,90.8 L325.0,83.1 L327.5,75.1 L330.0,66.6 L332.5,57.8 L335.0,48.4 L337.5,38.6 L340.0,28.3"/>
<line class="ax" x1="450" y1="240" x2="450" y2="30"/>
<text class="ts" x="455" y="244.0">0</text>
<text class="ts" x="455" y="174.0">2</text>
<text class="ts" x="455" y="104.0">4</text>
<text class="ts" x="455" y="34.0">6</text>
<line class="grid" x1="50" y1="205.0" x2="450" y2="205.0"/>
<text class="t" x="80.0" y="100.0">huấn luyện p(x)</text>
<text class="t" x="350.0" y="146.7">test q(x)</text>
<text class="t" x="270.0" y="44.0">w(x) = q/p (trục phải)</text>
<text class="ts" x="55.0" y="201.0">w = 1</text>
</svg>
<figcaption>Hình 1. Dữ liệu huấn luyện từ N(0, 1), dữ liệu triển khai từ N(1, 1). Đây là công thức ở trên với μ = 1, nên trọng số quan trọng là w(x) = exp(x − 0.5). Nó tăng theo hàm mũ về bên phải, nơi có ít điểm huấn luyện. Vì vậy vài điểm ít ỏi này quyết định phần lớn loss có trọng số, và cỡ mẫu hiệu dụng là n/e ≈ 0.37n.</figcaption>
</figure>

### Ước lượng trọng số bằng một bộ phân loại miền {#estimating-the-weights-with-a-domain-classifier}

Ta không bao giờ biết $$p(x)$$ và $$q(x)$$, và không phương pháp nào ước lượng đáng tin được xác suất của cả một bức ảnh gồm hàng triệu giá trị pixel từ vài nghìn mẫu. Nhưng trọng số chỉ cần tỉ số của chúng, và một bộ phân loại ước lượng được tỉ số đó.

Trộn 1,000 ảnh huấn luyện với 1,000 ảnh chưa gán nhãn từ địa điểm mới, rồi huấn luyện một bộ phân loại để nói một ảnh đến từ địa điểm nào. Giả sử nó cho ra 0.75 với một loại ảnh nào đó: cứ bốn ảnh loại này thì ba ảnh đến từ địa điểm mới. Khi đó loại ảnh này phổ biến gấp $$0.75 / 0.25 = 3$$ lần ở địa điểm mới, và 3 chính là trọng số chúng cần. Dữ liệu huấn luyện và dữ liệu mới còn được gọi là hai **miền** (domain), và bộ phân loại này là **bộ phân loại miền**.

**Tổng quát**, gộp $$n_p$$ đầu vào huấn luyện (nhãn $$d = 0$$) với $$n_q$$ đầu vào triển khai chưa gán nhãn ($$d = 1$$), rồi huấn luyện một bộ phân loại có đầu ra $$c(x)$$ ước lượng $$P(d = 1 \mid x)$$, tức xác suất để $$x$$ là một đầu vào lúc triển khai (ở trên là 0.75). Theo [[Bayes' Theorem]], tỉ số của hai đầu ra bằng tỉ số giữa số đầu vào loại này mà mỗi bên góp vào:

$$
\frac{c(x)}{1 - c(x)} = \frac{n_q\, q(x)}{n_p\, p(x)} \quad\Longrightarrow\quad w(x) = \frac{n_p}{n_q} \cdot \frac{c(x)}{1 - c(x)} .
$$

Muốn cách này chạy được, bộ phân loại phải được hiệu chuẩn: con số 0.75 của nó phải thật sự nghĩa là ba trên bốn ([[Calibration and Uncertainty]]). Nó thường được huấn luyện trên các vector mà một lớp gần cuối của mô hình chính tính ra cho mỗi ảnh (các **đặc trưng**, feature), chứ không phải trên pixel.

## Sửa label shift {#correcting-label-shift}

Dưới label shift, $$p(x \mid y)$$ cố định và chỉ có tỉ lệ các lớp thay đổi, từ $$\pi_p(y)$$ ở miền nguồn sang $$\pi_q(y)$$ ở miền đích. Con vật trông vẫn như cũ, chỉ là hiếm hơn. Nếu biết tỉ lệ mới, cách sửa chính là phép hiệu chỉnh tiên nghiệm đã suy ra trong [[Data Quality]]: nhân mỗi xác suất dự đoán với $$\pi_q(y) / \pi_p(y)$$ rồi chia cho tổng để chúng lại có tổng bằng 1. Không cần huấn luyện lại, nhưng các xác suất phải đúng trên miền nguồn: trong các ảnh được cho 0.7 ở đó, 70% phải thật sự có động vật.

Nếu không biết, ta có thể ước lượng chúng từ dữ liệu triển khai chưa gán nhãn và chính các tỉ lệ lỗi của mô hình. Cách này gọi là **black-box shift estimation** (Lipton và cộng sự, 2018).

**Một ví dụ.** Trên dữ liệu validation có nhãn của miền nguồn, mô hình nói "có động vật" (gắn cờ) với 80% khung hình có động vật và 10% khung hình trống. Trên 1,000 ảnh ở miền đích, nó gắn cờ 24%. Tỉ lệ $$\pi$$ ảnh thật sự có động vật là bao nhiêu? Nó không nhất thiết là 24%, vì một số ảnh bị gắn cờ là ảnh trống, và một số động vật bị bỏ sót. Các cờ đến từ hai nhóm, 80% số ảnh có động vật (tỉ lệ $$\pi$$) và 10% số ảnh trống (tỉ lệ $$1 - \pi$$). Gom các số hạng có $$\pi$$ lại, vế trái có $$0.8 - 0.1 = 0.7$$ và vế phải có $$0.24 - 0.1 = 0.14$$:

$$
0.8\, \pi + 0.1\, (1 - \pi) = 0.24
$$

$$
0.7\, \pi = 0.14 \quad\Longrightarrow\quad \pi = 0.2 .
$$

Kiểm tra lại bằng cách đếm: 200 ảnh có động vật và 160 ảnh trong đó bị gắn cờ, 800 ảnh trống và 80 ảnh trong đó bị gắn cờ, tổng cộng 240 cờ.

Giờ có thể hiệu chỉnh các dự đoán như đã mô tả ở trên. Giả sử một nửa số ảnh ở miền nguồn có động vật. Khi đó các hệ số $$\pi_q(y) / \pi_p(y)$$ là $$0.2 / 0.5 = 0.4$$ cho "có động vật" và $$0.8 / 0.5 = 1.6$$ cho "trống".

**Tổng quát.** Ta dùng lại được con số 80% và 10% ở miền đích vì $$p(x \mid y)$$ cố định dưới label shift. Đầu vào như nhau thì nhận dự đoán như nhau, nên $$C(\hat y \mid y)$$, tức tỉ lệ các đầu vào thuộc lớp thật $$y$$ được mô hình dự đoán là $$\hat y$$, cũng cố định. Trong ví dụ, $$C(\text{animal} \mid \text{animal}) = 0.8$$ và $$C(\text{animal} \mid \text{empty}) = 0.1$$, với "animal" là có động vật và "empty" là trống. Bảng gồm mọi tỉ lệ này là **ma trận nhầm lẫn** của mô hình, đo trên dữ liệu validation của miền nguồn. Khi đó tỉ lệ của mỗi dự đoán trên miền đích là

$$
q(\hat y) = \sum_y C(\hat y \mid y)\, \pi_q(y),
$$

chính là phương trình trong ví dụ, viết cho số lớp bất kỳ. Mỗi lớp cho một phương trình như vậy, và các ẩn là các tỉ lệ $$\pi_q(y)$$.

Ước lượng $$\pi$$ theo cách này không cần xác suất đã hiệu chuẩn, nhưng có hai điều kiện. Mọi lớp xuất hiện ở miền đích cũng phải có ở miền nguồn, và hệ phương trình phải có đúng một nghiệm (ma trận nhầm lẫn phải khả nghịch). Một mô hình gắn cờ cả hai lớp với tỉ lệ như nhau không cho biết gì về $$\pi$$. Phép chia cho 0.7 còn làm sai số lớn hơn. Con số 24% được đo trên 1,000 ảnh, nên sai số chuẩn của nó là $$\sqrt{0.24 \cdot 0.76 / 1{,}000} = 1.35$$ điểm phần trăm. Với $$\pi$$, nó thành $$1.35 / 0.7 = 1.9$$ điểm, mà 80% và 10% cũng chỉ là ước lượng.

## Phát hiện dịch chuyển {#detecting-shift}

Không phải lúc nào bạn cũng sửa được dịch chuyển, nhưng thường thì bạn nhận ra được nó. Phát hiện dịch chuyển là một **kiểm định hai mẫu (two-sample test)**: đầu vào huấn luyện và đầu vào mới có được rút từ cùng một phân phối không?

- **Kiểm định hai mẫu bằng bộ phân loại.** Huấn luyện bộ phân loại miền ở trên, tức bộ phân biệt đầu vào huấn luyện với đầu vào mới, rồi đo AUC của nó trên những đầu vào không dùng để huấn luyện nó. AUC gần 0.5 nghĩa là nó chỉ đoán bừa, tức không thấy dịch chuyển nào trong các đặc trưng này. AUC 0.99 nghĩa là hai miền tách nhau gần như hoàn hảo. Để biết *cái gì* đã thay đổi, hãy xem những đầu vào mà nó tự tin nhất.
- **Kiểm định dựa trên kernel.** Maximum mean discrepancy (MMD) dùng một kernel, tức một hàm cho biết hai đầu vào giống nhau đến đâu. Nếu hai mẫu đến từ cùng một phân phối, thì tính trung bình, các đầu vào thuộc hai mẫu khác nhau cũng giống nhau như các đầu vào trong cùng một mẫu. Để biết chênh lệch đo được có thể do ngẫu nhiên hay không, hãy trộn hai mẫu lại, chia ngẫu nhiên nhiều lần rồi đếm xem bao nhiêu lần chênh lệch cũng lớn như vậy (kiểm định hoán vị). Kiểm định này thường chạy trên các vector ít thành phần, chẳng hạn đặc trưng ở lớp áp chót của mô hình, chứ không phải trên pixel.
- **Theo dõi đầu ra.** Khi triển khai, hãy theo dõi phân phối của các lớp được dự đoán, của độ tự tin, và của các thống kê đơn giản trên đầu vào (độ sáng, histogram màu, kích thước ảnh, mẫu máy ảnh). Một bước nhảy trong tỉ lệ dự đoán dương tính thường là dấu hiệu đầu tiên.

Dịch chuyển phát hiện được không phải lúc nào cũng có hại: một bộ phân loại tách hoàn hảo các mẫu máy ảnh chẳng nói gì về việc bộ phát hiện động vật có còn chạy tốt không. Muốn biết accuracy ở miền đích, bạn cần một ít dữ liệu có nhãn từ đó, dù chỉ vài chục ca.

## Thích nghi và tổng quát hóa {#adapting-and-generalizing}

Các công cụ khác nhau tùy theo những gì bạn có từ miền đích.

### Domain adaptation {#domain-adaptation}

Nếu có sẵn đầu vào đích chưa gán nhãn trong lúc huấn luyện, bạn có thể đẩy mô hình dùng những đặc trưng trông giống nhau ở cả hai miền. **Domain-adversarial training** (DANN, Ganin và Lempitsky) làm điều này với ba phần. Bộ trích xuất đặc trưng biến một đầu vào thành một vector đặc trưng. Một mạng nhỏ đặt lên trên nó, head nhiệm vụ, dự đoán nhãn và được huấn luyện trên dữ liệu nguồn có nhãn như thường lệ. Một mạng nhỏ thứ hai, head miền, cố đoán từ các đặc trưng xem đầu vào đến từ miền nguồn hay miền đích. Giữa các đặc trưng và head miền có một lớp *đảo ngược gradient (gradient reversal)*. Lớp này nhân gradient với một số âm ở lượt đi ngược, nên head miền học cách phân biệt các miền, còn các đặc trưng bị thay đổi để việc đó trở nên bất khả. Cách này có ích khi chỉ có vẻ ngoài khác nhau. Nó có thể gây hại khi tỉ lệ các lớp cũng khác: nếu một nửa số ảnh nguồn nhưng chỉ một phần năm số ảnh đích có động vật, thì các đặc trưng chỉ có thể trông giống nhau ở hai miền khi một số ảnh đích trống nhận đặc trưng giống ảnh có động vật.

<figure class="nb-fig">
<img src="/assets/img/notebook/distribution-shift-gradient-reversal.png" alt="Sơ đồ mạng. Đầu vào x đi qua một bộ trích xuất đặc trưng G_f màu xanh lá để thành đặc trưng f, đặc trưng này đi vào hai head: một bộ dự đoán nhãn G_y màu xanh dương kết thúc ở nhãn lớp y và loss L_y, và, qua một lớp đảo ngược gradient, một bộ phân loại miền G_d màu hồng kết thúc ở nhãn miền d và loss L_d. Các mũi tên ngược cho thấy gradient của L_y đến bộ trích xuất đặc trưng nguyên vẹn, còn gradient của L_d đến đó sau khi nhân với trừ lambda." width="640" loading="lazy">
<figcaption>Hình 2. Domain-adversarial training. Bộ trích xuất đặc trưng (xanh lá) cấp dữ liệu cho một bộ dự đoán nhãn (xanh dương) và một bộ phân loại miền (hồng). Ở lượt backpropagation, loss của nhãn huấn luyện các đặc trưng như bình thường, còn loss của miền đi qua lớp đảo ngược gradient và bị nhân với −λ, trong đó λ &gt; 0 quyết định tác động này mạnh đến đâu: head miền ngày càng giỏi phân biệt các miền, còn các đặc trưng bị đẩy để khiến việc đó trở nên bất khả.
<span class="nb-credit">Nguồn: Ganin and Lempitsky (2015), <a href="https://arxiv.org/abs/1409.7495">Unsupervised Domain Adaptation by Backpropagation</a>, Fig. 1.</span></figcaption>
</figure>

### Domain generalization {#domain-generalization}

Thường thì bạn phải đưa mô hình tới những địa điểm, thiết bị hay người dùng mà bạn chưa từng thấy. Các phương pháp **domain generalization** (tổng quát hóa miền) huấn luyện trên nhiều miền nguồn và hy vọng phủ được miền tiếp theo. Nhiều thuật toán chuyên biệt đã được đề xuất, nhưng một benchmark cẩn thận (Gulrajani và Lopez-Paz, "In Search of Lost Domain Generalization") thấy rằng phần lớn chúng không hơn gì cách huấn luyện thông thường trên dữ liệu của mọi nguồn gộp lại (**empirical risk minimization**, ERM, cực tiểu hóa rủi ro thực nghiệm). Điều này đúng khi mọi phương pháp dùng cùng một cách augmentation (thay đổi ngẫu nhiên các ảnh huấn luyện) và chọn các thiết lập mà không nhìn vào miền test. Những cách đáng tin cậy thì bình thường hơn: dữ liệu huấn luyện từ nhiều địa điểm hơn và đa dạng hơn, augmentation bắt chước sự biến thiên bạn dự kiến, và các đặc trưng được pretrain trên dữ liệu đã có sẵn sự biến thiên đó.

### Test-time adaptation {#test-time-adaptation}

Lựa chọn thứ ba là thích nghi mô hình ngay trên batch dữ liệu triển khai, không cần nhãn. Dạng đơn giản nhất dùng [[Initialization and Normalization|batch normalization]], một lớp trừ mỗi đặc trưng đi một giá trị trung bình rồi chia cho một độ lệch chuẩn. Bình thường hai con số này đến từ dữ liệu huấn luyện. Ở đây chúng được tính lại trên dữ liệu đích, để các đặc trưng được căn giữa cho miền mới. **TENT** (Wang và cộng sự, 2021) còn huấn luyện hai tham số học được của lớp này, dùng để co giãn và dời mỗi đặc trưng. Nó thay đổi chúng để giảm **entropy** của các dự đoán trên batch đích. Entropy cao khi xác suất trải ra nhiều lớp và bằng 0 khi một lớp nhận toàn bộ xác suất, nên entropy thấp hơn nghĩa là dự đoán tự tin hơn. Cả hai cách đều rẻ, vì phần lớn mạng được giữ nguyên. Cả hai đều có thể thất bại mà không báo lỗi khi batch nhỏ hoặc chỉ chứa một lớp, vì khi đó giá trị trung bình và độ lệch chuẩn không đại diện cho miền. Vì vậy hãy tiếp tục kiểm tra accuracy trên một ít dữ liệu có nhãn.

Vì sao dự đoán tự tin hơn lại là dự đoán tốt hơn? Không có chứng minh nào, chỉ có quan sát ở Hình 3: trên dữ liệu bị dịch chuyển, các dự đoán tự tin của mô hình đúng thường xuyên hơn nhiều so với các dự đoán không chắc chắn. Vì vậy những thay đổi làm dự đoán tự tin hơn thường cũng làm chúng đúng hơn. Cũng vì lý do đó, entropy trung bình của các dự đoán đáng được theo dõi khi triển khai: nó không cần nhãn, và khi nó tăng thì có lẽ lỗi cũng nhiều hơn.

<figure class="nb-fig">
<img src="/assets/img/notebook/distribution-shift-entropy-vs-error.png" alt="Biểu đồ cột của sai số theo phần trăm theo entropy của dự đoán, chia thành mười nhóm từ 0 đến 1. Sai số tăng đều từ khoảng 17% ở nhóm entropy thấp nhất lên khoảng 45% ở nhóm thứ hai, 64% ở nhóm thứ tư và 88% ở nhóm entropy cao nhất." width="440" loading="lazy">
<figcaption>Hình 3. Tỉ lệ lỗi của một bộ phân loại trên CIFAR-100-C, các ảnh nhỏ thuộc 100 lớp đã bị làm hỏng bằng nhiễu, làm mờ và các hiệu ứng tương tự. Các dự đoán test được nhóm theo entropy, được đưa về khoảng từ 0 đến 1. Các dự đoán có entropy dưới 0.1 sai 17% số lần, còn các dự đoán có entropy trên 0.9 sai 88% số lần. Entropy được tính mà không cần nhãn, đó là điều cho phép TENT dùng nó làm tín hiệu huấn luyện trên batch đích.
<span class="nb-credit">Nguồn: Wang, Shelhamer, Liu, Olshausen and Darrell (2021), <a href="https://arxiv.org/abs/2006.10726">Tent: Fully Test-Time Adaptation by Entropy Minimization</a>, Fig. 1.</span></figcaption>
</figure>

## Dịch chuyển về phong cách đầu vào {#shifts-in-input-style}

Một trường hợp đặc biệt hay gặp của covariate shift làm thay đổi *phong cách* của đầu vào nhưng không đổi nội dung. Ảnh từ một máy ảnh khác có sắc màu, mức nhiễu và độ sắc nét khác; tiếng nói ghi bằng một micro khác trong một căn phòng khác có những cao độ khác được làm to lên hay nhỏ đi, và độ vang cũng khác; tài liệu được quét khác nhau về độ phân giải, độ tương phản và mức nén. Một mô hình được huấn luyện trên một phong cách thường phản ứng với những khác biệt này dù nhãn không hề phụ thuộc vào chúng. Có hai cách ứng phó bổ sung cho nhau.

### Chuẩn hóa đầu vào {#normalize-the-inputs}

Cách thứ nhất là loại bỏ phong cách trước khi mô hình nhìn thấy nó, bằng cách ánh xạ mọi đầu vào về một chuẩn tham chiếu chung. Với ảnh, một phiên bản đơn giản dời và co giãn các giá trị đỏ, lục và lam của mỗi ảnh để trung bình và độ lệch chuẩn của chúng khớp với một ảnh tham chiếu. Với tiếng nói, mỗi đoạn ngắn của bản ghi được mô tả bằng một dãy số, gọi là cepstrum, tức một cách mô tả các tần số của nó theo thang logarit. Micro nhân mỗi tần số với một hệ số cố định. Sau khi lấy logarit, điều này trở thành một lượng cố định cộng vào mọi đoạn, nên trừ đi cepstrum trung bình của bản ghi sẽ loại bỏ nó. Nếu chia thêm cho độ lệch chuẩn thì ta có **cepstral mean and variance normalization**.

Các phiên bản khác dùng hiểu biết về cách phong cách hình thành. Chẳng hạn, mẫu mô để soi kính hiển vi được nhuộm bằng các chất màu, và sắc độ khác nhau giữa các phòng thí nghiệm. Chuẩn hóa màu nhuộm (stain normalization) tính xem mỗi pixel có bao nhiêu từng chất màu, rồi vẽ lại ảnh bằng màu của một mẫu tham chiếu.

Chuẩn hóa có ba cái giá. Nó có thể tạo ra những hoa văn không có trong ảnh gốc (artefact), kết quả phụ thuộc vào tham chiếu bạn chọn, và cùng bước đó phải chạy y hệt khi triển khai.

### Augmentation trong lúc huấn luyện {#augment-during-training}

Cách còn lại là để nguyên đầu vào và dạy mô hình bỏ qua phong cách. **Augmentation** áp dụng các thay đổi phong cách ngẫu nhiên trong lúc huấn luyện để mô hình không bao giờ học cách dựa vào chúng: làm nhiễu màu (sắc độ, độ bão hòa, độ sáng, độ tương phản), làm mờ, thêm nhiễu và nén JPEG cho dịch chuyển do máy ảnh; thêm nhiễu, độ vang, và thay đổi tốc độ hay cao độ cho âm thanh. Các nhiễu loạn này nên phủ được sự biến thiên dự kiến khi triển khai, và không được làm thay đổi nhãn (một phép đổi màu biến quả chín thành quả xanh không phải là augmentation vô hại). Nhìn theo góc độ importance weighting, augmentation nới rộng $$p(x)$$ để nó phủ được nhiều phần hơn của $$q(x)$$. Ngày nay, lợi ích lớn nhất thường đến từ việc bắt đầu bằng một mạng đã được pretrain bằng [[Self-Supervised Learning|self-supervised learning]] (huấn luyện trên dữ liệu không nhãn) trên dữ liệu rất lớn và đa dạng. Nó đã thấy nhiều phong cách. Đó là một lý do khiến các đặc trưng của nó dùng tốt trên miền mới hơn là đặc trưng được huấn luyện trên một tập dữ liệu nhỏ duy nhất.

## Đánh giá qua nhiều địa điểm {#evaluating-across-sites}

Câu hỏi trung thực là mô hình sẽ làm tốt đến đâu ở một địa điểm nó chưa từng thấy. Việc đánh giá nên trả lời trực tiếp câu hỏi đó:

- **Giữ riêng cả một địa điểm.** Cross-validation kiểu leave-one-site-out: huấn luyện trên mọi địa điểm trừ một, test trên địa điểm đó, rồi lặp lại. Báo cáo metric của từng địa điểm, không chỉ giá trị trung bình, và cả địa điểm tệ nhất.
- **Kiểm định bên ngoài (external validation).** Test một lần trên dữ liệu từ một nguồn (một địa điểm, thiết bị, tổ chức hay một khoảng thời gian về sau) không hề đóng góp gì vào việc huấn luyện hay chọn mô hình. Khoảng cách giữa hiệu năng nội bộ và hiệu năng bên ngoài là con số mà người phản biện quan tâm nhất.
- **Kiểm tra xem địa điểm có bị lẫn (confounding) với nhãn không.** Giả sử 80% số ảnh từ một địa điểm có động vật, còn ở địa điểm khác chỉ 10%. Khi đó một mô hình có thể đạt điểm cao nhờ nhận ra địa điểm chứ không phải con vật. Để biết có chuyện đó không, hãy so sánh AUC theo từng địa điểm và kiểm tra xem có dự đoán được địa điểm từ các đặc trưng của mô hình không ([[Data Quality]], phần về lối tắt).
- **Kiểm tra lại hiệu chuẩn và ngưỡng cho từng địa điểm.** Dưới dịch chuyển, accuracy thường chỉ giảm một ít trong khi các xác suất sai đi rất nhiều: các dự đoán được cho 0.9 có thể đúng ít hơn hẳn 90% số lần. Và một ngưỡng tìm ra 95% số động vật ở địa điểm này có thể tìm ra một tỉ lệ khác ở địa điểm kia ([[Calibration and Uncertainty]]).

Benchmark **WILDS** tập hợp các dịch chuyển thực tế kiểu này, với các miền như vị trí đặt bẫy ảnh, bệnh viện, vùng ảnh vệ tinh và năm; trên cả mười tập dữ liệu của nó, một mô hình huấn luyện theo cách tiêu chuẩn làm kém hơn rõ rệt trên các miền chưa từng thấy (ngoài phân phối, out-of-distribution, OOD) so với trên dữ liệu mới từ các miền huấn luyện (trong phân phối, in-distribution, ID).

<figure class="nb-fig">
<img src="/assets/img/notebook/distribution-shift-iwildcam-locations.jpg" alt="Lưới các ảnh bẫy ảnh có nhãn loài. Phần Train: ảnh từ location 1 (một cảnh đen trắng có gà guinea kền kền, một ảnh cận cảnh con bò), location 2 (voi và bò ở một vũng nước vào ban ngày) và location 245 (các khung hình rừng tối, một khung có nhãn unknown, một khung có khỉ đuôi lợn). Phần Test (ID): ảnh mới từ chính ba vị trí đó (hươu cao cổ, linh dương impala, gấu chó). Phần Test (OOD): ảnh từ location 246, chưa xuất hiện khi huấn luyện, chụp một con ngựa hoang và một con gà lôi đại curassow trên nền rừng." width="600" loading="lazy">
<figcaption>Hình 4. Giữ riêng cả một địa điểm, trong tập dữ liệu bẫy ảnh iWildCam của WILDS. Mỗi vị trí d có nền, ánh sáng và máy ảnh riêng. Tập test trong phân phối (ID) dùng ảnh mới từ các vị trí huấn luyện; tập test ngoài phân phối (OOD) dùng những vị trí chưa từng thấy khi huấn luyện, và đó mới là câu hỏi quan trọng khi triển khai.
<span class="nb-credit">Nguồn: Koh et al. (2021), <a href="https://arxiv.org/abs/2012.07421">WILDS: A Benchmark of in-the-Wild Distribution Shifts</a>, Fig. 3.</span></figcaption>
</figure>

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Sau khi đổi hướng dẫn gán nhãn, những bài đánh giá trước đây được gán "trung lập" nay bị gán "tiêu cực", dù bản thân các bài đánh giá trông vẫn y như cũ. Đây là loại dịch chuyển nào, và dữ liệu mới chưa gán nhãn có sửa được không?</summary>

Concept shift: chính $$p(y \mid x)$$ đã thay đổi. Đầu vào chưa gán nhãn không thể làm lộ ra điều đó, vì phân phối $$p(x)$$ của chúng không hề dịch chuyển; bạn cần dữ liệu có nhãn theo hướng dẫn mới ([Ba loại dịch chuyển](#three-kinds-of-shift)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Trên dữ liệu validation của miền nguồn, một bộ phát hiện gắn cờ 90% khung hình có động vật và 20% khung hình trống. Trên một loạt ảnh của miền đích, nó gắn cờ 34%. Giả sử là label shift, bao nhiêu phần khung hình ở miền đích có động vật?</summary>

Giải $$0.9\,\pi + 0.2\,(1 - \pi) = 0.34$$: $$0.7\,\pi = 0.14$$, nên $$\pi = 0.2$$. Thử lại: $$0.9 \cdot 0.2 + 0.2 \cdot 0.8 = 0.18 + 0.16 = 0.34$$. Câu trả lời ngây thơ 34% đã tính cả những lần báo nhầm trên khung hình trống thành động vật ([Sửa label shift](#correcting-label-shift)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một bộ phân loại miền tách được đầu vào huấn luyện khỏi đầu vào mới lúc triển khai với AUC 0.99. Điều đó có nghĩa là accuracy của mô hình đã giảm không, và bạn làm gì tiếp theo?</summary>

Chưa chắc: dịch chuyển phát hiện được không phải lúc nào cũng gây hại, vì bộ phân loại miền có thể chỉ đang nhận ra đời máy ảnh hay kích thước ảnh. Hãy xem những đầu vào mà nó tự tin nhất để biết cái gì đã thay đổi, và gán nhãn dù chỉ vài chục ca lúc triển khai để đo trực tiếp accuracy ([Phát hiện dịch chuyển](#detecting-shift)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Dưới covariate shift, importance weighting cho một ước lượng không chệch của rủi ro lúc triển khai. Vì sao nó vẫn có thể hoạt động tệ khi dịch chuyển lớn?</summary>

Không chệch chưa có nghĩa là chính xác. Trọng số $$q(x)/p(x)$$ trở nên rất lớn ở vài điểm huấn luyện nằm trong vùng mà dữ liệu triển khai ưa chuộng, nên chúng lấn át loss và số mẫu hiệu dụng sụt mạnh: với một dịch chuyển trung bình Gauss $$\mu$$ độ lệch chuẩn, nó còn khoảng $$n\,e^{-\mu^2}$$. Và nếu một loại đầu vào lúc triển khai không hề có trong dữ liệu huấn luyện, không trọng số nào cứu được ([Trọng số làm giảm số mẫu hiệu dụng](#weights-cost-samples)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn có dữ liệu có nhãn từ sáu địa điểm và muốn ước lượng mô hình sẽ làm tốt đến đâu ở địa điểm thứ bảy chưa từng thấy. Bạn bố trí việc đánh giá thế nào?</summary>

Dùng cross-validation kiểu leave-one-site-out: huấn luyện trên năm địa điểm, test trên địa điểm còn lại, và lặp lại cho từng địa điểm; báo cáo metric của mọi địa điểm và của địa điểm tệ nhất, không chỉ giá trị trung bình. Nếu được, thêm một tập test bên ngoài từ một nguồn không tham gia vào việc huấn luyện hay chọn mô hình, và kiểm tra lại hiệu chuẩn cùng ngưỡng cho từng địa điểm ([Đánh giá qua nhiều địa điểm](#evaluating-across-sites)).

</details>

## Tìm hiểu thêm {#learn-more}

- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): quyển 2, chương về dịch chuyển phân phối (covariate shift, label shift và concept shift, cách phát hiện và thích nghi).
- Koh et al., [WILDS: A Benchmark of in-the-Wild Distribution Shifts](https://arxiv.org/abs/2012.07421): các dịch chuyển trong thực tế giữa máy ảnh, vùng địa lý, bệnh viện và thời gian.
- Lipton, Wang and Smola, [Detecting and Correcting for Label Shift with Black Box Predictors](https://arxiv.org/abs/1802.03916).
- Ganin and Lempitsky, [Unsupervised Domain Adaptation by Backpropagation](https://arxiv.org/abs/1409.7495): đảo ngược gradient và domain-adversarial training.
- Gulrajani and Lopez-Paz, [In Search of Lost Domain Generalization](https://arxiv.org/abs/2007.01434): vì sao ERM là một baseline mạnh khi việc chọn mô hình được làm công bằng.
- Wang et al., [Tent: Fully Test-time Adaptation by Entropy Minimization](https://arxiv.org/abs/2006.10726).
