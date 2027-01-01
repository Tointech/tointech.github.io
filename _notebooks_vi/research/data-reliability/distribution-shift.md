---
title: Distribution Shift
subtitle: "Dịch chuyển phân phối"
updated: 2027-01-01
order: 3
tags: [data-reliability, robustness]
aliases: [Domain Shift, Covariate Shift, Domain Generalization]
---
> **Vì sao quan trọng?** Mọi bảo đảm về sai số test đều giả định dữ liệu test đến từ cùng phân phối với dữ liệu huấn luyện. Khi triển khai, giả định đó bị phá vỡ liên tục: một máy ảnh mới với màu sắc và ánh sáng khác, một nhóm người dùng mới, văn bản của một năm mới. Một mô hình đạt AUC 0.95 trên tập test nội bộ có thể tụt xuống 0.75 ở nơi khác, và không con số nội bộ nào cảnh báo bạn. Biết mình đang gặp loại dịch chuyển nào sẽ cho bạn biết cái gì sửa được, cái gì phát hiện được, và làm sao để đánh giá một cách trung thực.

**Cần biết trước:** [[Data Quality]] · [[Train, Validation and Test Sets]] · [[Bayes' Theorem]]<br>**Đọc tiếp:** [[Calibration and Uncertainty]] · [[Interpretability]]
{: .nb-path}

## Một mô hình chạy tốt ở địa điểm A {#a-model-that-worked-at-site-a}

Giả sử bạn huấn luyện một bộ phân loại cho biết một bức ảnh từ bẫy ảnh (camera trap) chụp động vật hoang dã có chứa con vật nào hay chỉ là khung hình trống. Bạn dùng 20,000 ảnh từ các máy ảnh ở địa điểm A, chia tập theo máy ảnh, và đạt AUC 0.95 trên tập test. Địa điểm B dùng một mẫu máy ảnh khác, ảnh ban đêm ngả xanh lá hơn và nhiễu hơn; máy ảnh ở đó đặt gần đám cỏ bị gió lay, nên số khung hình trống nhiều hơn hẳn; và người gán nhãn ở đó tính một khung hình chỉ thấy cái đuôi là "có động vật", trong khi người gán nhãn ở địa điểm A thì không. Mỗi điều trên là một kiểu thay đổi khác nhau trong phân phối đồng thời của đầu vào và nhãn, và mỗi kiểu đòi hỏi một cách ứng phó khác. Ký hiệu $$p(x, y)$$ là phân phối huấn luyện và $$q(x, y)$$ là phân phối lúc triển khai. Rủi ro kỳ vọng khi triển khai là

$$
R_q(f) = \mathbb{E}_{(x, y) \sim q}\big[\ell(f(x), y)\big],
$$

trong khi mọi thứ ta đo được đều là trung bình trên $$p$$.

## Ba loại dịch chuyển {#three-kinds-of-shift}

Phân phối đồng thời có thể phân tích theo hai cách, $$p(x, y) = p(x)\, p(y \mid x) = p(y)\, p(x \mid y)$$. Mỗi loại dịch chuyển cho biết thừa số nào thay đổi và thừa số nào giữ nguyên.

Ba loại chính, giả định của từng loại và một ví dụ từ bẫy ảnh:

| dịch chuyển | thứ thay đổi | thứ giữ nguyên | ví dụ ở địa điểm B |
|---|---|---|---|
| covariate | $$p(x)$$ | $$p(y \mid x)$$ | màu, nhiễu và ánh sáng của máy ảnh |
| nhãn (tiên nghiệm) | $$p(y)$$ | $$p(x \mid y)$$ | nhiều khung hình trống hơn: động vật hiếm hơn |
| khái niệm (concept) | $$p(y \mid x)$$ | (nói chung không có gì) | hướng dẫn gán nhãn khác |

Covariate shift nói rằng *ý nghĩa* của một đầu vào không đổi: ảnh một con hươu thì ở cả hai địa điểm đều là ảnh có động vật, chỉ có điều các đầu vào trông khác đi hoặc xuất hiện với tần suất khác. Label shift nói rằng các lớp trông vẫn như cũ nhưng tỉ lệ của chúng thay đổi: con vật vẫn trông như con vật, chỉ là ít hơn. Concept shift là trường hợp khó: chính quy tắc gán nhãn thay đổi, và có bao nhiêu dữ liệu đích chưa gán nhãn cũng không làm lộ ra điều đó. Dịch chuyển thực tế là hỗn hợp của cả ba, nhưng các loại lý tưởng hóa này cho bạn biết cái gì sửa được.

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

Dòng thứ hai dùng giả định covariate shift để thay $$q(y \mid x)$$ bằng $$p(y \mid x)$$. Vậy gán cho mỗi mẫu huấn luyện một **importance weight** (trọng số quan trọng) $$w(x)$$ sẽ cho một ước lượng không chệch của rủi ro lúc triển khai, và cực tiểu hóa loss huấn luyện có trọng số chính là nhắm tới phân phối triển khai. Đây cũng là mẹo importance sampling trong [[Sampling and Monte Carlo|Monte Carlo]], và nó cần $$p(x) > 0$$ ở mọi nơi mà $$q(x) > 0$$: không cách đánh lại trọng số nào dạy được mô hình về những đầu vào nó chưa từng thấy.

### Trọng số làm giảm số mẫu hiệu dụng {#weights-cost-samples}

Đánh trọng số cho kết quả đúng tính trung bình, nhưng ước lượng có thể rất nhiễu, vì một vài mẫu có trọng số lớn quyết định kết quả. Lấy 1,000 ảnh từ địa điểm A trong ví dụ trên: 800 ảnh ngày có trọng số 0.5 và 200 ảnh đêm có trọng số 3. Ảnh đêm chỉ là một phần năm dữ liệu, nhưng chúng chiếm 600 trong tổng trọng số 1,000.

Một thước đo chuẩn cho phần bị mất là **cỡ mẫu hiệu dụng (effective sample size)**. Nó cho biết đại khái bao nhiêu mẫu có trọng số bằng nhau thì mang cùng lượng thông tin:

$$
n_{\text{eff}} = \frac{\big(\sum_i w_i\big)^2}{\sum_i w_i^2} .
$$

Ở đây tổng các trọng số là $$1{,}000$$ và tổng bình phương của chúng là $$800 \cdot 0.25 + 200 \cdot 9 = 2{,}000$$, nên $$n_{\text{eff}} = 1{,}000^2 / 2{,}000 = 500$$. Một nửa dữ liệu đã mất.

**Nó tệ đi nhanh đến mức nào.** Với $$n$$ mẫu rút từ $$p$$, các tổng xấp xỉ $$n$$ lần giá trị trung bình, và trọng số trung bình là $$\mathbb{E}_p[w] = \int p\, (q / p) = 1$$. Vậy

$$
n_{\text{eff}} \approx n\, \frac{\big(\mathbb{E}_p[w]\big)^2}{\mathbb{E}_p[w^2]} = \frac{n}{\mathbb{E}_p[w^2]} .
$$

Lấy một ví dụ một chiều: $$p = \mathcal{N}(0, 1)$$ và $$q = \mathcal{N}(\mu, 1)$$. Tỉ số giữa hai mật độ [[Gaussian Distribution|Gauss]] là

$$
w(x) = \frac{e^{-(x - \mu)^2 / 2}}{e^{-x^2 / 2}} = e^{\mu x - \mu^2 / 2}.
$$

Khi đó, dùng $$\mathbb{E}[e^{t x}] = e^{t^2 / 2}$$ cho phân phối chuẩn tắc với $$t = 2\mu$$,

$$
\mathbb{E}_p[w^2] = e^{-\mu^2}\, \mathbb{E}_p\big[e^{2 \mu x}\big] = e^{-\mu^2} e^{2 \mu^2} = e^{\mu^2}.
$$

Vậy $$n_{\text{eff}} \approx n\, e^{-\mu^2}$$. Dịch chuyển một độ lệch chuẩn thì giữ được 37% dữ liệu; dịch chuyển hai độ lệch chuẩn chỉ giữ được 1.8%, vì một nhúm điểm huấn luyện ở tận đuôi gánh gần như toàn bộ trọng số. Trong không gian nhiều chiều, các dịch chuyển nhỏ trên từng tọa độ nhân lên với nhau, và trọng số suy biến rất nhanh. Trong thực tế, trọng số được cắt ngưỡng (clip) hoặc làm phẳng ($$w^{\lambda}$$ với $$0 < \lambda < 1$$), đổi một ít độ chệch lấy phương sai thấp hơn.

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
<figcaption>Hình 1. Dữ liệu huấn luyện từ N(0, 1), dữ liệu triển khai từ N(1, 1). Trọng số quan trọng w(x) = exp(x − 0.5) tăng theo hàm mũ khi đi vào vùng mà dữ liệu huấn luyện hiếm khi phủ tới, nên một vài điểm ở đuôi chi phối loss có trọng số: ở đây cỡ mẫu hiệu dụng là n/e ≈ 0.37n.</figcaption>
</figure>

### Ước lượng trọng số bằng một bộ phân loại miền {#estimating-the-weights-with-a-domain-classifier}

Ta không bao giờ biết $$p(x)$$ và $$q(x)$$, và ước lượng mật độ của ảnh là vô vọng. Nhưng trọng số chỉ cần tỉ số của chúng, và một bộ phân loại ước lượng được tỉ số đó.

Trộn 1,000 ảnh huấn luyện với 1,000 ảnh chưa gán nhãn từ địa điểm mới, rồi huấn luyện một bộ phân loại để nói một ảnh đến từ địa điểm nào. Giả sử nó cho ra 0.75 với một loại ảnh nào đó: cứ bốn ảnh loại này thì ba ảnh đến từ địa điểm mới. Khi đó loại ảnh này phổ biến gấp $$0.75 / 0.25 = 3$$ lần ở địa điểm mới, và 3 chính là trọng số chúng cần.

**Tổng quát**, gộp $$n_p$$ đầu vào huấn luyện (nhãn $$d = 0$$) với $$n_q$$ đầu vào triển khai chưa gán nhãn ($$d = 1$$), rồi huấn luyện một bộ phân loại xác suất $$c(x) \approx P(d = 1 \mid x)$$. Theo [[Bayes' Theorem]],

$$
\frac{c(x)}{1 - c(x)} = \frac{n_q\, q(x)}{n_p\, p(x)} \quad\Longrightarrow\quad w(x) = \frac{n_p}{n_q} \cdot \frac{c(x)}{1 - c(x)} .
$$

Muốn cách này chạy được, bộ phân loại phải được hiệu chuẩn: con số 0.75 của nó phải thật sự nghĩa là ba trên bốn ([[Calibration and Uncertainty]]). Nó thường được huấn luyện trên các đặc trưng đã đóng băng của mô hình chính chứ không phải trên pixel.

## Sửa label shift {#correcting-label-shift}

Dưới label shift, $$p(x \mid y)$$ cố định và chỉ có tỉ lệ các lớp thay đổi từ $$\pi_p(y)$$ sang $$\pi_q(y)$$. Nếu biết tỉ lệ mới, cách sửa chính là phép hiệu chỉnh tiên nghiệm đã suy ra trong [[Data Quality]]: nhân mỗi xác suất dự đoán với $$\pi_q(y) / \pi_p(y)$$ rồi chuẩn hóa lại. Không cần huấn luyện lại, nhưng các xác suất phải được hiệu chuẩn trên miền nguồn.

Nếu không biết, ta có thể ước lượng chúng từ dữ liệu triển khai chưa gán nhãn và chính các tỉ lệ lỗi của mô hình. Cách này gọi là **black-box shift estimation** (Lipton và cộng sự, 2018).

**Một ví dụ.** Trên dữ liệu validation có nhãn của miền nguồn, mô hình gắn cờ 80% khung hình có động vật và 10% khung hình trống. Trên 1,000 ảnh ở miền đích, nó gắn cờ 24%. Tỉ lệ $$\pi$$ ảnh thật sự có động vật là bao nhiêu? Nó không nhất thiết là 24%, vì một số ảnh bị gắn cờ là ảnh trống, và một số động vật bị bỏ sót. Các cờ đến từ hai nhóm, 80% số ảnh có động vật và 10% số ảnh trống:

$$
0.8\, \pi + 0.1\, (1 - \pi) = 0.24
$$

$$
0.7\, \pi = 0.14 \quad\Longrightarrow\quad \pi = 0.2 .
$$

Kiểm tra lại bằng cách đếm: 200 ảnh có động vật và 160 ảnh trong đó bị gắn cờ, 800 ảnh trống và 80 ảnh trong đó bị gắn cờ, tổng cộng 240 cờ.

Với miền nguồn có tỉ lệ dương tính 50%, trọng số ở miền đích là $$0.2 / 0.5 = 0.4$$ cho lớp dương và $$0.8 / 0.5 = 1.6$$ cho lớp âm.

**Tổng quát.** Ta dùng lại được con số 80% và 10% ở miền đích vì $$p(x \mid y)$$ cố định dưới label shift. Do đó phân phối của dự đoán theo lớp thật, $$C(\hat y \mid y)$$, cũng cố định. Đó chính là ma trận nhầm lẫn của mô hình, đo trên dữ liệu validation của miền nguồn. Khi đó phân phối của các dự đoán trên miền đích là

$$
q(\hat y) = \sum_y C(\hat y \mid y)\, \pi_q(y),
$$

một hệ phương trình tuyến tính theo ẩn $$\pi_q$$, mỗi lớp một phương trình.

Ước lượng $$\pi$$ theo cách này không cần xác suất đã hiệu chuẩn, nhưng có hai điều kiện. Mọi lớp xuất hiện ở miền đích cũng phải có ở miền nguồn, và ma trận nhầm lẫn phải khả nghịch: một mô hình gắn cờ cả hai lớp với tỉ lệ như nhau không cho biết gì về $$\pi$$. Phép chia còn khuếch đại nhiễu. Con số 24% từ 1,000 ảnh có sai số chuẩn 1.35 điểm, và sai số đó thành $$1.35 / 0.7 = 1.9$$ điểm đối với $$\pi$$, chưa kể nhiễu trong chính ma trận nhầm lẫn.

## Phát hiện dịch chuyển {#detecting-shift}

Không phải lúc nào bạn cũng sửa được dịch chuyển, nhưng thường thì bạn nhận ra được nó. Phát hiện dịch chuyển là một **kiểm định hai mẫu (two-sample test)**: đầu vào huấn luyện và đầu vào mới có được rút từ cùng một phân phối không?

- **Kiểm định hai mẫu bằng bộ phân loại.** Huấn luyện bộ phân loại miền ở mục trước, kèm một phần dữ liệu giữ riêng. Nếu nó không vượt được AUC 0.5, dịch chuyển không phát hiện được với các đặc trưng này; AUC 0.99 nghĩa là hai miền tách nhau dễ dàng. Nó còn cho bạn biết *cái gì* đã thay đổi: hãy xem những đầu vào mà nó tự tin nhất.
- **Kiểm định dựa trên kernel.** Maximum mean discrepancy (MMD) so sánh embedding trung bình của hai mẫu trong một không gian đặc trưng kernel, kèm một phép kiểm định hoán vị để có p-value. Nó hoạt động tốt trên các bản tóm tắt ít chiều, chẳng hạn đặc trưng ở lớp áp chót của mô hình.
- **Theo dõi đầu ra.** Khi triển khai, hãy theo dõi phân phối của các lớp được dự đoán, của độ tự tin, và của các thống kê đơn giản trên đầu vào (độ sáng, histogram màu, kích thước ảnh, mẫu máy ảnh). Một bước nhảy trong tỉ lệ dự đoán dương tính thường là dấu hiệu đầu tiên.

Dịch chuyển phát hiện được không phải lúc nào cũng có hại: một bộ phân loại tách hoàn hảo các mẫu máy ảnh chẳng nói gì về việc bộ phát hiện động vật có còn chạy tốt không. Cách duy nhất để biết accuracy là có một ít dữ liệu đích có nhãn, dù chỉ vài chục ca.

## Thích nghi và tổng quát hóa {#adapting-and-generalizing}

Các công cụ khác nhau tùy theo những gì bạn có từ miền đích.

### Domain adaptation {#domain-adaptation}

Nếu có sẵn đầu vào đích chưa gán nhãn trong lúc huấn luyện, bạn có thể đẩy mô hình dùng những đặc trưng trông giống nhau ở cả hai miền. **Domain-adversarial training** (DANN, Ganin và Lempitsky) đặt thêm một bộ phân loại miền lên trên bộ trích xuất đặc trưng, với một lớp *đảo ngược gradient (gradient reversal)* ở giữa: head phân loại miền học cách phân biệt các miền, trong khi gradient bị đảo ngược huấn luyện các đặc trưng sao cho việc phân biệt đó trở nên bất khả. Head của nhiệm vụ chính vẫn được huấn luyện trên dữ liệu nguồn có nhãn như thường lệ. Căn chỉnh đặc trưng có ích khi dịch chuyển hoàn toàn nằm ở vẻ ngoài; nó có thể gây hại dưới label shift, vì ép phân phối đặc trưng khớp nhau cũng ép luôn tỉ lệ các lớp khớp nhau.

<figure class="nb-fig">
<img src="/assets/img/notebook/distribution-shift-gradient-reversal.png" alt="Sơ đồ mạng. Đầu vào x đi qua một bộ trích xuất đặc trưng G_f màu xanh lá để thành đặc trưng f, đặc trưng này đi vào hai head: một bộ dự đoán nhãn G_y màu xanh dương kết thúc ở nhãn lớp y và loss L_y, và, qua một lớp đảo ngược gradient, một bộ phân loại miền G_d màu hồng kết thúc ở nhãn miền d và loss L_d. Các mũi tên ngược cho thấy gradient của L_y đến bộ trích xuất đặc trưng nguyên vẹn, còn gradient của L_d đến đó sau khi nhân với trừ lambda." width="640" loading="lazy">
<figcaption>Hình 2. Domain-adversarial training. Bộ trích xuất đặc trưng (xanh lá) cấp dữ liệu cho một bộ dự đoán nhãn (xanh dương) và một bộ phân loại miền (hồng). Ở lượt backpropagation, loss của nhãn huấn luyện các đặc trưng như bình thường, còn loss của miền đi qua lớp đảo ngược gradient và bị nhân với −λ: head miền ngày càng giỏi phân biệt các miền, còn các đặc trưng bị đẩy để khiến việc đó trở nên bất khả.
<span class="nb-credit">Nguồn: Ganin and Lempitsky (2015), <a href="https://arxiv.org/abs/1409.7495">Unsupervised Domain Adaptation by Backpropagation</a>, Fig. 1.</span></figcaption>
</figure>

### Domain generalization {#domain-generalization}

Thường thì bạn phải đưa mô hình tới những địa điểm, thiết bị hay người dùng mà bạn chưa từng thấy. Các phương pháp **domain generalization** (tổng quát hóa miền) huấn luyện trên nhiều miền nguồn và hy vọng phủ được miền tiếp theo. Nhiều thuật toán chuyên biệt đã được đề xuất, nhưng một benchmark cẩn thận (Gulrajani và Lopez-Paz, "In Search of Lost Domain Generalization") thấy rằng empirical risk minimization (ERM, cực tiểu hóa rủi ro thực nghiệm) thông thường trên các nguồn gộp chung, với augmentation mạnh và cách chọn mô hình công bằng, ngang ngửa với phần lớn chúng. Những cách thật sự đáng tin cậy đều rất bình thường: nhiều địa điểm huấn luyện đa dạng hơn, augmentation mô phỏng đúng sự biến thiên dự kiến, và các đặc trưng đã pretrain vốn đã thấy sự biến thiên đó.

### Test-time adaptation {#test-time-adaptation}

Lựa chọn thứ ba là thích nghi mô hình ngay trên batch dữ liệu triển khai, không cần nhãn. Dạng đơn giản nhất là tính lại các thống kê [[Initialization and Normalization|batch normalization]] trên dữ liệu đích, để các đặc trưng được căn giữa lại cho miền mới. **TENT** (Wang và cộng sự, 2021) đi xa hơn: chỉ cập nhật các tham số scale và shift của lớp chuẩn hóa để cực tiểu hóa entropy của các dự đoán trên batch đích. Cả hai đều rẻ; cả hai đều có thể thất bại âm thầm khi batch nhỏ hoặc chỉ chứa một lớp, nên chúng cũng cần được theo dõi như mọi thứ khác.

Vì sao cực tiểu hóa entropy lại có ích là một quan sát thực nghiệm, thể hiện ở Hình 3: trên dữ liệu bị dịch chuyển, các dự đoán tự tin của mô hình đúng thường xuyên hơn nhiều so với các dự đoán không chắc chắn, nên đẩy dự đoán về phía tự tin hơn thường cũng đẩy chúng về phía câu trả lời đúng. Cũng chính mối quan hệ này khiến entropy trung bình của các dự đoán là một đại lượng hữu ích, không cần nhãn, để theo dõi khi triển khai.

<figure class="nb-fig">
<img src="/assets/img/notebook/distribution-shift-entropy-vs-error.png" alt="Biểu đồ cột của sai số theo phần trăm theo entropy của dự đoán, chia thành mười nhóm từ 0 đến 1. Sai số tăng đều từ khoảng 17% ở nhóm entropy thấp nhất lên khoảng 45% ở nhóm thứ hai, 64% ở nhóm thứ tư và 88% ở nhóm entropy cao nhất." width="440" loading="lazy">
<figcaption>Hình 3. Tỉ lệ lỗi của một bộ phân loại trên các ảnh CIFAR-100 bị làm hỏng (CIFAR-100-C), với các dự đoán test được nhóm theo entropy. Các dự đoán có entropy dưới 0.1 sai 17% số lần, còn các dự đoán có entropy trên 0.9 sai 88% số lần. Entropy được tính mà không cần nhãn, đó là điều cho phép TENT dùng nó làm tín hiệu huấn luyện trên batch đích.
<span class="nb-credit">Nguồn: Wang, Shelhamer, Liu, Olshausen and Darrell (2021), <a href="https://arxiv.org/abs/2006.10726">Tent: Fully Test-Time Adaptation by Entropy Minimization</a>, Fig. 1.</span></figcaption>
</figure>

## Dịch chuyển về phong cách đầu vào {#shifts-in-input-style}

Một trường hợp đặc biệt hay gặp của covariate shift làm thay đổi *phong cách* của đầu vào nhưng không đổi nội dung. Ảnh từ một máy ảnh khác có cân bằng trắng, mức nhiễu và độ sắc nét khác; tiếng nói ghi bằng một micro khác trong một căn phòng khác có đáp ứng tần số và độ vang khác; tài liệu được quét khác nhau về độ phân giải, độ tương phản và mức nén. Một mô hình được huấn luyện trên một phong cách thường phản ứng với những khác biệt này dù nhãn không hề phụ thuộc vào chúng. Có hai cách ứng phó bổ sung cho nhau.

### Chuẩn hóa đầu vào {#normalize-the-inputs}

Cách thứ nhất là loại bỏ phong cách trước khi mô hình nhìn thấy nó, bằng cách ánh xạ mọi đầu vào về một chuẩn tham chiếu chung. Các phiên bản đơn giản chuẩn hóa các thống kê bậc thấp: khớp trung bình và độ lệch chuẩn theo từng kênh (hoặc histogram màu) của mỗi ảnh với một ảnh tham chiếu, hoặc, với tiếng nói, trừ đi cepstrum trung bình của mỗi bản ghi và chia cho độ lệch chuẩn của nó (cepstral mean and variance normalization); phép trừ trung bình triệt tiêu một kênh tuyến tính cố định, như đáp ứng tần số của micro. Các phiên bản chuyên biệt hơn mô hình hóa cách phong cách hình thành về mặt vật lý; chuẩn hóa màu nhuộm (stain normalization) cho ảnh mô đã nhuộm, vốn tách riêng các chất nhuộm rồi tô lại chúng bằng màu của một tiêu bản tham chiếu, là một ví dụ. Chuẩn hóa làm giảm sự biến thiên nhưng có thể tạo ra các artefact, phụ thuộc vào tham chiếu được chọn, và thêm một bước tiền xử lý phải chạy y hệt khi triển khai.

### Augmentation trong lúc huấn luyện {#augment-during-training}

Cách còn lại là làm cho mô hình không nhạy cảm, thay vì làm cho đầu vào đồng nhất. **Augmentation** áp dụng các thay đổi phong cách ngẫu nhiên trong lúc huấn luyện để mô hình không bao giờ học cách dựa vào chúng: làm nhiễu màu (sắc độ, độ bão hòa, độ sáng, độ tương phản), làm mờ, thêm nhiễu và nén JPEG cho dịch chuyển do máy ảnh; thêm nhiễu, độ vang, và thay đổi tốc độ hay cao độ cho âm thanh. Các nhiễu loạn này nên phủ được sự biến thiên dự kiến khi triển khai, và không được làm thay đổi nhãn (một phép đổi màu biến quả chín thành quả xanh không phải là augmentation vô hại). Nhìn theo góc độ importance weighting, augmentation nới rộng $$p(x)$$ để nó phủ được nhiều phần hơn của $$q(x)$$. Ngày nay, cách hiệu quả nhất thường là một backbone được pretrain bằng [[Self-Supervised Learning|self-supervised learning]] trên dữ liệu rất lớn và đa dạng: nó đã thấy nhiều phong cách, đó là một lý do khiến các đặc trưng như vậy chuyển giao tốt hơn đặc trưng được huấn luyện trên một tập dữ liệu hẹp duy nhất.

## Đánh giá qua nhiều địa điểm {#evaluating-across-sites}

Câu hỏi trung thực là mô hình sẽ làm tốt đến đâu ở một địa điểm nó chưa từng thấy. Việc đánh giá nên trả lời trực tiếp câu hỏi đó:

- **Giữ riêng cả một địa điểm.** Cross-validation kiểu leave-one-site-out: huấn luyện trên mọi địa điểm trừ một, test trên địa điểm đó, rồi lặp lại. Báo cáo metric của từng địa điểm, không chỉ giá trị trung bình, và cả địa điểm tệ nhất.
- **Kiểm định bên ngoài (external validation).** Test một lần trên dữ liệu từ một nguồn (một địa điểm, thiết bị, tổ chức hay một khoảng thời gian về sau) không hề đóng góp gì vào việc huấn luyện hay chọn mô hình. Khoảng cách giữa hiệu năng nội bộ và hiệu năng bên ngoài là con số mà người phản biện quan tâm nhất.
- **Kiểm tra xem địa điểm có bị lẫn (confounding) với nhãn không.** Nếu tỉ lệ nhãn khác nhau nhiều giữa các địa điểm, mô hình có thể học ra địa điểm; hãy so sánh AUC theo từng địa điểm và kiểm tra xem có dự đoán được địa điểm từ các đặc trưng của mô hình không ([[Data Quality]], phần về lối tắt).
- **Kiểm tra lại hiệu chuẩn và ngưỡng cho từng địa điểm.** Dưới dịch chuyển, accuracy thường giảm từ từ trong khi hiệu chuẩn giảm rất tệ, và một ngưỡng được tinh chỉnh ở một địa điểm sẽ cho độ nhạy khác ở địa điểm khác ([[Calibration and Uncertainty]]).

Benchmark **WILDS** tập hợp các dịch chuyển thực tế kiểu này, với các miền như vị trí đặt bẫy ảnh, bệnh viện, vùng ảnh vệ tinh và năm; trên cả mười tập dữ liệu của nó, hiệu năng ngoài phân phối (out-of-distribution) của cách huấn luyện tiêu chuẩn thấp hơn hẳn hiệu năng trong phân phối (in-distribution).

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

Không chệch chưa có nghĩa là chính xác. Trọng số $$q(x)/p(x)$$ trở nên rất lớn ở vài điểm huấn luyện nằm trong vùng mà dữ liệu triển khai ưa chuộng, nên chúng lấn át loss và số mẫu hiệu dụng sụt mạnh: với một dịch chuyển trung bình Gauss $$\mu$$ độ lệch chuẩn, nó còn khoảng $$n\,e^{-\mu^2}$$. Còn ở những vùng dữ liệu huấn luyện hoàn toàn không phủ tới thì không trọng số nào cứu được ([Trọng số làm giảm số mẫu hiệu dụng](#weights-cost-samples)).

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
