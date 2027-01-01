---
title: Active Learning
subtitle: "Học chủ động"
updated: 2027-01-01
order: 4
tags: [limited-labels, data]
aliases: [Uncertainty Sampling, Query Strategies, Pool-Based Active Learning]
---
> **Vì sao quan trọng?** Dữ liệu chưa gán nhãn thì rẻ, còn nhãn thì đắt: một chuyên gia gán nhãn có thể chỉ làm được vài trăm mẫu mỗi ngày. Active learning (học chủ động) để mô hình tự chọn mẫu nào sẽ được gán nhãn tiếp theo, dồn ngân sách vào những chỗ mô hình còn phân vân hoặc những vùng dữ liệu chưa được khám phá, thay vì vào những mẫu nó đã xử lý tốt. Làm tốt thì ta đạt accuracy mục tiêu với ít nhãn hơn; làm cẩu thả thì chẳng hơn gì lấy mẫu ngẫu nhiên, lại còn để lại một tập dữ liệu bị lệch.

**Cần biết trước:** [[Entropy]] · [[Mutual Information]] · [[Calibration and Uncertainty]] · [[k-Means Clustering]] · [[Transfer Learning]] · [[Experiments and Statistics]] · [[Semi-Supervised Learning]]<br>**Đọc tiếp:** [[Weak Supervision]] · [[Data Quality]] · [[Distribution Shift]]
{: .nb-path}

## Chọn mẫu nào để gán nhãn {#choosing-which-examples-to-label}
Bạn có một triệu phiếu hỗ trợ khách hàng, ảnh hoặc đoạn âm thanh chưa gán nhãn, và đủ tiền để gán nhãn cho 2,000 mẫu. Cách mặc định là rút ngẫu nhiên 2,000 mẫu. Nhưng phần lớn các mẫu rút ngẫu nhiên là những trường hợp dễ, phổ biến, mà mô hình đã học được ngay từ vài trăm mẫu đầu; các lớp hiếm và những trường hợp lưng chừng dễ gây nhầm lẫn, nơi nhãn bổ sung giúp ích nhiều nhất, chỉ chiếm một phần nhỏ. **Active learning** thay việc rút ngẫu nhiên bằng một *chiến lược truy vấn (query strategy)*: mô hình hiện tại xem xét dữ liệu chưa gán nhãn và yêu cầu nhãn cho những mẫu mà nó kỳ vọng sẽ học được nhiều nhất.

Có ba bối cảnh kinh điển. Trong active learning **dựa trên pool (pool-based)**, bối cảnh được dùng gần như ở khắp nơi trong thực tế và cũng là bối cảnh của bài này, ta có sẵn một kho lớn các mẫu chưa gán nhãn (pool) và bộ học chọn mẫu từ đó. Trong cách chọn **theo luồng (stream-based)**, các mẫu đến lần lượt từng cái một và bộ học quyết định ngay tại chỗ có hỏi nhãn hay không (hữu ích khi không thể lưu trữ dữ liệu). Trong **membership query synthesis** (tự tổng hợp truy vấn), bộ học tự tạo ra đầu vào rồi hỏi nhãn của chúng; cách này hiếm khi được dùng với ảnh hay văn bản, vì đầu vào tổng hợp thường vô nghĩa với người gán nhãn.

## Vòng lặp dựa trên pool {#the-pool-based-loop}
Ký hiệu: một tập có nhãn $$\mathcal{L}$$ (ban đầu là một *tập khởi đầu (seed set)* nhỏ), một pool chưa gán nhãn $$\mathcal{U}$$, kích thước batch $$b$$, và tổng ngân sách nhãn. Mỗi vòng:

1. Huấn luyện mô hình trên $$\mathcal{L}$$.
2. Tính một điểm số $$a(x)$$ (*acquisition function*, hàm thu nhận) cho mọi $$x \in \mathcal{U}$$.
3. Chọn một batch $$\mathcal{B}$$ gồm $$b$$ mẫu có điểm cao (hoặc một tập vừa có điểm cao vừa đa dạng).
4. Nhờ người gán nhãn cho các mẫu đó, rồi chuyển chúng sang: $$\mathcal{L} \leftarrow \mathcal{L} \cup \mathcal{B}$$, $$\mathcal{U} \leftarrow \mathcal{U} \setminus \mathcal{B}$$.

<figure class="nb-fig">
<svg viewBox="0 0 600 250" width="600" role="img" aria-label="Vòng lặp active learning dựa trên pool: huấn luyện trên tập có nhãn, chấm điểm pool chưa gán nhãn, chọn một batch, đem gán nhãn, rồi lặp lại">
<rect class="fm" x="30" y="30" width="220" height="60"/>
<text class="tb tc" x="140" y="54">Tập có nhãn L</text>
<text class="ts tc" x="140" y="74">ban đầu là tập khởi đầu nhỏ</text>
<rect class="fm" x="350" y="30" width="220" height="60"/>
<text class="tb tc" x="460" y="54">Huấn luyện trên L</text>
<text class="ts tc" x="460" y="74">mỗi vòng cùng mô hình, cùng cách</text>
<rect class="fm" x="350" y="150" width="220" height="60"/>
<text class="tb tc" x="460" y="174">Chấm điểm pool U</text>
<text class="ts tc" x="460" y="194">độ bất định, bất đồng, đa dạng</text>
<rect class="fm" x="30" y="150" width="220" height="60"/>
<text class="tb tc" x="140" y="174">Hỏi nhãn b mẫu</text>
<text class="ts tc" x="140" y="194">người gán nhãn xử lý batch đã chọn</text>
<line class="c1 thick" x1="250" y1="60" x2="340" y2="60"/><polygon class="f1" points="350,60 338,54 338,66"/>
<line class="c1 thick" x1="460" y1="90" x2="460" y2="140"/><polygon class="f1" points="460,150 454,138 466,138"/>
<line class="c1 thick" x1="350" y1="180" x2="260" y2="180"/><polygon class="f1" points="250,180 262,174 262,186"/>
<line class="c1 thick" x1="140" y1="150" x2="140" y2="100"/><polygon class="f1" points="140,90 134,102 146,102"/>
<text class="ts tc" x="300" y="48">huấn luyện</text>
<text class="ts" x="468" y="124">dự đoán trên U</text>
<text class="ts tc" x="300" y="198">chọn top b</text>
<text class="ts" x="20" y="124">L ← L ∪ B</text>
<text class="ts" x="20" y="138">U ← U \ B</text>
<text class="t tc" x="300" y="116">một vòng</text>
<text class="ts tc" x="300" y="236">lặp lại đến khi hết ngân sách nhãn, rồi đánh giá trên tập test cố định, chọn ngẫu nhiên</text>
</svg>
<figcaption>Hình 1. Active learning dựa trên pool. Mỗi vòng huấn luyện lại trên toàn bộ dữ liệu đã có nhãn, chấm điểm cả pool chưa gán nhãn và gửi batch được chọn cho người gán nhãn. Tập test vẫn được chọn ngẫu nhiên để các con số cuối cùng không bị chệch.</figcaption>
</figure>

Mọi điều thú vị đều nằm ở bước 3: điểm số, và cách ghép một batch từ điểm số đó. Chi phí cũng nằm ở đây: chấm điểm một pool một triệu mẫu nghĩa là một triệu lần forward pass mỗi vòng, và huấn luyện lại sau mỗi vòng là khoản chi phí lớn còn lại. Cả hai đều khiến người làm thực tế chọn batch lớn và ít vòng.

## Uncertainty sampling {#uncertainty-sampling}
**Uncertainty sampling** (lấy mẫu theo độ bất định) là ý tưởng đơn giản nhất: hỏi về những mẫu mà mô hình hiện tại kém chắc chắn nhất. Với một bộ phân loại có phân phối dự đoán $$p(y \mid x)$$ trên $$C$$ lớp, sắp xếp các xác suất thành $$p_{(1)} \ge p_{(2)} \ge \dots$$. Có ba điểm số chuẩn, mẫu càng bất định thì điểm càng lớn:

$$
a_{\text{LC}}(x) = 1 - p_{(1)}, \qquad a_{\text{margin}}(x) = -\big(p_{(1)} - p_{(2)}\big), \qquad a_{\text{ent}}(x) = -\sum_{c=1}^{C} p(c \mid x) \log p(c \mid x) .
$$

- **Least confidence** (độ tin cậy thấp nhất) chỉ nhìn vào lớp đứng đầu.
- **Margin** (biên) nhìn vào hai lớp đứng đầu: khoảng cách nhỏ giữa hai lớp tốt nhất nghĩa là mẫu nằm gần biên quyết định giữa chúng.
- **Entropy** ([[Entropy]]) nhìn vào toàn bộ phân phối: nó lớn nhất khi xác suất trải đều trên nhiều lớp. Giá trị cực đại của nó là $$\log C$$, đạt được khi phân phối là đều.

Với hai lớp, cả ba điểm số xếp hạng các mẫu giống hệt nhau (mỗi điểm số là một hàm đơn điệu của $$\lvert p - 0.5 \rvert$$). Khi có nhiều lớp hơn, chúng bắt đầu bất đồng.

### Tính tay bốn dự đoán {#four-predictions-by-hand}
Một mô hình 3 lớp dự đoán trên bốn mẫu của pool. Entropy tính bằng bit (cực đại $$\log_2 3 \approx 1.585$$):

| mẫu | $$p(y \mid x)$$ | least confidence | margin $$p_{(1)} - p_{(2)}$$ | entropy (bit) |
|---|---|---|---|---|
| $$x_1$$ | (0.90, 0.05, 0.05) | 0.10 | 0.85 | 0.569 |
| $$x_2$$ | (0.48, 0.47, 0.05) | 0.52 | 0.01 | 1.236 |
| $$x_3$$ | (0.40, 0.30, 0.30) | 0.60 | 0.10 | 1.571 |
| $$x_4$$ | (0.60, 0.20, 0.20) | 0.40 | 0.40 | 1.371 |

Kiểm tra một giá trị entropy: với $$x_3$$,

$$
-\big(0.4 \log_2 0.4 + 2 \times 0.3 \log_2 0.3\big) = 0.529 + 2 \times 0.521 = 1.571 .
$$

Thứ hạng, từ nhiều thông tin nhất trở xuống:

- least confidence: $$x_3, x_2, x_4, x_1$$;
- margin: $$x_2, x_3, x_4, x_1$$;
- entropy: $$x_3, x_4, x_2, x_1$$.

Cả ba đều đồng ý $$x_1$$ là mẫu ít hữu ích nhất. Chúng bất đồng về $$x_2$$, một trường hợp gần như hòa giữa hai lớp, còn lớp thứ ba thì đã bị loại. Margin xếp nó đứng đầu: nhãn của nó giải quyết đúng ranh giới mà mô hình đang phân vân. Entropy xếp nó thứ ba, sau $$x_4$$, vì $$x_4$$ rải một ít xác suất lên cả ba lớp. Khi có nhiều lớp, margin thường hiệu quả hơn entropy cũng vì lý do này: entropy thưởng cho sự bất định lan man trên những lớp thực ra không hề cạnh tranh.

<figure class="nb-fig">
<div class="nb-widget" data-widget="softmax" data-config='{"labels":["class 1","class 2","class 3"],"logits":[-0.734,-0.755,-2.996],"temperature":1}'></div>
<figcaption>Thử xem: các logit là của x₂, nên các cột hiển thị (0.48, 0.47, 0.05) và entropy 1.24 bit. Nâng lớp 3 lên gần hai lớp kia, entropy sẽ tăng dần tới giá trị cực đại 1.58 bit trong khi margin giữa hai lớp đầu gần như không đổi. Hạ temperature xuống: mô hình trở nên tự tin hơn và mọi điểm số bất định đều giảm, đó là lý do uncertainty sampling phụ thuộc vào calibration.</figcaption>
</figure>

### Những gì điểm số bất định không phân biệt được {#what-uncertainty-scores-cannot-tell-apart}
Uncertainty sampling thừa hưởng mọi điểm yếu trong xác suất của mô hình.

- **Calibration.** Một mô hình được calibration tốt khi có thể tin vào độ tự tin của nó đúng theo nghĩa đen: trong các câu trả lời nó đưa ra với độ tự tin 80%, khoảng 80% là đúng ([[Calibration and Uncertainty]]). Mạng sâu thường quá tự tin, nên điểm số của chúng xếp hạng các mẫu không hoàn hảo. Việc xếp hạng chỉ cần *thứ tự* đúng, nên dễ dãi hơn so với yêu cầu calibration, nhưng sự quá tự tin trên những đầu vào lạ lại che khuất chính những mẫu mà active learning muốn tìm.
- **Nhiễu hay thiếu hiểu biết.** Một mẫu có thể có dự đoán gần đều vì nó thực sự mơ hồ (một bức ảnh mờ, một phiếu hỗ trợ khớp với hai danh mục, một nhãn mà người gán nhãn không thống nhất) hoặc vì mô hình chưa từng thấy thứ gì giống nó. Gán nhãn cho loại thứ nhất dạy được rất ít và có thể lặp lại mãi: lúc nào cũng còn thêm những mẫu mơ hồ. Một đầu ra softmax duy nhất không tách được hai trường hợp này; phần tiếp theo thì làm được.
- **Điểm ngoại lai.** Những đầu vào rác (file hỏng, văn bản lạc đề) thường vừa bất định vừa không đại diện, nên gán nhãn cho chúng là phí ngân sách.

## Sự bất đồng giữa các mô hình {#disagreement-between-models}

### Query by committee {#query-by-committee}
**Query by committee** (truy vấn theo hội đồng) huấn luyện một hội đồng gồm $$M$$ mô hình trên $$\mathcal{L}$$ (khác seed ngẫu nhiên, lấy mẫu lại bootstrap từ $$\mathcal{L}$$, hoặc các mẫu MC-dropout) và truy vấn ở những chỗ chúng bất đồng. Với $$V(c)$$ là số thành viên bỏ phiếu cho lớp $$c$$, **entropy phiếu bầu (vote entropy)** là

$$
a_{\text{VE}}(x) = -\sum_{c} \frac{V(c)}{M} \log \frac{V(c)}{M} .
$$

Với $$M = 5$$ và ba lớp, phiếu (5, 0, 0) cho 0 bit, (3, 2, 0) cho 0.971 bit và (2, 2, 1) cho 1.522 bit. Sự bất đồng đo mức độ khác nhau giữa các mô hình hợp lý, và đó chính là điều mà thêm nhãn có thể giải quyết.

### BALD {#bald}
Một mô hình có thể cho 50% vì hai lý do khác nhau: mẫu đó mơ hồ, hoặc mô hình chưa học đủ. Chỉ trong trường hợp thứ hai thì thêm nhãn mới có ích. Vài mô hình cùng lúc có thể phân biệt hai trường hợp này.

**Ba mẫu nhị phân, mỗi mẫu ba mô hình.** Các con số là xác suất mà mỗi mô hình gán cho lớp dương:

| mẫu | ba mô hình | trung bình | entropy của trung bình (bit) | trung bình của ba entropy (bit) | hiệu |
|---|---|---|---|---|---|
| $$A$$ | 0.5, 0.5, 0.5 | 0.5 | 1.000 | 1.000 | 0 |
| $$B$$ | 0.95, 0.05, 0.5 | 0.5 | 1.000 | 0.524 | 0.476 |
| $$C$$ | 0.9, 0.9, 0.9 | 0.9 | 0.469 | 0.469 | 0 |

- $$A$$: mọi mô hình đều nói "như tung đồng xu". Bản thân mẫu này mơ hồ, và thêm nhãn cũng không thay đổi được điều đó. Loại bất định này gọi là **aleatoric** (ngẫu nhiên).
- $$B$$: hai trong ba mô hình rất tự tin, nhưng theo hai hướng ngược nhau. Ít nhất một mô hình sai, và một nhãn sẽ cho biết đó là mô hình nào. Loại bất định mà thêm dữ liệu có thể xóa bỏ gọi là **epistemic** (nhận thức).
- $$C$$: các mô hình đồng ý với nhau và khá tự tin.

Lấy mẫu theo entropy chỉ nhìn vào trung bình, nên chấm $$A$$ và $$B$$ ngang nhau. Cột cuối tách được hai mẫu này. Cột đó chính là điểm số của Bayesian active learning by disagreement (BALD; Houlsby và cộng sự, 2011): độ bất định toàn phần trừ đi độ bất định mà từng mô hình tự có. Với $$M$$ mô hình $$\theta_1, \dots, \theta_M$$ (các thành viên ensemble hoặc các lần chạy MC-dropout, Gal, Islam và Ghahramani 2017),

$$
\hat a_{\text{BALD}}(x) = H\Big[\frac{1}{M} \sum_{m=1}^{M} p(y \mid x, \theta_m)\Big] - \frac{1}{M} \sum_{m=1}^{M} H\big[p(y \mid x, \theta_m)\big] .
$$

**Điểm số này từ đâu mà có.** Phần này dùng thông tin tương hỗ ([[Mutual Information]]). Xem tham số $$\theta$$ của mô hình là chưa chắc chắn: sau khi thấy dữ liệu có nhãn, chúng tuân theo một phân phối $$p(\theta \mid \mathcal{L})$$. Một nhãn hữu ích là nhãn cho ta biết nhiều về $$\theta$$. Mức giảm kỳ vọng của độ bất định về $$\theta$$ khi quan sát được nhãn $$y$$ của $$x$$ chính là thông tin tương hỗ giữa $$y$$ và $$\theta$$:

$$
a_{\text{BALD}}(x) = I(y; \theta \mid x, \mathcal{L}) = H[\theta \mid \mathcal{L}] - \mathbb{E}_{y \sim p(y \mid x, \mathcal{L})}\, H[\theta \mid x, y, \mathcal{L}] .
$$

Entropy trên hàng triệu tham số thì không tính nổi. Nhưng thông tin tương hỗ có tính đối xứng: điều $$y$$ cho biết về $$\theta$$ bằng đúng điều $$\theta$$ cho biết về $$y$$. Vì vậy cùng đại lượng này tính được từ nhãn, vốn chỉ có $$C$$ giá trị:

$$
\begin{aligned}
I(y; \theta \mid x, \mathcal{L}) &= H[y \mid x, \mathcal{L}] - H[y \mid x, \theta, \mathcal{L}] \\
&= H\big[\bar p(y \mid x)\big] - \mathbb{E}_{\theta \sim p(\theta \mid \mathcal{L})}\, H\big[p(y \mid x, \theta)\big] .
\end{aligned}
$$

Ở đây $$\bar p(y \mid x) = \mathbb{E}_{\theta}\, p(y \mid x, \theta)$$ là dự đoán trung bình, và dòng thứ hai dùng tính chất: khi đã biết $$\theta$$ thì nhãn chỉ phụ thuộc vào $$x$$. Thay các kỳ vọng bằng trung bình trên $$M$$ mô hình, ta được điểm số ở trên. [[Calibration and Uncertainty]] cũng tách độ bất định toàn phần thành phần aleatoric và phần epistemic theo cách này.

Hình 2 cho thấy các điểm số này so với nhau ra sao trên một bài toán thật: chữ số MNIST với một CNN nhỏ và MC-dropout, bắt đầu từ 20 ảnh có nhãn và thu thêm 10 ảnh mỗi vòng.

<figure class="nb-fig">
<img src="/assets/img/notebook/active-learning-bald-mnist.svg" alt="Accuracy trên tập test tính theo phần trăm, từ 80 đến 100, theo số ảnh đã thu nhận, từ 0 đến 1000, cho năm hàm thu nhận. BALD, Var Ratios và Max Entropy tăng nhanh nhất, đạt khoảng 94% ở 300 ảnh và khoảng 97.5% ở 1000 ảnh. Mean STD và Random chồng lên nhau ở phía dưới, đạt khoảng 93% ở 500 ảnh và khoảng 95% ở 1000 ảnh." width="520" loading="lazy">
<figcaption>Hình 2. Accuracy trên tập test MNIST (trục dọc, %) theo số ảnh thu nhận từ pool (trục ngang) cho năm hàm thu nhận; trừ Random, các hàm đều được tính từ các mẫu MC-dropout. BALD, variation ratios và max entropy đạt accuracy 90% với khoảng một nửa đến hai phần ba số nhãn mà lấy mẫu ngẫu nhiên cần, và đạt 95% với chưa tới một nửa; độ lệch chuẩn trung bình (mean STD) hầu như không hơn ngẫu nhiên. Trong khoảng 40 ảnh đầu, các đường cong trùng nhau: mô hình còn quá yếu để chọn tốt (cold start, xem bên dưới). Khoảng cách rộng nhất trong đoạn từ khoảng 50 đến 300 ảnh.
<span class="nb-credit">Nguồn: Gal, Islam &amp; Ghahramani (2017), <a href="https://arxiv.org/abs/1703.02910">Deep Bayesian Active Learning with Image Data</a>, Fig. 1.</span></figcaption>
</figure>

### Expected model change {#expected-model-change}
Một họ phương pháp khác (expected model change, mức thay đổi kỳ vọng của mô hình) hỏi: nếu học được nhãn này thì mô hình sẽ *thay đổi* bao nhiêu? **Expected gradient length** (độ dài gradient kỳ vọng) chấm điểm một mẫu bằng chuẩn của gradient huấn luyện mà nó sẽ tạo ra, lấy trung bình theo những nhãn mà mô hình cho là có khả năng:

$$
a_{\text{EGL}}(x) = \sum_{c=1}^{C} p(c \mid x)\, \big\lVert \nabla_\theta \ell(x, c; \theta) \big\rVert .
$$

Nó ưu tiên những mẫu sẽ làm tham số dịch chuyển nhiều nhất. Nó cần $$C$$ lần tính gradient cho mỗi mẫu trong pool, rất tốn kém với mạng sâu; BADGE (bên dưới) giữ ý tưởng này nhưng chỉ dùng lớp cuối.

## Tính đa dạng và tính đại diện {#diversity-and-representativeness}

### Lấy top b thì dư thừa {#top-b-queries-are-redundant}
Điểm số được tính cho từng mẫu riêng lẻ, nhưng nhãn lại được mua theo batch hàng trăm mẫu. Lấy $$b$$ điểm cao nhất thường trả về những mẫu gần trùng lặp: năm mươi bức ảnh hơi khác nhau của cùng một vật thể gây nhầm lẫn, tất cả đều bất định vì cùng một lý do. Chỉ cần gán nhãn một ảnh là đã giải quyết được phần còn lại. Cách khắc phục là chọn một batch có thông tin *khi xét chung*: vừa bất định *vừa* trải rộng trên dữ liệu. (BatchBALD, Kirsch và cộng sự 2019, làm việc này trong khung Bayes bằng cách chấm điểm thông tin tương hỗ giữa tham số và toàn bộ batch nhãn.)

Tính đại diện cũng quan trọng. Một mẫu ở vùng dày đặc của pool đại diện cho nhiều mẫu khác; một điểm ngoại lai cô lập chỉ đại diện cho chính nó.

### Chọn core-set {#core-set-selection}
Sener và Savarese (2018) xem việc chọn batch là bài toán phủ pool: chọn batch sao cho mọi điểm trong pool đều có một điểm có nhãn ở gần. "Gần" được đo giữa các embedding $$z = g(x)$$, lấy từ lớp áp chót của mô hình hiện tại.

**Trên một đường thẳng.** Pool là $$\{1, 2, 10, 11, 20\}$$, điểm $$\mathcal{L} = \{0\}$$ đã có nhãn, và ta được gán nhãn thêm $$b = 3$$ điểm. Mỗi lần, chọn điểm xa nhất so với mọi điểm đã có nhãn hoặc đã chọn:

1. Khoảng cách tới điểm đã chọn gần nhất là 1, 2, 10, 11, 20. Chọn 20.
2. Với các điểm 1, 2, 10, 11, khoảng cách giờ là 1, 2, 10, 9. Chọn 10.
3. Với các điểm 1, 2, 11, khoảng cách giờ là 1, 2, 1. Chọn 2.

Batch $$\{20, 10, 2\}$$ phủ được cả đường thẳng: giờ không điểm nào cách một điểm đã chọn quá 1. Một điểm số bất định tình cờ đạt đỉnh quanh 10 và 11 sẽ tiêu hai nhãn vào cùng một vùng.

**Trong trường hợp tổng quát**, ta tìm

$$
\min_{\mathcal{B} : \lvert \mathcal{B} \rvert = b} \; \max_{x \in \mathcal{U} \cup \mathcal{L}} \; \min_{x' \in \mathcal{L} \cup \mathcal{B}} \lVert z(x) - z(x') \rVert .
$$

Hãy đọc từ phải sang trái: lấy khoảng cách từ mỗi điểm tới điểm có nhãn gần nhất, tìm điểm có khoảng cách này lớn nhất, rồi chọn batch làm cho khoảng cách lớn nhất đó nhỏ nhất có thể. Đây là bài toán $$k$$-center. Tìm đúng batch tốt nhất là bài toán NP-khó, tức là quá chậm với pool lớn, nhưng quy tắc chọn trong ví dụ không bao giờ để lại khoảng cách lớn nhất vượt quá hai lần mức tốt nhất có thể.

<figure class="nb-fig">
<img src="/assets/img/notebook/active-learning-core-set-cover.png" alt="Sơ đồ: khoảng hai mươi chấm đỏ rải rác trên mặt phẳng và bốn chấm xanh, mỗi chấm xanh là tâm của một đường tròn đen lớn có cùng bán kính delta s, vẽ bằng một mũi tên. Bốn đường tròn chồng lên nhau cùng chứa mọi chấm đỏ." width="420" loading="lazy">
<figcaption>Hình 3. Bức tranh phủ đằng sau việc chọn core-set. Điểm xanh là tập có nhãn, điểm đỏ là phần còn lại của pool; mọi điểm đỏ đều nằm trong khoảng cách δ<sub>s</sub> tới một điểm xanh nào đó. Sener và Savarese chứng minh rằng khi đó loss trung bình trên toàn pool chênh lệch với loss trên các điểm có nhãn không quá O(δ<sub>s</sub>) cộng một số hạng giảm dần theo kích thước pool, nên chọn batch sao cho δ<sub>s</sub> nhỏ chính là bài toán k-center ở trên.
<span class="nb-credit">Nguồn: Sener &amp; Savarese (2018), <a href="https://arxiv.org/abs/1708.00489">Active Learning for Convolutional Neural Networks: A Core-Set Approach</a>, Fig. 1.</span></figcaption>
</figure>

Core-set hoàn toàn không dùng độ bất định. Nó hoạt động tốt nhất khi embedding tốt và số chiều vừa phải, và việc tính khoảng cách giữa mọi cặp điểm trở nên đắt đỏ với pool rất lớn.

### BADGE {#badge}
Core-set bỏ qua độ bất định, còn điểm số bất định thì bỏ qua sự đa dạng. BADGE (Ash và cộng sự, 2020) kết hợp cả hai bằng cách gán cho mỗi mẫu một vector: dài khi mô hình không chắc chắn, và chỉ theo các hướng khác nhau với các loại mẫu khác nhau. Gradient của lớp cuối là một vector như vậy.

1. **Đoán nhãn.** Ta chưa biết nhãn thật, nên dùng chính dự đoán của mô hình $$\hat y = \arg\max_c p(c \mid x)$$.
2. **Tính gradient mà nhãn đó sẽ tạo ra.** Với một lớp tuyến tính $$W$$ ở đầu ra, đặt trên đặc trưng $$z$$ và loss cross-entropy, gradient ứng với nhãn $$c$$ là

   $$
   \nabla_W \ell(x, c) = \big(p(\cdot \mid x) - e_c\big)\, z^\top ,
   $$

   trong đó $$e_c$$ là vector one-hot của $$c$$ (gradient của [[Softmax]]). Dùng $$c = \hat y$$ và duỗi kết quả thành một vector dài.
3. **Xem độ dài của nó.** Độ dài là $$\lVert p - e_{\hat y} \rVert \, \lVert z \rVert$$. Với mẫu $$x_1$$ tự tin ở trên, $$p - e_{\hat y} = (-0.10, 0.05, 0.05)$$, có độ dài $$0.12$$. Với mẫu $$x_3$$ không chắc chắn, nó là $$(-0.6, 0.3, 0.3)$$, có độ dài $$0.73$$.
4. **Chọn các vector cách xa nhau.** BADGE dùng cách khởi tạo k-means++ ([[k-Means Clustering]]): mỗi điểm mới được chọn với xác suất tỉ lệ với bình phương khoảng cách tới điểm đã chọn gần nhất.

Vector dài (bất định) và hướng khác nhau (đa dạng) đều được ưu tiên, mà không cần thêm một tham số để cân bằng hai yếu tố.

### Cold start {#the-cold-start}
Ở vòng đầu tiên (cold start, khởi đầu lạnh) chưa có mô hình nào đủ tốt để chấm điểm: một bộ phân loại huấn luyện trên 20 nhãn ngẫu nhiên cho độ bất định không đáng tin, và khi đó uncertainty sampling có thể cứ bám mãi vào một vùng. Những cách khởi đầu phổ biến là một tập khởi đầu ngẫu nhiên, hoặc một lựa chọn chỉ dựa trên tính đa dạng trong không gian embedding đã pretraining: phân cụm pool bằng đặc trưng từ một mô hình [[Transfer Learning|đã pretraining]] hoặc [[Self-Supervised Learning|self-supervised]] rồi gán nhãn cho mẫu gần tâm mỗi cụm nhất. Khi ngân sách rất nhỏ, những mẫu điển hình, mang tính đại diện giúp ích nhiều hơn những mẫu bất định (Hacohen và cộng sự, 2022); độ bất định chỉ trở nên hữu ích khi mô hình đã khá.

## Đánh giá active learning một cách trung thực {#evaluating-active-learning-honestly}

### Lấy mẫu ngẫu nhiên là một baseline mạnh {#random-sampling-is-a-strong-baseline}
Lấy mẫu ngẫu nhiên không bị chệch, tự động đa dạng, khớp với phân phối của tập test và không tốn gì để tính. Nhiều kết quả cải thiện được báo cáo của active learning co lại hoặc biến mất khi baseline được huấn luyện kỹ như phương pháp đang so sánh: có tăng cường dữ liệu (data augmentation), có backbone pretraining tốt, có tận dụng pool theo kiểu semi-supervised, và có tinh chỉnh lại siêu tham số (Munjal và cộng sự, 2022; Lüth và cộng sự, 2023). Mức cải thiện cũng lớn hơn khi dùng batch nhỏ và nhiều vòng so với khi dùng batch lớn, trong khi thực tế thường buộc ta dùng batch lớn. Tất cả những điều này không có nghĩa là active learning không hiệu quả; nó chỉ có nghĩa là mọi khẳng định đều cần phép so sánh dưới đây.

### Quy trình {#the-protocol}
- **Đường cong theo ngân sách nhãn.** Vẽ accuracy trên tập test (hoặc thước đo quan trọng với bạn) theo số nhãn, cho từng chiến lược, từ tập khởi đầu đến hết ngân sách. Một điểm duy nhất tại một mức ngân sách sẽ che mất việc một phương pháp giúp ích lúc đầu nhưng gây hại về sau. Diện tích dưới đường cong, hoặc số nhãn cần để đạt accuracy mục tiêu, là những con số tóm tắt tốt.
- **Mọi thứ khác giữ nguyên.** Cùng mô hình, cùng cách huấn luyện, cùng cách tìm siêu tham số, cùng tập khởi đầu và cùng ngân sách mỗi vòng cho mọi chiến lược, kể cả ngẫu nhiên. Mỗi vòng hãy huấn luyện lại từ cùng một điểm xuất phát thay vì huấn luyện tiếp, trừ khi mọi chiến lược đều làm vậy.
- **Lặp lại với nhiều seed.** Cả tập khởi đầu lẫn tính ngẫu nhiên khi huấn luyện đều làm kết quả dao động, và chênh lệch giữa các chiến lược thường chỉ một hai điểm phần trăm. Chạy nhiều seed cho mỗi chiến lược và báo cáo trung bình kèm sai số chuẩn, tốt nhất là ghép cặp theo tập khởi đầu ([[Experiments and Statistics]]).
- **Một tập test trung thực.** Đánh giá trên một tập test có nhãn, cố định, lấy mẫu ngẫu nhiên và không bao giờ đi vào vòng lặp, và đừng tinh chỉnh siêu tham số bằng những nhãn mà phương pháp sẽ không có khi triển khai thật.

### Độ chệch lấy mẫu {#sampling-bias}
Sau vài vòng, $$\mathcal{L}$$ được rút từ một phân phối do mô hình chọn: nhiều trường hợp sát biên, ít trường hợp dễ, tỉ lệ các lớp bị lệch. Hệ quả:

- Accuracy, calibration và xác suất tiên nghiệm của các lớp ước lượng trên $$\mathcal{L}$$ đều bị chệch. Hãy dùng một tập validation ngẫu nhiên riêng để chọn mô hình và để [[Calibration and Uncertainty|calibration]].
- Bản thân mô hình học được cũng có thể bị chệch: một vùng mà mô hình ban đầu sai một cách tự tin sẽ không bao giờ được truy vấn, nên lỗi đó không bao giờ bị phát hiện. Trộn một phần truy vấn ngẫu nhiên vào mỗi batch giúp phòng tránh điều này.
- Nếu mẫu $$x$$ được truy vấn với xác suất $$q(x)$$, đánh trọng số loss của nó bằng $$1/q(x)$$ sẽ làm loss huấn luyện không chệch so với phân phối của pool (đẳng thức importance weighting trong [[Distribution Shift]]); importance-weighted active learning (Beygelzimer, Dasgupta và Langford, 2009) được xây dựng trên ý này.
- Tập có nhãn được "may đo" cho chính mô hình đã chọn ra nó. Một tập dữ liệu thu thập bằng một kiến trúc không chắc sẽ là tập huấn luyện tốt cho kiến trúc tiếp theo (Lowell và cộng sự, 2019).

## Kết hợp với semi-supervised và self-supervised learning {#combining-with-semi--and-self-supervised-learning}
Active learning bỏ qua phần lớn pool: chỉ những mẫu được truy vấn mới được dùng để huấn luyện. Các phương pháp khác trong chương này tận dụng phần còn lại.

- **Pretraining self-supervised** cung cấp không gian embedding cho giai đoạn cold start, cho core-set và phân cụm, cùng một backbone mạnh, nhờ đó ước lượng độ bất định cũng tốt hơn ([[Self-Supervised Learning]]).
- **Semi-supervised learning** huấn luyện trên pool chưa gán nhãn bằng nhãn giả (pseudo-label) hoặc loss nhất quán (consistency loss) ([[Semi-Supervised Learning]]). Hai cách bổ sung cho nhau: mô hình tự gán nhãn cho những mẫu nó tự tin, còn con người gán nhãn cho những mẫu nó phân vân.
- **Transfer learning** khiến việc huấn luyện lại mỗi vòng trở nên rẻ nếu trong vòng lặp chỉ huấn luyện phần đầu ra hoặc fine-tuning nhẹ ([[Transfer Learning]]).
- **Weak supervision** tạo ra nhãn nhiễu cho rất nhiều mẫu cùng lúc; active learning có thể quyết định ở đâu thì một nhãn do người gán đáng với chi phí bỏ ra ([[Weak Supervision]]).

## Active learning trong thực tế {#active-learning-in-practice}
Trong các dự án gán nhãn thật, lý thuyết phải tính đến những ràng buộc rất thực tế.

- **Kích thước batch và số vòng** do quy trình gán nhãn quyết định: người gán nhãn làm việc theo hàng đợi hàng trăm hoặc hàng nghìn mẫu, và huấn luyện lại mất hàng giờ. Cách làm phổ biến là ít vòng, mỗi vòng một batch lớn và đa dạng.
- **Chi phí khác nhau theo từng mẫu.** Một tài liệu dài tốn công gán nhãn hơn một tài liệu ngắn, và những mẫu bất định thường gán nhãn chậm hơn, kém nhất quán hơn. Chia điểm số cho chi phí kỳ vọng sẽ thay đổi việc mẫu nào đáng hỏi.
- **Chất lượng nhãn.** Những mẫu bất định chính là những mẫu mà người gán nhãn hay bất đồng. Hãy dành ngân sách cho nhiều lượt gán nhãn ở các trường hợp khó và kiểm tra mức đồng thuận ([[Data Quality]]).
- **Gán nhãn có mô hình trong vòng lặp.** Cho người gán nhãn xem dự đoán của mô hình để sửa thì nhanh hơn gán nhãn từ đầu, nhưng dễ khiến họ bị neo theo câu trả lời của mô hình.
- **Khi nào dừng.** Dừng khi hết ngân sách, hoặc khi đường cong trên tập validation ngẫu nhiên đi ngang qua các vòng.

Những ý tưởng này cũng xuất hiện trong pipeline dữ liệu của các mô hình ngôn ngữ lớn. Dữ liệu sở thích của con người cho [[RLHF and DPO|RLHF]] rất đắt, và việc chọn prompt cùng cặp câu trả lời nào để gửi cho người gán nhãn, chẳng hạn những chỗ mà một ensemble các reward model bất đồng, chính là một bài toán active learning. Chọn mẫu fine-tuning từ một kho văn bản lớn chưa gán nhãn theo độ bất định hoặc loss của mô hình cũng mượn chính các điểm số đó, dù không cần hỏi nhãn nào. Và khi một mô hình mạnh được dùng làm người gán nhãn tự động, một cách làm phổ biến là chỉ chuyển cho con người những trường hợp nó kém tự tin hoặc có bất đồng: đó là uncertainty sampling với LLM đóng vai mô hình.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình 3 lớp dự đoán $$(0.50, 0.25, 0.25)$$ cho một mẫu trong pool và $$(0.50, 0.45, 0.05)$$ cho một mẫu khác. Least confidence, margin và entropy, mỗi điểm số ưu tiên mẫu nào?</summary>

Least confidence cho cả hai cùng giá trị $$1 - 0.50 = 0.50$$: hòa nhau. Margin ưu tiên mẫu thứ hai, vì khoảng cách giữa hai lớp đầu chỉ là 0.05 so với 0.25. Entropy ưu tiên mẫu thứ nhất: $$0.5 \cdot 1 + 2 \cdot 0.25 \cdot 2 = 1.5$$ bit, so với khoảng 1.23 bit của mẫu thứ hai (xem [Tính tay bốn dự đoán](#four-predictions-by-hand)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Mọi thành viên của một ensemble đều dự đoán 0.5 cho một mẫu nhị phân. Vì sao BALD cho mẫu này điểm 0, dù entropy dự đoán của nó đạt cực đại?</summary>

BALD chỉ đo phần bất định đến từ sự bất đồng giữa các mô hình hợp lý: entropy tổng (1 bit) trừ entropy trung bình của các thành viên (cũng 1 bit). Ở đây mọi mô hình đều đồng ý rằng mẫu này là một lần tung đồng xu, tức là nhiễu, và bao nhiêu nhãn cũng không xóa được. Nếu các thành viên dự đoán $$(1.0, 0.0, 0.5)$$, entropy tổng vẫn là 1 bit nhưng BALD bằng $$1 - 1/3 = 0.667$$ bit, vì một nhãn sẽ loại được một số mô hình.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn gửi cho người gán nhãn 500 mẫu có entropy cao nhất trong pool và thấy nhiều mẫu gần như là bản sao của cùng một bức ảnh khó. Bạn nên thay đổi gì?</summary>

Hãy chọn cả batch cùng lúc thay vì lấy 500 điểm cao nhất một cách riêng lẻ: kết hợp độ bất định với tính đa dạng, chẳng hạn bằng BADGE, bằng cách chọn core-set (k-center greedy) trong một không gian embedding, hoặc phân cụm các mẫu điểm cao rồi lấy vài mẫu mỗi cụm. Một nhãn cho một nhóm gần trùng nhau thường đã giải quyết được cả nhóm (xem [Lấy top b thì dư thừa](#top-b-queries-are-redundant)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Sau khi active learning đã dùng hết ngân sách, một đồng nghiệp ước lượng accuracy cuối cùng bằng cross-validation trên tập có nhãn. Cách làm này sai ở đâu?</summary>

Tập có nhãn do mô hình chọn ra nên không còn i.i.d.: nó nặng về các trường hợp khó gần biên quyết định và có tỉ lệ lớp bị lệch, nên accuracy đo trên đó không ước lượng được accuracy trên dữ liệu thật. Hãy dùng một tập test cố định, lấy ngẫu nhiên và không bao giờ đi vào vòng lặp (xem [Độ chệch lấy mẫu](#sampling-bias)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một dự án mới có một pool lớn chưa gán nhãn và chưa có nhãn nào. Bạn nên chọn batch đầu tiên để gán nhãn thế nào?</summary>

Đừng chọn theo độ bất định: một mô hình huấn luyện trên vài nhãn cho điểm số không đáng tin. Hãy lấy một tập khởi đầu ngẫu nhiên, hoặc embed pool bằng một mô hình đã pretrain hay self-supervised, phân cụm, rồi gán nhãn mẫu gần tâm mỗi cụm nhất, để những nhãn đầu tiên là các mẫu điển hình và phủ được dữ liệu (xem [Cold start](#the-cold-start)).

</details>

## Tìm hiểu thêm {#learn-more}
- Burr Settles, "Active Learning Literature Survey": bài tổng quan kinh điển về các bối cảnh và chiến lược truy vấn (uncertainty sampling, query by committee, expected model change, đánh trọng số theo mật độ).
- [Lilian Weng, Lil'Log](https://lilianweng.github.io/posts/2022-02-20-active-learning/): bài "Learning with not Enough Data Part 2: Active Learning" trình bày các phương pháp active learning cho mạng sâu, gồm BALD, core-set và BADGE.
- [Houlsby et al., Bayesian Active Learning for Classification and Preference Learning](https://arxiv.org/abs/1112.5745): mục tiêu BALD và cách suy ra nó trong không gian đầu ra.
- [Gal, Islam and Ghahramani, Deep Bayesian Active Learning with Image Data](https://arxiv.org/abs/1703.02910): BALD và các điểm số khác với MC dropout cho mạng sâu.
- [Sener and Savarese, Active Learning for Convolutional Neural Networks: A Core-Set Approach](https://arxiv.org/abs/1708.00489): cách chọn k-center greedy và phân tích của nó.
- Ash et al., "Deep Batch Active Learning by Diverse, Uncertain Gradient Lower Bounds" (BADGE), và Kirsch, van Amersfoort và Gal, "BatchBALD".
