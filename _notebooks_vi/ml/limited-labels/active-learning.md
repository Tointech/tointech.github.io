---
title: Active Learning
subtitle: "Học chủ động"
updated: 2027-01-02
order: 4
tags: [limited-labels, data]
aliases: [Uncertainty Sampling, Query Strategies, Pool-Based Active Learning]
---
> **Vì sao quan trọng?** Dữ liệu chưa gán nhãn thì rẻ, còn nhãn thì đắt: một chuyên gia gán nhãn có thể chỉ làm được vài trăm mẫu mỗi ngày. Active learning (học chủ động) để mô hình tự chọn mẫu nào sẽ được gán nhãn tiếp theo, để ngân sách được dùng cho những mẫu mô hình còn phân vân, hoặc những loại dữ liệu nó chưa từng thấy, chứ không phải cho những mẫu nó đã làm đúng. Làm tốt thì ta đạt cùng accuracy với ít nhãn hơn. Làm cẩu thả thì chẳng hơn gì chọn ngẫu nhiên, và các mẫu có nhãn không còn giống dữ liệu thật nữa.

**Cần biết trước:** [[Entropy]] · [[Mutual Information]] · [[Calibration and Uncertainty]] · [[k-Means Clustering]] · [[Transfer Learning]] · [[Experiments and Statistics]] · [[Semi-Supervised Learning]]<br>**Đọc tiếp:** [[Weak Supervision]] · [[Data Quality]] · [[Distribution Shift]]
{: .nb-path}

## Chọn mẫu nào để gán nhãn {#choosing-which-examples-to-label}
Bạn có một triệu phiếu hỗ trợ khách hàng, ảnh hoặc đoạn âm thanh chưa gán nhãn, và đủ tiền để gán nhãn cho 2,000 mẫu. Cách mặc định là rút ngẫu nhiên 2,000 mẫu. Nhưng phần lớn các mẫu rút ngẫu nhiên là những trường hợp dễ, phổ biến, mà mô hình đã học được ngay từ vài trăm mẫu đầu; các lớp hiếm và những trường hợp lưng chừng dễ gây nhầm lẫn, nơi nhãn bổ sung giúp ích nhiều nhất, chỉ chiếm một phần nhỏ. Nếu cứ 200 phiếu mới có một phiếu báo lỗi bảo mật, thì 2,000 phiếu ngẫu nhiên chỉ chứa khoảng 10 phiếu như vậy. **Active learning** thay việc rút ngẫu nhiên bằng một *chiến lược truy vấn (query strategy)*: mô hình hiện tại xem xét dữ liệu chưa gán nhãn và yêu cầu nhãn cho những mẫu mà nó kỳ vọng sẽ học được nhiều nhất.

Có ba bối cảnh kinh điển. Trong active learning **dựa trên pool (pool-based)**, bối cảnh được dùng gần như ở khắp nơi trong thực tế và cũng là bối cảnh của bài này, ta có sẵn một kho lớn các mẫu chưa gán nhãn (pool) và bộ học chọn mẫu từ đó. Trong cách chọn **theo luồng (stream-based)**, các mẫu đến lần lượt từng cái một và bộ học quyết định ngay tại chỗ có hỏi nhãn hay không (hữu ích khi không thể lưu trữ dữ liệu). Trong **membership query synthesis** (tự tổng hợp truy vấn), bộ học tự tạo ra các đầu vào mới rồi hỏi nhãn của chúng. Cách này hiếm khi được dùng với ảnh hay văn bản, vì một bức ảnh tự tạo thường không cho thấy thứ gì mà con người gọi tên được.

## Vòng lặp dựa trên pool {#the-pool-based-loop}
Ký hiệu: một tập có nhãn $$\mathcal{L}$$ (ban đầu là một *tập khởi đầu (seed set)* nhỏ), một pool chưa gán nhãn $$\mathcal{U}$$, kích thước batch $$b$$ (mỗi lần hỏi bao nhiêu nhãn), và tổng ngân sách nhãn. Ví dụ, với ngân sách 2,000 nhãn, tập khởi đầu 200 mẫu và $$b = 300$$, ta có 6 vòng. Mỗi vòng:

1. Huấn luyện mô hình trên $$\mathcal{L}$$.
2. Tính một điểm số $$a(x)$$ cho mọi $$x \in \mathcal{U}$$, cho biết nhãn của nó sẽ hữu ích đến mức nào. Quy tắc cho ra điểm số này gọi là *acquisition function* (hàm thu nhận).
3. Chọn một batch $$\mathcal{B}$$ gồm $$b$$ mẫu có điểm cao (hoặc các mẫu vừa có điểm cao vừa khác nhau).
4. Nhờ người gán nhãn cho các mẫu đó, rồi chuyển chúng sang: $$\mathcal{L} \leftarrow \mathcal{L} \cup \mathcal{B}$$, $$\mathcal{U} \leftarrow \mathcal{U} \setminus \mathcal{B}$$. Nói bằng lời: thêm batch vào tập có nhãn và bỏ nó khỏi pool.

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
<figcaption>Hình 1. Active learning dựa trên pool. Mỗi vòng huấn luyện lại trên toàn bộ dữ liệu đã có nhãn, chấm điểm cả pool chưa gán nhãn và gửi batch được chọn cho người gán nhãn. Tập test vẫn được chọn ngẫu nhiên, nên accuracy đo trên đó là một ước lượng công bằng cho accuracy trên dữ liệu mới.</figcaption>
</figure>

Các phương pháp active learning khác nhau ở bước 2 và bước 3: chấm điểm một mẫu thế nào, và ghép một batch từ các điểm số ra sao. Vòng lặp này cũng tốn thời gian tính toán. Mỗi vòng phải chạy mô hình một lần trên từng mẫu của pool, tức một triệu lần với pool một triệu mẫu, rồi phải huấn luyện lại. Để tiết kiệm thời gian, người ta dùng ít vòng với batch lớn.

## Uncertainty sampling {#uncertainty-sampling}
**Uncertainty sampling** (lấy mẫu theo độ bất định) là ý tưởng đơn giản nhất: hỏi về những mẫu mà mô hình hiện tại kém chắc chắn nhất. Với một bộ phân loại có phân phối dự đoán $$p(y \mid x)$$ trên $$C$$ lớp, sắp xếp các xác suất từ lớn đến nhỏ và gọi chúng là $$p_{(1)} \ge p_{(2)} \ge \dots$$. Vậy $$p_{(1)}$$ là xác suất của lớp có khả năng nhất và $$p_{(2)}$$ là của lớp đứng thứ hai. Có ba điểm số chuẩn, ứng với least confidence (LC), margin và entropy. Mẫu càng bất định thì điểm càng lớn:

$$
a_{\text{LC}}(x) = 1 - p_{(1)}, \qquad a_{\text{margin}}(x) = -\big(p_{(1)} - p_{(2)}\big), \qquad a_{\text{ent}}(x) = -\sum_{c=1}^{C} p(c \mid x) \log p(c \mid x) .
$$

- **Least confidence** (độ tin cậy thấp nhất) chỉ nhìn vào lớp đứng đầu.
- **Margin** (biên) nhìn vào hai lớp đứng đầu: khoảng cách nhỏ giữa hai lớp tốt nhất nghĩa là mẫu nằm gần biên quyết định giữa chúng. Dấu trừ làm điểm số lớn hơn khi khoảng cách nhỏ hơn.
- **Entropy** ([[Entropy]]) nhìn vào toàn bộ phân phối: nó lớn nhất khi xác suất trải đều trên nhiều lớp. Giá trị cực đại của nó là $$\log C$$, đạt được khi cả $$C$$ lớp có cùng xác suất.

Với hai lớp, cả ba điểm số xếp các mẫu theo cùng một thứ tự. Nếu một lớp có xác suất $$p$$ thì lớp kia có $$1 - p$$, và mỗi điểm số chỉ phụ thuộc vào việc $$p$$ cách 0.5 bao xa: càng gần thì điểm càng cao. Với ba lớp trở lên, các thứ tự có thể khác nhau.

### Tính tay bốn dự đoán {#four-predictions-by-hand}
Một mô hình 3 lớp dự đoán trên bốn mẫu của pool. Entropy tính bằng bit (cực đại $$\log_2 3 \approx 1.585$$):

| mẫu | $$p(y \mid x)$$ | least confidence | margin $$p_{(1)} - p_{(2)}$$ | entropy (bit) |
|---|---|---|---|---|
| $$x_1$$ | (0.90, 0.05, 0.05) | 0.10 | 0.85 | 0.569 |
| $$x_2$$ | (0.48, 0.47, 0.05) | 0.52 | 0.01 | 1.236 |
| $$x_3$$ | (0.40, 0.30, 0.30) | 0.60 | 0.10 | 1.571 |
| $$x_4$$ | (0.60, 0.20, 0.20) | 0.40 | 0.40 | 1.371 |

Cột margin cho chính khoảng cách đó, nên ở cột này số nhỏ nhất ứng với mẫu bất định nhất. Hãy kiểm tra hàng của $$x_3$$, với các xác suất 0.40, 0.30 và 0.30. Least confidence là 1 − 0.40 = 0.60, margin là 0.40 − 0.30 = 0.10, và entropy là

$$
-\big(0.4 \log_2 0.4 + 2 \times 0.3 \log_2 0.3\big) = 0.529 + 2 \times 0.521 = 1.571 .
$$

Thứ hạng, từ bất định nhất trở xuống:

- least confidence: $$x_3, x_2, x_4, x_1$$;
- margin: $$x_2, x_3, x_4, x_1$$;
- entropy: $$x_3, x_4, x_2, x_1$$.

Cả ba đều xếp $$x_1$$ cuối cùng, vì mô hình cho một lớp 90%. Chúng bất đồng về $$x_2$$. Ở mẫu này hai lớp gần như hòa nhau, 0.48 và 0.47, còn lớp thứ ba chỉ có 0.05. Margin xếp $$x_2$$ đứng đầu, vì nhãn của nó sẽ cho biết nó nằm ở phía nào của biên giữa hai lớp này. Entropy xếp nó thứ ba, sau $$x_4$$. Ở $$x_4$$, lớp đầu dẫn trước rõ ràng, 0.60 so với 0.20, nhưng cả ba lớp vẫn có một ít xác suất, và điều này làm entropy tăng. Khi có nhiều lớp, hiệu ứng này mạnh hơn: nhiều xác suất nhỏ cộng lại thành entropy cao, ngay cả khi mô hình đã nghiêng hẳn về một lớp. Trong những trường hợp đó, margin thường là lựa chọn tốt hơn.

<figure class="nb-fig">
<div class="nb-widget" data-widget="softmax" data-config='{"labels":["class 1","class 2","class 3"],"logits":[-0.734,-0.755,-2.996],"temperature":1}'></div>
<figcaption>Thử xem: các logit (điểm số trước softmax) là của x₂, nên các cột hiển thị (0.48, 0.47, 0.05) và entropy 1.24 bit. Nâng lớp 3 lên gần hai lớp kia: entropy tăng dần tới giá trị cực đại 1.58 bit, trong khi khoảng cách giữa hai lớp đầu gần như không đổi. Sau đó hạ temperature, tức con số dùng để chia các logit. Mô hình trở nên tự tin hơn và mọi điểm số bất định đều giảm, dù thứ tự các lớp vẫn như cũ. Vậy các điểm số này phụ thuộc vào việc độ tự tin của mô hình được calibration tốt đến đâu.</figcaption>
</figure>

### Những gì điểm số bất định không phân biệt được {#what-uncertainty-scores-cannot-tell-apart}
Các điểm số này được tính từ xác suất của mô hình, nên chúng chỉ tốt ngang với các xác suất đó. Có ba vấn đề thường gặp.

- **Calibration.** Một mô hình được calibration tốt khi có thể tin vào độ tự tin của nó đúng theo nghĩa đen: trong các câu trả lời nó đưa ra với độ tự tin 80%, khoảng 80% là đúng ([[Calibration and Uncertainty]]). Mạng sâu thường quá tự tin. Điều này không gây hại nếu mọi mẫu đều bị quá tự tin theo cùng một cách, vì active learning chỉ cần đúng *thứ tự*. Nhưng mạng cũng có thể rất tự tin, mà lại sai, trên một đầu vào không giống bất cứ thứ gì nó đã được huấn luyện. Mẫu như vậy nhận điểm bất định thấp và không được chọn, dù nhãn của nó sẽ hữu ích.
- **Nhiễu hay thiếu hiểu biết.** Các xác suất của một mẫu có thể gần bằng nhau vì nó thực sự mơ hồ (một bức ảnh mờ, một phiếu hỗ trợ khớp với hai danh mục, một nhãn mà người gán nhãn không thống nhất) hoặc vì mô hình chưa từng thấy thứ gì giống nó. Nhãn cho loại thứ nhất dạy được rất ít, và pool có thể chứa nhiều mẫu như vậy đến mức chúng dùng hết ngân sách. Xác suất của một mô hình duy nhất trông giống nhau trong cả hai trường hợp. Phần tiếp theo so sánh nhiều mô hình để phân biệt chúng.
- **Điểm ngoại lai.** Mô hình thường không chắc chắn về những đầu vào rác, như file hỏng hay văn bản lạc đề. Chúng không giống thứ gì mà mô hình sẽ gặp khi sử dụng, nên nhãn của chúng bị lãng phí.

## Sự bất đồng giữa các mô hình {#disagreement-between-models}

### Query by committee {#query-by-committee}
**Query by committee** (truy vấn theo hội đồng) huấn luyện một hội đồng gồm $$M$$ mô hình trên $$\mathcal{L}$$ và hỏi nhãn của những mẫu mà chúng bất đồng. Có ba cách thường dùng để có các mô hình khác nhau từ cùng một dữ liệu:

- huấn luyện nhiều lần với các seed ngẫu nhiên khác nhau;
- huấn luyện mỗi mô hình trên một mẫu bootstrap, tức rút từ $$\mathcal{L}$$ có hoàn lại, nên có mẫu xuất hiện hai lần và có mẫu không xuất hiện;
- huấn luyện một mạng với dropout và vẫn bật dropout khi dự đoán, nên mỗi lần chạy tắt những đơn vị khác nhau và đóng vai một mô hình hơi khác (**MC-dropout**).

Mỗi thành viên bỏ phiếu cho lớp mà nó thấy có khả năng nhất. Với $$V(c)$$ là số phiếu cho lớp $$c$$, tỉ lệ phiếu là $$V(c)/M$$, và **entropy phiếu bầu** (vote entropy, VE) là entropy của các tỉ lệ này:

$$
a_{\text{VE}}(x) = -\sum_{c} \frac{V(c)}{M} \log \frac{V(c)}{M} .
$$

Với $$M = 5$$ và ba lớp, phiếu (5, 0, 0) cho 0 bit, (3, 2, 0) cho 0.971 bit và (2, 2, 1) cho 1.522 bit. Với (3, 2, 0), các tỉ lệ là 0.6 và 0.4, và −0.6 log₂ 0.6 − 0.4 log₂ 0.4 = 0.442 + 0.529 = 0.971. Mọi thành viên đều khớp dữ liệu có nhãn, nên ở chỗ chúng bất đồng, dữ liệu này chưa quyết định được câu trả lời, còn một nhãn mới thì có thể.

### BALD {#bald}
Một mô hình có thể cho 50% vì hai lý do khác nhau: mẫu đó mơ hồ, hoặc mô hình chưa học đủ. Chỉ trong trường hợp thứ hai thì thêm nhãn mới có ích. Vài mô hình cùng lúc có thể phân biệt hai trường hợp này.

**Ba mẫu nhị phân, mỗi mẫu ba mô hình.** Các con số là xác suất mà mỗi mô hình gán cho lớp dương:

| mẫu | ba mô hình | trung bình | entropy của trung bình (bit) | trung bình của ba entropy (bit) | hiệu |
|---|---|---|---|---|---|
| $$A$$ | 0.5, 0.5, 0.5 | 0.5 | 1.000 | 1.000 | 0 |
| $$B$$ | 0.95, 0.05, 0.5 | 0.5 | 1.000 | 0.524 | 0.476 |
| $$C$$ | 0.9, 0.9, 0.9 | 0.9 | 0.469 | 0.469 | 0 |

Lấy hàng của $$B$$. Trung bình của 0.95, 0.05 và 0.5 là 0.5, và xác suất 0.5 có entropy 1 bit. Xét riêng, ba mô hình có entropy 0.286, 0.286 và 1 bit, trung bình 0.524. Hiệu là 1 − 0.524 = 0.476.

- $$A$$: mọi mô hình đều nói "như tung đồng xu". Bản thân mẫu này mơ hồ, và thêm nhãn cũng không thay đổi được điều đó. Loại bất định này gọi là **aleatoric** (ngẫu nhiên).
- $$B$$: hai trong ba mô hình rất tự tin, nhưng theo hai hướng ngược nhau. Ít nhất một mô hình sai, và một nhãn sẽ cho biết đó là mô hình nào. Loại bất định mà thêm dữ liệu có thể xóa bỏ gọi là **epistemic** (nhận thức).
- $$C$$: các mô hình đồng ý với nhau và khá tự tin.

Nếu chỉ lấy entropy của trung bình, $$A$$ và $$B$$ sẽ có cùng điểm số, 1 bit. Cột cuối tách được hai mẫu này. Cột đó chính là điểm số của Bayesian active learning by disagreement (BALD; Houlsby và cộng sự, 2011): độ bất định toàn phần trừ đi độ bất định trung bình mà từng mô hình tự có. Lấy $$M$$ mô hình với các tham số $$\theta_1, \dots, \theta_M$$. Chúng có thể được huấn luyện riêng, hoặc đến từ $$M$$ lần chạy MC-dropout, như trong Gal, Islam và Ghahramani (2017). Viết $$H$$ cho entropy, điểm số là

$$
\hat a_{\text{BALD}}(x) = H\Big[\frac{1}{M} \sum_{m=1}^{M} p(y \mid x, \theta_m)\Big] - \frac{1}{M} \sum_{m=1}^{M} H\big[p(y \mid x, \theta_m)\big] .
$$

**Điểm số này từ đâu mà có.** Phần này dùng thông tin tương hỗ ([[Mutual Information]]), đại lượng đo việc biết một đại lượng làm giảm bao nhiêu sự bất định của ta về một đại lượng khác. Ta không biết chắc bộ tham số $$\theta$$ tốt nhất. Dữ liệu có nhãn làm một số giá trị có khả năng hơn các giá trị khác, và $$p(\theta \mid \mathcal{L})$$ là phân phối cho biết mỗi giá trị có khả năng đến mức nào. Một nhãn hữu ích là nhãn cho ta biết nhiều về $$\theta$$. Mức giảm kỳ vọng của độ bất định về $$\theta$$ khi quan sát được nhãn $$y$$ của $$x$$ chính là thông tin tương hỗ giữa $$y$$ và $$\theta$$:

$$
a_{\text{BALD}}(x) = I(y; \theta \mid x, \mathcal{L}) = H[\theta \mid \mathcal{L}] - \mathbb{E}_{y \sim p(y \mid x, \mathcal{L})}\, H[\theta \mid x, y, \mathcal{L}] .
$$

Entropy thứ nhất là độ bất định về $$\theta$$ lúc này. Entropy thứ hai là độ bất định còn lại sau khi thấy $$y$$, lấy trung bình theo các nhãn có thể có của $$x$$. Trong thực tế không tính nổi entropy trên hàng triệu tham số. Nhưng thông tin tương hỗ có tính đối xứng: điều $$y$$ cho biết về $$\theta$$ bằng đúng điều $$\theta$$ cho biết về $$y$$. Vì vậy cùng đại lượng này tính được từ nhãn, vốn chỉ có $$C$$ giá trị:

$$
\begin{aligned}
I(y; \theta \mid x, \mathcal{L}) &= H[y \mid x, \mathcal{L}] - H[y \mid x, \theta, \mathcal{L}] \\
&= H\big[\bar p(y \mid x)\big] - \mathbb{E}_{\theta \sim p(\theta \mid \mathcal{L})}\, H\big[p(y \mid x, \theta)\big] .
\end{aligned}
$$

Ở đây $$\bar p(y \mid x) = \mathbb{E}_{\theta}\, p(y \mid x, \theta)$$ là dự đoán trung bình, lấy theo mọi $$\theta$$ có khả năng. Dòng thứ hai bỏ $$\mathcal{L}$$ khỏi số hạng cuối, vì khi đã biết $$\theta$$, dữ liệu có nhãn không cho biết thêm gì về nhãn của $$x$$. Thay các kỳ vọng bằng trung bình trên $$M$$ mô hình, ta được điểm số ở trên. [[Calibration and Uncertainty]] cũng tách độ bất định toàn phần thành phần aleatoric và phần epistemic theo cách này.

Hình 2 so sánh năm cách chọn trên một bài toán thật, MNIST (ảnh chữ số viết tay), với một CNN nhỏ và MC-dropout. Mạng bắt đầu với 20 ảnh có nhãn và nhận thêm 10 ảnh mỗi vòng. Hai tên trong hình là mới. **Variation ratios** (Var Ratios) là tỉ lệ các lần chạy MC-dropout không bỏ phiếu cho lớp phổ biến nhất. **Mean STD** là độ lệch chuẩn của các xác suất dự đoán qua các lần chạy, lấy trung bình theo các lớp.

<figure class="nb-fig">
<img src="/assets/img/notebook/active-learning-bald-mnist.svg" alt="Accuracy trên tập test tính theo phần trăm, từ 80 đến 100, theo số ảnh đã thu nhận, từ 0 đến 1000, cho năm hàm thu nhận. BALD, Var Ratios và Max Entropy tăng nhanh nhất, đạt khoảng 94% ở 300 ảnh và khoảng 97.5% ở 1000 ảnh. Mean STD và Random chồng lên nhau ở phía dưới, đạt khoảng 93% ở 500 ảnh và khoảng 95% ở 1000 ảnh." width="520" loading="lazy">
<figcaption>Hình 2. Accuracy trên tập test MNIST (trục dọc, %) theo số ảnh thu nhận từ pool (trục ngang) cho năm hàm thu nhận; trừ Random, các hàm đều được tính từ các mẫu MC-dropout. BALD, variation ratios và max entropy đạt accuracy 90% với khoảng một nửa đến hai phần ba số nhãn mà lấy mẫu ngẫu nhiên cần, và đạt 95% với chưa tới một nửa; mean STD hầu như không hơn ngẫu nhiên. Trong khoảng 40 ảnh đầu, các đường cong trùng nhau: mô hình còn quá yếu để chọn tốt (cold start, xem bên dưới). Khoảng cách rộng nhất trong đoạn từ khoảng 50 đến 300 ảnh.
<span class="nb-credit">Nguồn: Gal, Islam &amp; Ghahramani (2017), <a href="https://arxiv.org/abs/1703.02910">Deep Bayesian Active Learning with Image Data</a>, Fig. 1.</span></figcaption>
</figure>

### Expected model change {#expected-model-change}
Một họ phương pháp khác (expected model change, mức thay đổi kỳ vọng của mô hình) hỏi: nếu học được nhãn này thì mô hình sẽ *thay đổi* bao nhiêu? Trong một bước huấn luyện, các tham số di chuyển theo gradient của loss, nên gradient dài hơn nghĩa là thay đổi lớn hơn. Ta chưa biết nhãn. Vì vậy **expected gradient length** (độ dài gradient kỳ vọng, EGL) tính độ dài của gradient cho từng nhãn có thể có $$c$$ rồi lấy trung bình các độ dài này, dùng chính xác suất của mô hình $$p(c \mid x)$$ làm trọng số:

$$
a_{\text{EGL}}(x) = \sum_{c=1}^{C} p(c \mid x)\, \big\lVert \nabla_\theta \ell(x, c; \theta) \big\rVert .
$$

Ở đây $$\ell(x, c; \theta)$$ là loss của mô hình có tham số $$\theta$$ nếu nhãn của $$x$$ là $$c$$, và $$\nabla_\theta$$ là gradient của nó. Điểm số này cần $$C$$ gradient cho mỗi mẫu trong pool, mất nhiều thời gian với mạng sâu. BADGE, được giải thích bên dưới, cũng dùng gradient, nhưng chỉ của lớp cuối.

## Tính đa dạng và tính đại diện {#diversity-and-representativeness}

### Lấy top b thì dư thừa {#top-b-queries-are-redundant}
Điểm số được tính cho từng mẫu riêng lẻ, nhưng nhãn lại được mua theo batch hàng trăm mẫu. Lấy $$b$$ điểm cao nhất thường trả về những mẫu gần trùng lặp: năm mươi bức ảnh hơi khác nhau của cùng một vật thể gây nhầm lẫn, tất cả đều bất định vì cùng một lý do. Sau khi học nhãn của một ảnh, mô hình nhiều khả năng cũng sẽ đúng trên 49 ảnh còn lại. Vì vậy các mẫu trong một batch nên vừa bất định *vừa* khác nhau. (BatchBALD, Kirsch và cộng sự 2019, mở rộng BALD theo hướng này. Nó hỏi *tất cả* nhãn của một batch cùng nhau cho biết bao nhiêu về các tham số, nên một bản gần trùng hầu như không thêm gì vào điểm số.)

Có bao nhiêu mẫu khác giống với mẫu được chọn cũng quan trọng. Nếu nhiều mẫu trong pool nằm gần nó, nhãn của nó giúp ích cho tất cả chúng. Nhãn của một điểm ngoại lai cô lập chỉ giúp được cho chính mẫu đó.

### Chọn core-set {#core-set-selection}
Sener và Savarese (2018) xem việc chọn batch là bài toán phủ pool: chọn batch sao cho mọi điểm trong pool đều có một điểm có nhãn ở gần. Khoảng cách giữa các ảnh thô cho biết rất ít, nên "gần" được đo giữa các embedding $$z(x)$$. Đó là các đặc trưng mà mô hình hiện tại tính ra ở lớp áp chót, ngay trước các điểm số của lớp.

**Trên một đường thẳng.** Pool là $$\{1, 2, 10, 11, 20\}$$, điểm $$\mathcal{L} = \{0\}$$ đã có nhãn, và ta được gán nhãn thêm $$b = 3$$ điểm. Mỗi lần, chọn điểm xa nhất so với mọi điểm đã có nhãn hoặc đã chọn:

1. Lúc này chỉ có 0 có nhãn. Khoảng cách của năm điểm tới nó là 1, 2, 10, 11, 20. Chọn 20.
2. Giờ đo tới điểm gần nhất trong hai điểm 0 và 20. Với các điểm 1, 2, 10, 11, ta được 1, 2, 10, 9: điểm 11 giờ gần 20 hơn là gần 0. Chọn 10.
3. Với các điểm 1, 2, 11, khoảng cách giờ là 1, 2, 1. Chọn 2.

Batch $$\{20, 10, 2\}$$ phủ được cả đường thẳng: giờ không điểm nào cách một điểm đã chọn quá 1. Nếu mô hình bất định nhất ở 10 và 11, uncertainty sampling sẽ tiêu hai trong ba nhãn cho hai điểm kề nhau này.

**Trong trường hợp tổng quát**, ta tìm

$$
\min_{\mathcal{B} : \lvert \mathcal{B} \rvert = b} \; \max_{x \in \mathcal{U} \cup \mathcal{L}} \; \min_{x' \in \mathcal{L} \cup \mathcal{B}} \lVert z(x) - z(x') \rVert .
$$

Hãy đọc từ phải sang trái: lấy khoảng cách từ mỗi điểm tới điểm có nhãn gần nhất, tìm điểm có khoảng cách này lớn nhất, rồi chọn batch làm cho khoảng cách lớn nhất đó nhỏ nhất có thể. Đây là bài toán $$k$$-center. Tìm đúng batch tốt nhất là bài toán NP-khó: chưa ai biết cách giải nhanh, nên với pool lớn sẽ mất quá nhiều thời gian. Quy tắc chọn trong ví dụ thì nhanh, và nó có một bảo đảm. Khoảng cách lớn nhất nó để lại không bao giờ vượt quá hai lần mức tốt nhất có thể.

<figure class="nb-fig">
<img src="/assets/img/notebook/active-learning-core-set-cover.png" alt="Sơ đồ: khoảng hai mươi chấm đỏ rải rác trên mặt phẳng và bốn chấm xanh, mỗi chấm xanh là tâm của một đường tròn đen lớn có cùng bán kính delta s, vẽ bằng một mũi tên. Bốn đường tròn chồng lên nhau cùng chứa mọi chấm đỏ." width="420" loading="lazy">
<figcaption>Hình 3. Điều mà cách chọn core-set nhắm tới. Điểm xanh là điểm có nhãn, điểm đỏ là phần còn lại của pool. Mọi điểm đỏ đều nằm trong khoảng cách δ<sub>s</sub> tới một điểm xanh nào đó. Sener và Savarese chứng minh rằng khi đó loss trung bình trên toàn pool gần với loss trung bình trên các điểm có nhãn. Chênh lệch không quá một hằng số nhân với δ<sub>s</sub>, cộng một số hạng nhỏ dần khi pool lớn lên. Vì vậy một batch làm cho δ<sub>s</sub> nhỏ là một batch tốt, và tìm nó chính là bài toán k-center ở trên.
<span class="nb-credit">Nguồn: Sener &amp; Savarese (2018), <a href="https://arxiv.org/abs/1708.00489">Active Learning for Convolutional Neural Networks: A Core-Set Approach</a>, Fig. 1.</span></figcaption>
</figure>

Core-set hoàn toàn không nhìn vào độ bất định, nên nó cũng tiêu nhãn cho những mẫu mô hình đã làm đúng. Nó phụ thuộc vào embedding: các mẫu giống nhau phải thật sự nằm gần nhau. Ở số chiều rất cao điều này khó hơn, vì khoảng cách giữa các điểm trở nên gần bằng nhau. Và với pool lớn, việc tính mọi khoảng cách này mất nhiều thời gian.

### BADGE {#badge}
Core-set bỏ qua độ bất định, còn điểm số bất định thì bỏ qua sự đa dạng. BADGE (Ash và cộng sự, 2020) kết hợp cả hai bằng cách gán cho mỗi mẫu một vector: dài khi mô hình không chắc chắn, và chỉ theo các hướng khác nhau với các loại mẫu khác nhau. Gradient của lớp cuối là một vector như vậy.

1. **Đoán nhãn.** Ta chưa biết nhãn thật, nên dùng chính dự đoán của mô hình $$\hat y = \arg\max_c p(c \mid x)$$.
2. **Tính gradient mà nhãn đó sẽ tạo ra.** Lớp cuối là một ma trận $$W$$ biến các đặc trưng $$z$$ thành điểm số của các lớp. Với loss cross-entropy, gradient của nó ứng với nhãn $$c$$ là

   $$
   \nabla_W \ell(x, c) = \big(p(\cdot \mid x) - e_c\big)\, z^\top ,
   $$

   trong đó $$p(\cdot \mid x)$$ là vector gồm mọi xác suất dự đoán và $$e_c$$ là vector one-hot của $$c$$, có số 1 ở vị trí $$c$$ và 0 ở các vị trí khác. Trong ngoặc là xác suất dự đoán trừ xác suất thật, gradient đã biết từ bài [[Softmax]]. Dùng $$c = \hat y$$ và viết các phần tử của ma trận này nối tiếp nhau thành một vector dài.
3. **Xem độ dài của nó.** Độ dài là $$\lVert p - e_{\hat y} \rVert \, \lVert z \rVert$$. Với mẫu $$x_1$$ tự tin ở trên, $$p = (0.90, 0.05, 0.05)$$ và $$e_{\hat y} = (1, 0, 0)$$, nên $$p - e_{\hat y} = (-0.10, 0.05, 0.05)$$, có độ dài $$0.12$$. Với mẫu $$x_3$$ không chắc chắn, $$p = (0.40, 0.30, 0.30)$$, và hiệu là $$(-0.6, 0.3, 0.3)$$, có độ dài $$0.73$$.
4. **Chọn các vector cách xa nhau.** BADGE dùng cách khởi tạo k-means++ ([[k-Means Clustering]]): mỗi điểm mới được chọn với xác suất tỉ lệ với bình phương khoảng cách tới điểm đã chọn gần nhất.

Một vector dài thường nằm xa các vector khác, và một vector có hướng khác thường cũng vậy. Vì vậy chỉ một quy tắc này đã ưu tiên cả mẫu bất định lẫn mẫu khác nhau, và không cần thêm một siêu tham số để đặt mỗi yếu tố được tính bao nhiêu.

### Cold start {#the-cold-start}
Ở những vòng đầu chưa có mô hình nào đủ tốt để chấm điểm. Tình trạng này gọi là **cold start** (khởi đầu lạnh). Một bộ phân loại huấn luyện trên 20 nhãn ngẫu nhiên thường sai về chỗ nào nó không chắc chắn, và khi đó uncertainty sampling có thể cứ hỏi mãi về một phần nhỏ của dữ liệu. Có hai cách khởi đầu phổ biến. Một là lấy một tập khởi đầu ngẫu nhiên. Cách kia dùng đặc trưng từ một mô hình [[Transfer Learning|đã pretrain]] hoặc [[Self-Supervised Learning|self-supervised]]: phân cụm pool bằng các đặc trưng này rồi gán nhãn cho mẫu gần tâm mỗi cụm nhất. Khi ngân sách rất nhỏ, những mẫu điển hình như vậy giúp ích nhiều hơn những mẫu bất định (Hacohen và cộng sự, 2022). Độ bất định trở nên hữu ích về sau, khi mô hình đã khá chính xác.

## Đánh giá active learning một cách trung thực {#evaluating-active-learning-honestly}

### Lấy mẫu ngẫu nhiên là một baseline mạnh {#random-sampling-is-a-strong-baseline}
Để biết active learning có giúp ích không, hãy so nó với việc gán nhãn cùng số mẫu chọn ngẫu nhiên. Cách này khó vượt qua. Các mẫu ngẫu nhiên giống với dữ liệu thật, khác nhau, và việc chọn chúng không cần tính toán gì.

Nhiều kết quả cải thiện được báo cáo của active learning co lại hoặc biến mất khi baseline ngẫu nhiên được huấn luyện kỹ như vậy: có tăng cường dữ liệu (data augmentation), có backbone pretrain tốt, có loss semi-supervised trên pool, và có tinh chỉnh lại siêu tham số (Munjal và cộng sự, 2022; Lüth và cộng sự, 2023). Mức cải thiện cũng lớn hơn khi dùng batch nhỏ và nhiều vòng, trong khi các dự án thật thường dùng batch lớn. Active learning vẫn có thể hiệu quả, nhưng mỗi khẳng định đều cần phép so sánh dưới đây.

### Quy trình {#the-protocol}
- **Đường cong theo ngân sách nhãn.** Vẽ accuracy trên tập test (hoặc thước đo quan trọng với bạn) theo số nhãn, cho từng chiến lược, từ tập khởi đầu đến hết ngân sách. Một điểm duy nhất tại một mức ngân sách sẽ che mất việc một phương pháp giúp ích lúc đầu nhưng gây hại về sau. Để tóm tắt một đường cong bằng một con số, hãy báo cáo số nhãn nó cần để đạt một accuracy chọn trước, hoặc diện tích dưới đường cong, lớn khi accuracy tăng sớm.
- **Mọi thứ khác giữ nguyên.** Dùng cùng mô hình, cùng cách huấn luyện, cùng cách tìm siêu tham số, cùng tập khởi đầu và cùng ngân sách mỗi vòng cho mọi chiến lược, kể cả ngẫu nhiên. Có người mỗi vòng huấn luyện lại từ cùng các trọng số ban đầu, có người huấn luyện tiếp từ vòng trước. Cách nào cũng được, nhưng mọi chiến lược phải làm giống nhau.
- **Lặp lại với nhiều seed.** Cả tập khởi đầu lẫn tính ngẫu nhiên khi huấn luyện đều làm kết quả dao động, và các chiến lược thường chỉ chênh nhau một hai điểm phần trăm. Hãy chạy mỗi chiến lược nhiều lần và báo cáo trung bình kèm sai số chuẩn. Nếu được, hãy cho mọi chiến lược dùng cùng các tập khởi đầu và so sánh chúng trên từng tập khởi đầu, vì cách này loại bỏ phần khác biệt đến từ tập khởi đầu ([[Experiments and Statistics]]).
- **Một tập test trung thực.** Đánh giá trên một tập test có nhãn, cố định, lấy mẫu ngẫu nhiên và không bao giờ đi vào vòng lặp, và đừng tinh chỉnh siêu tham số bằng những nhãn thêm mà một dự án thật với ngân sách này sẽ không có.

### Độ chệch lấy mẫu {#sampling-bias}
Sau vài vòng, tập có nhãn $$\mathcal{L}$$ không còn giống dữ liệu thật, vì mô hình đã chọn nó. Nó có nhiều mẫu gần biên quyết định và ít mẫu dễ, và các lớp xuất hiện với tỉ lệ sai. Điều này có bốn hệ quả:

- Đừng đo accuracy, calibration hay mức phổ biến của từng lớp trên $$\mathcal{L}$$. Chẳng hạn accuracy thường sẽ ra quá thấp, vì $$\mathcal{L}$$ chứa quá nhiều mẫu khó. Hãy dùng một tập validation ngẫu nhiên riêng để chọn mô hình và để [[Calibration and Uncertainty|calibration]].
- Một số lỗi có thể không bao giờ bị phát hiện. Nếu mô hình ban đầu sai nhưng tự tin về một loại đầu vào, uncertainty sampling không bao giờ hỏi về loại đó. Để phòng tránh, hãy chọn ngẫu nhiên một phần của mỗi batch.
- Nếu các mẫu được chọn với xác suất đã biết, ta có thể hiệu chỉnh loss huấn luyện. Giả sử một mẫu khó được chọn với xác suất 0.5 và một mẫu dễ với xác suất 0.01. Khi đó mỗi mẫu dễ được chọn đại diện cho khoảng 100 mẫu dễ trong pool, còn mỗi mẫu khó đại diện cho 2, nên ta nhân loss của chúng với 100 và 2. Nói chung, một mẫu được chọn với xác suất $$q(x)$$ nhận trọng số $$1/q(x)$$, và tính trung bình thì loss huấn luyện khi đó bằng loss trên toàn pool. Đây là importance weighting (đánh trọng số theo tầm quan trọng) trong [[Distribution Shift]], và importance-weighted active learning (Beygelzimer, Dasgupta và Langford, 2009) được xây dựng trên ý này.
- Tập có nhãn hợp với chính mô hình đã chọn ra nó. Nếu sau này bạn huấn luyện một kiến trúc khác trên đó, nó có thể không tốt hơn một tập ngẫu nhiên, hoặc còn tệ hơn (Lowell và cộng sự, 2019).

## Kết hợp với semi-supervised và self-supervised learning {#combining-with-semi--and-self-supervised-learning}
Active learning bỏ qua phần lớn pool: chỉ những mẫu được truy vấn mới được dùng để huấn luyện. Các phương pháp khác trong chương này tận dụng phần còn lại.

- **Pretrain self-supervised** trên toàn pool cho ta một backbone trước khi có nhãn nào. Embedding của nó dùng được cho việc phân cụm ở giai đoạn cold start và cho cách chọn core-set, và một mô hình xây trên nó chính xác hơn khi có ít nhãn ([[Self-Supervised Learning]]).
- **Semi-supervised learning** huấn luyện trên pool chưa gán nhãn bằng nhãn giả (pseudo-label, chính các dự đoán tự tin của mô hình) hoặc loss nhất quán (consistency loss, hai phiên bản của một đầu vào phải có cùng dự đoán; [[Semi-Supervised Learning]]). Hai cách bổ sung cho nhau: mô hình tự gán nhãn cho những mẫu nó tự tin, còn con người gán nhãn cho những mẫu nó phân vân.
- **Transfer learning** khiến việc huấn luyện lại mỗi vòng trở nên rẻ, nếu chỉ huấn luyện lớp cuối đặt trên một backbone đã pretrain và đóng băng ([[Transfer Learning]]).
- **Weak supervision** tạo ra nhãn cho rất nhiều mẫu cùng lúc, chẳng hạn bằng các quy tắc đơn giản viết tay, nhưng một số nhãn đó sai. Active learning có thể quyết định ở đâu thì một nhãn do người gán đáng với chi phí bỏ ra ([[Weak Supervision]]).

## Active learning trong thực tế {#active-learning-in-practice}
Trong một dự án thật, cách con người gán nhãn cũng quan trọng.

- **Kích thước batch và số vòng** do quy trình gán nhãn quyết định: người gán nhãn làm việc theo hàng đợi hàng trăm hoặc hàng nghìn mẫu, và huấn luyện lại mất hàng giờ. Vì vậy phần lớn dự án dùng ít vòng, mỗi vòng một batch lớn và đa dạng.
- **Chi phí khác nhau theo từng mẫu.** Một tài liệu dài tốn công gán nhãn hơn một tài liệu ngắn, và những mẫu bất định thường gán nhãn chậm hơn, kém nhất quán hơn. Có thể chia điểm số cho chi phí dự kiến. Khi đó một mẫu có điểm 0.6 và mất 3 phút được tính 0.2 mỗi phút, còn một mẫu có điểm 0.4 và mất 1 phút được tính 0.4, nên mẫu thứ hai là lựa chọn tốt hơn.
- **Chất lượng nhãn.** Những mẫu mà mô hình không chắc chắn thường cũng là những mẫu con người bất đồng. Hãy dự trù để nhiều người cùng gán nhãn các trường hợp khó, và kiểm tra xem họ đồng ý với nhau thường xuyên đến mức nào ([[Data Quality]]).
- **Gán nhãn có mô hình trong vòng lặp.** Cho người gán nhãn xem dự đoán của mô hình để sửa thì nhanh hơn gán nhãn từ đầu. Nhưng khi đó người ta có xu hướng chấp nhận câu trả lời của mô hình, kể cả khi nó sai.
- **Khi nào dừng.** Dừng khi hết ngân sách, hoặc khi accuracy trên một tập validation chọn ngẫu nhiên không còn tăng qua các vòng.

Những ý tưởng này cũng xuất hiện trong pipeline dữ liệu của các mô hình ngôn ngữ lớn. Ba ví dụ:

- **Sở thích của con người.** Trong [[RLHF and DPO|RLHF]], người ta đọc hai câu trả lời cho cùng một prompt và nói câu nào tốt hơn, và một reward model học cách dự đoán lựa chọn của họ. Những đánh giá này rất đắt. Có thể huấn luyện nhiều reward model và chỉ hỏi con người về những cặp mà các mô hình bất đồng, tức là query by committee.
- **Chọn văn bản huấn luyện.** Từ một kho văn bản lớn, có thể chọn để fine-tune những văn bản mà mô hình bất định nhất hoặc có loss cao nhất. Các điểm số vẫn là như vậy, dù không ai được hỏi nhãn.
- **Mô hình ngôn ngữ làm người gán nhãn.** Một mô hình ngôn ngữ mạnh gán nhãn cho mọi mẫu, và con người chỉ kiểm tra những mẫu mà nó không chắc chắn, hoặc những mẫu mà nhiều lần chạy cho câu trả lời khác nhau. Đây là uncertainty sampling, với mô hình ngôn ngữ đóng vai mô hình.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình 3 lớp dự đoán $$(0.50, 0.25, 0.25)$$ cho một mẫu trong pool và $$(0.50, 0.45, 0.05)$$ cho một mẫu khác. Least confidence, margin và entropy, mỗi điểm số ưu tiên mẫu nào?</summary>

Least confidence cho cả hai cùng giá trị $$1 - 0.50 = 0.50$$: hòa nhau. Margin ưu tiên mẫu thứ hai, vì khoảng cách giữa hai lớp đầu chỉ là 0.05 so với 0.25. Entropy ưu tiên mẫu thứ nhất: $$0.5 \cdot 1 + 2 \cdot 0.25 \cdot 2 = 1.5$$ bit, so với khoảng 1.23 bit của mẫu thứ hai (xem [Tính tay bốn dự đoán](#four-predictions-by-hand)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Mọi thành viên của một ensemble đều dự đoán 0.5 cho một mẫu nhị phân. Vì sao BALD cho mẫu này điểm 0, dù entropy dự đoán của nó đạt cực đại?</summary>

BALD chỉ đo phần bất định đến từ sự bất đồng giữa các mô hình: entropy tổng (1 bit) trừ entropy trung bình của các thành viên (cũng 1 bit). Ở đây mọi mô hình đều đồng ý rằng mẫu này là một lần tung đồng xu, tức là nhiễu, và bao nhiêu nhãn cũng không xóa được. Nếu các thành viên dự đoán $$(1.0, 0.0, 0.5)$$, trung bình vẫn là 0.5 và entropy tổng vẫn là 1 bit. Nhưng entropy của các thành viên sẽ là 0, 0 và 1 bit, trung bình 1/3, nên BALD bằng $$1 - 1/3 = 0.667$$ bit. Ở đây nhãn có ích, vì nó cho thấy một trong hai thành viên chắc chắn kia đã sai.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn gửi cho người gán nhãn 500 mẫu có entropy cao nhất trong pool và thấy nhiều mẫu gần như là bản sao của cùng một bức ảnh khó. Bạn nên thay đổi gì?</summary>

Hãy chọn những mẫu vừa bất định vừa khác nhau. Bạn có thể dùng BADGE, hoặc phân cụm các mẫu điểm cao rồi lấy vài mẫu mỗi cụm, hoặc chọn trong số đó những mẫu cách xa nhau nhất trong một không gian embedding, như trong cách chọn core-set. Sau một nhãn cho một nhóm gần trùng nhau, mô hình thường cũng đúng trên các mẫu còn lại (xem [Lấy top b thì dư thừa](#top-b-queries-are-redundant)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Sau khi active learning đã dùng hết ngân sách, một đồng nghiệp ước lượng accuracy cuối cùng bằng cross-validation trên tập có nhãn. Cách làm này sai ở đâu?</summary>

Tập có nhãn không phải là một mẫu ngẫu nhiên của dữ liệu thật, vì mô hình đã chọn nó. Nó có quá nhiều trường hợp khó gần biên, và các lớp xuất hiện với tỉ lệ sai. Vì vậy accuracy đo trên đó không ước lượng được accuracy trên dữ liệu thật. Hãy dùng một tập test cố định, lấy ngẫu nhiên và không bao giờ đi vào vòng lặp (xem [Độ chệch lấy mẫu](#sampling-bias)).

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
