---
title: Causal Inference
subtitle: "Suy luận nhân quả"
updated: 2027-01-01
order: 7
tags: [probability, statistics, causality]
aliases: [Causality, Confounding, A/B Testing, Randomized Experiments]
---

> **Vì sao quan trọng?** Mô hình dự đoán trả lời câu hỏi "những gì thường đi cùng nhau?". Phần lớn quyết định lại cần câu trả lời cho "nếu tôi thay đổi điều này thì sao?". Hai câu trả lời có thể khác nhau đến mức cùng một loại thuốc trông có lợi trong phân tích này và có hại trong phân tích kia. Để trả lời câu hỏi thứ hai, bạn cần một thiết kế nghiên cứu giúp các nhóm so sánh được với nhau. Chỉ thu thập thêm dữ liệu thì không đủ.

**Cần biết trước:** [[Random Variables and Distributions]] · [[Expectation and Variance]] · [[Bayes' Theorem]]<br>**Đọc tiếp:** [[Experiments and Statistics]] · [[Evaluating Prediction Models in Practice]] · [[Fairness in Machine Learning]]
{: .nb-path}

## Cùng một dữ liệu có thể cho hai câu trả lời {#the-same-data-can-give-two-answers}

Hai nhóm người có thể khác nhau ở nhiều điểm, không chỉ ở cách điều trị họ nhận. Nếu chỉ so sánh trực tiếp, bạn có thể đang đo những khác biệt kia, dù có bao nhiêu dữ liệu đi nữa. Đây là một trường hợp có thật.

Liệu pháp hormone sau mãn kinh có bảo vệ tim không? Các nghiên cứu quan sát lớn từng nói là có. Trong Nurses' Health Study, phụ nữ đang dùng liệu pháp có **tỉ số nguy cơ (hazard ratio)** mắc bệnh mạch vành là 0.68 so với phụ nữ chưa từng dùng: biến cố xảy ra với tốc độ thấp hơn 32%. Sau đó, một thử nghiệm tên là Women's Health Initiative chia ngẫu nhiên phụ nữ vào nhóm dùng liệu pháp hoặc giả dược. Trong hai năm đầu, tỉ số nguy cơ là 1.68: bệnh tim nhiều hơn chứ không ít hơn.

Lời giải thích quen thuộc là những người chọn liệu pháp vốn đã khỏe hơn từ đầu. Hernán và cộng sự (2008) kiểm tra một lời giải thích khác. Họ lấy *đúng* dữ liệu quan sát đó và phân tích như một thử nghiệm: so sánh những phụ nữ vừa *bắt đầu* liệu pháp với những phụ nữ tương tự không bắt đầu. Phần lớn mâu thuẫn biến mất (Hình 1).

<figure class="nb-fig">
<svg viewBox="0 0 660 270" width="660" role="img" aria-label="Biểu đồ forest của năm tỉ số nguy cơ bệnh mạch vành khi dùng liệu pháp hormone: cohort đã công bố 0.68, thử nghiệm hai năm đầu 1.68, cohort phân tích như thử nghiệm hai năm đầu 1.42, thử nghiệm tám năm 1.24, cohort như thử nghiệm tám năm 1.00">
<line class="grid" x1="262.0" y1="24" x2="262.0" y2="228"/>
<text class="ts tc" x="262" y="244">0.5</text>
<line class="grid" x1="334.1" y1="24" x2="334.1" y2="228"/>
<text class="ts tc" x="334.1" y="244">0.75</text>
<line class="cm dash" x1="385.3" y1="24" x2="385.3" y2="228"/>
<text class="ts tc" x="385.3" y="244">1</text>
<line class="grid" x1="457.4" y1="24" x2="457.4" y2="228"/>
<text class="ts tc" x="457.4" y="244">1.5</text>
<line class="grid" x1="508.6" y1="24" x2="508.6" y2="228"/>
<text class="ts tc" x="508.6" y="244">2</text>
<line class="grid" x1="548.3" y1="24" x2="548.3" y2="228"/>
<text class="ts tc" x="548.3" y="244">2.5</text>
<line class="ax" x1="262.0" y1="228" x2="562.0" y2="228"/>
<text class="ts tc" x="323.7" y="16">ít bệnh hơn</text>
<text class="ts tc" x="473.7" y="16">nhiều bệnh hơn</text>
<text class="t" x="4" y="44">Cohort, như đã công bố</text>
<text class="ts" x="4" y="58">đang dùng so với chưa từng dùng</text>
<line class="c2 thick" x1="279.0" y1="44" x2="352.2" y2="44"/><circle class="f2" cx="316.7" cy="44" r="5"/>
<text class="t" x="576" y="48">0.68</text>
<text class="t" x="4" y="84">Thử nghiệm, 2 năm đầu</text>
<text class="ts" x="4" y="98">ngẫu nhiên hóa (WHI)</text>
<line class="c1 thick" x1="410.2" y1="84" x2="544.7" y2="84"/><circle class="f1" cx="477.6" cy="84" r="5"/>
<text class="t" x="576" y="88">1.68</text>
<text class="t" x="4" y="124">Cohort như thử nghiệm, 2 năm đầu</text>
<text class="ts" x="4" y="138">bắt đầu dùng so với không</text>
<line class="c3 thick" x1="370.5" y1="124" x2="525.6" y2="124"/><circle class="f3" cx="447.7" cy="124" r="5"/>
<text class="t" x="576" y="128">1.42</text>
<text class="t" x="4" y="164">Thử nghiệm, 8 năm</text>
<text class="ts" x="4" y="178">ngẫu nhiên hóa (WHI)</text>
<line class="c1 thick" x1="379.9" y1="164" x2="468.9" y2="164"/><circle class="f1" cx="423.6" cy="164" r="5"/>
<text class="t" x="576" y="168">1.24</text>
<text class="t" x="4" y="204">Cohort như thử nghiệm, 8 năm</text>
<text class="ts" x="4" y="218">bắt đầu dùng so với không</text>
<line class="c3 thick" x1="341.1" y1="204" x2="429.2" y2="204"/><circle class="f3" cx="385.3" cy="204" r="5"/>
<text class="t" x="576" y="208">1.00</text>
<text class="t tc" x="412" y="264">tỉ số nguy cơ (thang log)</text>
</svg>
<figcaption>Hình 1. Liệu pháp hormone và bệnh mạch vành: tỉ số nguy cơ kèm khoảng tin cậy 95%. Cam: nghiên cứu theo dõi (cohort) như đã công bố. Xanh dương: thử nghiệm ngẫu nhiên. Xanh lá: vẫn cohort đó, nhưng phân tích giống thử nghiệm.
<span class="nb-credit">Dữ liệu: Hernán et al. (2008), <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC3731075/">Observational Studies Analyzed Like Randomized Experiments</a>. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

Một vấn đề của phép so sánh ban đầu: nếu liệu pháp làm tăng nguy cơ ngay từ sớm, những phụ nữ gặp hại trong vài tháng đầu sẽ không còn là "người đang dùng", và những người vẫn dùng nhiều năm sau là những người đã vượt qua được. Thêm bao nhiêu biến cũng không sửa được điều đó. Phải đặt câu hỏi theo cách khác.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/causal-inference.svg" alt="" width="120" height="84">
<div markdown="1">

**A thắng cả hai lần.** Các nhóm không giống nhau thậm chí có thể đảo ngược câu trả lời. Trong một nghiên cứu khác, cách chữa A tốt hơn B với sỏi thận nhỏ. Nó cũng tốt hơn với sỏi lớn. Khi tính chung mọi bệnh nhân, B vẫn có thể vượt lên không?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="simpson" data-config='{}'></div>
<figcaption>Số liệu thật từ 700 bệnh nhân. Mỗi khối cao bằng tỉ lệ thành công và rộng bằng tỉ lệ bệnh nhân của nó. Đường xanh lá là tỉ lệ của mọi bệnh nhân gộp lại. Bấm nút để cho hai cách chữa cùng một cơ cấu bệnh nhân.</figcaption>
</figure>

Bạn thấy gì?

- **Có, B vẫn có thể.** Lúc đầu B dẫn trước, 83% so với 78%, dù A cao hơn ở cả khối xanh dương lẫn khối cam.
- **Hãy nhìn độ rộng.** A chủ yếu được dùng cho sỏi lớn, tức các ca khó. B chủ yếu nhận sỏi nhỏ.
- **Khi cơ cấu như nhau, A dẫn trước.** Không khối nào thay đổi chiều cao. Chỉ có phép so sánh trở nên công bằng.

Bảng số liệu của hình này nằm [ở phần sau của bài](#adjusting-by-hand).

## Tác động là gì {#what-an-effect-is}

Gọi $$T$$ là **can thiệp (treatment)** (1 hoặc 0) và $$Y$$ là kết quả. Mỗi người có hai **kết quả tiềm năng (potential outcomes)**: $$Y(1)$$ nếu được can thiệp và $$Y(0)$$ nếu không. Tác động lên người đó là $$Y(1) - Y(0)$$. Ta luôn chỉ thấy một trong hai, nên không bao giờ quan sát được tác động lên một cá nhân. Còn trung bình thì có thể ước lượng, chẳng hạn **tác động trung bình (average treatment effect)** $$\mathbb{E}[Y(1) - Y(0)]$$.

So sánh thẳng hai nhóm sẽ trộn lẫn hai thứ: hiệu quả thật của cách chữa, và sự khác biệt đã có từ trước khi bất kỳ ai được chữa. Phần thứ hai gọi là **thiên lệch chọn mẫu** (selection bias).

Dưới đây là một ví dụ tự đặt ra. Một bệnh viện dùng cách chữa mới chủ yếu cho những bệnh nhân nặng nhất. Trong nhóm được chữa, 60% khỏi bệnh; trong nhóm không được chữa, 80% khỏi bệnh. Cách chữa trông có vẻ gây hại. Nhưng giả sử ta biết được rằng nếu không chữa, chỉ 50% bệnh nhân trong nhóm được chữa sẽ khỏi. Khi đó hiệu −20 điểm tách thành hai phần:

- **Tác động lên nhóm được chữa:** $$60 - 50 = +10$$ điểm. Cách chữa có ích.
- **Thiên lệch chọn mẫu:** $$50 - 80 = -30$$ điểm. Nhóm được chữa vốn đã bệnh nặng hơn từ đầu.

Cách tách này dùng được trong trường hợp tổng quát. Cộng và trừ $$\mathbb{E}[Y(0) \mid T = 1]$$, tức kết quả mà nhóm được can thiệp *đáng lẽ đã có* nếu không can thiệp (con số 50% trong ví dụ):

$$
\underbrace{\mathbb{E}[Y \mid T{=}1] - \mathbb{E}[Y \mid T{=}0]}_{\text{what you see}}
= \underbrace{\mathbb{E}[Y(1) - Y(0) \mid T{=}1]}_{\text{effect on the treated}}
+ \underbrace{\mathbb{E}[Y(0) \mid T{=}1] - \mathbb{E}[Y(0) \mid T{=}0]}_{\text{selection bias}} .
$$

Số hạng thứ hai (độ chệch do lựa chọn, selection bias) hỏi: hai nhóm có vốn đã khác nhau không? Nó chứa một kết quả không ai nhìn thấy, nên chỉ riêng dữ liệu không thể cho thấy nó bằng 0. Mọi phương pháp dưới đây đều là một lập luận về số hạng đó.

### Hiệu chỉnh bằng tay {#adjusting-by-hand}

Nếu biết điều gì làm hai nhóm khác nhau, bạn có thể so sánh những trường hợp giống nhau. Một nghiên cứu kinh điển so sánh hai cách chữa sỏi thận (Charig et al., 1986): mổ mở (A) và một thủ thuật ít xâm lấn hơn (B).

| | A | B |
|---|---|---|
| Sỏi nhỏ | 81/87 = **93%** | 234/270 = 87% |
| Sỏi lớn | 192/263 = **73%** | 55/80 = 69% |
| Tất cả | 273/350 = 78% | 289/350 = **83%** |

A tốt hơn với sỏi nhỏ và cũng tốt hơn với sỏi lớn, vậy mà tính chung thì B trông tốt hơn. Đây là **nghịch lý Simpson**. Bác sĩ dùng A chủ yếu cho ca khó, nên hàng cuối so sánh bệnh nhân không kém gì so sánh cách chữa. Kích thước sỏi là **biến gây nhiễu (confounder)**: nó ảnh hưởng đến cả việc chọn cách chữa lẫn kết quả.

Để sửa, hãy cho hai cách chữa cùng một tỉ lệ bệnh nhân. Trong toàn bộ 700 người, 51% có sỏi nhỏ:

$$
0.51 \times 0.931 + 0.49 \times 0.730 = 0.833 \ \text{(A)}, \qquad
0.51 \times 0.867 + 0.49 \times 0.688 = 0.779 \ \text{(B)} .
$$

Giờ A dẫn trước khoảng 5 điểm. Đây là **hiệu chỉnh (adjustment)**: so sánh bên trong từng nhóm, rồi lấy trung bình các nhóm theo tỉ lệ của chúng trong toàn bộ quần thể. Nó dựa vào ba điều.

- **Không có confounder chưa đo.** Giữa những bệnh nhân có sỏi như nhau, việc chọn cách chữa không liên quan gì đến khả năng khỏi của họ. Bảng số không thể cho bạn biết điều này có đúng không.
- **Có chồng lấp (overlap).** Loại bệnh nhân nào cũng có lúc được chữa bằng A, có lúc bằng B. Nếu không ai trên 85 tuổi từng được mổ, dữ liệu không nói gì về việc mổ cho họ.
- **Can thiệp rõ ràng và chỉ tác động lên chính người đó.** "Giảm 5 kg" không phải một can thiệp duy nhất: ăn kiêng, phẫu thuật và bệnh tật có tác động khác nhau. Và can thiệp cho người này không được làm thay đổi kết quả của người khác, như vắc-xin vẫn làm.

## Nên hiệu chỉnh theo biến nào {#which-variables-to-adjust-for}

"Hiệu chỉnh theo mọi thứ bạn có" là lời khuyên phổ biến, và nó sai. Hãy vẽ một đồ thị với một mũi tên cho mỗi nguyên nhân trực tiếp, rồi xem vai trò của từng biến (Hình 2).

<figure class="nb-fig">
<svg viewBox="0 0 540 210" width="540" role="img" aria-label="Ba đồ thị nhân quả nhỏ với can thiệp T và kết quả Y. Confounder: Z trỏ tới T và Y. Mediator: T trỏ tới Z, Z trỏ tới Y. Collider: T và Y cùng trỏ tới Z">
<text class="tb tc" x="80" y="20">Confounder</text>
<text class="ts tc" x="80" y="198">hiệu chỉnh</text>
<line class="ax" x1="44.0" y1="150.0" x2="108.0" y2="150.0"/><path d="M115.0,150.0 L108.0,154.0 L108.0,146.0 Z" fill="currentColor" fill-opacity="0.7"/>
<line class="ax" x1="70.5" y1="92.8" x2="42.3" y2="130.7"/><path d="M38.1,136.4 L39.1,128.3 L45.5,133.1 Z" fill="currentColor" fill-opacity="0.7"/>
<line class="ax" x1="89.5" y1="92.8" x2="117.7" y2="130.7"/><path d="M121.9,136.4 L114.5,133.1 L120.9,128.3 Z" fill="currentColor" fill-opacity="0.7"/>
<circle class="c1" cx="28" cy="150" r="15"/><text class="t tc" x="28" y="154.5">T</text>
<circle class="c1" cx="132" cy="150" r="15"/><text class="t tc" x="132" y="154.5">Y</text>
<circle class="c2" cx="80" cy="80" r="15"/><text class="t tc" x="80" y="84.5">Z</text>
<text class="tb tc" x="270" y="20">Mediator</text>
<text class="ts tc" x="270" y="198">để yên</text>
<line class="ax" x1="234.0" y1="150.0" x2="298.0" y2="150.0"/><path d="M305.0,150.0 L298.0,154.0 L298.0,146.0 Z" fill="currentColor" fill-opacity="0.7"/>
<line class="ax" x1="227.5" y1="137.2" x2="255.7" y2="99.3"/><path d="M259.9,93.6 L258.9,101.7 L252.5,96.9 Z" fill="currentColor" fill-opacity="0.7"/>
<line class="ax" x1="279.5" y1="92.8" x2="307.7" y2="130.7"/><path d="M311.9,136.4 L304.5,133.1 L310.9,128.3 Z" fill="currentColor" fill-opacity="0.7"/>
<circle class="c1" cx="218" cy="150" r="15"/><text class="t tc" x="218" y="154.5">T</text>
<circle class="c1" cx="322" cy="150" r="15"/><text class="t tc" x="322" y="154.5">Y</text>
<circle class="c2" cx="270" cy="80" r="15"/><text class="t tc" x="270" y="84.5">Z</text>
<text class="tb tc" x="460" y="20">Collider</text>
<text class="ts tc" x="460" y="198">để yên</text>
<line class="ax" x1="424.0" y1="150.0" x2="488.0" y2="150.0"/><path d="M495.0,150.0 L488.0,154.0 L488.0,146.0 Z" fill="currentColor" fill-opacity="0.7"/>
<line class="ax" x1="417.5" y1="137.2" x2="445.7" y2="99.3"/><path d="M449.9,93.6 L448.9,101.7 L442.5,96.9 Z" fill="currentColor" fill-opacity="0.7"/>
<line class="ax" x1="502.5" y1="137.2" x2="474.3" y2="99.3"/><path d="M470.1,93.6 L477.5,96.9 L471.1,101.7 Z" fill="currentColor" fill-opacity="0.7"/>
<circle class="c1" cx="408" cy="150" r="15"/><text class="t tc" x="408" y="154.5">T</text>
<circle class="c1" cx="512" cy="150" r="15"/><text class="t tc" x="512" y="154.5">Y</text>
<circle class="c2" cx="460" cy="80" r="15"/><text class="t tc" x="460" y="84.5">Z</text>
</svg>
<figcaption>Hình 2. Ba vai trò mà biến thứ ba Z có thể đóng khi bạn muốn biết tác động toàn phần của can thiệp T lên kết quả Y (sơ đồ). Mũi tên nghĩa là "gây ra".</figcaption>
</figure>

- **Confounder**, nguyên nhân chung của $$T$$ và $$Y$$: hãy hiệu chỉnh. Nó tạo ra một mối liên hệ không phải là tác động.
- **Mediator** (biến trung gian), một bước trên đường từ $$T$$ đến $$Y$$: để yên. Nếu một loại thuốc có tác dụng nhờ hạ huyết áp, việc so sánh những người có huyết áp bằng nhau sẽ che mất tác dụng của thuốc.
- **Collider**, *hệ quả* chung của $$T$$ và $$Y$$: để yên. Hiệu chỉnh theo nó tạo ra một mối liên hệ từ hư không.

Collider là trường hợp bất ngờ nhất. Giả sử một trường đại học nhận sinh viên giỏi toán hoặc giỏi thể thao, và hai khả năng này không liên quan trong toàn dân số. Trong số sinh viên trúng tuyển, ai kém thể thao thì phải giỏi toán, nên hai khả năng trông như tỉ lệ nghịch. Chỉ riêng việc tuyển chọn đã gây ra điều đó. Nó xảy ra cả khi không ai hiệu chỉnh gì: một tập dữ liệu gồm bệnh nhân nằm viện hay người dùng ứng dụng vốn đã được chọn lọc theo việc ai lọt vào.

Một quy tắc thực dụng đủ cho phần lớn trường hợp: hiệu chỉnh theo những nguyên nhân chung đã được chốt *trước* can thiệp, và không hiệu chỉnh theo bất cứ thứ gì đến sau nó. Bản thân đồ thị đến từ hiểu biết về lĩnh vực, không đến từ dữ liệu. Lợi ích chính của nó là đồng nghiệp có thể chỉ vào một mũi tên còn thiếu.

## Ngẫu nhiên hóa khi có thể {#randomize-when-you-can}

Nếu một đồng xu quyết định ai được can thiệp thì không gì khác ảnh hưởng được đến việc đó. Mọi confounder đều cân bằng tính trung bình, kể cả những thứ bạn chưa từng nghĩ đến, và số hạng selection bias trung bình bằng 0. Khi đó hiệu đơn giản giữa hai nhóm là một ước lượng công bằng của tác động. Trên một trang web, cách làm này gọi là **A/B test**. [[Experiments and Statistics]] nói về khoảng tin cậy và lực kiểm định. Chỉ ngẫu nhiên hóa vẫn chưa đủ; có bốn chuyện hay sai.

**Tin mọi chiến thắng.** Ở các công ty lớn, khoảng 10% ý tưởng được thử nghiệm là thành công, tính theo trung vị (Kohavi et al., 2022).

Lấy 1,000 ý tưởng:

1. 100 ý tưởng thật sự có ích. Một kiểm định với **lực kiểm định** (power) 80% như thường lệ phát hiện được 80% số ý tưởng có ích, nên 80 ý tưởng được tìm ra.
2. 900 ý tưởng vô ích. Nhờ may mắn, 2.5% trong số đó (khoảng 22) vẫn trông như thắng có ý nghĩa thống kê.
3. Vậy có 102 chiến thắng được công bố, và 22 trong số đó, hơn một phần năm, là giả.

Hãy lặp lại một kết quả bất ngờ trước khi xây tiếp trên nó.

**Xem trộm kết quả (peeking).** Một kiểm định thông thường hứa 5% báo động giả nếu bạn xem *một lần*. Các kỹ sư Netflix chạy 100 kiểm định mô phỏng hoàn toàn không có khác biệt và kiểm tra sau mỗi quan sát mới, cho đến 10,000 quan sát mỗi nhóm. Vào một lúc nào đó, 66 kiểm định trông "có ý nghĩa" (Lindon et al., 2024). Hãy chốt cỡ mẫu từ trước, hoặc dùng **kiểm định tuần tự (sequential test)**, loại được thiết kế cho việc xem nhiều lần.

**Mất người không đều.** Bạn dự định chia 50/50 và nhận được 821,588 người dùng so với 815,482. Trông có vẻ ổn, nhưng một đồng xu cân đối chỉ cho ra như vậy khoảng hai lần trong một triệu. Có thể trang mới bị sập trước khi kịp ghi lại lượt truy cập, nên những người bị mất không phải là một tập con ngẫu nhiên. Fabijan và cộng sự (2019) thấy sự lệch này trong khoảng 6% thí nghiệm ở Microsoft. Hãy kiểm tra tỉ lệ trước khi đọc bất kỳ kết quả nào.

**Người này ảnh hưởng đến người kia.** Trên một trang cho thuê nhà, giảm giá cho một số căn sẽ lấy khách của những căn khác, nên nhóm đối chứng bị hại và lợi ích trông lớn hơn thật. Trong một thí nghiệm về giá ở Airbnb, khoảng một phần ba tác động ước lượng được đến từ chuyện này (Holtz et al., 2020). Hãy ngẫu nhiên hóa cả nhóm, chẳng hạn theo thành phố hoặc theo cụm căn hộ tương tự.

## Khi không thể ngẫu nhiên hóa {#when-you-cannot-randomize}

### Hiệu chỉnh theo những gì đã đo {#adjust-for-what-you-measured}

Với một confounder, một bảng số là đủ. Với năm mươi, hầu như không có hai người nào giống nhau ở tất cả các biến, nên mỗi ô của bảng có quá ít người. Khi đó phải dùng mô hình, và có hai thứ bạn có thể mô hình hóa.

**Mô hình hóa kết quả.** Dự đoán kết quả từ các biến nền và can thiệp, rồi so sánh dự đoán khi có và khi không có can thiệp cho cùng những người đó.

**Mô hình hóa can thiệp.** **Propensity score** (điểm xu hướng) là xác suất một người như thế này được can thiệp. Những người nhận một can thiệp ít khả năng xảy ra sẽ có trọng số lớn hơn. Trong bảng sỏi thận, 87 trong 357 bệnh nhân sỏi nhỏ được chữa bằng A, tức propensity là 0.24, nên mỗi người trong số họ có trọng số $$357/87 \approx 4.1$$. Với sỏi lớn là 263 trong 343, nên trọng số là $$343/263 \approx 1.3$$. Sau khi đánh trọng số, nhóm được chữa bằng A được tính như 357 người sỏi nhỏ và 343 người sỏi lớn, đúng tỉ lệ của toàn bộ 700 bệnh nhân. Tỉ lệ thành công có trọng số của A là 0.833, giống như khi tính bằng tay.

Các phương pháp **doubly robust** (vững gấp đôi) dùng cả hai mô hình, và cho đáp án đúng nếu *một trong hai* mô hình đúng. **Double machine learning** là phiên bản cho phép dùng các mô hình linh hoạt một cách an toàn: mỗi mô hình được huấn luyện trên một phần dữ liệu và áp dụng lên phần khác ([[Train, Validation and Test Sets]]).

Những công cụ này giải quyết phần tính toán. Nếu một confounder quan trọng chưa bao giờ được ghi lại, tất cả cùng thất bại. Bằng chứng tốt nhất đến từ những trường hợp mà một thử nghiệm đã cho sẵn đáp án. Imbens và Xu (2025) quay lại một chương trình đào tạo nghề nổi tiếng (Hình 3).

<figure class="nb-fig">
<img src="/assets/img/notebook/causal-inference-placebo.png" alt="Hai khung ước lượng kèm khoảng tin cậy 95%. Trái, thu nhập năm 1978: mốc từ thử nghiệm gần 1,800 đô la và cả chín phương pháp khác đều cho ước lượng dương, khoảng 1,000 đến 2,200. Phải, thu nhập năm 1975, trước chương trình: mốc từ thử nghiệm gần 0, trong khi cả chín phương pháp khác đều âm rõ rệt, khoảng -1,000 đến -1,700." width="680" loading="lazy">
<figcaption>Hình 3. Một chương trình đào tạo nghề, ước lượng từ thử nghiệm ngẫu nhiên (hàng trên cùng) và bằng chín phương pháp dùng người trả lời khảo sát làm nhóm đối chứng. (a) Tác động lên thu nhập năm 1978: các phương pháp khớp nhau và gần khớp với thử nghiệm. (b) Vẫn các phương pháp đó áp dụng cho thu nhập năm 1975, <em>trước</em> khi chương trình bắt đầu. Tác động thật bằng 0, vậy mà phương pháp nào cũng tìm ra một tác động âm lớn. "Trimmed" (đỏ) chỉ giữ những người có người tương tự ở nhóm bên kia.
<span class="nb-credit">Nguồn: phỏng theo Imbens and Xu (2025), <a href="https://arxiv.org/abs/2406.00827">Comparing Experimental and Nonexperimental Methods</a>, Fig. 2 và 4 (ghép hai khung LDW-CPS cạnh nhau, đổi tiêu đề). CC BY 4.0.</span></figcaption>
</figure>

Khung (b) là một **phép thử placebo**: ước lượng một tác động chắc chắn phải bằng 0. Phép thử thất bại, nên sự khớp đẹp ở khung (a) không đáng tin như vẻ ngoài của nó. Chín phương pháp khớp nhau cho thấy chúng tính tốt cùng một đại lượng. Chúng không cho thấy đại lượng đó là tác động nhân quả.

Điều phân biệt thành công với thất bại chủ yếu là *dữ liệu về lý do người ta được can thiệp*. Ở Facebook, với hơn 5,000 đặc trưng mỗi người dùng và double machine learning, mức tăng mua hàng nhờ quảng cáo ước lượng được có trung vị là 24%, so với 5% trong các thử nghiệm; hệ thống chọn ai thấy quảng cáo đã dùng thông tin không được lưu lại (Gordon et al., 2023). Với đào tạo nghề, Chetty và cộng sự (2026) có hồ sơ thuế với lịch sử thu nhập dài của toàn bộ người Mỹ trưởng thành. Đối chiếu với 37 thử nghiệm, sai số của họ nhỏ ngang với chính các thử nghiệm đó. Lịch sử dài của kết quả trước can thiệp thường là thứ quý nhất bạn có thể có.

### Hoặc tìm một thí nghiệm tự nhiên {#or-find-a-natural-experiment}

Đôi khi thực tế tạo sẵn một thứ gần giống đồng xu. Mỗi thiết kế dưới đây thay "ta đã đo mọi confounder" bằng một giả định khác.

**Difference in differences** so sánh *mức thay đổi*. Năm 2014, một số bang của Mỹ mở rộng bảo hiểm y tế công. Số người trưởng thành tử vong trên 100,000 đi từ 322.7 lên 326.5 ở đó, và từ 376.4 lên 382.7 ở các bang khác (Baker et al., 2025). Tác động ước lượng là

$$
(326.5 - 322.7) - (382.7 - 376.4) = 3.8 - 6.3 = -2.5 .
$$

Nếu chỉ so mức của năm 2014 thì được $$-56$$, chủ yếu là khác biệt có sẵn giữa các bang. Giả định ở đây là nếu không có chính sách, hai nhóm đã thay đổi một lượng như nhau.

**Biến công cụ (instrumental variable)** là một cú đẩy ngẫu nhiên về phía can thiệp. Năm 2008, bang Oregon bốc thăm quyền nộp đơn vào chính loại bảo hiểm này. Người trúng và người không trúng giống nhau tính trung bình, nhưng việc trúng thăm không quyết định tất cả: khoảng 40% người trúng đã tham gia, và 14% những người còn lại vào được bằng đường khác.

Vậy trúng thăm chỉ thay đổi việc tham gia của $$40 - 14 = 26\%$$ số người, và 26% đó phải giải thích toàn bộ khác biệt giữa người trúng và người không trúng. Chia khác biệt đó cho 0.26 thì được tác động của việc tham gia, đối với họ. Ví dụ, nếu người trúng có một kết quả nào đó tốt hơn 2.6 điểm, tác động của việc tham gia sẽ là $$2.6 / 0.26 = 10$$ điểm.

Giả định là cú đẩy không ảnh hưởng đến kết quả theo cách nào khác.

**Regression discontinuity** dựa vào một ngưỡng. Nếu học bổng dành cho mọi người đạt từ 80 điểm, sinh viên 79 điểm và 80 điểm gần như giống nhau, nên bước nhảy của kết quả về sau tại mốc 80 chính là tác động, đối với những sinh viên quanh mốc 80. Giả định là không ai tự đưa được mình lên ngay trên vạch.

## Thiết kế thử nghiệm mà bạn đáng lẽ sẽ làm {#design-the-trial-you-would-have-run}

Với dữ liệu quan sát, một thói quen giúp tránh nhiều lỗi: viết ra thử nghiệm mà bạn *ước* mình có, gọi là **target trial** (thử nghiệm đích), rồi làm theo từng phần của nó. Ai đủ điều kiện? So sánh những phương án nào? Khi nào bắt đầu tính giờ? Quy tắc trung tâm là việc đủ điều kiện, việc chọn can thiệp và lúc bắt đầu theo dõi phải rơi vào cùng một thời điểm, **thời điểm 0 (time zero)**.

Phá vỡ quy tắc này có thể gây hại hơn cả confounding. Các nghiên cứu trước từng cho rằng người dùng lâu dài statin, một loại thuốc hạ cholesterol, ít bị ung thư hơn hẳn. Dickerman và cộng sự (2019) dùng hồ sơ của 733,804 người trưởng thành để chỉ ra lý do. Nếu chia nhóm theo việc *về sau* người ta có dùng statin hơn bốn năm hay không, tỉ số nguy cơ ung thư là 0.22, tức giảm 78%. Nhưng để vào được nhóm đó, một người phải không bị ung thư trong suốt những năm ấy. Thuốc được tính công cho khoảng thời gian mà người dùng nó không thể gặp thất bại; lỗi này gọi là **immortal time bias** (độ chệch thời gian bất tử). Khi chốt nhóm ở thời điểm 0, trên cùng dữ liệu, tỉ số nguy cơ là 1.02: không có tác động.

Nghiên cứu hormone ở Hình 1 được sửa bằng chính ý tưởng này.

## Điều này có nghĩa gì với học máy {#what-this-means-for-machine-learning}

**Yếu tố dự đoán tốt không phải lúc nào cũng là nguyên nhân.** Ô dù dự đoán mưa rất tốt; phát ô cho mọi người thì chẳng thay đổi gì. Điểm quan trọng của đặc trưng cho biết mô hình dùng gì, không cho biết điều gì sẽ xảy ra nếu bạn thay đổi đặc trưng đó ([[Interpretability]]). Muốn biết một *mô hình* có ích không, hãy coi việc dùng nó là can thiệp và ngẫu nhiên hóa việc đó ([[Evaluating Prediction Models in Practice]]).

**Lối tắt là những mối liên hệ không ổn định.** Một bộ phân loại học được rằng bò đứng trên cỏ và thất bại với con bò ở bãi biển. Mối liên hệ giữa con vật và khung cảnh thay đổi theo từng nơi; mối liên hệ giữa con vật và hình dáng thì không. Dữ liệu trong đó lối tắt bị phá vỡ giúp mô hình dựa vào mối liên hệ ổn định ([[Distribution Shift]]).

**Ablation là thí nghiệm.** Đổi một thành phần và giữ nguyên dữ liệu, ngân sách tinh chỉnh và seed. Hai mô hình đã công bố khác nhau ở mười điểm cho bạn biết rất ít về từng điểm một.

**Mô hình ngôn ngữ giúp lập danh sách, không giúp thiết kế.** Trên 174 câu hỏi lấy từ các nghiên cứu đã công bố, một mô hình mạnh gọi đúng tên chiến lược trong 81% trường hợp, nhưng chỉ đúng mọi chi tiết của thiết kế trong 38% trường hợp (Sawarni et al., 2026). Vậy hãy hỏi nó về những confounder và hiệu ứng chọn lọc bạn có thể đã bỏ sót, còn việc chọn thiết kế thì giữ lại cho mình.

## Trong thực tế {#in-practice}

1. Viết câu hỏi dưới dạng một hành động: ai, thay đổi gì, so với cái gì, trong bao lâu.
2. Hỏi xem có ngẫu nhiên hóa được thứ gì không: can thiệp, lời mời, hay thứ tự triển khai.
3. Nếu không, viết ra target trial và chốt thời điểm 0.
4. Vẽ đồ thị cùng một người biết can thiệp thật sự được quyết định ra sao. Hiệu chỉnh theo nguyên nhân chung, không bao giờ theo hệ quả.
5. Kiểm tra xem nhóm được can thiệp và nhóm không được can thiệp có chồng lấp không, trước khi nhìn vào kết quả.
6. Cố gắng bác bỏ kết quả bằng một phép thử placebo, và báo cáo nó cạnh con số chính.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Người dùng một ứng dụng thể dục có cân nặng thấp hơn. Nêu hai lời giải thích khác với "ứng dụng có hiệu quả".</summary>

Confounding: người quan tâm đến thể dục vừa cài ứng dụng vừa vốn đã tập luyện. Nhân quả ngược: người vốn đã khỏe thích dùng nó. Mời ngẫu nhiên một nửa số người dùng ứng dụng sẽ tách được những điều này khỏi tác động thật.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn nghiên cứu xem một khóa học có làm tăng lương không, và hiệu chỉnh theo chức danh của mọi người một năm <em>sau</em> khóa học. Điều gì sai?</summary>

Chức danh là mediator: khóa học có thể tăng lương nhờ dẫn đến công việc tốt hơn, và so sánh những người cùng chức danh sẽ xóa mất phần đó. Hãy hiệu chỉnh theo chức danh có *trước* khóa học.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bốn phương pháp ước lượng, có cả double machine learning, cho tác động gần như nhau, và các tác giả gọi kết luận nhân quả là vững. Còn thiếu gì?</summary>

Cả bốn đều dựa vào cùng một giả định, rằng không thiếu confounder quan trọng nào. Ở Hình 3, chín phương pháp khớp nhau về tác động của một chương trình lên thu nhập *trước khi nó bắt đầu*. Hãy đòi một phép thử placebo và lời giải thích can thiệp đã được quyết định thế nào.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một phòng khám mời ngẫu nhiên một nửa số bệnh nhân dùng một ứng dụng. 50% người được mời dùng nó, và 10% những người còn lại tự tìm đến. Tỉ lệ kiểm soát huyết áp ở nhóm được mời tốt hơn 4 điểm. Tác động của việc dùng ứng dụng là bao nhiêu, và với ai?</summary>

Lời mời là một biến công cụ: $$4 / (0.50 - 0.10) = 10$$ điểm, với những người dùng ứng dụng nếu được mời và không dùng nếu không được mời. Điều này giả định rằng lời mời không có tác dụng gì ngoài việc khiến người ta dùng ứng dụng.

</details>

## Tìm hiểu thêm {#learn-more}

- Hernán and Robins, [Causal Inference: What If](https://miguelhernan.org/whatifbook): miễn phí, cẩn thận với các giả định, giáo trình chuẩn cho dữ liệu y tế.
- Facure, [Causal Inference for the Brave and True](https://matheusfacure.github.io/python-causality-handbook/landing-page.html): cuốn sách miễn phí thân thiện, có mã nguồn; bước thứ hai tốt sau bài này.
- Neal, [Introduction to Causal Inference](https://www.bradyneal.com/causal-inference-course): khóa học video và bản thảo sách dành cho người học học máy.
- Wager, [Causal Inference: A Statistical Learning Approach](https://web.stanford.edu/~swager/causal_inf_book.pdf): cuốn sách đứng sau môn STATS 361 của Stanford, dành cho phần toán của các phương pháp doubly robust.
- Cinelli, Forney and Pearl (2022), [A Crash Course in Good and Bad Controls](https://ftp.cs.ucla.edu/pub/stat_ser/r493.pdf): các đồ thị nhỏ cho thấy nên hiệu chỉnh theo gì.
- Về thí nghiệm: Kohavi et al. về [những A/B test bị hiểu sai](https://doi.org/10.1145/3534678.3539160), Netflix về [peeking](https://netflixtechblog.com/sequential-a-b-testing-keeps-the-world-streaming-netflix-part-1-continuous-data-cba6c7ed49df), Fabijan et al. về [tỉ lệ chia bị lệch](https://exp-platform.com/Documents/2019_KDDFabijanGupchupFuptaOmhoverVermeerDmitriev.pdf), Holtz et al. về [ảnh hưởng lẫn nhau](https://arxiv.org/abs/2004.12489).
- Nghiên cứu quan sát được đối chiếu với thử nghiệm: [Dickerman et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7076561/) về statin, [Gordon et al.](https://arxiv.org/abs/2201.07055) về quảng cáo, [Chetty et al.](https://econpapers.repec.org/RePEc:cen:wpaper:26-69) về đào tạo nghề.
- Baker et al. (2025), [Difference-in-Differences Designs: A Practitioner's Guide](https://arxiv.org/abs/2503.13323), và Sawarni et al. (2026), [CausalReasoningBenchmark](https://arxiv.org/abs/2602.20571): nguồn của hai ví dụ ở trên.
