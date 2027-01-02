---
title: Causal Inference
subtitle: "Suy luận nhân quả"
updated: 2027-01-02
order: 7
tags: [probability, statistics, causality]
aliases: [Causality, Confounding, A/B Testing, Randomized Experiments]
---

> **Vì sao quan trọng?** Mô hình dự đoán trả lời câu hỏi "những gì thường đi cùng nhau?". Phần lớn quyết định lại cần câu trả lời cho "nếu tôi thay đổi điều này thì sao?". Hai câu trả lời có thể khác nhau đến mức cùng một loại thuốc trông có lợi trong phân tích này và có hại trong phân tích kia. Để trả lời câu hỏi thứ hai, bạn cần so sánh những nhóm vốn giống nhau trước khi có thay đổi. Nếu các nhóm khác nhau thì chỉ thu thập thêm dữ liệu là không đủ.

**Cần biết trước:** [[Random Variables and Distributions]] · [[Expectation and Variance]] · [[Bayes' Theorem]]<br>**Đọc tiếp:** [[Experiments and Statistics]] · [[Evaluating Prediction Models in Practice]] · [[Fairness in Machine Learning]]
{: .nb-path}

## Cùng một dữ liệu có thể cho hai câu trả lời {#the-same-data-can-give-two-answers}

Hai nhóm người có thể khác nhau ở nhiều điểm, không chỉ ở cách điều trị họ nhận. Nếu chỉ so sánh trực tiếp, bạn có thể đang đo những khác biệt kia, dù có bao nhiêu dữ liệu đi nữa. Đây là một trường hợp có thật.

Liệu pháp hormone sau mãn kinh có bảo vệ tim không? Các nghiên cứu quan sát lớn, tức những nghiên cứu chỉ ghi lại điều mọi người tự chọn, từng nói là có. Một trong số đó là Nurses' Health Study. Nó so sánh phụ nữ đang dùng liệu pháp với phụ nữ chưa từng dùng. Kết quả được cho dưới dạng **tỉ số nguy cơ (hazard ratio)**: tốc độ xuất hiện ca bệnh mới ở nhóm này chia cho tốc độ ở nhóm kia, nên 1 nghĩa là không khác biệt. Với bệnh mạch vành, tỉ số này là 0.68, tức tốc độ thấp hơn 32% khi dùng liệu pháp. Sau đó có một thử nghiệm tên là Women's Health Initiative. Nó quyết định ngẫu nhiên ai nhận liệu pháp và ai nhận giả dược, tức viên thuốc không có hoạt chất. Trong hai năm đầu, tỉ số nguy cơ là 1.68: tốc độ mắc bệnh tim cao hơn 68% chứ không thấp hơn.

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
<figcaption>Hình 1. Liệu pháp hormone và bệnh mạch vành: tỉ số nguy cơ kèm khoảng tin cậy 95%. Khoảng này cho biết ước lượng bất định đến mức nào: nếu lặp lại nghiên cứu nhiều lần, khoảng 95% số khoảng như vậy sẽ chứa giá trị thật của đại lượng được đo. Tỉ số nguy cơ bằng 1 nghĩa là không khác biệt; dưới 1 nghĩa là ít bệnh tim hơn khi dùng liệu pháp. Cam: nghiên cứu quan sát như đã công bố. Xanh dương: thử nghiệm ngẫu nhiên. Xanh lá: vẫn dữ liệu quan sát đó, nhưng phân tích giống thử nghiệm.
<span class="nb-credit">Dữ liệu: Hernán et al. (2008), <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC3731075/">Observational Studies Analyzed Like Randomized Experiments</a>. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

Phép so sánh ban đầu có vấn đề sau. Giả sử liệu pháp làm tăng nguy cơ trong vài tháng đầu. Những phụ nữ mắc bệnh lúc đó có thể ngừng liệu pháp, nên họ không còn là "người đang dùng". Những người vẫn dùng nhiều năm sau là những người không gặp vấn đề gì lúc đầu, và tác hại ban đầu không được tính. Hiệu chỉnh theo tuổi, cân nặng hay bất kỳ biến nào khác cũng không sửa được điều này. Phép so sánh phải bắt đầu từ ngày bắt đầu liệu pháp.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/causal-inference.svg" alt="" width="120" height="84">
<div markdown="1">

**A thắng cả hai lần.** Các nhóm không giống nhau thậm chí có thể đảo ngược câu trả lời. Trong một nghiên cứu khác, cách chữa A tốt hơn B với sỏi thận nhỏ. Nó cũng tốt hơn với sỏi lớn. Khi tính chung mọi bệnh nhân, B vẫn có thể vượt lên không?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="simpson" data-config='{}'></div>
<figcaption>Số liệu thật từ 700 bệnh nhân. Xanh dương là một cỡ sỏi, cam là cỡ kia. Mỗi khối cao bằng tỉ lệ thành công và rộng bằng phần của nó trong số bệnh nhân được chữa bằng cách đó. Đường xanh lá là tỉ lệ của mọi bệnh nhân gộp lại. Bấm nút để cho hai cách chữa cùng một cơ cấu bệnh nhân.</figcaption>
</figure>

Bạn thấy gì?

- **Có, B vẫn có thể.** Lúc đầu B dẫn trước, 83% so với 78%, dù A cao hơn ở cả khối xanh dương lẫn khối cam.
- **Hãy nhìn độ rộng.** A chủ yếu được dùng cho sỏi lớn, tức các ca khó. B chủ yếu nhận sỏi nhỏ.
- **Khi cơ cấu như nhau, A dẫn trước.** Không khối nào thay đổi chiều cao. Chỉ có phép so sánh trở nên công bằng.

Bảng số liệu của hình này nằm [ở phần sau của bài](#adjusting-by-hand).

## Tác động là gì {#what-an-effect-is}

Gọi $$T$$ là **can thiệp (treatment)** (1 hoặc 0) và $$Y$$ là kết quả. Mỗi người có hai **kết quả tiềm năng (potential outcomes)**: $$Y(1)$$ nếu được can thiệp và $$Y(0)$$ nếu không. Tác động lên người đó là $$Y(1) - Y(0)$$. Ví dụ, $$Y$$ có thể bằng 1 nếu người đó khỏi bệnh và 0 nếu không. Ta luôn chỉ thấy một trong hai kết quả, vì một người hoặc được can thiệp hoặc không. Vì vậy không bao giờ quan sát được tác động lên một cá nhân. Nhưng ta có thể hy vọng ước lượng được các trung bình trên nhiều người, chẳng hạn **tác động trung bình (average treatment effect)** $$\mathbb{E}[Y(1) - Y(0)]$$.

So sánh thẳng hai nhóm sẽ trộn lẫn hai thứ: hiệu quả thật của cách chữa, và sự khác biệt đã có từ trước khi bất kỳ ai được chữa. Phần thứ hai gọi là **thiên lệch chọn mẫu** (selection bias).

Dưới đây là một ví dụ tự đặt ra. Một bệnh viện dùng cách chữa mới chủ yếu cho những bệnh nhân nặng nhất. Trong nhóm được chữa, 60% khỏi bệnh; trong nhóm không được chữa, 80% khỏi bệnh. Cách chữa trông có vẻ gây hại. Nhưng giả sử ta biết được rằng nếu không chữa, chỉ 50% bệnh nhân trong nhóm được chữa sẽ khỏi. Khi đó hiệu $$60 - 80 = -20$$ điểm phần trăm tách thành hai phần:

- **Tác động lên nhóm được chữa:** $$60 - 50 = +10$$ điểm. Cách chữa có ích.
- **Thiên lệch chọn mẫu:** $$50 - 80 = -30$$ điểm. Nhóm được chữa vốn đã bệnh nặng hơn từ đầu.

Cộng lại ta được $$10 - 30 = -20$$. Cách tách này dùng được trong trường hợp tổng quát. Trong công thức dưới đây, $$\mathbb{E}[Y \mid T{=}1]$$ là kết quả trung bình của nhóm được can thiệp (60% trong ví dụ) và $$\mathbb{E}[Y \mid T{=}0]$$ là của nhóm không được can thiệp (80%). Cộng và trừ $$\mathbb{E}[Y(0) \mid T = 1]$$, tức kết quả mà nhóm được can thiệp *đáng lẽ đã có* nếu không can thiệp (con số 50% trong ví dụ):

$$
\underbrace{\mathbb{E}[Y \mid T{=}1] - \mathbb{E}[Y \mid T{=}0]}_{\text{what you see}}
= \underbrace{\mathbb{E}[Y(1) - Y(0) \mid T{=}1]}_{\text{effect on the treated}}
+ \underbrace{\mathbb{E}[Y(0) \mid T{=}1] - \mathbb{E}[Y(0) \mid T{=}0]}_{\text{selection bias}} .
$$

Số hạng thứ hai (thiên lệch chọn mẫu) hỏi: nếu không có can thiệp thì hai nhóm có khác nhau không? Nó chứa một kết quả không ai nhìn thấy, đó là tỉ lệ khỏi của nhóm được chữa nếu họ không được chữa. Vì vậy chỉ riêng dữ liệu không thể cho thấy nó bằng 0. Mỗi phương pháp dưới đây đưa ra một lý do để số hạng này bằng 0, hoặc một cách để loại bỏ nó.

### Hiệu chỉnh bằng tay {#adjusting-by-hand}

Nếu biết điều gì làm hai nhóm khác nhau, bạn có thể so sánh những trường hợp giống nhau. Một nghiên cứu kinh điển so sánh hai cách chữa sỏi thận (Charig et al., 1986): mổ mở (A) và một thủ thuật ít xâm lấn hơn (B).

| | A | B |
|---|---|---|
| Sỏi nhỏ | 81/87 = **93%** | 234/270 = 87% |
| Sỏi lớn | 192/263 = **73%** | 55/80 = 69% |
| Tất cả | 273/350 = 78% | 289/350 = **83%** |

A tốt hơn với sỏi nhỏ và cũng tốt hơn với sỏi lớn, vậy mà tính chung thì B trông tốt hơn. Đây là **nghịch lý Simpson**. Bác sĩ dùng A chủ yếu cho ca khó: 263 trong 350 bệnh nhân của A có sỏi lớn, so với 80 trong 350 của B. Vì vậy hàng cuối so sánh những bệnh nhân khác nhau, chứ không chỉ hai cách chữa khác nhau. Kích thước sỏi là **biến gây nhiễu (confounder)**: nó ảnh hưởng đến cả việc chọn cách chữa lẫn kết quả.

Để sửa, hãy tính xem mỗi cách chữa sẽ đạt được bao nhiêu với cùng một cơ cấu bệnh nhân. Trong toàn bộ 700 bệnh nhân, $$87 + 270 = 357$$ người có sỏi nhỏ, tức 51%. 49% còn lại có sỏi lớn. Lấy các tỉ lệ này làm trọng số cho tỉ lệ thành công trong bảng:

$$
0.51 \times 0.931 + 0.49 \times 0.730 = 0.833 \ \text{(A)}, \qquad
0.51 \times 0.867 + 0.49 \times 0.688 = 0.779 \ \text{(B)} .
$$

Giờ A dẫn trước khoảng 5 điểm. Đây là **hiệu chỉnh (adjustment)**: so sánh bên trong từng nhóm, rồi lấy trung bình các nhóm theo tỉ lệ của chúng trong toàn bộ quần thể. Nó dựa vào ba điều.

- **Không có confounder chưa đo.** Giữa những bệnh nhân có sỏi cùng cỡ, việc chọn cách chữa không liên quan gì đến khả năng khỏi của họ. Điều này sẽ sai nếu chẳng hạn bác sĩ cũng dùng A nhiều hơn cho bệnh nhân lớn tuổi, và bệnh nhân lớn tuổi ít khỏi hơn. Bảng số không có tuổi, nên nó không thể cho bạn biết.
- **Có chồng lấp (overlap).** Loại bệnh nhân nào cũng có lúc được chữa bằng A, có lúc bằng B. Nếu không ai trên 85 tuổi từng được mổ, dữ liệu không nói gì về việc mổ cho họ.
- **Can thiệp rõ ràng và chỉ tác động lên chính người đó.** "Giảm 5 kg" không phải một can thiệp duy nhất: ăn kiêng, phẫu thuật và bệnh tật đều dẫn đến nó và có tác động khác nhau lên sức khỏe. Và can thiệp cho người này không được làm thay đổi kết quả của người khác. Vắc-xin vi phạm quy tắc này, vì nó còn bảo vệ cả những người xung quanh bạn.

## Nên hiệu chỉnh theo biến nào {#which-variables-to-adjust-for}

"Hiệu chỉnh theo mọi thứ bạn có" là lời khuyên phổ biến, và nó sai, vì hiệu chỉnh theo một số biến lại tạo ra một sai lệch trước đó không có. Để biết đó là những biến nào, hãy vẽ các biến với một mũi tên từ mỗi nguyên nhân đến thứ nó trực tiếp ảnh hưởng, rồi xem vai trò của từng biến (Hình 2).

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

- **Confounder**, nguyên nhân chung của $$T$$ và $$Y$$, như kích thước sỏi ở trên: hãy hiệu chỉnh. Nếu không, $$T$$ và $$Y$$ đi cùng nhau một phần là do nguyên nhân này, chứ không chỉ vì $$T$$ ảnh hưởng đến $$Y$$.
- **Mediator** (biến trung gian), một bước trên đường từ $$T$$ đến $$Y$$: để yên. Nếu một loại thuốc có tác dụng nhờ hạ huyết áp, việc so sánh những người có huyết áp bằng nhau sẽ che mất tác dụng của thuốc.
- **Collider**, *hệ quả* chung của $$T$$ và $$Y$$: để yên. Hiệu chỉnh theo nó làm $$T$$ và $$Y$$ trông như có liên quan ngay cả khi chúng không liên quan.

Đây là một ví dụ về collider. Giả sử 20% thí sinh giỏi toán, 20% giỏi thể thao, và hai khả năng này không liên quan. Một trường đại học nhận tất cả những ai giỏi ít nhất một trong hai. Trong số sinh viên trúng tuyển kém thể thao, tất cả đều giỏi toán, nếu không họ đã không trúng tuyển. Trong số người giỏi thể thao, vẫn chỉ 20% giỏi toán. Vì vậy trong số sinh viên của trường này, giỏi thể thao đi cùng với kém toán, dù không cái nào ảnh hưởng đến cái nào. Chỉ riêng việc tuyển chọn đã gây ra điều đó. Nó cũng có thể xảy ra khi không ai hiệu chỉnh gì. Ví dụ, một tập dữ liệu gồm bệnh nhân nằm viện chỉ chứa những người bệnh đủ nặng để phải nhập viện.

Một quy tắc thực dụng đủ cho phần lớn trường hợp: hiệu chỉnh theo những nguyên nhân chung đã được chốt *trước* can thiệp, và không hiệu chỉnh theo bất cứ thứ gì đến sau nó. Dữ liệu không thể cho bạn biết phải vẽ những mũi tên nào. Chúng đến từ hiểu biết về lĩnh vực. Dù vậy, vẽ ra vẫn có ích, vì người khác thấy được bạn đã giả định gì và có thể chỉ ra mũi tên còn thiếu.

## Ngẫu nhiên hóa khi có thể {#randomize-when-you-can}

Nếu một đồng xu quyết định ai được can thiệp thì không gì khác ảnh hưởng được đến việc đó. Mọi confounder đều cân bằng tính trung bình, kể cả những thứ bạn chưa từng nghĩ đến, và số hạng selection bias trung bình bằng 0. Khi đó hiệu đơn giản giữa hai nhóm là một ước lượng không chệch của tác động trung bình. Trên một trang web, cách làm này gọi là **A/B test**: một nửa số khách, chọn ngẫu nhiên, thấy phiên bản A và nửa kia thấy phiên bản B. [[Experiments and Statistics]] giải thích cần bao nhiêu người. Ngay cả khi đã chia ngẫu nhiên, có bốn chuyện hay sai.

**Tin mọi chiến thắng.** Kohavi và cộng sự (2022) thu thập tỉ lệ thành công mà các công ty lớn báo cáo cho những ý tưởng họ đã thử nghiệm. Trung vị là khoảng 10%.

Lấy 1,000 ý tưởng:

1. 100 ý tưởng thật sự có ích. Một kiểm định với **lực kiểm định** (power) 80% như thường lệ phát hiện được 80% số ý tưởng có ích, nên 80 ý tưởng được tìm ra.
2. 900 ý tưởng vô ích. Một kiểm định thông thường báo động giả với 5% số ý tưởng vô ích, một nửa theo hướng thắng và một nửa theo hướng thua. Vậy 2.5% trong số 900 (khoảng 22) trông như thắng chỉ nhờ may mắn.
3. Vậy có 102 chiến thắng được công bố, và 22 trong số đó, hơn một phần năm, là giả.

Vì vậy hãy lặp lại kiểm định trước khi dựa vào một kết quả bất ngờ. Một ý tưởng từng thắng nhờ may mắn chỉ có 2.5% khả năng thắng lần nữa.

**Xem trộm kết quả (peeking).** Một kiểm định thông thường hứa 5% báo động giả nếu bạn xem *một lần*. Các kỹ sư Netflix chạy 100 kiểm định mô phỏng hoàn toàn không có khác biệt và kiểm tra sau mỗi quan sát mới, cho đến 10,000 quan sát mỗi nhóm. Vào một lúc nào đó, 66 kiểm định trông "có ý nghĩa" (Lindon et al., 2024), thay vì 5 như đã hứa. Mỗi lần xem thêm là thêm một cơ hội cho báo động giả. Vì vậy hãy chốt số người từ trước và chỉ xem một lần khi kết thúc, hoặc dùng **kiểm định tuần tự (sequential test)**, loại giữ tổng tỉ lệ báo động giả ở mức 5% dù xem bao nhiêu lần.

**Mất người không đều.** Bạn dự định chia 50/50 và nhận được 821,588 người dùng so với 815,482. Trông có vẻ ổn, nhưng với một đồng xu cân đối, chênh lệch lớn như vậy chỉ xảy ra khoảng hai lần trong một triệu lần thử. Có thể trang mới bị sập trước khi kịp ghi lại lượt truy cập, nên những người bị mất không phải là một tập con ngẫu nhiên. Fabijan và cộng sự (2019) thấy sự lệch này trong khoảng 6% thí nghiệm ở Microsoft. Hãy kiểm tra tỉ lệ trước khi đọc bất kỳ kết quả nào.

**Người này ảnh hưởng đến người kia.** Trên một trang cho thuê nhà, giảm giá cho một số căn sẽ lấy khách của những căn không giảm giá. Những căn này chính là nhóm đối chứng. Vì vậy nhóm đối chứng có kết quả kém hơn so với khi không có thí nghiệm, và lợi ích của việc giảm giá trông lớn hơn thật. Trong một thí nghiệm về giá ở Airbnb, khoảng một phần ba tác động ước lượng được đến từ chuyện này (Holtz et al., 2020). Hãy ngẫu nhiên hóa cả nhóm, chẳng hạn theo thành phố hoặc theo cụm căn hộ tương tự.

## Khi không thể ngẫu nhiên hóa {#when-you-cannot-randomize}

### Hiệu chỉnh theo những gì đã đo {#adjust-for-what-you-measured}

Với một confounder, một bảng số là đủ. Với năm mươi, hầu như không có hai người nào giống nhau ở tất cả các biến, nên phần lớn các ô của bảng sẽ trống. Khi đó bạn dùng mô hình thay cho bảng, và có hai thứ bạn có thể mô hình hóa.

**Mô hình hóa kết quả.** Dự đoán kết quả từ các biến nền và can thiệp, rồi so sánh dự đoán khi có và khi không có can thiệp cho cùng những người đó.

**Mô hình hóa can thiệp.** **Propensity score** (điểm xu hướng) là xác suất một người như thế này được can thiệp. Mỗi người nhận trọng số bằng 1 chia cho xác suất của can thiệp họ đã nhận, nên những người nhận một can thiệp ít khả năng xảy ra được tính nhiều hơn. Trong bảng sỏi thận, 87 trong 357 bệnh nhân sỏi nhỏ được chữa bằng A, tức propensity là $$87/357 = 0.24$$, nên mỗi người trong số họ có trọng số $$357/87 \approx 4.1$$. Với sỏi lớn là 263 trong 343, nên trọng số là $$343/263 \approx 1.3$$. Sau khi đánh trọng số, nhóm được chữa bằng A được tính như 357 người sỏi nhỏ và 343 người sỏi lớn, đúng tỉ lệ của toàn bộ 700 bệnh nhân. Tỉ lệ thành công có trọng số của A là $$(357 \cdot 0.931 + 343 \cdot 0.730)/700 = 0.833$$, giống như khi tính bằng tay.

Các phương pháp **doubly robust** (vững gấp đôi) dùng cả hai mô hình, và cho đáp án đúng nếu *một trong hai* mô hình đúng. **Double machine learning** là phiên bản dành cho các mô hình học máy như mạng nơ-ron. Những mô hình này có thể học thuộc lòng những người có trong dữ liệu huấn luyện, và điều đó làm sai lệch ước lượng. Vì vậy mỗi mô hình được huấn luyện trên một phần dữ liệu và áp dụng lên phần khác ([[Train, Validation and Test Sets]]).

Mọi phương pháp này chỉ hiệu chỉnh theo những confounder đã được ghi lại. Nếu thiếu một confounder quan trọng, tất cả đều cho đáp án sai. Điều này xảy ra thường xuyên đến đâu? Ta có thể kiểm tra ở những nơi mà một thử nghiệm ngẫu nhiên đã cho sẵn đáp án. Imbens và Xu (2025) làm việc này với một chương trình đào tạo nghề nổi tiếng (Hình 3). Họ giữ lại những người được đào tạo trong thử nghiệm, thay nhóm đối chứng của thử nghiệm bằng những người từ một cuộc khảo sát chung, rồi thử chín phương pháp hiệu chỉnh.

<figure class="nb-fig">
<img src="/assets/img/notebook/causal-inference-placebo.png" alt="Hai khung ước lượng kèm khoảng tin cậy 95%. Trái, thu nhập năm 1978: mốc từ thử nghiệm gần 1,800 đô la và cả chín phương pháp khác đều cho ước lượng dương, khoảng 1,000 đến 2,200. Phải, thu nhập năm 1975, trước chương trình: mốc từ thử nghiệm gần 0, trong khi cả chín phương pháp khác đều âm rõ rệt, khoảng -1,000 đến -1,700." width="680" loading="lazy">
<figcaption>Hình 3. Một chương trình đào tạo nghề, ước lượng từ thử nghiệm ngẫu nhiên (hàng trên cùng) và bằng chín phương pháp dùng người trả lời khảo sát làm nhóm đối chứng. (a) Tác động lên thu nhập năm 1978: các phương pháp khớp nhau và gần khớp với thử nghiệm. (b) Vẫn các phương pháp đó áp dụng cho thu nhập năm 1975, <em>trước</em> khi chương trình bắt đầu. Tác động thật bằng 0, vậy mà phương pháp nào cũng tìm ra một tác động âm lớn. "Trimmed" (đỏ) chỉ giữ những người có người tương tự ở nhóm bên kia.
<span class="nb-credit">Nguồn: phỏng theo Imbens and Xu (2025), <a href="https://arxiv.org/abs/2406.00827">Comparing Experimental and Nonexperimental Methods</a>, Fig. 2 và 4 (ghép hai khung LDW-CPS cạnh nhau, đổi tiêu đề). CC BY 4.0.</span></figcaption>
</figure>

Khung (b) là một **phép thử placebo**: ước lượng một tác động chắc chắn phải bằng 0. Việc đào tạo không thể thay đổi số tiền người ta kiếm được trước đó. Nhưng cả chín phương pháp đều báo một khoản giảm từ 1,000 đến 1,700 đô la. Vậy sau khi hiệu chỉnh, hai nhóm vẫn còn khác nhau, và sự khớp đẹp ở khung (a) có thể một phần là do may mắn. Việc chín phương pháp khớp nhau chỉ cho thấy chúng tính cùng một đại lượng. Nó không cho thấy đại lượng đó là tác động nhân quả.

Việc chọn phương pháp ít quan trọng hơn dữ liệu: dữ liệu có chứa những gì đã quyết định ai được can thiệp không? Đây là hai trường hợp.

- **Quảng cáo ở Facebook.** Gordon và cộng sự (2023) ước lượng xem quảng cáo làm tăng việc mua hàng bao nhiêu, với hơn 5,000 đặc trưng mỗi người dùng và double machine learning. Trung vị của các ước lượng là tăng 24%. Trong các thử nghiệm ngẫu nhiên của chính những quảng cáo đó, con số này là 5%. Hệ thống chọn ai thấy quảng cáo đã dùng thông tin không được lưu lại, nên không ai hiệu chỉnh theo nó được.
- **Đào tạo nghề.** Chetty và cộng sự (2026) có hồ sơ thuế với lịch sử thu nhập dài của toàn bộ người Mỹ trưởng thành. Họ so các ước lượng của mình với 37 thử nghiệm, và sai số nhỏ ngang với sai số của chính các thử nghiệm đó.

Ở trường hợp thứ hai, dữ liệu chứa nhiều giá trị trước đó của chính kết quả (thu nhập). Nếu bạn có được một lịch sử như vậy từ trước can thiệp, hãy dùng nó.

### Hoặc tìm một thí nghiệm tự nhiên {#or-find-a-natural-experiment}

Đôi khi một sự kiện ngoài tầm kiểm soát của bạn, như một luật mới hay một cuộc bốc thăm, chia mọi người gần giống như đồng xu. Mỗi thiết kế dưới đây dùng một sự kiện như vậy. Nó không cần giả định "ta đã đo mọi confounder", nhưng cần một giả định khác.

**Difference in differences** so sánh *mức thay đổi*. Năm 2014, một số bang của Mỹ mở rộng bảo hiểm y tế công. Số người trưởng thành tử vong trên 100,000 đi từ 322.7 lên 326.5 ở đó, và từ 376.4 lên 382.7 ở các bang khác (Baker et al., 2025). Số ca tử vong tăng ở cả hai nhóm, nên có một điều gì khác đã đẩy nó lên ở khắp nơi. Mức tăng ở các bang khác cho biết bao nhiêu. Trừ mức đó khỏi mức tăng ở các bang có chính sách mới:

$$
(326.5 - 322.7) - (382.7 - 376.4) = 3.8 - 6.3 = -2.5 .
$$

Vậy ước lượng là giảm 2.5 ca tử vong trên 100,000 người. Nếu chỉ so mức của năm 2014 thì được $$326.5 - 382.7 \approx -56$$. Phần lớn số đó là khác biệt có từ lâu: trước 2014 nó đã là $$322.7 - 376.4 \approx -54$$. Giả định ở đây là nếu không có chính sách, hai nhóm đã thay đổi một lượng như nhau.

**Biến công cụ (instrumental variable)** là một cú đẩy ngẫu nhiên về phía can thiệp. Năm 2008, bang Oregon của Mỹ bốc thăm quyền nộp đơn vào chính loại bảo hiểm này. Người trúng và người không trúng giống nhau tính trung bình, vì việc bốc thăm là ngẫu nhiên. Nhưng việc trúng thăm không quyết định tất cả: khoảng 40% người trúng đã tham gia, và 14% những người còn lại có được bảo hiểm bằng cách khác.

Vậy khoảng 14% đằng nào cũng sẽ tham gia, và chỉ $$40 - 14 = 26\%$$ số người tham gia *vì* họ trúng thăm. Với mọi người khác, việc trúng thăm không thay đổi gì. Vì vậy toàn bộ khác biệt giữa người trúng và người không trúng phải đến từ 26% này. Chia khác biệt đó cho 0.26 thì được tác động trung bình của việc tham gia đối với họ. Ví dụ, nếu người trúng có một kết quả nào đó tốt hơn 2.6 điểm, tác động của việc tham gia sẽ là $$2.6 / 0.26 = 10$$ điểm.

Giả định là cú đẩy không ảnh hưởng đến kết quả theo cách nào khác.

**Regression discontinuity** dựa vào một ngưỡng. Giả sử học bổng dành cho mọi người đạt từ 80 điểm trong một bài kiểm tra. Sinh viên 79 điểm và 80 điểm gần như giống nhau, nhưng chỉ nhóm thứ hai nhận được tiền. Nếu kết quả về sau có một bước nhảy giữa 79 và 80, bước nhảy này là tác động của học bổng, đối với những sinh viên quanh mốc 80. Giả định là không ai tự chọn được để mình nằm ngay trên vạch, ví dụ bằng cách xin giáo viên thêm một điểm.

## Thiết kế thử nghiệm mà bạn đáng lẽ sẽ làm {#design-the-trial-you-would-have-run}

Với dữ liệu quan sát, một thói quen giúp tránh nhiều lỗi: viết ra thử nghiệm mà bạn *ước* mình có, gọi là **target trial** (thử nghiệm đích), rồi làm theo từng phần của nó. Ai đủ điều kiện? So sánh những phương án nào? Khi nào bắt đầu tính giờ? Quy tắc trung tâm là việc đủ điều kiện, việc chọn can thiệp và lúc bắt đầu theo dõi phải rơi vào cùng một thời điểm, **thời điểm 0 (time zero)**.

Vi phạm quy tắc này có thể gây sai lệch lớn hơn cả confounding. Các nghiên cứu trước từng cho rằng người dùng lâu dài statin, một loại thuốc hạ cholesterol, ít bị ung thư hơn hẳn. Dickerman và cộng sự (2019) dùng hồ sơ của 733,804 người trưởng thành để chỉ ra lý do. Nếu chia nhóm theo việc *về sau* người ta có dùng statin hơn bốn năm hay không, tỉ số nguy cơ ung thư là 0.22, tức giảm 78%. Nhưng để vào được nhóm đó, một người phải không bị ung thư trong suốt những năm ấy. Ví dụ, một người mắc ung thư vào năm thứ hai không được tính là người dùng lâu dài. Vậy nhóm này trông khỏe mạnh vì cách nó được định nghĩa, chứ không phải nhờ thuốc. Lỗi này gọi là **immortal time bias** (độ chệch thời gian bất tử). Khi chốt nhóm ở thời điểm 0, trên cùng dữ liệu, tỉ số nguy cơ là 1.02, tức gần như không có tác động.

Nghiên cứu hormone ở Hình 1 được sửa bằng chính ý tưởng này: phân tích mới bắt đầu tính giờ từ lúc một phụ nữ bắt đầu liệu pháp, nên các ca bệnh tim sớm được tính đến.

## Điều này có nghĩa gì với học máy {#what-this-means-for-machine-learning}

**Yếu tố dự đoán tốt không phải lúc nào cũng là nguyên nhân.** Ô dù dự đoán mưa rất tốt; phát ô cho mọi người thì chẳng thay đổi gì. Điểm quan trọng của đặc trưng cho biết mô hình dùng gì, không cho biết điều gì sẽ xảy ra nếu bạn thay đổi đặc trưng đó ([[Interpretability]]). Muốn biết một *mô hình* có ích không, hãy coi việc dùng nó là can thiệp và ngẫu nhiên hóa việc đó ([[Evaluating Prediction Models in Practice]]).

**Lối tắt là những mối liên hệ không ổn định.** Một bộ phân loại ảnh được huấn luyện trên ảnh bò đứng trên cỏ có thể học cách tìm cỏ, rồi thất bại với con bò ở bãi biển. Mối liên hệ giữa con vật và khung cảnh thay đổi theo từng nơi; mối liên hệ giữa con vật và hình dáng thì không. Nếu ảnh huấn luyện cũng có những con bò không đứng trên cỏ, việc tìm cỏ không còn hiệu quả, và mô hình phải dùng hình dáng ([[Distribution Shift]]).

**Ablation là thí nghiệm.** Ablation là bỏ đi hoặc thay đổi một phần của mô hình để xem phần đó đóng góp gì. Chỉ thay đổi phần này, và giữ nguyên dữ liệu, công sức tinh chỉnh và các giá trị khởi tạo ngẫu nhiên. Nếu hai mô hình đã công bố khác nhau ở mười điểm, bạn không thể biết điểm nào trong mười điểm đã làm một mô hình tốt hơn.

**Mô hình ngôn ngữ giúp lập danh sách, không giúp thiết kế.** Trên 174 câu hỏi lấy từ các nghiên cứu đã công bố, một mô hình mạnh gọi đúng tên chiến lược (chẳng hạn difference in differences) trong 81% trường hợp, nhưng chỉ đúng mọi chi tiết của thiết kế trong 38% trường hợp (Sawarni et al., 2026). Vậy hãy hỏi nó về những confounder và hiệu ứng chọn lọc bạn có thể đã bỏ sót, còn việc chọn thiết kế thì giữ lại cho mình.

## Trong thực tế {#in-practice}

1. Viết câu hỏi dưới dạng một hành động: ai, thay đổi gì, so với cái gì, trong bao lâu.
2. Hỏi xem có ngẫu nhiên hóa được thứ gì không: can thiệp, lời mời, hay thứ tự triển khai.
3. Nếu không, viết ra target trial và chốt thời điểm 0.
4. Vẽ đồ thị cùng một người biết can thiệp thật sự được quyết định ra sao. Hiệu chỉnh theo nguyên nhân chung, không bao giờ theo hệ quả.
5. Trước khi nhìn vào kết quả, hãy kiểm tra sự chồng lấp: với mỗi loại người, phải có người được can thiệp và có người không.
6. Cố gắng bác bỏ kết quả bằng một phép thử placebo, và báo cáo nó cạnh con số chính.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Người dùng một ứng dụng thể dục có cân nặng thấp hơn. Nêu hai lời giải thích khác với "ứng dụng có hiệu quả".</summary>

Confounding: người quan tâm đến thể dục vừa cài ứng dụng vừa vốn đã tập luyện. Nhân quả ngược: người vốn đã nhẹ cân hơn thích dùng nó hơn, nên cân nặng dẫn đến ứng dụng chứ không phải ứng dụng dẫn đến cân nặng. Mời ngẫu nhiên một nửa số người trong một nhóm dùng ứng dụng sẽ tách được cả hai khỏi tác động thật.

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

Lời mời là một biến công cụ. Nó thay đổi việc dùng ứng dụng của $$50 - 10 = 40\%$$ số bệnh nhân, và những người này phải giải thích toàn bộ 4 điểm: $$4 / (0.50 - 0.10) = 10$$ điểm, với những người dùng ứng dụng nếu được mời và không dùng nếu không được mời. Điều này giả định rằng lời mời không có tác dụng gì ngoài việc khiến người ta dùng ứng dụng.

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
