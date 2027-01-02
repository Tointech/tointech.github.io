---
title: World Models
subtitle: "Mô hình thế giới: tưởng tượng trước khi hành động"
updated: 2027-01-02
order: 4
tags: [reinforcement-learning, generative-models, planning]
aliases: [World Model, Model-Based Reinforcement Learning, Dreamer, MuZero]
---
> **Vì sao quan trọng?** Trước khi băng qua đường, bạn hình dung điều gì sẽ xảy ra nếu bước đi ngay bây giờ. World model cho máy khả năng đó: nó dự đoán điều gì theo sau một hành động, nhờ vậy agent có thể phạm sai lầm trong tưởng tượng, nơi sai lầm không tốn gì cả. Ngày nay, cụm từ này còn được dùng cho mô hình sinh video và trạng thái ẩn của mô hình ngôn ngữ, nên hãy luôn hỏi mỗi hệ thống thật sự dự đoán cái gì.

**Cần biết trước:** [[Markov Decision Processes]] · [[Policy Gradients]] · [[Autoencoders and VAEs]]<br>**Đọc tiếp:** [[Reinforcement Learning for Reasoning]] · [[LLM Agents and Tool Use]] · [[Diffusion Models]]
{: .nb-path}

## Một ý tưởng, nhiều cách hiểu {#one-idea-several-meanings}
Theo nghĩa lâu đời nhất, **world model** là câu trả lời học được cho câu hỏi "nếu tôi đang ở đây và làm việc này, điều gì xảy ra tiếp theo?":

$$
\hat p(s_{t+1}, r_t \mid s_t, a_t) .
$$

Ở đây $$s_t$$ là trạng thái ở bước $$t$$, $$a_t$$ là hành động thực hiện ở đó và $$r_t$$ là phần thưởng cho hành động ấy (ở các bài trước viết là $$r_{t+1}$$). Công thức này là xác suất của từng cặp trạng thái tiếp theo và phần thưởng có thể xảy ra, khi biết trạng thái và hành động. Dấu mũ trên $$p$$ cho biết mô hình đã học các xác suất này, nên chúng có thể sai. Điểm khác biệt nằm ở **hành động**. Một mô hình dự đoán video biết điều gì *thường xảy ra tiếp theo*. World model phải biết điều gì xảy ra *do việc bạn làm*, tức là câu hỏi về nguyên nhân, không phải về tương quan ([[Causal Inference]]).

Sự khác biệt này lộ ra trong thực tế. Một mô hình học từ video chạy trên cao tốc được yêu cầu "chạy chậm lại". Nó chậm lại, nhưng cũng làm cho dòng xe phía trước đứng yên (Alonso et al., 2024). Trong dữ liệu huấn luyện, tài xế phanh khi dòng xe phanh, nên mô hình học được rằng hai việc này đi cùng nhau, chứ không biết việc nào gây ra việc nào.

Ngày nay, tên gọi này bao gồm những hệ thống khá khác nhau. Có thể phân biệt chúng theo **điều mà mỗi loại được huấn luyện để dự đoán**. Các tên trong bảng được giải thích ở những phần dưới.

| Họ | Dự đoán | Ví dụ | Hợp với |
|---|---|---|---|
| Trạng thái gọn | Một trạng thái nhỏ, từ đó dựng lại được hình ảnh | Dreamer | Luyện tập trong tưởng tượng |
| Chỉ những gì quyết định cần đến | Phần thưởng, value và policy | MuZero | Tìm kiếm và lập kế hoạch |
| Biểu diễn | *Mã* (encoding) của tương lai | V-JEPA 2 | Lập kế hoạch tới một ảnh đích |
| Video tương tác | Các khung hình tiếp theo | Genie, GameNGen | Môi trường có thể nhìn vào |
| Mô hình ngầm | Chỉ token tiếp theo | Mô hình ngôn ngữ | Được nghiên cứu, ít khi dùng trực tiếp |

## Hai cách dùng một mô hình {#two-ways-to-use-a-model}
[[Q-Learning]] và [[Policy Gradients]] là **model-free**: chúng học thẳng cách hành động từ trải nghiệm. Các phương pháp **model-based** học trước xem thế giới phản ứng ra sao, rồi dùng mô hình đó theo một trong hai cách.

- **Để luyện tập.** Huấn luyện một policy bình thường trên trải nghiệm tưởng tượng.
- **Để lập kế hoạch.** Tưởng tượng nhiều chuỗi hành động, thực hiện hành động đầu tiên của chuỗi tốt nhất, xem điều gì thật sự xảy ra, rồi lập kế hoạch lại. Vòng lặp này gọi là **model-predictive control**.

Lý do chính để làm vậy là tiết kiệm dữ liệu, vì các bước tưởng tượng không cần thử nghiệm thật. PETS, một phương pháp lập kế hoạch, đạt điểm ngang hai thuật toán model-free trên một robot chạy mô phỏng, với số bước thật ít hơn 8 lần so với thuật toán này và 125 lần so với thuật toán kia (Chua et al., 2018). Đổi lại, ta có thêm một mạng phải huấn luyện, thêm tính toán, và thêm một kiểu hỏng mới: mô hình có thể sai.

*Tính tay.* Một agent ở vị trí 0 muốn có mặt ở 3 sau ba bước. Ở mỗi bước, nó được chọn $$-1$$, 0 hoặc $$+1$$. Thật ra, hành động $$+1$$ đưa nó đi 1 đơn vị, nhưng mô hình của nó lại tin là 0.9.

- Kế hoạch thứ nhất: trong mô hình, ba lần $$+1$$ kết thúc ở $$3 \cdot 0.9 = 2.7$$, gần 3 hơn mọi kế hoạch khác. Agent đi một bước và thật sự đến vị trí 1.
- Kế hoạch thứ hai: nó thấy mình đang ở 1. Còn hai bước, hai lần $$+1$$ kết thúc ở $$1 + 2 \cdot 0.9 = 2.8$$, vẫn là gần nhất. Nó đi một bước và đến 2.
- Kế hoạch thứ ba: thêm một lần $$+1$$ được dự đoán kết thúc ở 2.9, gần nhất. Nó đến được 3.

Dự đoán nào cũng sai, nhưng mô hình vẫn **xếp hạng các hành động đúng**. Vì agent nhìn lại vị trí thật sau mỗi bước, sai số của một bước không bị mang sang kế hoạch sau.

## Sai số của mô hình lớn dần thế nào {#how-model-errors-grow}
**Sai số nhỏ lớn dần.** Mỗi dự đoán bắt đầu từ dự đoán trước, nên một sai số có từ sớm sẽ bị mang theo. Trong một số thế giới, nó còn lớn lên trên đường đi: hai quả bóng xuất phát gần như cùng một chỗ có thể cách xa nhau sau vài lần nảy.

Giả sử ở mỗi bước mô hình mắc thêm một sai số 0.01, và thế giới kéo giãn mọi sai số sẵn có lên 1.2 lần. Sau một bước, sai số là 0.01. Sau hai bước, nó là $$1.2 \cdot 0.01 + 0.01 = 0.022$$. Sau ba bước, nó là $$1.2 \cdot 0.022 + 0.01 = 0.036$$.

Tổng quát, nếu mỗi bước thêm một sai số nhiều nhất là $$\epsilon$$ và kéo giãn sai số sẵn có nhiều nhất $$L$$ lần, thì sai số sau $$H$$ bước không vượt quá tổng dưới đây. Sai số mới nhất được tính một lần, sai số ngay trước nó đã bị kéo giãn một lần, còn sai số đầu tiên đã bị kéo giãn $$H - 1$$ lần:

$$
\epsilon\,(1 + L + L^2 + \dots + L^{H-1}) .
$$

Đây là cận này với $$\epsilon = 0.01$$:

| Thế giới | Sau 10 bước | Sau 30 bước |
|---|---|---|
| $$L = 1$$, sai số chỉ bị mang theo | 0.10 | 0.30 |
| $$L = 1.2$$, một thế giới bất ổn (sai số bị kéo giãn) | 0.26 | 11.8 |

Ở cả hai hàng, mô hình mắc cùng một sai số cho mỗi bước. Sau 30 bước, sai số là 0.30 ở thế giới này và 11.8 ở thế giới kia. Vì vậy, bạn lập kế hoạch được xa đến đâu phụ thuộc vào thế giới cũng như vào mô hình.

Còn một vấn đề thứ hai. Mô hình được huấn luyện trên các trạng thái thật, nhưng khi dự đoán nhiều bước thì đầu vào của nó lại là chính đầu ra hơi sai của nó. Những đầu vào như vậy không giống dữ liệu huấn luyện (một [[Distribution Shift]]), nên nó mắc sai số lớn hơn trên chúng.

**Bộ lập kế hoạch tìm ra các sai số.** Bộ lập kế hoạch (planner) là phần của agent so sánh các kế hoạch tưởng tượng. Nó tìm những kế hoạch có phần thưởng *dự đoán* cao, mà một dự đoán có thể cao chỉ vì mô hình sai ở chỗ đó. Giả sử 100 kế hoạch đều thật sự đáng giá 10, và mô hình chấm mỗi kế hoạch với một sai số ngẫu nhiên có độ lệch chuẩn 2. Với sai số có phân phối chuẩn, số lớn nhất trong 100 sai số trung bình bằng 2.5 độ lệch chuẩn, ở đây là $$2.5 \cdot 2 = 5$$, nên kế hoạch thắng cuộc trông như đáng giá khoảng 15. Tìm qua nhiều kế hoạch hơn cũng không cho kế hoạch tốt hơn, vì tất cả đều đáng giá 10. Nó chỉ tìm ra một sai số lớn hơn. Hiện tượng này gọi là **model exploitation** (khai thác lỗi của mô hình). Nó giống [[Reinforcement Learning for Reasoning|reward hacking]], khi agent đạt điểm cao mà không làm điều mà điểm số muốn đo.

Ha và Schmidhuber (2018) cho thấy điều này trong một thí nghiệm. Họ huấn luyện một mô hình dự đoán một trò chơi điện tử, trong đó quái vật bắn cầu lửa vào người chơi. Rồi họ huấn luyện một agent né cầu lửa hoàn toàn bên trong mô hình này, mà họ gọi là "giấc mơ", và đưa nó sang trò chơi thật. Một thiết lập gọi là **temperature** (nhiệt độ) quyết định giấc mơ ngẫu nhiên đến đâu. Trong một giấc mơ gần như đoán trước được (temperature 0.10), agent đạt 2086 điểm trong mơ và 193 điểm trong trò chơi thật, không hơn gì hành động ngẫu nhiên (210). Nó đã tìm ra những cách di chuyển khiến lũ quái vật tưởng tượng không bao giờ bắn. Trong một giấc mơ ngẫu nhiên hơn, mánh đó không còn chắc ăn. Ở temperature 1.15, điểm thật tăng lên 1092. Ở 1.30, giấc mơ nhiễu đến mức không còn là nơi luyện tập tốt, và điểm thật giảm xuống 753 (Hình 1).

<figure class="nb-fig">
<svg viewBox="0 0 560 310" width="560" role="img" aria-label="Biểu đồ đường của điểm trung bình theo temperature của giấc mơ. Trong mơ, điểm giảm từ 2086 ở temperature 0.10 xuống 732 ở 1.30. Trong trò chơi thật, điểm tăng từ 193, ngang mức policy ngẫu nhiên (210), lên đỉnh 1092 ở 1.15, rồi giảm còn 753.">
<line class="ax" x1="60" y1="240" x2="470" y2="240"/>
<line class="ax" x1="60" y1="240" x2="60" y2="30"/>
<line class="grid" x1="60" y1="240.0" x2="470" y2="240.0"/><text class="ts" text-anchor="end" x="54" y="244.0">0</text>
<line class="grid" x1="60" y1="194.5" x2="470" y2="194.5"/><text class="ts" text-anchor="end" x="54" y="198.5">500</text>
<line class="grid" x1="60" y1="149.1" x2="470" y2="149.1"/><text class="ts" text-anchor="end" x="54" y="153.1">1000</text>
<line class="grid" x1="60" y1="103.6" x2="470" y2="103.6"/><text class="ts" text-anchor="end" x="54" y="107.6">1500</text>
<line class="grid" x1="60" y1="58.2" x2="470" y2="58.2"/><text class="ts" text-anchor="end" x="54" y="62.2">2000</text>
<line class="cm dash" x1="60" y1="220.9" x2="470" y2="220.9"/>
<path class="c2 thick" d="M100,50.4 L185,52.7 L270,135.9 L355,156.5 L440,173.5"/>
<circle class="f2" cx="100" cy="50.4" r="4.5"/>
<circle class="f2" cx="185" cy="52.7" r="4.5"/>
<circle class="f2" cx="270" cy="135.9" r="4.5"/>
<circle class="f2" cx="355" cy="156.5" r="4.5"/>
<circle class="f2" cx="440" cy="173.5" r="4.5"/>
<path class="c1 thick" d="M100,222.5 L185,222.2 L270,161.1 L355,140.7 L440,171.5"/>
<circle class="f1" cx="100" cy="222.5" r="4.5"/>
<circle class="f1" cx="185" cy="222.2" r="4.5"/>
<circle class="f1" cx="270" cy="161.1" r="4.5"/>
<circle class="f1" cx="355" cy="140.7" r="4.5"/>
<circle class="f1" cx="440" cy="171.5" r="4.5"/>
<text class="ts tc" x="100" y="256">0.10</text>
<text class="ts tc" x="185" y="256">0.50</text>
<text class="ts tc" x="270" y="256">1.00</text>
<text class="ts tc" x="355" y="256">1.15</text>
<text class="ts tc" x="440" y="256">1.30</text>
<text class="t tc" x="265" y="280">temperature của giấc mơ (càng phải càng ngẫu nhiên)</text>
<text class="t tc" x="14" y="135" transform="rotate(-90 14 135)">điểm trung bình</text>
<text class="t" x="196" y="44.7">điểm trong giấc mơ</text>
<text class="t" x="285" y="206">điểm trong trò chơi thật</text>
<text class="ts" x="476" y="224.9">ngẫu nhiên</text></svg>
<figcaption>Hình 1. Cùng những agent đó, chấm điểm trong giấc mơ học được và trong trò chơi thật. Giấc mơ dễ đoán thì bị khai thác: điểm tưởng tượng cao, còn điểm thật ngang mức ngẫu nhiên. Từng lượt chơi dao động nhiều quanh các giá trị trung bình này.
<span class="nb-credit">Dữ liệu: Ha and Schmidhuber (2018), <a href="https://worldmodels.github.io/">World Models</a>, bảng kết quả của thí nghiệm VizDoom. CC BY 4.0. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

Có ba cách khắc phục thường dùng:

- **Tưởng tượng ngắn, từ trạng thái thật.** Bắt đầu từ những trạng thái agent đã thật sự đi qua và chỉ chạy vài bước (Janner et al., 2019). Khi đó sai số có ít thời gian để lớn lên. Phần thưởng đến sau các bước này được thay bằng một ước lượng giá trị học được.
- **Hỏi nhiều mô hình.** Các mạng huấn luyện riêng cho dự đoán gần giống nhau ở nơi có nhiều dữ liệu huấn luyện, và khác nhau ở nơi thiếu dữ liệu. Sự bất đồng đó là lời cảnh báo, và ta có thể phạt những kế hoạch gây ra nó ([[Calibration and Uncertainty]]).
- **Tiếp tục thu dữ liệu thật** bằng policy hiện tại, để mô hình chính xác ở nơi agent bây giờ đi tới.

## Dreamer {#dreamer}
Dự đoán từng pixel của mọi hình ảnh tương lai thì chậm, và phần lớn pixel là những thứ không quan trọng với bài toán, như lá cây và mây trời. Họ Dreamer (Hafner et al., 2020, 2023) nén mỗi hình ảnh thành một **trạng thái ẩn** (latent state) nhỏ, tức một dãy ngắn các con số học được, rồi dự đoán trạng thái ẩn tiếp theo thay vì hình ảnh tiếp theo. Trạng thái này có hai phần, mỗi phần có lý do riêng.

- **Một trí nhớ không có ngẫu nhiên**, $$h_t$$. Một thông tin như "tôi đã nhặt chìa khóa từ 50 bước trước" phải sống được lâu. Nếu ở mỗi bước trong 50 bước đó đều thêm nhiễu ngẫu nhiên thì thông tin sẽ mất, nên phần này được tính không có ngẫu nhiên.
- **Một phần ngẫu nhiên**, $$z_t$$. Giả sử một quả bóng sẽ nảy về $$-1$$ hoặc $$+1$$ với xác suất bằng nhau. Một mô hình không có ngẫu nhiên, học bằng sai số bình phương, sẽ dự đoán giá trị trung bình, 0, đúng cái chỗ duy nhất quả bóng không bao giờ tới. Phần ngẫu nhiên cho phép nó mỗi lần chọn hẳn một tương lai khả dĩ.

Việc huấn luyện chạy trên các bản ghi thật. Ở mỗi bước thật, mô hình làm hai việc:

1. Nó *đoán* $$z_t$$ từ trí nhớ, trước khi thấy hình ảnh.
2. Nó *sửa* phỏng đoán đó bằng hình ảnh.

Việc huấn luyện có hai mục tiêu. Trạng thái đã sửa phải đủ tốt để dựng lại hình ảnh và phần thưởng, và phỏng đoán phải gần với bản đã sửa.

Khi phỏng đoán đã tốt thì không cần hình ảnh nữa, vì phỏng đoán có thể thay cho trạng thái đã sửa. Từ một trạng thái thật, mô hình có thể tự chạy bằng phỏng đoán của mình. Policy luyện tập trên những quỹ đạo tưởng tượng đó, chỉ dài 16 bước. Một hàm giá trị (value) học được ước lượng phần thưởng sẽ đến sau đó (Hình 2).

<figure class="nb-fig">
<img src="/assets/img/notebook/world-models-rssm.png" alt="Hai sơ đồ của một world model qua ba bước thời gian. Bên trái, huấn luyện: ảnh x được mã hóa thành một lưới mã z rồi giải mã lại thành ảnh, còn trí nhớ h nối các bước và nhận hành động. Bên phải, tưởng tượng: chỉ ảnh đầu tiên được mã hóa; các mã sau được dự đoán từ h, và mỗi trạng thái cho ra phần thưởng r, value v và hành động a được đưa vào bước tiếp theo." width="680" loading="lazy">
<figcaption>Hình 2. DreamerV3. Trái: học mô hình từ các chuỗi thật. Các lưới ô nhỏ là phần ngẫu nhiên z, và vì phải dựng lại được hình ảnh từ chúng, chúng buộc phải chứa thông tin về hình ảnh. Phải: học cách hành động. Chỉ ảnh đầu tiên là thật; sau đó mô hình dùng chính phỏng đoán của mình làm đầu vào, và mỗi trạng thái cho ra phần thưởng r, value v và hành động a.
<span class="nb-credit">Nguồn: Hafner et al. (2023), <a href="https://arxiv.org/abs/2301.04104">Mastering Diverse Domains through World Models</a>, Fig. 3 (ghép hai phần a và b cạnh nhau). CC BY 4.0.</span></figcaption>
</figure>

DreamerV3, phiên bản thứ ba, được chạy trên hơn 150 bài toán mà không đổi thiết lập giữa các bài toán. Trong trò chơi Minecraft, nó học được cách lấy kim cương, một việc đòi hỏi một chuỗi dài các bước, mà không hề xem người chơi. Dreamer 4 (2025) thử một việc khó hơn: chỉ học từ 2,541 giờ người chơi được ghi lại, và **không được tập trong trò chơi**. Một agent luyện tập bên trong mô hình làm tốt hơn một agent chỉ bắt chước các bản ghi. Dù vậy, nó chỉ tìm được kim cương trong 0.7% số lượt chơi dài một giờ.

## Mô hình nên dự đoán cái gì? {#what-should-a-model-predict}
Dreamer được huấn luyện để dựng lại hình ảnh. Hai cách tiếp cận khác bỏ việc này, vì nhiều thứ trong hình ảnh không quan trọng cho việc hành động.

**Chỉ những gì quan trọng cho quyết định.** MuZero (Schrittwieser et al., 2020) không bao giờ dựng lại bàn cờ hay màn hình. Với mỗi hành động tưởng tượng, nó dự đoán ba thứ: phần thưởng, giá trị của thế cờ, và nước đi có khả năng tiếp theo. Một phép tìm kiếm trên các dự đoán này chọn ra nước đi. Ở cờ vây, cờ vua và shogi, nó chơi ngang AlphaZero, một chương trình trước đó được cho biết luật chơi; MuZero thì không.

Một ví dụ cho thấy ta tiết kiệm được gì. Hãy hình dung một hành lang có 10 vị trí và một màn hình trên tường chiếu một trong 1,000 bức ảnh ngẫu nhiên. Mô hình dự đoán pixel phải phân biệt $$10 \cdot 1{,}000 = 10{,}000$$ tình huống. Nếu phần thưởng chỉ phụ thuộc vào vị trí, mô hình dự đoán phần thưởng chỉ cần phân biệt 10. Nhược điểm là mô hình biết rất ít ngoài bài toán của nó. Trên những policy khác với policy đã dùng khi huấn luyện, dự đoán value của MuZero rất kém (He et al., 2023).

**Chỉ biểu diễn.** **Joint-embedding predictive architecture** (JEPA), do LeCun đề xuất năm 2022, biến hình ảnh hiện tại và hình ảnh tương lai mỗi cái thành một dãy số, gọi là mã (encoding), rồi dự đoán *mã* của tương lai từ mã của hiện tại. Những chi tiết không ai đoán được có thể đơn giản là bỏ ra ngoài, và không cần phần thưởng, nên nó học được từ bất kỳ video nào. Mối nguy là **collapse** (sụp đổ biểu diễn): nếu mọi thứ đều có cùng một mã thì dự đoán sẽ hoàn hảo và vô dụng. Vì vậy khi huấn luyện cần một biện pháp bảo vệ. Một cách thường dùng là tính mã mục tiêu bằng một bản sao thứ hai của encoder, chỉ thay đổi chậm ([[Self-Supervised Learning]]).

V-JEPA 2 (Assran et al., 2025) là một JEPA cho video, đã được dùng để điều khiển một cánh tay robot. Nó học cách mã hóa từ hơn một triệu giờ video không có hành động, rồi học tác động của hành động từ chưa đến 62 giờ dữ liệu robot. Để hành động, nó mã hóa một bức ảnh đích và tìm những hành động có mã dự đoán gần với ảnh đó. Ở những phòng thí nghiệm chưa từng thấy, nó cầm được cốc trong 65% số lần thử, nhưng với hộp thì chỉ 25%.

Cách tiếp cận nào tốt nhất vẫn còn bỏ ngỏ, và điều đó tùy vào bài toán. Việc dựng lại hình ảnh cho mô hình một thứ để học khi phần thưởng hiếm hoặc khi chưa biết bài toán là gì. Nếu phần thưởng đến thường xuyên và phần lớn hình ảnh là hậu cảnh gây nhiễu thì có thể bỏ qua.

## Mô hình sinh video mà bạn hành động được bên trong {#video-generators-you-can-act-in}
Một hướng khác bắt đầu từ một mô hình sinh video rồi thêm hành động. Một mô hình video thông thường tạo mọi khung hình của một đoạn phim cùng lúc. Một mô hình tương tác phải tạo khung hình tiếp theo từ quá khứ và từ phím vừa bấm, trong một phần nhỏ của giây, và làm được như vậy trong thời gian dài. Từ đó nảy ra ba khó khăn.

**Video trên internet không có nhãn hành động.** Một video trò chơi cho thấy nhân vật đã nhảy, nhưng không cho biết phím nào được bấm. Genie (Bruce et al., 2024) tự tìm ra các nhãn đó từ 30,000 giờ video trò chơi 2D. Một mạng phải mô tả sự thay đổi giữa các khung hình bằng một trong vỏn vẹn 8 mã, còn một mạng khác phải dựng lại khung hình kế tiếp từ quá khứ và mã đó. Với chỉ 8 mã, không còn chỗ để mô tả chính bức hình, nên mỗi mã dần ứng với một kiểu thay đổi, chẳng hạn "sang phải" hay "nhảy".

**Hình ảnh trôi dần.** GameNGen (Valevski et al., 2024) mô phỏng trò DOOM ở 20 khung hình mỗi giây. Mỗi khung hình mới được tạo từ những khung hình mô hình vừa sinh ra. Nếu chỉ huấn luyện trên các khung hình quá khứ thật, hình ảnh tan rã sau 20 đến 30 bước, vì sai số lớn dần qua từng bước như đã nói ở trên. Cách chữa là thêm nhiễu vào các khung hình quá khứ khi huấn luyện, để mô hình học cách *sửa* một quá khứ không hoàn hảo thay vì tin vào nó (Hình 3).

<figure class="nb-fig">
<img src="/assets/img/notebook/world-models-drift.jpg" alt="Hai hàng, mỗi hàng năm khung hình của một hành lang trong trò chơi, nhìn từ một người chơi đứng yên. Ở hàng trên, hình ảnh vỡ dần từ khung thứ ba và kết thúc thành một mớ khối màu hỗn loạn. Ở hàng dưới, cả năm khung đều sắc nét và gần như giống hệt nhau." width="680" loading="lazy">
<figcaption>Hình 3. Hiện tượng trôi dần trong GameNGen, cứ 10 khung hình lấy một, khi người chơi đứng yên. Trên: chỉ huấn luyện với quá khứ sạch. Dưới: huấn luyện với quá khứ có thêm nhiễu.
<span class="nb-credit">Nguồn: Valevski et al. (2024), <a href="https://arxiv.org/abs/2408.14837">Diffusion Models Are Real-Time Game Engines</a>, Fig. 4. CC BY 4.0.</span></figcaption>
</figure>

**Trí nhớ ngắn.** GameNGen thấy hơn 3 giây quá khứ một chút. Số đạn vẫn đúng vì nó hiện trên màn hình ở mọi khung hình. Những gì ở sau lưng người chơi không có trong khung hình nào gần đây, nên có thể đã khác đi khi người chơi quay lại. Genie 3 (2025), một mô hình ra sau, được báo cáo là nhớ những gì nó đã hiển thị trong khoảng một phút.

## Đó có phải là hiểu thế giới thật không? {#is-it-a-real-understanding-of-the-world}
**Dự đoán tốt chưa phải là bằng chứng.** Vafa et al. (2025) huấn luyện một transformer dự đoán quỹ đạo hành tinh, và nó làm rất tốt. Rồi họ huấn luyện nó thêm một chút để xuất ra *lực* tác dụng lên từng hành tinh. Theo định luật hấp dẫn của Newton, lực này hướng về Mặt Trời. Các lực của mô hình thì không, và chúng không khớp với định luật hấp dẫn nào (Hình 4). Nó đã học cách vẽ tiếp quỹ đạo mà không học định luật tạo ra quỹ đạo.

<figure class="nb-fig">
<img src="/assets/img/notebook/world-models-orbit.png" alt="Trái: quỹ đạo Trái Đất với các mũi tên lực thật, tất cả hướng về Mặt Trời. Giữa: cùng quỹ đạo với các mũi tên dự đoán chỉ về nhiều hướng, ít mũi tên hướng về Mặt Trời. Phải: hai công thức, định luật Newton, F tỉ lệ với m1 m2 chia r bình phương, và định luật rút ra từ transformer, một biểu thức rắc rối với các hàm sin lồng nhau." width="680" loading="lazy">
<figcaption>Hình 4. Dự đoán tốt, định luật sai. Các lực thật (trái) đều hướng về Mặt Trời; các lực dự đoán (giữa) thì không, và công thức khớp với chúng (phải) là vô nghĩa.
<span class="nb-credit">Nguồn: Vafa et al. (2025), <a href="https://arxiv.org/abs/2507.06952">What Has a Foundation Model Found?</a>, Fig. 1 (cắt lấy phần về Trái Đất). CC BY 4.0.</span></figcaption>
</figure>

**Mô hình ngôn ngữ cho câu trả lời lẫn lộn.** Một transformer chỉ học từ danh sách nước đi của cờ Othello hóa ra có chứa trạng thái bàn cờ trong các trạng thái ẩn, dù chưa ai cho nó xem bàn cờ. Nó cũng dùng thông tin này: khi các nhà nghiên cứu sửa một ô trong trạng thái ẩn, mô hình chọn những nước đi hợp với bàn cờ đã sửa (Li et al., 2023). Một mô hình khác học từ danh sách các ngã rẽ mà taxi ở New York đã đi. Gần như mọi ngã rẽ nó đề xuất đều có trên bản đồ thật. Nhưng khi bị buộc rẽ ngẫu nhiên ở chỉ 1% số bước, tỉ lệ lộ trình hợp lệ giảm từ 99% xuống 69% (Vafa et al., 2024), vậy là bên trong nó không có một bản đồ đúng. Một mô hình có thể biết *một phần* trạng thái thật và dùng lối tắt cho phần còn lại. Vì vậy hãy kiểm tra xem nó trả lời đúng những câu hỏi nào, và có còn đúng khi tình huống thay đổi hay không.

**Hình ảnh trông thật vẫn có thể sai vật lý.** Với benchmark Physics-IQ, Motamed et al. (2025) quay các thí nghiệm thật rồi yêu cầu mô hình video làm tiếp đoạn phim. Điểm số đo đoạn làm tiếp giống phim thật đến đâu. Hai lần quay cùng một thí nghiệm cũng hơi khác nhau, nên đoạn làm tiếp giống ngang một lần quay thật thứ hai được 100%. Mô hình tốt nhất trong tám mô hình đạt 29.5%, và những mô hình có video trông thật hơn không đạt điểm cao hơn. Mô hình mới hơn có thể làm tốt hơn, nhưng video trông thật vẫn chưa chứng minh là đúng vật lý.

Bốn phép thử cho một world model mới:

1. **Baseline.** Dự đoán của nó có gần sự thật hơn dự đoán tầm thường "không gì thay đổi" không? Hãy nhìn sai số qua nhiều bước, đừng chỉ một bước.
2. **Đổi hành động.** Cùng điểm xuất phát, hành động khác. Những thứ cần đổi có đổi không, và có *chỉ* chúng đổi không?
3. **Trí nhớ.** Nhìn đi chỗ khác, rồi nhìn lại. Chiếc cốc còn ở đó không?
4. **Vòng kín.** Agent dùng nó có làm tốt hơn trong môi trường *thật* không?

Phép thử thứ tư quan trọng nhất, vì nó đo đúng mục đích của mô hình. Trong một bài toán robot, một agent không có world model thành công trong 50% số lần thử. Với một mô hình video 14 tỉ tham số, nó đạt 58%. Với một mô hình nhỏ hơn nhiều, 1.5 tỉ tham số, được huấn luyện thêm trên dữ liệu có hành động, nó đạt 61% (Zhang et al., 2025).

**Trong thực tế:** nếu bạn có trình mô phỏng nhanh và chính xác, hãy dùng nó, vì mô hình học được chỉ thêm sai số. Mô hình học được đáng giá khi thử nghiệm thật chậm, tốn kém hoặc nguy hiểm. Khi đó hãy thu dữ liệu với nhiều *hành động* khác nhau, kể cả hành động tồi. Mô hình chỉ dự đoán được tác động của những hành động giống với những gì nó đã thấy: một mô hình chỉ xem chuyên gia thì chưa bao giờ thấy chiếc cốc bị rơi.

## Tự kiểm tra {#check-yourself}
<details class="nb-check" markdown="1">
<summary markdown="span">Với $$\epsilon = 0.02$$ và $$L = 1$$, cận sai số sau 25 bước là bao nhiêu? Nếu $$L = 1.1$$ thì sao?</summary>

Khi $$L = 1$$, tổng $$1 + L + \dots + L^{24}$$ có 25 số hạng bằng 1: $$0.02 \times 25 = 0.5$$. Khi $$L = 1.1$$, đó là tổng cấp số nhân $$(1.1^{25} - 1)/(1.1 - 1) = 98.3$$, nên cận là $$0.02 \times 98.3 = 1.97$$, lớn hơn khoảng bốn lần. Giảm một nửa sai số mỗi bước xuống 0.01 cũng chỉ đưa cận này về 0.98, vẫn gấp khoảng hai lần cận khi $$L = 1$$.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình dự đoán rất tốt khung hình tiếp theo của video hành trình. Ô tô có thể dùng nó để lập kế hoạch không?</summary>

Chưa được. Nó không nhận góc lái hay phanh làm đầu vào, nên không thể nói một hành động khác sẽ gây ra điều gì. Thêm các đầu vào đó có thể vẫn chưa đủ: khi người lái xe, phanh và kẹt xe xảy ra cùng nhau, nên mô hình có thể học rằng phanh *gây ra* kẹt xe. Hãy đổi hành động từ cùng một điểm xuất phát để kiểm tra, và thu dữ liệu có hành động đa dạng.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">Một agent đạt 900 điểm trong world model và 120 điểm trong trò chơi thật. Chuyện gì đã xảy ra, và bạn thử gì?</summary>

Model exploitation: policy đã tìm ra những tình huống mà mô hình dự đoán nhiều phần thưởng hơn trò chơi thật. Hãy tưởng tượng ít bước hơn và bắt đầu từ trạng thái thật, phạt những chỗ các mô hình bất đồng, làm giấc mơ ngẫu nhiên hơn, và thu dữ liệu thật bằng policy hiện tại.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">MuZero chơi cờ vây xuất sắc bằng mô hình của nó. Chính mô hình đó có cho bạn biết sau 10 nước nữa trên bàn có bao nhiêu quân không?</summary>

Không có lý do gì để tin là được. Nó chỉ được huấn luyện để dự đoán phần thưởng, value và policy, nên số quân chỉ được giữ lại nếu nó giúp ích cho ba thứ đó. Khi chưa biết trước các câu hỏi trong tương lai, một mô hình có dựng lại quan sát là lựa chọn an toàn hơn.
</details>

## Tìm hiểu thêm {#learn-more}
- Ha and Schmidhuber (2018), [World Models](https://worldmodels.github.io/) — bắt đầu từ đây: một bài viết tương tác, bạn có thể tự vặn temperature.
- [Stanford CS224R](https://cs224r.stanford.edu/), [slide về model-based RL](https://cs224r.stanford.edu/slides/11_cs224r_mbrl_2026.pdf) (2026), và [Berkeley CS 185/285](https://rail.eecs.berkeley.edu/deeprlcourse/) — hai cách dùng mô hình, kèm phần toán.
- Huang (2025), [Towards Video World Models](https://www.xunhuang.me/blogs/world_model.html) — bài blog dễ hiểu về những gì mô hình sinh video còn thiếu.
- Xing et al. (2025), [Critique of World Model](https://arxiv.org/abs/2507.05169) — một quan điểm được lập luận tốt về việc world model nên dùng để làm gì.
- Học và lập kế hoạch bằng mô hình: [PETS](https://arxiv.org/abs/1805.12114), [rollout ngắn](https://arxiv.org/abs/1906.08253), [DreamerV3](https://arxiv.org/abs/2301.04104), [Dreamer 4](https://arxiv.org/abs/2509.24527), [MuZero](https://arxiv.org/abs/1911.08265) và [mô hình của nó học được gì](https://arxiv.org/abs/2306.00840), [V-JEPA 2](https://arxiv.org/abs/2506.09985).
- Video tương tác: [Genie](https://arxiv.org/abs/2402.15391), [Genie 3](https://deepmind.google/blog/genie-3-a-new-frontier-for-world-models/), [GameNGen](https://arxiv.org/abs/2408.14837), [DIAMOND](https://arxiv.org/abs/2405.12399) (Alonso et al.).
- Kiểm tra và đánh giá: [Othello](https://arxiv.org/abs/2210.13382), [lộ trình taxi](https://arxiv.org/abs/2406.03689), [quỹ đạo hành tinh](https://arxiv.org/abs/2507.06952), [Physics-IQ](https://arxiv.org/abs/2501.09038), [World-in-World](https://arxiv.org/abs/2510.18135) (Zhang et al.).
