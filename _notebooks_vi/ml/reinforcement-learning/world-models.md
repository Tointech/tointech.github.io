---
title: World Models
subtitle: "Mô hình thế giới: tưởng tượng trước khi hành động"
updated: 2027-01-01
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

Biết trạng thái $$s_t$$ và hành động $$a_t$$, nó dự đoán trạng thái tiếp theo và phần thưởng $$r_t$$. Phần quan trọng là **hành động**. Một mô hình dự đoán video biết điều gì *thường xảy ra tiếp theo*. World model phải biết điều gì xảy ra *do việc bạn làm*, tức là câu hỏi về nguyên nhân, không phải về tương quan ([[Causal Inference]]).

Sự khác biệt này lộ ra trong thực tế. Một mô hình học từ video chạy trên cao tốc được yêu cầu "chạy chậm lại". Nó chậm lại, nhưng cũng làm cho dòng xe phía trước đứng yên (Alonso et al., 2024). Trong dữ liệu huấn luyện, tài xế phanh khi dòng xe phanh, nên mô hình học được rằng hai việc này đi cùng nhau, chứ không biết việc nào gây ra việc nào.

Ngày nay, tên gọi này bao gồm những hệ thống khá khác nhau. Cách phân biệt rõ nhất là hỏi **mỗi loại được huấn luyện để dự đoán cái gì**.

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

Sức hút chính là tiết kiệm dữ liệu. PETS, một phương pháp lập kế hoạch, đạt điểm ngang hai thuật toán model-free trên một robot chạy mô phỏng với số mẫu ít hơn 8 và 125 lần (Chua et al., 2018). Cái giá là thêm một mạng phải huấn luyện, thêm tính toán, và thêm một kiểu hỏng mới.

*Tính tay.* Một agent ở vị trí 0 muốn đến 3. Thật ra, hành động $$+1$$ đưa nó đi 1 đơn vị. Mô hình của nó lại tin là 0.9. Trong mô hình, ba bước $$+1$$ kết thúc ở 2.7, gần 3 hơn mọi kế hoạch khác, nên nó đi một bước và thật sự đến vị trí 1. Nó nhìn lại, lập kế hoạch lại, và đến được 3. Mô hình chưa lúc nào chính xác, nhưng nó **xếp hạng các hành động đúng**, và việc nhìn lại sau mỗi bước đã bỏ sai số đi.

## Sai số của mô hình lớn dần thế nào {#how-model-errors-grow}
**Sai số nhỏ lớn dần.** Mỗi dự đoán bắt đầu từ dự đoán trước, nên một sai số có từ sớm sẽ bị mang theo. Trong một số thế giới, nó còn lớn lên trên đường đi: hai quả bóng xuất phát gần như cùng một chỗ có thể cách xa nhau sau vài lần nảy.

Giả sử ở mỗi bước mô hình mắc thêm một sai số 0.01, và thế giới kéo giãn mọi sai số sẵn có lên 1.2 lần. Sau một bước, sai số là 0.01. Sau hai bước, nó là $$1.2 \cdot 0.01 + 0.01 = 0.022$$. Sau ba bước, nó là $$1.2 \cdot 0.022 + 0.01 = 0.036$$.

Tổng quát, nếu mỗi bước thêm một sai số nhiều nhất là $$\epsilon$$ và kéo giãn sai số sẵn có nhiều nhất $$L$$ lần, thì sai số sau $$H$$ bước không vượt quá

$$
\epsilon\,(1 + L + L^2 + \dots + L^{H-1}) .
$$

Đây là cận này với $$\epsilon = 0.01$$:

| Thế giới | Sau 10 bước | Sau 30 bước |
|---|---|---|
| $$L = 1$$, sai số chỉ bị mang theo | 0.10 | 0.30 |
| $$L = 1.2$$, một thế giới bất ổn | 0.26 | 11.8 |

Vậy bạn lập kế hoạch được xa đến đâu phụ thuộc vào việc thế giới bất ổn thế nào, không kém gì việc mô hình tốt ra sao.

Còn một vấn đề thứ hai. Mô hình phải đọc chính những đầu ra hơi sai của mình, vốn không giống dữ liệu huấn luyện: một [[Distribution Shift]] do nó tự tạo ra.

**Bộ lập kế hoạch săn lùng sai số.** Nó tìm những kế hoạch có phần thưởng *dự đoán* cao. Giả sử 100 kế hoạch đều thật sự đáng giá 10, và mô hình chấm mỗi kế hoạch với một sai số ngẫu nhiên có độ lệch chuẩn 2. Sai số lớn nhất trong 100 sai số như vậy trung bình bằng 2.5 độ lệch chuẩn, nên kế hoạch thắng cuộc trông như đáng giá khoảng 15. Tìm kỹ hơn không cho kế hoạch tốt hơn, chỉ cho sai lầm lớn hơn. Đây là **model exploitation** (khai thác lỗi của mô hình), họ hàng gần của [[Reinforcement Learning for Reasoning|reward hacking]].

Bằng chứng kinh điển đến từ Ha and Schmidhuber (2018). Họ huấn luyện một agent né cầu lửa hoàn toàn bên trong "giấc mơ" học được về một trò chơi, rồi đưa nó sang trò chơi thật. Một núm chỉnh gọi là **temperature** (nhiệt độ) quyết định giấc mơ ngẫu nhiên đến đâu. Trong một giấc mơ gần như đoán trước được, agent đạt 2086 điểm bên trong và 193 điểm bên ngoài, không hơn gì hành động ngẫu nhiên (210): nó đã tìm ra những cách di chuyển khiến lũ quái vật tưởng tượng không bao giờ bắn. Giấc mơ ngẫu nhiên hơn thì khó lừa hơn, và điểm thật tăng lên 1092, cho đến khi quá nhiều nhiễu làm hỏng giấc mơ (Hình 1).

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

Có ba cách khắc phục xuất hiện gần như ở mọi nơi:

- **Tưởng tượng ngắn, từ trạng thái thật.** Bắt đầu từ những trạng thái agent đã thật sự đi qua và chỉ chạy vài bước (Janner et al., 2019). Một ước lượng học được về toàn bộ phần thưởng sau đó thay cho phần còn lại.
- **Hỏi nhiều mô hình.** Các mạng huấn luyện riêng sẽ bất đồng ở nơi thiếu dữ liệu. Sự bất đồng đó là lời cảnh báo, và ta có thể phạt những kế hoạch gây ra nó ([[Calibration and Uncertainty]]).
- **Tiếp tục thu dữ liệu thật** bằng policy hiện tại, để mô hình chính xác ở nơi agent bây giờ đi tới.

## Dreamer {#dreamer}
Dự đoán từng pixel ở tương lai xa thì chậm, và phần lớn công sức đổ vào lá cây và mây trời. Họ Dreamer (Hafner et al., 2020, 2023) nén mỗi hình ảnh thành một **trạng thái ẩn** (latent state) nhỏ rồi dự đoán ở đó. Trạng thái này có hai phần, mỗi phần có lý do riêng.

- **Một trí nhớ không có ngẫu nhiên**, $$h_t$$. Một thông tin như "tôi đã nhặt chìa khóa từ 50 bước trước" phải sống được lâu. Sao chép nó 50 lần kèm nhiễu ngẫu nhiên thì sẽ mất.
- **Một phần ngẫu nhiên**, $$z_t$$. Giả sử một quả bóng sẽ nảy về $$-1$$ hoặc $$+1$$ với xác suất bằng nhau. Một mô hình không có ngẫu nhiên, học bằng sai số bình phương, sẽ dự đoán giá trị trung bình, 0, đúng cái chỗ duy nhất quả bóng không bao giờ tới. Phần ngẫu nhiên cho phép nó mỗi lần chọn hẳn một tương lai khả dĩ.

Việc huấn luyện chạy trên các bản ghi thật. Ở mỗi bước thật, mô hình làm hai việc:

1. Nó *đoán* $$z_t$$ từ trí nhớ, trước khi thấy hình ảnh.
2. Nó *sửa* phỏng đoán đó bằng hình ảnh.

Việc huấn luyện có hai mục tiêu. Trạng thái đã sửa phải đủ tốt để dựng lại hình ảnh và phần thưởng, và phỏng đoán phải gần với bản đã sửa.

Khi phỏng đoán đã tốt thì không cần hình ảnh nữa: từ một trạng thái thật, mô hình có thể tự chạy bằng phỏng đoán của mình. Policy luyện tập trên những quỹ đạo tưởng tượng đó, chỉ dài 16 bước, và một hàm value học được lo phần đến sau (Hình 2).

<figure class="nb-fig">
<img src="/assets/img/notebook/world-models-rssm.png" alt="Hai sơ đồ của một world model qua ba bước thời gian. Bên trái, huấn luyện: ảnh x được mã hóa thành một lưới mã z rồi giải mã lại thành ảnh, còn trí nhớ h nối các bước và nhận hành động. Bên phải, tưởng tượng: chỉ ảnh đầu tiên được mã hóa; các mã sau được dự đoán từ h, và mỗi trạng thái cho ra phần thưởng r, value v và hành động a được đưa vào bước tiếp theo." width="680" loading="lazy">
<figcaption>Hình 2. DreamerV3. Trái: học mô hình từ các chuỗi thật. Các lưới ô nhỏ là phần ngẫu nhiên z, và việc dựng lại hình ảnh giữ cho chúng có thông tin. Phải: học cách hành động. Chỉ ảnh đầu tiên là thật; sau đó mô hình dùng chính phỏng đoán của mình, và mỗi trạng thái cho ra phần thưởng r, value v và hành động a.
<span class="nb-credit">Nguồn: Hafner et al. (2023), <a href="https://arxiv.org/abs/2301.04104">Mastering Diverse Domains through World Models</a>, Fig. 3 (ghép hai phần a và b cạnh nhau). CC BY 4.0.</span></figcaption>
</figure>

DreamerV3 dùng một bộ thiết lập cho hơn 150 bài toán, và lấy được kim cương trong Minecraft từ con số không, không cần người làm mẫu. Dreamer 4 (2025) thử một việc khó hơn: chỉ học từ 2,541 giờ người chơi được ghi lại, và **không được tập trong trò chơi**. Luyện tập bên trong mô hình cho kết quả tốt hơn bắt chước cùng các bản ghi đó. Dù vậy, nó chỉ tìm được kim cương trong 0.7% số lượt chơi dài một giờ, con số cho thấy cả bước tiến lẫn quãng đường còn lại.

## Mô hình nên dự đoán cái gì? {#what-should-a-model-predict}
Dreamer dựng lại hình ảnh. Hai trường phái khác cho rằng như vậy là phí công.

**Chỉ những gì quan trọng cho quyết định.** MuZero (Schrittwieser et al., 2020) không bao giờ dựng lại bàn cờ hay màn hình. Với mỗi hành động tưởng tượng, nó dự đoán ba thứ: phần thưởng, giá trị của thế cờ, và nước đi có khả năng tiếp theo. Một phép tìm kiếm trên các dự đoán này chọn ra nước đi. Nó ngang AlphaZero ở cờ vây, cờ vua và shogi mà không được cho biết luật chơi. Hãy hình dung một hành lang có 10 vị trí và một màn hình trên tường chiếu một trong 1,000 bức ảnh ngẫu nhiên. Mô hình pixel phải đối mặt với 10,000 tình huống; với mô hình chỉ lo phần thưởng thì chỉ có 10. Cái giá là mô hình biết rất ít ngoài bài toán của nó. Trên những policy khác với policy đã dùng khi huấn luyện, dự đoán value của MuZero rất kém (He et al., 2023).

**Chỉ biểu diễn.** **Joint-embedding predictive architecture** (JEPA), do LeCun đề xuất năm 2022, mã hóa cả hiện tại lẫn tương lai, rồi dự đoán *mã* của tương lai. Những chi tiết không ai đoán được có thể đơn giản là bỏ ra ngoài, và không cần phần thưởng, nên nó học được từ bất kỳ video nào. Mối nguy là **collapse** (sụp đổ biểu diễn): nếu mọi thứ đều có cùng một mã thì dự đoán sẽ hoàn hảo và vô dụng. Vì vậy khi huấn luyện cần một biện pháp bảo vệ, chẳng hạn lấy một bản sao thay đổi chậm của encoder làm mục tiêu ([[Self-Supervised Learning]]).

V-JEPA 2 (Assran et al., 2025) cho thấy điều này đem lại gì cho robot. Nó học cách mã hóa từ hơn một triệu giờ video không có hành động, rồi học tác động của hành động từ chưa đến 62 giờ dữ liệu robot. Để hành động, nó mã hóa một bức ảnh đích và tìm những hành động có mã dự đoán gần với ảnh đó. Ở những phòng thí nghiệm chưa từng thấy, nó cầm được cốc trong 65% số lần thử, nhưng với hộp thì chỉ 25%.

Trường phái nào đúng vẫn còn bỏ ngỏ. Đọc theo hướng thực dụng: hãy dựng lại hình ảnh khi phần thưởng hiếm hoặc khi chưa biết bài toán là gì; bỏ qua bước đó khi phần thưởng dồi dào và hậu cảnh gây nhiễu.

## Mô hình sinh video mà bạn hành động được bên trong {#video-generators-you-can-act-in}
Hướng đi nổi bật nhất bắt đầu từ sinh video rồi thêm hành động. Một mô hình video thông thường tạo mọi khung hình cùng lúc. Một mô hình tương tác phải tạo khung hình tiếp theo từ quá khứ và từ phím vừa bấm, trong một phần nhỏ của giây, và làm được như vậy trong thời gian dài. Từ đó nảy ra ba khó khăn.

**Video trên internet không có nhãn hành động.** Genie (Bruce et al., 2024) học chúng từ 30,000 giờ trò chơi 2D. Một mạng phải mô tả sự thay đổi giữa các khung hình bằng một trong vỏn vẹn 8 mã, còn một mạng khác phải dựng lại khung hình kế tiếp từ quá khứ và mã đó. Qua một kênh hẹp như vậy, các mã dần mang nghĩa kiểu "sang phải" hay "nhảy".

**Hình ảnh trôi dần.** GameNGen (Valevski et al., 2024) mô phỏng trò DOOM ở 20 khung hình mỗi giây. Nếu huấn luyện theo cách thông thường, hình ảnh tan rã sau 20 đến 30 bước, chính là sai số lớn dần đã nói ở trên. Cách chữa là thêm nhiễu vào các khung hình quá khứ khi huấn luyện, để mô hình học cách *sửa* một quá khứ không hoàn hảo thay vì tin vào nó (Hình 3).

<figure class="nb-fig">
<img src="/assets/img/notebook/world-models-drift.jpg" alt="Hai hàng, mỗi hàng năm khung hình của một hành lang trong trò chơi, nhìn từ một người chơi đứng yên. Ở hàng trên, hình ảnh vỡ dần từ khung thứ ba và kết thúc thành một mớ khối màu hỗn loạn. Ở hàng dưới, cả năm khung đều sắc nét và gần như giống hệt nhau." width="680" loading="lazy">
<figcaption>Hình 3. Hiện tượng trôi dần trong GameNGen, cứ 10 khung hình lấy một, khi người chơi đứng yên. Trên: chỉ huấn luyện với quá khứ sạch. Dưới: huấn luyện với quá khứ có thêm nhiễu.
<span class="nb-credit">Nguồn: Valevski et al. (2024), <a href="https://arxiv.org/abs/2408.14837">Diffusion Models Are Real-Time Game Engines</a>, Fig. 4. CC BY 4.0.</span></figcaption>
</figure>

**Trí nhớ ngắn.** GameNGen thấy hơn 3 giây quá khứ một chút. Số đạn vẫn đúng vì nó được in trên màn hình, nhưng những gì ở sau lưng bạn có thể thay đổi. Genie 3 (2025) báo cáo trí nhớ hình ảnh khoảng một phút.

## Đó có phải là hiểu thế giới thật không? {#is-it-a-real-understanding-of-the-world}
**Dự đoán tốt chưa phải là bằng chứng.** Vafa et al. (2025) huấn luyện một transformer dự đoán quỹ đạo hành tinh, và nó làm rất tốt. Rồi họ fine-tuning nó để xuất ra *lực* tác dụng lên từng hành tinh. Các lực đó không khớp với định luật hấp dẫn nào (Hình 4). Nó đã học cách vẽ tiếp quỹ đạo, không học Newton.

<figure class="nb-fig">
<img src="/assets/img/notebook/world-models-orbit.png" alt="Trái: quỹ đạo Trái Đất với các mũi tên lực thật, tất cả hướng về Mặt Trời. Giữa: cùng quỹ đạo với các mũi tên dự đoán chỉ về nhiều hướng, ít mũi tên hướng về Mặt Trời. Phải: hai công thức, định luật Newton, F tỉ lệ với m1 m2 chia r bình phương, và định luật rút ra từ transformer, một biểu thức rắc rối với các hàm sin lồng nhau." width="680" loading="lazy">
<figcaption>Hình 4. Dự đoán tốt, định luật sai. Các lực thật (trái) đều hướng về Mặt Trời; các lực dự đoán (giữa) thì không, và công thức khớp với chúng (phải) là vô nghĩa.
<span class="nb-credit">Nguồn: Vafa et al. (2025), <a href="https://arxiv.org/abs/2507.06952">What Has a Foundation Model Found?</a>, Fig. 1 (cắt lấy phần về Trái Đất). CC BY 4.0.</span></figcaption>
</figure>

**Mô hình ngôn ngữ cho câu trả lời lẫn lộn.** Một transformer chỉ học từ danh sách nước đi của cờ Othello hóa ra có chứa trạng thái bàn cờ bên trong, và có dùng nó: sửa bàn cờ bên trong đó thì nước đi thay đổi theo đúng như vậy (Li et al., 2023). Nhưng một mô hình học từ các lộ trình taxi ở New York, với gần như mọi ngã rẽ đều hợp lệ, lại hỏng khi bị buộc ra khỏi đường quen. Chỉ cần rẽ ngẫu nhiên ở 1% số bước, tỉ lệ lộ trình hợp lệ giảm từ 99% xuống 69% (Vafa et al., 2024). Một mô hình có thể nắm được *một phần* trạng thái thật và vá phần còn lại bằng lối tắt. Vì vậy hãy hỏi nó trả lời đúng những câu hỏi nào, và dưới những thay đổi nào.

**Đẹp chưa phải là đúng vật lý.** Physics-IQ (Motamed et al., 2025) quay các thí nghiệm thật rồi yêu cầu mô hình video viết tiếp đoạn phim. Hai lần quay thật của cùng một sự kiện được lấy làm mốc 100%. Mô hình tốt nhất trong tám mô hình đạt 29.5%, và độ chân thực của hình ảnh không cho biết điểm số. Mô hình mới hơn có thể làm tốt hơn, nhưng video trông thật vẫn chưa chứng minh là đúng vật lý.

Khi gặp một world model mới, bốn phép thử sau cho bạn biết nhiều nhất:

1. **Baseline.** Nó có thắng "không gì thay đổi" không? Hãy nhìn sai số qua nhiều bước, đừng chỉ một bước.
2. **Đổi hành động.** Cùng điểm xuất phát, hành động khác. Những thứ cần đổi có đổi không, và có *chỉ* chúng đổi không?
3. **Trí nhớ.** Nhìn đi chỗ khác, rồi nhìn lại. Chiếc cốc còn ở đó không?
4. **Vòng kín.** Agent dùng nó có làm tốt hơn trong môi trường *thật* không?

Phép thử cuối cùng là phép quyết định. Trong một bài toán robot, một mô hình video 1.5 tỉ tham số đã tinh chỉnh với hành động giúp agent nhiều hơn một mô hình 14 tỉ tham số chưa được tinh chỉnh (thành công 61% so với 58%, còn agent một mình là 50%; Zhang et al., 2025).

**Trong thực tế:** nếu bạn có trình mô phỏng nhanh và chính xác, hãy dùng nó, vì mô hình học được chỉ thêm sai số. Mô hình học được đáng giá khi thử nghiệm thật chậm, tốn kém hoặc nguy hiểm. Khi đó hãy đưa sự đa dạng vào *hành động*, kể cả hành động tồi: một mô hình chỉ xem chuyên gia thì chưa bao giờ thấy chiếc cốc bị rơi.

## Tự kiểm tra {#check-yourself}
<details class="nb-check" markdown="1">
<summary markdown="span">Với $$\epsilon = 0.02$$ và $$L = 1$$, cận sai số sau 25 bước là bao nhiêu? Nếu $$L = 1.1$$ thì sao?</summary>

Khi $$L = 1$$, tổng có 25 số hạng bằng nhau: $$0.02 \times 25 = 0.5$$. Khi $$L = 1.1$$, cận là $$0.02 \times (1.1^{25} - 1)/0.1 = 1.97$$, lớn hơn khoảng bốn lần. Một chút bất ổn còn quan trọng hơn việc giảm một nửa sai số một bước.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình dự đoán rất tốt khung hình tiếp theo của video hành trình. Ô tô có thể dùng nó để lập kế hoạch không?</summary>

Chưa được. Nó không nhận góc lái hay phanh làm đầu vào, nên không thể nói một hành động khác sẽ gây ra điều gì. Thêm các đầu vào đó có thể vẫn chưa đủ: khi người lái xe, phanh và kẹt xe xảy ra cùng nhau, nên mô hình có thể học rằng phanh *gây ra* kẹt xe. Hãy đổi hành động từ cùng một điểm xuất phát để kiểm tra, và thu dữ liệu có hành động đa dạng.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">Một agent đạt 900 điểm trong world model và 120 điểm trong trò chơi thật. Chuyện gì đã xảy ra, và bạn thử gì?</summary>

Model exploitation: policy đã tìm ra những chỗ mà mô hình lạc quan sai. Hãy tưởng tượng ít bước hơn và bắt đầu từ trạng thái thật, phạt những chỗ các mô hình bất đồng, làm giấc mơ ngẫu nhiên hơn, và thu dữ liệu thật bằng policy hiện tại.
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
