---
title: Figures and Tables
subtitle: "Vẽ hình và lập bảng cho bài báo khoa học"
updated: 2027-01-02
order: 5
tags: [research-craft, visualization, writing]
aliases: [Scientific Figures, Data Visualization, Plotting Results]
---
> **Vì sao quan trọng?** Nhiều người đọc xem hình từ rất sớm, và người đang vội có khi chẳng xem gì khác. Một hình tốt giúp họ kiểm tra luận điểm của bạn trong vài giây. Một hình cẩu thả thì che mất hiệu ứng có thật, hoặc cho thấy một hiệu ứng không hề có. Bài này gom lại một số ít quy tắc để tránh điều đó. Phần lớn đã được kiểm tra bằng thí nghiệm với người đọc, và không quy tắc nào đòi hỏi năng khiếu mỹ thuật.

**Cần biết trước:** [[Experiments and Statistics]] · [[Evaluation Metrics]]<br>**Đọc tiếp:** [[Writing a Paper]] · [[Reading Papers]] · [[Experiment Tracking and Reproducibility]]
{: .nb-path}

## Bắt đầu từ câu hỏi {#start-from-the-question}

Trước khi mở thư viện vẽ hình, hãy viết ra một câu: *xem xong hình này, người đọc phải tin rằng ...*. "Kết quả trên benchmark" chỉ là một chủ đề. "Phương pháp của chúng tôi chỉ cần một phần tư số nhãn để đạt cùng accuracy" mới là một luận điểm, và nó đã cho bạn biết phải vẽ gì: accuracy trên trục dọc, số mẫu có nhãn trên trục ngang, và mỗi phương pháp một đường cong. Khi đó luận điểm chính là khoảng cách theo chiều ngang giữa hai đường. Nếu phương pháp cũ đạt 80% với 4,000 nhãn còn phương pháp mới chỉ cần 1,000, người đọc nhìn thấy ngay một phần tư đó.

Câu đó cũng cho biết phép so sánh nào phải thật dễ thấy, và phép so sánh quyết định loại biểu đồ. Trong bảng dưới, khoảng tin cậy là một đoạn ngắn cho biết giá trị bất định đến đâu, còn trục bị cắt là trục không bắt đầu từ 0. Cả hai được giải thích ở phần sau.

| Người đọc cần so sánh | Nên vẽ | Nên tránh |
|---|---|---|
| vài phương pháp theo một con số | chấm kèm khoảng tin cậy, xếp theo giá trị | cột trên trục bị cắt, biểu đồ tròn |
| xu hướng theo số bước huấn luyện, lượng dữ liệu hay kích thước mô hình | đường, ít thôi, ghi tên ở cuối đường | mười hai đường và một ô liệt kê tên của chúng |
| hai phương pháp trên cùng các tác vụ hoặc cùng các seed ngẫu nhiên | mỗi tác vụ hoặc seed một hiệu số | hai nhóm chấm tách rời |
| hai đại lượng số | biểu đồ phân tán (scatter plot) | hai trục y trên một hình |
| giá trị trên một lưới | heatmap (lưới các ô màu) đi từ tối đến sáng | mặt 3D |
| giá trị chính xác để người khác trích dẫn | bảng | biểu đồ ghi số trên từng cột |

Nếu không viết nổi câu đó, có lẽ hình này nên nằm trong phụ lục, hoặc trong ghi chép riêng của bạn.

## Đặt phép so sánh lên một trục chung {#put-the-comparison-on-a-shared-axis}

Vì sao nên dùng chấm và cột, thay vì hình tròn và bong bóng? Biểu đồ có thể thể hiện một giá trị bằng chiều cao, độ dài, góc hay diện tích, và mắt người đọc một số cách trong đó chính xác hơn hẳn các cách khác. Năm 1984, Cleveland và McGill cho người tham gia xem những biểu đồ đơn giản có hai giá trị được đánh dấu, rồi hỏi giá trị nhỏ bằng bao nhiêu phần trăm giá trị lớn. Chẳng hạn nếu hai giá trị là 30 và 50 thì đáp án đúng là 60%, và ai nói 56% thì lệch 4 điểm. Heer và Bostock (2010) làm lại thí nghiệm này trên mạng và thêm nhiều loại biểu đồ. Hình 1 là kết quả của họ.

<figure class="nb-fig">
<svg viewBox="0 0 620 322" width="620" role="img" aria-label="Biểu đồ chấm về sai số log trung bình kèm khoảng 95% cho chín cách vẽ hai con số. Đọc theo vị trí chính xác nhất, rồi đến độ dài và góc, sau cùng là diện tích">
<line class="grid" x1="270.0" y1="30.0" x2="270.0" y2="276.0"/>
<text class="ts tc" x="270.0" y="291.0">1</text>
<line class="grid" x1="335.0" y1="30.0" x2="335.0" y2="276.0"/>
<text class="ts tc" x="335.0" y="291.0">1.5</text>
<line class="grid" x1="400.0" y1="30.0" x2="400.0" y2="276.0"/>
<text class="ts tc" x="400.0" y="291.0">2</text>
<line class="grid" x1="465.0" y1="30.0" x2="465.0" y2="276.0"/>
<text class="ts tc" x="465.0" y="291.0">2.5</text>
<line class="grid" x1="530.0" y1="30.0" x2="530.0" y2="276.0"/>
<text class="ts tc" x="530.0" y="291.0">3</text>
<line class="ax" x1="270.0" y1="276.0" x2="530.0" y2="276.0"/>
<text class="t tc" x="400.0" y="310.0">sai số log trung bình (càng trái càng tốt)</text>
<text class="ts" x="618.0" y="22.0" text-anchor="end">thường lệch</text>
<text class="tb" x="4.0" y="48.0">vị trí</text>
<text class="t" x="248.0" y="48.0" text-anchor="end">hai cột cạnh nhau</text>
<line class="c1" x1="269.2" y1="44.0" x2="335.0" y2="44.0"/>
<circle class="f1" cx="302.0" cy="44.0" r="4.5"/>
<text class="t" x="618.0" y="48.0" text-anchor="end">2.2 điểm</text>
<text class="t" x="248.0" y="75.0" text-anchor="end">cột chồng, đoạn dưới cùng</text>
<line class="c1" x1="299.1" y1="71.0" x2="344.2" y2="71.0"/>
<circle class="f1" cx="321.6" cy="71.0" r="4.5"/>
<text class="t" x="618.0" y="75.0" text-anchor="end">2.5 điểm</text>
<text class="t" x="248.0" y="102.0" text-anchor="end">hai cột cách xa nhau</text>
<line class="c1" x1="310.5" y1="98.0" x2="376.3" y2="98.0"/>
<circle class="f1" cx="343.2" cy="98.0" r="4.5"/>
<text class="t" x="618.0" y="102.0" text-anchor="end">2.8 điểm</text>
<text class="tb" x="4.0" y="129.0">độ dài</text>
<text class="t" x="248.0" y="129.0" text-anchor="end">đoạn ở hai cột chồng</text>
<line class="c2" x1="368.7" y1="125.0" x2="426.3" y2="125.0"/>
<circle class="f2" cx="397.6" cy="125.0" r="4.5"/>
<text class="t" x="618.0" y="129.0" text-anchor="end">3.8 điểm</text>
<text class="t" x="248.0" y="156.0" text-anchor="end">đoạn trong một cột</text>
<line class="c2" x1="401.5" y1="152.0" x2="463.0" y2="152.0"/>
<circle class="f2" cx="432.0" cy="152.0" r="4.5"/>
<text class="t" x="618.0" y="156.0" text-anchor="end">4.6 điểm</text>
<text class="tb" x="4.0" y="183.0">góc</text>
<text class="t" x="248.0" y="183.0" text-anchor="end">miếng bánh tròn</text>
<line class="c3" x1="406.1" y1="179.0" x2="442.6" y2="179.0"/>
<circle class="f3" cx="424.5" cy="179.0" r="4.5"/>
<text class="t" x="618.0" y="183.0" text-anchor="end">4.4 điểm</text>
<text class="tb" x="4.0" y="210.0">diện tích</text>
<text class="t" x="248.0" y="210.0" text-anchor="end">bong bóng</text>
<line class="c3" x1="452.8" y1="206.0" x2="512.9" y2="206.0"/>
<circle class="f3" cx="482.7" cy="206.0" r="4.5"/>
<text class="t" x="618.0" y="210.0" text-anchor="end">6.1 điểm</text>
<text class="t" x="248.0" y="237.0" text-anchor="end">hình chữ nhật</text>
<line class="c3" x1="441.3" y1="233.0" x2="486.6" y2="233.0"/>
<circle class="f3" cx="463.8" cy="233.0" r="4.5"/>
<text class="t" x="618.0" y="237.0" text-anchor="end">5.5 điểm</text>
<text class="t" x="248.0" y="264.0" text-anchor="end">ô treemap</text>
<line class="c3" x1="457.4" y1="260.0" x2="497.8" y2="260.0"/>
<circle class="f3" cx="477.5" cy="260.0" r="4.5"/>
<text class="t" x="618.0" y="264.0" text-anchor="end">5.9 điểm</text>
</svg>
<figcaption>Hình 1. Người xem ước lượng tỷ lệ giữa hai giá trị chính xác đến đâu, theo loại biểu đồ, kèm khoảng 95%. Trục ngang là log<sub>2</sub>(|ước lượng − giá trị thật| + 1/8), với chênh lệch tính theo điểm phần trăm, để vài lần lệch rất lớn không lấn át giá trị trung bình. Chẳng hạn lệch 2 điểm thành log<sub>2</sub>(2.125) ≈ 1.1. Cột bên phải đổi mỗi trung bình ngược về điểm. Chiều cao tính từ cùng một đường (xanh dương) được đọc tốt nhất, độ dài không bắt đầu từ cùng một đường (cam) và góc kém hơn, còn diện tích kém nhất.
<span class="nb-credit">Dữ liệu: Heer và Bostock (2010), <a href="https://homes.cs.washington.edu/~jheer/files/2010-MTurk-CHI.pdf">Crowdsourcing Graphical Perception</a>, Hình 4, đọc từ hình vector. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

Mức lệch thường gặp tăng từ khoảng 2 điểm với hai cột cạnh nhau lên khoảng 6 điểm với bong bóng. Từ đó có quy tắc: **hãy để phép so sánh quan trọng nhất nằm ở vị trí trên một trục chung, và đặt những thứ cần so sánh cạnh nhau.** Màu sắc, kích thước và hình dạng dành cho thông tin kém quan trọng hơn. Kết quả này cũng giải thích vì sao cột chồng khó đọc. Chỉ các đoạn dưới cùng cùng bắt đầu từ một đường. Mọi đoạn còn lại bắt đầu ở những độ cao khác nhau, nên chỉ có thể ước lượng bằng độ dài.

Đây là trung bình trên nhiều người, còn từng người đọc thì khác nhau. Trong một nghiên cứu sau này, 20 đến 25% số người luôn đọc tốt hơn với một loại biểu đồ khác biểu đồ cột (Davis và cộng sự, 2022).

## Chọn trục không phóng đại {#choose-an-axis-that-does-not-exaggerate}

Cột thể hiện giá trị bằng độ dài của nó, nên độ dài phải bắt đầu từ 0. Nếu trục bắt đầu cao hơn thì bức hình sai, dù mọi nhãn trên trục đều đúng: trên trục bắt đầu từ 80, cột của 90 dài gấp đôi cột của 85. Qua năm thí nghiệm của Yang và cộng sự (2021), 83.5% người tham gia thấy chênh lệch lớn hơn khi cột bắt đầu từ một số lớn hơn 0. Cảnh báo họ ngay trước đó làm hiệu ứng yếu đi nhưng không mất.

Tuy vậy, không phải biểu đồ nào cũng phải bắt đầu từ 0. Tăng accuracy từ 84.4% lên 85.2% có thể đáng kể, mà trên trục từ 0 đến 100 thì không ai nhìn ra. Khi đó hãy dùng thứ khác thay cho cột. Chấm và đường thể hiện vị trí chứ không phải độ dài, nên trục của chúng có thể bắt đầu gần dữ liệu. Ngay cả khi đó, một trục hẹp vẫn làm chênh lệch nhỏ trông to (Correll và cộng sự, 2020), nên hãy cho người đọc một thứ để so: vẽ vào cùng hình xem kết quả dao động bao nhiêu giữa các lần chạy. Hình 2 làm như vậy cho ba phương pháp giả định: baseline A với accuracy trung bình 84.4%, baseline B với 84.8%, và "ours" (phương pháp mới) với 85.2%.

<figure class="nb-fig">
<svg viewBox="0 0 640 300" width="640" role="img" aria-label="Trái: ba cột trên trục bắt đầu từ 84, cột của phương pháp mới trông cao gấp ba cột baseline. Phải: cùng kết quả đó, mỗi phương pháp năm chấm kèm trung bình và khoảng tin cậy, và hiệu theo từng seed so với baseline với khoảng tin cậy không chứa số 0">
<text class="tb" x="4.0" y="16.0">trước</text>
<text class="tb" x="290.0" y="16.0">sau</text>
<line class="grid" x1="44.0" y1="262.0" x2="230.0" y2="262.0"/>
<text class="ts" x="38.0" y="266.0" text-anchor="end">84</text>
<line class="grid" x1="44.0" y1="193.0" x2="230.0" y2="193.0"/>
<text class="ts" x="38.0" y="197.0" text-anchor="end">84.5</text>
<line class="grid" x1="44.0" y1="124.0" x2="230.0" y2="124.0"/>
<text class="ts" x="38.0" y="128.0" text-anchor="end">85</text>
<line class="grid" x1="44.0" y1="55.0" x2="230.0" y2="55.0"/>
<text class="ts" x="38.0" y="59.0" text-anchor="end">85.5</text>
<rect class="f1" x="58.0" y="206.8" width="42.0" height="55.2" fill-opacity="0.75"/>
<text class="ts tc" x="79.0" y="278.0">baseline A</text>
<rect class="f1" x="116.0" y="151.6" width="42.0" height="110.4" fill-opacity="0.75"/>
<text class="ts tc" x="137.0" y="278.0">baseline B</text>
<rect class="f2" x="174.0" y="96.4" width="42.0" height="165.6" fill-opacity="0.75"/>
<text class="ts tc" x="195.0" y="278.0">ours</text>
<line class="ax" x1="44.0" y1="262.0" x2="230.0" y2="262.0"/>
<text class="ts" x="4.0" y="36.0">accuracy (%)</text>
<line class="grid" x1="380.0" y1="30.0" x2="380.0" y2="142.0"/>
<text class="ts tc" x="380.0" y="157.0">83.5</text>
<line class="grid" x1="426.0" y1="30.0" x2="426.0" y2="142.0"/>
<text class="ts tc" x="426.0" y="157.0">84</text>
<line class="grid" x1="472.0" y1="30.0" x2="472.0" y2="142.0"/>
<text class="ts tc" x="472.0" y="157.0">84.5</text>
<line class="grid" x1="518.0" y1="30.0" x2="518.0" y2="142.0"/>
<text class="ts tc" x="518.0" y="157.0">85</text>
<line class="grid" x1="564.0" y1="30.0" x2="564.0" y2="142.0"/>
<text class="ts tc" x="564.0" y="157.0">85.5</text>
<line class="grid" x1="610.0" y1="30.0" x2="610.0" y2="142.0"/>
<text class="ts tc" x="610.0" y="157.0">86</text>
<line class="ax" x1="380.0" y1="142.0" x2="610.0" y2="142.0"/>
<text class="ts tc" x="495.0" y="173.0">accuracy (%)</text>
<text class="t" x="366.0" y="54.0" text-anchor="end">baseline A</text>
<circle class="f1" cx="435.2" cy="41.0" r="3.2" fill-opacity="0.55"/>
<circle class="f1" cx="481.2" cy="41.0" r="3.2" fill-opacity="0.55"/>
<circle class="f1" cx="416.8" cy="41.0" r="3.2" fill-opacity="0.55"/>
<circle class="f1" cx="518.0" cy="41.0" r="3.2" fill-opacity="0.55"/>
<circle class="f1" cx="462.8" cy="41.0" r="3.2" fill-opacity="0.55"/>
<line class="c1" x1="413.7" y1="55.0" x2="511.9" y2="55.0"/>
<circle class="f1" cx="462.8" cy="55.0" r="4.5"/>
<text class="t" x="366.0" y="90.0" text-anchor="end">baseline B</text>
<circle class="f1" cx="481.2" cy="77.0" r="3.2" fill-opacity="0.55"/>
<circle class="f1" cx="545.6" cy="77.0" r="3.2" fill-opacity="0.55"/>
<circle class="f1" cx="444.4" cy="77.0" r="3.2" fill-opacity="0.55"/>
<circle class="f1" cx="527.2" cy="77.0" r="3.2" fill-opacity="0.55"/>
<circle class="f1" cx="499.6" cy="77.0" r="3.2" fill-opacity="0.55"/>
<line class="c1" x1="450.5" y1="91.0" x2="548.7" y2="91.0"/>
<circle class="f1" cx="499.6" cy="91.0" r="4.5"/>
<text class="t" x="366.0" y="126.0" text-anchor="end">ours</text>
<circle class="f2" cx="518.0" cy="113.0" r="3.2" fill-opacity="0.55"/>
<circle class="f2" cx="600.8" cy="113.0" r="3.2" fill-opacity="0.55"/>
<circle class="f2" cx="453.6" cy="113.0" r="3.2" fill-opacity="0.55"/>
<circle class="f2" cx="564.0" cy="113.0" r="3.2" fill-opacity="0.55"/>
<circle class="f2" cx="545.6" cy="113.0" r="3.2" fill-opacity="0.55"/>
<line class="c2" x1="467.9" y1="127.0" x2="604.9" y2="127.0"/>
<circle class="f2" cx="536.4" cy="127.0" r="4.5"/>
<text class="t" x="366.0" y="226.0" text-anchor="end">ours − A</text>
<text class="ts" x="366.0" y="241.0" text-anchor="end">cùng seed</text>
<line class="grid" x1="380.0" y1="204.0" x2="380.0" y2="258.0"/>
<text class="ts tc" x="380.0" y="273.0">−0.5</text>
<line class="cm dash" x1="437.5" y1="204.0" x2="437.5" y2="258.0"/>
<text class="ts tc" x="437.5" y="273.0">0</text>
<line class="grid" x1="495.0" y1="204.0" x2="495.0" y2="258.0"/>
<text class="ts tc" x="495.0" y="273.0">0.5</text>
<line class="grid" x1="552.5" y1="204.0" x2="552.5" y2="258.0"/>
<text class="ts tc" x="552.5" y="273.0">1</text>
<line class="grid" x1="610.0" y1="204.0" x2="610.0" y2="258.0"/>
<text class="ts tc" x="610.0" y="273.0">1.5</text>
<line class="ax" x1="380.0" y1="258.0" x2="610.0" y2="258.0"/>
<text class="ts tc" x="495.0" y="290.0">chênh lệch (điểm)</text>
<circle class="f2" cx="483.5" cy="220.0" r="3.2" fill-opacity="0.55"/>
<circle class="f2" cx="495.0" cy="220.0" r="3.2" fill-opacity="0.55"/>
<circle class="f2" cx="541.0" cy="220.0" r="3.2" fill-opacity="0.55"/>
<circle class="f2" cx="541.0" cy="212.0" r="3.2" fill-opacity="0.55"/>
<circle class="f2" cx="587.0" cy="220.0" r="3.2" fill-opacity="0.55"/>
<line class="c2" x1="478.0" y1="236.0" x2="581.0" y2="236.0"/>
<circle class="f2" cx="529.5" cy="236.0" r="4.5"/>
</svg>
<figcaption>Hình 2. Cùng một bộ kết quả giả định, vẽ hai lần, mỗi phương pháp chạy năm seed (các lần chạy chỉ khác nhau do may rủi). Trước: cột bắt đầu từ 84, nên cột của "ours" cao 85.2 − 84 = 1.2 còn cột của baseline A chỉ cao 0.4. "Ours" trông tốt gấp ba, và không có gì cho thấy các lần chạy dao động bao nhiêu. Sau: mỗi seed một chấm nhỏ, kèm trung bình và khoảng tin cậy 95%. Phần dưới lấy hiệu của hai phương pháp theo từng seed, đúng phép so sánh mà luận điểm nói tới (tính toán).</figcaption>
</figure>

**Thang log** dành cho tỷ lệ. Trên trục log, các bước bằng nhau nghĩa là nhân với cùng một số: từ 1 đến 10 xa bằng từ 10 đến 100. Hãy dùng nó khi các giá trị chạy chẳng hạn từ 10 đến 1,000,000, hoặc khi luận điểm nói về phép nhân, như "với gấp mười lần dữ liệu". Thang log còn giúp dễ thấy một quy luật hay gặp. Giả sử lỗi giảm một nửa mỗi khi dữ liệu tăng gấp bốn: 8% với 1,000 mẫu, 4% với 4,000, 2% với 16,000. Đây là một **luật lũy thừa** (power law), $$y = a x^{-b}$$, trong đó $$x$$ là lượng dữ liệu, $$y$$ là lỗi, $$a$$ là một hằng số, còn $$b$$ cho biết lỗi giảm nhanh đến đâu. Ở đây $$b = 0.5$$, vì $$4^{-0.5} = 1/2$$. Nếu cả hai trục đều là thang log, luật lũy thừa trở thành đường thẳng,

$$
\log y = \log a - b \log x ,
$$

và độ dốc của nó là $$-b$$, ở đây là −0.5. Hãy ghi "thang log" trên trục, và đừng bao giờ vẽ cột trên trục log. Chia cho mười mãi cũng không tới 0, nên trục log không có số 0, và chỗ bắt đầu của cột là tùy tiện.

## Cho thấy nhiễu {#show-the-noise}

Chỉ một con số trung bình thì người đọc không biết chạy lại có ra kết quả như vậy không. Với 3 đến 10 lần chạy, có một cách đơn giản để cho thấy điều đó: **vẽ mỗi lần chạy thành một chấm**, rồi thêm trung bình và một khoảng tin cậy. Các chấm còn cho thấy những gì mà trung bình và thanh sai số che đi. Weissgerber và cộng sự (2015) đưa ra bốn bộ dữ liệu, một bộ đối xứng, một bộ có điểm ngoại lai (một giá trị nằm xa hẳn các giá trị khác), một bộ chia thành hai cụm và một bộ có cỡ nhóm lệch nhau, mà cả bốn cho ra gần như cùng một biểu đồ cột.

### Nói rõ thanh sai số là gì {#say-what-the-error-bar-is}

Thanh sai số (error bar) có thể mang ít nhất ba nghĩa, với độ dài khác nhau. Lấy năm giá trị accuracy của baseline A trong Hình 2: 84.1, 84.6, 83.9, 85.0 và 84.4, trung bình 84.4.

- **Độ lệch chuẩn**, 0.43: một lần chạy thường cách trung bình bao xa. Khoảng cách tới 84.4 lần lượt là −0.3, 0.2, −0.5, 0.6 và 0. Bình phương chúng, cộng lại (0.74), chia cho số lần chạy trừ một (4), rồi lấy căn bậc hai: $$\sqrt{0.74/4} = 0.43$$. Chạy thêm không làm nó nhỏ đi, vì từng lần chạy vẫn dao động như trước.
- **Sai số chuẩn**, $$0.43 / \sqrt 5 = 0.19$$: trung bình của 5 lần chạy bất định đến mức nào. Nó nhỏ dần khi bạn chạy thêm.
- **Khoảng tin cậy 95%**, $$84.4 \pm 2.78 \times 0.19 = 84.4 \pm 0.53$$: một khoảng cho trung bình thật, tức giá trị bạn sẽ có từ rất nhiều lần chạy. Các khoảng tính theo cách này chứa trung bình thật trong 95% số thí nghiệm. Hệ số 2.78 lấy từ bảng phân phối t với năm lần chạy. Với ba lần chạy, nó là 4.30, vì quá ít lần chạy thì độ dao động cũng được ước lượng kém.

Vậy cùng năm lần chạy đó, thanh sai số có thể dài 0.19, 0.43 hoặc 0.53 về mỗi phía, và sai số chuẩn luôn trông đẹp nhất. Người đọc không được cho biết đó là loại nào thì không dùng được nó. Hãy ghi vào chú thích hình: thanh đó là gì, tính trên bao nhiêu lần chạy, và giữa các lần chạy cái gì thay đổi (seed, cách chia dữ liệu, hay cả hai). Bảng kiểm (checklist) của NeurIPS cũng yêu cầu đúng những thông tin này.

### Đừng kết luận từ chỗ chồng lấn {#do-not-judge-by-overlap}

Ta rất dễ nói "hai thanh sai số chồng lên nhau, vậy là không khác gì". Điều đó sai, và một phép tính cho thấy vì sao. Lấy hai phương pháp có các lần chạy không liên quan gì đến nhau. Cả hai trung bình đều tính từ nhiều lần chạy, có sai số chuẩn 0.2, và hai khoảng tin cậy 95% vừa chạm nhau:

1. Khi có nhiều lần chạy, hệ số cho khoảng 95% là 1.96 thay vì 2.78. Vì vậy mỗi khoảng kéo dài $$1.96 \times 0.2 = 0.392$$ về mỗi phía của trung bình. Hai khoảng chạm nhau, nên hai trung bình cách nhau $$2 \times 0.392 = 0.784$$.
2. Hiệu của hai trung bình có sai số chuẩn riêng. Phương sai của các giá trị độc lập thì cộng lại, nên sai số chuẩn đó là $$\sqrt{0.2^2 + 0.2^2} = \sqrt 2 \times 0.2 = 0.283$$. Số này nhỏ hơn $$0.2 + 0.2 = 0.4$$, con số mà ta vô tình dùng khi đặt hai thanh sai số cạnh nhau để so.
3. Vậy khoảng cách bằng $$0.784 / 0.283 = 2.77$$ lần sai số chuẩn của hiệu. Nếu hai phương pháp thật ra tốt ngang nhau, khoảng cách lớn như vậy chỉ xuất hiện trong khoảng 0.6% số thí nghiệm. Đó là giá trị p, $$p \approx 0.006$$, thấp hơn nhiều so với ngưỡng thường dùng là 0.05.

Kết quả này đúng với mọi sai số chuẩn, miễn là hai trung bình có cùng sai số chuẩn. Vậy hai khoảng có thể chồng lên nhau một chút mà khác biệt vẫn rõ ràng.

Vẽ thẳng hiệu số thì rõ hơn. Trong Hình 2, khoảng của A và của "ours" chồng lên nhau. Nhưng hai phương pháp dùng chung năm seed, nên bạn có thể trừ chúng theo từng seed. Các hiệu là 0.9, 1.3, 0.4, 0.5 và 0.9, với trung bình 0.8 và độ lệch chuẩn 0.36. Khoảng tin cậy 95% tính như trên: $$0.8 \pm 2.78 \times 0.36/\sqrt 5 = 0.8 \pm 0.45$$, tức từ 0.35 đến 1.25. Số 0, nghĩa là "không khác gì", không nằm trong đó. Phép trừ có ích vì một seed gặp may với phương pháp này thường cũng gặp may với phương pháp kia, và phần may mắn chung đó triệt tiêu. [[Experiments and Statistics]] giải thích điều này, và nên làm gì khi có nhiều tác vụ hoặc ít lần chạy.

## Làm mượt đường cong huấn luyện {#smoothing-learning-curves}

Loss huấn luyện nhảy lên nhảy xuống từ bước này sang bước khác, vì mỗi bước dùng một batch dữ liệu nhỏ khác nhau. Vì vậy các công cụ vẽ thường vẽ một đường đã làm mượt, hay gặp nhất là **trung bình trượt hàm mũ** (exponential moving average, EMA). Ở mỗi bước, giá trị đã làm mượt $$s_t$$ là hỗn hợp của giá trị đã làm mượt trước đó $$s_{t-1}$$ và giá trị thô mới $$y_t$$. Số $$\beta$$, nằm giữa 0 và 1, cho biết giữ lại bao nhiêu phần của giá trị cũ:

$$
s_t = \beta\, s_{t-1} + (1 - \beta)\, y_t
$$

Ví dụ, cho $$\beta = 0.9$$ và loss đã làm mượt đang là 2.0. Nếu loss thô tiếp theo nhảy lên 3.0, loss đã làm mượt chỉ nhích lên $$0.9 \times 2.0 + 0.1 \times 3.0 = 2.1$$. Trong TensorBoard, một công cụ phổ biến để theo dõi huấn luyện, thanh trượt làm mượt chính là $$\beta$$. Nó bắt đầu từ $$s_0 = 0$$, khiến các giá trị đầu quá nhỏ: với loss đầu tiên là 2.0 và $$\beta = 0.9$$, $$s_1$$ chỉ bằng $$0.1 \times 2.0 = 0.2$$. Để sửa lại, nó chia $$s_t$$ cho $$1 - \beta^t$$, trong đó $$t$$ là số thứ tự của bước. Ở bước 1, kết quả là $$0.2 / (1 - 0.9) = 2.0$$, đúng giá trị cần có. Ở những bước sau, số chia gần bằng 1 nên hầu như không thay đổi gì.

$$\beta$$ càng lớn thì đường cong càng êm, nhưng nó cũng phản ứng chậm hơn. Cả hai tác động đều tính được:

- Nếu những cú nhảy ở các bước không liên quan đến nhau, làm mượt nhân độ lệch chuẩn của chúng với $$\sqrt{(1-\beta)/(1+\beta)}$$. Với $$\beta = 0.9$$, hệ số này là $$\sqrt{0.1/1.9} = 0.23$$, tức còn lại 23% nhiễu.
- Nếu loss giảm một lượng như nhau ở mỗi bước, đường đã làm mượt cho thấy mỗi giá trị muộn $$\beta / (1 - \beta)$$ bước. Với $$\beta = 0.9$$, con số này là $$0.9/0.1 = 9$$ bước.

| $$\beta$$ | nhiễu còn lại | độ trễ |
|---|---|---|
| 0.6 | 50% | 1.5 bước |
| 0.9 | 23% | 9 bước |
| 0.99 | 7% | 99 bước |

Vì vậy làm mượt mạnh còn làm thay đổi những gì đường cong cho thấy. Các sự kiện hiện ra muộn hơn lúc chúng xảy ra, và những sự kiện ngắn gần như biến mất, như Hình 3 cho thấy.

<figure class="nb-fig">
<svg viewBox="0 0 640 262" width="640" role="img" aria-label="Loss huấn luyện qua 1000 bước, vẽ hai lần. Trái: chỉ có đường được làm mượt mạnh, cú vọt của loss ở bước 600 chỉ còn là gợn nhỏ đến muộn. Phải: giá trị thô ở nền cùng một đường mượt nhẹ, cú vọt hiện rõ">
<text class="tb" x="4.0" y="16.0">trước: chỉ có đường đã làm mượt</text>
<line class="grid" x1="44.0" y1="214.0" x2="304.0" y2="214.0"/>
<text class="ts" x="38.0" y="218.0" text-anchor="end">0</text>
<line class="grid" x1="44.0" y1="148.0" x2="304.0" y2="148.0"/>
<text class="ts" x="38.0" y="152.0" text-anchor="end">1</text>
<line class="grid" x1="44.0" y1="82.0" x2="304.0" y2="82.0"/>
<text class="ts" x="38.0" y="86.0" text-anchor="end">2</text>
<text class="ts tc" x="44.0" y="229.0">0</text>
<text class="ts tc" x="96.0" y="229.0">200</text>
<text class="ts tc" x="148.0" y="229.0">400</text>
<text class="ts tc" x="200.0" y="229.0">600</text>
<text class="ts tc" x="252.0" y="229.0">800</text>
<text class="ts tc" x="304.0" y="229.0">1000</text>
<line class="ax" x1="44.0" y1="214.0" x2="304.0" y2="214.0"/>
<text class="ts tc" x="174.0" y="246.0">bước huấn luyện</text>
<text class="ts" x="4.0" y="36.0">loss</text>
<path class="c1 thick" d="M44.3,25.9 L46.3,60.4 L48.4,60.9 L50.5,63.3 L52.6,66.3 L54.7,71.3 L56.7,74.8 L58.8,78.5 L60.9,83.4 L63.0,87.0 L65.1,90.6 L67.1,93.6 L69.2,97.7 L71.3,100.5 L73.4,103.0 L75.5,106.5 L77.5,108.9 L79.6,111.7 L81.7,114.5 L83.8,117.3 L85.9,120.5 L87.9,122.9 L90.0,125.0 L92.1,126.8 L94.2,129.1 L96.3,131.3 L98.3,133.8 L100.4,136.0 L102.5,138.3 L104.6,140.8 L106.7,142.8 L108.7,144.4 L110.8,145.8 L112.9,147.4 L115.0,148.6 L117.1,149.9 L119.1,151.3 L121.2,152.6 L123.3,154.5 L125.4,155.9 L127.5,157.2 L129.5,158.8 L131.6,159.6 L133.7,160.9 L135.8,161.8 L137.9,162.6 L139.9,163.8 L142.0,164.7 L144.1,165.3 L146.2,166.0 L148.3,166.9 L150.3,167.2 L152.4,167.7 L154.5,168.2 L156.6,168.8 L158.7,169.8 L160.7,170.6 L162.8,171.1 L164.9,171.4 L167.0,171.8 L169.1,172.5 L171.1,173.2 L173.2,173.1 L175.3,173.3 L177.4,173.6 L179.5,174.0 L181.5,174.3 L183.6,174.8 L185.7,175.0 L187.8,175.3 L189.9,175.5 L191.9,176.2 L194.0,176.5 L196.1,176.5 L198.2,176.7 L200.3,174.5 L202.3,169.1 L204.4,166.8 L206.5,166.2 L208.6,166.4 L210.7,166.9 L212.7,167.8 L214.8,169.0 L216.9,169.9 L219.0,170.5 L221.1,170.7 L223.1,171.4 L225.2,172.1 L227.3,172.7 L229.4,173.6 L231.5,174.2 L233.5,174.9 L235.6,175.4 L237.7,175.9 L239.8,176.5 L241.9,176.8 L243.9,177.1 L246.0,177.5 L248.1,177.9 L250.2,178.1 L252.3,178.8 L254.3,178.8 L256.4,179.1 L258.5,178.7 L260.6,179.2 L262.7,179.7 L264.7,179.5 L266.8,179.8 L268.9,180.0 L271.0,180.1 L273.1,180.2 L275.1,180.6 L277.2,180.4 L279.3,180.2 L281.4,180.4 L283.5,180.2 L285.5,180.6 L287.6,180.7 L289.7,180.3 L291.8,180.2 L293.9,180.3 L295.9,180.0 L298.0,179.9 L300.1,179.9 L302.2,180.1"/>
<text class="t" x="164.0" y="120.0">EMA, β = 0.99</text>
<text class="tb" x="324.0" y="16.0">sau: giá trị thô và làm mượt nhẹ</text>
<line class="grid" x1="364.0" y1="214.0" x2="624.0" y2="214.0"/>
<text class="ts" x="358.0" y="218.0" text-anchor="end">0</text>
<line class="grid" x1="364.0" y1="148.0" x2="624.0" y2="148.0"/>
<text class="ts" x="358.0" y="152.0" text-anchor="end">1</text>
<line class="grid" x1="364.0" y1="82.0" x2="624.0" y2="82.0"/>
<text class="ts" x="358.0" y="86.0" text-anchor="end">2</text>
<text class="ts tc" x="364.0" y="229.0">0</text>
<text class="ts tc" x="416.0" y="229.0">200</text>
<text class="ts tc" x="468.0" y="229.0">400</text>
<text class="ts tc" x="520.0" y="229.0">600</text>
<text class="ts tc" x="572.0" y="229.0">800</text>
<text class="ts tc" x="624.0" y="229.0">1000</text>
<line class="ax" x1="364.0" y1="214.0" x2="624.0" y2="214.0"/>
<text class="ts tc" x="494.0" y="246.0">bước huấn luyện</text>
<text class="ts" x="324.0" y="36.0">loss</text>
<path class="c1 thin" d="M364.5,81.4 L365.0,60.0 L365.6,58.0 L366.1,60.2 L366.6,20.7 L367.1,65.7 L367.6,71.3 L368.2,70.0 L368.7,70.1 L369.2,71.6 L369.7,53.4 L370.2,78.7 L370.8,68.6 L371.3,79.5 L371.8,66.8 L372.3,83.2 L372.8,75.0 L373.4,75.7 L373.9,73.4 L374.4,105.0 L374.9,80.2 L375.4,101.5 L376.0,91.6 L376.5,84.3 L377.0,81.7 L377.5,105.6 L378.0,90.5 L378.6,106.8 L379.1,126.7 L379.6,95.6 L380.1,101.6 L380.6,95.4 L381.2,114.7 L381.7,93.7 L382.2,112.7 L382.7,115.1 L383.2,122.4 L383.8,122.1 L384.3,112.3 L384.8,131.4 L385.3,106.4 L385.8,103.5 L386.4,123.2 L386.9,126.0 L387.4,133.9 L387.9,123.0 L388.4,114.7 L389.0,139.6 L389.5,110.1 L390.0,121.4 L390.5,121.6 L391.0,117.1 L391.6,125.1 L392.1,121.8 L392.6,102.2 L393.1,113.9 L393.6,133.4 L394.2,125.4 L394.7,119.7 L395.2,145.6 L395.7,141.3 L396.2,127.6 L396.8,136.8 L397.3,134.0 L397.8,128.9 L398.3,147.8 L398.8,145.9 L399.4,132.0 L399.9,143.7 L400.4,146.8 L400.9,135.8 L401.4,143.7 L402.0,153.4 L402.5,137.4 L403.0,143.1 L403.5,142.7 L404.0,159.3 L404.6,143.9 L405.1,150.2 L405.6,149.4 L406.1,150.7 L406.6,139.5 L407.2,131.5 L407.7,140.2 L408.2,147.7 L408.7,139.1 L409.2,148.6 L409.8,153.3 L410.3,143.4 L410.8,131.0 L411.3,131.3 L411.8,156.2 L412.4,146.0 L412.9,149.9 L413.4,138.6 L413.9,144.5 L414.4,163.8 L415.0,166.4 L415.5,146.0 L416.0,150.2 L416.5,154.0 L417.0,159.5 L417.6,150.2 L418.1,151.6 L418.6,147.6 L419.1,166.1 L419.6,164.0 L420.2,158.8 L420.7,161.3 L421.2,161.6 L421.7,161.7 L422.2,150.3 L422.8,178.9 L423.3,162.4 L423.8,156.7 L424.3,178.1 L424.8,163.6 L425.4,173.8 L425.9,156.1 L426.4,169.1 L426.9,168.6 L427.4,161.8 L428.0,171.2 L428.5,143.5 L429.0,163.4 L429.5,165.2 L430.0,169.9 L430.6,163.9 L431.1,176.2 L431.6,167.0 L432.1,174.5 L432.6,161.3 L433.2,159.9 L433.7,160.5 L434.2,159.6 L434.7,168.2 L435.2,156.1 L435.8,170.9 L436.3,151.1 L436.8,169.0 L437.3,157.5 L437.8,165.4 L438.4,176.0 L438.9,164.3 L439.4,167.4 L439.9,174.4 L440.4,177.5 L441.0,170.5 L441.5,169.6 L442.0,175.2 L442.5,180.5 L443.0,167.3 L443.6,185.6 L444.1,163.3 L444.6,162.8 L445.1,170.9 L445.6,182.7 L446.2,163.8 L446.7,166.9 L447.2,169.2 L447.7,174.8 L448.2,185.8 L448.8,181.9 L449.3,166.6 L449.8,147.3 L450.3,178.2 L450.8,169.7 L451.4,163.4 L451.9,199.6 L452.4,178.6 L452.9,179.0 L453.4,160.1 L454.0,171.9 L454.5,172.8 L455.0,173.0 L455.5,180.9 L456.0,169.1 L456.6,177.1 L457.1,168.0 L457.6,171.9 L458.1,164.5 L458.6,175.4 L459.2,182.4 L459.7,180.7 L460.2,185.4 L460.7,173.5 L461.2,169.5 L461.8,168.8 L462.3,160.5 L462.8,176.4 L463.3,177.6 L463.8,177.9 L464.4,170.8 L464.9,168.9 L465.4,192.1 L465.9,169.3 L466.4,171.3 L467.0,179.4 L467.5,164.7 L468.0,180.5 L468.5,177.7 L469.0,172.5 L469.6,164.5 L470.1,168.3 L470.6,166.9 L471.1,170.2 L471.6,164.2 L472.2,159.8 L472.7,171.0 L473.2,179.9 L473.7,170.8 L474.2,181.7 L474.8,168.7 L475.3,176.4 L475.8,175.7 L476.3,186.2 L476.8,176.4 L477.4,182.4 L477.9,173.5 L478.4,170.9 L478.9,173.1 L479.4,188.4 L480.0,181.2 L480.5,181.6 L481.0,178.3 L481.5,169.2 L482.0,181.9 L482.6,168.3 L483.1,167.4 L483.6,179.4 L484.1,181.5 L484.6,172.2 L485.2,179.0 L485.7,163.9 L486.2,179.2 L486.7,197.3 L487.2,178.5 L487.8,172.0 L488.3,180.3 L488.8,188.9 L489.3,169.9 L489.8,190.3 L490.4,179.0 L490.9,181.2 L491.4,180.0 L491.9,175.6 L492.4,167.5 L493.0,170.0 L493.5,173.1 L494.0,171.9 L494.5,165.6 L495.0,174.7 L495.6,165.2 L496.1,181.3 L496.6,182.7 L497.1,179.2 L497.6,163.4 L498.2,178.9 L498.7,173.7 L499.2,185.0 L499.7,174.8 L500.2,183.4 L500.8,175.2 L501.3,176.7 L501.8,175.8 L502.3,182.0 L502.8,177.0 L503.4,189.4 L503.9,165.7 L504.4,176.3 L504.9,173.1 L505.4,166.4 L506.0,169.3 L506.5,182.8 L507.0,172.3 L507.5,182.7 L508.0,193.7 L508.6,175.0 L509.1,170.2 L509.6,180.4 L510.1,171.8 L510.6,207.0 L511.2,171.2 L511.7,181.6 L512.2,187.1 L512.7,173.4 L513.2,176.7 L513.8,175.7 L514.3,169.3 L514.8,186.0 L515.3,183.4 L515.8,171.4 L516.4,186.4 L516.9,169.7 L517.4,171.2 L517.9,173.8 L518.4,173.8 L519.0,188.1 L519.5,180.0 L520.0,51.3 L520.5,85.3 L521.0,97.5 L521.6,114.7 L522.1,116.8 L522.6,139.3 L523.1,130.9 L523.6,133.6 L524.2,146.2 L524.7,134.2 L525.2,165.1 L525.7,162.5 L526.2,183.3 L526.8,171.8 L527.3,169.9 L527.8,172.9 L528.3,167.8 L528.8,175.9 L529.4,172.3 L529.9,163.0 L530.4,167.9 L530.9,173.1 L531.4,184.1 L532.0,176.3 L532.5,181.8 L533.0,189.9 L533.5,180.1 L534.0,184.8 L534.6,180.4 L535.1,166.1 L535.6,169.7 L536.1,183.9 L536.6,182.7 L537.2,184.7 L537.7,167.0 L538.2,187.1 L538.7,186.6 L539.2,181.2 L539.8,159.6 L540.3,161.6 L540.8,183.0 L541.3,166.5 L541.8,179.8 L542.4,182.1 L542.9,181.2 L543.4,191.8 L543.9,174.1 L544.4,178.5 L545.0,166.4 L545.5,181.7 L546.0,198.0 L546.5,181.7 L547.0,169.8 L547.6,195.3 L548.1,179.0 L548.6,190.9 L549.1,176.2 L549.6,180.8 L550.2,166.4 L550.7,183.6 L551.2,181.9 L551.7,190.1 L552.2,191.1 L552.8,179.6 L553.3,173.6 L553.8,186.2 L554.3,184.0 L554.8,173.3 L555.4,185.1 L555.9,183.6 L556.4,182.5 L556.9,181.5 L557.4,173.8 L558.0,180.7 L558.5,189.5 L559.0,193.4 L559.5,192.7 L560.0,185.1 L560.6,168.1 L561.1,175.5 L561.6,182.7 L562.1,195.2 L562.6,167.7 L563.2,185.1 L563.7,184.2 L564.2,190.5 L564.7,182.8 L565.2,182.4 L565.8,185.6 L566.3,194.5 L566.8,175.2 L567.3,176.0 L567.8,194.4 L568.4,172.1 L568.9,179.2 L569.4,176.5 L569.9,184.8 L570.4,179.6 L571.0,195.6 L571.5,187.1 L572.0,178.8 L572.5,178.7 L573.0,180.3 L573.6,186.7 L574.1,175.2 L574.6,169.2 L575.1,173.3 L575.6,187.0 L576.2,177.3 L576.7,180.4 L577.2,172.3 L577.7,179.1 L578.2,176.4 L578.8,180.1 L579.3,169.0 L579.8,189.1 L580.3,193.9 L580.8,189.4 L581.4,175.6 L581.9,192.9 L582.4,196.2 L582.9,181.2 L583.4,185.2 L584.0,169.5 L584.5,180.6 L585.0,186.8 L585.5,188.5 L586.0,190.8 L586.6,181.0 L587.1,192.4 L587.6,179.8 L588.1,187.6 L588.6,183.0 L589.2,176.5 L589.7,198.5 L590.2,171.5 L590.7,173.9 L591.2,191.8 L591.8,180.1 L592.3,191.9 L592.8,185.9 L593.3,185.5 L593.8,185.6 L594.4,180.7 L594.9,189.1 L595.4,169.3 L595.9,187.7 L596.4,171.5 L597.0,174.7 L597.5,173.1 L598.0,167.7 L598.5,168.6 L599.0,173.3 L599.6,192.7 L600.1,187.3 L600.6,189.2 L601.1,180.6 L601.6,179.2 L602.2,186.7 L602.7,164.3 L603.2,180.6 L603.7,175.9 L604.2,204.7 L604.8,189.1 L605.3,179.4 L605.8,189.7 L606.3,187.1 L606.8,181.2 L607.4,179.7 L607.9,170.1 L608.4,193.6 L608.9,179.4 L609.4,186.3 L610.0,178.7 L610.5,173.6 L611.0,188.4 L611.5,174.6 L612.0,183.0 L612.6,181.6 L613.1,190.6 L613.6,183.5 L614.1,186.3 L614.6,166.4 L615.2,176.3 L615.7,166.3 L616.2,187.0 L616.7,177.5 L617.2,177.5 L617.8,184.7 L618.3,180.8 L618.8,164.2 L619.3,184.8 L619.8,174.9 L620.4,178.5 L620.9,192.3 L621.4,184.2 L621.9,176.6 L622.4,155.6 L623.0,177.7 L623.5,173.7 L624.0,203.6" stroke-opacity="0.35"/>
<path class="c1 thick" d="M364.3,25.9 L365.0,54.5 L365.8,60.8 L366.6,55.7 L367.4,58.5 L368.2,63.2 L368.9,63.0 L369.7,63.4 L370.5,66.4 L371.3,66.8 L372.1,70.2 L372.8,71.9 L373.6,77.5 L374.4,81.7 L375.2,82.9 L376.0,86.0 L376.7,85.5 L377.5,88.3 L378.3,89.8 L379.1,95.4 L379.9,97.6 L380.6,99.1 L381.4,102.6 L382.2,105.3 L383.0,104.8 L383.8,108.1 L384.5,108.4 L385.3,109.0 L386.1,108.6 L386.9,113.1 L387.7,115.4 L388.4,116.2 L389.2,120.4 L390.0,119.2 L390.8,120.9 L391.6,122.2 L392.3,123.0 L393.1,119.5 L393.9,125.0 L394.7,127.1 L395.5,129.9 L396.2,130.9 L397.0,129.7 L397.8,128.9 L398.6,131.2 L399.4,131.7 L400.1,133.9 L400.9,136.6 L401.7,136.6 L402.5,139.8 L403.3,139.7 L404.0,142.2 L404.8,144.0 L405.6,145.9 L406.4,146.0 L407.2,143.6 L407.9,146.3 L408.7,145.2 L409.5,144.0 L410.3,145.5 L411.1,144.7 L411.8,145.5 L412.6,147.3 L413.4,147.2 L414.2,149.4 L415.0,153.4 L415.7,152.9 L416.5,151.7 L417.3,154.7 L418.1,155.7 L418.9,155.5 L419.6,157.2 L420.4,158.0 L421.2,159.4 L422.0,162.5 L422.8,161.9 L423.5,162.7 L424.3,164.1 L425.1,163.8 L425.9,163.2 L426.7,164.7 L427.4,163.2 L428.2,164.8 L429.0,163.1 L429.8,161.1 L430.6,161.9 L431.3,161.8 L432.1,163.9 L432.9,163.7 L433.7,162.4 L434.5,162.4 L435.2,162.1 L436.0,163.1 L436.8,163.4 L437.6,165.5 L438.4,165.9 L439.1,165.7 L439.9,168.3 L440.7,166.4 L441.5,166.6 L442.3,169.4 L443.0,171.3 L443.8,173.5 L444.6,171.8 L445.4,171.5 L446.2,171.7 L446.9,171.4 L447.7,172.0 L448.5,174.6 L449.3,174.9 L450.1,171.3 L450.8,171.2 L451.6,172.0 L452.4,174.4 L453.2,174.6 L454.0,173.9 L454.7,172.8 L455.5,173.1 L456.3,170.5 L457.1,171.8 L457.9,172.5 L458.6,172.8 L459.4,174.5 L460.2,176.6 L461.0,176.7 L461.8,175.0 L462.5,173.8 L463.3,175.0 L464.1,173.8 L464.9,172.2 L465.7,174.5 L466.4,173.8 L467.2,175.8 L468.0,175.3 L468.8,175.4 L469.6,174.7 L470.3,172.8 L471.1,172.0 L471.9,172.5 L472.7,173.3 L473.5,173.5 L474.2,174.0 L475.0,173.1 L475.8,174.0 L476.6,176.1 L477.4,177.7 L478.1,178.1 L478.9,178.4 L479.7,179.7 L480.5,180.4 L481.3,179.5 L482.0,179.3 L482.8,177.6 L483.6,177.0 L484.4,176.4 L485.2,177.0 L485.9,174.0 L486.7,177.1 L487.5,178.2 L488.3,179.1 L489.1,179.1 L489.8,180.5 L490.6,180.6 L491.4,180.5 L492.2,177.7 L493.0,175.7 L493.7,176.2 L494.5,175.0 L495.3,175.4 L496.1,175.3 L496.9,176.3 L497.6,175.3 L498.4,176.8 L499.2,178.5 L500.0,178.3 L500.8,179.2 L501.5,177.9 L502.3,178.9 L503.1,179.1 L503.9,177.8 L504.7,177.9 L505.4,177.6 L506.2,177.5 L507.0,177.7 L507.8,179.5 L508.6,179.2 L509.3,179.3 L510.1,177.4 L510.9,182.8 L511.7,181.8 L512.5,181.4 L513.2,179.8 L514.0,180.2 L514.8,178.0 L515.6,180.0 L516.4,179.1 L517.1,179.8 L517.9,178.7 L518.7,177.4 L519.5,178.5 L520.3,156.5 L521.0,139.1 L521.8,130.0 L522.6,129.5 L523.4,132.2 L524.2,133.7 L524.9,136.1 L525.7,143.2 L526.5,150.1 L527.3,155.3 L528.1,159.8 L528.8,162.2 L529.6,164.8 L530.4,166.6 L531.2,170.3 L532.0,171.9 L532.7,173.6 L533.5,176.8 L534.3,178.6 L535.1,177.7 L535.9,176.7 L536.6,179.2 L537.4,180.6 L538.2,179.4 L539.0,179.2 L539.8,176.9 L540.5,175.4 L541.3,174.6 L542.1,177.7 L542.9,178.0 L543.7,179.8 L544.4,178.8 L545.2,178.9 L546.0,180.6 L546.8,180.5 L547.6,180.8 L548.3,180.7 L549.1,182.3 L549.9,183.0 L550.7,183.6 L551.5,181.4 L552.2,182.0 L553.0,182.2 L553.8,182.8 L554.6,182.2 L555.4,181.8 L556.1,181.5 L556.9,181.2 L557.7,181.8 L558.5,181.3 L559.3,182.8 L560.0,183.9 L560.8,181.6 L561.6,181.2 L562.4,182.8 L563.2,181.3 L563.9,180.9 L564.7,182.5 L565.5,181.7 L566.3,183.4 L567.1,181.9 L567.8,183.5 L568.6,182.4 L569.4,181.4 L570.2,181.3 L571.0,182.6 L571.7,185.9 L572.5,183.6 L573.3,182.1 L574.1,181.0 L574.9,180.3 L575.6,181.2 L576.4,182.2 L577.2,181.8 L578.0,178.9 L578.8,177.4 L579.5,178.4 L580.3,181.5 L581.1,181.0 L581.9,182.9 L582.7,184.2 L583.4,184.3 L584.2,180.9 L585.0,180.8 L585.8,180.7 L586.6,182.2 L587.3,183.0 L588.1,182.8 L588.9,181.3 L589.7,183.6 L590.5,181.8 L591.2,182.4 L592.0,180.9 L592.8,182.2 L593.6,182.2 L594.4,181.3 L595.1,183.3 L595.9,183.7 L596.7,181.8 L597.5,179.7 L598.3,178.7 L599.0,178.3 L599.8,180.4 L600.6,181.6 L601.4,181.2 L602.2,180.9 L602.9,178.3 L603.7,178.9 L604.5,183.0 L605.3,181.7 L606.1,182.4 L606.8,182.9 L607.6,182.0 L608.4,180.8 L609.2,178.0 L610.0,178.7 L610.7,178.0 L611.5,178.8 L612.3,179.2 L613.1,181.4 L613.9,180.3 L614.6,178.5 L615.4,179.4 L616.2,178.5 L617.0,177.6 L617.8,179.0 L618.5,179.8 L619.3,179.2 L620.1,178.7 L620.9,179.6 L621.7,180.4 L622.4,179.1 L623.2,179.1 L624.0,181.1"/>
<text class="t" x="430.0" y="120.0">EMA, β = 0.9</text>
<text class="t" x="525.7" y="66.0">vọt lên ở bước 600</text>
</svg>
<figcaption>Hình 3. Một lần huấn luyện có loss vọt lên ở bước 600 (mô phỏng). Trước: loss thô vọt lên 2.5, nhưng với β = 0.99 đường cong chỉ nhích từ khoảng 0.6 lên 0.7 và đạt đỉnh muộn 23 bước. Sau: giá trị thô được vẽ ở nền, và mức làm mượt nhẹ (β = 0.9) vẫn giữ cho cú vọt thấy rõ.</figcaption>
</figure>

Trong thực tế:

- Giữ giá trị thô phía sau đường mượt, dùng cùng một mức làm mượt cho mọi phương pháp, và ghi mức đó trong chú thích.
- Làm mượt khử nhiễu *bên trong* một lần chạy. Nó không nói gì về khác biệt *giữa* các lần chạy. Muốn biết điều đó, hãy huấn luyện nhiều seed rồi vẽ mỗi seed một nét mảnh. Hoặc vẽ đường trung bình kèm một dải bóng mờ, và nói trong chú thích dải đó là gì, chẳng hạn khoảng tin cậy 95%.
- Đừng bao giờ chỉ cho xem các lần chạy tốt nhất. Patterson và cộng sự (2024) chạy một phương pháp đã biết với 30 seed. Trung bình của cả 30 seed nằm xa một đường cong nổi tiếng đã công bố của phương pháp đó hơn so với trung bình của 5 seed tốt nhất. Họ gọi việc chọn seed tốt nhất là cách làm tồi, vì khi đó người đọc thấy những kết quả mà phương pháp thường không đạt được.

**Các ví dụ đầu ra**, chẳng hạn ảnh sinh ra hay bản dịch, cũng có thể gây hiểu lầm như vậy. Giả sử mô hình thất bại với 80% số đầu vào. Nếu bạn thử mười đầu vào, cả mười đều thất bại với xác suất $$0.8^{10} \approx 0.11$$. Vậy với xác suất $$1 - 0.11 = 0.89$$, bạn có ít nhất một ví dụ đẹp để cho xem, dù mô hình thường sai. Hãy nói rõ bạn chọn ví dụ thế nào: "tám mẫu test đầu tiên", hoặc "lấy ngẫu nhiên". Cho baseline cùng đầu vào và cùng số lần thử, và đưa cả những trường hợp thất bại vào.

## Màu sắc, nhãn và chú thích {#colour-labels-and-captions}

### Màu sắc {#colour}

Hãy dùng màu để truyền đạt thông tin. Ba kiểu dữ liệu cần ba kiểu bảng màu:

- **Phân loại** (phương pháp, tập dữ liệu): các màu khác hẳn nhau, như xanh dương, cam và xanh lá, nhiều nhất năm hoặc sáu màu. Trong cả bài báo, mỗi phương pháp giữ một màu.
- **Giá trị có thứ tự** (nhiệt độ, số mẫu trong mỗi ô): bảng màu **tuần tự** (sequential), đi đều từ tối đến sáng, như viridis, chạy từ tím đậm đến vàng.
- **Giá trị quanh một điểm giữa có ý nghĩa** (mức thay đổi so với baseline, trong đó 0 là không đổi): bảng màu **phân kỳ** (diverging), đi từ một màu qua xám hoặc trắng trung tính sang một màu khác. Hãy đặt màu trung tính đúng ở điểm giữa.

Hãy tránh các bảng màu cầu vồng như jet, chạy từ xanh dương qua xanh lá và vàng đến đỏ. Độ sáng của chúng lên xuống dù giá trị chỉ tăng, nên chúng tạo ra những đường ranh không có trong dữ liệu và che mất một số đường ranh có thật (Crameri và cộng sự, 2020).

Có tới 8% nam giới và 0.5% nữ giới bị mù màu: họ không phân biệt được một số màu, hay gặp nhất là vài sắc đỏ và xanh lá. Trong một mẫu gồm 4,964 hình từ các bài báo sinh học, 12.8% sẽ khó đọc với người mắc dạng phổ biến nhất (Stevens và cộng sự, 2024). Tám màu do Okabe và Ito chọn thì phần lớn người mù màu phân biệt được. Nhưng chúng không giúp gì khi trang giấy được in đen trắng, vì khi đó chỉ còn lại độ sáng của màu. Trong bảng màu đó, màu cam và màu xanh da trời có độ sáng gần như bằng nhau (khoảng 70 trên thang 100), nên in đen trắng chúng thành cùng một màu xám, và cả hai đều quá nhạt cho nét mảnh trên nền trắng. Vì vậy đừng bao giờ chỉ dùng màu để phân biệt: hãy thêm tên ngay cạnh đường, hình dạng điểm khác nhau, hoặc nét đứt. Một phép thử nhanh là in trang đó ra màu xám.

### Nhãn {#labels}

Ghi tên mỗi đường ngay cạnh điểm cuối của nó thay vì để trong ô chú giải (ô riêng liệt kê màu và tên), để người đọc không phải nhìn qua nhìn lại. Khi có nhiều đường, hãy tô màu đường của bạn và baseline mạnh nhất, còn lại vẽ màu xám. Bỏ hiệu ứng 3D, lưới đậm và khung viền. Những cuốn sách nổi tiếng về biểu đồ của Edward Tufte khuyên xóa mọi nét mực không thể hiện dữ liệu. Lời khuyên này giúp hình bớt rối, nhưng biểu đồ trơn không phải lúc nào cũng tốt hơn cho người đọc. Trong một thí nghiệm với 20 người, biểu đồ có trang trí được đọc chính xác ngang biểu đồ trơn và được nhớ lâu hơn sau vài tuần (Bateman và cộng sự, 2010).

### Chú thích và sơ đồ {#captions-and-diagrams}

Chú thích phải giúp người đọc hiểu hình mà không cần phần chữ trong bài: hình vẽ cái gì, thanh hay dải có nghĩa gì, bao nhiêu lần chạy, và nên rút ra điều gì. Mẫu bài báo NeurIPS 2026 yêu cầu mỗi chú thích có một thông điệp chính.

**Sơ đồ phương pháp** là hình cho thấy các phần của phương pháp và dữ liệu đi giữa chúng ra sao. Vấn đề thường gặp của nó là thiếu thông tin chứ không phải vẽ xấu. Một bộ hướng dẫn cho sơ đồ mạng nơ-ron, rút ra từ phỏng vấn 12 nhà nghiên cứu (Marshall và cộng sự, 2025), có những điểm sau: vẽ cả đầu vào và đầu ra của toàn hệ thống, chỉ dùng một loại mũi tên cho luồng dữ liệu, theo một ví dụ cụ thể, chẳng hạn một câu, từ đầu vào đến đầu ra, gọi tên cho chính xác (tên mô hình bạn đã dùng, "BERT", thay vì chỉ "embedding"), và không tô màu để trang trí. Nếu sơ đồ do công cụ sinh ảnh vẽ, hãy đối chiếu từng ô và từng mũi tên với phương pháp, vì công cụ như vậy có thể vẽ một sơ đồ trông rất chuyên nghiệp mà vẫn nối sai các phần.

## Bảng {#tables}

Dùng bảng khi người đọc cần con số chính xác, dùng biểu đồ khi họ cần thấy một quy luật (Hình 4). Hãy đặt bảng rất lớn trong phụ lục, dành cho người cần tra từng con số, và vẽ phép so sánh chính của nó thành hình trong bài.

<figure class="nb-fig">
<svg viewBox="0 0 640 190" width="640" role="img" aria-label="Cùng một bảng kết quả, vẽ hai lần. Trái: ô kẻ khung, số căn giữa với bốn chữ số thập phân, không đơn vị. Phải: ba đường kẻ ngang, số thẳng hàng với một chữ số thập phân kèm khoảng tin cậy, đơn vị ở dòng tiêu đề">
<text class="tb" x="4.0" y="16.0">trước</text>
<text class="tb" x="300.0" y="16.0">sau</text>
<line class="ax" x1="4.0" y1="30.0" x2="4.0" y2="142.0"/>
<line class="ax" x1="84.0" y1="30.0" x2="84.0" y2="142.0"/>
<line class="ax" x1="148.0" y1="30.0" x2="148.0" y2="142.0"/>
<line class="ax" x1="204.0" y1="30.0" x2="204.0" y2="142.0"/>
<line class="ax" x1="262.0" y1="30.0" x2="262.0" y2="142.0"/>
<line class="ax" x1="4.0" y1="30.0" x2="262.0" y2="30.0"/>
<line class="ax" x1="4.0" y1="58.0" x2="262.0" y2="58.0"/>
<line class="ax" x1="4.0" y1="86.0" x2="262.0" y2="86.0"/>
<line class="ax" x1="4.0" y1="114.0" x2="262.0" y2="114.0"/>
<line class="ax" x1="4.0" y1="142.0" x2="262.0" y2="142.0"/>
<text class="tb tc" x="44.0" y="48.0" style="font-size:11.5px">Phương pháp</text>
<text class="tb tc" x="116.0" y="48.0" style="font-size:11.5px">Acc.</text>
<text class="tb tc" x="176.0" y="48.0" style="font-size:11.5px">Tham số</text>
<text class="tb tc" x="233.0" y="48.0" style="font-size:11.5px">T.gian</text>
<text class="t tc" x="44.0" y="76.0" style="font-size:11.5px">baseline A</text>
<text class="t tc" x="116.0" y="76.0" style="font-size:11.5px">84.4000</text>
<text class="t tc" x="176.0" y="76.0" style="font-size:11.5px">25557032</text>
<text class="t tc" x="233.0" y="76.0" style="font-size:11.5px">4.1</text>
<text class="t tc" x="44.0" y="104.0" style="font-size:11.5px">baseline B</text>
<text class="t tc" x="116.0" y="104.0" style="font-size:11.5px">84.8</text>
<text class="t tc" x="176.0" y="104.0" style="font-size:11.5px">28.6M</text>
<text class="t tc" x="233.0" y="104.0" style="font-size:11.5px">.0052</text>
<text class="tb tc" x="44.0" y="132.0" style="font-size:11.5px">ours</text>
<text class="tb tc" x="116.0" y="132.0" style="font-size:11.5px">85.2000</text>
<text class="tb tc" x="176.0" y="132.0" style="font-size:11.5px">31.2M</text>
<text class="tb tc" x="233.0" y="132.0" style="font-size:11.5px">9.35</text>
<line class="cm thick" x1="300.0" y1="30.0" x2="636.0" y2="30.0"/>
<line class="cm thin" x1="300.0" y1="74.0" x2="636.0" y2="74.0"/>
<line class="cm thick" x1="300.0" y1="158.0" x2="636.0" y2="158.0"/>
<text class="t" x="306.0" y="50.0">Phương pháp</text>
<text class="t" x="468.0" y="48.0" text-anchor="end">Accuracy ↑</text>
<text class="ts" x="468.0" y="64.0" text-anchor="end">(%)</text>
<text class="t" x="546.0" y="48.0" text-anchor="end">Tham số</text>
<text class="ts" x="546.0" y="64.0" text-anchor="end">(M)</text>
<text class="t" x="630.0" y="48.0" text-anchor="end">Độ trễ ↓</text>
<text class="ts" x="630.0" y="64.0" text-anchor="end">(ms)</text>
<text class="t" x="306.0" y="95.0">baseline A</text>
<text class="t" x="430.0" y="95.0" text-anchor="end">84.4</text>
<text class="ts" x="468.0" y="95.0" text-anchor="end">± 0.5</text>
<text class="tb" x="546.0" y="95.0" text-anchor="end">25.6</text>
<text class="tb" x="630.0" y="95.0" text-anchor="end">4.1</text>
<text class="t" x="306.0" y="120.0">baseline B</text>
<text class="t" x="430.0" y="120.0" text-anchor="end">84.8</text>
<text class="ts" x="468.0" y="120.0" text-anchor="end">± 0.5</text>
<text class="t" x="546.0" y="120.0" text-anchor="end">28.6</text>
<text class="t" x="630.0" y="120.0" text-anchor="end">5.2</text>
<text class="t" x="306.0" y="145.0">ours</text>
<text class="tb" x="430.0" y="145.0" text-anchor="end">85.2</text>
<text class="ts" x="468.0" y="145.0" text-anchor="end">± 0.7</text>
<text class="t" x="546.0" y="145.0" text-anchor="end">31.2</text>
<text class="t" x="630.0" y="145.0" text-anchor="end">9.4</text>
<text class="ts" x="306.0" y="177.0">trung bình ± nửa khoảng 95%, 5 seed; đậm: trung bình tốt nhất</text>
</svg>
<figcaption>Hình 4. Cùng một bộ kết quả giả định, trong một bảng cẩu thả và một bảng cẩn thận. Sau: không có đường kẻ dọc, mỗi cột một đơn vị, các chữ số thẳng hàng với nhau, không nhiều chữ số thập phân hơn mức nhiễu cho phép, và in đậm theo một quy tắc đã nói rõ, kể cả khi nó có lợi cho baseline (sơ đồ minh họa).</figcaption>
</figure>

- **Đường kẻ.** Dùng ba đường ngang: trên cùng, dưới tiêu đề, dưới cùng. Tài liệu của `booktabs`, phần bổ sung để kẻ bảng trong hệ soạn thảo LaTeX mà các mẫu bài hội nghị khuyên dùng, cũng nói như vậy: đừng bao giờ dùng đường kẻ dọc, đừng bao giờ dùng đường kẻ đôi.
- **Chữ số.** Nếu khoảng tin cậy là ± 0.5, trung bình thật của 84.4 rất có thể là 84.1 hay 84.8, nên chữ số thập phân thứ hai như trong 84.43 chẳng cho người đọc biết gì. Hãy để mọi số trong một cột có cùng số chữ số thập phân và thẳng hàng ở dấu thập phân.
- **Đơn vị và chiều.** Đặt đơn vị ở tiêu đề, kèm mũi tên cho biết cao hơn hay thấp hơn là tốt.
- **In đậm.** Nói rõ in đậm nghĩa là gì. In đậm trung bình cao nhất gợi ra một phương pháp thắng cuộc, kể cả khi khoảng cách có thể chỉ do may rủi. Quy tắc trung thực hơn là in đậm phương pháp tốt nhất và mọi phương pháp mà hiệu của nó với phương pháp tốt nhất có khoảng tin cậy chứa số 0.

## Vẽ đúng kích thước, bằng code {#make-it-at-the-right-size-from-code}

Lỗi kỹ thuật phổ biến nhất là chữ quá nhỏ, và nguyên nhân rất đơn giản: hình được vẽ to rồi thu nhỏ. Matplotlib, thư viện vẽ hình phổ biến nhất trong Python, mặc định vẽ hình rộng 6.4 inch với chữ cỡ 10 point. (Point là đơn vị đo cỡ chữ, bằng 1/72 inch.) Đặt hình vào một cột rộng 3.25 inch thì mọi thứ co lại chỉ còn $$3.25 / 6.4 = 0.51$$ kích thước ban đầu. Chữ còn khoảng 5 point, trong khi phần chữ xung quanh là 10. Hướng dẫn về khả năng tiếp cận của ICML yêu cầu chữ trong hình không nhỏ hơn chữ của chú thích.

Cách sửa là **vẽ đúng kích thước cuối cùng** rồi chèn file mà không co giãn. Hãy đặt các thiết lập vào một file style và dùng nó cho mọi hình trong bài. Dòng đầu tiên đặt chiều rộng và chiều cao tính bằng inch. Các thiết lập font làm chữ trong hình giống chữ trong bài, còn hai dòng `fonttype` giữ cho chữ trong file đã lưu vẫn tìm kiếm được:

```ini
# paper.mplstyle: figures drawn at their printed size
figure.figsize: 3.25, 2.1          # one column of a two-column ICML page
figure.constrained_layout.use: True
savefig.bbox: standard             # not "tight": tight changes the width
savefig.dpi: 300                   # only for PNG and rasterised parts

font.family: serif
font.serif: Times New Roman, STIXGeneral
mathtext.fontset: stix
font.size: 9
legend.fontsize: 8
xtick.labelsize: 8
ytick.labelsize: 8

lines.linewidth: 1.2
axes.spines.top: False
axes.spines.right: False
legend.frameon: False
image.cmap: viridis

# blue, vermilion, green, purple, black: Okabe-Ito without the pale colours
axes.prop_cycle: cycler(color=["0072B2", "D55E00", "009E73", "CC79A7", "000000"])

pdf.fonttype: 42                   # embed TrueType fonts, not Type 3
svg.fonttype: none                 # keep text as text
```

Nạp nó bằng `plt.style.use("paper.mplstyle")`. Với trang một cột như NeurIPS, nơi phần chữ rộng 5.5 inch, hãy đặt chiều rộng là 5.5.

Ba thói quen giúp bạn đỡ mất thời gian về sau:

- **Lưu biểu đồ và sơ đồ dạng PDF.** PDF lưu nét và chữ dưới dạng hình vẽ, nên phóng to bao nhiêu cũng nét. PNG và JPEG lưu một lưới pixel cố định. Dùng PNG cho ảnh chụp màn hình và ảnh chụp, hoặc JPEG nếu file quá lớn. Một biểu đồ phân tán có một triệu điểm sẽ tạo ra file PDF khổng lồ, vì mỗi điểm được lưu thành một hình riêng. Hãy truyền `rasterized=True` khi vẽ các điểm: khi đó chúng được lưu thành pixel, còn chữ vẫn nét.
- **Mỗi hình một script**, đọc kết quả đã lưu rồi ghi ra file. Đừng sửa số hay nhãn bằng tay trong phần mềm vẽ. Khi phản biện đòi thêm một baseline, bạn chỉ cần chạy lại một lệnh ([[Experiment Tracking and Reproducibility]]).
- **Vẽ lại cho bài nói**: ít đường hơn, nét dày hơn, chữ to hơn. Khán giả chỉ có vài giây và không phóng to được.

Cuối cùng, viết một đoạn **alt text** ngắn, tức phần mô tả bằng lời được lưu kèm với hình. Người khiếm thị dùng phần mềm đọc to trang giấy, và đến chỗ có hình, phần mềm đọc đoạn này. Trong LaTeX: `\includegraphics[alt={Accuracy against number of labels; our method reaches 85% with a quarter of the labels}]{curve.pdf}`. Hãy nói hình cho thấy điều gì, đừng chỉ nói nó thuộc loại nào.

Rồi thử nghiệm: cho một người chưa đọc bài báo xem hình trong mười giây, và hỏi hình nói gì. Nếu câu trả lời không phải là câu bạn đã viết lúc đầu ("xem xong hình này, người đọc phải tin rằng ..."), hãy sửa hình.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Một biểu đồ cột vẽ ba giá trị accuracy từ 84% đến 86%, với trục bắt đầu từ 84%. Sai ở đâu, và nên vẽ gì thay thế?</summary>

Độ dài cột đại diện cho giá trị, nên trục bị cắt làm chênh lệch trông lớn hơn thực tế. Ở đây cột của 86% cao 2 còn cột của 85% cao 1, nên 86% trông tốt gấp đôi 85%. Hãy vẽ chấm, thứ được đọc theo vị trí, trên một trục gần dữ liệu, và thêm từng seed cùng một khoảng tin cậy để người đọc thấy chênh lệch có lớn hơn nhiễu hay không ([Chọn trục không phóng đại](#choose-an-axis-that-does-not-exaggerate)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Hai khoảng tin cậy 95% chồng lên nhau một chút. Một đồng nghiệp kết luận hai phương pháp không khác nhau. Có đúng không?</summary>

Không. Khi có nhiều lần chạy và sai số chuẩn bằng nhau, hai khoảng vừa chạm nhau đã ứng với $$p \approx 0.006$$: nếu hai phương pháp tốt ngang nhau, khoảng cách lớn như vậy chỉ xuất hiện trong khoảng 0.6% số thí nghiệm. Vậy hai khoảng có thể chồng lên nhau một chút mà khác biệt vẫn rõ ràng. Hãy tính khoảng tin cậy của hiệu, ghép cặp theo seed hoặc tác vụ khi có thể ([Đừng kết luận từ chỗ chồng lấn](#do-not-judge-by-overlap)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn làm mượt một đường loss với $$\beta = 0.99$$. Nó chạy sau một xu hướng đều bao xa, và vì sao đường cong mượt không chứng minh phương pháp ổn định?</summary>

Nó chạy sau $$\beta / (1 - \beta) = 0.99 / 0.01 = 99$$ bước. Làm mượt khử nhiễu bên trong một lần chạy, nên lần chạy nào trông cũng êm. Ổn định nghĩa là các seed khác nhau cho đường cong giống nhau, và chỉ chạy thêm mới cho thấy điều đó ([Đường cong huấn luyện](#smoothing-learning-curves)).

</details>

## Tìm hiểu thêm {#learn-more}

- Wilke, [Fundamentals of Data Visualization](https://clauswilke.com/dataviz/): sách miễn phí, đặt bản tốt và bản xấu của cùng một biểu đồ cạnh nhau. Nơi tốt nhất để bắt đầu.
- Rougier và cộng sự, [Ten Simple Rules for Better Figures](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1003833): một bài đọc ngắn. Cuốn [Scientific Visualization](https://github.com/rougier/scientific-visualization-book) của Rougier đi sâu vào matplotlib.
- Stanford [CS448B](https://magrawala.github.io/cs448b-fa25/) (mùa thu 2025) và UW [CSE512](https://courses.cs.washington.edu/courses/cse512/26sp/) (mùa xuân 2026): slide và bài đọc.
- Người xem đọc biểu đồ ra sao: [Heer và Bostock](https://homes.cs.washington.edu/~jheer/files/2010-MTurk-CHI.pdf), [Davis và cộng sự](https://arxiv.org/abs/2212.10533); về trục bị cắt có [Correll và cộng sự](https://arxiv.org/abs/1907.02035) và [Yang và cộng sự](https://doi.org/10.1016/j.jarmac.2020.10.002). Về biểu đồ có trang trí: [Bateman và cộng sự](https://vis.csail.mit.edu/classes/6.859/readings/pdfs/Bateman-UsefulJunk.pdf)
- Trình bày độ dao động: [Weissgerber và cộng sự](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.1002128) về mẫu nhỏ, [Agarwal và cộng sự](https://arxiv.org/abs/2108.13264) về ít lần chạy trên nhiều tác vụ (kèm thư viện `rliable`), [Patterson và cộng sự](https://arxiv.org/abs/2304.01315) về đường cong huấn luyện.
- Màu sắc: [Crameri và cộng sự](https://www.nature.com/articles/s41467-020-19160-7), [Okabe và Ito](https://jfly.uni-koeln.de/color/), [Stevens và cộng sự](https://elifesciences.org/articles/95524)
- [Marshall và cộng sự](https://pmc.ncbi.nlm.nih.gov/articles/PMC12366753/) về sơ đồ mạng nơ-ron, và [tài liệu của booktabs](https://mirrors.ctan.org/macros/latex/contrib/booktabs/booktabs.pdf) về bảng.
