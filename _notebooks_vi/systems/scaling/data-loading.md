---
title: Data Loading and Storage
subtitle: "Nạp và lưu trữ dữ liệu huấn luyện"
updated: 2027-01-01
order: 2
tags: [scaling, data, pytorch]
aliases: [Input Pipeline, Data Stall, WebDataset, Shuffle Buffer]
---
> **Vì sao quan trọng?** GPU chỉ huấn luyện được trên dữ liệu đã đến nơi. Nếu đọc, giải mã và tăng cường một batch lâu hơn huấn luyện trên batch đó, thì phần đắt tiền của máy phải ngồi chờ phần rẻ tiền, và đổi sang GPU nhanh hơn cũng chẳng ích gì. Với ảnh, video và ảnh chụp 3D, chuyện này rất hay gặp; với văn bản thì hiếm. Bài này chỉ cách biết bạn đang ở trường hợp nào, vì sao hàng triệu file nhỏ lại chậm, nên lưu và xáo trộn một tập dữ liệu lớn ra sao, và nên thử cách sửa nào trước.

**Cần biết trước:** [[PyTorch Essentials]] · [[Monitoring GPUs]] · [[Memory Hierarchy and Bandwidth]] · [[Stochastic Gradient Descent]]<br>**Đọc tiếp:** [[Profiling and Speeding Up Training]] · [[Data Parallelism]] · [[Experiment Tracking and Reproducibility]]
{: .nb-path}

## Khâu chậm nhất quyết định tốc độ {#the-slowest-stage-sets-the-speed}

Trước khi GPU nhìn thấy một mẫu huấn luyện, có bốn việc xảy ra. Các byte được **đọc** từ nơi lưu trữ vào bộ nhớ CPU. Chúng được **giải mã** (JPEG thành pixel, file ảnh chụp nén thành một mảng số). Chúng được **tiền xử lý**: cắt, lật, chuẩn hóa, xếp thành batch. Sau đó batch được **chép** sang GPU.

Các khâu này chạy chồng lên nhau: trong lúc GPU huấn luyện trên một batch, CPU chuẩn bị các batch tiếp theo. Vì vậy thời gian của chúng không cộng dồn. Cả pipeline chạy theo tốc độ của khâu chậm nhất:

$$
\text{training rate} = \min(F,\, P,\, G),
$$

trong đó $$F$$ là số mẫu mỗi giây mà nơi lưu trữ cung cấp được, $$P$$ là số mẫu CPU giải mã và tiền xử lý được, còn $$G$$ là số mẫu GPU huấn luyện được. Khi $$F$$ hoặc $$P$$ nhỏ hơn $$G$$, GPU phải ngồi không giữa các batch. Đó là **data stall** (nghẽn dữ liệu; Mohan et al., 2021).

**Tính tay.** Một H100 huấn luyện ResNet-50 ở tốc độ khoảng 2,900 ảnh mỗi giây, và một ảnh JPEG của ImageNet trung bình nặng khoảng 112 KiB (cả hai số đều từ Andersen et al., 2026). Để theo kịp:

- **Nơi lưu trữ** phải cung cấp $$2{,}900 \times 112$$ KiB, tức khoảng 330 MB/s. Một ổ NVMe tốt gắn trong máy đọc được 6.7 GB/s, gấp hai mươi lần.
- **CPU** phải giải mã và tăng cường 2,900 ảnh mỗi giây. Trong cùng nghiên cứu, 8 tiến trình nạp dữ liệu là vừa đủ, tức khoảng 360 ảnh cho mỗi lõi. Một máy chủ có 8 GPU như vậy cần 64 lõi chỉ riêng cho việc này.

Vậy với mô hình này trên ổ đĩa trong máy, khâu đáng lo là CPU. Giờ làm lại phép tính với văn bản. Các tác giả đo lượng dữ liệu mà Llama-3.2-3B tiêu thụ trong lúc giữ cho một H100 bận hoàn toàn: chưa đến 50 KiB mỗi giây. Mô hình ngôn ngữ làm quá nhiều phép tính cho mỗi token, nên gần như ổ đĩa nào cũng đủ nhanh.

<figure class="nb-fig">
<svg viewBox="0 0 640 222" width="640" role="img" aria-label="Tỷ lệ thời gian một batch dành cho đọc đĩa, giải mã, tiền xử lý và GPU tính toán ở bốn mô hình. 3D-UNet: 83% giải mã, 6% GPU. ResNet-50: 34% giải mã, 43% tiền xử lý, 16% GPU. Whisper-small: 63% GPU. Llama-3.2-1B: 96% GPU">
<rect class="f3" fill-opacity="0.75" x="130" y="6" width="12" height="12"/>
<text class="t" x="147" y="16">đọc đĩa</text>
<rect class="f2" fill-opacity="0.75" x="222" y="6" width="12" height="12"/>
<text class="t" x="239" y="16">giải mã</text>
<rect class="f2" fill-opacity="0.3" x="312" y="6" width="12" height="12"/>
<text class="t" x="329" y="16">tiền xử lý, chép sang GPU</text>
<rect class="f1" fill-opacity="0.75" x="506" y="6" width="12" height="12"/>
<text class="t" x="523" y="16">GPU tính toán</text>
<text class="t" x="120" y="48" text-anchor="end">3D-UNet</text>
<text class="ts" x="120" y="62" text-anchor="end">ảnh 3D</text>
<rect class="f2" fill-opacity="0.75" x="130.0" y="36" width="406.7" height="28"/>
<text class="t tc" x="333.4" y="55">83</text>
<rect class="f2" fill-opacity="0.3" x="536.7" y="36" width="53.9" height="28"/>
<text class="t tc" x="563.7" y="55">11</text>
<rect class="f1" fill-opacity="0.75" x="590.6" y="36" width="29.4" height="28"/>
<text class="t tc" x="605.3" y="55">6</text>
<text class="t" x="120" y="90" text-anchor="end">ResNet-50</text>
<text class="ts" x="120" y="104" text-anchor="end">ảnh</text>
<rect class="f3" fill-opacity="0.75" x="130.0" y="78" width="29.7" height="28"/>
<text class="t tc" x="144.8" y="97">6</text>
<rect class="f2" fill-opacity="0.75" x="159.7" y="78" width="168.3" height="28"/>
<text class="t tc" x="243.8" y="97">34</text>
<rect class="f2" fill-opacity="0.3" x="328.0" y="78" width="212.8" height="28"/>
<text class="t tc" x="434.4" y="97">43</text>
<rect class="f1" fill-opacity="0.75" x="540.8" y="78" width="79.2" height="28"/>
<text class="t tc" x="580.4" y="97">16</text>
<text class="t" x="120" y="132" text-anchor="end">Whisper-small</text>
<text class="ts" x="120" y="146" text-anchor="end">tiếng nói</text>
<rect class="f3" fill-opacity="0.75" x="130.0" y="120" width="34.3" height="28"/>
<text class="t tc" x="147.2" y="139">7</text>
<rect class="f2" fill-opacity="0.75" x="164.3" y="120" width="49.0" height="28"/>
<text class="t tc" x="188.8" y="139">10</text>
<rect class="f2" fill-opacity="0.3" x="213.3" y="120" width="98.0" height="28"/>
<text class="t tc" x="262.3" y="139">20</text>
<rect class="f1" fill-opacity="0.75" x="311.3" y="120" width="308.7" height="28"/>
<text class="t tc" x="465.6" y="139">63</text>
<text class="t" x="120" y="174" text-anchor="end">Llama-3.2-1B</text>
<text class="ts" x="120" y="188" text-anchor="end">văn bản</text>
<rect class="f2" fill-opacity="0.3" x="130.0" y="162" width="19.6" height="28"/>
<text class="t tc" x="139.8" y="181">4</text>
<rect class="f1" fill-opacity="0.75" x="149.6" y="162" width="470.4" height="28"/>
<text class="t tc" x="384.8" y="181">96</text>
<text class="ts tc" x="130.0" y="212">0%</text>
<text class="ts tc" x="252.5" y="212">25%</text>
<text class="ts tc" x="375.0" y="212">50%</text>
<text class="ts tc" x="497.5" y="212">75%</text>
<text class="ts tc" x="620.0" y="212">100%</text>
</svg>
<figcaption>Hình 1. Thời gian của một batch dành cho việc gì khi một tiến trình duy nhất làm lần lượt mọi thứ, trên H100 với ổ NVMe gắn trong máy (phần trăm; do làm tròn, tổng có thể không đúng 100). Đọc đĩa luôn chỉ là phần nhỏ. Với ảnh chụp 3D và ảnh thường, giải mã và tiền xử lý chiếm phần lớn; với văn bản thì GPU chiếm phần lớn.
<span class="nb-credit">Dữ liệu: Andersen et al. (2026), <a href="https://arxiv.org/abs/2611.37532">Anatomy of a Data Pipeline in Deep Learning Training</a>, Fig. 7. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

Câu trả lời còn tùy vào máy. Năm năm trước đó, Mohan et al. thấy có những mô hình tốn 10 đến 70% mỗi epoch để chờ ổ đĩa, trên một ổ SSD 530 MB/s và chỉ một phần ba tập dữ liệu nằm sẵn trong bộ nhớ. Cả hai kết quả đều đúng: ổ đĩa có phải nút thắt hay không là tùy dữ liệu, mô hình và ổ đĩa của bạn.

## Tìm xem khâu nào chậm {#finding-out-which-stage-is-slow}

Bấm giờ data loader ngay trong vòng lặp huấn luyện cho biết GPU *có* phải chờ, nhưng không cho biết *vì sao*. [[Monitoring GPUs]] hướng dẫn bước kiểm tra đầu tiên đó. Để tìm nguyên nhân, hãy so sánh ba lần chạy ngắn, mỗi lần vài trăm bước. Đây là ý tưởng đằng sau công cụ của Mohan et al.:

1. **Không nạp dữ liệu.** Tạo sẵn một batch trên GPU rồi huấn luyện lặp đi lặp lại trên nó. Bạn được $$G$$, tốc độ cao nhất có thể đạt.
2. **Nạp dữ liệu nhưng không đụng đến đĩa.** Huấn luyện trên một tập con nhỏ nằm vừa trong bộ nhớ, sau khi đã chạy qua nó một lượt. Nếu chậm hơn lần 1, giới hạn nằm ở phần việc của CPU (giải mã, tăng cường dữ liệu).
3. **Chạy thật.** Huấn luyện trên toàn bộ dữ liệu, bắt đầu khi chưa có gì trong cache. Nếu chậm hơn lần 2, giới hạn nằm ở nơi lưu trữ.

Giả sử ba lần chạy cho 2,900, 1,500 và 1,400 ảnh mỗi giây (số bịa ra). Khi đó mua ổ đĩa nhanh hơn chỉ lợi nhiều nhất 7%, còn sửa phần việc của CPU có thể tăng tốc gần gấp đôi. Nếu lần 3 nhanh bằng lần 1 thì data loader của bạn đã ổn: dừng ở đây.

**Bẫy:** epoch đầu và epoch thứ hai là hai thí nghiệm khác nhau. Linux giữ các file vừa đọc trong phần bộ nhớ còn trống, gọi là **page cache** ([[Processes and Resources]]). Nếu tập dữ liệu nằm vừa trong đó, epoch thứ hai không hề đụng đến đĩa. Đo trên một tập con nằm vừa trong bộ nhớ thì chẳng nói lên điều gì về ổ đĩa.

Tập dữ liệu chỉ lớn hơn bộ nhớ một chút cũng được lợi ít hơn bạn tưởng. Trong nghiên cứu của Mohan et al., bộ nhớ chứa được 35% dữ liệu, vậy mà mỗi epoch vẫn phải đọc 85% từ đĩa, chứ không phải 65%. Cache giữ lại những gì vừa dùng, nhưng trong một epoch đã xáo trộn, thứ vừa dùng lại chính là thứ còn lâu mới cần đến lần nữa.

## Vì sao hàng triệu file nhỏ lại chậm {#why-millions-of-small-files-are-slow}

Mỗi lần đọc tốn hai khoản. Trước hết là một khoảng chờ cố định trước khi byte đầu tiên đến, gọi là **độ trễ** (latency). Sau đó các byte được truyền với tốc độ gọi là **băng thông**. File nhỏ hay file lớn đều phải chờ như nhau, nên với file nhỏ, gần như toàn bộ thời gian là thời gian chờ.

Lấy một hệ thống file phải chờ 11 ms cho mỗi file và có băng thông 1100 MB/s, hai giá trị khớp với Hình 2:

| kích thước file | chờ | truyền | tốc độ thực nhận |
|---|---|---|---|
| 10 KB | 11 ms | 0.01 ms | 0.9 MB/s |
| 1 MB | 11 ms | 0.9 ms | 84 MB/s |
| 12 MB | 11 ms | 10.9 ms | 548 MB/s |
| 1 GB | 11 ms | 909 ms | 1,087 MB/s |

Viết bằng ký hiệu, với độ trễ $$L$$ và băng thông $$B$$, đọc $$s$$ byte mất

$$
t(s) = L + \frac{s}{B}, \qquad \text{speed} = \frac{s}{t(s)} = \frac{s}{L + s/B}.
$$

Với file lớn, số hạng thứ hai chiếm phần chính và bạn đạt được băng thông như quảng cáo. Với file nhỏ, số hạng thứ nhất chiếm phần chính, và băng thông gần như không còn quan trọng. Hai số hạng bằng nhau tại $$s = L \times B$$, khi đó bạn được một nửa tốc độ tối đa. Ở đây đó là $$0.011 \times 1100 \approx 12$$ MB, hàng thứ ba.

Mở một file trên hệ thống file qua mạng rất tốn kém, vì máy của bạn phải hỏi một **metadata server** (máy chủ quản lý thông tin về file) xem file nằm ở đâu và bạn có quyền đọc không, có khi phải hỏi một lần cho mỗi thư mục trong đường dẫn, rồi mới lấy các byte từ một máy chủ khác. Hình 2 cho thấy hậu quả trên cụm máy của một trường đại học.

<figure class="nb-fig">
<svg viewBox="0 0 640 285" width="640" role="img" aria-label="Tốc độ đọc theo kích thước file, cả hai trục thang log. Số đo tăng từ 0.04 MB/s với file 512 byte lên 1100 MB/s với file 10 GB và bám sát đường mô hình">
<line class="grid" x1="70" y1="240.0" x2="470" y2="240.0"/>
<text class="ts" x="63" y="244.0" text-anchor="end">0.01</text>
<line class="grid" x1="70" y1="201.8" x2="470" y2="201.8"/>
<text class="ts" x="63" y="205.8" text-anchor="end">0.1</text>
<line class="grid" x1="70" y1="163.6" x2="470" y2="163.6"/>
<text class="ts" x="63" y="167.6" text-anchor="end">1</text>
<line class="grid" x1="70" y1="125.5" x2="470" y2="125.5"/>
<text class="ts" x="63" y="129.5" text-anchor="end">10</text>
<line class="grid" x1="70" y1="87.3" x2="470" y2="87.3"/>
<text class="ts" x="63" y="91.3" text-anchor="end">100</text>
<line class="grid" x1="70" y1="49.1" x2="470" y2="49.1"/>
<text class="ts" x="63" y="53.1" text-anchor="end">1000</text>
<text class="ts tc" x="96.0" y="256">1 KB</text>
<text class="ts tc" x="147.9" y="256">10 KB</text>
<text class="ts tc" x="199.9" y="256">100 KB</text>
<text class="ts tc" x="251.8" y="256">1 MB</text>
<text class="ts tc" x="303.8" y="256">10 MB</text>
<text class="ts tc" x="355.7" y="256">100 MB</text>
<text class="ts tc" x="407.7" y="256">1 GB</text>
<text class="ts tc" x="459.6" y="256">10 GB</text>
<line class="ax" x1="70" y1="240" x2="470" y2="240"/>
<line class="ax" x1="70" y1="240" x2="70" y2="28"/>
<text class="t tc" x="270" y="278">kích thước file</text>
<text class="t" x="20" y="16">tốc độ đọc (MB/s)</text>
<path class="c1 thick" d="M75.2,218.7 L80.3,214.9 L85.3,211.2 L90.4,207.5 L95.5,203.8 L100.5,200.1 L105.6,196.3 L110.6,192.6 L115.7,188.9 L120.8,185.2 L125.8,181.4 L130.9,177.7 L136.0,174.0 L141.0,170.3 L146.1,166.6 L151.2,162.8 L156.2,159.1 L161.3,155.4 L166.4,151.7 L171.4,148.0 L176.5,144.3 L181.6,140.6 L186.6,136.8 L191.7,133.1 L196.8,129.4 L201.8,125.8 L206.9,122.1 L211.9,118.4 L217.0,114.7 L222.1,111.1 L227.1,107.4 L232.2,103.8 L237.3,100.2 L242.3,96.7 L247.4,93.2 L252.5,89.7 L257.5,86.3 L262.6,83.0 L267.7,79.8 L272.7,76.6 L277.8,73.6 L282.9,70.7 L287.9,68.0 L293.0,65.5 L298.1,63.1 L303.1,60.9 L308.2,59.0 L313.2,57.2 L318.3,55.7 L323.4,54.3 L328.4,53.2 L333.5,52.2 L338.6,51.3 L343.6,50.6 L348.7,50.0 L353.8,49.6 L358.8,49.2 L363.9,48.9 L369.0,48.6 L374.0,48.4 L379.1,48.2 L384.2,48.1 L389.2,48.0 L394.3,47.9 L399.4,47.8 L404.4,47.7 L409.5,47.7 L414.5,47.7 L419.6,47.6 L424.7,47.6 L429.7,47.6 L434.8,47.6 L439.9,47.6 L444.9,47.5 L450.0,47.5 L455.1,47.5 L460.1,47.5 L465.2,47.5"/>
<line class="cm dash" x1="308.1" y1="240" x2="308.1" y2="59.0"/>
<circle class="f2" cx="80.9" cy="217.0" r="4.5"/>
<circle class="f2" cx="147.9" cy="165.4" r="4.5"/>
<circle class="f2" cx="251.8" cy="89.0" r="4.5"/>
<circle class="f2" cx="355.7" cy="49.3" r="4.5"/>
<circle class="f2" cx="459.6" cy="47.5" r="4.5"/>
<circle class="f2" cx="496" cy="70" r="4.5"/>
<text class="t" x="510" y="74">đo được</text>
<line class="c1 thick" x1="486" y1="96" x2="504" y2="96"/>
<text class="ts" x="510" y="100">mô hình: 11 ms mỗi file</text>
<text class="ts" x="510" y="115">+ byte / (1100 MB/s)</text>
<text class="ts" x="315.1" y="200">12 MB: đạt nửa tốc độ</text>
</svg>
<figcaption>Hình 2. Tốc độ khi đọc nhiều file cùng một kích thước từ hệ thống file Lustre dùng chung của một cụm máy (hệ thống cũ, trước năm 2016; cả hai trục đều là thang log). Mô hình hai con số, khớp bằng tay, đi sát cả năm điểm đo: với file đến khoảng 1 MB, hệ thống chỉ cung cấp 80 đến 90 file mỗi giây, bất kể file to hay nhỏ.
<span class="nb-credit">Dữ liệu: Aalto Scientific Computing, <a href="https://scicomp.aalto.fi/triton/usage/smallfiles/">Small files</a>. Đường cong do tính toán. Hình vẽ riêng cho notebook này.</span></figcaption>
</figure>

**Tính tay.** ImageNet có 1.28 triệu ảnh huấn luyện, tổng cộng khoảng 147 GB. Với 90 file mỗi giây, một epoch mất $$1.28 \times 10^6 / 90 \approx 14{,}000$$ giây, gần bốn tiếng. Cũng chừng ấy byte nhưng nằm trong vài file lớn, đọc ở 1100 MB/s, chỉ mất hơn hai phút. Cùng ổ đĩa, cùng dữ liệu, nhanh hơn một trăm lần.

Có hai lối thoát:

- **Đọc từng khối lớn hơn.** Gói nhiều mẫu vào một file lớn, để hàng nghìn mẫu chia nhau một lần chờ.
- **Đọc nhiều thứ cùng lúc.** Trong khi một yêu cầu đang chờ, các yêu cầu khác cũng có thể chờ song song. Muốn nhận $$r$$ file mỗi giây khi mỗi file mất $$L$$ giây, cần khoảng $$r \times L$$ yêu cầu đang chạy cùng lúc. Với 2,900 ảnh mỗi giây và 50 ms mỗi ảnh, đó là 145 yêu cầu.

Lối thứ hai giải thích vì sao khi đọc từ kho lưu trữ đám mây, có thể cần nhiều tiến trình nạp dữ liệu hơn số lõi CPU: phần lớn chúng chỉ đang chờ. Trong một phép đo của AWS lấy từng ảnh lẻ từ S3, tăng số tiến trình lên 64 trên một máy có 8 CPU ảo cải thiện thông lượng rất nhiều. Khi ảnh được gói trong file tar, 8 tiến trình đã đủ giữ cho GPU bận hoàn toàn.

## Chọn định dạng file {#choosing-a-file-format}

Định dạng phù hợp tùy vào cách bạn đọc: đọc trọn từng mẫu lần lượt, hay đọc những mảnh bất kỳ một cách ngẫu nhiên.

| Dữ liệu của bạn | Định dạng | Vì sao |
|---|---|---|
| Vài chục nghìn file trên ổ đĩa trong máy | file thường | dễ xem; gói lại cũng không lợi bao nhiêu |
| Hàng triệu ảnh, đoạn âm thanh hoặc clip | **tar shard** (WebDataset) | đọc từ đầu đến cuối theo khối lớn; công cụ nào cũng mở được; không lấy nhanh được mẫu thứ *i* |
| Bảng, hoặc văn bản kèm thông tin phụ | **Parquet** | lưu theo cột nên chỉ cần đọc các cột bạn dùng; có nén; không hợp để lấy từng hàng lẻ |
| Văn bản đã chuyển thành token | file nhị phân phẳng, **ánh xạ bộ nhớ** | một mảng số nguyên; đọc đoạn nào cũng rẻ |
| Mảng lớn: ảnh chụp 3D, ảnh vệ tinh, kết quả mô phỏng | **HDF5** hoặc **Zarr**, chia chunk | đọc một vùng nhỏ mà không phải nạp cả mảng |

**Shard** là một trong các file lớn cùng nhau chứa toàn bộ tập dữ liệu. Trong các thử nghiệm của AWS, shard cỡ 100 MB đến 1 GB cho kết quả tốt.

**Ánh xạ bộ nhớ** (memory mapping) làm cho một file trông như một mảng trong bộ nhớ; hệ điều hành chỉ nạp một trang khi bạn chạm đến nó. Khóa CS336 của Stanford khuyên dùng cách này khi huấn luyện mô hình ngôn ngữ: file token có thể lớn hơn RAM rất nhiều. Với 2 byte mỗi token, một tỷ token là một file 2 GB.

**Chunk phải khớp với cách bạn đọc.** Các định dạng chia chunk lưu mảng thành nhiều khối nhỏ, và phải đọc rồi giải nén cả khối dù bạn chỉ cần một pixel trong đó. Lấy một ảnh 40,000 × 40,000 pixel mà bạn muốn cắt ngẫu nhiên các mảnh 256 × 256:

- Lưu theo từng hàng: một mảnh chạm vào 256 hàng đầy đủ, tức đọc 10 triệu pixel để dùng 65,000, thừa 156 lần.
- Lưu theo chunk 256 × 256: một mảnh ngẫu nhiên chạm khoảng 4 chunk, thừa 4 lần.
- Lưu theo chunk 2,048 × 2,048: chỉ chạm khoảng 1.3 chunk, nhưng chunk nào cũng rất lớn, thừa khoảng 80 lần.

Chunk quá nhỏ lại đưa ta về vấn đề file nhỏ nếu mỗi chunk là một file riêng; tùy chọn **sharding** của Zarr gói nhiều chunk vào một file.

**Chỉ trả giá giải mã một lần.** Nếu giới hạn là CPU, hãy đổi thứ bạn lưu. PNG là lựa chọn tốn kém cho ảnh chụp: trong nghiên cứu năm 2026, huấn luyện từ file PNG chỉ chạy bằng khoảng một nửa tốc độ so với JPEG, vì CPU giải mã không kịp. Nếu mô hình chỉ nhìn các mảnh cắt 224 pixel, hãy lưu ảnh cỡ 300 pixel, đừng lưu cỡ 4,000 pixel của máy ảnh.

## Xáo trộn khi không thể truy cập ngẫu nhiên {#shuffling-without-random-access}

[[Stochastic Gradient Descent]] giả định mỗi batch là một mẫu ngẫu nhiên. Với file thường thì dễ: chỉ cần xáo trộn danh sách tên file. Nhưng truy cập ngẫu nhiên lại chính là thứ mà các shard lớn muốn tránh. Cách dung hòa thường dùng có hai phần: đọc các shard theo thứ tự ngẫu nhiên, rồi cho các mẫu đi qua một **shuffle buffer** (bộ đệm xáo trộn). Bộ đệm chứa chẳng hạn 5,000 mẫu; mỗi bước lấy ra một mẫu ngẫu nhiên và đưa mẫu tiếp theo của luồng vào chỗ trống.

Bộ đệm chỉ trộn trong phạm vi gần. Một mẫu không bao giờ có thể ra sớm hơn quá một độ dài bộ đệm. Nếu mỗi shard chứa 1,250 ảnh, bộ đệm 5,000 chỉ trộn khoảng bốn shard. Điều đó ổn nếu bản thân mỗi shard đã là một hỗn hợp ngẫu nhiên, và rất tệ nếu các shard theo đúng thứ tự thư mục ban đầu, hết lớp này đến lớp khác.

<figure class="nb-fig">
<img src="/assets/img/notebook/data-loading-shuffling.png" alt="Bốn khung vẽ accuracy trên tập huấn luyện theo epoch cho VGG19 và ResNet18. Hàng trên, dữ liệu lưu theo từng lớp: xáo trộn mỗi epoch và xáo trộn một lần đều đạt khoảng 100%, bộ đệm cửa sổ trượt chỉ ở gần 12% với VGG19 và 35% với ResNet18, còn không xáo trộn thì nằm ở 10%. Hàng dưới, dữ liệu được xáo trộn một lần trước khi lưu: mọi cách trùng nhau và đạt khoảng 100%." width="680" loading="lazy">
<figcaption>Hình 3. Accuracy trên tập huấn luyện CIFAR-10 với các kiểu xáo trộn khác nhau. Trên: file được sắp theo lớp. "Sliding-window" chính là shuffle buffer thông thường, ở đây lớn bằng 10% tập dữ liệu, và nó thất bại. (MRS là một cách xáo trộn một phần khác.) Dưới: file đã được xáo trộn một lần trước khi huấn luyện, và cách nào cũng tốt, kể cả đọc thẳng từ đầu đến cuối.
<span class="nb-credit">Nguồn: Xu et al. (2022), <a href="https://arxiv.org/abs/2206.05830">Stochastic Gradient Descent without Full Data Shuffle</a>, Fig. 2, cắt lấy các khung c, d, g và h, sắp lại chú giải. CC BY 4.0.</span></figcaption>
</figure>

Hình 3 cho ta quy tắc thực hành: **xáo trộn toàn bộ tập dữ liệu một lần, trước khi ghi ra các shard.** Sau đó chỉ cần thứ tự shard ngẫu nhiên và một bộ đệm vừa phải. Nếu không thể ghi lại dữ liệu, hãy đổ đầy bộ đệm từ nhiều shard cùng lúc: trong cùng bài báo, bộ đệm bằng 2% dữ liệu, lấy từ các khối ngẫu nhiên, cho kết quả ngang với xáo trộn toàn bộ.

Hãy đặt bộ đệm *trước* khâu giải mã. Năm nghìn ảnh JPEG chiếm khoảng 0.6 GB; cũng các ảnh đó giải mã thành mảng số thực 224 × 224 thì chiếm 3 GB, trong mỗi tiến trình nạp dữ liệu.

## Bên trong DataLoader của PyTorch {#inside-the-pytorch-dataloader}

[[PyTorch Essentials]] đã giới thiệu `DataLoader` và các tham số của nó. Với `num_workers=8`, tám tiến trình riêng, mỗi tiến trình tự chuẩn bị trọn từng batch và giữ sẵn `prefetch_factor` batch (mặc định là 2). Có hai hệ quả hay làm người ta bất ngờ.

**Bộ nhớ tăng theo số worker.** Một batch gồm 1,024 ảnh 3 × 224 × 224 kiểu số thực 32 bit nặng 617 MB. Với 8 worker, mỗi worker 2 batch, đã có gần 10 GB batch nằm chờ; với 48 worker là 59 GB. Trong nghiên cứu năm 2026, bộ nhớ CPU tăng khoảng 2.7 GiB cho mỗi worker, đến 137 GiB với 48 worker, trong khi tốc độ ngừng tăng từ 8 worker. Vì vậy hãy dùng số worker nhỏ nhất đủ giữ cho GPU bận. Gửi ảnh dưới dạng số nguyên 8 bit rồi đổi sang số thực trên GPU làm mỗi batch nhỏ đi bốn lần.

Kiểu tăng thứ hai trông giống rò rỉ bộ nhớ. Nếu đối tượng dataset giữ một list Python gồm một triệu tên file, mỗi worker dần dần sẽ có một bản sao riêng, vì Python ghi một bộ đếm tham chiếu ngay cạnh mỗi đối tượng mà nó đọc, và việc ghi đó buộc hệ thống phải sao chép vùng nhớ. Cách sửa là giữ những danh sách như vậy trong một mảng duy nhất. `torch.Tensor` là lựa chọn an toàn nhất: nó được đặt trong bộ nhớ dùng chung và chỉ lưu một lần, dù worker được khởi động theo cách nào (Wu, 2022).

**Số ngẫu nhiên có thể bị lặp.** Tăng cường dữ liệu ngẫu nhiên cần một bộ sinh số ngẫu nhiên, và mỗi worker nên có một bộ khác nhau. PyTorch hiện nay lo việc này cho `torch`, `random` và bộ sinh số toàn cục của NumPy: mỗi worker nhận một seed khác nhau. Nhưng nó không thể đặt lại seed cho bộ sinh số do bạn tự tạo.

Giả sử bạn viết `self.rng = np.random.default_rng(0)` trong `__init__` của dataset. Khi đó worker nào cũng nhận một bản sao y hệt. Chúng tôi đã thử với bốn worker, và cả bốn cho ra cùng những số "ngẫu nhiên" như nhau. Epoch sau lại lặp đúng những số đó, vì mặc định các worker khởi động lại ở mỗi epoch. Khi đó dữ liệu tăng cường kém đa dạng hơn bạn nghĩ, mà không có lỗi nào được báo.

Cách sửa là tạo bộ sinh số bên trong worker, với seed lấy từ `torch.initial_seed()`, hoặc tạo riêng cho từng mẫu, từ một seed và chỉ số của mẫu.

Dataset đọc theo luồng (`IterableDataset`) lại lặp theo một kiểu khác: worker nào cũng chạy qua toàn bộ luồng, nên hai worker sẽ đưa ra mỗi mẫu hai lần, trừ khi mỗi worker chỉ lấy các shard của riêng mình. WebDataset và thư viện `datasets` của Hugging Face tự chia shard giữa các worker cho bạn; lớp bạn tự viết thì phải tự chia bằng `torch.utils.data.get_worker_info()`.

## Nhiều GPU, và chạy tiếp sau khi dừng {#several-gpus-and-resuming}

Với nhiều GPU, mỗi tiến trình phải thấy các mẫu khác nhau. Với dataset thông thường, `DistributedSampler` lo việc này; hãy gọi `sampler.set_epoch(epoch)` ở mỗi epoch, nếu không thứ tự sẽ không bao giờ đổi. Nếu tập dữ liệu không chia đều được, nó lặp lại vài mẫu: 10,001 mẫu trên 8 GPU thành 10,008. Điều đó vô hại khi huấn luyện, nhưng làm điểm test bạn báo cáo hơi sai. Với dữ liệu chia shard, hãy để số shard là bội số của số GPU, để GPU nào cũng nhận phần bằng nhau.

Khi một lần chạy dài bị sập giữa epoch, chỉ khôi phục mô hình là chưa đủ: data loader bắt đầu lại epoch từ đầu, và các mẫu ở phần đầu epoch bị thấy hai lần. `StatefulDataLoader` của `torchdata` thay thế trực tiếp cho `DataLoader`, và có thể lưu rồi khôi phục vị trí của nó bằng `state_dict()`. Mặc định nó quay lại vị trí cũ bằng cách bỏ qua lần lượt các mẫu đã dùng, nên có thể chậm.

## Nên thử gì, theo thứ tự {#what-to-try-in-order}

Bắt đầu bằng ba lần chạy ở trên. Sau đó dừng lại ngay khi GPU đã luôn bận.

**Nếu giới hạn là CPU:**

1. Tăng dần `num_workers`, tối đa bằng số lõi bạn được cấp. Kiểm tra xem job của bạn có thật sự được cấp chừng ấy lõi không ([[Job Schedulers and Slurm]]).
2. Lưu ảnh nhỏ hơn, dùng JPEG thay vì PNG.
3. Dùng `torchvision.transforms.v2` trên tensor 8 bit thay cho ảnh PIL, như tài liệu của nó khuyên, và đổi sang số thực ở bước cuối.
4. Chuyển việc giải mã hoặc tăng cường dữ liệu sang GPU, bằng NVIDIA DALI hoặc TorchCodec. Cách này tốn thêm chút thời gian và bộ nhớ của GPU.

**Nếu giới hạn là nơi lưu trữ:**

1. Chép tập dữ liệu sang ổ đĩa trong máy khi job bắt đầu. Hãy chép một file đã gói (tar), đừng chép một triệu file.
2. Gói các file nhỏ thành shard, sau khi xáo trộn một lần.

**Nếu cả hai đều không phải,** thời gian nằm ở mô hình: xem [[Profiling and Speeding Up Training]].

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">GPU của bạn huấn luyện được 1,200 ảnh mỗi giây. Mỗi ảnh là một file JPEG 500 KB, một lõi CPU giải mã được 80 ảnh mỗi giây, bạn có 12 lõi và một ổ đĩa đọc 2 GB/s. Bạn huấn luyện nhanh đến đâu, và cái gì giới hạn bạn?</summary>

Nơi lưu trữ: $$2 \times 10^9 / (5 \times 10^5) = 4{,}000$$ ảnh mỗi giây. CPU: $$12 \times 80 = 960$$. GPU: 1,200. Giá trị nhỏ nhất là 960, vậy CPU là giới hạn và GPU ngồi không khoảng 20% thời gian. Lưu ảnh nhỏ hơn thì có ích; ổ đĩa nhanh hơn thì không.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một hệ thống file dùng chung cần 5 ms cho mỗi file và có băng thông 1 GB/s. Bạn đọc lần lượt từng file 100 KB với tốc độ bao nhiêu, và file nên lớn cỡ nào để đạt một nửa băng thông?</summary>

Mỗi file mất $$5 + 0.1 = 5.1$$ ms, tức khoảng 196 file hay 20 MB mỗi giây: chỉ 2% băng thông. Một nửa tốc độ đạt được tại $$s = L \times B = 0.005 \times 10^9 = 5$$ MB ([Vì sao hàng triệu file nhỏ lại chậm](#why-millions-of-small-files-are-slow)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Bạn gói một tập dữ liệu thành tar shard bằng cách đi lần lượt qua các thư mục đặt tên theo lớp, và dùng shuffle buffer 2,000 mẫu. Loss huấn luyện nhảy lên nhảy xuống và accuracy kém. Vì sao?</summary>

Mỗi shard chỉ chứa một hoặc vài lớp, và bộ đệm mỗi lúc chỉ trộn vài shard, nên mỗi đoạn huấn luyện chỉ thấy ít lớp (Hình 3, hàng trên). Hãy xáo trộn danh sách file một lần trước khi ghi ra các shard.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Lần chạy thử đầu tiên trên 5% dữ liệu cho thấy GPU bận hoàn toàn. Trên toàn bộ dữ liệu, mức sử dụng tụt xuống 40% sau vài phút đầu. Lý do nhiều khả năng là gì?</summary>

5% dữ liệu nằm vừa trong page cache, nên sau lượt đầu, lần chạy thử không hề đọc đĩa. Toàn bộ dữ liệu thì không vừa, và nơi lưu trữ không theo kịp. Hãy đo với toàn bộ dữ liệu, hoặc khi chưa có gì trong cache.

</details>

## Tìm hiểu thêm {#learn-more}

- Andersen et al. (2026), [Anatomy of a Data Pipeline in Deep Learning Training](https://arxiv.org/abs/2611.37532): các phép đo mới nhất trên văn bản, ảnh, ảnh chụp 3D và tiếng nói, kèm lời khuyên rõ ràng.
- Mohan et al. (2021), [Analyzing and Mitigating Data Stalls in DNN Training](https://arxiv.org/abs/2007.06775): nguồn gốc của thuật ngữ và của phép thử ba lần chạy.
- Yuxin Wu, [Demystify RAM Usage in Multi-Process Data Loaders](https://ppwwyyxx.com/blog/2022/Demystify-RAM-Usage-in-Multiprocess-DataLoader/): vì sao bộ nhớ của worker tăng dần, kèm số đo và cách sửa.
- AWS, [Applying data loading best practices for ML training with Amazon S3 clients](https://aws.amazon.com/blogs/machine-learning/applying-data-loading-best-practices-for-ml-training-with-amazon-s3-clients): so sánh file nhỏ với shard, đo trên lưu trữ đám mây.
- [PyTorch documentation, torch.utils.data](https://docs.pytorch.org/docs/stable/data.html): tài liệu tra cứu về worker, seed và cách khởi động tiến trình.
- [Stanford CS336, Language Modeling from Scratch](https://cs336.stanford.edu/): bài tập đầu tiên xây một data loader ánh xạ bộ nhớ cho token.
- Hugging Face, [Streaming datasets: 100x More Efficient](https://huggingface.co/blog/streaming-datasets): khi nào đọc trực tiếp từ đám mây có thể thay cho việc tải về.
- Zarr, [Performance guide](https://zarr.readthedocs.io/en/stable/user-guide/performance/): chọn kích thước chunk và shard cho mảng lớn.
