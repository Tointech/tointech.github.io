---
title: Tokenization
author: Claude (AI)
status: seed
updated: 2026-12-26
order: 2
tags: [llms, nlp]
aliases: [BPE, Byte-Pair Encoding, Tokenizer]
---
> **Vì sao quan trọng?** Một [[Language Model|mô hình ngôn ngữ]] không đọc chữ cái hay từ; nó đọc các mã token (token id) là số nguyên lấy từ một bộ từ vựng cố định. Tokenizer quyết định văn bản được biến thành các mã đó như thế nào, và kéo theo đó là kích thước từ vựng $$V$$ (độ rộng của lớp [[Softmax]] cuối cùng và của bảng [[Embeddings|embedding]]), một tài liệu tốn bao nhiêu token, và một loạt hành vi kỳ lạ đáng ngạc nhiên của mô hình, từ làm toán kém đến không đếm nổi số chữ cái trong một từ.

**Cần biết trước:** [[Language Models]] · [[Embeddings]] · [[Softmax]] · [[Attention]]<br>**Đọc tiếp:** [[Pretraining and Scaling Laws]] · [[Decoding and Sampling]] · [[Reasoning and Chain-of-Thought]] · [[Vision Transformer]]
{: .nb-path}

## Ký tự, từ hay từ con? {#characters-words-or-subwords}
Có hai thái cực, và cả hai đều tệ. **Ký tự** cho bộ từ vựng rất nhỏ và không bao giờ gặp ký hiệu lạ, nhưng chuỗi trở nên rất dài, mà chi phí của [[Attention]] tăng theo bình phương độ dài. **Cả từ** (mỗi từ một token) cho chuỗi ngắn, nhưng bộ từ vựng phình to (mọi tên riêng, lỗi chính tả, con số và biến thể của từ), và mọi từ không có trong đó đều trở thành một token "không biết" (unknown) vô dụng.

Tokenization theo **từ con** (subword) nằm ở giữa: từ thông dụng được một token riêng ("the", " language"), còn từ hiếm được ghép lại từ các mảnh thông dụng ("token" + "ization"). Byte-pair encoding (BPE) tìm ra các mảnh đó bằng một quy tắc greedy (tham lam): bắt đầu từ các ký hiệu đơn lẻ và cứ thế gộp cặp nào xuất hiện nhiều nhất.

Hình 1 cho thấy sự khác biệt này trong dịch máy. Mọi hệ thống đều xử lý từ thông dụng tốt như nhau; chúng chỉ khác nhau ở các từ hiếm, nơi mô hình theo từ gặp phải những từ nằm ngoài bộ từ vựng, còn mô hình theo từ con thì không.

<figure class="nb-fig">
<img src="/assets/img/notebook/tokenization-rare-word-f1.png" alt="Biểu đồ đường của unigram F1, từ 0 đến 1, theo thứ hạng tần suất của từ trong tập huấn luyện trên trục log từ 1 đến khoảng 2 triệu, cho năm hệ thống dịch từ tiếng Anh sang tiếng Đức. Mọi đường cong trùng nhau, giảm từ 0.83 xuống khoảng 0.45, cho tới hạng 50,000 (đường xám thứ nhất). Sau hạng 500,000 (đường xám thứ hai), hệ thống theo từ dùng token không biết (WUnk, chấm đen) rơi về 0, hệ thống theo từ có từ điển dự phòng (WDict, đen liền) giảm còn khoảng 0.17, còn các hệ thống BPE (cam) và cặp ký tự (đỏ, xanh nét đứt) vẫn ở gần 0.3." width="460" loading="lazy">
<figcaption>Hình 1. Chất lượng dịch theo từng từ (unigram F1, Anh→Đức) theo tần suất của từ trong dữ liệu huấn luyện, từ từ phổ biến nhất (hạng 1) đến những từ chỉ gặp một lần hoặc chưa bao giờ gặp. Đến hạng 50,000, mọi hệ thống như nhau. Vượt qua bộ từ vựng 500,000 từ của các hệ thống theo từ, hệ thống xuất ra token không biết (WUnk) không dịch đúng được từ nào, từ điển dự phòng (WDict) cứu được một số từ, còn các hệ thống theo từ con (BPE màu cam, cặp ký tự màu đỏ và xanh) làm tốt nhất.
<span class="nb-credit">Nguồn: Sennrich, Haddow &amp; Birch (2016), <a href="https://arxiv.org/abs/1508.07909">Neural Machine Translation of Rare Words with Subword Units</a>, Hình 2. CC BY 4.0.</span></figcaption>
</figure>

Cùng ý tưởng đó còn vượt ra ngoài văn bản: một [[Vision Transformer]] tách ảnh thành các mảnh (patch) kích thước cố định, đóng vai trò như các từ con.

## Byte-pair encoding: học các phép gộp {#byte-pair-encoding-learning-the-merges}
**Huấn luyện BPE** (Sennrich và cộng sự, 2016):

1. Tách văn bản huấn luyện thành các từ (pre-tokenization) và mỗi từ thành các ký hiệu gốc. Đếm tần suất của từng từ.
2. Đếm mọi cặp ký hiệu đứng cạnh nhau, có nhân trọng số theo tần suất của từ.
3. Gộp cặp phổ biến nhất thành một ký hiệu mới ở mọi chỗ, và ghi lại quy tắc gộp này.
4. Lặp lại cho đến khi bộ từ vựng đạt kích thước mong muốn: $$V = (\text{number of base symbols}) + (\text{number of merges})$$.

**Mã hóa** văn bản mới là chạy lại các phép gộp đã học *theo đúng thứ tự đã học*. Chuỗi nào cũng mã hóa được, vì trường hợp xấu nhất ta lùi về các ký hiệu gốc.

## Tính tay BPE trên một kho văn bản đồ chơi {#bpe-on-a-toy-corpus-by-hand}
Kho văn bản (corpus) đồ chơi kinh điển trong bài báo BPE: "low" ×5, "lower" ×2, "newest" ×6, "widest" ×3. Các ký hiệu gốc là 10 chữ cái l, o, w, e, r, n, s, t, i, d, và corpus dài 79 ký hiệu.

| lần gộp | cặp phổ biến nhất | số lần | corpus sau khi gộp | số token |
|---|---|---|---|---|
| 0 | — | — | l o w · l o w e r · n e w e s t · w i d e s t | 79 |
| 1 | e + s | 9 | n e w **es** t · w i d **es** t | 70 |
| 2 | es + t | 9 | n e w **est** · w i d **est** | 61 |
| 3 | l + o | 7 | **lo** w · **lo** w e r | 54 |
| 4 | lo + w | 7 | **low** · **low** e r | 47 |
| 5 | n + e | 6 | **ne** w est | 41 |
| 6 | ne + w | 6 | **new** est | 35 |

Con số 9 từ đâu ra? Cặp (e, s) xuất hiện một lần trong "newest" (×6) và một lần trong "widest" (×3): $$6 + 3 = 9$$. Ở lần gộp 1, cặp (s, t) cũng có 9; khi bằng nhau, ta phân xử theo một quy tắc cố định (ở đây: cặp nào gặp trước thì chọn). Sau 6 lần gộp, bộ từ vựng có 16 ký hiệu và corpus co lại từ 79 còn 35 token.

Giờ hãy mã hóa những từ **không có trong dữ liệu huấn luyện** bằng cách chạy lại các phép gộp theo thứ tự:

- "lowest": l o w e s t → (gộp 1) l o w es t → (2) l o w est → (3) lo w est → (4) **low est**: 2 token (Hình 2).
- "newer": n e w e r → (5) ne w e r → (6) **new e r**: 3 token.

Trên corpus này, các phép gộp tình cờ tìm ra một gốc từ, "low", và một hậu tố, "est". Nhưng BPE không biết gì về cấu tạo (hình thái) của từ; nó chỉ chạy theo tần suất. Một tokenizer BPE huấn luyện trên văn bản tiếng Anh thật đã cắt "tricycles" thành "t", "ric", "y", "cles" (Bostrom và Durrett, 2020). Từ con hấp dẫn vì một lý do đơn giản hơn: những mảnh thông dụng được dùng chung giữa các từ, nên ngay cả một từ chưa gặp bao giờ cũng được mã hóa ngắn gọn.

<figure class="nb-fig">
<svg viewBox="0 0 480 220" width="480" role="img" aria-label="Cây gộp cho từ chưa gặp lowest: e+s, rồi es+t, rồi l+o, rồi lo+w, cho ra hai token low và est">
<line class="ax" x1="280" y1="174" x2="310.0" y2="158"/>
<line class="ax" x1="340" y1="174" x2="310.0" y2="158"/>
<line class="ax" x1="310.0" y1="134" x2="355.0" y2="118"/>
<line class="ax" x1="400" y1="174" x2="355.0" y2="118"/>
<line class="ax" x1="60" y1="174" x2="90.0" y2="158"/>
<line class="ax" x1="120" y1="174" x2="90.0" y2="158"/>
<line class="ax" x1="90.0" y1="134" x2="135.0" y2="118"/>
<line class="ax" x1="180" y1="174" x2="135.0" y2="118"/>
<rect class="fb" x="38.0" y="174" width="44" height="24" rx="4"/><rect class="cm" x="38.0" y="174" width="44" height="24" rx="4"/><text class="t tc" x="60" y="190">l</text>
<rect class="fb" x="98.0" y="174" width="44" height="24" rx="4"/><rect class="cm" x="98.0" y="174" width="44" height="24" rx="4"/><text class="t tc" x="120" y="190">o</text>
<rect class="fb" x="158.0" y="174" width="44" height="24" rx="4"/><rect class="cm" x="158.0" y="174" width="44" height="24" rx="4"/><text class="t tc" x="180" y="190">w</text>
<rect class="fb" x="258.0" y="174" width="44" height="24" rx="4"/><rect class="cm" x="258.0" y="174" width="44" height="24" rx="4"/><text class="t tc" x="280" y="190">e</text>
<rect class="fb" x="318.0" y="174" width="44" height="24" rx="4"/><rect class="cm" x="318.0" y="174" width="44" height="24" rx="4"/><text class="t tc" x="340" y="190">s</text>
<rect class="fb" x="378.0" y="174" width="44" height="24" rx="4"/><rect class="cm" x="378.0" y="174" width="44" height="24" rx="4"/><text class="t tc" x="400" y="190">t</text>
<rect class="fb" x="286.0" y="134" width="48" height="24" rx="4"/><rect class="c1" x="286.0" y="134" width="48" height="24" rx="4"/><text class="t tc" x="310.0" y="150">es</text>
<text class="ts" x="280.0" y="148" text-anchor="end">gộp 1</text>
<rect class="fb" x="331.0" y="94" width="48" height="24" rx="4"/><rect class="c3" x="331.0" y="94" width="48" height="24" rx="4"/><text class="t tc" x="355.0" y="110">est</text>
<text class="ts" x="325.0" y="108" text-anchor="end">gộp 2</text>
<rect class="fb" x="66.0" y="134" width="48" height="24" rx="4"/><rect class="c1" x="66.0" y="134" width="48" height="24" rx="4"/><text class="t tc" x="90.0" y="150">lo</text>
<text class="ts" x="60.0" y="148" text-anchor="end">gộp 3</text>
<rect class="fb" x="111.0" y="94" width="48" height="24" rx="4"/><rect class="c3" x="111.0" y="94" width="48" height="24" rx="4"/><text class="t tc" x="135.0" y="110">low</text>
<text class="ts" x="105.0" y="108" text-anchor="end">gộp 4</text>
<text class="ts" x="20" y="214">ký tự (bộ từ vựng gốc)</text>
<text class="tb" x="20" y="30">"lowest" → [low] [est]</text>
<text class="ts" x="20" y="48">chưa gặp khi huấn luyện mà vẫn chỉ cần 2 token</text>
</svg><figcaption>Hình 2. Mã hóa từ chưa gặp "lowest" bằng cách chạy lại các phép gộp đã học theo thứ tự. Từ hiếm được tách thành các mảnh thông dụng; không có từ nào bị coi là "không biết".</figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="tokenizer" data-config='{"text":"low lower lowest newer wider low lower lowest newest widest low low newest newest","merges":8}'></div>
<figcaption>Thử xem: BPE được huấn luyện trên đoạn văn bản trong ô. Kéo thanh trượt để tăng số lần gộp và xem những mảnh thông dụng như "low" và "est" trở thành một token duy nhất trong khi tổng số token giảm xuống. Sửa đoạn văn bản để huấn luyện trên văn bản của riêng bạn.</figcaption>
</figure>

### Hai họ hàng: WordPiece và Unigram {#two-relatives-wordpiece-and-unigram}
BPE là phương pháp từ con phổ biến nhất, nhưng không phải duy nhất.

**WordPiece** (BERT) cũng gộp các cặp, nhưng chấm điểm một cặp bằng số lần xuất hiện của nó chia cho số lần xuất hiện của hai thành phần. Trên corpus đồ chơi, (e, s) được $$9 / (17 \cdot 9) \approx 0.06$$ điểm, vì e có mặt khắp nơi, còn (i, d) được $$3 / (3 \cdot 3) \approx 0.33$$: hiếm hơn, nhưng hai thành phần không bao giờ tách rời nhau. WordPiece hỏi "hai mảnh này có thuộc về nhau không?", còn BPE hỏi "cặp này có thường gặp không?". Khi mã hóa một từ, nó lấy mảnh dài nhất có trong từ vựng khớp với phần đầu, rồi tiếp tục từ đó.

**Unigram** (T5, qua thư viện SentencePiece) đi theo hướng ngược lại. Nó bắt đầu với quá nhiều mảnh ứng viên, gán cho mỗi mảnh một xác suất, rồi lặp lại việc xóa những mảnh mà khi mất đi thì likelihood của corpus giảm ít nhất. Khi mã hóa, nó chọn cách tách từ có xác suất cao nhất, tức là cân nhắc cả cách tách thay vì chạy lại các phép gộp tham lam. Trong một so sánh huấn luyện các mô hình giống hệt nhau ở mọi điểm khác, Unigram ngang hoặc hơn BPE, và các mảnh của nó bám sát cấu tạo từ hơn (Bostrom và Durrett, 2020).

## Byte, không phải ký tự {#bytes-not-characters}
Unicode có hơn 170,000 ký tự, quá nhiều để làm bộ từ vựng gốc. BPE mức byte (từ GPT-2 trở đi) chạy BPE trên các byte UTF-8 của văn bản, nên bộ từ vựng gốc có đúng 256 ký hiệu và không bao giờ có gì nằm ngoài từ vựng. Mỗi chữ cái ASCII là một byte; "é" là 2 byte, "ệ" và "猫" là 3, một emoji như 🙂 là 4. Bộ từ vựng của GPT-2 gồm $$256 + 50{,}000 \text{ merges} + 1$$ token đặc biệt đánh dấu hết văn bản $$= 50{,}257$$. Những tokenizer khác (SentencePiece, được Llama 2 dùng) làm việc trên ký tự và chỉ lùi về byte với những ký tự hiếm.

## Quy tắc pre-tokenization {#pre-tokenization-rules}
Tokenizer kiểu GPT trước hết tách văn bản bằng một biểu thức chính quy (chữ cái, chữ số, dấu câu, khoảng trắng) để các phép gộp không bao giờ vượt qua những ranh giới đó, và chúng giữ khoảng trắng đứng trước như một phần của từ: " cat" và "cat" là hai token khác nhau. Một số tokenizer tách số thành từng chữ số (Llama 2) hoặc thành các cụm tối đa ba chữ số (tokenizer của GPT-4).

Pre-tokenization chỉ là một công đoạn trong một pipeline dài hơn (Hình 3): chuẩn hóa (ví dụ chuyển về chữ thường hoặc làm sạch Unicode), pre-tokenization thành các từ, bản thân mô hình từ con, và một bước hậu xử lý thêm vào các token đặc biệt.

<figure class="nb-fig">
<img src="/assets/img/notebook/tokenization-pipeline.svg" alt="Sơ đồ luồng. Cột trái: 'Hello how are U tday?' trở thành 'hello how are u tday?' sau bước chuẩn hóa, rồi thành danh sách [hello, how, are, u, tday, ?] sau pre-tokenization, rồi [hello, how, are, u, td, ##ay, ?] sau mô hình, rồi [CLS, hello, how, are, u, td, ##ay, ?, SEP] sau bước hậu xử lý. Cột phải ghi tên bốn công đoạn: Normalization, Pre-tokenization, Model, Postprocessor." width="440" loading="lazy">
<figcaption>Hình 3. Các công đoạn mà một tokenizer áp dụng lên văn bản thô, minh họa với một tokenizer WordPiece kiểu BERT. Bước chuẩn hóa chuyển văn bản về chữ thường; pre-tokenization tách nó thành các từ và dấu câu, để không phép gộp nào vượt qua được những ranh giới đó; mô hình từ con tách từ lạ "tday" thành "td" và "##ay" (## đánh dấu phần nối tiếp của một từ trong WordPiece; còn BPE mức byte thì đánh dấu đầu từ bằng khoảng trắng đứng trước); bước hậu xử lý thêm các token đặc biệt mà mô hình cần.
<span class="nb-credit">Nguồn: Hugging Face, <a href="https://huggingface.co/learn/llm-course/chapter6/4">LLM Course, chapter 6: Normalization and pre-tokenization</a>. Apache-2.0.</span></figcaption>
</figure>

Vì các mã token được xác định bởi tất cả những lựa chọn trên, tokenizer dùng lúc inference phải khớp chính xác với tokenizer lúc huấn luyện, kể cả các token đặc biệt và bước chuẩn hóa; nếu không, mọi mã đều mang một nghĩa khác.

## Chọn kích thước từ vựng {#choosing-the-vocabulary-size}
Số lần gộp quyết định $$V$$, và $$V$$ là một sự đánh đổi thực sự giữa độ dài chuỗi và kích thước bảng.

**Từ vựng lớn hơn cho chuỗi ngắn hơn.** Mỗi phép gộp biến một cặp thông dụng thành một token, nên càng nhiều phép gộp thì cùng một đoạn văn bản càng tốn ít token (corpus đồ chơi ở trên giảm từ 79 xuống 35 token sau 6 lần gộp). Chuỗi ngắn hơn làm [[Attention]] rẻ hơn (chi phí của nó tăng theo bình phương độ dài), nhét được nhiều văn bản hơn vào context window, cần ít bước sinh hơn cho mỗi câu trả lời, và giúp một lần huấn luyện với $$D$$ token bao phủ được nhiều văn bản hơn. Tuy vậy, lợi ích giảm dần: mỗi phép gộp về sau ghép một cặp hiếm hơn, nên tiết kiệm được ít token hơn phép gộp trước.

**Từ vựng lớn hơn tốn tham số và tính toán.** $$V$$ quyết định độ rộng của bảng [[Embeddings|embedding]] và của lớp đầu ra trước [[Softmax]]: mỗi bảng $$V d$$ tham số, và khoảng $$2 V d$$ FLOPs cho mỗi token để tính các logit đầu ra. Llama 3 8B, với $$V = 128{,}256$$ và $$d = 4096$$, dành $$2 \times 128{,}256 \times 4096 \approx 1.05$$ tỷ trong khoảng 8 tỷ tham số của nó (khoảng 13%) cho hai bảng đầu vào và đầu ra riêng biệt. Các token thêm vào cũng là những chuỗi hiếm hơn, nên hàng tương ứng của chúng nhận được ít lần cập nhật gradient; glitch token (xem bên dưới) là trường hợp cực đoan.

**Từ vựng nhỏ hơn** thì ngược lại: bảng nhỏ, nhưng chuỗi dài và mỗi từ cần nhiều bước hơn.

Trong thực tế, lựa chọn này đã dần tăng lên: GPT-2 dùng 50,257 token, Llama 2 dùng 32,000, tokenizer của GPT-4 khoảng 100,000, Llama 3 là 128,256, và vài mô hình mở về sau có hơn 200,000. Có hai lý do: chi phí bảng $$V d$$ trở nên nhỏ so với phần còn lại của một mô hình lớn (khoảng $$12 L d^2$$ với $$L$$ lớp, xem [[Transformer]]), và từ vựng lớn hơn mã hóa code và văn bản không phải tiếng Anh bằng ít token hơn.

## Một token tốn bao nhiêu {#what-a-token-costs}
Với văn bản tiếng Anh và một bộ từ vựng hiện đại cỡ ~100k token, quy tắc ước lượng phổ biến là khoảng 4 ký tự, hay ¾ từ, cho mỗi token, tức là chừng 1.3 token cho mỗi từ. Code, từ hiếm và nhiều ngôn ngữ khác tiếng Anh cần nhiều token hơn cho mỗi từ, nên cùng một nội dung sẽ tốn hơn và nhét được ít hơn vào context window.

Vì vậy, đừng bao giờ coi một token là một từ khi ước lượng chi phí hay độ dài ngữ cảnh; hãy đo bằng chính tokenizer thật. Mọi thứ phía sau đều được tính bằng token: [[Pretraining and Scaling Laws]] đo dữ liệu bằng token, nên "20 token cho mỗi tham số" phụ thuộc vào tokenizer, còn [[Decoding and Sampling]] chọn từng token một, nên một "từ" được lấy mẫu có thể mất vài bước. Cũng vì lý do đó, loss và perplexity tính trên mỗi token của các mô hình dùng tokenizer khác nhau không thể so sánh trực tiếp; thay vào đó hãy so sánh số bit trên mỗi byte (xem [[Language Models]]).

## Tokenization giải thích những hành vi kỳ lạ của LLM {#why-tokenization-explains-odd-llm-behaviour}
- **Đánh vần và đếm chữ cái.** Mô hình thấy " strawberry" là một hoặc vài mã khó hiểu, chứ không phải mười chữ cái. Muốn đếm số chữ r, nó phải biết cách đánh vần của từng token, điều mà mô hình chỉ học được một cách gián tiếp.
- **Số học.** Nếu "1234" là một token còn "1235" bị tách thành "12" + "35", các chữ số không thẳng hàng theo hàng đơn vị, hàng chục..., và việc nhớ sang hàng bên trái rất khó học. Tách số thành từng chữ số (hoặc các cụm cố định) sẽ giúp ích. Hiệu ứng này rất lớn: GPT-3.5 cắt một số dài thành các cụm ba chữ số từ bên trái, nên 8302080 thành 830|208|0. Viết thành 8,302,080 buộc các vết cắt thẳng hàng từ bên phải, và accuracy khi cộng các số có 7–9 chữ số tăng từ 75.6% lên 97.8% (Singh và Strouse, 2024).
- **Khoảng trắng và chữ hoa.** " Hello", "Hello" và "HELLO" có thể là những mã chẳng liên quan gì đến nhau; một khoảng trắng thừa ở cuối prompt làm thay đổi token nào dễ xuất hiện tiếp theo.
- **Chi phí không đều giữa các ngôn ngữ.** Một ngôn ngữ cần nhiều token hơn cho mỗi từ sẽ phải trả nhiều hơn cho mỗi yêu cầu, nhét được ít văn bản hơn vào ngữ cảnh, và được thấy ít từ hơn trên mỗi token huấn luyện. Với cùng một văn bản, tokenizer của ChatGPT và GPT-4 (2023) cần số token gấp khoảng 1.6 lần tiếng Anh khi viết bằng tiếng Ý, gấp 3 lần với tiếng Ả Rập, và gấp 15 lần với tiếng Shan, một ngôn ngữ ở Myanmar (Petrov và cộng sự, 2023).
- **Glitch token.** Một chuỗi xuất hiện nhiều trong dữ liệu huấn luyện tokenizer nhưng lại hiếm trong dữ liệu huấn luyện mô hình sẽ có mã riêng với embedding gần như chưa được huấn luyện, và mô hình hành xử thất thường khi gặp nó. Ví dụ nổi tiếng là " SolidGoldMagikarp". Một đợt quét nhiều mô hình mở tìm thấy những token huấn luyện chưa đủ như vậy ở mọi mô hình, thường chiếm 0.1–1% bộ từ vựng (Land và Bartolo, 2024).

Có vài mẹo để vượt qua các hiệu ứng này: tách số thành từng chữ số, và viết ra các chữ số trung gian trong suy luận [[Reasoning and Chain-of-Thought|chain-of-thought]], giúp né những token số khó xử.

**Bỏ hẳn tokenizer được không?** Đưa thẳng byte thô vào mô hình sẽ xóa được phần lớn các hiệu ứng này, nhưng khi đó văn bản tiếng Anh dài ra khoảng bốn lần, và [[Attention]] phải trả giá cho độ dài ấy. Vì vậy các mô hình mức byte gom byte lại ngay bên trong mạng. Byte Latent Transformer chạy Transformer lớn của nó trên các mảnh (patch) gồm nhiều byte, và mở một mảnh mới ở chỗ khó đoán được byte kế tiếp; trong các thử nghiệm với tối đa 8 tỷ tham số, nó ngang với các mô hình dùng token (Pagnoni và cộng sự, 2024). H-Net đi thêm một bước: nó học luôn chỗ cắt cùng với phần còn lại của mạng; với cùng lượng tính toán và dữ liệu, nó vượt một Transformer dùng token BPE (Hwang và cộng sự, 2025). Dù vậy, tokenizer theo từ con vẫn là lựa chọn mặc định.

## Tự kiểm tra {#check-yourself}

<details class="nb-check" markdown="1">
<summary markdown="span">Huấn luyện BPE trên kho văn bản "hug" ×5, "pug" ×2, "hugs" ×3. Hai phép gộp đầu tiên là gì, và sau đó kho văn bản còn bao nhiêu token?</summary>

Cặp (u, g) có mặt trong mọi từ, tổng cộng $$5 + 2 + 3 = 10$$ lần, nên phép gộp 1 là u + g. Tiếp theo, (h, ug) xuất hiện $$5 + 3 = 8$$ lần, so với 3 lần của (ug, s) và 2 lần của (p, ug), nên phép gộp 2 là h + ug. Kho văn bản giảm từ $$15 + 6 + 12 = 33$$ token xuống $$33 - 10 - 8 = 15$$: "hug" ×5, "p ug" ×2, "hug s" ×3.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Vì sao một tokenizer BPE mức byte mã hóa được mọi chuỗi, kể cả chuỗi chứa ký tự nó chưa từng gặp khi huấn luyện?</summary>

Từ vựng gốc của nó là 256 giá trị byte có thể có, và chuỗi nào cũng là một dãy byte UTF-8. Các phép gộp chỉ dán các ký hiệu lại với nhau, nên trường hợp xấu nhất thì chuỗi được mã hóa bằng chính các byte thô của nó, và không có gì nằm ngoài từ vựng (xem [Byte, không phải ký tự](#bytes-not-characters)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Để dự trù chi phí API, một đồng nghiệp coi một tài liệu 10,000 từ là 10,000 token. Cách tính này sai ở đâu?</summary>

Token không phải là từ. Với tiếng Anh và một bộ từ vựng hiện đại, quy tắc ước lượng là khoảng 1.3 token mỗi từ, tức chừng 13,000 token, còn code, từ hiếm và nhiều ngôn ngữ khác tiếng Anh cần nhiều hơn nữa. Hãy đo bằng chính tokenizer của mô hình (xem [Một token tốn bao nhiêu](#what-a-token-costs)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một LLM mạnh đếm sai số chữ r trong "strawberry". Vì sao việc này khó với nó, dù nó viết từ đó đúng chính tả?</summary>

Mô hình không hề thấy các chữ cái: " strawberry" đến với nó dưới dạng một hoặc vài mã token. Muốn đếm chữ cái, nó phải biết cách đánh vần của từng token, điều nó chỉ học được một cách gián tiếp. Yêu cầu nó đánh vần từ đó ra trước, mỗi bước một chữ, sẽ đưa các chữ cái vào ngữ cảnh để nó đếm được.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Một mô hình có $$d = 4096$$, với bảng đầu vào và bảng đầu ra riêng, tăng từ vựng từ 50,000 lên 100,000 token. Việc này thêm bao nhiêu tham số, và đổi lại được gì?</summary>

Mỗi bảng lớn thêm $$50{,}000 \times 4096 \approx 205$$ triệu tham số, tổng cộng khoảng 410 triệu. Đổi lại, cùng một văn bản cần ít token hơn: attention rẻ hơn, nhét được nhiều văn bản hơn vào context window và cần ít bước sinh hơn, nhưng lợi ích giảm dần vì các phép gộp thêm vào dán những cặp hiếm hơn (xem [Chọn kích thước từ vựng](#choosing-the-vocabulary-size)).

</details>

## Tìm hiểu thêm {#learn-more}
- [Andrej Karpathy, Let's build the GPT Tokenizer](https://karpathy.ai/zero-to-hero.html) (trong Neural Networks: Zero to Hero): xây BPE mức byte từ đầu, biểu thức chính quy của GPT-2/GPT-4, và một danh sách dài các lỗi do tokenization gây ra.
- [Sennrich, Haddow, Birch, Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909): bài báo về BPE; corpus đồ chơi ở trên lấy từ đây.
- [Hugging Face LLM Course, chapter 6](https://huggingface.co/learn/llm-course/chapter6/1): BPE, WordPiece và Unigram, kèm code.
- [Pagnoni et al., Byte Latent Transformer: Patches Scale Better Than Tokens](https://arxiv.org/abs/2412.09871): một mô hình ngôn ngữ đọc thẳng byte thô, được so với các mô hình dùng token ở cùng lượng tính toán.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): bài tập 1 yêu cầu bạn tự cài đặt và huấn luyện một tokenizer BPE mức byte.
