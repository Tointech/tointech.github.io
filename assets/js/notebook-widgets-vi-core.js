// Vietnamese strings for assets/js/notebook-widgets.js (looked up by T() in notebook-widgets.js).
Object.assign((window.NB_I18N = window.NB_I18N || {}), {
  // shared
  "interactive figure": "hình tương tác",
  "Widget config is not valid JSON.": "Cấu hình của widget không phải JSON hợp lệ.",
  "This interactive figure could not be drawn.": "Không vẽ được hình tương tác này.",
  "Unknown widget: ": "Không có widget tên: ",
  // class names used in the notes' configs (softmax, knn, contrastive)
  cat: "mèo",
  dog: "chó",
  bird: "chim",
  fox: "cáo",
  rabbit: "thỏ",
  car: "ô tô",
  tiger: "hổ",
  "class 1": "lớp 1",
  "class 2": "lớp 2",
  "class 3": "lớp 3",

  // softmax
  "temperature T": "nhiệt độ T",
  "softmax probabilities": "xác suất softmax",
  "softmax(z / T): probabilities sum to 1 · entropy ": "softmax(z / T): tổng các xác suất bằng 1 · entropy ",
  " bits (max ": " bit (tối đa ",
  ") · T → 0 picks the largest logit, T → ∞ makes it uniform": ") · T → 0 thì chỉ còn logit lớn nhất, T → ∞ thì thành phân phối đều",

  // sampling
  temperature: "nhiệt độ",
  off: "tắt",
  Sample: "Lấy mẫu",
  Clear: "Xóa",
  "next-token probabilities": "xác suất của token tiếp theo",
  "grey = probability after temperature · orange = what is actually sampled from (renormalised over ":
    "xám = xác suất sau khi áp nhiệt độ · cam = phân phối thật sự dùng để lấy mẫu (chuẩn hóa lại trên ",
  " kept token": " token được giữ",
  " kept tokens": " token được giữ",
  " of the mass)": " tổng xác suất)",
  " · samples: ": " · các mẫu: ",

  // gradient descent
  steps: "số bước",
  "gradient descent path on a contour plot": "đường đi của gradient descent trên đồ thị đường mức",
  "click to choose the start point": "nhấp để chọn điểm xuất phát",
  " · after ": " · sau ",
  " steps f = ": " bước, f = ",
  "∞ (diverged)": "∞ (phân kỳ)",
  " · plain gradient descent is stable only for η < 2/": " · gradient descent thuần (không momentum) chỉ ổn định khi η < 2/",
  " → the steep y-direction oscillates and blows up": " → theo hướng y dốc, nó dao động rồi bùng nổ",

  // attention
  "causal mask (a token only sees itself and earlier tokens)": "causal mask (mỗi token chỉ thấy chính nó và các token đứng trước)",
  "attention weights heatmap": "bản đồ nhiệt trọng số attention",
  "keys (attended to)": "key (được chú ý tới)",
  queries: "query",
  "” attends to:": "” chú ý tới:",
  "Each row is a softmax over the scores qᵢ·kⱼ/√dₖ, so it sums to 1. Hover a row to inspect it":
    "Mỗi hàng là softmax của các điểm qᵢ·kⱼ/√dₖ, nên có tổng bằng 1. Rê chuột lên một hàng để xem chi tiết",
  "; masked cells (future tokens) get weight 0.": "; các ô bị che (token tương lai) có trọng số 0.",

  // tokenizer
  "training text": "văn bản huấn luyện",
  merges: "số lần gộp",
  "merge ": "lần gộp ",
  " characters → ": " ký tự → ",
  " tokens after ": " token sau ",
  " merge": " lần gộp",
  " merges": " lần gộp",
  " characters per token) · ▁ marks a space · edit the text to retrain": " ký tự mỗi token) · ▁ đánh dấu dấu cách · sửa văn bản để huấn luyện lại",

  // patches (ViT)
  "patch size": "kích thước patch",
  "image size": "kích thước ảnh",
  "image split into patches": "ảnh được chia thành các patch",
  " × 3 channels": " × 3 kênh",
  " numbers → linear layer → 1 token": " số → lớp tuyến tính → 1 token",
  "tokens: (": "số token: (",
  "this patch is token #": "patch này là token số ",
  " (row ": " (hàng ",
  ", col ": ", cột ",
  "attention matrix: ": "ma trận attention: ",
  " entries": " phần tử",
  "× ViT-B/16 at 224² (196 tokens)": "× ViT-B/16 ở 224² (196 token)",
  "+1 [CLS] token, + a position embedding": "+1 token [CLS], + một position embedding",
  "per token (see Positional Encoding)": "cho mỗi token (xem Positional Encoding)",
  "Smaller patches keep more detail but the number of tokens grows as 1/P², and self-attention cost grows with the square of that. Hover the image to find a patch’s token number.":
    "Patch càng nhỏ thì giữ càng nhiều chi tiết, nhưng số token tăng theo 1/P², và chi phí self-attention tăng theo bình phương của số đó. Rê chuột lên ảnh để xem số thứ tự token của từng patch.",

  // contrastive
  "temperature τ": "nhiệt độ τ",
  "similarity matrix and softmax": "ma trận độ tương đồng và softmax",
  texts: "văn bản",
  images: "ảnh",
  captions: "chú thích",
  "dog photo": "ảnh chó",
  "cat photo": "ảnh mèo",
  "tiger photo": "ảnh hổ",
  "car photo": "ảnh ô tô",
  "tree photo": "ảnh cây",
  "a dog": "một con chó",
  "a cat": "một con mèo",
  "a car": "một chiếc ô tô",
  "a tree": "một cái cây",
  "a dog catching a frisbee": "chó bắt đĩa bay",
  "a cat asleep on a sofa": "mèo ngủ trên sofa",
  "a tiger in tall grass": "hổ trong cỏ cao",
  "a red car on a street": "ô tô đỏ trên phố",
  "softmax of row “": "softmax của hàng “",
  "each cell: cosine similarity, and below it the row-softmax at temperature τ (green = the matching pair) · loss by rows ":
    "mỗi ô: cosine similarity, bên dưới là softmax theo hàng ở nhiệt độ τ (xanh lá = cặp khớp nhau) · loss theo hàng ",
  ", by columns ": ", theo cột ",
  ", symmetric InfoNCE ": ", InfoNCE đối xứng ",
  " · a smaller τ sharpens the softmax and punishes hard negatives more": " · τ càng nhỏ thì softmax càng nhọn và phạt các mẫu âm khó càng nặng",

  // scaling (Chinchilla)
  "compute budget C": "ngân sách tính toán C",
  "loss along an iso-FLOP curve": "loss dọc theo một đường cùng FLOP",
  "parameters N (tokens D = C / 6N)": "số tham số N (số token D = C / 6N)",
  optimum: "tối ưu",
  " FLOPs → best N ≈ ": " FLOP → N tốt nhất ≈ ",
  " parameters, D ≈ ": " tham số, D ≈ ",
  " tokens (": " token (",
  " tokens per parameter), predicted loss ": " token mỗi tham số), loss dự đoán ",
  ". Left of the optimum the model is too small; right of it, it sees too few tokens. Fit: L = 1.82 + 482/N^0.348 + 2085/D^0.366 (Chinchilla, as refitted by Besiroglu et al. 2024).":
    ". Bên trái điểm tối ưu, mô hình quá nhỏ; bên phải, mô hình được thấy quá ít token. Công thức khớp: L = 1.82 + 482/N^0.348 + 2085/D^0.366 (Chinchilla, theo bản khớp lại của Besiroglu et al. 2024).",

  // LoRA
  "width d": "độ rộng d",
  "rank r": "hạng r",
  "full weight matrix versus low-rank update": "ma trận trọng số đầy đủ so với cập nhật hạng thấp",
  "W (frozen)": "W (đóng băng)",
  "ΔW = B·A has rank ≤ ": "ΔW = B·A có hạng ≤ ",
  "trainable per matrix: full ": "tham số huấn luyện mỗi ma trận: đầy đủ ",
  " vs LoRA ": " so với LoRA ",
  "Fine-tuning learns only B and A (B starts at 0, so training starts exactly at the pretrained model). After training, B·A can be merged into W, so inference costs nothing extra.":
    "Fine-tuning chỉ học B và A (B khởi tạo bằng 0, nên huấn luyện bắt đầu đúng từ mô hình đã pretrain). Sau khi huấn luyện, có thể gộp B·A vào W, nên suy luận không tốn thêm gì.",

  // KV cache
  layers: "số layer",
  "KV heads": "số KV head",
  "head dim": "kích thước head",
  context: "độ dài context",
  "bytes / value": "byte / giá trị",
  " tokens": " token",
  "KV cache size versus GPU memory": "kích thước KV cache so với bộ nhớ GPU",
  "% of an ": "% của một GPU ",
  " GB GPU)": " GB)",
  "does not fit: shorten the context, use fewer KV heads (GQA), quantise the cache, or shard it":
    "không vừa: rút ngắn context, dùng ít KV head hơn (GQA), lượng tử hóa cache, hoặc chia nhỏ nó ra nhiều GPU",
  "fits, next to the model weights (which need their own memory)": "vừa, bên cạnh trọng số của mô hình (vốn cần bộ nhớ riêng)",
  "size = 2 (K and V) × layers × KV heads × head dim × tokens × batch × bytes = ":
    "kích thước = 2 (K và V) × số layer × số KV head × kích thước head × số token × batch × số byte = ",
  " per token.": " mỗi token.",

  // quantize
  bits: "số bit",
  "add one outlier weight": "thêm một trọng số ngoại lai (outlier)",
  "weights and their quantised values": "các trọng số và giá trị đã lượng tử hóa",
  "● original weight   ▬ quantised value   lines: the ": "● trọng số gốc   ▬ giá trị lượng tử hóa   đường kẻ: ",
  " levels": " mức",
  " of ": " trên ",
  " levels used · mean squared error ": " mức được dùng · sai số bình phương trung bình ",
  " · one outlier stretches the scale, so most small weights collapse onto a few levels":
    " · một outlier kéo giãn scale, nên phần lớn các trọng số nhỏ dồn về vài mức",

  // Gaussian
  "mean μ": "trung bình μ",
  "std σ": "độ lệch chuẩn σ",
  "normal density": "mật độ phân phối chuẩn",
  "dashed: standard normal N(0, 1)": "nét đứt: phân phối chuẩn tắc N(0, 1)",
  " · peak height 1/(σ√2π) = ": " · chiều cao đỉnh 1/(σ√2π) = ",
  " · dark band μ ± σ holds 68.3% of the probability, light band μ ± 2σ holds 95.4% · the area under the curve is always 1":
    " · dải đậm μ ± σ chứa 68.3% xác suất, dải nhạt μ ± 2σ chứa 95.4% · diện tích dưới đường cong luôn bằng 1",
});
