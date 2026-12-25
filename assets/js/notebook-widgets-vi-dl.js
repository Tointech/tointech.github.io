// Vietnamese strings for assets/js/notebook-widgets-dl.js (looked up by T() in notebook-widgets.js).
Object.assign((window.NB_I18N = window.NB_I18N || {}), {
  // activations
  function: "hàm",
  "show the derivative f′(x)": "hiện đạo hàm f′(x)",
  "activation function and its derivative": "hàm kích hoạt và đạo hàm của nó",
  "ReLU max(0, x): slope exactly 1 for x > 0, so gradients pass through unchanged and nothing saturates on that side; slope 0 for x < 0, so a unit whose input stays negative gets no gradient and never recovers (a dead unit). Not zero-centred: outputs are ≥ 0.":
    "ReLU max(0, x): độ dốc đúng bằng 1 khi x > 0, nên gradient đi qua nguyên vẹn và phía này không bão hòa; độ dốc bằng 0 khi x < 0, nên một unit có đầu vào luôn âm sẽ không nhận gradient và không bao giờ hồi lại (unit chết). Không đối xứng quanh 0: đầu ra luôn ≥ 0.",
  "Leaky ReLU (slope 0.1 for x < 0 here; 0.01 is also common): the gradient is never exactly 0, so a unit cannot die.":
    "Leaky ReLU (ở đây độ dốc 0.1 khi x < 0; 0.01 cũng hay dùng): gradient không bao giờ bằng đúng 0, nên unit không thể chết.",
  "Sigmoid 1/(1 + e⁻ˣ): output in (0, 1), not zero-centred. It saturates: f′ is at most 0.25 (at x = 0) and below 0.02 for |x| > 4, so a stack of sigmoid layers shrinks gradients (vanishing gradients).":
    "Sigmoid 1/(1 + e⁻ˣ): đầu ra trong (0, 1), không đối xứng quanh 0. Hàm bị bão hòa: f′ tối đa 0.25 (tại x = 0) và dưới 0.02 khi |x| > 4, nên xếp chồng nhiều lớp sigmoid sẽ làm gradient co lại (vanishing gradient).",
  "tanh = 2σ(2x) − 1: zero-centred, output in (−1, 1), slope 1 at x = 0, but it saturates like the sigmoid (f′ < 0.03 for |x| > 2.5).":
    "tanh = 2σ(2x) − 1: đối xứng quanh 0, đầu ra trong (−1, 1), độ dốc 1 tại x = 0, nhưng bị bão hòa giống sigmoid (f′ < 0.03 khi |x| > 2.5).",
  "GELU x·Φ(x) (Φ = Gaussian CDF): a smooth ReLU with a small dip (minimum ≈ −0.17 at x ≈ −0.75), so small negative inputs still get some gradient. Used in BERT, GPT-2 and ViT.":
    "GELU x·Φ(x) (Φ = CDF của phân phối Gauss): một ReLU trơn có chỗ lõm nhỏ (cực tiểu ≈ −0.17 tại x ≈ −0.75), nên đầu vào âm nhỏ vẫn nhận được chút gradient. Dùng trong BERT, GPT-2 và ViT.",
  "SiLU / Swish x·σ(x): smooth and non-monotone (minimum ≈ −0.28 at x ≈ −1.28); its gated form SwiGLU is the MLP of Llama-style models.":
    "SiLU / Swish x·σ(x): trơn và không đơn điệu (cực tiểu ≈ −0.28 tại x ≈ −1.28); dạng có cổng SwiGLU của nó là MLP trong các mô hình kiểu Llama.",
  " At x = ": " Tại x = ",
  " the slope is ": " độ dốc là ",
  ": ten layers with this slope would multiply the gradient by f′¹⁰ = ": ": mười lớp có độ dốc này sẽ nhân gradient với f′¹⁰ = ",
  ". Hover the plot to move x.": ". Rê chuột trên hình để di chuyển x.",

  // backprop
  "input x": "đầu vào x",
  "weight w₁": "trọng số w₁",
  "bias b₁": "bias b₁",
  "weight w₂": "trọng số w₂",
  "target y": "đích y",
  "show the backward pass (gradients ∂L/∂·)": "hiện lượt lan truyền ngược (gradient ∂L/∂·)",
  "computation graph with forward values and gradients": "đồ thị tính toán với giá trị xuôi và gradient",
  "forward value": "giá trị xuôi",
  "∂L/∂(that value), right to left; click an edge": "∂L/∂(giá trị đó), từ phải sang trái; bấm vào một cạnh",
  "Forward: z = w₁x + b₁ = ": "Lượt xuôi: z = w₁x + b₁ = ",
  "Backward (": "Lượt ngược (",
  "Gradients: ∂L/∂w₁ = ": "Gradient: ∂L/∂w₁ = ",
  ". Finite-difference check (L(w₁+ε) − L(w₁−ε))/2ε = ": ". Kiểm tra bằng sai phân hữu hạn (L(w₁+ε) − L(w₁−ε))/2ε = ",
  " (differs: z sits on the ReLU kink)": " (lệch: z nằm đúng điểm gãy của ReLU)",
  " The ReLU is off (z ≤ 0), so it blocks the gradient: w₁, b₁ and x get 0, whatever the loss.":
    " ReLU đang tắt (z ≤ 0), nên nó chặn gradient: w₁, b₁ và x nhận 0, dù loss là bao nhiêu.",

  // neural-net
  dataset: "tập dữ liệu",
  circles: "hình tròn",
  moons: "trăng khuyết",
  activation: "hàm kích hoạt",
  "hidden units m": "số unit ẩn m",
  "learning rate η": "learning rate η",
  "Step ×10": "Bước ×10",
  Train: "Huấn luyện",
  Pause: "Tạm dừng",
  Reset: "Đặt lại",
  "decision regions of a small neural network": "các vùng quyết định của một mạng nơ-ron nhỏ",
  "training loss (cross-entropy)": "loss huấn luyện (cross-entropy)",
  epochs: "epoch",
  "epoch ": "epoch ",
  "accuracy ": "accuracy ",
  " parameters (2→": " tham số (2→",
  "XOR needs at least 2 hidden units: each one draws a line, and the output combines them. With exactly 2, gradient descent can get stuck in a poor solution; a few more units make it easy.":
    "XOR cần ít nhất 2 unit ẩn: mỗi unit vẽ một đường thẳng, và đầu ra kết hợp chúng lại. Với đúng 2 unit, gradient descent có thể kẹt ở một nghiệm kém; thêm vài unit nữa thì dễ hơn nhiều.",
  "To enclose the inner class the network needs at least 3 hidden units (3 lines make a triangle); try m = 2, then 3.":
    "Để bao quanh lớp bên trong, mạng cần ít nhất 3 unit ẩn (3 đường thẳng tạo thành một tam giác); thử m = 2, rồi 3.",
  "The moons need a bent boundary; more hidden units give more bends.": "Hai hình trăng khuyết cần một biên cong; càng nhiều unit ẩn thì biên càng uốn được nhiều chỗ.",
  "Blue/orange regions: where the network predicts each class (stronger colour = more confident). Full-batch gradient descent on the cross-entropy loss, ":
    "Vùng xanh/cam: nơi mạng dự đoán từng lớp (màu càng đậm = càng chắc chắn). Gradient descent full-batch trên loss cross-entropy, ",
  "ReLU units make the boundary piecewise linear. ": "unit ReLU cho biên tuyến tính từng khúc. ",
  "tanh units make it smooth. ": "unit tanh cho biên trơn. ",
  "sigmoid units are slower to train (their slope is at most 0.25). ": "unit sigmoid huấn luyện chậm hơn (độ dốc của chúng tối đa 0.25). ",
  " A learning rate this large can make the loss jump around.": " Learning rate lớn thế này có thể làm loss nhảy lung tung.",

  // positional
  "model width d": "độ rộng mô hình d",
  "positions n": "số vị trí n",
  "sinusoidal positional encoding heatmap": "heatmap của positional encoding dạng sin",
  "dimension 0 … ": "chiều 0 … ",
  " (sin, cos pairs; slower to the right) →": " (cặp sin, cos; càng sang phải càng chậm) →",
  "PE(p)·PE(q), q = each row": "PE(p)·PE(q), q = từng hàng",
  "blue = positive, orange = negative": "xanh = dương, cam = âm",
  "Position ": "Vị trí ",
  ", …]. Its dot product with every other position (right) is Σᵢ cos(ωᵢ(p − q)), a function of the distance p − q only: hover another row and the same curve just slides. Peak d/2 = ":
    ", …]. Tích vô hướng của nó với mọi vị trí khác (bên phải) là Σᵢ cos(ωᵢ(p − q)), chỉ phụ thuộc vào khoảng cách p − q: rê chuột sang hàng khác thì cùng đường cong đó chỉ trượt đi. Đỉnh d/2 = ",
  " at q = p, ": " tại q = p, ",
  " for a neighbour (q = ": " với vị trí kề bên (q = ",
  "). Wavelengths run from 2π ≈ 6.3 to ": "). Bước sóng trải từ 2π ≈ 6.3 tới ",
  " positions.": " vị trí.",

  // convolution
  kernel: "kernel",
  identity: "đơn vị",
  "blur (box)": "làm mờ (box)",
  "edge-x (Sobel)": "cạnh-x (Sobel)",
  "edge-y (Sobel)": "cạnh-y (Sobel)",
  sharpen: "làm nét",
  "custom (edited)": "tự chỉnh (đã sửa)",
  "stride s": "stride s",
  "padding p": "padding p",
  Step: "Bước",
  Play: "Chạy",
  "convolution of an image with a 3×3 kernel": "tích chập một ảnh với kernel 3×3",
  "input ": "đầu vào ",
  " + padding ": " + padding ",
  " (click a pixel)": " (bấm vào một pixel)",
  "click: top +1, bottom −1": "bấm: nửa trên +1, nửa dưới −1",
  "out = Σ kernel ⊙ window": "ra = Σ kernel ⊙ cửa sổ",
  "size = ": "cỡ = ",
  "output ": "đầu ra ",
  "blue > 0, orange < 0": "xanh > 0, cam < 0",
  "Output size ⌊(n + 2p − k)/s⌋ + 1 = ⌊(": "Kích thước đầu ra ⌊(n + 2p − k)/s⌋ + 1 = ⌊(",
  ". Window at output (": ". Cửa sổ tại đầu ra (",
  " With this stride the last ": " Với stride này, ",
  " row(s)/column(s) of the padded input are never covered.": " hàng/cột cuối của đầu vào đã pad không bao giờ được quét tới.",
  " An edge filter responds only where brightness changes (blue: dark → bright, orange: bright → dark); flat regions give 0.":
    " Bộ lọc cạnh chỉ phản hồi ở nơi độ sáng thay đổi (xanh: tối → sáng, cam: sáng → tối); vùng phẳng cho 0.",
  " The same 9 weights are used at every position (weight sharing).": " Cùng 9 trọng số được dùng ở mọi vị trí (chia sẻ trọng số).",

  // diffusion
  "noise schedule": "lịch nhiễu (noise schedule)",
  "linear β (DDPM)": "β tuyến tính (DDPM)",
  cosine: "cosine",
  linear: "tuyến tính",
  "time step t": "bước thời gian t",
  "New noise ε": "Nhiễu ε mới",
  "noised two-moons samples and the noise schedule": "các mẫu hai trăng khuyết bị thêm nhiễu và lịch nhiễu",
  "ᾱ_t: how much signal is left": "ᾱ_t: tín hiệu còn lại bao nhiêu",
  "signal √ᾱ_t": "tín hiệu √ᾱ_t",
  "noise √(1−ᾱ_t)": "nhiễu √(1−ᾱ_t)",
  "Each point moves as x_t = √ᾱ_t·x₀ + √(1 − ᾱ_t)·ε with its own fixed noise ε (grey: the data x₀). At t = ":
    "Mỗi điểm di chuyển theo x_t = √ᾱ_t·x₀ + √(1 − ᾱ_t)·ε với nhiễu ε cố định của riêng nó (xám: dữ liệu x₀). Tại t = ",
  ": signal-to-noise ratio ᾱ/(1 − ᾱ) = ": ": tỉ số tín hiệu trên nhiễu ᾱ/(1 − ᾱ) = ",
  ". ᾱ_t falls below 0.1 at t = ": ". ᾱ_t xuống dưới 0.1 tại t = ",
  " with the linear schedule but only at t = ": " với lịch tuyến tính, nhưng mãi tới t = ",
  " with the cosine one, which spends fewer steps on pure noise. At t = ": " với lịch cosine, lịch này tốn ít bước hơn cho nhiễu thuần. Tại t = ",
  " the samples are very close to a standard Gaussian: the reverse (denoising) process starts there.":
    " các mẫu rất gần với phân phối Gauss chuẩn: quá trình ngược (khử nhiễu) bắt đầu từ đó.",

  // rnn-unroll
  "spectral radius ρ of W": "bán kính phổ ρ của W",
  "sequence length T": "độ dài chuỗi T",
  "tanh nonlinearity (off = linear RNN)": "phi tuyến tanh (tắt = RNN tuyến tính)",
  "gradient norm through time in an unrolled RNN": "chuẩn của gradient theo thời gian trong một RNN trải ra",
  "unrolled: h₁ → h₂ → … → h_T → loss; the gradient flows right to left": "trải ra: h₁ → h₂ → … → h_T → loss; gradient chảy từ phải sang trái",
  "orange: gradient > 1 (exploding), blue: < 1 (vanishing)": "cam: gradient > 1 (bùng nổ), xanh: < 1 (biến mất)",
  "dashed: ρ^(T−t)": "nét đứt: ρ^(T−t)",
  "Backpropagation through time multiplies the gradient by Wᵀ·diag(tanh′) once per step. After ":
    "Lan truyền ngược theo thời gian nhân gradient với Wᵀ·diag(tanh′) một lần mỗi bước. Sau ",
  " steps back, ‖∂L/∂h₁‖ = ": " bước lùi, ‖∂L/∂h₁‖ = ",
  "ρ < 1: the gradient vanishes geometrically, so early inputs barely affect learning. ":
    "ρ < 1: gradient biến mất theo cấp số nhân, nên các đầu vào đầu chuỗi hầu như không ảnh hưởng tới việc học. ",
  "ρ > 1: the linear RNN explodes geometrically (gradient clipping is the usual fix). ":
    "ρ > 1: RNN tuyến tính bùng nổ theo cấp số nhân (cách sửa thường dùng là gradient clipping). ",
  "ρ ≈ 1: the norm is preserved, the knife edge that LSTMs and GRUs try to stay on. ":
    "ρ ≈ 1: chuẩn được giữ nguyên, đó là lằn ranh mong manh mà LSTM và GRU cố bám vào. ",
  "tanh′ ≤ 1 can only shrink it further: saturated units vanish even when ρ > 1.":
    "tanh′ ≤ 1 chỉ có thể làm nó nhỏ thêm: các unit bão hòa vẫn biến mất ngay cả khi ρ > 1.",
  "Without tanh the curve is exactly ρ^(T−t), because W = ρQ with Q orthogonal.":
    "Không có tanh, đường cong đúng bằng ρ^(T−t), vì W = ρQ với Q trực giao.",
});
