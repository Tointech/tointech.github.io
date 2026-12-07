// Vietnamese strings for assets/js/notebook-widgets-ml.js (looked up by T() in notebook-widgets.js).
Object.assign((window.NB_I18N = window.NB_I18N || {}), {
  // regression
  "polynomial degree": "bậc đa thức",
  "0 (off)": "0 (tắt)",
  "held-out points (fresh data from the same source) and their MSE": "các điểm held-out (dữ liệu mới từ cùng một nguồn) và MSE của chúng",
  "draw each squared residual as a square": "vẽ mỗi bình phương phần dư thành một hình vuông",
  "polynomial least-squares fit with residuals, and error against degree":
    "khớp đa thức bằng bình phương tối thiểu cùng các phần dư, và sai số theo bậc",
  "MSE against degree": "MSE theo bậc",
  degree: "bậc",
  "degree ": "bậc ",
  " coefficients, ": " hệ số, ",
  " coefficient, ": " hệ số, ",
  " points) · train MSE ": " điểm) · MSE train ",
  " · held-out MSE ": " · MSE held-out ",
  " → overfitting: train error is low but held-out error is ": " → overfitting: sai số train thấp nhưng sai số held-out gấp ",
  "× its minimum (degree ": " lần mức thấp nhất của nó (bậc ",
  " → underfitting: a higher degree lowers both errors": " → underfitting: tăng bậc thì cả hai sai số đều giảm",
  " → with as many coefficients as points the curve can pass through every point": " → khi số hệ số bằng số điểm, đường cong có thể đi qua mọi điểm",
  " → a large λ flattens the curve toward a constant (underfitting)": " → λ lớn ép đường cong phẳng dần về một hằng số (underfitting)",
  " → the penalty keeps the high-degree coefficients small, so the curve stops wiggling":
    " → số hạng phạt giữ các hệ số bậc cao nhỏ lại, nên đường cong hết uốn lượn",
  " · drag points, click empty space to add, double-click or shift-click to remove":
    " · kéo các điểm, nhấp vào chỗ trống để thêm, nhấp đúp hoặc shift-click để xóa",

  // bias-variance
  "points per dataset n": "số điểm mỗi tập dữ liệu n",
  "noise σ": "nhiễu σ",
  "Resample datasets": "Lấy mẫu lại các tập dữ liệu",
  "many polynomial fits to resampled data, their mean, and bias and variance against degree":
    "nhiều đa thức khớp trên các tập dữ liệu lấy mẫu lại, trung bình của chúng, và bias, phương sai theo bậc",
  " fits": " đường",
  "mean fit": "trung bình",
  "truth sin(2πx)": "hàm thật sin(2πx)",
  "error against degree": "sai số theo bậc",
  "noise σ²": "nhiễu σ²",
  variance: "phương sai",
  "sum + σ² (test MSE)": "tổng + σ² (MSE test)",
  " datasets of ": " tập dữ liệu, mỗi tập ",
  " noisy points: bias² = ": " điểm có nhiễu: bias² = ",
  ", variance = ": ", phương sai = ",
  ", noise σ² = ": ", nhiễu σ² = ",
  " → expected test MSE ≈ ": " → MSE test kỳ vọng ≈ ",
  " (averaged over x in [0, 1]) · best degree here: ": " (lấy trung bình theo x trong [0, 1]) · bậc tốt nhất ở đây: ",
  " · low degrees miss the wave (bias), high degrees chase each dataset's noise (variance); more points per dataset shrink the variance":
    " · bậc thấp không bắt được dạng sóng (bias), bậc cao chạy theo nhiễu của từng tập (phương sai); thêm điểm cho mỗi tập thì phương sai giảm",

  // logistic
  "weight w": "trọng số w",
  "Fit: 50 gradient steps": "Khớp: 50 bước gradient",
  "sigmoid of a linear score fitted to two classes on a line": "sigmoid của một điểm số tuyến tính, khớp với hai lớp trên một đường thẳng",
  "logistic regression decision boundary with probability contours": "biên quyết định của hồi quy logistic cùng các đường mức xác suất",
  " · boundary x = −b/w = ": " · biên x = −b/w = ",
  " · mean log-loss ": " · log-loss trung bình ",
  " nats · accuracy ": " nat · accuracy ",
  " gradient steps": " bước gradient",
  " · w sets the steepness, b shifts the curve; the grey lines show how much probability each point gets wrong":
    " · w quyết định độ dốc, b dịch đường cong; các đoạn xám cho thấy mỗi điểm bị đoán sai bao nhiêu xác suất",
  "; ringed points are misclassified)": "; các điểm có vòng tròn bị phân loại sai)",
  " · the line is z = 0; multiplying w and b by the same factor keeps it but squeezes the 0.1–0.9 band (more confident predictions)":
    " · đường thẳng là z = 0; nhân w và b với cùng một hệ số thì nó giữ nguyên nhưng dải 0.1–0.9 hẹp lại (dự đoán tự tin hơn)",

  // knn
  blue: "xanh dương",
  orange: "cam",
  green: "xanh lá",
  "k (neighbours)": "k (số láng giềng)",
  distance: "khoảng cách",
  "Euclidean (L2)": "Euclid (L2)",
  "cosine distance 1 − cos": "khoảng cách cosine 1 − cos",
  "colour the plane by the predicted class (decision regions)": "tô mặt phẳng theo lớp dự đoán (vùng quyết định)",
  "k-nearest-neighbour classification of a query point": "phân loại một điểm truy vấn bằng k láng giềng gần nhất",
  "query (": "truy vấn (",
  " nearest:": " gần nhất:",
  "click or drag to move": "nhấp hoặc kéo để di chuyển",
  "the query": "điểm truy vấn",
  "the dashed circle holds the k nearest: Euclidean balls are round": "đường tròn nét đứt chứa k điểm gần nhất: quả cầu Euclid có dạng tròn",
  "Manhattan balls are diamonds: a point straight along an axis counts as nearer than one at the same straight-line distance on a diagonal":
    "quả cầu Manhattan có dạng hình thoi: một điểm nằm thẳng theo trục được tính là gần hơn một điểm trên đường chéo có cùng khoảng cách đường thẳng",
  "cosine distance only sees the direction from the origin: the dashed wedge holds the k nearest, and every query along the thin ray gets the same answer however far out it is":
    "khoảng cách cosine chỉ quan tâm tới hướng nhìn từ gốc tọa độ: hình quạt nét đứt chứa k điểm gần nhất, và mọi điểm truy vấn trên tia mảnh đều nhận cùng một câu trả lời dù ở xa tới đâu",
  " · votes ": " · phiếu bầu ",
  " → predict ": " → dự đoán ",
  " (a tie, broken by the single nearest neighbour)": " (hòa phiếu, phân xử bằng láng giềng gần nhất)",
  " · small k gives jagged, noisy regions (high variance); large k smooths them (high bias)":
    " · k nhỏ cho các vùng lởm chởm, nhiễu (phương sai cao); k lớn làm chúng mượt đi (bias cao)",

  // kmeans
  "number of clusters k": "số cụm k",
  "k-means++ initialisation (spread the first centres out)": "khởi tạo k-means++ (rải các tâm ban đầu ra xa nhau)",
  Step: "Bước",
  Run: "Chạy",
  "New random init": "Khởi tạo ngẫu nhiên mới",
  "k-means clustering: points coloured by cluster and centres moving": "phân cụm k-means: các điểm tô màu theo cụm và các tâm di chuyển",
  " · iteration ": " · vòng lặp ",
  " · objective J = Σ ‖x − nearest centre‖² = ": " · hàm mục tiêu J = Σ ‖x − tâm gần nhất‖² = ",
  " · press Step: each step assigns every point to its nearest centre, then moves each centre to the mean of its points":
    " · bấm Bước: mỗi bước gán mọi điểm cho tâm gần nhất, rồi dời mỗi tâm về trung bình các điểm của nó",
  " · converged (assignments stopped changing)": " · đã hội tụ (phép gán không còn thay đổi)",
  " · worse than the best run so far (J = ": " · tệ hơn lần chạy tốt nhất tới giờ (J = ",
  "): a local optimum from a bad start": "): một cực tiểu địa phương do khởi đầu tồi",
  " · try New random init: some starts end in a worse local optimum":
    " · thử Khởi tạo ngẫu nhiên mới: có những điểm khởi đầu dẫn tới cực tiểu địa phương tệ hơn",
  " · J never increases from one step to the next": " · J không bao giờ tăng từ bước này sang bước sau",

  // pca
  "correlation ρ": "tương quan ρ",
  "spread σx": "độ trải σx",
  "spread σy": "độ trải σy",
  "project every point onto PC1 (the 1-D compression)": "chiếu mọi điểm lên PC1 (nén xuống 1 chiều)",
  "a 2-D point cloud with its principal axes": "một đám mây điểm 2 chiều cùng các trục chính",
  "covariance S = [[": "hiệp phương sai S = [[",
  " · eigenvalues λ₁ = ": " · trị riêng λ₁ = ",
  " · PC1 points at ": " · PC1 chỉ theo góc ",
  "° and explains λ₁/(λ₁ + λ₂) = ": "° và giải thích λ₁/(λ₁ + λ₂) = ",
  " of the variance": " phương sai",
  " · keeping only PC1 loses a mean squared distance of λ₂ = ": " · chỉ giữ PC1 thì mất một khoảng cách bình phương trung bình λ₂ = ",
  " · axes are drawn ±2√λ, the dashed ellipse is the 2-standard-deviation contour · drag a point to see how an outlier swings the axes":
    " · các trục dài ±2√λ, ellipse nét đứt là đường mức 2 độ lệch chuẩn · kéo một điểm để thấy một outlier làm các trục xoay thế nào",

  // sgd
  "batch size": "kích thước batch",
  "New random batches": "Các batch ngẫu nhiên mới",
  "full-batch gradient descent and mini-batch SGD on the loss contours of a linear regression":
    "gradient descent full-batch và SGD mini-batch trên các đường mức loss của một hồi quy tuyến tính",
  "slope w →": "hệ số góc w →",
  "↑ intercept b": "↑ hệ số chặn b",
  "L − L* (log scale)": "L − L* (thang log)",
  step: "bước",
  "ŷ = w·x + b fitted to ": "ŷ = w·x + b khớp với ",
  " points by squared loss · after ": " điểm bằng loss bình phương · sau ",
  " steps: full-batch GD L − L* = ": " bước: GD full-batch L − L* = ",
  ", SGD with batches of ": ", SGD với batch gồm ",
  " · each SGD step costs ": " · mỗi bước SGD tốn ",
  " of a full step (": " chi phí của một bước đầy đủ (",
  " steps = ": " bước = ",
  " epochs)": " epoch)",
  " · SGD heads the right way on average but keeps jittering around the minimum; a smaller η or a bigger batch shrinks the jitter":
    " · tính trung bình SGD đi đúng hướng nhưng cứ dao động quanh cực tiểu; η nhỏ hơn hoặc batch lớn hơn sẽ làm dao động giảm",
  " · batch = all ": " · batch = toàn bộ ",
  " points: SGD is exactly gradient descent": " điểm: SGD chính là gradient descent",
  " · η is too large for this loss (stable only for η < ": " · η quá lớn với loss này (chỉ ổn định khi η < ",
  " · click the plot to choose the start": " · nhấp vào hình để chọn điểm xuất phát",
});
