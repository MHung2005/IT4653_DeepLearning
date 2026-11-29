"""Generate the layer-inspection (interpretability) notebooks in ``interpretability/``.

    python tools/build_layer_inspection_notebooks.py

All heavy logic lives in ``face_sr.interpret`` (tested); notebooks only call it,
draw, save figures (dpi=300) to ``outputs/layer_inspection/<notebook>/`` and
explain them. Environment overrides used by the notebooks:

    FACE_SR_RUNS_DIR          folder containing the checkpoints (default: <root>/runs)
    FACE_SR_LAYER_OUTPUT_DIR  output root for figures (default: <root>/outputs/layer_inspection)
"""

from pathlib import Path
from typing import Dict, List, Optional

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "interpretability"

TODO = "[TODO: Verify from figure - {}]"


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text.strip())


def make_notebook(cells: List[nbf.NotebookNode]) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    }
    nb.cells = cells
    return nb


def setup_cell(slug: str) -> nbf.NotebookNode:
    return code(
        """
# Môi trường: tìm gốc repo, thêm src/ vào path, chọn thiết bị, cố định seed, chuẩn bị thư mục lưu hình
import os
import sys
import itertools
from pathlib import Path

ROOT = Path.cwd().resolve()
while not (ROOT / "pyproject.toml").is_file() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from face_sr.seed import seed_everything
from face_sr.interpret import (
    attention_mask_layer_names, capture_activation_stats, capture_activations, capture_window_attention,
    count_forward_hooks, feature_layer_specs, nonlinearity_layer_names, representative_layers,
    swin_attention_specs,
)
from face_sr.interpret.loading import load_trained_model, load_val_examples
from face_sr.interpret.stats import (
    attention_entropy, attention_mean_distance, high_frequency_ratio, tensor_stats,
)
from face_sr.interpret import plots

seed_everything(42)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTPUT_DIR = Path(os.environ.get("FACE_SR_LAYER_OUTPUT_DIR", ROOT / "outputs" / "layer_inspection")) / "__SLUG__"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
_fig_counter = itertools.count(1)
pd.set_option("display.width", 200)


def save_and_show(fig, name):
    path = plots.save_figure(fig, OUTPUT_DIR, next(_fig_counter), name)
    print(f"saved -> {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
    plt.show()
    plt.close(fig)


print(f"root={ROOT}\\ndevice={DEVICE}\\nfigures -> {OUTPUT_DIR}")
""".replace("__SLUG__", slug)
    )


EXAMPLE_CELL = code(
    """
# Ảnh thật từ split VAL chính thức (không dùng test cho phân tích), suy giảm Track A như khi train/đánh giá.
# Không có chuẩn hóa mean/std: tensor nằm sẵn trong [0, 1]; khi hiển thị chỉ cần clamp về [0, 1].
EXAMPLES = load_val_examples(ROOT, num_images=1, seed=42)
EX = EXAMPLES[0]
LR = EX.lr.unsqueeze(0).to(DEVICE)          # (1, 3, 64, 64)
print(f"image_id={EX.image_id} | LR {tuple(LR.shape)} | HR {tuple(EX.hr.shape)} | range [{EX.lr.min():.3f}, {EX.lr.max():.3f}]")
"""
)


def model_section(key: str, var: str, heading: str, notes: Optional[Dict[str, str]] = None) -> List[nbf.NotebookNode]:
    """Cells shared by all architectures: load, overview, top-K, spatial overlay, progression, table.

    ``notes`` maps "overview" / "topk" / "spatial" / "hf" to an observation written from a real run;
    a missing key keeps the TODO placeholder.
    """
    v = var
    notes = notes or {}
    cells = [
        md(f"## {heading}"),
        code(
            f"""
# Nạp checkpoint đã train. Thiếu file -> FileNotFoundError (không bao giờ phân tích trọng số ngẫu nhiên).
# Kiến trúc được dựng từ config lưu trong checkpoint nên tên layer/kích thước khớp đúng run đã train.
{v} = load_trained_model("{key}", ROOT, DEVICE)
print({v}.describe())
{v}_specs = feature_layer_specs({v}.model)
print(pd.DataFrame([vars(s) for s in {v}_specs]).to_string(index=False))
"""
        ),
        code(
            f"""
# Forward hook trên toàn bộ layer đặc trưng; model.eval() + no_grad; hook được gỡ ngay khi ra khỏi khối with.
with torch.no_grad(), capture_activations({v}.model, [s.name for s in {v}_specs]) as {v}_feats:
    {v}_sr = {v}.model(LR)[0].cpu()
assert count_forward_hooks({v}.model) == 0, "hook leak"
{v}_feats = {{k: t[0] for k, t in {v}_feats.items()}}   # bỏ chiều batch -> (C, H, W)
residual_name = {v}_specs[-1].name                       # tail / conv_last = phần dư RGB trước khi + bicubic
for s in {v}_specs:
    print(f"{{s.name:<28}} {{s.stage:<15}} {{tuple({v}_feats[s.name].shape)}}")
fig = plots.plot_sr_overview(EX.lr, EX.bicubic, {v}_sr, EX.hr, {v}_feats[residual_name], f"{{{v}.title}} | image {{EX.image_id}}")
save_and_show(fig, "{key}_sr_overview")
"""
        ),
        md(
            f"""
**Nhận xét — tổng quan và phần dư.** Mọi model trong dự án cộng ảnh bicubic ở cuối (`out = residual + bicubic`), nên lớp cuối chỉ cần dự đoán phần **tần số cao bị mất** khi thu nhỏ. Hai panel bên phải so sánh phần dư dự đoán (lớp cuối, trước khi cộng bicubic) với phần dư thật $R^* = I_{{HR}} - I_{{bic}}$, cùng thang màu đối xứng quanh 0. Khi model học tốt, cấu trúc của hai bản đồ (đường viền mắt, môi, tóc) phải trùng nhau; biên độ dự đoán thường nhỏ hơn vì L1 loss có xu hướng làm mượt kết quả.

Gợi ý cho báo cáo: dùng hình này để minh họa ý tưởng *residual learning* trên một ảnh thật. {notes.get("overview", TODO.format("mức độ trùng khớp giữa phần dư dự đoán và phần dư thật ở vùng mắt/miệng/tóc"))}
"""
        ),
        code(
            f"""
# Top-16 channel năng lượng cao nhất (RMS = ||F_c||_2 / sqrt(HW)) cho các layer đại diện: nông / giữa / sâu / tái tạo
{v}_rep = representative_layers({v}_specs)
for s in {v}_rep:
    fig = plots.plot_topk_channels({v}_feats[s.name], k=16, title=f"{{{v}.title}} | {{s.label}} [{{s.stage}}]")
    save_and_show(fig, f"{key}_topk_{{s.name.replace('.', '_')}}")
"""
        ),
        md(
            f"""
**Nhận xét — Top-K channel.** Năng lượng mỗi channel được đo bằng $E_c = \\sqrt{{\\tfrac{{1}}{{HW}}\\sum_{{h,w}} F_c(h,w)^2}}$, nên so sánh được giữa các độ phân giải. Thang màu đối xứng (xanh < 0 < đỏ) giữ nguyên dấu của đặc trưng: các layer ở đây là đầu ra của khối phần dư, chưa qua ReLU nên giá trị âm vẫn mang thông tin.

Cách đọc: ở tầng nông, các channel thường trông như bộ lọc cạnh/định hướng hoặc bản sao gần đúng của độ sáng; ở tầng sâu, channel có xu hướng kích hoạt theo vùng (mắt, tóc, nền) hoặc theo kết cấu tinh. Ở tầng tái tạo (sau PixelShuffle), bản đồ có độ phân giải cao và chứa chi tiết sát với phần dư cuối cùng. {notes.get("topk", TODO.format("channel nào ở tầng sâu tách được vùng khuôn mặt; tầng nông có đúng là các bộ lọc cạnh không"))}
"""
        ),
        code(
            f"""
# Heatmap mean/max của |activation| gộp theo channel, resize về 256x256 và chồng lên ảnh HR
for s in {v}_rep:
    fig = plots.plot_spatial_overlay({v}_feats[s.name], EX.hr, f"{{{v}.title}} | {{s.label}} [{{s.stage}}]")
    save_and_show(fig, f"{key}_spatial_{{s.name.replace('.', '_')}}")
"""
        ),
        md(
            f"""
**Nhận xét — vùng chú ý không gian.** Bản đồ mean $\\bar A(h,w)=\\tfrac1C\\sum_c |F_c(h,w)|$ cho biết layer "bận rộn" ở đâu tính trung bình trên mọi channel; bản đồ max $\\max_c |F_c(h,w)|$ làm nổi các vị trí có ít nhất một channel phản ứng mạnh. Đây là *mức độ kích hoạt*, không phải gradient hay saliency, nên chỉ nói được layer phản ứng ở đâu, không nói được vùng nào quyết định đầu ra.

Với bài toán SR, ta kỳ vọng năng lượng tập trung ở biên và vùng nhiều chi tiết (mắt, lông mày, viền môi, tóc) và thấp ở vùng phẳng (má, nền). {notes.get("spatial", TODO.format("năng lượng tập trung ở vùng nào trên ảnh này, và thay đổi thế nào giữa tầng nông và tầng sâu"))}
"""
        ),
        code(
            f"""
# Diễn tiến theo độ sâu: mỗi ô là một layer (mean |a| chuẩn hóa min-max), HF = tỉ lệ năng lượng tần số cao
fig = plots.plot_stage_progression({{s.label: {v}_feats[s.name] for s in {v}_specs}}, EX.hr, {v}.title)
save_and_show(fig, "{key}_stage_progression")

rows = []
for depth, s in enumerate({v}_specs):
    t = {v}_feats[s.name]
    rows.append({{"depth": depth, "layer": s.name, "stage": s.stage, "shape": tuple(t.shape),
                 **{{k: round(val, 4) for k, val in tensor_stats(t).items() if k != "numel"}},
                 "hf_ratio": round(high_frequency_ratio(t), 4)}})
{v}_single_stats = pd.DataFrame(rows)
{v}_single_stats.to_csv(OUTPUT_DIR / "{key}_single_image_layer_stats.csv", index=False)
print({v}_single_stats.to_string(index=False))
"""
        ),
        md(
            f"""
**Nhận xét — từ tầng nông đến tầng sâu.** Chỉ số HF là tỉ lệ năng lượng phổ Fourier nằm ngoài bán kính $0{{,}}25\\times$ Nyquist (đã trừ thành phần DC của từng channel). HF cao nghĩa là layer biểu diễn nhiều biến thiên cục bộ (cạnh, kết cấu); HF thấp nghĩa là biểu diễn mượt theo vùng.

Giả thuyết cần kiểm tra trên hình: tầng nông giữ chi tiết cục bộ sát ảnh đầu vào; tầng giữa/sâu chuyển sang biểu diễn theo vùng (HF giảm); tầng tái tạo phải đưa lại năng lượng tần số cao để sinh phần dư. Bảng số đi kèm cho phép trích dẫn thay vì chỉ mô tả bằng mắt. {notes.get("hf", TODO.format("xu hướng HF theo độ sâu của model này có đúng như giả thuyết không"))}
"""
        ),
    ]
    return cells


# Quan sát từ lần chạy với checkpoint thật (ảnh val 4310 cho notebook 01-02, 16 ảnh val cho notebook 04).
# Khi đổi checkpoint hoặc ảnh, chạy lại notebook và cập nhật các đoạn này.
OBS = "**Quan sát (ảnh val 4310, Track A):**"

BASE_NOTES = {
    "overview": OBS + " phần dư dự đoán (`tail`) trùng cấu trúc với phần dư thật ở viền mắt, lông mày, sống mũi, viền môi và các lọn tóc lớn chạy chéo trán. Biên độ dự đoán nhỏ hơn (std của `tail` là 0,029), và các sợi tóc mảnh cùng kết cấu da có trong $R^*$ gần như không xuất hiện, nên ảnh SR vẫn mượt hơn HR ở vùng tóc.",
    "topk": OBS + " ở `head`, đa số top-16 channel là bộ lọc cạnh có hướng chồng lên một mức sáng nền (ch 12 gần như ảnh âm bản của đầu vào). Ở `body_conv`, channel vẫn bám theo cạnh nhưng đã chọn lọc theo vùng: ch 43 tách da mặt (âm) khỏi tóc và nền, ch 16 và 17 phản ứng mạnh dọc lọn tóc chéo trán, ch 1 và 5 nổi ở mắt, mũi, miệng. Không channel nào trông như một mặt nạ \"vùng mặt\" gọn gàng: đặc trưng sâu là tổ hợp cạnh và vùng, không phải bộ phát hiện từng bộ phận khuôn mặt.",
    "spatial": OBS + " `head` có năng lượng gần như đều, chỉ sáng ở viền ảnh (hiệu ứng zero-padding). Từ `body.0` trở đi, năng lượng tập trung ở mắt (đặc biệt con ngươi), lông mày, cánh mũi, viền môi và lọn tóc chéo trán; má, cổ và nền tối. Sau PixelShuffle (`upsample1`, `upsample2`), bản đồ thành các đường mảnh dọc biên, đúng những chỗ phần dư cần thêm chi tiết.",
    "hf": OBS + " HF tăng từ 0,51 (`head`) lên 0,69 (`body.1`), giảm về 0,55 ở `body.4` và 0,58 ở `body_conv`, rồi tăng lên 0,74 ở `upsample1`/`upsample2` và 0,67 ở `tail`. Giả thuyết đúng một phần: tầng giữa/sâu có HF giảm (biểu diễn theo vùng hơn) và tầng tái tạo đưa HF trở lại; riêng `head` có HF thấp nhất vì còn mang thành phần độ sáng của ảnh đầu vào.",
}

ATTN_NOTES = {
    "overview": OBS + " std của `tail` là 0,030, gần như bằng ResidualSmall (0,029); bản đồ `tail` ở hình diễn tiến bên dưới cũng có cùng cấu trúc (viền mắt, môi, lọn tóc lớn) và cùng thiếu sợi tóc mảnh. Điều này khớp với chênh lệch chỉ 0,01 dB trên tập test.",
    "topk": OBS + " `body_conv` của FaceAttnSR cũng là tổ hợp cạnh và vùng như ResidualSmall, với nhiều channel tách tóc khỏi phần còn lại: ch 5, 40 và 25 dương trên vùng tóc, ch 15 âm trên tóc, ch 16 tách lọn tóc chéo trán khỏi da và nền; ch 13 nổi rõ ở mắt và miệng. Số thứ tự channel giữa hai model không tương ứng nhau vì hai model được train độc lập.",
    "spatial": OBS + " vùng năng lượng cao gần như trùng ResidualSmall: mắt, lông mày, mũi, môi, lọn tóc chéo trán. Ở `body.3`–`body.5`, vùng tóc bên trái sáng hơn so với ResidualSmall, khớp với việc mặt nạ attention của các block này giữ giá trị cao trên tóc (xem phần mặt nạ bên dưới).",
    "hf": OBS + " xu hướng HF gần như trùng ResidualSmall: 0,52 (`head`) → 0,66 (`body.1`) → 0,51 (`body.4`) → 0,59 (`body_conv`) → 0,75 (`upsample1`/`upsample2`) → 0,67 (`tail`). Attention không làm thay đổi cách biểu diễn tần số theo độ sâu.",
}

SWIN_NOTES = {
    "overview": OBS + " phần dư dự đoán (`conv_last`) bám theo $R^*$ ở viền mắt, lông mày, mũi, môi và các lọn tóc lớn; biên độ vẫn nhỏ hơn phần dư thật (std 0,032) và các sợi tóc mảnh nhất chưa được tái tạo. Bằng mắt, khác biệt với hai CNN trên ảnh này rất nhỏ; chênh lệch 0,57 dB trên test cần được đọc từ số liệu, không từ một ảnh.",
    "topk": OBS + " ở RSTB giữa (`layers.3`), hai channel mạnh nhất (ch 61 và 70, RMS 4,3 và 3,8) có một mức âm lớn trên gần như toàn ảnh và chỉ về gần 0 dọc các cạnh mắt, môi, tóc: đó là bản đồ cạnh nằm trên một offset lớn. Một số channel đã phân vùng rõ: ch 128 dương trên nền bên phải và vùng mặt, âm trên tóc; ch 99 và 75 bám kết cấu sợi tóc. Biên độ (khoảng ±6) lớn hơn nhiều so với CNN (khoảng ±1) vì LayerNorm nằm bên trong từng block, còn đầu ra RSTB là tổng dồn qua các nhánh residual nên không được chuẩn hóa.",
    "spatial": OBS + " khác hai CNN, chỉ RSTB 0–3 tập trung ở mắt, lông mày, mũi, môi và tóc. RSTB 4–5 dồn năng lượng sang **vùng phẳng**: nền sáng bên phải và da má/trán, còn mắt và tóc tối hơn. Đây là những vị trí có kích hoạt rất lớn ở `layers.5` (xem notebook 04). Sau `norm` + `conv_after_body`, bản đồ quay lại các cạnh mắt, mũi, môi, và từ `upsample.1` trở đi chỉ còn các đường mảnh dọc biên, giống CNN.",
    "hf": OBS + " HF ổn định quanh 0,52–0,54 ở RSTB 0–3, giảm còn 0,47–0,49 ở RSTB 4–5 (biểu diễn theo vùng), tăng lên 0,70 sau `conv_after_body`, lên 0,93–0,96 ở hai tầng upsample, rồi về 0,70 ở `conv_last`; `conv_first` thấp nhất (0,46) vì còn mang độ sáng của đầu vào. Giả thuyết đúng, và rõ hơn ở CNN: HF ở tầng upsample của SwinIR là 0,93–0,96, so với khoảng 0,74 ở hai CNN.",
}

RES_UNET_NOTES = {
    "overview": OBS + " phần dư dự đoán (`tail`) trùng cấu trúc với $R^*$ ở viền mắt, lông mày, cánh mũi, viền môi và các lọn tóc lớn. Biên độ dự đoán nhỏ hơn phần dư thật (std của `tail` là 0,030, ngang ResidualSmall 0,029 và SwinIR 0,032), và các sợi tóc mảnh nhất trong $R^*$ vẫn chưa được tái tạo, nên ảnh SR mượt hơn HR. Trên toàn tập test, FaceResUNet (EMA) đạt 31,57 dB, cao hơn ResidualSmall 0,30 dB và thấp hơn SwinIR 0,26 dB.",
    "topk": OBS + " ở `head`, các channel mạnh nhất (ch 12, 4, 23) gần như là ảnh âm bản của ảnh bicubic, kèm cạnh sáng ở viền mắt, mũi và tóc; nhiều channel còn lại là bản sao độ sáng với biên độ nhỏ. Điều này hợp lý vì `head` nhận trực tiếp ảnh bicubic 256×256, vốn đã mượt. Ở `bottleneck` (32×32), channel chuyển sang biểu diễn theo vùng: nhiều channel dương trên mảng tóc bên trái (ch 35, 96, 88, 71), ch 51 và 4 âm trên vùng tóc và mặt, ch 101 dương trên gần như toàn ảnh nhưng thấp hơn tại mắt và miệng.",
    "spatial": OBS + " ở `head`, `encoders.0` và `downs.0`, bản đồ năng lượng gần như là bản sao độ sáng của ảnh (vùng da và tóc sáng hơn nền), chưa tập trung vào cạnh. Từ `encoders.1` trở đi, năng lượng dồn về viền mắt, lông mày, mũi, môi và lọn tóc chéo trán. Ở `bottleneck`, vùng sáng thành các mảng rộng quanh mắt, mũi, miệng và phần tóc phía trên. Ở `decoders.2` (256×256), năng lượng chỉ còn trên các đường mảnh dọc viền mắt, cánh mũi, môi và lọn tóc; da má và nền gần như bằng 0.",
    "hf": OBS + " HF tăng dần dọc encoder: 0,15 (`head`) → 0,20 (`encoders.0`) → 0,46 (`encoders.1`) → 0,68 (`encoders.2`) → 0,81 (`downs.2`), rồi 0,68 ở `bottleneck`, 0,60 → 0,55 → 0,63 ở ba decoder và 0,68 ở `tail`. Giả thuyết \"tầng sâu có HF thấp\" **không đúng** với kiến trúc này, nhưng cần đọc cẩn thận: HF được tính theo Nyquist của chính layer, nên cùng một cạnh khuôn mặt sẽ chiếm dải tần tương đối cao hơn ở bản đồ 32×32 so với 256×256. So sánh HF chỉ có ý nghĩa giữa các layer cùng độ phân giải (xem phần skip và decoder bên dưới). `head` có HF thấp nhất vì đầu vào là ảnh bicubic đã mất tần số cao.",
}


def notebook_cnn() -> nbf.NotebookNode:
    cells = [
        md(
            """
# 01. ResidualSmall và FaceAttnSR: đặc trưng theo từng layer

Hai model dùng **cùng backbone** (`head` → 6 × `ResidualBlock` → `body_conv` → `upsample1`/`upsample2` (PixelShuffle ×2 mỗi bước) → `tail`, cộng bicubic). FaceAttnSR khác ở chỗ mỗi block có thêm nhánh `attn_conv` → `Sigmoid` tạo mặt nạ không gian $A\\in[0,1]^{1\\times H\\times W}$ và nhân với phần dư: $F_{out}=F+R(F)\\odot A$.

Notebook này (1) trích xuất đặc trưng bằng forward hook, không sửa code model, (2) so sánh biểu diễn của hai model trên cùng một ảnh, (3) trực quan hóa trực tiếp 6 mặt nạ attention đã học.

Checkpoint mặc định: `runs/final_baseline/best.pt`, `runs/final_attention/best.pt` (trọng số raw — hai CNN này không có EMA).
"""
        ),
        setup_cell("01_cnn_residual_vs_attention"),
        EXAMPLE_CELL,
        *model_section("residual_small", "base", "ResidualSmall", BASE_NOTES),
        *model_section("face_attn_sr", "attn", "FaceAttnSR", ATTN_NOTES),
        md("## Mặt nạ spatial attention của FaceAttnSR"),
        code(
            """
# Đầu ra của body.i.sigmoid chính là mặt nạ A (1, 64, 64) mà block dùng để điều chế phần dư
mask_names = attention_mask_layer_names(attn.model)
with torch.no_grad(), capture_activations(attn.model, mask_names) as masks:
    attn.model(LR)
assert count_forward_hooks(attn.model) == 0
masks = {name.replace(".sigmoid", ""): m[0] for name, m in masks.items()}
fig = plots.plot_attention_masks(masks, EX.hr, f"{attn.title} | spatial attention masks | image {EX.image_id}")
save_and_show(fig, "face_attn_sr_attention_masks")
print(pd.DataFrame([{"block": k, **{s: round(v, 4) for s, v in tensor_stats(m).items() if s in ("mean", "std", "min", "max")}}
                    for k, m in masks.items()]).to_string(index=False))
"""
        ),
        md(
            f"""
**Nhận xét — mặt nạ attention.** Vì $A$ nhân trực tiếp với phần dư $R(F)$, giá trị gần 1 nghĩa là block giữ nguyên hiệu chỉnh tại vị trí đó, gần 0 nghĩa là tắt hiệu chỉnh. Có ba trường hợp cần phân biệt khi đọc hình:
1. $A$ gần như hằng số (std nhỏ): attention chỉ đóng vai trò hệ số co giãn toàn cục, gần tương đương ResidualSmall có `residual_scale` khác 1;
2. $A$ làm nổi biên/kết cấu: attention hoạt động như bộ phát hiện cạnh, nhưng thông tin này backbone vốn đã có;
3. $A$ làm nổi đúng vùng ngữ nghĩa (mắt, miệng): đây mới là "face attention" như ý tưởng ban đầu.

Kết quả test của dự án cho thấy FaceAttnSR **không vượt** ResidualSmall (31,2564 so với 31,2664 dB). Hình này là bằng chứng định tính để giải thích kết quả âm đó trong báo cáo. **Quan sát (ảnh val 4310):** mặt nạ nằm giữa trường hợp 1 và 2. Mean của $A$ qua `body.0`…`body.5` là 0,72 / 0,76 / 0,88 / 0,87 / 0,71 / 0,69 và std chỉ 0,06–0,13; không vùng nào bị tắt về gần 0, nên attention chủ yếu co giãn phần dư. `body.0`–`body.1` gần như hằng số, chỉ có viền cạnh mờ; `body.2`–`body.3` gần 1 trên tóc và nền, thấp hơn trên má; `body.4`–`body.5` làm yếu má, trán và nền, giữ cao ở tóc, mắt và môi. Mẫu này giống một bộ phân vùng kết cấu (tóc và chi tiết so với da phẳng) hơn là "face attention" theo từng bộ phận. Backbone ResidualSmall vốn đã phân biệt được các vùng này (xem top-K và heatmap ở trên), nên nhánh attention thêm rất ít thông tin mới.
"""
        ),
        md(
            """
## Ghi chú phương pháp
- Hook chỉ đọc output (`detach().clone()`), không thay đổi kết quả forward; số hook còn lại sau mỗi khối `with` được assert bằng 0.
- Các hình là **mức kích hoạt trên một ảnh**, không phải quan hệ nhân quả. Muốn kết luận về vai trò của một layer cần thêm ablation hoặc phân tích gradient.
- Thống kê nhiều ảnh và so sánh giữa các model nằm trong notebook `04_activation_statistics_across_models.ipynb`.
"""
        ),
    ]
    return make_notebook(cells)


def notebook_swinir() -> nbf.NotebookNode:
    cells = [
        md(
            """
# 02. SwinIR 30k (EMA): đặc trưng theo RSTB và window self-attention

Luồng xử lý của `FaceSwinIR` (theo `src/face_sr/models/swinir.py`): `conv_first` (shallow, 64×64) → `patch_embed` → 6 × `RSTB` (`layers.0`…`layers.5`, mỗi RSTB gồm 6 `SwinTransformerBlock` xen kẽ W-MSA/SW-MSA với cửa sổ 8×8) → `norm` → `conv_after_body` (+ skip dài từ `conv_first`) → `conv_before_upsample` → `upsample` (2 lần Conv + PixelShuffle ×2) → `conv_last`, cộng bicubic.

Hai điểm kỹ thuật khi đặt hook:
- Đầu ra của RSTB là **token** `(B, L, C)` với $L = H\\times W$. Hook dùng tham số `x_size` mà RSTB nhận vào để đưa về `(B, C, H, W)`, đúng như `PatchUnEmbed`.
- Trọng số attention được lấy tại `layers.i.residual_group.blocks.j.attn.softmax`, shape `(nW·B, heads, 64, 64)`. Với block có `shift_size = 4` (block lẻ), ảnh đã bị `torch.roll` trước khi chia cửa sổ, nên khi vẽ phải roll ngược lại.

Checkpoint mặc định: `runs/phase_e3_30k/best.pt`, suy luận bằng `ema_state_dict`.
"""
        ),
        setup_cell("02_swinir_features_and_window_attention"),
        EXAMPLE_CELL,
        *model_section("face_swinir", "swin", "SwinIR 30k (EMA)", SWIN_NOTES),
        md("## Window self-attention"),
        code(
            """
# Bắt toàn bộ ma trận attention (36 block với cấu hình 6x6). Với B=1 và 64x64: mỗi block 64 cửa sổ x 6 head x 64 x 64.
attn_specs = swin_attention_specs(swin.model)
with torch.no_grad(), capture_window_attention(swin.model, attn_specs) as swin_attn:
    swin.model(LR)
assert count_forward_hooks(swin.model) == 0
a0 = swin_attn[attn_specs[0].name]
print(f"{len(attn_specs)} blocks | attention shape {tuple(a0.shape)} | row-sum check {a0.sum(-1).mean():.6f}")
print(pd.DataFrame([vars(s) for s in attn_specs]).drop(columns="name").to_string(index=False))
"""
        ),
        code(
            """
# Ba điểm truy vấn chọn từ dữ liệu (không giả định vị trí mắt/miệng):
#  - "chi tiết nhất": pixel LR có |HR - bicubic| (gộp 4x4) lớn nhất,
#  - "phẳng nhất": pixel có phần dư nhỏ nhất,
#  - "tâm ảnh".
res_true = (EX.hr - EX.bicubic).abs().mean(0)
res_lr = torch.nn.functional.avg_pool2d(res_true[None, None], 4)[0, 0]          # (64, 64)
H = W = LR.shape[-1]
border = 4
inner = res_lr[border:-border, border:-border]
def _argyx(t, fn):
    flat = fn(t.flatten()).item()
    return (flat // t.shape[1] + border, flat % t.shape[1] + border)
QUERIES = {"high-detail": _argyx(inner, torch.argmax), "flat": _argyx(inner, torch.argmin), "center": (H // 2, W // 2)}
print(QUERIES)

# Block cuối của mỗi RSTB, cùng với block đầu của RSTB 0 để so sánh nông/sâu
chosen = [attn_specs[0]] + [s for s in attn_specs if s.block == max(t.block for t in attn_specs if t.layer == s.layer)]
cols = {f"L{s.layer}.B{s.block}": {"attn": swin_attn[s.name], "spec": s} for s in chosen}
fig = plots.plot_query_attention(cols, EX.hr, QUERIES, lr_size=H, title=f"{swin.title} | head-averaged window attention per query")
save_and_show(fig, "face_swinir_query_attention")
"""
        ),
        md(
            f"""
**Nhận xét — attention của từng điểm truy vấn.** Mỗi ô là hàng attention $\\operatorname{{Softmax}}(QK^T/\\sqrt d + B)$ của một pixel truy vấn (dấu +), lấy trung bình trên các head, đặt lại vào tọa độ ảnh. Vùng có màu luôn nằm gọn trong **một cửa sổ 8×8** (tương đương 32×32 px trên ảnh HR): đây là giới hạn cấu trúc của W-MSA. Ở block `shift=4`, cửa sổ lệch nửa ô; nhờ xen kẽ hai loại block mà thông tin đi qua được biên cửa sổ, và receptive field hiệu dụng tăng dần qua 6 RSTB dù mỗi attention chỉ là cục bộ.

Cách đọc: attention tập trung sát điểm truy vấn thì block hoạt động như một bộ lọc cục bộ thích nghi; attention trải rộng hoặc bám theo cấu trúc (dọc theo viền mắt, sợi tóc) thì block đang gom thông tin từ các vị trí có cùng ngữ cảnh. So sánh điểm "high-detail" với điểm "flat" cho thấy attention có phụ thuộc vào nội dung ảnh hay không. **Quan sát (ảnh val 4310):** ở điểm "flat" (nền), attention trải gần như đều trên cả cửa sổ ở mọi độ sâu. Ở điểm "high-detail" và "center" (quanh mắt), attention dồn vào vài vị trí sáng gần điểm truy vấn, chủ yếu trên các cấu trúc tối/sáng của mắt và lông mày. Như vậy attention có phụ thuộc vào nội dung ảnh. Từ L0 đến L5 không thấy xu hướng rõ ràng trên một ảnh; với cửa sổ 8×8 ở độ phân giải LR, hình chưa đủ để khẳng định attention bám dọc một đường viền cụ thể.
"""
        ),
        code(
            """
# Entropy và khoảng cách attention trung bình cho từng (block, head)
labels, ent, dist = [], [], []
for s in attn_specs:
    a = swin_attn[s.name]
    labels.append(f"L{s.layer}.B{s.block}{' (shift)' if s.shift_size else ''}")
    ent.append(attention_entropy(a).numpy())
    dist.append(attention_mean_distance(a, s.window_size).numpy())
ent, dist = np.stack(ent), np.stack(dist)
max_entropy = float(np.log(attn_specs[0].window_size ** 2))
fig = plots.plot_attention_head_metrics(ent, dist, labels, max_entropy, f"{swin.title} | attention entropy & distance per head")
save_and_show(fig, "face_swinir_attention_head_metrics")
head_df = pd.DataFrame({"block": labels, "entropy_norm_mean": (ent / max_entropy).mean(1).round(4),
                        "distance_px_mean": dist.mean(1).round(3)})
head_df.to_csv(OUTPUT_DIR / "face_swinir_attention_head_metrics.csv", index=False)
print(head_df.to_string(index=False))
"""
        ),
        md(
            f"""
**Nhận xét — entropy và khoảng cách attention.** Entropy chuẩn hóa $H/\\log N$ (với $N=64$ token trong cửa sổ) bằng 1 khi attention đều tuyệt đối và tiến về 0 khi chỉ nhìn vào một token. Khoảng cách trung bình $\\sum_m p_m\\,\\lVert x_q-x_m\\rVert$ đo bằng pixel LR trong cửa sổ; với phân phối đều trên lưới 8×8 giá trị này khoảng 3,6 px.

Hai câu hỏi nên trả lời trong báo cáo: (1) các head trong cùng một block có chuyên môn hóa không (một số head cục bộ, số khác toàn cửa sổ); (2) độ tập trung của attention thay đổi thế nào theo độ sâu. Lưu ý các số liệu này được tính trên **một ảnh**; muốn khái quát cần lặp lại trên nhiều ảnh val. **Quan sát (ảnh val 4310):** entropy chuẩn hóa trung bình theo từng block nằm trong 0,77–0,93 và khoảng cách trung bình 3,2–4,2 px, tức attention nhìn chung khá trải rộng, gần mức phân phối đều. Theo độ sâu, trung bình mỗi RSTB có dạng chữ U: entropy 0,87 (RSTB 0) → 0,82 → 0,81 (RSTB 2, tập trung nhất, khoảng cách 3,38 px) → 0,82 → 0,84 → 0,86 (RSTB 5). Chuyên môn hóa của head chỉ thấy ở vài block: head 5 ở `L0.B1` và `L1.B0` có entropy khoảng 0,6 trong khi các head khác 0,75–0,95; ở `L2.B3`, head 0 và head 3 có khoảng cách ngắn nhất (khoảng 2,9 px). Ở phần lớn block, sáu head cho số liệu khá giống nhau.
"""
        ),
    ]
    return make_notebook(cells)


def notebook_unet() -> nbf.NotebookNode:
    cells = [
        md(
            """
# 03. FaceResUNet: encoder, bottleneck và decoder

`FaceResUNet` (`src/face_sr/models/res_unet.py`) phóng bicubic ×4 **trước**, rồi xử lý trực tiếp ở 256×256: `head` → `encoders.i` (ResidualBlock) + `downs.i` (Conv stride 2) → `bottleneck` (32×32 với cấu hình mặc định) → `ups.k` + `fusions.k` (concat skip + Conv1×1) + `decoders.k` → `tail`, cộng bicubic.

> **Yêu cầu:** cần checkpoint `runs/face_res_unet/best.pt` từ `python -m face_sr.train --config configs/face_res_unet.yaml --checkpoint-dir runs/face_res_unet`. Chưa có checkpoint thì cell nạp model sẽ báo lỗi và dừng.
"""
        ),
        setup_cell("03_res_unet_encoder_decoder"),
        EXAMPLE_CELL,
        *model_section("face_res_unet", "unet", "FaceResUNet", RES_UNET_NOTES),
        md("## Skip của encoder so với decoder ở cùng độ phân giải"),
        code(
            """
# Ghép encoders.i (skip) với decoder cùng mức độ phân giải để thấy decoder bổ sung gì so với skip
m = unet.model
pairs = []
for k in range(m.num_down):
    level = m.num_down - 1 - k
    pairs.append((f"encoders.{level}", f"decoders.{k}"))
for enc, dec in pairs:
    e, d = unet_feats[enc], unet_feats[dec]
    print(f"{enc:<12} {tuple(e.shape)}  vs  {dec:<12} {tuple(d.shape)} | HF enc {high_frequency_ratio(e):.3f} dec {high_frequency_ratio(d):.3f}")
feats = {}
for enc, dec in pairs:
    feats[f"{enc} (skip)"] = unet_feats[enc]
    feats[f"{dec} (decoder)"] = unet_feats[dec]
fig = plots.plot_stage_progression(feats, EX.hr, f"{unet.title} | encoder skip vs decoder at equal resolution", ncols=2)
save_and_show(fig, "face_res_unet_skip_vs_decoder")
"""
        ),
        md(
            f"""
**Nhận xét — vai trò của skip connection.** Ở cùng độ phân giải, đặc trưng encoder mang thông tin cục bộ từ ảnh bicubic, còn decoder đã nhận thêm ngữ cảnh từ bottleneck (receptive field lớn hơn nhiều nhờ ba lần hạ mẫu). Nếu HF của decoder cao hơn encoder ở mức 256×256, decoder đang tổng hợp chi tiết tần số cao mới cho phần dư; nếu hai bản đồ gần như giống hệt nhau, phần lớn tín hiệu đi tắt qua skip và bottleneck đóng góp ít.

Vì đầu vào đã là ảnh bicubic (không thêm thông tin mới), mọi chi tiết "mới" phải đến từ prior học được về khuôn mặt. {OBS} ở độ phân giải đầy đủ 256×256, HF tăng từ 0,20 (`encoders.0`, skip) lên 0,63 (`decoders.2`): skip gần như chỉ mang độ sáng của ảnh bicubic, còn decoder là bản đồ cạnh mảnh. Ở 128×128, HF tăng nhẹ từ 0,46 lên 0,55. Ở 64×64 thì ngược lại, HF giảm từ 0,68 (`encoders.2`) xuống 0,60 (`decoders.0`), và bản đồ decoder tập trung thành các điểm ở mắt và mũi thay vì cạnh. Như vậy chi tiết tần số cao mới chủ yếu được tổng hợp ở hai tầng decoder độ phân giải cao, còn tầng 64×64 mang ngữ cảnh theo vùng từ bottleneck. Skip ở mức 256 không mang chi tiết cạnh nên không thể thay cho decoder.
"""
        ),
    ]
    return make_notebook(cells)


def notebook_stats() -> nbf.NotebookNode:
    cells = [
        md(
            """
# 04. Thống kê kích hoạt và sức khỏe luồng tín hiệu qua các model

Notebook này chạy nhiều ảnh val qua từng model và **tích lũy thống kê ngay trong hook** (không giữ toàn bộ tensor), gồm:
- `Mean`, `Std`, `Min`, `Max` của mỗi layer đặc trưng, theo độ sâu;
- tỷ lệ phần tử **bằng 0** ở các lớp ReLU và tỷ lệ phần tử **âm** ở PReLU / LeakyReLU / GELU. Không đo tỷ lệ 0 tại đầu ra khối phần dư vì $x + R(x)$ gần như không bao giờ đúng bằng 0, chỉ số đó luôn ≈ 0 % và vô nghĩa;
- histogram và boxplot từ mẫu ngẫu nhiên các giá trị kích hoạt.

Danh sách model nằm trong `MODEL_KEYS`. Mọi model trong danh sách phải có checkpoint.
"""
        ),
        setup_cell("04_activation_statistics_across_models"),
        code(
            """
MODEL_KEYS = ["residual_small", "face_attn_sr", "face_swinir", "face_res_unet"]
NUM_IMAGES = int(os.environ.get("FACE_SR_STATS_IMAGES", 16))

EXAMPLES = load_val_examples(ROOT, num_images=NUM_IMAGES, seed=42)
MODELS = {key: load_trained_model(key, ROOT, DEVICE) for key in MODEL_KEYS}
for lm in MODELS.values():
    print(lm.describe())
print(f"{len(EXAMPLES)} val images: {[e.image_id for e in EXAMPLES]}")
"""
        ),
        code(
            """
# Tích lũy thống kê qua NUM_IMAGES ảnh cho: (a) layer đặc trưng, (b) các hàm kích hoạt
feature_frames, act_frames, feature_samples = {}, {}, {}
for key, lm in MODELS.items():
    specs = feature_layer_specs(lm.model)
    act_names = nonlinearity_layer_names(lm.model)
    with torch.no_grad(), \\
         capture_activation_stats(lm.model, [s.name for s in specs], sample_per_call=4096) as f_acc, \\
         capture_activation_stats(lm.model, act_names, sample_per_call=1024) as a_acc:
        for ex in EXAMPLES:
            lm.model(ex.lr.unsqueeze(0).to(DEVICE))
    assert count_forward_hooks(lm.model) == 0
    feature_frames[lm.title] = pd.DataFrame(
        [{"depth": i, "layer": s.name, "stage": s.stage, "shape": f_acc[s.name].shape[1:], **f_acc[s.name].summary()}
         for i, s in enumerate(specs)])
    act_frames[lm.title] = pd.DataFrame(
        [{"layer": n, "type": type(lm.model.get_submodule(n)).__name__, **a_acc[n].summary()} for n in act_names if n in a_acc])
    feature_samples[lm.title] = {s.name: f_acc[s.name].samples for s in specs}
    feature_frames[lm.title].to_csv(OUTPUT_DIR / f"{key}_feature_layer_stats.csv", index=False)
    act_frames[lm.title].to_csv(OUTPUT_DIR / f"{key}_activation_function_stats.csv", index=False)

for title, df in feature_frames.items():
    print(f"\\n=== {title}: feature layers ===")
    print(df.drop(columns=["numel"]).round(4).to_string(index=False))
"""
        ),
        code(
            """
fig = plots.plot_depth_trends(feature_frames, f"Feature-layer statistics vs. depth ({len(EXAMPLES)} val images)")
save_and_show(fig, "depth_trends_all_models")
"""
        ),
        md(
            f"""
**Nhận xét — xu hướng theo độ sâu.** Mọi kiến trúc trong `MODEL_KEYS` đều có đường tắt phần dư dài (skip từ `head`/`conv_first`, hoặc skip giữa encoder và decoder), nên tín hiệu khó bị triệt tiêu hoàn toàn. Dấu hiệu cần kiểm tra:
- **triệt tiêu tín hiệu:** std giảm dần về gần 0 ở các tầng sâu;
- **bùng nổ / bão hòa:** |max| tăng theo cấp số qua các block (trục log), hoặc lớp ReLU/GELU có tỷ lệ 0/âm rất cao (gần như mọi đơn vị bị tắt);
- **tầng tái tạo:** sau PixelShuffle phân phối phải thu hẹp lại, vì lớp cuối chỉ sinh phần dư có biên độ nhỏ quanh 0.

Không dùng BatchNorm là chủ ý của thiết kế (giữ dynamic range cho SR), nên biên độ kích hoạt *được phép* tăng theo độ sâu; điều quan trọng là nó tăng ổn định chứ không bùng nổ. **Quan sát (16 ảnh val):** hai CNN ổn định: std tăng nhẹ từ 0,08–0,09 (`head`) lên 0,13–0,15 (`body.4`, `body.5`), |max| không vượt 2,2, và không layer nào có std ≈ 0. SwinIR thì khác: std tăng đều từ 0,20 (`conv_first`) lên 1,15 (`layers.3`), lên 2,3 ở `layers.4`, rồi nhảy lên 36,8 ở `layers.5` với giá trị từ −565 đến +493; mean của các RSTB cũng âm dần (−0,34 → −1,65). Đột biến này bị chặn ngay: `norm` (LayerNorm) + `conv_after_body` đưa std về 0,25 và |max| về khoảng 5,6. Như vậy có LayerNorm bên trong block không ngăn được biên độ cộng dồn trên đường residual của RSTB. Đầu ra cuối của SwinIR vẫn tốt nhất trên test, nên đây không phải lỗi, nhưng là điểm cần kiểm tra nếu suy luận bằng fp16 hoặc lượng tử hóa. FaceResUNet ổn định như hai CNN: std đi từ 0,18 (`head`) xuống 0,12–0,13 ở `encoders.0`/`encoders.1`, đạt cực đại 0,27 ở `bottleneck`, rồi giảm dần qua decoder (0,19 → 0,15 → 0,07) và còn 0,031 ở `tail`; |max| không vượt 3,2. Các layer `downs.*` (Conv stride 2 + LeakyReLU) có mean dương 0,05–0,07, các layer còn lại có mean gần 0.
"""
        ),
        code(
            """
for title, samples in feature_samples.items():
    fig = plots.plot_activation_histograms(samples, f"{title} | feature activations")
    save_and_show(fig, f"histograms_{title.split()[0].lower()}")
    fig = plots.plot_activation_boxplot(samples, f"{title} | activation spread per layer ({len(EXAMPLES)} val images)")
    save_and_show(fig, f"boxplot_{title.split()[0].lower()}")
"""
        ),
        md(
            f"""
**Nhận xét — phân phối kích hoạt.** Histogram dùng trục y log để thấy được đuôi phân phối. Đuôi dài và lệch một phía ở vài layer là bình thường với đặc trưng phần dư; đáng lưu ý là các phân phối **bị kẹp sát** một giá trị (gần như hằng số) hoặc có **đỉnh lớn đúng tại 0** ở layer không qua ReLU (dấu hiệu channel chết truyền xuống). Boxplot (râu = phân vị 1 % và 99 %) giúp so sánh độ rộng phân phối giữa các layer trên cùng một trục. **Quan sát (16 ảnh val):** với SwinIR, `layers.5` là layer bất thường duy nhất: phần lớn giá trị dồn sát 0 nhưng có hai đuôi rộng tới khoảng ±500, và phân vị 1 %/99 % đã ở khoảng ±140, tức không chỉ vài giá trị lẻ mà một phần đáng kể phần tử có biên độ rất lớn. `layers.0`–`layers.3` có đuôi trái dài hơn đuôi phải (lệch âm, khớp với mean âm). Với hai CNN, độ rộng hộp và râu tăng dần qua `body.0`…`body.5` (râu khoảng ±0,2 ở `head`, ±0,38 ở `body.4`–`body.5`), không layer nào bị kẹp về hằng số. Với FaceResUNet, phân phối rộng nhất ở `downs.2` (râu từ −0,18 đến +0,82, lệch dương do LeakyReLU) và `bottleneck` (−0,62 đến +0,80), rồi thu hẹp dần qua decoder: râu còn khoảng ±0,2 ở `decoders.2` và ±0,1 ở `tail`. Không layer nào bị kẹp về hằng số. Ở cả bốn model, tầng tái tạo thu hẹp rõ quanh 0: `tail`/`conv_last` có std chỉ khoảng 0,03.
"""
        ),
        code(
            """
# Tỷ lệ kích hoạt bị tắt: ReLU -> % phần tử = 0; PReLU/LeakyReLU/GELU -> % phần tử < 0
rows = []
for title, df in act_frames.items():
    for _, r in df.iterrows():
        dead = r["zero_frac"] if r["type"] == "ReLU" else r["neg_frac"]
        rows.append({"model": title, "layer": r["layer"], "type": r["type"], "inactive_pct": 100 * dead})
inactive = pd.DataFrame(rows)
inactive.to_csv(OUTPUT_DIR / "inactive_fraction_all_models.csv", index=False)
print(inactive.groupby(["model", "type"])["inactive_pct"].describe().round(2).to_string())

fig, axes = plt.subplots(1, len(act_frames), figsize=(5 * len(act_frames), 4), squeeze=False)
for ax, (title, sub) in zip(axes[0], inactive.groupby("model", sort=False)):
    ax.plot(range(len(sub)), sub["inactive_pct"].values, marker="o", ms=3)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("activation-function index (forward order)")
    ax.set_ylabel("inactive %")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
fig.suptitle("Fraction of inactive units per activation function")
fig.tight_layout()
save_and_show(fig, "inactive_fraction_all_models")
"""
        ),
        md(
            f"""
**Nhận xét — sparsity và dead activation.** Với ReLU, tỷ lệ 0 khoảng 40–60 % là mức thường gặp (một nửa đơn vị bị tắt trên mỗi đầu vào). Một lớp có tỷ lệ gần 100 % trên **mọi** ảnh là dấu hiệu "dead ReLU", tức channel không còn đóng góp. Với GELU trong MLP của SwinIR, phần tử âm không bị cắt cứng mà bị nén về đoạn $(-0{{,}}17, 0)$, nên tỷ lệ âm cao không đồng nghĩa với mất gradient. Với PReLU/LeakyReLU, độ dốc âm khác 0 nên không có đơn vị chết theo nghĩa chặt. **Quan sát (16 ảnh val):** ReLU trong 6 khối của ResidualSmall có tỷ lệ 0 từ 38,6 % (`body.0`) đến 62,6 % (`body.4`), trung bình 54,5 %; với FaceAttnSR là 35,9–58,7 %, trung bình 50,7 %. Không lớp ReLU nào gần 100 %, nên không có dấu hiệu dead ReLU. PReLU ở tầng upsample có 69–79 % phần tử âm, nhưng độ dốc âm khác 0 nên chúng vẫn truyền tín hiệu. GELU trong MLP của SwinIR có 71–93 % phần tử âm (trung bình 80 %), cao nhất ở `layers.0` block 3. LeakyReLU trong `conv_before_upsample` có 86 % phần tử âm. Tỷ lệ 0 % của Sigmoid trong FaceAttnSR là đúng theo định nghĩa (Sigmoid luôn dương), không mang thông tin. Ở FaceResUNet, 14 lớp ReLU có tỷ lệ 0 từ 28,3 % đến 79,4 % (trung bình 56,8 %) và thay đổi theo độ sâu: thấp ở `encoders.0`/`encoders.1` (28–42 %), tăng lên 64–69 % ở `encoders.2`, cao nhất ở `bottleneck` (79 %), rồi giảm dần qua decoder (70 % → 51 %). Như vậy bottleneck thưa nhất, nhưng vẫn không có lớp nào gần 100 %. Sáu lớp LeakyReLU có 34–81 % phần tử âm, cao nhất ở `ups.0` (81 %).
"""
        ),
    ]
    return make_notebook(cells)


README = """# Diễn giải mô hình theo từng layer

Bốn notebook khảo sát **mỗi layer đã học được gì** khi một ảnh mặt thật đi qua quá trình suy luận:

| Notebook | Nội dung |
| --- | --- |
| `01_cnn_residual_vs_attention.ipynb` | ResidualSmall và FaceAttnSR: feature map, vùng kích hoạt, mặt nạ spatial attention |
| `02_swinir_features_and_window_attention.ipynb` | SwinIR 30k (EMA): đặc trưng theo RSTB, attention của từng pixel truy vấn, entropy/khoảng cách theo head |
| `03_res_unet_encoder_decoder.ipynb` | FaceResUNet: encoder → bottleneck 32×32 → decoder, so sánh skip với decoder |
| `04_activation_statistics_across_models.ipynb` | Mean/Std/Min/Max, tỷ lệ tắt, histogram, boxplot qua nhiều ảnh val |

## Chạy

Cần checkpoint đã train (không có trong Git). Đường dẫn mặc định: `runs/final_baseline/best.pt`, `runs/final_attention/best.pt`, `runs/phase_e3_30k/best.pt`, `runs/face_res_unet/best.pt`. Thiếu checkpoint thì notebook **dừng và báo lỗi**; không có chế độ trọng số ngẫu nhiên.

```bash
python -m pip install -e '.[dev,analysis]'
jupyter lab interpretability/
```

Biến môi trường:
- `FACE_SR_RUNS_DIR`: thư mục chứa checkpoint, nếu không phải `runs/`;
- `FACE_SR_LAYER_OUTPUT_DIR`: nơi lưu hình (mặc định `outputs/layer_inspection/`);
- `FACE_SR_STATS_IMAGES`: số ảnh val cho notebook 04 (mặc định 16).

Ảnh lấy từ split **val** chính thức (`data/splits/manifest.csv`), suy giảm Track A. Hình lưu dạng `NN_<tên>.png` ở 300 dpi, kèm CSV thống kê.

## Mã nguồn

Logic nằm trong `src/face_sr/interpret/` và có test (`tests/test_interpretability.py`): forward hook không xâm lấn (luôn gỡ trong `finally`), reshape token của SwinIR, roll ngược cửa sổ shifted khi vẽ attention, thống kê tích lũy. Notebook được sinh lại bằng:

```bash
python tools/build_layer_inspection_notebooks.py
```

Các ô Markdown "Nhận xét" giải thích hình đo gì và cách đọc. Ở cả bốn notebook, các nhận xét đã được viết từ lần chạy với checkpoint thật (ảnh val 4310; 16 ảnh val cho notebook 04; FaceResUNet dùng `runs/face_res_unet/best.pt`, EMA, step 28000), lưu trong các hằng `*_NOTES` và các ô tương ứng của file sinh; đổi checkpoint hoặc ảnh thì phải viết lại.
"""


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    notebooks = {
        "01_cnn_residual_vs_attention.ipynb": notebook_cnn(),
        "02_swinir_features_and_window_attention.ipynb": notebook_swinir(),
        "03_res_unet_encoder_decoder.ipynb": notebook_unet(),
        "04_activation_statistics_across_models.ipynb": notebook_stats(),
    }
    for name, nb in notebooks.items():
        nbf.write(nb, OUT_DIR / name)
        print(f"wrote {OUT_DIR / name}")
    (OUT_DIR / "README.md").write_text(README, encoding="utf-8")
    print(f"wrote {OUT_DIR / 'README.md'}")


if __name__ == "__main__":
    main()
