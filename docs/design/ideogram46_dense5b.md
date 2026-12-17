# Thiết kế giai đoạn 1: Ideogram 4.6 dense ~5B (cắt độ sâu + distill)

Trạng thái: bản thiết kế, chưa có code. Nhánh `design/ideogram46-dense5b`.

## Mục tiêu

- Một model dense tổng **≤ 5B** tham số, khởi tạo từ Ideogram 4.6 dev (9.3B), giữ nguyên Flux2 VAE và text encoder
  Qwen3-VL-8B.
- Giữ tối đa kiến thức của Ideogram 4.6: T2I, edit, nhiều ảnh reference, viết chữ trong ảnh.
- Giai đoạn 1 là **bản sao trung thành nhỏ hơn**: cùng cách sampling (12 bước, không CFG), cùng cách đưa
  reference. Những điểm khác biệt (caption prose/tag, reference theo vùng, CFG) để giai đoạn 2, trên nền model này.

## Số tham số (tính từ code ComfyUI `comfy/ldm/ideogram4/model.py` và `transformer/config.json`)

Hidden 4608 (18 head × 256), MLP SwiGLU 12288, adaLN 512, 34 block.

| Thành phần | Tham số |
| --- | --- |
| attention (qkv 4608→13824, o 4608→4608) | 84.9M |
| MLP SwiGLU (w1, w3: 4608→12288; w2: 12288→4608) | 169.9M |
| adaln_modulation (512→4·4608) | 9.5M |
| **một block** | **264.3M** |
| 34 block | 8.99B |
| ngoài block: llm_cond_proj (53248→4608) 245.4M, input_proj, ref_latent_proj, adaln_proj, t_embedding, final_layer | ~0.26B |
| **tổng** | **~9.25B** (khớp 9.3B công bố) |

Số block giữ lại:

| Block giữ | Tổng | Ghi chú |
| --- | --- | --- |
| 17 | **~4.75B** | đề xuất: dưới 5B, nhanh ~2× |
| 18 | ~5.02B | vượt nhẹ 5B |

## Vì sao cắt độ sâu (không cắt chiều rộng, không MoE)

1. **ComfyUI load được ngay.** `comfy/model_detection.py` chỉ đọc `in_channels`, đếm `num_layers` bằng
   `count_blocks`, nhận `ref_in_channels`; hidden, số head, MLP là giá trị mặc định cố định. Checkpoint 17 block
   (đánh số lại 0..16) được nhận là Ideogram 4.6 với `num_layers = 17`. Cắt chiều rộng sẽ hỏng chuyện này.
2. **Repo train tiếp được với `type = 'ideogram46'`** (LoRA/LoKr/DoRA/OPLoRA, full FT, fp8, block swap,
   multi-GPU) vì nó load qua ComfyUI. `models/ideogram4.py` và `models/ideogram46.py` không ghi cứng số block
   (block swap dùng `len(diffusion_model.layers)`); việc load thật một checkpoint 17 block vẫn phải thử khi có file.
3. **Nhanh tỉ lệ thuận:** bỏ 50% block thì nhanh ~2×. TinyFusion đo: cắt 50% chiều rộng chỉ nhanh ~1.6×.
4. **Lớp giữ lại còn nguyên trọng số.** Kiến thức nằm trong lớp đó không bị xáo trộn.
5. MoE với tổng 5B không giữ thêm kiến thức (đã thống nhất bỏ).

## Ideogram 4.6: T2I và reference là một flow

Chuỗi `[text | ref 1..N (latent sạch, patch 4×4, ref_latent_proj, reference_latent_indicator) | ảnh đích (có
noise)]`, attention hai chiều toàn chuỗi, một t cho mỗi mẫu (AdaLN dùng chung cho mọi token), loss chỉ trên ảnh
đích. Hệ quả cho thiết kế: **mọi bước đo và distill phải trộn data T2I + edit + nhiều reference**. Chọn lớp bằng
data T2I thì có thể xoá đúng các lớp làm việc chép chi tiết từ reference.

## Quy trình

### Bước 0: chuẩn bị

**Teacher**
- Ideogram 4.6 dev bf16 gốc, frozen, chạy ở eval. Không merge adapter de-distill: giai đoạn 1 sao chép đúng hành vi
  12 bước không CFG.
- Timestep train theo lịch sampling của model (mặc định `ideogram46` trong repo, `schedule_mu/std/alpha`). Như vậy
  teacher chỉ được hỏi ở các sigma mà sampler thật sự đi qua, nơi nó chính xác.

**Data T2I**
- 15M ảnh, caption prose + tag.
- Mỗi ảnh một file `.txt` hai dòng (dòng prose, dòng tag) với `multiline_captions = true`, nên mỗi dòng thành một
  sample riêng. Thêm `shuffle_tags`, `tag_dropout_rate` cho dòng tag (`prefix_tag_caption` chọn caption nào là tag).
- Teacher và student nhận cùng text embedding.

**Data edit / reference (tạo tổng hợp bằng chính Ideogram 4.6)**
- Edit một ảnh: ảnh gốc lấy từ 15M; một VLM (Qwen3-VL-8B Instruct) đề xuất một chỉnh sửa; magic prompt
  (`tools/ideogram46_magic_prompt.py`) viết caption edit JSON; Ideogram 4.6 sinh ảnh đích ở 12 bước.
- Nhiều reference: ghép 2–4 ảnh từ 15M (subject, sản phẩm, style), VLM viết yêu cầu ghép, Ideogram 4.6 sinh ảnh đích.
- Lọc: bỏ mẫu hỏng (VLM chấm điểm, hoặc kiểm tra phần không được sửa có giữ nguyên không).
- Khối lượng đề xuất cho pilot: ~1M edit một ảnh + ~300k nhiều reference; tăng nếu đo thấy edit tụt.
- Mẫu tổng hợp **chỉ dùng loss distill**, không dùng loss data: ảnh đích chỉ để tạo x_t, nên lỗi của ảnh tổng hợp
  không bị học thẳng vào.
- License Ideogram 4.6 Non-Commercial cho phép model phái sinh và dùng output phi thương mại; giữ file license
  khi phát hành.

**Tỉ lệ trộn khởi đầu:** 70% T2I, 20% edit một ảnh, 10% nhiều reference. Bucket 512 → 1024 trước, thêm
1536/2048 ở cuối giai đoạn.

**Text encoder chạy on-the-fly, bắt buộc:** feature 53248 chiều mỗi token. Một caption 300 token ở fp8 khoảng
16 MB, nhân 15M ảnh là ~240 TB, không cache nổi.

**Latent:** cache với `latent_cache_dtype` 8 bit (~0.5 MB/ảnh 1024², ~7.5 TB cho 15M), hoặc
`cache_latents = false` (VAE on-the-fly) nếu thiếu ổ.

### Bước 1A: chọn 17 block (TinyFusion)

- Mỗi block có một mặt nạ học được (Gumbel-softmax, straight-through), theo kiểu N:M cục bộ:
  - **1:2** (17 nhóm 2 block, giữ 1 mỗi nhóm), hoặc
  - **2:4** (8 nhóm 4 block + 1 nhóm 2, giữ 2 / 1).
- Học **cùng lúc** với một LoRA nhỏ trên các block, để đo khả năng hồi phục sau fine-tune chứ không chỉ loss ngay
  sau khi cắt. TinyFusion cho thấy chọn theo loss ngay sau cắt cho kết quả sau fine-tune kém hơn nhiều (FID 22.28 so
  với 5.73 ở DiT-XL).
- Loss trong lúc tìm: loss distill output (teacher) + loss data, trên data trộn ở bước 0.
- Khoảng 1 epoch trên tập con 200k–500k mẫu là đủ để phân bố mặt nạ hội tụ (TinyFusion: 1 epoch).
- **So sánh trong pilot** (cùng số bước hồi phục ngắn, ~2k bước, cùng bộ đo):
  - TinyFusion 1:2,
  - TinyFusion 2:4,
  - cắt đều (giữ block lẻ),
  - xếp hạng theo độ thay đổi hidden state (cosine giữa input/output block).
- Kết quả của bước này: danh sách 17 chỉ số block giữ lại (ghi kèm checkpoint).

### Bước 1B: hồi phục bằng distill (bước chính)

Student = 17 block đã chọn, cộng toàn bộ phần ngoài block giữ nguyên trọng số.

**Ghép lớp student với đoạn teacher**
- 34 block teacher được chia thành 17 đoạn liên tiếp, mỗi đoạn chứa đúng block mà student copy từ đó.
- Đoạn đầu bắt đầu từ block 0, đoạn cuối kết thúc ở block 33.
- Student block k phải tạo ra hidden state giống teacher ở **cuối đoạn k**: nó học "làm luôn" việc của các block bị
  bỏ quanh nó. Đây là group feature loss của Dense2MoE.

**Loss**

```
L = λ_out · ||v_student − v_teacher||²            (trên token ảnh đích, theo loss_fn của model)
  + λ_feat · Σ_k w_k · MaskedMSE(h_student_k, h_teacher_cuối_đoạn_k)   (mọi token hợp lệ: text, ref, ảnh)
  + λ_data · L_flow(data thật)                      (chỉ mẫu T2I thật)
```

- `w_k` chuẩn hoá theo độ lớn feature của teacher và theo `L_out` (công thức 9 của Dense2MoE), để không lớp nào lấn át.
- MaskedMSE bỏ các vị trí có activation cực lớn (massive activation, ví dụ |h| > c·median). Đây là MaskedKD của
  TinyFusion: ở DiT-XL nó đưa FID từ 5.73 xuống 3.73.
- Gợi ý khởi đầu: λ_out = 1, λ_feat = 1 giảm dần về ~0.1, λ_data = 0.1–0.2. Loss data nhỏ để không kéo model khỏi
  hành vi 12 bước của teacher.

**Thứ tự mở trọng số**
1. Đóng băng phần ngoài block (llm_cond_proj, input_proj, ref_latent_proj, indicator, t_embedding, final_layer);
   train full 17 block.
2. Mở tất cả với LR thấp hơn (dùng LR theo thành phần có sẵn trong `ideogram46`: `blocks_lr`, `text_projection_lr`,
   `patch_embed_lr`, `reference_lr`, `head_lr`).
- Có EMA. AdamW, LR khởi đầu cỡ 1e-5 cho block (chỉnh theo pilot).

**Khối lượng:** tham khảo, không chuyển thẳng được sang Ideogram — TinyFusion đạt gần gốc với ~7% chi phí
pretrain của DiT-XL; BK-SDM hồi phục với 0.22M cặp. Đề xuất: pilot 10k bước, batch 256, ở 512–1024², rồi đo cổng
chất lượng và kéo dài nếu cần.

### Bước 1C: đo và cổng chất lượng

So với teacher, cùng seed, cùng 12 bước:

| Khả năng | Thước đo |
| --- | --- |
| T2I bám prompt | GenEval, DPG-Bench (prompt prose và tag) |
| Chất lượng ảnh | FID/CMMD trên 5k ảnh giữ lại từ 15M |
| Chữ trong ảnh | OCR accuracy trên bộ prompt có chữ |
| Edit | GEdit-Bench / ImgEdit; độ giữ nguyên phần không sửa |
| Nhiều reference | độ giống subject (DINO / CLIP-I giữa reference và output) |
| Tốc độ | thời gian 12 bước ở 1024² |

**Cổng:** chỉ sang giai đoạn 2 khi các chỉ số trên còn trong ngưỡng chấp nhận so với teacher. Ngưỡng do owner chốt.

## Phần cần code (chưa làm)

Theo quy định repo: cấu hình TOML (bảng riêng cho mỗi tính năng), chạy bằng `deepspeed train.py --deepspeed
--config ...`, chạy được 1 GPU / nhiều GPU / nhiều node, key không áp dụng thì cảnh báo và bỏ qua.

1. **`[depth_prune]`: tìm block theo TinyFusion trong `train.py`.**
   - Logit mặt nạ theo nhóm, Gumbel-softmax straight-through, LoRA đồng tối ưu.
   - Mọi rank lấy cùng một mặt nạ (cùng seed, hoặc broadcast từ rank 0).
   - Nhóm N:M không được vắt qua ranh giới hai stage của pipeline.
   - Ghi danh sách block giữ (rank 0, trong `all_ok`, ghi nguyên tử).
2. **Xuất checkpoint 17 block:** đánh số lại `layers.0..16`, định dạng ComfyUI, ghi nguyên tử. Kiểm tra ComfyUI và
   `type = 'ideogram46'` load được.
3. **`[layer_distill]`: distill theo đoạn.**
   - Mỗi `TransformerLayer` của student mang theo đoạn teacher của nó (frozen, no_grad, eval) **ở cùng stage**.
   - Tuple giữa các stage chở thêm hidden state của teacher và tổng feature loss (tensor), nên distill theo đặc
     trưng chạy được cả với pipeline nhiều stage.
   - Lớp đầu chạy InitialLayer một lần, dùng chung cho cả hai luồng (phần ngoài block giống nhau ở bước 1 của thứ tự
     mở trọng số; khi đã mở thì teacher cần InitialLayer riêng của nó).
   - Activation checkpointing không được tính lại phần teacher.
   - `[teacher]` chung cùng lúc với `[layer_distill]`: cảnh báo và bỏ qua `[teacher]`.
   - Cùng cách với distill riêng của MOSS-Image (teacher nằm trong lớp); khác `utils/model_teacher.py` hiện tại,
     vốn chỉ cho teacher cùng kiến trúc và chỉ distill output.
4. **Công cụ tạo data edit / nhiều reference** bằng Ideogram 4.6 (nhiều GPU): ghi thẳng ra thư mục dataset của repo
   (`control_path`, `control_path_2..9`, caption edit JSON), có bước lọc.
5. **Đo:** OCR, độ giống reference, script so sánh cùng seed với teacher; dùng eval sẵn có của repo cho loss.

## Câu hỏi cho owner

1. Giữ 17 block (~4.75B) hay 18 block (~5.02B)?
2. Giai đoạn 1 giữ hành vi 12 bước không CFG của teacher (đề xuất), hay de-distill ngay từ đầu?
3. Khối lượng data edit tổng hợp cho pilot (~1M + 300k) và ngưỡng của cổng chất lượng.

## Giai đoạn 2 (sau, trên nền model 5B)

- **Caption prose/tag ngang JSON:** teacher nhận caption JSON (chuyển từ prose + tag bằng LLM), student nhận
  prose/tag của cùng ảnh, nên student học tạo ảnh chất lượng JSON từ caption thường. Cần chạy TE hai lần.
- **Reference theo vùng (bbox):** grounding bằng Qwen3-VL trên 15M, embedding hộp / vị trí MRoPE theo vùng, tham số
  mới khởi tạo bằng 0.
- **CFG / negative prompt** bằng caption dropout (sinh ảnh chậm gấp đôi, có thể distill bước lại sau).

## Nguồn

- Ideogram 4.6 dev: https://huggingface.co/ideogram-ai/Ideogram-4.6-dev (README, `transformer/config.json`, license)
- TinyFusion: https://arxiv.org/abs/2412.01199
- Dense2MoE (group feature loss, chuẩn hoá trọng số feature): https://arxiv.org/abs/2510.09094
- BK-SDM: https://arxiv.org/abs/2305.15798
- Code repo: `models/ideogram4.py`, `models/ideogram46.py`, `utils/model_teacher.py`,
  `submodules/ComfyUI/comfy/ldm/ideogram4/model.py`, `submodules/ComfyUI/comfy/model_detection.py`
