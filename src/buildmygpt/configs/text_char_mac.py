# 你自己的文字（buildmygpt prepare text --input <file|dir> --out data/text）→ 字元級小模型，Mac 上幾分鐘起跳
# 大小與 tang_char_mac 相同（4 層、192 維）。換資料夾：data_dir=data/<name> out_dir=runs/<name>_mac
# 語料小（幾十萬字以下）很快就會開始背誦：early stopping 會在 val loss 不再下降時停下來
out_dir = "runs/text_char_mac"
data_dir = "data/text"
batch_size, block_size = 32, 128
n_layer, n_head, n_embd, dropout = 4, 4, 192, 0.1
learning_rate, max_iters, lr_decay_iters, min_lr = 1e-3, 3000, 3000, 1e-4
eval_interval, eval_iters, log_interval = 250, 50, 100
early_stop_patience = 4
sample_prompt = "\n"
